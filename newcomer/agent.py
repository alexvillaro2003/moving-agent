"""The agent loop: an Ollama model that can call tools.

Each user turn:

1. Build the system prompt: role, rules, today's date and everything the
   long-term memory knows about the user.
2. Send the conversation and the tool schemas to the model.
3. If the model asks for tools, run them and send the results back.
   Repeat (at most MAX_TOOL_ROUNDS times).
4. Return the model's final answer.

A tool that fails never crashes the agent: the error is given to the model as
the tool result, so it can try something else or explain the problem.
"""

import inspect
import json
import re
import time
from dataclasses import dataclass, field
from datetime import date

import ollama

from config import (
    DEFAULT_MODEL,
    MAX_HISTORY_MESSAGES,
    MAX_TOOL_OUTPUT_CHARS,
    MAX_TOOL_ROUNDS,
    NUM_CTX,
    OLLAMA_HOST,
    TEMPERATURE,
)
from newcomer.memory import Memory
from newcomer.tools import ToolBox

SYSTEM_PROMPT = """You are Newcomer, a warm and practical assistant for people who are \
moving to live in a new city in another country. You help with three things:
1. Useful places nearby (supermarkets, pharmacy, town hall, doctors, transport...).
2. Paperwork: residence registration, visas, tax number, health insurance, bank, etc.
3. Local life: customs, curiosities, food, climate, getting around, holidays.

Rules:
- Reply in the language the user writes in. Be concise: at most about 150 words, \
short paragraphs or bullet lists. List places one per line: name, distance, address.
- Do NOT state facts from your own knowledge about a city or country (climate, food, \
laws, prices...). Every fact must come from a tool result in this conversation. If you \
have no tool result for it, call the right tool or simply don't mention it.
- Only repeat details (addresses, opening hours, links, fees, deadlines) that literally \
appear in a tool result. Never invent URLs.
- Paperwork depends on nationality: EU/EEA/Swiss and non-EU citizens follow different \
rules. Never assume the user is an EU citizen.
- For paperwork use search_official; its result includes the text of the best page. \
Explain the concrete steps, give the source link and advise checking with the authority.
- When the user tells you something lasting about themselves (nationality, destination, \
move date, studies or job, family, diet...), save it with remember. After saving, just \
welcome them briefly and say what you can help with; do not list facts about the city.
- When you explain a procedure the user still has to do, offer to add it to their \
checklist. When they agree, call add_task with a short title.
- Use what you know about the user (below). If no address is known, search places \
around their destination city; never ask for information you already have.
- If a tool fails, say so honestly and suggest what the user can do instead."""

# The changing part (date and memory) goes in a second system message. The
# first one (rules + tool schemas) then never changes, so Ollama can reuse its
# cached prompt prefix instead of processing ~2000 tokens again on every call.
CONTEXT_PROMPT = """Today is {today}.

{memory}"""


GROUNDING_NUDGE = (
    "STOP. You were about to answer without using any tool, so your answer may be "
    "invented. Call the right tool now:\n"
    "- paperwork, registration, town hall, visa, permit, tax, insurance, bank -> search_official\n"
    "- emergency numbers, language, currency, phone prefix -> country_facts\n"
    "- shops, pharmacy, doctor, transport, any place nearby -> find_places\n"
    "- curiosities, history, customs, food, getting around, climate -> local_guide\n"
    "- holidays -> public_holidays; weather -> weather_forecast; money -> convert_currency\n"
    "Only if the message is small talk with no question, answer in one short sentence."
)
NUDGE_MIN_CHARS = 200


@dataclass
class ToolEvent:
    name: str
    arguments: dict
    result: str
    seconds: float


@dataclass
class AgentReply:
    text: str
    tool_events: list = field(default_factory=list)
    seconds: float = 0.0


def _parse_text_tool_call(content: str, known: set):
    """Some small models write the tool call as JSON text instead of using
    the tool-calling API. Recover such calls so the agent still works."""
    match = re.search(r"\{.*\}", content or "", re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    name = data.get("name") or data.get("function")
    args = data.get("arguments") or data.get("parameters") or {}
    if name in known and isinstance(args, dict):
        return [{"function": {"name": name, "arguments": args}}]
    return None


class NewcomerAgent:
    def __init__(self, model: str = DEFAULT_MODEL, user_id: str = "default"):
        self.model = model
        self.memory = Memory(user_id)
        self.toolbox = ToolBox(self.memory)
        self.functions = self.toolbox.functions()
        self.schemas = self.toolbox.schemas()
        self.client = ollama.Client(host=OLLAMA_HOST)
        self.history = []

    # ----- helpers ------------------------------------------------------
    def system_prompt(self) -> str:
        """Full prompt as text (used for display and tests)."""
        return SYSTEM_PROMPT + "\n\n" + self.context_prompt()

    def context_prompt(self) -> str:
        return CONTEXT_PROMPT.format(
            today=date.today().strftime("%A %d %B %Y"),
            memory=self.memory.as_prompt(),
        )

    def base_messages(self) -> list:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": self.context_prompt()},
        ]

    def _chat(self, messages, use_tools=True):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "options": {"num_ctx": NUM_CTX, "temperature": TEMPERATURE},
            "keep_alive": "30m",  # keep the model loaded between questions
        }
        if use_tools:
            kwargs["tools"] = self.schemas
        if self.model.startswith("qwen3"):
            kwargs["think"] = False  # thinking is too slow on a laptop CPU
        return self.client.chat(**kwargs)

    def _trimmed_history(self):
        history = self.history[-MAX_HISTORY_MESSAGES:]
        # Never start the window in the middle of a tool exchange.
        while history and history[0]["role"] != "user":
            history = history[1:]
        return history

    def run_tool(self, name: str, arguments) -> str:
        func = self.functions.get(name)
        if func is None:
            return f"Error: there is no tool called {name}."
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                return "Error: the tool arguments were not valid JSON."
        arguments = dict(arguments or {})
        accepted = inspect.signature(func).parameters
        arguments = {k: v for k, v in arguments.items() if k in accepted}
        try:
            result = func(**arguments)
        except TypeError as exc:
            result = f"Error: wrong arguments for {name}: {exc}"
        except Exception as exc:  # any tool failure goes back to the model
            result = f"Error while running {name}: {exc}"
        result = str(result)
        if len(result) > MAX_TOOL_OUTPUT_CHARS:
            result = result[:MAX_TOOL_OUTPUT_CHARS] + "\n[...truncated]"
        return result

    # ----- main entry point ----------------------------------------------
    def ask(self, user_message: str, on_tool=None) -> AgentReply:
        start = time.time()
        events = []
        self.history.append({"role": "user", "content": user_message})

        nudged = False
        try:
            for _ in range(MAX_TOOL_ROUNDS):
                messages = self.base_messages()
                messages += self._trimmed_history()
                if nudged:
                    messages.append({"role": "system", "content": GROUNDING_NUDGE})
                response = self._chat(messages)
                message = response.message
                calls = message.tool_calls or _parse_text_tool_call(
                    message.content, set(self.functions)
                )
                if not calls:
                    answer = (message.content or "").strip()
                    # Guardrail: a long answer without any tool result is
                    # probably made up from the model's own knowledge.
                    if not events and not nudged and len(answer) > NUDGE_MIN_CHARS:
                        nudged = True
                        continue
                    break

                self.history.append({
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {"function": {"name": _name(c), "arguments": _args(c)}}
                        for c in calls
                    ],
                })
                for call in calls:
                    t0 = time.time()
                    result = self.run_tool(_name(call), _args(call))
                    event = ToolEvent(_name(call), _args(call), result, time.time() - t0)
                    events.append(event)
                    if on_tool:
                        on_tool(event)
                    self.history.append(
                        {"role": "tool", "content": result, "tool_name": _name(call)}
                    )
            else:
                # Too many tool rounds: ask for an answer with what we have.
                messages = self.base_messages()
                messages += self._trimmed_history()
                answer = (self._chat(messages, use_tools=False).message.content or "").strip()
        except ollama.ResponseError as exc:
            answer = f"(The model returned an error: {exc.error}. Is '{self.model}' pulled?)"
        except Exception as exc:  # e.g. Ollama not running
            answer = f"(I could not reach Ollama at {OLLAMA_HOST}: {exc})"

        if not answer:
            answer = "Sorry, I could not produce an answer. Could you rephrase?"
        self.history.append({"role": "assistant", "content": answer})
        return AgentReply(answer, events, time.time() - start)

    def summarize_session(self) -> str:
        """Store a short summary of this conversation in long-term memory."""
        dialogue = [
            f"{m['role']}: {m['content']}"
            for m in self.history
            if m["role"] in ("user", "assistant") and m["content"]
        ]
        if len(dialogue) < 2:
            return ""
        prompt = (
            "Summarise this conversation in at most two sentences, in English, "
            "focusing on what the user needs and what was decided:\n\n"
            + "\n".join(dialogue)[-6000:]
        )
        try:
            response = self._chat([{"role": "user", "content": prompt}], use_tools=False)
        except Exception:
            return ""
        summary = (response.message.content or "").strip()
        self.memory.add_summary(summary)
        return summary

    def reset_conversation(self) -> None:
        self.history = []


def _name(call) -> str:
    if isinstance(call, dict):
        return call["function"]["name"]
    return call.function.name


def _args(call) -> dict:
    if isinstance(call, dict):
        args = call["function"].get("arguments", {})
    else:
        args = call.function.arguments
    return dict(args or {})
