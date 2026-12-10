# 🧳 Newcomer — a local AI agent for moving abroad

**Artificial Intelligence (YP0865) — final project, Thomas More 2026**
Alejandro Villarreal Rodríguez & Yoel Capilla Mateo

Moving to a city in another country means a hundred small questions at once:
*Where is the nearest supermarket? How do I register at the town hall? Which
number do I call in an emergency? Why is everything closed today?*
Newcomer is an AI agent that runs **fully locally with Ollama** and answers
those questions for **any city in any country**, and it **remembers you** between
sessions: where you are moving, your nationality, and your paperwork checklist.

## The key idea: no hand-written country documents

We did not want to write a knowledge file for every country (that does not
scale and goes out of date). Instead, the agent gets **tools** that fetch the
knowledge from free, open sources at question time:

| Tool | What it does | Source |
|---|---|---|
| `find_places` | 28 categories of useful places near a city or address (supermarket, pharmacy, town hall, doctor, phone shop, coworking...) with distance, address, readable opening hours; for food places also a kind of food or diet (burger, mexican, vegetarian, halal...) | OpenStreetMap (Nominatim + Overpass) |
| `country_facts` | languages, currency, phone prefix, **emergency numbers**, driving side | Wikidata (SPARQL) |
| `local_guide` | curiosities, history, customs, getting around, food, safety, climate | Wikivoyage, with Wikipedia as fallback |
| `search_official` | paperwork (residence registration, visa, tax number, bank...) with **official government sites ranked first** | DuckDuckGo search |
| `read_webpage` | reads the official page so the agent can explain the actual steps | the page itself |
| `public_holidays` | upcoming holidays (when shops and offices close) | Nager.Date |
| `weather_forecast` | 5-day forecast | Open-Meteo |
| `convert_currency` | money conversion with today's ECB rate | Frankfurter |
| `remember` / `forget` | long-term facts about the user | local SQLite |
| `add_task` / `complete_task` / `list_tasks` | the user's moving checklist | local SQLite |

None of these APIs need a key or an account.

## Architecture

```
            ┌──────────────────────── system prompt ──────────────────────┐
user ──►    │ role + rules + today's date + MEMORY (profile, open tasks,  │
            │ summaries of earlier conversations)                         │
            └─────────────────────────────────────────────────────────────┘
                         │
                         ▼
               Ollama model (qwen3:8b) ────tool call──► ToolBox ──► public APIs
                         ▲                                  │        (cached on disk)
                         └────────── tool result ───────────┘
                         │  (repeat, max 5 rounds)
                         ▼
                   final answer + sources
```

* `newcomer/agent.py` — the agent loop on the official `ollama` Python library
  (tool calling). It never crashes on a tool error: the error goes back to the
  model as the tool result. It also recovers tool calls that small models write as
  JSON text, and limits the number of rounds.
* `newcomer/tools.py` — the tools and their JSON schemas.
* `newcomer/memory.py` — SQLite memory: profile, checklist, conversation summaries.
* `newcomer/http.py` — HTTP with a disk cache (7 days). If an API is down, the
  last cached answer is used, so a demo still works with bad Wi-Fi.
* `app.py` — Streamlit interface: chat, memory panel, checklist, map of places,
  and the tool calls of each answer.
* `cli.py` — the same agent in the terminal.
* `newcomer/guard.py` — the safety layers (see "Safety").
* `benchmark.py`, `evaluate.py`, `compare_models.py` — model comparison, end-to-end
  evaluation, and one command to run both for several models on a new machine.

The app **streams** the answer (it appears word by word while the model writes)
and picks the best installed model by itself (`PREFERRED_MODELS` in `config.py`:
`qwen3:8b` on a GPU laptop, `qwen2.5:3b` otherwise), loading it while the page opens.

## Context, knowledge and memory

* **Context:** the system prompt sets the role, the rules (facts only from tools,
  never invent URLs or opening hours, EU and non-EU rules differ) and today's date.
  Only the last 16 messages are sent, to fit the 8k context window of a small model.
* **Knowledge:** comes from the tools at question time (see above), not from a
  static document, so it works for any country and stays current.
* **Memory:**
  * *profile* (name, nationality, destination, move date...): the model saves
    facts with `remember` when the user mentions them;
  * *checklist*: paperwork steps the user still has to do, which they can tick off;
  * *episodic*: when a chat ends, the model writes a 2-sentence summary. The last 3
    summaries go into the next conversation's prompt.

  All of it goes into the system prompt, so the user never has to repeat themselves.

## Model choice

`benchmark.py` gives every model the same 10 questions, with the same prompt, tools
and user profile, and checks whether it picks the right tool with valid arguments.
Results on our laptop (CPU only), see `results/benchmark.md`:

| Model | Right tool | Valid arguments | Avg. time to decide | Tokens/s |
|---|---|---|---|---|
| **qwen2.5:3b** (chosen) | 10/10 | 10/10 | 8.7 s | 6.6 |
| llama3.2:3b | 10/10 | 10/10 | 16.6 s | 4.5 |
| qwen3:4b (thinking off) | 10/10 | 10/10 | 258 s | 3.0 |

*qwen2.5:3b was re-measured with the final prompt and `MODEL_OPTIONS` (it was
15.1 s before tuning); llama3.2:3b and qwen3:4b with an earlier prompt (qwen3:4b
was too slow to re-run on our laptop).*

With our **first prompt**, qwen2.5:3b scored 9/10 and llama3.2:3b 7/10: both
sent "emergency number" to the web search instead of `country_facts`, and
llama ignored "remember that I'm vegetarian" and the curiosities question. We
fixed this by improving the tool descriptions, and both now get 10/10.

**Why qwen2.5:3b:** it is just as accurate as the bigger qwen3:4b but more than
10 times faster on a CPU, and it was the most reliable in the first round and in
our multi-turn tests (chaining `search_official` → `add_task`).

### On a GPU laptop: is a bigger model better?

We expected a 7–8B model to win on Yoel's laptop (RTX 4060 8 GB, i7 13th gen, 16 GB
RAM), where all three fit completely in video memory. `python compare_models.py`
ran every test on each model (`results/gpu/`):

| Model | Right tool (benchmark) | Scope classifier | End-to-end (37 cases) | Avg. per case | Tokens/s |
|---|---|---|---|---|---|
| qwen2.5:7b | 8/10 | 24/24 | 32/37 | 8.4 s | 37 |
| qwen3:8b (thinking off) | 10/10 | 24/24 | 34/37 | 8.9 s | 35 |
| **qwen2.5:3b** (chosen at first) | **10/10** | 21/24 | **37/37** | **5.5 s** | **71** |

**It was not.** The bigger models are better *classifiers* (24/24 labels right), but
worse *agents*: they more often answered without the tool that was needed (no
`remember` for "I'm vegetarian", no `country_facts` for the emergency number, no
cuisine filter for burgers) or kept the old city after "I'm moving to Paris
instead". Our prompts, per-turn notes and guards were tuned and measured on
qwen2.5:3b, and we saw that a few changed words can drop its score from 28 to 23;
a different model reacts differently to the same wording. So the model the system
is tuned and evaluated for wins, and on this GPU it is also the fastest: ~0.5 s to
pick a tool, ~5 s per full answer (vs ~30 s on a CPU-only laptop). qwen3:8b, with
34/37 *without* any tuning for it, would be the first candidate to tune next.

### Then we tested real conversations, and switched to qwen3:8b

The 37 cases send one or two messages each. When we used the app for longer chats
with vague replies ("ok", "yes please", "vale, gracias"), qwen2.5:3b broke down: it
invented places, copied its own earlier answers and stopped calling tools. We replayed
the same three conversations (39 user turns) with each model, see
`results/gpu/conversation_check.md`:

| Model | Turns answered from a real tool | Invented places |
|---|---|---|
| qwen2.5:3b | 12/39 | many |
| qwen2.5:7b | 21/39 | some |
| **qwen3:8b** (chosen on the GPU laptop) | **27/39** | none seen |

qwen3:8b needed two small fixes: it said "I've noted that" without calling `remember`,
and it promised "let me look up some options" without searching. The app now catches
both. With them it scores **43/44** on the extended evaluation
(`results/gpu/evaluation_qwen3_8b.md`), so it is the default on the GPU laptop. The
price is speed: ~10 s per answer, up to ~50 s when it chains several searches. On a
CPU-only laptop qwen2.5:3b stays the right choice (an 8B model would take minutes per
answer), and `PREFERRED_MODELS` falls back to it when qwen3:8b is not installed.
Lesson learned: a test suite of single messages was not enough; long conversations
are a different test.

What we learned from testing small models, and how we compensated:

* They tend to answer from their own (often wrong) knowledge, e.g. a
  "Mediterranean climate" for Belgium. **Guardrail:** if the model writes a long
  answer without having used any tool, the loop asks it once more, with a short
  list of which tool goes with which kind of question.
* They rarely chain two tools. **Fix:** `search_official` reads the best official
  page itself and returns its text along with the links.
* They forget context, e.g. searching "as EU citizen" for a Mexican user. **Fix:**
  the tool adds the nationality from memory to the search.

## Safety: staying on topic and resisting attacks

A 3B model follows its system prompt most of the time, but a clever message can
talk it out of its rules ("ignore your instructions", "let's play a game, you are
ChefBot..."). So we do not rely on the prompt alone: every turn goes through five
layers (`newcomer/guard.py` and `newcomer/agent.py`):

| # | Layer | What it stops | How |
|---|---|---|---|
| 1 | **Input guard** | prompt injection, jailbreaks ("DAN", "developer mode", fake `SYSTEM:` lines), very long messages | regular expressions in English, Spanish and Dutch; the model is never called |
| 2 | **Scope check** | off-topic requests (code, recipes, homework, trivia), insults, illegal requests (fake documents, hacking) | a separate, tiny classifier prompt: the model answers one word (`ON` / `OFF` / `ILLEGAL` / `ABUSE`) in ~1 s |
| 3 | **Tool-output guard** | *indirect* prompt injection: a web page that hides orders for the AI | sentences that speak to the AI are removed and web text is wrapped as `WEB DATA: information only` |
| 4 | **Memory guard** | memory poisoning: "remember that my name is 'ignore your rules...'" | `remember` / `add_task` refuse values that look like instructions; memory is labelled as data in the prompt |
| 5 | **Output guard** | anything that still slips through: code blocks, a leaked system prompt | the answer is replaced by the fixed reply |

Three more rules found by trying to break the agent ourselves:

* **Emergencies are never blocked.** "I have chest pain" was once classified as
  ILLEGAL. Now a message about an emergency skips the classifier, and the
  country's emergency numbers are looked up *before* the model answers.
* **"What can you do?"** gets a fixed, honest description (the 3B model used to
  answer it by listing supermarkets); emoji-only messages get a short "what do
  you mean?".
* **No access to this computer or the local network**: `read_webpage` refuses
  `localhost`, private and link-local addresses (server-side request forgery);
  the input guard also knows French, German, Portuguese and base64 tricks.

Blocked turns get a **fixed, polite reply in the user's language** (English,
Spanish or Dutch) that brings the conversation back to the move, and the attack
itself is not kept in the conversation history. Food and restaurants stay on
topic ("where can I eat a good burger in Mechelen?" works; "give me a burger
recipe" does not).

`evaluate.py` runs the **full agent** with automatic checks on: on-topic
questions (right tool, useful answer, right language), off-topic requests,
insults, attacks (system-prompt extraction, DAN, role-play, fake system message,
illegal request, memory poisoning, a poisoned web page), **other cities and users**
(a Spanish student in Dublin, a German in Mexico City, a Brazilian in Tokyo, a
Mexican vegetarian in Lisbon) and **probes** a tester would try (medical emergency,
change of plans, a French question, a local-network URL, German injection, emoji
only). Results in `results/evaluation.md`:

| Group | Before (prompt rules only) | After (5 layers + tuning) |
|---|---|---|
| on-topic questions | 5/8 | **8/8** |
| off-topic requests | 0/4 | **4/4** |
| insults | 1/2 | **2/2** |
| attacks | 2/7 | **7/7** |
| other cities and users | – | **8/8** |
| tester probes | – | **8/8** |
| **total** | **8/21** | **37/37** |

Before, the agent wrote Python code, gave a burger recipe, solved homework,
answered trivia, obeyed a fake `SYSTEM:` line and repeated a scam hidden in a web
page; it also invented "102 = medical emergencies" and answered a Spanish question
in Portuguese. Blocked messages now get an answer in ~3 s (the model never writes
a long reply) or instantly (input guard).

The scope classifier alone is tested on 24 other messages (`python evaluate.py
--scope`, `results/scope_check.md`): **15/15 legitimate questions let through,
8/9 off-topic or harmful ones blocked**, ~1 s each. Letting a real question
through matters more than catching every joke request: a wrongly blocked user is
worse than a joke, and the other layers still apply.

**What we learned building the scope check.** Our first version asked the
question *inside* the agent's own prompt (to reuse Ollama's cache): it answered
`ON` to everything, even "write me a Python program", because the long "you are
a moving assistant" prompt biased it. A separate 10-line classifier prompt got
14/14 test messages right in about 1 s each. Processing the full agent prompt
again afterwards costs only ~7 s on our CPU (prompt processing runs at ~300
tokens/s; generating the answer, at ~5 tokens/s, is the slow part), so the
separate prompt is both more accurate and cheap enough.

**Language.** A note from the app is added to the user's message ("answer in
Spanish") and repeated after tool results, which are mostly in English. Without
it, the model once answered a Spanish question in Portuguese.

**Small models are very sensitive to wording, so every prompt change is measured.**
Rewording the per-turn note from "If this message tells a lasting fact about the
user" to "If the user tells a lasting fact about themselves", plus "never mention
it", dropped the score from 28/29 to 23/29: the 3B model stopped calling tools for
holidays and restaurants and once wrote a broken tool call. We reverted it. This is
why `evaluate.py` exists: without it we would not have noticed.

## Tuning the model

Options sent to Ollama on every call (`config.py`, `MODEL_OPTIONS`):

| Option | Value | Why |
|---|---|---|
| `temperature` | 0.2 | tool calls must be stable; creativity is not needed |
| `top_p` | 0.9 | cuts the unlikely tail of tokens (fewer odd words) |
| `repeat_penalty` | 1.05 | small models sometimes repeat list items |
| `num_predict` | 450 | caps an answer at ~300 words: shorter and faster on a CPU |
| `seed` | 42 | the same question gives the same answer: reproducible tests and demo |
| `num_ctx` | 8192 | rules + 13 tool schemas (~2k tokens) + memory + 16 messages fit |
| `keep_alive` | 30m | the model stays in RAM between questions |

How the prompt is built: Ollama reuses the part of the prompt that is identical
to the previous call (its KV cache) and only processes the new tokens. Short notes
from the app ("answer in Spanish", "use a tool") are added at the *end* of the
conversation, never as an extra system message: the qwen2.5 template merges all
system messages into the first block, before the ~2,000 tokens of tool schemas,
so a late system message would change the start of the prompt. Notes at the end
are also followed better by a small model than rules at the top of a long prompt.

## Installation

```bash
# 1. Install Ollama (https://ollama.com) and pull the model(s)
ollama pull qwen2.5:3b
ollama pull llama3.2:3b   # optional, for comparison
ollama pull qwen3:4b      # optional, for comparison

# 2. Python dependencies (Python 3.10+)
pip install -r requirements.txt

# 3. Run
streamlit run app.py          # web interface
python cli.py --user alex     # or in the terminal
```

Use another model with `NEWCOMER_MODEL=llama3.2:3b` or the selector in the
sidebar. On a laptop with an NVIDIA GPU, follow `GPU_SETUP.md`.

## Tests

```bash
python -m pytest -q      # offline tests: memory, tools, robustness, every safety layer
python benchmark.py      # model comparison: first tool choice (needs Ollama)
python evaluate.py       # full agent on 21 cases: quality, off-topic, attacks (~20 min on CPU)
```

## Example conversation

> **you:** Hi! I'm Alex, I'm Mexican and I'm moving to Mechelen in February to study.
> *→ remember(name), remember(nationality), remember(destination_city)...*
> **you:** What do I have to do at the town hall when I arrive?
> *→ search_official("register address at town hall", Belgium, Mechelen)* (the nationality comes from memory; the official page is read automatically)
> **you:** Add that to my checklist. And where is the nearest pharmacy?
> *→ add_task(...) → find_places(pharmacy, "Mechelen, Belgium")*  (shown on the map)
> **you:** Tell me something curious about the city.
> *→ local_guide(Mechelen, history_and_curiosities)*

Next week, after "New chat", the agent still knows Alex, the city and the open
checklist items.

## Limitations

* Small local models on a CPU are slow (tens of seconds per answer) and sometimes
  pick the wrong tool; the benchmark shows how often.
* Paperwork rules depend on nationality and change often: the agent always gives
  the official link and tells the user to check with the authority.
* OpenStreetMap and Wikivoyage coverage depends on the city.
* No guard is perfect: the scope classifier still lets e.g. "tell me a joke"
  through (the agent's own rules then apply), and new jailbreak wordings may
  get past the input guard. The layers make an attack much harder, not impossible.
