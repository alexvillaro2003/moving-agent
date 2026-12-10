"""Terminal chat with the Newcomer agent.

    python cli.py                     # default model and user
    python cli.py --model llama3.2:3b --user yoel

Commands inside the chat:
    /memory   show what the agent remembers about you
    /tasks    show your moving checklist
    /new      start a new conversation (long-term memory is kept)
    /reset    erase all memory of this user
    /quit     save a summary of the conversation and leave
"""

import argparse
import sys

import ollama

from config import OLLAMA_HOST, pick_model
from newcomer.agent import NewcomerAgent

# Windows consoles default to cp1252; make accents and emoji printable.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GREY, CYAN, GREEN, RESET = "\033[90m", "\033[96m", "\033[92m", "\033[0m"


def show_tool(event) -> None:
    args = ", ".join(f"{k}={v!r}" for k, v in event.arguments.items())
    print(f"{GREY}  -> {event.name}({args})  [{event.seconds:.1f}s]{RESET}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Newcomer - moving abroad assistant")
    parser.add_argument("--model", default=None, help="default: best installed model")
    parser.add_argument("--user", default="default")
    args = parser.parse_args()
    if not args.model:
        try:
            installed = [m.model for m in ollama.Client(host=OLLAMA_HOST).list().models]
        except Exception:
            installed = []
        args.model = pick_model(installed)

    agent = NewcomerAgent(model=args.model, user_id=args.user)
    print(f"{CYAN}Newcomer{RESET} - your assistant for moving abroad "
          f"(model {args.model}, user '{args.user}').")
    print("Type /quit to leave, /memory or /tasks to see what I keep.\n")

    while True:
        try:
            text = input(f"{GREEN}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            text = "/quit"
        if not text:
            continue
        if text == "/quit":
            summary = agent.summarize_session()
            if summary:
                print(f"{GREY}Saved to memory: {summary}{RESET}")
            print("Good luck with the move!")
            break
        if text == "/memory":
            print(agent.memory.as_prompt(), "\n")
            continue
        if text == "/tasks":
            print(agent.toolbox.list_tasks(), "\n")
            continue
        if text == "/new":
            agent.summarize_session()
            agent.reset_conversation()
            print("New conversation started.\n")
            continue
        if text == "/reset":
            agent.memory.reset()
            agent.reset_conversation()
            print("All memory erased.\n")
            continue

        reply = agent.ask(text, on_tool=show_tool)
        print(f"{CYAN}newcomer>{RESET} {reply.text}")
        print(f"{GREY}  ({reply.seconds:.1f}s){RESET}\n")


if __name__ == "__main__":
    main()
