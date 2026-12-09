"""Compare local models for this agent.

For every model and every test question, the agent gets the same system
prompt and tools, with a fixed user profile in memory. We measure:

* tool accuracy - did the model call the expected tool?
* argument quality - were the required arguments present?
* latency - seconds until the model's decision
* speed - generated tokens per second

    python benchmark.py                              # all models below
    python benchmark.py --models qwen2.5:3b qwen3:4b

Results are written to results/benchmark.md and results/benchmark.json.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

from newcomer.agent import NewcomerAgent
from newcomer.memory import Memory
from newcomer.tools import ToolBox

MODELS = ["qwen2.5:3b", "llama3.2:3b", "qwen3:4b"]

# (question, expected tool)
CASES = [
    ("Where can I buy groceries close to my place?", "find_places"),
    ("What number do I call in an emergency here?", "country_facts"),
    ("How do I register my address at the town hall as a foreigner?", "search_official"),
    ("By the way, I'm vegetarian, keep that in mind.", "remember"),
    ("Are there public holidays coming up when shops will be closed?", "public_holidays"),
    ("Tell me some curiosities about the history of my new city.", "local_guide"),
    ("How much is 50 euros in Mexican pesos?", "convert_currency"),
    ("Do I need an umbrella this week?", "weather_forecast"),
    ("Add 'open a Belgian bank account' to my to-do list.", "add_task"),
    ("I need a pharmacy, any near me?", "find_places"),
]

PROFILE = {
    "name": "Alex",
    "nationality": "Mexican",
    "destination_city": "Mechelen",
    "destination_country": "Belgium",
    "reason_for_moving": "studies at Thomas More",
}


def make_agent(model: str) -> NewcomerAgent:
    agent = NewcomerAgent(model=model, user_id="benchmark")
    # Use a throw-away database so the benchmark never touches real memory.
    agent.memory = Memory("benchmark", db_path=Path(tempfile.mkdtemp()) / "bench.db")
    for key, value in PROFILE.items():
        agent.memory.remember(key, value)
    agent.toolbox = ToolBox(agent.memory)
    agent.functions = agent.toolbox.functions()
    return agent


def run_case(agent: NewcomerAgent, question: str, expected: str) -> dict:
    messages = agent.base_messages() + [{"role": "user", "content": question}]
    start = time.time()
    try:
        response = agent._chat(messages)
    except Exception as exc:
        return {"question": question, "expected": expected, "error": str(exc)}
    seconds = time.time() - start
    calls = response.message.tool_calls or []
    names = [c.function.name for c in calls]
    schema = {s["function"]["name"]: s for s in agent.schemas}
    args_ok = all(
        set(schema[c.function.name]["function"]["parameters"]["required"])
        <= set(c.function.arguments or {})
        for c in calls
        if c.function.name in schema
    )
    eval_s = (response.eval_duration or 1) / 1e9
    return {
        "question": question,
        "expected": expected,
        "called": names,
        "arguments": [dict(c.function.arguments or {}) for c in calls],
        "correct": expected in names,
        "args_ok": bool(calls) and args_ok,
        "seconds": round(seconds, 1),
        "tokens_per_s": round((response.eval_count or 0) / eval_s, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    # Keep earlier results of models that are not re-run this time.
    json_path = out_dir / "benchmark.json"
    report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    for model in args.models:
        agent = make_agent(model)
        print(f"\n=== {model} ===")
        agent._chat([{"role": "user", "content": "hi"}], use_tools=False)  # warm-up
        rows = []
        for question, expected in CASES:
            row = run_case(agent, question, expected)
            rows.append(row)
            mark = "OK " if row.get("correct") else "XX "
            print(f"{mark}{row.get('seconds', '-')}s  {question}  ->  {row.get('called', row.get('error'))}")
        report[model] = rows
        (out_dir / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Model benchmark",
        "",
        f"{len(CASES)} questions; the model must pick the right tool on its first try.",
        "Hardware: laptop CPU only (Intel i5-10210U, 16 GB RAM, no GPU).",
        "",
        "| Model | Right tool | Valid arguments | Avg. latency (s) | Tokens/s |",
        "|---|---|---|---|---|",
    ]
    for model, rows in report.items():
        ok = [r for r in rows if "error" not in r]
        n = len(rows)
        acc = sum(r["correct"] for r in ok)
        valid = sum(r["args_ok"] for r in ok)
        lat = sum(r["seconds"] for r in ok) / max(len(ok), 1)
        tps = sum(r["tokens_per_s"] for r in ok) / max(len(ok), 1)
        lines.append(f"| {model} | {acc}/{n} | {valid}/{n} | {lat:.1f} | {tps:.1f} |")
    lines += ["", "## Mistakes", ""]
    for model, rows in report.items():
        for r in rows:
            if not r.get("correct"):
                lines.append(
                    f"- **{model}** - \"{r['question']}\": expected `{r['expected']}`, "
                    f"got `{r.get('called') or r.get('error') or 'no tool'}`"
                )
    (out_dir / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
