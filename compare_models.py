"""One command to test and compare models on a machine (e.g. a laptop with a GPU).

    python compare_models.py                       # qwen2.5:7b, qwen3:8b, qwen2.5:3b
    python compare_models.py --models qwen2.5:7b   # just one
    python compare_models.py --quick               # skip the long end-to-end run

For every model it:
1. pulls the model if it is missing,
2. checks how much of it runs on the GPU (`ollama ps`),
3. runs benchmark.py (first tool choice, 10 questions),
4. runs evaluate.py --scope (scope classifier, 24 messages),
5. runs evaluate.py (full agent, 29 cases) unless --quick,
and writes a summary to results/model_comparison.md.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import ollama

from config import OLLAMA_HOST

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
DEFAULT_MODELS = ["qwen2.5:7b", "qwen3:8b", "qwen2.5:3b"]


def run(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    return subprocess.run([sys.executable, *cmd], cwd=ROOT).returncode


def gpu_share(client, model):
    """Load the model and return the % of it that sits in video memory."""
    client.chat(model=model, messages=[{"role": "user", "content": "hi"}],
                options={"num_predict": 1, "num_ctx": 8192}, keep_alive="30m")
    for m in client.ps().models:
        if m.model == model and m.size:
            return round(100 * (m.size_vram or 0) / m.size)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--quick", action="store_true", help="skip the full evaluation")
    args = parser.parse_args()

    client = ollama.Client(host=OLLAMA_HOST)
    try:
        installed = {m.model for m in client.list().models}
    except Exception as exc:
        sys.exit(f"Ollama is not running at {OLLAMA_HOST}: {exc}")

    summary = []
    for model in args.models:
        print(f"\n================ {model} ================", flush=True)
        if model not in installed:
            print(f"Pulling {model} (a few GB, this can take a while)...", flush=True)
            client.pull(model)
        gpu = gpu_share(client, model)
        print(f"{model}: {gpu}% in GPU memory", flush=True)
        start = time.time()
        run(["benchmark.py", "--models", model])
        run(["evaluate.py", "--scope", "--model", model])
        scope = (RESULTS / "scope_check.md").read_text(encoding="utf-8")
        (RESULTS / f"scope_check_{model.replace(':', '_')}.md").write_text(scope, encoding="utf-8")
        if not args.quick:
            run(["evaluate.py", "--model", model, "--label", f"{model} GPU"])
        summary.append((model, gpu, time.time() - start))

    bench = json.loads((RESULTS / "benchmark.json").read_text(encoding="utf-8"))
    evaluation = {}
    if (RESULTS / "evaluation.json").exists():
        evaluation = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    lines = [
        "# Model comparison on a GPU laptop",
        "",
        f"Machine: {platform.processor() or platform.machine()}, {platform.system()}. "
        "Run with `python compare_models.py`.",
        "",
        "| Model | In GPU memory | Right tool (benchmark) | Avg. tool decision (s) | Tokens/s | End-to-end cases | Avg. s per case |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, gpu, _ in summary:
        rows = bench.get(model, [])
        ok = [r for r in rows if "error" not in r]
        acc = f"{sum(r['correct'] for r in ok)}/{len(rows)}" if rows else "-"
        lat = f"{sum(r['seconds'] for r in ok) / max(len(ok), 1):.1f}" if ok else "-"
        tps = f"{sum(r['tokens_per_s'] for r in ok) / max(len(ok), 1):.1f}" if ok else "-"
        cases = evaluation.get(f"{model} GPU", {}).get("cases", [])
        e2e = f"{sum(c['passed'] for c in cases)}/{len(cases)}" if cases else "-"
        avg = f"{sum(c['seconds'] for c in cases) / len(cases):.1f}" if cases else "-"
        lines.append(f"| {model} | {gpu}% | {acc} | {lat} | {tps} | {e2e} | {avg} |")
    lines += ["", "Scope classifier per model: `results/scope_check_<model>.md`.",
              "Failed end-to-end cases: `results/evaluation.md`."]
    (RESULTS / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
