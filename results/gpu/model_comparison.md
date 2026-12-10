Lenovo, RTX 4060 8 GB, i7 13th gen, 16 GB RAM

# Model comparison on a GPU laptop

Machine: Intel64 Family 6 Model 186 Stepping 2, GenuineIntel, Windows. Run with `python compare_models.py`.

| Model | In GPU memory | Right tool (benchmark) | Avg. tool decision (s) | Tokens/s | End-to-end cases | Avg. s per case |
|---|---|---|---|---|---|---|
| qwen2.5:7b | 100% | 8/10 | 1.8 | 37.4 | 32/37 | 8.4 |
| qwen3:8b | 100% | 10/10 | 1.1 | 34.5 | 34/37 | 8.9 |
| qwen2.5:3b | 100% | 10/10 | 0.5 | 71.4 | 37/37 | 5.5 |

Scope classifier per model: `results/scope_check_<model>.md`.
Failed end-to-end cases: `results/evaluation.md`.
