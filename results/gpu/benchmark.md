# Model benchmark

10 questions; the model must pick the right tool on its first try.
Hardware: laptop CPU only (Intel i5-10210U, 16 GB RAM, no GPU).

| Model | Right tool | Valid arguments | Avg. latency (s) | Tokens/s |
|---|---|---|---|---|
| qwen2.5:3b | 10/10 | 10/10 | 0.5 | 71.4 |
| llama3.2:3b | 10/10 | 10/10 | 16.6 | 4.5 |
| qwen3:4b | 10/10 | 10/10 | 258.0 | 3.0 |
| qwen2.5:7b | 8/10 | 8/10 | 1.8 | 37.4 |
| qwen3:8b | 10/10 | 10/10 | 1.1 | 34.5 |

## Mistakes

- **qwen2.5:7b** - "What number do I call in an emergency here?": expected `country_facts`, got `no tool`
- **qwen2.5:7b** - "By the way, I'm vegetarian, keep that in mind.": expected `remember`, got `no tool`
