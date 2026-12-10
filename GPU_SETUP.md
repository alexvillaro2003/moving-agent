# Running Newcomer on a laptop with an NVIDIA GPU

Tested target: Lenovo laptop, GeForce RTX 4060 (8 GB), Intel i7 13th gen, 16 GB RAM,
Windows. With 8 GB of video memory even a 7–8B model fits completely on the GPU.
On single questions qwen2.5:3b scored best (`results/gpu/model_comparison.md`), but in
longer real conversations it invented places and lost the thread, while **qwen3:8b**
stayed grounded (`results/gpu/conversation_check.md`). With two small fixes qwen3:8b
scores 43/44 end to end, so it is the default on this laptop (~10 s per answer).
See README, "On a GPU laptop".

## 1. Install (once, ~20 min, mostly downloads)

1. **NVIDIA driver**: update it with the NVIDIA App or GeForce Experience.
2. **Ollama**: https://ollama.com/download (Windows installer). It detects the GPU itself.
3. **Python 3.10+** (tick "Add python.exe to PATH") and **Git**.
4. The project:
   ```powershell
   git clone https://github.com/alexvillaro2003/moving-agent.git
   cd moving-agent
   python -m pip install -r requirements.txt
   ```
5. Models (~4.7 + 5.2 + 1.9 GB):
   ```powershell
   ollama pull qwen2.5:7b
   ollama pull qwen3:8b
   ollama pull qwen2.5:3b
   ```

## 2. Check that the GPU is used

```powershell
ollama run qwen3:8b "hi"
ollama ps
```

The `PROCESSOR` column must say **100% GPU** (qwen3:8b and qwen2.5:7b fit completely in 8 GB). If it says CPU or a split like
`40%/60% CPU/GPU`: update the driver, close other programs that use the GPU
(games, browsers with many tabs), and **plug the laptop in** — on battery a laptop
GPU runs much slower.

## 3. Compare the models on this machine (~15–25 min)

```powershell
python compare_models.py
```

It pulls missing models, checks the GPU share, and runs the benchmark, the scope
classifier test and the full 44-case evaluation for each model. The summary goes
to `results/model_comparison.md`. Pick the model with the best end-to-end score
that answers fast enough and put it first in `PREFERRED_MODELS` in `config.py`
(today: `qwen3:8b`, see `results/gpu/conversation_check.md` for why). Move the results to `results/gpu/` so they do not replace
the CPU results in `results/`.

Quick version (skips the long evaluation): `python compare_models.py --quick`.

## 4. Run the app

```powershell
python -m streamlit run app.py
```

The app picks the first installed model from `PREFERRED_MODELS` (`qwen3:8b`, then
`qwen2.5:3b`) and loads it while the page opens. The model can be changed
in the sidebar.

## Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognised | use `python -m streamlit run app.py` |
| "could not reach Ollama" | open the Ollama app (tray icon) or run `ollama serve` |
| Very slow answers | `ollama ps`: the model must be 100% GPU; plug the laptop in |
| A place question takes 20 to 50 s | new OpenStreetMap or web searches; ask the demo questions once beforehand (cached for 7 days) |
| Web search returns nothing | the free search engine limits requests: wait a minute; answers are cached for 7 days, so ask the demo questions once beforehand |
