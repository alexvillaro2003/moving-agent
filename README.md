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
| `find_places` | 27 categories of useful places near a city or address (supermarket, pharmacy, town hall, doctor, phone shop, coworking...) with distance, address, opening hours | OpenStreetMap (Nominatim + Overpass) |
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
               Ollama model (qwen2.5:3b) ──tool call──► ToolBox ──► public APIs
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
* `benchmark.py` — model comparison (see below).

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
| **qwen2.5:3b** (chosen) | 10/10 | 10/10 | 15.1 s | 5.6 |
| llama3.2:3b | 10/10 | 10/10 | 16.6 s | 4.5 |
| qwen3:4b (thinking off) | 10/10 | 10/10 | 258 s | 3.0 |

*qwen3:4b was measured with the first version of the prompt; it was too slow
to re-run on our laptop.*

With our **first prompt**, qwen2.5:3b scored 9/10 and llama3.2:3b 7/10: both
sent "emergency number" to the web search instead of `country_facts`, and
llama ignored "remember that I'm vegetarian" and the curiosities question. We
fixed this by improving the tool descriptions, and both now get 10/10.

**Why qwen2.5:3b:** it is just as accurate as the bigger qwen3:4b but more than
10 times faster on a CPU, and it was the most reliable in the first round and in
our multi-turn tests (chaining `search_official` → `add_task`). On a machine with a
GPU, qwen3:4b or qwen2.5:7b would be the next step.

What we learned from testing small models, and how we compensated:

* They tend to answer from their own (often wrong) knowledge, e.g. a
  "Mediterranean climate" for Belgium. **Guardrail:** if the model writes a long
  answer without having used any tool, the loop asks it once more, with a short
  list of which tool goes with which kind of question.
* They rarely chain two tools. **Fix:** `search_official` reads the best official
  page itself and returns its text along with the links.
* They forget context, e.g. searching "as EU citizen" for a Mexican user. **Fix:**
  the tool adds the nationality from memory to the search.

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
sidebar.

## Tests

```bash
python -m pytest -q      # offline tests: memory, tool plumbing, robustness
python benchmark.py      # model comparison (needs Ollama)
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
