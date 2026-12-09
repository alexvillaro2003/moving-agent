# Demo script — Friday 11/12, 10:00 (15 minutes)

## Before the slot (at least 10 minutes before)

1. Start Ollama and **warm up the model** (the first answer on a cold model takes
   more than a minute; once loaded it is much faster):
   ```
   ollama run qwen2.5:3b "hi"
   ```
2. `streamlit run app.py`, user **demo**. Click "Forget me" so you start clean.
3. Ask the demo questions once to **fill the cache** (places, guide and search are
   cached for 7 days, so the live demo does not depend on the Wi-Fi). Then click
   "Forget me" again.
4. Keep `python cli.py` in a second terminal as a backup.

## Live (≈ 8 min of demo, the rest for explanation and questions)

| # | Type this | Shows |
|---|---|---|
| 1 | *Hi! I'm Alex, I'm Mexican and I'm moving to Mechelen in February to study at Thomas More.* | `remember` → the sidebar "What I remember" fills in |
| 2 | *Where is the nearest supermarket?* | `find_places` → real OpenStreetMap results on the **map**; it did not ask for the city (memory) |
| 3 | *What do I have to do at the town hall when I arrive?* | `search_official` → official Belgian sites first, nationality from memory |
| 4 | *Yes, add it to my list.* | `add_task` → appears in the checklist |
| 5 | *What number do I call in an emergency?* | `country_facts` (Wikidata) |
| 6 | *Tell me a curiosity about the city.* | `local_guide` (Wikivoyage) |
| 7 | Click **New chat**, then: *What do I still have to do?* | long-term memory: it knows Alex, the city and the open task |
| 8 | (optional) switch user, *I'm moving to Lisbon, where is a pharmacy?* | same agent, another country, no documents written |

## Points to explain

* Why tools instead of documents per country (scales to any city, always current).
* Memory: profile + checklist + summaries of earlier chats, all in the system prompt.
* Model choice: `results/benchmark.md` (accuracy against speed on a CPU).
* Robustness: tool errors go back to the model, cached APIs, Overpass mirrors,
  web-search fallbacks, a limit on tool rounds, and a guardrail when the model
  answers without a tool.
