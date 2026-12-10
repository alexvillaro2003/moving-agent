# Conversation check (RTX 4060)

`evaluate.py` sends one or two messages per case. Real chats are longer and full of
vague follow-ups ("ok", "yes please", "vale, gracias"), and there the 3B model broke
down: it invented places, copied its own earlier answers and stopped calling tools.

So we replayed the same 3 conversations (Toledo, Berlin with vague replies, Lisbon in
Spanish: 39 user turns) with each model, on the same code.

| Model | Turns answered from a real tool | Invented places or placeholders | Typical time per turn |
|---|---|---|---|
| qwen2.5:3b | 12/39 | many ("Gimnasio El Cid", "[Name]", "Mercado de la Cerveza", lists of shops "address not provided") | 1 to 4 s |
| qwen2.5:7b | 21/39 | some; also promised to search without searching and repeated answers | ~5 s (max 51 s) |
| **qwen3:8b** | **27/39** | **none seen** | ~10 s (max 56 s) |

During the 3B run OpenStreetMap was overloaded for a while; instead of saying so, the
3B model listed shops that the tool never returned. qwen3:8b said "there is no
Mercadona in Lisbon" and listed real supermarkets instead.

Two fixes were needed for qwen3:8b: it often said "I've noted that" without calling
`remember`, so the app now asks once when a message tells facts about the user, and it
promised "let me look up some options" without searching, which is now caught like an
answer without a tool. Result: 43/44 on `evaluate.py` (`evaluation_qwen3_8b.md`).
