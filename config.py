"""Central configuration for the Newcomer agent."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
MEMORY_DB = DATA_DIR / "memory.db"

DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

# Model choice (see results/gpu/): on single questions qwen2.5:3b won, but in
# longer real chats it invented places and lost the thread, while qwen3:8b
# stayed grounded (results/gpu/conversation_check.md) and scores 43/44 on
# evaluate.py. The first installed one is used, so a CPU-only laptop without
# qwen3:8b still gets the fast 3B model; NEWCOMER_MODEL=... forces a model.
PREFERRED_MODELS = ["qwen3:8b", "qwen2.5:3b", "qwen2.5:7b"]
DEFAULT_MODEL = os.getenv("NEWCOMER_MODEL", "qwen3:8b")


def pick_model(installed: list) -> str:
    """The model to use, given the names `ollama list` reports."""
    if os.getenv("NEWCOMER_MODEL"):
        return os.environ["NEWCOMER_MODEL"]
    for model in PREFERRED_MODELS:
        if model in installed:
            return model
    return DEFAULT_MODEL


OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Context window and sampling. A low temperature keeps tool calls stable.
NUM_CTX = 8192
TEMPERATURE = 0.2

# Options sent to Ollama on every call (see README, "Tuning the model").
MODEL_OPTIONS = {
    "num_ctx": NUM_CTX,        # rules + tool schemas + memory + history fit easily
    "temperature": TEMPERATURE,
    "top_p": 0.9,              # cut the unlikely tail of tokens
    "repeat_penalty": 1.05,    # small models sometimes loop on lists
    "num_predict": 450,        # ~300 words max: answers stay short and fast
    "seed": 42,                # same question -> same answer (reproducible demo)
}

# Agent loop limits: protect the demo against endless tool loops.
MAX_TOOL_ROUNDS = 5
MAX_TOOL_OUTPUT_CHARS = 2500
MAX_HISTORY_MESSAGES = 16

# Public APIs ask for an identifying User-Agent (Nominatim policy).
USER_AGENT = "NewcomerAgent/1.0 (Thomas More student project)"
HTTP_TIMEOUT = 20

# Cache lifetime of API answers, in hours. The cache also lets the demo
# keep working when the network is slow.
CACHE_TTL_HOURS = 24 * 7
