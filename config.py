"""Central configuration for the Newcomer agent."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
MEMORY_DB = DATA_DIR / "memory.db"

DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

# Model chosen after running benchmark.py (see README, "Model choice").
DEFAULT_MODEL = os.getenv("NEWCOMER_MODEL", "qwen2.5:3b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Context window and sampling. A low temperature keeps tool calls stable.
NUM_CTX = 8192
TEMPERATURE = 0.2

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
