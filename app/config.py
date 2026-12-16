"""Central settings. Everything can be overridden with environment variables."""
import os
from pathlib import Path

try:  # optional: load a local .env file if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "shop.db"

# Model used when SHOP_AGENT_LLM=anthropic. Change it in .env to try another model.
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

# Model used when SHOP_AGENT_LLM=gemini (needs GEMINI_API_KEY; free tier works).
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Input and loop limits (cheap protection against abuse and runaway cost).
MAX_MESSAGE_CHARS = 500
MAX_AGENT_STEPS = 5
MAX_TOOL_QUERY_CHARS = 80
MAX_SEARCH_RESULTS = 5
MAX_QUANTITY = 10_000

# Multi-turn history, per (business_id, session_id).
MAX_HISTORY_TURNS = 4        # one turn = a customer message and the reply
MAX_HISTORY_CHARS = 2000     # all history sent to the model; oldest turns are dropped first
MAX_TURN_CHARS = 600         # each stored message or reply is cut to this
MAX_SESSION_ID_CHARS = 64
