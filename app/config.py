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

# Input and loop limits (cheap protection against abuse and runaway cost).
MAX_MESSAGE_CHARS = 500
MAX_AGENT_STEPS = 5
MAX_TOOL_QUERY_CHARS = 80
MAX_SEARCH_RESULTS = 5
MAX_QUANTITY = 10_000
