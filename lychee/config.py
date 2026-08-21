"""Central configuration for Lychee."""

import os
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "lychee.db"
ENV_FILE = PROJECT_ROOT / ".env"

# Ensure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ─── Load .env if present (Zero-dependency parser) ───────────────────────────

if ENV_FILE.exists():
    try:
        with open(ENV_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    if key and key not in os.environ:
                        os.environ[key] = val
    except Exception:
        pass


# ─── Optional LLM Settings ───────────────────────────────────────────────────

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")


# ─── UIA Executor Settings ───────────────────────────────────────────────────

# How long to wait (seconds) for a window to appear after launching an app
APP_LAUNCH_TIMEOUT = 10

# How long to wait (seconds) for an element to become available
ELEMENT_WAIT_TIMEOUT = 5

# Delay (seconds) between sequential actions in a compound command
ACTION_DELAY = 0.5


# ─── Verification Settings ───────────────────────────────────────────────────

# How long to wait (seconds) for state to settle after an action
VERIFY_SETTLE_TIME = 1.0

# Whether to use "contains" check (True) or exact match (False) for text verification
VERIFY_TEXT_CONTAINS = True


# ─── Logging Settings ────────────────────────────────────────────────────────

# SQLite journal mode — WAL is safer for concurrent reads (dashboard + main)
SQLITE_JOURNAL_MODE = "WAL"


# ─── Mining Settings ─────────────────────────────────────────────────────────

# Minimum support threshold for Apriori/FP-Growth
MIN_SUPPORT = 0.3

# Minimum confidence threshold for association rules
MIN_CONFIDENCE = 0.7
