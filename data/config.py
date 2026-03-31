"""
Shared configuration and utility functions for all scrapers.
"""

import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

# ── Paths ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# ── Helpers ──────────────────────────────────────────────────
def save_json(data: list | dict, path: Path) -> None:
    """Save data as pretty-printed JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    get_logger("utils").info(f"Saved {len(data) if isinstance(data, list) else 1} records → {path}")


def load_json(path: Path) -> list | dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rate_limit_sleep(seconds: float = 1.0) -> None:
    """Simple rate limiter — sleep between API calls."""
    time.sleep(seconds)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Unified schema ───────────────────────────────────────────
def make_record(
    source: str,
    date: str,
    event_type: str,
    title: str,
    text: str,
    ai_system: str = "unknown",
    risk_category: str = "unclassified",
    severity: int | None = None,
    url: str = "",
    metadata: dict | None = None,
) -> dict:
    """Create a record in the unified schema used across all sources."""
    return {
        "source": source,
        "date": date,
        "event_type": event_type,
        "title": title,
        "text": text,
        "ai_system": ai_system,
        "risk_category": risk_category,
        "severity": severity,
        "url": url,
        "metadata": metadata or {},
        "scraped_at": utc_now_iso(),
    }
