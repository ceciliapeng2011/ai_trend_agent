"""Centralized logging for the AI Trend Intelligence Agent.

Provides:
- Console + file logging for the full run (logs/agent_YYYY-MM-DD.log)
- Separate error report for failures (logs/errors_YYYY-MM-DD.log)

Usage:
    from utils.logger import log, log_error, get_error_summary

    log.info("Fetched 120 items")
    log_error("RSS", "arXiv cs.AI", "https://rss.arxiv.org/...", "Connection timeout")
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import config

_date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

# ── Main logger (console + file) ──

log = logging.getLogger("agent")
log.setLevel(logging.DEBUG)

# Console: INFO and above
_console = logging.StreamHandler()
_console.setLevel(logging.INFO)
_console.setFormatter(logging.Formatter("%(message)s"))
log.addHandler(_console)

# File: DEBUG and above (full trace)
_log_file = config.LOG_DIR / f"agent_{_date_str}.log"
_file_handler = logging.FileHandler(_log_file, encoding="utf-8")
_file_handler.setLevel(logging.DEBUG)
_file_handler.setFormatter(
    logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
)
log.addHandler(_file_handler)

# ── Error report (separate file for failures) ──

_error_file = config.LOG_DIR / f"errors_{_date_str}.log"
_errors: list[dict] = []


def log_error(source_type: str, source_name: str, url: str, reason: str) -> None:
    """Record a fetch/processing failure to both the main log and the error report.

    Args:
        source_type: "RSS", "X", "WeChat", "LLM", "Email", etc.
        source_name: Human-readable name (e.g. "arXiv cs.AI", "@karpathy").
        url: The URL or endpoint that failed.
        reason: Error message / exception string.
    """
    entry = {
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "type": source_type,
        "source": source_name,
        "url": url,
        "reason": reason,
    }
    _errors.append(entry)
    log.warning(f"[{source_type}] FAIL  {source_name}: {reason}")

    # Append to error file immediately (one JSON line per error)
    with open(_error_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def get_error_summary() -> str:
    """Return a human-readable summary of all errors in this run."""
    if not _errors:
        return ""
    lines = [f"=== FAILURES ({len(_errors)}) ==="]
    for e in _errors:
        lines.append(f"  [{e['type']}] {e['source']}")
        lines.append(f"    URL: {e['url']}")
        lines.append(f"    Reason: {e['reason']}")
    return "\n".join(lines)


def get_error_count() -> int:
    return len(_errors)
