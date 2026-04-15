#!/usr/bin/env python3
"""AI Trend Intelligence Agent — main orchestrator.

Usage:
    python main.py              # Full run: fetch → analyze → email
    python main.py --no-email   # Run without sending email (prints summary)
    python main.py --fetch-only # Only fetch and store, skip analysis
"""

import argparse
import sys
from datetime import datetime, timezone

# Ensure project root is on sys.path for imports
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import config
from utils.logger import log, log_error, get_error_summary, get_error_count
from fetchers.rss_fetcher import fetch_all_feeds
from fetchers.x_fetcher import fetch_x_accounts
from fetchers.wechat_fetcher import fetch_wechat_articles
from memory.vector_memory import classify_novelty, add_items
from reasoning.summarize import generate_daily_summary
from outputs.email import send_summary_email
from outputs.html_report import markdown_to_html


def run(send_email: bool = True, fetch_only: bool = False) -> None:
    """Execute a single agent run."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    log.info(f"\n{'='*60}")
    log.info(f"  AI Trend Intelligence Agent — {timestamp}")
    log.info(f"{'='*60}\n")

    # --- Step 1: Fetch from all sources ---
    log.info("[1/4] Fetching sources…")
    log.info("\n  --- RSS Feeds ---")
    items = fetch_all_feeds()
    log.info("\n  --- X (Twitter) Thought Leaders ---")
    items.extend(fetch_x_accounts())
    log.info("\n  --- WeChat Public Accounts ---")
    items.extend(fetch_wechat_articles())
    log.info(f"\n  Total items from all sources: {len(items)}")

    if not items:
        log.warning("No items fetched. Exiting.")
        return

    # --- Step 2: Novelty classification ---
    log.info("\n[2/4] Classifying novelty via vector memory…")
    try:
        items = classify_novelty(items)
    except Exception as exc:
        log_error("Embedding", "classify_novelty", "local model", str(exc))
        log.error("  Novelty classification failed — marking all items as novel")
        for item in items:
            item["novelty"] = "novel"
            item["similar_to"] = []
    novel_count = sum(1 for it in items if it.get("novelty") == "novel")
    recurring_count = len(items) - novel_count
    log.info(f"  Novel: {novel_count} | Recurring: {recurring_count}")

    # --- Step 3: Store in vector memory ---
    log.info("\n[3/4] Storing items in vector memory…")
    try:
        add_items(items)
    except Exception as exc:
        log_error("Memory", "add_items", str(config.FAISS_INDEX_PATH), str(exc))
        log.error("  Failed to store items in vector memory")

    if fetch_only:
        log.info("\n--fetch-only mode: skipping summary and email.")
        _log_run_summary()
        return

    # --- Step 4: Summarize and deliver ---
    log.info("\n[4/4] Generating daily summary…")
    try:
        summary = generate_daily_summary(items)
    except Exception as exc:
        log_error("LLM", "generate_daily_summary", config.LLM_MODEL_PATH, str(exc))
        log.error("  LLM summary generation failed")
        _log_run_summary()
        return

    log.info(f"\n{'—'*60}")
    log.info(summary)
    log.info(f"{'—'*60}\n")

    # Convert to styled HTML and save
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    html_report = markdown_to_html(summary, len(items))
    report_path = config.DATA_DIR / f"report_{date_str}.html"
    report_path.write_text(html_report, encoding="utf-8")
    log.info(f"  [File] Saved to {report_path}")

    if send_email:
        try:
            send_summary_email(html_report, len(items))
        except Exception as exc:
            log_error("Email", "send_summary_email", f"SMTP to {config.EMAIL_TO}", str(exc))
            log.info("  Report is still saved locally — see above.")
    else:
        log.info("  (--no-email flag set, skipping email delivery)")

    _log_run_summary()


def _log_run_summary() -> None:
    """Print and log a run-end summary including any errors."""
    errors = get_error_count()
    if errors:
        log.info(f"\n{'!'*60}")
        log.info(get_error_summary())
        log.info(f"{'!'*60}")
        log.info(f"\n  Error details saved to: {config.LOG_DIR}/errors_*.log")
    else:
        log.info("\n  No errors during this run.")
    log.info("\nDone.")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Trend Intelligence Agent")
    parser.add_argument(
        "--no-email", action="store_true", help="Skip sending email"
    )
    parser.add_argument(
        "--fetch-only", action="store_true", help="Only fetch and store, skip analysis"
    )
    args = parser.parse_args()

    run(send_email=not args.no_email, fetch_only=args.fetch_only)


if __name__ == "__main__":
    main()
