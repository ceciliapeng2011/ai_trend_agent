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
from fetchers.rss_fetcher import fetch_all_feeds
from memory.vector_memory import classify_novelty, add_items
from reasoning.summarize import generate_daily_summary
from outputs.email import send_summary_email
from outputs.html_report import markdown_to_html


def run(send_email: bool = True, fetch_only: bool = False) -> None:
    """Execute a single agent run."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"\n{'='*60}")
    print(f"  AI Trend Intelligence Agent — {timestamp}")
    print(f"{'='*60}\n")

    # --- Step 1: Fetch ---
    print("[1/4] Fetching RSS feeds…")
    items = fetch_all_feeds()

    if not items:
        print("\nNo items fetched. Exiting.")
        return

    # --- Step 2: Novelty classification ---
    print("\n[2/4] Classifying novelty via vector memory…")
    items = classify_novelty(items)
    novel_count = sum(1 for it in items if it.get("novelty") == "novel")
    recurring_count = len(items) - novel_count
    print(f"  Novel: {novel_count} | Recurring: {recurring_count}")

    # --- Step 3: Store in vector memory ---
    print("\n[3/4] Storing items in vector memory…")
    add_items(items)

    if fetch_only:
        print("\n--fetch-only mode: skipping summary and email.")
        return

    # --- Step 4: Summarize and deliver ---
    print("\n[4/4] Generating daily summary…")
    summary = generate_daily_summary(items)

    print(f"\n{'—'*60}")
    print(summary)
    print(f"{'—'*60}\n")

    # Convert to styled HTML and save
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    html_report = markdown_to_html(summary, len(items))
    report_path = config.DATA_DIR / f"report_{date_str}.html"
    report_path.write_text(html_report, encoding="utf-8")
    print(f"  [File] Saved to {report_path}")

    if send_email:
        try:
            send_summary_email(html_report, len(items))
        except Exception as exc:
            print(f"  [Email] Failed to send: {exc}")
            print("  Report is still saved locally — see above.")
    else:
        print("  (--no-email flag set, skipping email delivery)")

    print("\nDone.")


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
