"""RSS feed fetcher for AI trend sources."""

import html
import re
from datetime import datetime, timezone

import feedparser

from config import RSS_FEEDS, MAX_ITEMS_PER_FEED


def _clean_html(raw: str) -> str:
    """Strip HTML tags and decode entities."""
    text = re.sub(r"<[^>]+>", "", raw)
    return html.unescape(text).strip()


def _parse_date(entry: dict) -> str:
    """Extract a publication date string from a feed entry."""
    for field in ("published_parsed", "updated_parsed"):
        parsed = entry.get(field)
        if parsed:
            try:
                dt = datetime(*parsed[:6], tzinfo=timezone.utc)
                return dt.strftime("%Y-%m-%d")
            except Exception:
                pass
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _parse_entry(entry: dict, feed_name: str, category: str) -> dict:
    """Convert a single feed entry into a normalized item dict."""
    title = entry.get("title", "").strip()
    link = entry.get("link", "")
    summary_raw = entry.get("summary", "") or entry.get("description", "")
    summary = _clean_html(summary_raw)[:1000]  # cap length
    date = _parse_date(entry)

    return {
        "title": title,
        "summary": summary,
        "link": link,
        "date": date,
        "source": feed_name,
        "category": category,
    }


def fetch_all_feeds() -> list[dict]:
    """Fetch and parse all configured RSS feeds. Returns a list of item dicts."""
    all_items: list[dict] = []

    for feed_cfg in RSS_FEEDS:
        name = feed_cfg["name"]
        url = feed_cfg["url"]
        category = feed_cfg["category"]

        try:
            feed = feedparser.parse(url)
            entries = feed.entries[:MAX_ITEMS_PER_FEED]
            for entry in entries:
                item = _parse_entry(entry, name, category)
                if item["title"]:  # skip empty titles
                    all_items.append(item)
            print(f"  [RSS] {name}: fetched {len(entries)} items")
        except Exception as exc:
            print(f"  [RSS] {name}: ERROR — {exc}")

    print(f"  [RSS] Total items fetched: {len(all_items)}")
    return all_items
