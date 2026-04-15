"""X (Twitter) thought-leader fetcher via syndication embed endpoint.

Falls back gracefully when X is unreachable (e.g. corporate proxy blocks).
Requires no API key — uses the public syndication timeline endpoint.
"""

import re
from datetime import datetime, timezone

import requests

from config import MAX_ITEMS_PER_FEED
from utils.logger import log, log_error

# AI thought leaders to track
X_ACCOUNTS = [
    # LLM / foundation research
    {"handle": "karpathy",    "name": "Andrej Karpathy",  "tags": "LLM, training, inference"},
    {"handle": "ylecun",      "name": "Yann LeCun",       "tags": "self-supervised, JEPA, research direction"},
    {"handle": "iaborat",     "name": "Ilya Sutskever",   "tags": "rare signal, research philosophy"},
    # Agents / reasoning
    {"handle": "jerryjliu0",  "name": "Jerry Liu",        "tags": "LlamaIndex, RAG, agents"},
    {"handle": "hwchase17",   "name": "Harrison Chase",   "tags": "LangChain, agent abstraction"},
    {"handle": "ShunyuYao12", "name": "Shunyu Yao",       "tags": "ReAct, Tree-of-Thought, reasoning"},
    # Inference / systems
    {"handle": "tri_dao",     "name": "Tri Dao",          "tags": "FlashAttention, KV cache, GPU efficiency"},
    # Chips / infra
    {"handle": "jimkeller_",  "name": "Jim Keller",       "tags": "chip architecture, compute trends"},
]

_SYNDICATION_URL = "https://syndication.twitter.com/srv/timeline-profile/screen-name/{handle}"
_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}


def _parse_syndication_html(html: str, account: dict) -> list[dict]:
    """Extract tweets from the syndication HTML response."""
    items = []
    tweet_blocks = re.findall(
        r'<div[^>]*class="[^"]*timeline-Tweet[^"]*"[^>]*>(.*?)</div>\s*</div>\s*</div>',
        html, re.DOTALL,
    )
    if not tweet_blocks:
        tweet_blocks = re.findall(r'<p[^>]*>(.*?)</p>', html, re.DOTALL)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    seen_texts = set()

    for block in tweet_blocks[:MAX_ITEMS_PER_FEED]:
        text = re.sub(r"<[^>]+>", "", block).strip()
        text = re.sub(r"\s+", " ", text)
        if len(text) < 20 or text in seen_texts:
            continue
        seen_texts.add(text)
        items.append({
            "title": f"@{account['handle']}: {text[:120]}",
            "summary": text[:500],
            "link": f"https://x.com/{account['handle']}",
            "date": today,
            "source": f"X: {account['name']}",
            "category": "influencer",
        })

    return items


def fetch_x_accounts() -> list[dict]:
    """Fetch recent posts from tracked X accounts.

    Returns items in the same format as rss_fetcher for pipeline compatibility.
    Skips silently if X is unreachable (corporate proxy, network block, etc).
    """
    all_items: list[dict] = []

    for account in X_ACCOUNTS:
        handle = account["handle"]
        url = _SYNDICATION_URL.format(handle=handle)
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=10)
            if resp.status_code == 200 and len(resp.text) > 500:
                items = _parse_syndication_html(resp.text, account)
                all_items.extend(items)
                log.info(f"  [X] @{handle}: fetched {len(items)} posts")
            else:
                log_error("X", f"@{handle}", url, f"HTTP {resp.status_code}")
        except (requests.exceptions.SSLError, requests.exceptions.ConnectionError,
                requests.exceptions.ReadTimeout) as exc:
            log_error("X", "all accounts", "syndication.twitter.com",
                      f"X/Twitter unreachable: {type(exc).__name__}")
            break
        except Exception as exc:
            log_error("X", f"@{handle}", url, str(exc))

    if all_items:
        log.info(f"  [X] Total: {len(all_items)} posts from {len(X_ACCOUNTS)} accounts")
    else:
        log.info("  [X] No posts fetched (X may be unreachable from this network)")

    return all_items
