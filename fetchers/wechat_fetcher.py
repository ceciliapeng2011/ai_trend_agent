"""WeChat public account article fetcher via Sogou WeChat search.

Searches for recent articles from key Chinese AI thought leaders and topics.
No API key needed — uses Sogou's public WeChat article search.
"""

import re
from datetime import datetime, timezone

import requests

from utils.logger import log, log_error

# Chinese AI thought leaders and topics to track
WECHAT_QUERIES = [
    # Key individuals (公众号 authors)
    {"query": "刘知远 LLM",       "name": "刘知远 (THU)",       "category": "cn_ai"},
    {"query": "贾扬清 AI",        "name": "贾扬清",             "category": "cn_ai"},
    {"query": "张俊林 大模型",    "name": "张俊林",             "category": "cn_ai"},
    # Chinese model teams
    {"query": "面壁智能 MiniCPM", "name": "面壁智能",           "category": "cn_ai"},
    {"query": "通义千问 Qwen",    "name": "通义千问",           "category": "cn_ai"},
    {"query": "DeepSeek 模型",    "name": "DeepSeek",           "category": "cn_ai"},
    # Industry teams
    {"query": "火山引擎 大模型",  "name": "字节火山引擎",       "category": "cn_ai"},
    {"query": "文心一言 百度",    "name": "百度文心",           "category": "cn_ai"},
]

_SEARCH_URL = "https://weixin.sogou.com/weixin"
_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}


def _search_articles(query: str, name: str, category: str) -> list[dict]:
    """Search Sogou WeChat for articles matching the query."""
    items = []
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    url = f"{_SEARCH_URL}?type=2&query={query}"

    try:
        resp = requests.get(
            _SEARCH_URL,
            params={"type": "2", "query": query},
            headers=_HEADERS,
            timeout=15,
            verify=False,  # Intel proxy intercepts SSL
        )
        if resp.status_code != 200:
            log_error("WeChat", name, url, f"HTTP {resp.status_code}")
            return items

        blocks = re.findall(
            r"<h3>.*?<a[^>]*href=['\"]([^'\"]*)['\"][^>]*>(.*?)</a>.*?</h3>",
            resp.text, re.DOTALL,
        )

        for link, raw_title in blocks[:5]:
            title = re.sub(r"<[^>]+>", "", raw_title).strip()
            if not title or len(title) < 5:
                continue
            if link.startswith("/"):
                link = "https://weixin.sogou.com" + link
            items.append({
                "title": title,
                "summary": f"[WeChat/{name}] {title}",
                "link": link,
                "date": today,
                "source": f"WeChat: {name}",
                "category": category,
            })

    except requests.exceptions.SSLError as exc:
        log_error("WeChat", name, url, f"SSL error: {exc}")
    except Exception as exc:
        log_error("WeChat", name, url, str(exc))

    return items


def fetch_wechat_articles() -> list[dict]:
    """Fetch recent WeChat articles from tracked Chinese AI sources."""
    all_items: list[dict] = []
    seen_titles: set[str] = set()

    for cfg in WECHAT_QUERIES:
        items = _search_articles(cfg["query"], cfg["name"], cfg["category"])
        for item in items:
            if item["title"] not in seen_titles:
                seen_titles.add(item["title"])
                all_items.append(item)
        if items:
            log.info(f"  [WeChat] {cfg['name']}: {len(items)} articles")

    if all_items:
        log.info(f"  [WeChat] Total: {len(all_items)} unique articles")
    else:
        log.info("  [WeChat] No articles fetched (Sogou may be unreachable)")

    return all_items
