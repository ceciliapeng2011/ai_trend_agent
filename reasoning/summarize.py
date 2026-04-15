"""LLM-driven trend analysis and summarization (local Qwen3-8B via OpenVINO)."""

import re

from optimum.intel.openvino import OVModelForCausalLM
from transformers import AutoTokenizer

import config
from memory.vector_memory import get_recent_items

# Load model + tokenizer once at import time
print("  [LLM] Loading Qwen3-8B on", config.LLM_DEVICE, "…")
_tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL_PATH)
_model = OVModelForCausalLM.from_pretrained(config.LLM_MODEL_PATH, device=config.LLM_DEVICE)
print("  [LLM] Model ready.")


def _strip_thinking(text: str) -> str:
    """Remove Qwen3 <think>...</think> reasoning blocks from output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _generate(system: str, user: str) -> str:
    """Run a chat completion through the local model."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = _tokenizer(prompt, return_tensors="pt")
    outputs = _model.generate(
        **inputs,
        max_new_tokens=config.LLM_MAX_NEW_TOKENS,
        do_sample=True,
        temperature=0.3,
        top_p=0.9,
    )
    # Decode only the newly generated tokens
    new_tokens = outputs[0][inputs.input_ids.shape[1]:]
    raw = _tokenizer.decode(new_tokens, skip_special_tokens=True)
    return _strip_thinking(raw)


def _build_item_block(item: dict) -> str:
    """Format a single item for the LLM prompt."""
    novelty = item.get("novelty", "unknown")
    similar = item.get("similar_to", [])
    similar_str = ""
    if similar:
        similar_str = " | Related past items: " + "; ".join(
            f"{s['title']} ({s['date']}, sim={s['score']})" for s in similar
        )
    return (
        f"- [{novelty.upper()}] {item['title']}\n"
        f"  Source: {item['source']} | Date: {item['date']}\n"
        f"  Summary: {item['summary'][:300]}\n"
        f"  Link: {item['link']}{similar_str}"
    )


def _build_history_context(days: int = 7) -> str:
    """Build a summary of recent historical items for trend context."""
    recent = get_recent_items(days)
    if not recent:
        return "No historical items in the vector memory yet (first run)."

    lines = [f"Historical items from the past {days} days ({len(recent)} total):"]
    by_cat: dict[str, list[dict]] = {}
    for item in recent:
        cat = item.get("category", "other")
        by_cat.setdefault(cat, []).append(item)

    for cat, items in by_cat.items():
        lines.append(f"\n  [{cat}] — {len(items)} items")
        for it in items[:5]:
            lines.append(f"    • {it['title']} ({it.get('date', '')})")
        if len(items) > 5:
            lines.append(f"    … and {len(items) - 5} more")

    return "\n".join(lines)


SYSTEM_PROMPT = """\
你是一位AI研究情报分析师。你的工作是撰写简洁的、高管级别的AI趋势每日简报。

你将收到：
1. 今日新抓取的条目，每条标注为 NOVEL（新发现）或 RECURRING（重复出现）。
2. 过去一周向量记忆库中的历史背景信息。

你的输出必须严格按照以下结构，使用简体中文：

## 新技术
（用要点列出真正全新的方法、架构或研究思路）

## 新模型与模型更新
（新发布的模型、重大更新、微调变体）

## 基准测试突破
（SOTA结果、排行榜变化、性能里程碑）

## 趋势洞察
（你检测到的模式：加速、收敛或正在衰退的研究方向。利用 RECURRING 条目和历史背景来识别趋势。）

## 核心要点
（2-3句话总结对AI从业者最重要的启示）

规则：
- 具体化：指明论文名称、模型名称和基准测试名称。专有名词保留英文原文。
- 对于 RECURRING 条目，解释发生了什么变化或为何反复出现。
- 对于趋势，引用时间范围和证据。
- 总输出控制在800字以内。
- 使用 Markdown 格式。
- 不要输出任何思考过程——只输出最终简报。
"""


def generate_daily_summary(items: list[dict]) -> str:
    """Generate a structured daily AI trend summary using the local LLM.

    Args:
        items: List of fetched items annotated with novelty classification.

    Returns:
        Formatted markdown summary string.
    """
    if not items:
        return "No new items were fetched today. All feeds may be unavailable or empty."

    novel = [it for it in items if it.get("novelty") == "novel"]
    recurring = [it for it in items if it.get("novelty") == "recurring"]

    items_text = "=== TODAY'S ITEMS ===\n\n"
    if novel:
        items_text += f"--- NOVEL ({len(novel)} items) ---\n"
        items_text += "\n".join(_build_item_block(it) for it in novel[:40])
        items_text += "\n\n"
    if recurring:
        items_text += f"--- RECURRING ({len(recurring)} items) ---\n"
        items_text += "\n".join(_build_item_block(it) for it in recurring[:20])
        items_text += "\n\n"

    history = _build_history_context(config.TREND_WINDOW_DAYS)
    items_text += f"=== HISTORICAL CONTEXT ===\n{history}"

    return _generate(SYSTEM_PROMPT, items_text)
