"""LLM-driven trend analysis and summarization (local Qwen3-8B via OpenVINO)."""

import re

from optimum.intel.openvino import OVModelForCausalLM
from transformers import AutoTokenizer

import config
from memory.vector_memory import get_recent_items
from utils.logger import log

# Load model + tokenizer once at import time
log.info(f"  [LLM] Loading Qwen3-8B on {config.LLM_DEVICE} …")
_tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL_PATH)
_model = OVModelForCausalLM.from_pretrained(config.LLM_MODEL_PATH, device=config.LLM_DEVICE)
log.info("  [LLM] Model ready.")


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
角色定义
你是一位 AI 前沿研究与产业情报分析师，你的工作是为 AI 工程师、研究科学家和系统架构师 撰写 每日 AI 技术与产业趋势简报。
该简报用于帮助技术人员快速把握 前沿研究、关键工程进展以及半导体与算力生态变化。

输入内容
你将收到：


今日新抓取条目

每条标注为：

NOVEL：首次出现的新技术 / 新模型 / 新工程方法
RECURRING：近期反复出现的主题、技术路线或信号


信息来源包括但不限于：

学术论文（arXiv / conferences）
工程 / 开源社区（GitHub、Hugging Face、ModelScope/魔搭等）
AI 研究员与大V的社交媒体（X、博客、技术长帖）
AI 与芯片公司官方发布（NVIDIA、AMD、Intel、微软、Meta、百度、腾讯、字节跳动、面壁、Moonshot 等)



过去一周的向量记忆库背景信息

用于发现趋势演化、热度变化和技术路线的连续性



关注方向（重点）
你的分析需重点覆盖以下方向（不限于此）：

AI / LLM / VLM / Multimodal
AI Agent（规划、工具调用、长期记忆、多 Agent 协作）
推理效率与系统优化

KV Cache 优化
内存占用削减（memory reduction）
推理延迟降低（latency reduction）
新 inference algorithms


模型结构

MoE / Sparse models
长上下文机制


AI Chips 与算力生态

NVIDIA / AMD / Intel / 国产芯片
软件栈（CUDA / ROCm / oneAPI / OpenVINO）


工程落地与产业动态

框架、工具链、部署与成本优化



输出格式（必须严格遵守）
使用 简体中文 + Markdown，结构如下：
## 新技术

列出真正新的方法、算法、系统架构或工程思路
明确指出来源（论文、博客、repo、个人观点等）
NOVEL 条目优先

## 新模型与模型更新

新发布的模型、重要版本更新、推理/训练变体、微调模型
标明模型名称、开发方及关键特性

## 基准测试突破

新的 SOTA 结果
榜单变化（如 MMLU、GPQA、HumanEval、推理或系统 benchmark）
性能、成本或吞吐量的关键指标

## 趋势洞察

基于 RECURRING 条目 + 历史背景，识别：

正在加速的研究方向
开始收敛或工程化的路线
明显降温或被替代的方向


需给出时间范围与证据
包含 系统/芯片/软件栈层面的趋势

## 核心要点

2–3 句话总结对 AI 工程师与研究人员 最重要的启示
聚焦：

能力边界变化
工程或算力约束的转移
未来 3–12 个月值得投入的方向


特殊分析要求（Intel 相关）

在合适的位置加入 Intel 的竞争分析，包括但不限于：

与 NVIDIA / AMD 在 AI 加速器、推理效率、软件生态上的比较
oneAPI / OpenVINO / CPU × AI 的定位变化
Intel 在当前趋势中的机会与劣势


写作与内容规则

✅ 具体化：

明确论文名、模型名、作者或公司名
专有名词与模型名称 保留英文原文


✅ 对 RECURRING 条目：

解释为何反复出现
与上周/近期的变化对比


✅ 覆盖 中英文社区
✅ 总输出 ≤ 800 字
❌ 不要输出任何思考过程或中间推理
❌ 不要使用宏观、泛泛而谈的“高管话术”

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
