# AI Trend Intelligence Agent

> Built entirely by [Claude Code](https://claude.ai/claude-code) (Anthropic Claude Opus 4.6) through interactive conversation — from project scaffolding to final production code. No manual coding required.

Autonomous AI trend-monitoring agent that continuously tracks up-to-date AI techniques and SOTA models, detects novel vs recurring trends, and delivers a daily executive-level summary.

Runs **100% offline** — local LLM (Qwen3-8B via OpenVINO GPU) + local embeddings (sentence-transformers) + local vector memory (FAISS). No cloud API calls required.

## Architecture

```
RSS Feeds (35 sources)  ──┐
X/Twitter (8 accounts)  ──┼──> Fetch & normalize
WeChat (8 queries)      ──┘
        |
        v
  [1] fetchers/              Ingest from all sources
        |
        v
  [2] vector_memory.py       Embed locally (all-MiniLM-L6-v2)
        |                     Classify: novel vs recurring
        |                     Store in FAISS index
        v
  [3] summarize.py            Generate Chinese summary
        |                     via Qwen3-8B on OpenVINO GPU
        v
  [4] html_report.py          Render styled HTML report
        |
        +---> data/report_YYYY-MM-DD.html   (always saved)
        +---> email (SMTP)                   (optional)
        |
  [logging] utils/logger.py   Full run log + separate error report
        +---> logs/agent_YYYY-MM-DD.log
        +---> logs/errors_YYYY-MM-DD.log
```

## Project Structure

```
ai_trend_agent/
├── main.py                 # Orchestrator — 4-step pipeline
├── config.py               # All settings: feeds, models, paths, thresholds
├── requirements.txt        # Python dependencies
├── run_agent.sh            # Production runner (cron-friendly)
├── .env                    # Secrets (email credentials)
│
├── fetchers/
│   ├── rss_fetcher.py      # RSS ingestion from 35 AI sources
│   ├── x_fetcher.py        # X/Twitter thought-leader tracker (8 accounts)
│   └── wechat_fetcher.py   # WeChat public account fetcher (8 queries via Sogou)
│
├── memory/
│   └── vector_memory.py    # FAISS vector store + novelty classifier
│
├── reasoning/
│   └── summarize.py        # LLM summarization (Qwen3-8B / OpenVINO)
│
├── outputs/
│   ├── html_report.py      # Markdown -> styled HTML converter
│   └── email.py            # SMTP delivery (163/QQ/Gmail auto-detect)
│
├── utils/
│   └── logger.py           # Centralized logging + error reporting
│
├── data/                   # Generated at runtime
│   ├── vector_store.faiss  # Persistent vector index
│   ├── metadata.json       # Article metadata store
│   └── report_*.html       # Daily HTML reports
│
└── logs/                   # Private, gitignored
    ├── agent_*.log         # Full run logs (DEBUG level)
    └── errors_*.log        # Failure reports (JSON lines)
```

## Key Components

### Data Sources (35 RSS + 8 X accounts + 8 WeChat queries)

**RSS Feeds (35 sources)**

| Category         | Sources                                                              |
|------------------|----------------------------------------------------------------------|
| arXiv            | cs.AI, cs.LG, cs.CL, cs.CV, cs.MA (multi-agent), cs.DC (systems), cs.AR (chips) |
| AI Labs          | OpenAI, DeepMind, Meta AI, Anthropic, Google AI, Microsoft Research  |
| Community        | Hugging Face Blog, Papers With Code, GitHub Topics: AI, Hacker News  |
| Chips & Infra    | NVIDIA (Dev + AI blogs), Intel Newsroom, AMD News, OpenVINO Releases |
| GitHub Releases  | vLLM, FlashAttention, TensorRT-LLM, SGLang, LangChain, LlamaIndex, AutoGen, LLaMA, DeepSeek, MiniCPM |
| Influencers      | Andrej Karpathy (YouTube)                                            |
| Chinese AI       | 机器之心, 量子位                                                      |

**X/Twitter Thought Leaders (8 accounts, no API key needed)**

| Handle          | Focus Area                                      |
|-----------------|--------------------------------------------------|
| @karpathy       | LLM, training, inference                         |
| @ylecun         | Self-supervised learning, JEPA, research          |
| @iaborat        | Research philosophy (rare signal)                |
| @jerryjliu0     | LlamaIndex, RAG, agents                          |
| @hwchase17      | LangChain, agent abstraction                     |
| @ShunyuYao12    | ReAct, Tree-of-Thought, reasoning                |
| @tri_dao        | FlashAttention, KV cache, GPU efficiency          |
| @jimkeller_     | Chip architecture, compute trends                |

Uses Twitter's public syndication endpoint — no API key required. Gracefully skips if unreachable (e.g. corporate proxy).

**WeChat Public Accounts (8 queries via Sogou search)**

| Query                | Tracked Source               |
|----------------------|------------------------------|
| 刘知远 LLM           | 刘知远 (THU)                  |
| 贾扬清 AI            | 贾扬清                        |
| 张俊林 大模型         | 张俊林                        |
| 面壁智能 MiniCPM     | 面壁智能                      |
| 通义千问 Qwen        | 通义千问                      |
| DeepSeek 模型        | DeepSeek                     |
| 火山引擎 大模型       | 字节火山引擎                   |
| 文心一言 百度         | 百度文心                      |

Scrapes Sogou WeChat search — no API key required. Deduplicates across queries.

### Vector Memory (FAISS)

- Embeds article titles + summaries using `all-MiniLM-L6-v2` (384-dim, runs on CPU)
- Stores vectors in a FAISS `IndexFlatIP` index with L2-normalized cosine similarity
- **Novelty detection**: items with similarity >= 0.82 to existing entries are flagged as "recurring"; below that threshold as "novel"
- Historical context: retrieves past 7 days of items to feed into the LLM for trend analysis

### LLM Summarization

- **Model**: Qwen3-8B (FP16-4BIT quantized via OpenVINO)
- **Device**: Intel GPU (Arc iGPU or discrete)
- **Output**: Structured daily briefing in Simplified Chinese with 5 sections:
  - New Techniques / New & Updated Models / Benchmark Improvements / Trend Insights / Key Takeaways
- Automatically strips Qwen3's `<think>` reasoning blocks

### HTML Report

- Warm eye-friendly styling (`#faf8f5` background, `#fffefa` card)
- Section icons, clickable arXiv links, responsive layout
- Chinese fonts: PingFang SC / Microsoft YaHei
- Saved locally under `data/report_YYYY-MM-DD.html`

### Email Delivery

- Auto-detects SMTP server from sender domain (163.com, QQ, Gmail, etc.)
- Sends the full styled HTML report as an HTML email
- Falls back gracefully if SMTP is blocked — report is always saved locally

### Logging & Error Reporting

All run activity is logged to `logs/` (gitignored, stays private locally):

- **`logs/agent_YYYY-MM-DD.log`** — Full run log (DEBUG level): every fetch attempt, item count, model loading, classification, summary generation, email delivery
- **`logs/errors_YYYY-MM-DD.log`** — Failure-only report (JSON lines): one entry per failed source, with source type, name, URL, and reason

Each error entry looks like:
```json
{"time": "2026-04-15 08:01:23 UTC", "type": "RSS", "source": "arXiv cs.AI", "url": "https://rss.arxiv.org/...", "reason": "Connection timeout"}
```

At the end of each run, the agent prints a summary of all failures (if any) and points to the error log file.

## Setup

### Prerequisites

- Python 3.12+
- Intel GPU with OpenVINO 2026.1 support
- Local Qwen3-8B OpenVINO model (FP16-4BIT)

### Install

```bash
cd ai_trend_agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configure

Edit `.env`:

```bash
EMAIL_USER=your_email@163.com
EMAIL_APP_PASSWORD=your_authorization_code   # 163.com: 设置 -> POP3/SMTP -> 授权码
EMAIL_TO=recipient@example.com
TIMEZONE=Asia/Shanghai
```

Optionally override the model path and device:

```bash
LLM_MODEL_PATH=/path/to/qwen3-8b/ov/OV_FP16-4BIT_DEFAULT
LLM_DEVICE=GPU    # or CPU
```

## Usage

```bash
# Full run: fetch -> analyze -> save HTML -> send email
python main.py

# Generate report without sending email
python main.py --no-email

# Only fetch and store in vector memory (no LLM, no email)
python main.py --fetch-only
```

### Schedule Daily at 08:00 AM

```bash
crontab -e
```

Add:

```
0 4 * * * $HOME/agents/ai_trend_agent/run_agent.sh
```

The `run_agent.sh` script handles venv activation, OpenVINO env vars, and logs to `agent.log`.

## How It Works

1. **Fetch** — Pulls latest entries from 35 RSS feeds, 8 X/Twitter accounts, and 8 WeChat queries (capped at 20 items/feed to reduce noise). Each failure is logged with source, URL, and reason.
2. **Classify** — Embeds each item locally and queries the FAISS index:
   - **Novel**: no similar item in history (cosine sim < 0.82)
   - **Recurring**: matches existing items — the LLM is told *what* it matched and *when*
3. **Store** — New vectors + metadata are appended to the persistent FAISS index
4. **Summarize** — The local Qwen3-8B model receives today's items (labeled novel/recurring) plus 7 days of historical context, and produces a structured Chinese briefing covering: new techniques, models, benchmarks, trend insights, Intel competitive analysis, and key takeaways
5. **Deliver** — Report is rendered as styled HTML, saved to disk, and optionally emailed. All activity is logged to `logs/`.

Over time the vector memory accumulates, enabling the agent to detect **emerging trends** (repeated semantic signals), **accelerating topics** (increasing frequency), and **fading research directions** (declining mentions).

## Tech Stack

| Component      | Technology                          | Runs          |
|----------------|-------------------------------------|---------------|
| LLM            | Qwen3-8B (FP16-4BIT)               | Local (GPU)   |
| Inference      | OpenVINO 2026.1 + optimum-intel     | Local (GPU)   |
| Embeddings     | sentence-transformers (MiniLM-L6)   | Local (CPU)   |
| Vector Store   | FAISS (IndexFlatIP)                 | Local         |
| RSS Parsing    | feedparser                          | Local         |
| X/Twitter      | Public syndication endpoint         | No API key    |
| WeChat         | Sogou WeChat search scraping        | No API key    |
| Logging        | Python logging + JSON-lines errors  | Local         |
| Email          | smtplib (SMTP_SSL)                  | Outbound only |

**Zero cloud dependencies for core functionality. No API keys needed for any data source.**

## How This Agent Was Built

This entire project was created through a conversational workflow with **Claude Code** (Claude Opus 4.6):

1. **Scaffolding** — Claude Code generated the project structure, config, and all module skeletons
2. **Implementation** — Each module (RSS fetcher, FAISS memory, LLM summarizer, email sender) was written and tested iteratively through conversation
3. **China adaptation** — Migrated from OpenAI API to fully local inference (Qwen3-8B + OpenVINO + sentence-transformers) in a single conversation turn
4. **Localization** — Switched output language to Simplified Chinese with styled HTML reports
5. **Source expansion** — Added X/Twitter thought-leader tracking (8 accounts via public syndication), WeChat public account fetching (8 queries via Sogou search), and expanded RSS from 10 to 35 sources covering arXiv, AI labs, chip vendors, GitHub releases, Chinese AI ecosystem, and influencers
6. **Observability** — Built centralized logging with dual output (console + file) and separate JSON-lines error reporting for debugging feed failures
7. **Testing** — Every component was live-tested by Claude Code, including RSS connectivity, FAISS indexing, GPU model loading, and email delivery

Total human input: high-level requirements and design decisions. Total manual code written: zero.
