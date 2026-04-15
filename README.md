# AI Trend Intelligence Agent

> Built entirely by [Claude Code](https://claude.ai/claude-code) (Anthropic Claude Opus 4.6) through interactive conversation — from project scaffolding to final production code. No manual coding required.

Autonomous AI trend-monitoring agent that continuously tracks up-to-date AI techniques and SOTA models, detects novel vs recurring trends, and delivers a daily executive-level summary.

Runs **100% offline** — local LLM (Qwen3-8B via OpenVINO GPU) + local embeddings (sentence-transformers) + local vector memory (FAISS). No cloud API calls required.

## Architecture

```
RSS Feeds (10 sources)
        |
        v
  [1] rss_fetcher.py        Fetch & normalize articles
        |
        v
  [2] vector_memory.py      Embed locally (all-MiniLM-L6-v2)
        |                    Classify: novel vs recurring
        |                    Store in FAISS index
        v
  [3] summarize.py           Generate Chinese summary
        |                    via Qwen3-8B on OpenVINO GPU
        v
  [4] html_report.py         Render styled HTML report
        |
        +---> data/report_YYYY-MM-DD.html   (always saved)
        +---> email (SMTP)                   (optional)
```

## Project Structure

```
ai_trend_agent/
├── main.py                 # Orchestrator — 4-step pipeline
├── config.py               # All settings: feeds, models, paths, thresholds
├── requirements.txt        # Python dependencies
├── run_agent.sh            # Production runner (cron-friendly)
├── .env                    # Secrets (API keys, email credentials)
│
├── fetchers/
│   └── rss_fetcher.py      # RSS ingestion from 10 AI sources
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
└── data/                   # Generated at runtime
    ├── vector_store.faiss  # Persistent vector index
    ├── metadata.json       # Article metadata store
    └── report_*.html       # Daily HTML reports
```

## Key Components

### RSS Feed Sources

| Category    | Sources                                              |
|-------------|------------------------------------------------------|
| arXiv       | cs.AI, cs.LG, cs.CL, cs.CV                          |
| Hugging Face| Blog                                                 |
| AI Labs     | OpenAI, DeepMind, Meta AI, Anthropic                 |
| Benchmarks  | Papers With Code                                     |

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

1. **Fetch** — Pulls latest entries from 10 RSS feeds (capped at 20 items/feed to reduce noise)
2. **Classify** — Embeds each item locally and queries the FAISS index:
   - **Novel**: no similar item in history (cosine sim < 0.82)
   - **Recurring**: matches existing items — the LLM is told *what* it matched and *when*
3. **Store** — New vectors + metadata are appended to the persistent FAISS index
4. **Summarize** — The local Qwen3-8B model receives today's items (labeled novel/recurring) plus 7 days of historical context, and produces a structured Chinese briefing
5. **Deliver** — Report is rendered as styled HTML, saved to disk, and optionally emailed

Over time the vector memory accumulates, enabling the agent to detect **emerging trends** (repeated semantic signals), **accelerating topics** (increasing frequency), and **fading research directions** (declining mentions).

## Tech Stack

| Component     | Technology                          | Runs          |
|---------------|-------------------------------------|---------------|
| LLM           | Qwen3-8B (FP16-4BIT)               | Local (GPU)   |
| Inference      | OpenVINO 2026.1 + optimum-intel     | Local (GPU)   |
| Embeddings    | sentence-transformers (MiniLM-L6)   | Local (CPU)   |
| Vector Store  | FAISS (IndexFlatIP)                 | Local         |
| RSS Parsing   | feedparser                          | Local         |
| Email         | smtplib (SMTP_SSL)                  | Outbound only |

**Zero cloud dependencies for core functionality.**

## How This Agent Was Built

This entire project was created through a conversational workflow with **Claude Code** (Claude Opus 4.6):

1. **Scaffolding** — Claude Code generated the project structure, config, and all module skeletons
2. **Implementation** — Each module (RSS fetcher, FAISS memory, LLM summarizer, email sender) was written and tested iteratively through conversation
3. **China adaptation** — Migrated from OpenAI API to fully local inference (Qwen3-8B + OpenVINO + sentence-transformers) in a single conversation turn
4. **Localization** — Switched output language to Simplified Chinese with styled HTML reports
5. **Testing** — Every component was live-tested by Claude Code, including RSS connectivity, FAISS indexing, GPU model loading, and email delivery

Total human input: high-level requirements and design decisions. Total manual code written: zero.
