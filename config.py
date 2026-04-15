import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
FAISS_INDEX_PATH = DATA_DIR / "vector_store.faiss"
METADATA_PATH = DATA_DIR / "metadata.json"

LOG_DIR = BASE_DIR / "logs"

DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# --- Local LLM (Qwen3-8B via OpenVINO on GPU — fully offline) ---
LLM_MODEL_PATH = os.getenv(
    "LLM_MODEL_PATH",
    os.path.expanduser(
        "~/llm_irs/WW05_llm-optimum_2026.0.0-20947/qwen3-8b/pytorch/ov/OV_FP16-4BIT_DEFAULT"
    ),
)
LLM_DEVICE = os.getenv("LLM_DEVICE", "GPU")
LLM_MAX_NEW_TOKENS = 2048

# --- Local Embeddings (sentence-transformers, no API needed) ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# --- Email ---
EMAIL_USER = os.getenv("EMAIL_USER", "")
EMAIL_APP_PASSWORD = os.getenv("EMAIL_APP_PASSWORD", "")
EMAIL_TO = os.getenv("EMAIL_TO", "")

# --- Timezone ---
TIMEZONE = os.getenv("TIMEZONE", "Asia/Shanghai")

# --- RSS Feeds ---
RSS_FEEDS = [
    # ── arXiv: core AI research ──
    {"name": "arXiv cs.AI", "url": "https://rss.arxiv.org/rss/cs.AI", "category": "arxiv"},
    {"name": "arXiv cs.LG", "url": "https://rss.arxiv.org/rss/cs.LG", "category": "arxiv"},
    {"name": "arXiv cs.CL", "url": "https://rss.arxiv.org/rss/cs.CL", "category": "arxiv"},
    {"name": "arXiv cs.CV", "url": "https://rss.arxiv.org/rss/cs.CV", "category": "arxiv"},
    # arXiv: agents, systems, hardware
    {"name": "arXiv cs.MA", "url": "https://rss.arxiv.org/rss/cs.MA", "category": "arxiv"},   # Multi-Agent Systems
    {"name": "arXiv cs.DC", "url": "https://rss.arxiv.org/rss/cs.DC", "category": "arxiv"},   # Distributed / inference systems
    {"name": "arXiv cs.AR", "url": "https://rss.arxiv.org/rss/cs.AR", "category": "arxiv"},   # Hardware architecture / AI chips

    # ── AI labs ──
    {"name": "OpenAI Blog", "url": "https://openai.com/blog/rss.xml", "category": "lab"},
    {"name": "DeepMind Blog", "url": "https://deepmind.google/blog/rss.xml", "category": "lab"},
    {"name": "Meta AI Blog", "url": "https://ai.meta.com/blog/rss/", "category": "lab"},
    {"name": "Anthropic Research", "url": "https://www.anthropic.com/research/rss.xml", "category": "lab"},
    {"name": "Google AI Blog", "url": "https://ai.googleblog.com/feeds/posts/default", "category": "lab"},
    {"name": "Microsoft Research", "url": "https://www.microsoft.com/en-us/research/feed/", "category": "lab"},

    # ── Open-source & community ──
    {"name": "Hugging Face Blog", "url": "https://huggingface.co/blog/feed.xml", "category": "community"},
    {"name": "Papers With Code", "url": "https://paperswithcode.com/latest/rss", "category": "benchmarks"},
    {"name": "GitHub Topics: AI", "url": "https://github.com/topics/ai.atom", "category": "community"},
    {"name": "Hacker News AI/LLM", "url": "https://hnrss.org/newest?q=LLM+OR+GPT+OR+transformer", "category": "community"},

    # ── Chip vendors & software stacks (NVIDIA / Intel / AMD) ──
    {"name": "NVIDIA Developer Blog", "url": "https://developer.nvidia.com/blog/feed/", "category": "chip"},
    {"name": "NVIDIA AI Blog", "url": "https://blogs.nvidia.com/feed/", "category": "chip"},
    {"name": "Intel Newsroom", "url": "https://newsroom.intel.com/feed/", "category": "chip"},
    {"name": "AMD News", "url": "https://www.amd.com/en/rss.xml", "category": "chip"},
    {"name": "OpenVINO Releases", "url": "https://github.com/openvinotoolkit/openvino/releases.atom", "category": "chip"},

    # ── AI thought leaders (YouTube / blogs) ──
    {"name": "Andrej Karpathy (YouTube)", "url": "https://www.youtube.com/feeds/videos.xml?channel_id=UCgBncpylJ1kiVaPyP-PZauQ", "category": "influencer"},

    # ── GitHub Releases: inference acceleration ──
    {"name": "vLLM Releases", "url": "https://github.com/vllm-project/vllm/releases.atom", "category": "infra_release"},
    {"name": "FlashAttention Releases", "url": "https://github.com/Dao-AILab/flash-attention/releases.atom", "category": "infra_release"},
    {"name": "TensorRT-LLM Releases", "url": "https://github.com/NVIDIA/TensorRT-LLM/releases.atom", "category": "infra_release"},
    {"name": "SGLang Releases", "url": "https://github.com/sgl-project/sglang/releases.atom", "category": "infra_release"},

    # ── GitHub Releases: agent frameworks ──
    {"name": "LangChain Releases", "url": "https://github.com/langchain-ai/langchain/releases.atom", "category": "agent_release"},
    {"name": "LlamaIndex Releases", "url": "https://github.com/run-llama/llama_index/releases.atom", "category": "agent_release"},
    {"name": "AutoGen Releases", "url": "https://github.com/microsoft/autogen/releases.atom", "category": "agent_release"},

    # ── GitHub Releases: key models ──
    {"name": "LLaMA Releases", "url": "https://github.com/meta-llama/llama-models/releases.atom", "category": "model_release"},
    {"name": "DeepSeek Releases", "url": "https://github.com/deepseek-ai/DeepSeek-V3/releases.atom", "category": "model_release"},
    {"name": "MiniCPM Releases", "url": "https://github.com/OpenBMB/MiniCPM-o/releases.atom", "category": "model_release"},

    # ── Chinese AI ecosystem ──
    {"name": "机器之心", "url": "https://www.jiqizhixin.com/rss", "category": "cn_ai"},
    {"name": "量子位", "url": "https://www.qbitai.com/feed", "category": "cn_ai"},
]

# --- Novelty Detection ---
SIMILARITY_THRESHOLD = 0.82  # items above this cosine similarity are "recurring"
TREND_WINDOW_DAYS = 7        # look back this many days for trend detection
MAX_ITEMS_PER_FEED = 20      # limit items fetched per feed to reduce noise
