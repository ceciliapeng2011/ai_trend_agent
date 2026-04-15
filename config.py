import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
FAISS_INDEX_PATH = DATA_DIR / "vector_store.faiss"
METADATA_PATH = DATA_DIR / "metadata.json"

DATA_DIR.mkdir(exist_ok=True)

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
    # arXiv categories
    {"name": "arXiv cs.AI", "url": "https://rss.arxiv.org/rss/cs.AI", "category": "arxiv"},
    {"name": "arXiv cs.LG", "url": "https://rss.arxiv.org/rss/cs.LG", "category": "arxiv"},
    {"name": "arXiv cs.CL", "url": "https://rss.arxiv.org/rss/cs.CL", "category": "arxiv"},
    {"name": "arXiv cs.CV", "url": "https://rss.arxiv.org/rss/cs.CV", "category": "arxiv"},
    # Hugging Face
    {"name": "Hugging Face Blog", "url": "https://huggingface.co/blog/feed.xml", "category": "huggingface"},
    # AI labs & news
    {"name": "OpenAI Blog", "url": "https://openai.com/blog/rss.xml", "category": "lab"},
    {"name": "DeepMind Blog", "url": "https://deepmind.google/blog/rss.xml", "category": "lab"},
    {"name": "Meta AI Blog", "url": "https://ai.meta.com/blog/rss/", "category": "lab"},
    {"name": "Anthropic Research", "url": "https://www.anthropic.com/research/rss.xml", "category": "lab"},
    # Papers With Code
    {"name": "Papers With Code", "url": "https://paperswithcode.com/latest/rss", "category": "benchmarks"},
    # Additional research labs, industry blogs, and chip vendors
    {"name": "Google AI Blog", "url": "https://ai.googleblog.com/feeds/posts/default", "category": "lab"},
    {"name": "Microsoft Research Blog", "url": "https://www.microsoft.com/en-us/research/feed/", "category": "lab"},
    {"name": "NVIDIA Developer Blog", "url": "https://developer.nvidia.com/blog/feed/", "category": "chip"},
    {"name": "Intel Newsroom", "url": "https://newsroom.intel.com/feed/", "category": "chip"},
    {"name": "AMD News", "url": "https://www.amd.com/en/rss.xml", "category": "chip"},
    {"name": "GitHub Topics: AI", "url": "https://github.com/topics/ai.atom", "category": "community"},
    {"name": "Hacker News (AI) via HNRSS", "url": "https://hnrss.org/newest?q=AI", "category": "community"},
]

# --- Novelty Detection ---
SIMILARITY_THRESHOLD = 0.82  # items above this cosine similarity are "recurring"
TREND_WINDOW_DAYS = 7        # look back this many days for trend detection
MAX_ITEMS_PER_FEED = 20      # limit items fetched per feed to reduce noise
