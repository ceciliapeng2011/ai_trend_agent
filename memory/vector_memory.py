"""FAISS-based vector memory for trend tracking.

Embeddings are computed locally via sentence-transformers (no API calls).
"""

import json
from datetime import datetime, timezone, timedelta

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config
from utils.logger import log

# Load model once at import time — ~80 MB, runs on CPU
_model = SentenceTransformer(config.EMBEDDING_MODEL)


# ---------- Embedding ----------

def get_embedding(text: str) -> np.ndarray:
    """Get an embedding vector for the given text."""
    vec = _model.encode(text, normalize_embeddings=True)
    return np.array(vec, dtype="float32")


def get_embeddings_batch(texts: list[str]) -> np.ndarray:
    """Get embeddings for a batch of texts (local, fast)."""
    vecs = _model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(vecs, dtype="float32")


# ---------- Index persistence ----------

def _load_index() -> faiss.IndexFlatIP:
    """Load or create the FAISS index (inner-product for cosine similarity on normalized vectors)."""
    if config.FAISS_INDEX_PATH.exists():
        return faiss.read_index(str(config.FAISS_INDEX_PATH))
    return faiss.IndexFlatIP(config.EMBEDDING_DIM)


def _save_index(index: faiss.IndexFlatIP) -> None:
    faiss.write_index(index, str(config.FAISS_INDEX_PATH))


def _load_metadata() -> list[dict]:
    if config.METADATA_PATH.exists():
        with open(config.METADATA_PATH, "r") as f:
            return json.load(f)
    return []


def _save_metadata(metadata: list[dict]) -> None:
    with open(config.METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


# ---------- Public API ----------

def add_items(items: list[dict]) -> None:
    """Embed and store new items in the vector index with metadata."""
    if not items:
        return

    index = _load_index()
    metadata = _load_metadata()

    texts = [f"{it['title']}. {it['summary']}" for it in items]
    vectors = get_embeddings_batch(texts)

    # Already L2-normalized by sentence-transformers (normalize_embeddings=True)
    index.add(vectors)

    for item in items:
        metadata.append({
            "title": item["title"],
            "summary": item["summary"][:500],
            "link": item["link"],
            "date": item["date"],
            "source": item["source"],
            "category": item["category"],
        })

    _save_index(index)
    _save_metadata(metadata)
    log.info(f"  [Memory] Stored {len(items)} new items (total: {index.ntotal})")


def search_similar(text: str, top_k: int = 5) -> list[tuple[dict, float]]:
    """Return the top-k most similar items to the query text, with scores."""
    index = _load_index()
    metadata = _load_metadata()

    if index.ntotal == 0:
        return []

    query_vec = get_embedding(text).reshape(1, -1)

    scores, indices = index.search(query_vec, min(top_k, index.ntotal))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < len(metadata):
            results.append((metadata[idx], float(score)))
    return results


def classify_novelty(items: list[dict]) -> list[dict]:
    """Classify each item as 'novel' or 'recurring' based on vector similarity.

    Returns items annotated with 'novelty' and 'similar_to' fields.
    """
    index = _load_index()
    metadata = _load_metadata()

    if index.ntotal == 0:
        for item in items:
            item["novelty"] = "novel"
            item["similar_to"] = []
        return items

    texts = [f"{it['title']}. {it['summary']}" for it in items]
    vectors = get_embeddings_batch(texts)

    scores, indices = index.search(vectors, min(3, index.ntotal))

    for i, item in enumerate(items):
        top_score = float(scores[i][0])
        if top_score >= config.SIMILARITY_THRESHOLD:
            item["novelty"] = "recurring"
            similar = []
            for s, idx in zip(scores[i], indices[i]):
                if idx < len(metadata) and float(s) >= config.SIMILARITY_THRESHOLD:
                    similar.append({
                        "title": metadata[idx]["title"],
                        "date": metadata[idx].get("date", ""),
                        "score": round(float(s), 3),
                    })
            item["similar_to"] = similar
        else:
            item["novelty"] = "novel"
            item["similar_to"] = []

    return items


def get_recent_items(days: int = 7) -> list[dict]:
    """Retrieve metadata for items stored in the last N days."""
    metadata = _load_metadata()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    return [m for m in metadata if m.get("date", "") >= cutoff]
