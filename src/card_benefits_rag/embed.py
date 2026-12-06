"""Turn text into embedding vectors with a small local model (free, runs offline).

Model: BAAI/bge-small-en-v1.5
- 384 numbers per text, reads up to 512 tokens, fast on a CPU.
- Downloaded once (~130 MB) from Hugging Face, then cached on your machine.
- bge models work best when *questions* get a short instruction in front of them;
  the document chunks are embedded as-is.
"""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def load_model() -> SentenceTransformer:
    """Load the model once and reuse it."""
    return SentenceTransformer(MODEL_NAME)


def embed_passages(texts: list[str]) -> np.ndarray:
    """Embed document chunks. Returns an array of shape (len(texts), 384)."""
    return load_model().encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,  # length 1, so a dot product = cosine similarity
        show_progress_bar=True,
    )


def embed_query(question: str) -> np.ndarray:
    """Embed one question. Returns an array of shape (384,)."""
    return load_model().encode(QUERY_PREFIX + question, normalize_embeddings=True)