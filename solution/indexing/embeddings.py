"""Local CPU semantic embedding wrapper using FastEmbed (BAAI/bge-small-en-v1.5).

Loads the embedding model once per process via an LRU cache so per-query latency
never pays model initialization overhead.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Sequence

import numpy as np

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

EmbedFn = Callable[[Sequence[str]], np.ndarray]


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Return a cached FastEmbed TextEmbedding instance (CPU inference)."""
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def embed_texts(
    texts: Sequence[str],
    *,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> np.ndarray:
    """Embed a sequence of texts into L2-normalized float32 vectors."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    model = get_embedding_model(model_name)
    vectors = list(model.embed(list(texts)))
    return _normalize_rows(np.vstack(vectors))


def embed_query(
    query: str,
    *,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> np.ndarray:
    """Embed a single query string into a 1D L2-normalized float32 vector."""
    matrix = embed_texts([query], model_name=model_name)
    return matrix[0]
