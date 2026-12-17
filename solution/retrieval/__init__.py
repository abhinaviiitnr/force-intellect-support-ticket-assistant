"""Hybrid retrieval package (BM25 + local FastEmbed + RRF + exact error-code boost)."""

from solution.retrieval.hybrid import (
    DEFAULT_ERROR_CODE_BOOST,
    DEFAULT_RRF_K,
    EvidenceItem,
    HybridRetriever,
    RetrievalResult,
    extract_error_codes,
    reciprocal_rank_fusion,
    tokenize_for_bm25,
)

__all__ = [
    "DEFAULT_ERROR_CODE_BOOST",
    "DEFAULT_RRF_K",
    "EvidenceItem",
    "HybridRetriever",
    "RetrievalResult",
    "extract_error_codes",
    "reciprocal_rank_fusion",
    "tokenize_for_bm25",
]
