"""Hybrid lexical (BM25) + local semantic (FastEmbed) retriever with RRF and error-code boost."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rank_bm25 import BM25Okapi

from solution.indexing.chunker import IndexDocument
from solution.indexing.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbedFn,
    embed_query,
)
from solution.indexing.store import LoadedIndex, load_index

# Matches ERP error codes like FIN-BANK-014, INV-310, SEC-403, PRC-GR-055, FIN-STMT-733
ERROR_CODE_PATTERN = re.compile(r"\b([A-Z]{2,5}-[A-Z0-9]+(?:-[A-Z0-9]+)*)\b")
# Preserves hyphenated codes (fin-bank-014), version numbers (9.2.6), and alphanumeric words
BM25_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")

DEFAULT_RRF_K = 60
DEFAULT_ERROR_CODE_BOOST = 0.015


def extract_error_codes(text: str) -> list[str]:
    """Extract unique ERP error codes from free text, excluding ticket/module IDs."""
    seen: list[str] = []
    for match in ERROR_CODE_PATTERN.findall(text.upper()):
        if match.startswith("MOD-"):
            continue
        if re.match(r"^T-\d{4,6}$", match):
            continue
        if re.match(r"^C-\d+$", match):
            continue
        if re.match(r"^HF-\d", match):
            continue
        # Require at least one digit so plain hyphenated words like "USE-BY" are not treated as error codes
        if not any(ch.isdigit() for ch in match):
            continue
        if match not in seen:
            seen.append(match)
    return seen


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 while preserving hyphenated codes and version strings."""
    lowered = text.lower()
    tokens = BM25_TOKEN_PATTERN.findall(lowered)
    # Also emit individual sub-tokens of hyphenated compounds so partial matches work
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            expanded.extend(parts)
    return expanded


@dataclass(frozen=True)
class EvidenceItem:
    """One ranked evidence item returned by the hybrid retriever."""

    source_id: str
    source_type: Literal["ticket", "module_note"]
    chunk_id: str
    module: str | None
    text: str
    lexical_rank: int
    lexical_score: float
    semantic_rank: int
    semantic_score: float
    fused_score: float
    matched_error_codes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "chunk_id": self.chunk_id,
            "module": self.module,
            "text": self.text,
            "lexical_rank": self.lexical_rank,
            "lexical_score": round(self.lexical_score, 6),
            "semantic_rank": self.semantic_rank,
            "semantic_score": round(self.semantic_score, 6),
            "fused_score": round(self.fused_score, 6),
            "matched_error_codes": list(self.matched_error_codes),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RetrievalResult:
    """Structured output of a hybrid retrieval query."""

    query: str
    query_error_codes: list[str]
    unseen_error_codes: list[str]
    tickets: list[EvidenceItem]
    module_notes: list[EvidenceItem]
    combined: list[EvidenceItem]

    @property
    def max_semantic_score(self) -> float:
        if not self.combined:
            return 0.0
        return max(item.semantic_score for item in self.combined)

    @property
    def has_exact_error_code_match(self) -> bool:
        return any(bool(item.matched_error_codes) for item in self.combined)


def reciprocal_rank_fusion(
    lexical_rank: int,
    semantic_rank: int,
    *,
    rrf_k: int = DEFAULT_RRF_K,
    error_code_matches: int = 0,
    error_code_boost: float = DEFAULT_ERROR_CODE_BOOST,
) -> float:
    """Compute Reciprocal Rank Fusion score plus calibrated exact error-code boost."""
    base = (1.0 / (rrf_k + lexical_rank)) + (1.0 / (rrf_k + semantic_rank))
    if error_code_matches > 0:
        base += error_code_boost * min(error_code_matches, 2)
    return base


def _dense_ranks(scores: np.ndarray) -> np.ndarray:
    """Convert a 1D score array into 1-based descending ranks (deterministic tie-break)."""
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


class HybridRetriever:
    """Local hybrid BM25 + FastEmbed retriever over past tickets and module notes."""

    def __init__(
        self,
        loaded_index: LoadedIndex,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        error_code_boost: float = DEFAULT_ERROR_CODE_BOOST,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        self._index = loaded_index
        self._rrf_k = rrf_k
        self._error_code_boost = error_code_boost
        self._embed_fn = embed_fn
        self._embedding_model: str = str(
            loaded_index.manifest.get("embedding_model", DEFAULT_EMBEDDING_MODEL)
        )

        self._documents: list[IndexDocument] = loaded_index.documents
        self._embeddings: np.ndarray = loaded_index.embeddings
        self._tokenized_corpus = [
            tokenize_for_bm25(doc.searchable_text) for doc in self._documents
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        self._kb_error_codes: frozenset[str] = frozenset(
            code.upper() for doc in self._documents for code in doc.error_codes
        )

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Path,
        *,
        expected_embedding_model: str | None = DEFAULT_EMBEDDING_MODEL,
        rrf_k: int = DEFAULT_RRF_K,
        error_code_boost: float = DEFAULT_ERROR_CODE_BOOST,
        embed_fn: EmbedFn | None = None,
    ) -> HybridRetriever:
        loaded = load_index(index_dir, expected_embedding_model=expected_embedding_model)
        return cls(
            loaded,
            rrf_k=rrf_k,
            error_code_boost=error_code_boost,
            embed_fn=embed_fn,
        )

    @property
    def valid_source_ids(self) -> frozenset[str]:
        return self._index.valid_source_ids

    @property
    def kb_error_codes(self) -> frozenset[str]:
        return self._kb_error_codes

    def _embed_query(self, query: str) -> np.ndarray:
        if self._embed_fn is not None:
            vec = np.asarray(self._embed_fn([query]), dtype=np.float32)
            if vec.ndim == 2:
                vec = vec[0]
            norm = float(np.linalg.norm(vec))
            return (vec / norm).astype(np.float32) if norm > 0 else vec
        return embed_query(query, model_name=self._embedding_model)

    def retrieve(
        self,
        query: str,
        *,
        top_k_tickets: int = 5,
        top_k_modules: int = 4,
    ) -> RetrievalResult:
        """Retrieve ranked ticket evidence, module-note evidence, and combined ranking."""
        query_codes = extract_error_codes(query)
        query_code_set = set(query_codes)
        unseen_codes = [c for c in query_codes if c not in self._kb_error_codes]

        query_tokens = tokenize_for_bm25(query)
        lexical_scores = (
            np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float64)
            if query_tokens
            else np.zeros(len(self._documents), dtype=np.float64)
        )

        q_vec = self._embed_query(query)
        semantic_scores = (self._embeddings @ q_vec).astype(np.float64)

        lexical_ranks = _dense_ranks(lexical_scores)
        semantic_ranks = _dense_ranks(semantic_scores)

        items: list[EvidenceItem] = []
        for idx, doc in enumerate(self._documents):
            doc_codes = [c.upper() for c in doc.error_codes]
            matched = [c for c in doc_codes if c in query_code_set]
            fused = reciprocal_rank_fusion(
                int(lexical_ranks[idx]),
                int(semantic_ranks[idx]),
                rrf_k=self._rrf_k,
                error_code_matches=len(matched),
                error_code_boost=self._error_code_boost,
            )
            items.append(
                EvidenceItem(
                    source_id=doc.source_id,
                    source_type=doc.source_type,
                    chunk_id=doc.chunk_id,
                    module=doc.module,
                    text=doc.text,
                    lexical_rank=int(lexical_ranks[idx]),
                    lexical_score=float(lexical_scores[idx]),
                    semantic_rank=int(semantic_ranks[idx]),
                    semantic_score=float(semantic_scores[idx]),
                    fused_score=float(fused),
                    matched_error_codes=matched,
                    metadata=doc.metadata,
                )
            )

        items.sort(
            key=lambda x: (-x.fused_score, -x.semantic_score, -x.lexical_score, x.chunk_id)
        )

        ticket_items = [x for x in items if x.source_type == "ticket"][: max(0, top_k_tickets)]
        module_items = [x for x in items if x.source_type == "module_note"][: max(0, top_k_modules)]

        combined_limit = max(0, top_k_tickets) + max(0, top_k_modules)
        combined_items = items[:combined_limit]

        return RetrievalResult(
            query=query,
            query_error_codes=query_codes,
            unseen_error_codes=unseen_codes,
            tickets=ticket_items,
            module_notes=module_items,
            combined=combined_items,
        )
