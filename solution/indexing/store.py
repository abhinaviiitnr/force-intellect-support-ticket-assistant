"""Idempotent local index persistence and validation under `index/`.

Stores:
- `manifest.json`: schema version, model metadata, source checksums, valid KB source IDs.
- `documents.json`: deterministically ordered IndexDocument list.
- `embeddings.npy`: L2-normalized float32 embedding matrix aligned 1:1 with documents.json.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from solution.indexing.chunker import (
    IndexDocument,
    build_ticket_document,
    load_all_module_chunks,
)
from solution.indexing.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbedFn,
    embed_texts,
)

INDEX_SCHEMA_VERSION = "1.0.0"
MANIFEST_FILENAME = "manifest.json"
DOCUMENTS_FILENAME = "documents.json"
EMBEDDINGS_FILENAME = "embeddings.npy"


class IndexErrorBase(RuntimeError):
    """Base error for local index loading and validation."""


class IndexNotFoundError(IndexErrorBase):
    """Raised when the local index directory or required files do not exist."""


class IndexCorruptError(IndexErrorBase):
    """Raised when index files are malformed or internally inconsistent."""


class IndexIncompatibleError(IndexErrorBase):
    """Raised when an existing index has an outdated schema version or different model."""


@dataclass(frozen=True)
class IndexBuildResult:
    """Summary returned after building the local knowledge-base index."""

    index_dir: Path
    schema_version: str
    embedding_model: str
    embedding_dim: int
    n_tickets: int
    n_module_chunks: int
    total_documents: int
    index_size_bytes: int
    build_time_seconds: float
    valid_source_ids: list[str]


@dataclass
class LoadedIndex:
    """In-memory representation of a validated local knowledge-base index."""

    manifest: dict[str, Any]
    documents: list[IndexDocument]
    embeddings: np.ndarray
    valid_source_ids: frozenset[str]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compute_modules_sha256(modules_dir: Path) -> str:
    hasher = hashlib.sha256()
    for path in sorted(modules_dir.glob("*.txt")):
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def build_index(
    *,
    tickets_path: Path,
    modules_dir: Path,
    index_dir: Path,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embed_fn: EmbedFn | None = None,
) -> IndexBuildResult:
    """Build (or deterministically rebuild) the local knowledge-base index.

    Never indexes practice_tickets.json and never modifies source datasets.
    """
    t0 = time.perf_counter()

    if not tickets_path.exists():
        raise FileNotFoundError(f"Tickets file not found: {tickets_path}")
    if tickets_path.name.lower() == "practice_tickets.json":
        raise ValueError(
            "Refusing to index practice_tickets.json. "
            "Practice tickets are for offline evaluation only."
        )

    raw_bytes = tickets_path.read_bytes()
    try:
        raw_tickets = json.loads(raw_bytes.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {tickets_path}: {exc.msg}") from exc
    if not isinstance(raw_tickets, list) or not raw_tickets:
        raise ValueError(f"Expected a non-empty JSON list in {tickets_path}.")

    ticket_docs = [build_ticket_document(item) for item in raw_tickets]
    module_docs = load_all_module_chunks(modules_dir)

    # Deterministic ordering guarantees idempotency across rebuilds
    all_docs = sorted(
        ticket_docs + module_docs,
        key=lambda d: (0 if d.source_type == "ticket" else 1, d.source_id, d.chunk_id),
    )

    texts = [doc.searchable_text for doc in all_docs]
    if embed_fn is not None:
        embeddings = np.asarray(embed_fn(texts), dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        embeddings = (embeddings / norms).astype(np.float32)
    else:
        embeddings = embed_texts(texts, model_name=embedding_model)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(all_docs):
        raise ValueError(
            f"Embedding matrix shape {embeddings.shape} does not match document count {len(all_docs)}."
        )

    valid_source_ids = sorted({doc.source_id for doc in all_docs})
    embedding_dim = int(embeddings.shape[1])

    manifest = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
        "n_tickets": len(ticket_docs),
        "n_module_chunks": len(module_docs),
        "total_documents": len(all_docs),
        "tickets_source_sha256": _sha256_bytes(raw_bytes),
        "modules_sha256": _compute_modules_sha256(modules_dir),
        "valid_source_ids": valid_source_ids,
    }

    index_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = index_dir / MANIFEST_FILENAME
    docs_path = index_dir / DOCUMENTS_FILENAME
    emb_path = index_dir / EMBEDDINGS_FILENAME

    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    docs_path.write_text(
        json.dumps(
            [doc.to_dict() for doc in all_docs],
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    np.save(emb_path, embeddings)

    total_bytes = sum(p.stat().st_size for p in (manifest_path, docs_path, emb_path))
    elapsed = round(time.perf_counter() - t0, 3)

    return IndexBuildResult(
        index_dir=index_dir,
        schema_version=INDEX_SCHEMA_VERSION,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
        n_tickets=len(ticket_docs),
        n_module_chunks=len(module_docs),
        total_documents=len(all_docs),
        index_size_bytes=total_bytes,
        build_time_seconds=elapsed,
        valid_source_ids=valid_source_ids,
    )


def load_index(
    index_dir: Path,
    *,
    expected_embedding_model: str | None = DEFAULT_EMBEDDING_MODEL,
) -> LoadedIndex:
    """Load and validate an existing local index from disk."""
    manifest_path = index_dir / MANIFEST_FILENAME
    docs_path = index_dir / DOCUMENTS_FILENAME
    emb_path = index_dir / EMBEDDINGS_FILENAME

    missing = [p for p in (manifest_path, docs_path, emb_path) if not p.exists()]
    if missing:
        raise IndexNotFoundError(
            f"Index not found or incomplete in {index_dir} (missing {[p.name for p in missing]}). "
            "Run `python -m solution index --tickets data/tickets/past_tickets.json` first."
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_docs = json.loads(docs_path.read_text(encoding="utf-8"))
        embeddings = np.load(emb_path, allow_pickle=False)
    except Exception as exc:
        raise IndexCorruptError(
            f"Failed to read index files in {index_dir}: {exc}. Rebuild the index."
        ) from exc

    if not isinstance(manifest, dict) or not isinstance(raw_docs, list):
        raise IndexCorruptError(f"Corrupt index structure in {index_dir}. Rebuild the index.")

    found_version = manifest.get("schema_version")
    if found_version != INDEX_SCHEMA_VERSION:
        raise IndexIncompatibleError(
            f"Index schema version {found_version!r} is incompatible with expected "
            f"{INDEX_SCHEMA_VERSION!r}. Rebuild with `python -m solution index --tickets data/tickets/past_tickets.json`."
        )

    found_model = manifest.get("embedding_model")
    if expected_embedding_model and found_model != expected_embedding_model:
        raise IndexIncompatibleError(
            f"Index embedding model {found_model!r} does not match expected "
            f"{expected_embedding_model!r}. Rebuild the index."
        )

    try:
        documents = [IndexDocument.from_dict(item) for item in raw_docs]
    except Exception as exc:
        raise IndexCorruptError(f"Corrupt document entries in {docs_path}: {exc}") from exc

    if embeddings.ndim != 2 or embeddings.shape[0] != len(documents):
        raise IndexCorruptError(
            f"Index embedding count ({embeddings.shape}) does not match documents ({len(documents)})."
        )

    valid_source_ids = frozenset(doc.source_id for doc in documents)
    return LoadedIndex(
        manifest=manifest,
        documents=documents,
        embeddings=embeddings.astype(np.float32),
        valid_source_ids=valid_source_ids,
    )
