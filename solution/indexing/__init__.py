"""Knowledge-base indexing package."""

from solution.indexing.chunker import (
    MODULE_FILE_TO_ID,
    IndexDocument,
    build_ticket_document,
    chunk_module_note,
    load_all_module_chunks,
)
from solution.indexing.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    embed_query,
    embed_texts,
    get_embedding_model,
)
from solution.indexing.store import (
    INDEX_SCHEMA_VERSION,
    IndexBuildResult,
    IndexCorruptError,
    IndexErrorBase,
    IndexIncompatibleError,
    IndexNotFoundError,
    LoadedIndex,
    build_index,
    load_index,
)

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "INDEX_SCHEMA_VERSION",
    "IndexBuildResult",
    "IndexCorruptError",
    "IndexDocument",
    "IndexErrorBase",
    "IndexIncompatibleError",
    "IndexNotFoundError",
    "LoadedIndex",
    "MODULE_FILE_TO_ID",
    "build_index",
    "build_ticket_document",
    "chunk_module_note",
    "embed_query",
    "embed_texts",
    "get_embedding_model",
    "load_all_module_chunks",
    "load_index",
]
