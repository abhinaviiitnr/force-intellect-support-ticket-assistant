"""Unit and regression tests for KB chunking, local indexing, and hybrid retrieval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from solution.evaluation.retrieval_diagnostics import (
    build_query_from_ticket_input,
    run_retrieval_diagnostics,
)
from solution.indexing.chunker import (
    MODULE_FILE_TO_ID,
    build_ticket_document,
    chunk_module_note,
    load_all_module_chunks,
)
from solution.indexing.store import (
    INDEX_SCHEMA_VERSION,
    IndexCorruptError,
    IndexIncompatibleError,
    IndexNotFoundError,
    build_index,
    load_index,
)
from solution.retrieval.hybrid import (
    HybridRetriever,
    extract_error_codes,
    reciprocal_rank_fusion,
    tokenize_for_bm25,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PAST_TICKETS_PATH = REPO_ROOT / "data" / "tickets" / "past_tickets.json"
PRACTICE_TICKETS_PATH = REPO_ROOT / "data" / "tickets" / "practice_tickets.json"
MODULES_DIR = REPO_ROOT / "data" / "modules"


def _toy_embedder(texts: Sequence[str]) -> np.ndarray:
    """Deterministic bag-of-keywords embedder for isolated unit tests."""
    vocab = [
        "valuation",
        "lock",
        "pdf",
        "font",
        "bank",
        "cancelled",
        "surplus",
        "return",
        "serial",
        "zero",
        "payroll",
        "slip",
    ]
    mat = np.zeros((len(texts), len(vocab) + 1), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        lower = text.lower()
        for col_idx, word in enumerate(vocab):
            if word in lower:
                mat[row_idx, col_idx] = 1.0
        mat[row_idx, -1] = 0.05  # avoid zero vector
    return mat


# --- 1. Chunking & Document Construction Tests ---


def test_build_ticket_document_includes_all_fields_and_metadata() -> None:
    raw = {
        "ticket_id": "T-10047",
        "created_at": "2026-01-01T00:00:00Z",
        "client_id": "C-001",
        "priority": "P3",
        "module": "sales",
        "subject": "upload wrong",
        "description": "PRC-CAT-011 upload stuck pls help",
        "attachments_text": None,
        "root_cause": "Supplier part numbers were not mapped to internal items.",
        "solution": "Add item mapping in Supplier Catalogue.",
        "resolution_steps": ["Open Supplier Catalogue > Item Mapping", "Preview and import"],
        "error_codes": ["PRC-CAT-011"],
        "config_keys": [],
        "resolved_by_role": "functional",
        "time_to_resolve_hours": 2,
    }
    doc = build_ticket_document(raw)
    assert doc.source_id == "T-10047"
    assert doc.source_type == "ticket"
    assert doc.error_codes == ["PRC-CAT-011"]
    assert doc.metadata["resolved_by_role"] == "functional"
    assert doc.metadata["priority"] == "P3"
    assert "Supplier Catalogue > Item Mapping" in doc.searchable_text
    assert "not mapped to internal items" in doc.searchable_text


def test_build_ticket_document_refuses_practice_gold_format() -> None:
    with pytest.raises(ValueError, match="Refusing to index"):
        build_ticket_document({"input": {"ticket_id": "T-20001"}, "gold": {}})


def test_module_note_chunking_preserves_official_ids_and_bullets() -> None:
    chunks = load_all_module_chunks(MODULES_DIR)
    assert len(chunks) >= 30  # 5 modules x (overview + ~6 bullets each)

    expected_ids = {pair[0] for pair in MODULE_FILE_TO_ID.values()}
    found_ids = {c.source_id for c in chunks}
    assert found_ids == expected_ids
    assert all(c.source_type == "module_note" for c in chunks)
    assert all(c.chunk_id.startswith(f"{c.source_id}::chunk-") for c in chunks)

    # Confirm procurement surplus refusal bullet is its own focused chunk
    proc_chunks = chunk_module_note(MODULES_DIR / "procurement.txt")
    assert any("buyer refuses" in c.text.lower() for c in proc_chunks)


def test_chunk_module_note_rejects_unknown_module(tmp_path: Path) -> None:
    bogus = tmp_path / "unknown_mod.txt"
    bogus.write_text("some note", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown module note"):
        chunk_module_note(bogus)


# --- 2. BM25, Embeddings, RRF, and Error-Code Boost Unit Tests ---


def test_extract_error_codes_and_bm25_tokenization() -> None:
    text = "FIN-PRINT-620 on T-20011 and INV-310; see MOD-FINANCE and use-by date on 9.2.6."
    assert extract_error_codes(text) == ["FIN-PRINT-620", "INV-310"]

    tokens = tokenize_for_bm25("FIN-BANK-014 failed on 9.2.6")
    assert "fin-bank-014" in tokens
    assert "9.2.6" in tokens


def test_rrf_and_error_code_boost_ordering() -> None:
    score_top = reciprocal_rank_fusion(1, 1)
    score_low = reciprocal_rank_fusion(10, 10)
    assert score_top > score_low

    score_boosted = reciprocal_rank_fusion(5, 5, error_code_matches=1)
    score_unboosted = reciprocal_rank_fusion(5, 5, error_code_matches=0)
    assert score_boosted > score_unboosted


def test_hybrid_retriever_lexical_semantic_and_error_code_boost(tmp_path: Path) -> None:
    index_dir = tmp_path / "toy_index"
    build_index(
        tickets_path=PAST_TICKETS_PATH,
        modules_dir=MODULES_DIR,
        index_dir=index_dir,
        embedding_model="toy-embedder",
        embed_fn=_toy_embedder,
    )
    retriever = HybridRetriever.from_index_dir(
        index_dir, expected_embedding_model="toy-embedder", embed_fn=_toy_embedder
    )

    # Exact error-code boost should lift T-10032 to #1 ticket for FIN-PRINT-620
    res = retriever.retrieve("FIN-PRINT-620 blank pdf fonts missing", top_k_tickets=3, top_k_modules=3)
    assert res.tickets[0].source_id == "T-10032"
    assert "FIN-PRINT-620" in res.tickets[0].matched_error_codes
    assert res.has_exact_error_code_match is True
    assert res.unseen_error_codes == []
    assert len(res.module_notes) == 3

    # Unseen error code is explicitly tracked
    res_unseen = retriever.retrieve("FIN-STMT-733 statement misses a bill")
    assert res_unseen.unseen_error_codes == ["FIN-STMT-733"]
    assert res_unseen.has_exact_error_code_match is False


# --- 3. Index Idempotency, Validation & Error Handling Tests ---


def test_index_idempotency_and_valid_source_ids(tmp_path: Path) -> None:
    idx1 = tmp_path / "idx1"
    idx2 = tmp_path / "idx2"

    r1 = build_index(
        tickets_path=PAST_TICKETS_PATH,
        modules_dir=MODULES_DIR,
        index_dir=idx1,
        embedding_model="toy-embedder",
        embed_fn=_toy_embedder,
    )
    r2 = build_index(
        tickets_path=PAST_TICKETS_PATH,
        modules_dir=MODULES_DIR,
        index_dir=idx2,
        embedding_model="toy-embedder",
        embed_fn=_toy_embedder,
    )

    assert r1.n_tickets == 60
    assert r1.n_module_chunks == r2.n_module_chunks
    assert (idx1 / "manifest.json").read_bytes() == (idx2 / "manifest.json").read_bytes()
    assert (idx1 / "documents.json").read_bytes() == (idx2 / "documents.json").read_bytes()
    assert np.array_equal(np.load(idx1 / "embeddings.npy"), np.load(idx2 / "embeddings.npy"))

    # All 65 valid source IDs (60 past tickets + 5 module notes), zero fabricated IDs
    loaded = load_index(idx1, expected_embedding_model="toy-embedder")
    assert len(loaded.valid_source_ids) == 65
    assert "T-10001" in loaded.valid_source_ids
    assert "T-10060" in loaded.valid_source_ids
    assert "T-20001" not in loaded.valid_source_ids
    for mod_id, _ in MODULE_FILE_TO_ID.values():
        assert mod_id in loaded.valid_source_ids


def test_index_refuses_practice_tickets_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Refusing to index practice_tickets.json"):
        build_index(
            tickets_path=PRACTICE_TICKETS_PATH,
            modules_dir=MODULES_DIR,
            index_dir=tmp_path / "bad_idx",
            embedding_model="toy-embedder",
            embed_fn=_toy_embedder,
        )


def test_load_index_missing_corrupt_and_incompatible(tmp_path: Path) -> None:
    with pytest.raises(IndexNotFoundError):
        load_index(tmp_path / "missing")

    idx = tmp_path / "idx"
    build_index(
        tickets_path=PAST_TICKETS_PATH,
        modules_dir=MODULES_DIR,
        index_dir=idx,
        embedding_model="toy-embedder",
        embed_fn=_toy_embedder,
    )

    # Incompatible embedding model
    with pytest.raises(IndexIncompatibleError, match="embedding model"):
        load_index(idx, expected_embedding_model="other-model")

    # Incompatible schema version
    manifest_path = idx / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = "0.0.1"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(IndexIncompatibleError, match="schema version"):
        load_index(idx, expected_embedding_model="toy-embedder")

    # Corrupt JSON
    manifest["schema_version"] = INDEX_SCHEMA_VERSION
    manifest_path.write_text("{broken json", encoding="utf-8")
    with pytest.raises(IndexCorruptError):
        load_index(idx, expected_embedding_model="toy-embedder")


# --- 4. Real FastEmbed (BAAI/bge-small-en-v1.5) Retrieval Regression Tests ---


@pytest.fixture(scope="module")
def real_retriever(tmp_path_factory: pytest.TempPathFactory) -> HybridRetriever:
    """Build or reuse a real BAAI/bge-small-en-v1.5 index once for the test module."""
    repo_index = REPO_ROOT / "index"
    if (repo_index / "manifest.json").exists():
        return HybridRetriever.from_index_dir(repo_index)
    idx_dir = tmp_path_factory.mktemp("bge_index")
    build_index(
        tickets_path=PAST_TICKETS_PATH,
        modules_dir=MODULES_DIR,
        index_dir=idx_dir,
    )
    return HybridRetriever.from_index_dir(idx_dir)


def _practice_query(ticket_id: str) -> str:
    records = json.loads(PRACTICE_TICKETS_PATH.read_text(encoding="utf-8"))
    for item in records:
        if item["input"]["ticket_id"] == ticket_id:
            return build_query_from_ticket_input(item["input"])
    raise KeyError(ticket_id)


def test_regression_paraphrased_t20003_retrieves_t10043(real_retriever: HybridRetriever) -> None:
    res = real_retriever.retrieve(_practice_query("T-20003"), top_k_tickets=5, top_k_modules=4)
    ticket_ids = [item.source_id for item in res.tickets]
    assert "T-10043" in ticket_ids[:3]


def test_regression_vague_past_ticket_t20005_retrieves_t10047(real_retriever: HybridRetriever) -> None:
    res = real_retriever.retrieve(_practice_query("T-20005"), top_k_tickets=5, top_k_modules=4)
    ticket_ids = [item.source_id for item in res.tickets]
    assert "T-10047" in ticket_ids[:5]


def test_regression_t20009_surfaces_mod_procurement_for_refused_surplus(
    real_retriever: HybridRetriever,
) -> None:
    res = real_retriever.retrieve(_practice_query("T-20009"), top_k_tickets=5, top_k_modules=4)
    mod_ids = [item.source_id for item in res.module_notes]
    assert "MOD-PROCUREMENT" in mod_ids[:2]
    assert any(
        item.source_id == "MOD-PROCUREMENT" and "buyer refuses" in item.text.lower()
        for item in res.module_notes[:2]
    )


@pytest.mark.parametrize(
    ("ticket_id", "expected_ticket", "expected_module"),
    [
        ("T-20011", "T-10032", "MOD-FINANCE"),
        ("T-20012", "T-10035", "MOD-INVENTORY"),
        ("T-20013", "T-10042", "MOD-SALES"),
        ("T-20014", "T-10049", "MOD-PROCUREMENT"),
        ("T-20015", "T-10050", "MOD-HR_PAYROLL"),
    ],
)
def test_regression_composite_tickets_retrieve_both_sources(
    real_retriever: HybridRetriever,
    ticket_id: str,
    expected_ticket: str,
    expected_module: str,
) -> None:
    res = real_retriever.retrieve(_practice_query(ticket_id), top_k_tickets=5, top_k_modules=4)
    ticket_ids = [item.source_id for item in res.tickets]
    module_ids = [item.source_id for item in res.module_notes]
    assert expected_ticket in ticket_ids
    assert expected_module in module_ids


def test_regression_unsupported_t20018_flags_unseen_error_code(
    real_retriever: HybridRetriever,
) -> None:
    res = real_retriever.retrieve(_practice_query("T-20018"), top_k_tickets=5, top_k_modules=4)
    assert res.unseen_error_codes == ["FIN-STMT-733"]
    assert res.has_exact_error_code_match is False


def test_offline_retrieval_diagnostics_runs_cleanly(real_retriever: HybridRetriever) -> None:
    report = run_retrieval_diagnostics(
        retriever=real_retriever, practice_path=PRACTICE_TICKETS_PATH
    )
    assert report["n_total"] == 20
    assert report["n_with_gold_sources"] == 15
    assert report["recall_at_5"] >= 0.8
    assert report["composite_full_recall_in_pool"] == 5
