"""Phase 3 unit and integration tests for Gemini structured analysis, guardrails,
confidence calculation, telemetry/cost, failure handling, and RBAC separation.

All standard tests use mocked Gemini responses and never consume API quota.
An opt-in live smoke test is gated behind `RUN_LIVE_GEMINI_SMOKE=1` + `GEMINI_API_KEY`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from solution.analysis.gemini_client import (
    CandidateCitation,
    GeminiAnalysisError,
    GeminiAnalyzer,
    GeminiTicketAnalysis,
    build_generate_config,
    build_http_options,
)
from solution.analysis.postprocess import (
    build_prediction_from_analysis,
    compute_deterministic_confidence,
    contains_technical_leak,
    sanitize_public_solution,
    validate_citations,
)
from solution.config import DEFAULT_GEMINI_MODEL, Settings, load_settings
from solution.indexing.store import build_index, load_index
from solution.models import Prediction, TicketInput
from solution.pipeline import TicketPipeline
from solution.retrieval.hybrid import EvidenceItem, HybridRetriever, RetrievalResult
from solution.schemas import validate_prediction_schema
from solution.security.rbac import render_ticket_view
from solution.telemetry import (
    build_telemetry,
    estimate_gemini_cost_usd,
    resolve_model_pricing,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PAST_TICKETS_PATH = REPO_ROOT / "data" / "tickets" / "past_tickets.json"
MODULES_DIR = REPO_ROOT / "data" / "modules"


class _FakeModelsAPI:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class _FakeGenAIClient:
    def __init__(self, handler: Any) -> None:
        self.models = _FakeModelsAPI(handler)


def _make_ticket(
    *,
    ticket_id: str = "T-90001",
    module: str | None = "finance",
    subject: str = "Two numbers for one click",
    description: str = "One click gives two order numbers after a slow save on 9.2.6.",
    priority: str = "P2",
) -> TicketInput:
    return TicketInput(
        ticket_id=ticket_id,
        created_at="2026-11-03T10:00:00Z",
        client_id="C-063",
        priority=priority,  # type: ignore[arg-type]
        module=module,
        subject=subject,
        description=description,
        attachments_text=None,
    )


def _make_retrieval(
    *,
    tickets: list[EvidenceItem] | None = None,
    modules: list[EvidenceItem] | None = None,
    query_codes: list[str] | None = None,
    unseen_codes: list[str] | None = None,
) -> RetrievalResult:
    t_list = tickets or []
    m_list = modules or []
    return RetrievalResult(
        query="sample query",
        query_error_codes=query_codes or [],
        unseen_error_codes=unseen_codes or [],
        tickets=t_list,
        module_notes=m_list,
        combined=t_list + m_list,
    )


def _ev(
    source_id: str,
    source_type: str = "ticket",
    *,
    semantic: float = 0.84,
    lex_rank: int = 1,
    sem_rank: int = 1,
    matched_codes: list[str] | None = None,
    module: str | None = "sales",
) -> EvidenceItem:
    return EvidenceItem(
        source_id=source_id,
        source_type=source_type,  # type: ignore[arg-type]
        chunk_id=source_id if source_type == "ticket" else f"{source_id}::chunk-01",
        module=module,
        text=f"Evidence text for {source_id}",
        lexical_rank=lex_rank,
        lexical_score=5.0,
        semantic_rank=sem_rank,
        semantic_score=semantic,
        fused_score=0.032,
        matched_error_codes=matched_codes or [],
        metadata={},
    )


# --- 1. Config & SDK schema compatibility ---


def test_default_model_is_gemini_38_flash() -> None:
    settings = load_settings(env={})
    assert DEFAULT_GEMINI_MODEL == "gemini-3.8-flash"
    assert settings.gemini_model == "gemini-3.8-flash"


def test_response_schema_compatible_with_installed_google_genai_sdk() -> None:
    settings = load_settings(env={})
    cfg = build_generate_config(settings)
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is GeminiTicketAnalysis
    assert cfg.thinking_config is not None
    assert cfg.thinking_config.thinking_level == genai_types.ThinkingLevel.LOW
    assert cfg.thinking_config.thinking_budget is None


def test_http_options_configures_bounded_retry_policy_and_excludes_auth_errors() -> None:
    settings = load_settings(
        env={"GEMINI_TIMEOUT_SECONDS": "12.0", "GEMINI_RETRY_ATTEMPTS": "2"}
    )
    opts = build_http_options(settings)
    assert opts.timeout == 12000
    assert opts.retry_options is not None
    assert opts.retry_options.attempts == 2
    assert opts.retry_options.max_delay <= 1.0
    codes = set(opts.retry_options.http_status_codes or [])
    # Transient 503/429 are retried; auth/invalid-request (400/401/403/404) and slow 504 are NOT
    assert 503 in codes
    assert 429 in codes
    assert 400 not in codes
    assert 401 not in codes
    assert 403 not in codes
    assert 404 not in codes
    assert 504 not in codes


def test_config_rejects_invalid_thinking_level_and_unbounded_retries() -> None:
    from solution.config import ConfigurationError

    with pytest.raises(ConfigurationError, match="GEMINI_THINKING_LEVEL"):
        load_settings(env={"GEMINI_THINKING_LEVEL": "ULTRA"})

    with pytest.raises(ConfigurationError, match="GEMINI_RETRY_ATTEMPTS"):
        load_settings(env={"GEMINI_RETRY_ATTEMPTS": "10"})


def test_fallback_latency_includes_model_wait_time_not_just_retrieval(tmp_path: Path) -> None:
    import time

    index_dir = REPO_ROOT / "index"
    if not (index_dir / "manifest.json").exists():
        index_dir = tmp_path / "index"
        build_index(tickets_path=PAST_TICKETS_PATH, modules_dir=MODULES_DIR, index_dir=index_dir)

    loaded = load_index(index_dir)
    retriever = HybridRetriever(loaded)

    def _slow_503(_kw: Any) -> Any:
        time.sleep(0.08)
        raise genai_errors.ServerError(503, {"error": {"message": "high demand"}})

    settings = Settings(gemini_api_key="fake-key", index_dir=index_dir)
    pipeline = TicketPipeline(
        settings=settings,
        retriever=retriever,
        analyzer=GeminiAnalyzer(settings, client=_FakeGenAIClient(_slow_503)),
    )
    pred = pipeline.process_ticket(_make_ticket())
    assert pred.visibility == "manual"
    assert pred.debug is not None
    assert pred.debug["error_category"] == "server_error"
    assert pred.telemetry.latency_ms >= pred.debug["retrieval_latency_ms"] + 60.0


# --- 2. Gemini structured-output parsing & error handling ---


def test_gemini_analyzer_parses_structured_parsed_and_usage() -> None:
    expected = GeminiTicketAnalysis(
        solvable_by_ai=True,
        solvable_reason="Matches known duplicate save issue on 9.2.6.",
        is_clear=True,
        missing_information=[],
        suggested_rewrite=None,
        module="sales",
        requires_technical_team=True,
        evidence_sufficient=True,
        symptom_evidence_agreement="strong",
        solution_summary="Escalated to the technical team for investigation.",
        solution_steps=["Do not retry saving until confirmed."],
        solution_audience="client",
        technical_root_cause="Timed-out save processed twice.",
        technical_fix_steps=["Compare so-save-handler with SO_SAVE_REQUEST and apply HF-9.2.6-044."],
        technical_affected_components=["so-save-handler"],
        citations=[CandidateCitation(id="T-10043", quote="One press makes two order drafts")],
    )
    usage = SimpleNamespace(
        prompt_token_count=1200,
        candidates_token_count=220,
        thoughts_token_count=80,
    )
    fake_client = _FakeGenAIClient(
        lambda _kw: SimpleNamespace(parsed=expected, text=None, usage_metadata=usage)
    )
    analyzer = GeminiAnalyzer(Settings(gemini_api_key="fake"), client=fake_client)
    res = analyzer.analyze(_make_ticket(), _make_retrieval(tickets=[_ev("T-10043")]))

    assert res.analysis.module == "sales"
    assert res.input_tokens == 1200
    assert res.output_tokens == 300  # 220 candidates + 80 thoughts
    assert res.thoughts_tokens == 80
    assert res.usage_known is True
    assert len(fake_client.models.calls) == 1  # single call per ticket


def test_gemini_analyzer_falls_back_to_json_text_and_rejects_malformed() -> None:
    valid_json = GeminiTicketAnalysis(
        solvable_by_ai=False,
        solvable_reason="Training workshop quote request.",
        is_clear=False,
        missing_information=["topic", "attendee count"],
        suggested_rewrite="Specify workshop topic and number of attendees.",
        module="other",
        requires_technical_team=False,
        evidence_sufficient=False,
        symptom_evidence_agreement="none",
    ).model_dump_json()

    fake_ok = _FakeGenAIClient(
        lambda _kw: SimpleNamespace(parsed=None, text=valid_json, usage_metadata=None)
    )
    res = GeminiAnalyzer(Settings(gemini_api_key="fake"), client=fake_ok).analyze(
        _make_ticket(), _make_retrieval()
    )
    assert res.analysis.solvable_by_ai is False
    assert res.usage_known is False

    fake_bad = _FakeGenAIClient(
        lambda _kw: SimpleNamespace(parsed=None, text="{not json", usage_metadata=None)
    )
    with pytest.raises(GeminiAnalysisError) as exc_info:
        GeminiAnalyzer(Settings(gemini_api_key="fake"), client=fake_bad).analyze(
            _make_ticket(), _make_retrieval()
        )
    assert exc_info.value.category == "malformed_response"


def test_gemini_analyzer_handles_timeout_quota_and_missing_key_without_leaking_secret() -> None:
    secret = "AIza-SUPER-SECRET-TEST-KEY"

    # Missing API key
    with pytest.raises(GeminiAnalysisError) as exc_missing:
        GeminiAnalyzer(Settings(gemini_api_key=None)).analyze(_make_ticket(), _make_retrieval())
    assert exc_missing.value.category == "missing_api_key"

    # Timeout
    def _raise_timeout(_kw: Any) -> Any:
        raise TimeoutError("timed out")

    with pytest.raises(GeminiAnalysisError) as exc_to:
        GeminiAnalyzer(Settings(gemini_api_key=secret), client=_FakeGenAIClient(_raise_timeout)).analyze(
            _make_ticket(), _make_retrieval()
        )
    assert exc_to.value.category == "timeout"
    assert secret not in str(exc_to.value)

    # Quota (429 ClientError)
    def _raise_quota(_kw: Any) -> Any:
        raise genai_errors.ClientError(429, {"error": {"message": f"quota exceeded for {secret}"}})

    with pytest.raises(GeminiAnalysisError) as exc_q:
        GeminiAnalyzer(Settings(gemini_api_key=secret), client=_FakeGenAIClient(_raise_quota)).analyze(
            _make_ticket(), _make_retrieval()
        )
    assert exc_q.value.category == "quota_exceeded"
    assert secret not in str(exc_q.value)


# --- 3. Citation allow-list, unseen error codes, technical leak sanitization, confidence ---


def test_citation_allow_list_rejects_fabricated_and_unretrieved_ids() -> None:
    analysis = GeminiTicketAnalysis(
        solvable_by_ai=True,
        solvable_reason="Composite finance issue.",
        is_clear=True,
        module="finance",
        requires_technical_team=True,
        evidence_sufficient=True,
        symptom_evidence_agreement="strong",
        citations=[
            CandidateCitation(id="T-10032", quote="FIN-PRINT-620"),
            CandidateCitation(id="MOD-FINANCE", quote="Show cancelled"),
            CandidateCitation(id="T-99999"),  # fabricated
            CandidateCitation(id="T-10001"),  # exists in KB, NOT retrieved for this ticket
        ],
    )
    retrieval = _make_retrieval(
        tickets=[_ev("T-10032", matched_codes=["FIN-PRINT-620"], module="finance")],
        modules=[_ev("MOD-FINANCE", "module_note", module="finance")],
    )
    valid_kb = frozenset({"T-10032", "T-10001", "MOD-FINANCE"})

    validated, rejected = validate_citations(
        analysis, retrieval, valid_kb, evidence_sufficient=True
    )
    assert [c.id for c in validated] == ["T-10032", "MOD-FINANCE"]
    assert set(rejected) == {"T-99999", "T-10001"}


def test_unseen_error_code_prevents_fabricated_kb_solution() -> None:
    # Even if Gemini mistakenly claims evidence_sufficient=True on unseen FIN-STMT-733,
    # deterministic Python overrides it and clears citations.
    analysis = GeminiTicketAnalysis(
        solvable_by_ai=True,
        solvable_reason="Genuine finance statement issue.",
        is_clear=True,
        module="finance",
        requires_technical_team=False,
        evidence_sufficient=True,
        symptom_evidence_agreement="weak",
        solution_summary="Try changing statement setting X.",
        solution_steps=["Invented step"],
        citations=[CandidateCitation(id="T-10031")],
    )
    retrieval = _make_retrieval(
        tickets=[_ev("T-10031", semantic=0.81, matched_codes=[])],
        query_codes=["FIN-STMT-733"],
        unseen_codes=["FIN-STMT-733"],
    )
    pred = build_prediction_from_analysis(
        ticket_id="T-20018",
        analysis=analysis,
        retrieval=retrieval,
        valid_kb_source_ids=frozenset({"T-10031"}),
        telemetry=build_telemetry(latency_ms=100.0, model="gemini-3.8-flash"),
    )
    assert pred.solvable_by_ai.value is True
    assert pred.visibility == "direct"
    assert pred.citations == []
    assert pred.confidence <= 0.2
    assert pred.debug is not None and pred.debug["unseen_error_override"] is True
    assert validate_prediction_schema(pred.to_json_dict()) == []


def test_technical_leak_sanitizer_and_rbac_views() -> None:
    assert contains_technical_leak("Apply HF-9.2.6-044 to so-save-handler and clear VAL_LOCK.")
    safe_sum, safe_steps, leaked = sanitize_public_solution(
        "Clear VAL_LOCK and restart valuation-worker.",
        ["Apply HF-9.2.6-044", "Avoid posting stock entries until confirmed."],
        requires_technical_team=True,
    )
    assert leaked is True
    assert "VAL_LOCK" not in safe_sum
    assert "HF-9.2.6-044" not in " ".join(safe_steps)
    assert "Avoid posting stock entries until confirmed." in safe_steps

    # Build full technical_restricted prediction and verify RBAC views
    analysis = GeminiTicketAnalysis(
        solvable_by_ai=True,
        solvable_reason="Known duplicate save defect.",
        is_clear=True,
        module="sales",
        requires_technical_team=True,
        evidence_sufficient=True,
        symptom_evidence_agreement="strong",
        solution_summary="Apply HF-9.2.6-044 to so-save-handler.",  # deliberate leak attempt
        solution_steps=["Check SO_SAVE_REQUEST"],
        solution_audience="client",
        technical_root_cause="Timed-out save processed twice.",
        technical_fix_steps=["Compare so-save-handler with SO_SAVE_REQUEST and apply HF-9.2.6-044."],
        technical_affected_components=["so-save-handler"],
        citations=[CandidateCitation(id="T-10043")],
    )
    pred = build_prediction_from_analysis(
        ticket_id="T-20003",
        analysis=analysis,
        retrieval=_make_retrieval(tickets=[_ev("T-10043")]),
        valid_kb_source_ids=frozenset({"T-10043"}),
        telemetry=build_telemetry(latency_ms=250.0, model="gemini-3.8-flash"),
    )
    assert pred.classification.module == "sales"
    assert pred.visibility == "technical_restricted"
    assert pred.debug is not None and pred.debug["technical_leak_sanitized"] is True

    for role in ("client", "support", "functional"):
        view = render_ticket_view(pred, role=role)  # type: ignore[arg-type]
        dumped = json.dumps(view)
        assert "technical_solution" not in view
        assert "HF-9.2.6-044" not in dumped
        assert "SO_SAVE_REQUEST" not in dumped
        assert "so-save-handler" not in dumped

    assigned_dev = render_ticket_view(
        pred, role="developer", user="dev_17", assigned_to="dev_17"
    )
    assert "HF-9.2.6-044" in json.dumps(assigned_dev["technical_solution"])


def test_deterministic_confidence_bounds_and_monotonicity() -> None:
    ret_strong = _make_retrieval(
        tickets=[_ev("T-10032", semantic=0.88, lex_rank=1, sem_rank=1, matched_codes=["FIN-PRINT-620"])],
        modules=[_ev("MOD-FINANCE", "module_note", semantic=0.82, lex_rank=2, sem_rank=2)],
    )
    cites_both = validate_citations(
        GeminiTicketAnalysis(
            solvable_by_ai=True,
            solvable_reason="ok",
            is_clear=True,
            module="finance",
            requires_technical_team=True,
            evidence_sufficient=True,
            symptom_evidence_agreement="strong",
            citations=[CandidateCitation(id="T-10032"), CandidateCitation(id="MOD-FINANCE")],
        ),
        ret_strong,
        frozenset({"T-10032", "MOD-FINANCE"}),
        evidence_sufficient=True,
    )[0]

    conf_clear_strong, _ = compute_deterministic_confidence(
        solvable_by_ai=True,
        is_clear=True,
        evidence_sufficient=True,
        validated_citations=cites_both,
        retrieval=ret_strong,
        symptom_evidence_agreement="strong",
    )
    conf_unclear, _ = compute_deterministic_confidence(
        solvable_by_ai=True,
        is_clear=False,
        evidence_sufficient=True,
        validated_citations=cites_both,
        retrieval=ret_strong,
        symptom_evidence_agreement="strong",
    )
    conf_unsupported, _ = compute_deterministic_confidence(
        solvable_by_ai=True,
        is_clear=True,
        evidence_sufficient=False,
        validated_citations=[],
        retrieval=ret_strong,
        symptom_evidence_agreement="none",
    )
    conf_oos, _ = compute_deterministic_confidence(
        solvable_by_ai=False,
        is_clear=True,
        evidence_sufficient=False,
        validated_citations=[],
        retrieval=ret_strong,
        symptom_evidence_agreement="none",
    )

    assert 0.0 <= conf_oos < conf_unsupported < conf_unclear < conf_clear_strong <= 1.0


def test_cost_calculation_default_and_configurable_override() -> None:
    # Existing gemini-3.8-flash pricing unchanged ($0.75 / $3.75 per 1M)
    cost, found = estimate_gemini_cost_usd(
        model="gemini-3.8-flash",
        input_tokens=1000,
        output_tokens=500,
    )
    assert found is True
    # (1000/1e6)*0.75 + (500/1e6)*3.75 = 0.00075 + 0.001875 = 0.002625
    assert cost == pytest.approx(0.002625, abs=1e-6)

    # Exact match for gemini-3.5-flash-lite ($0.30 / $2.50), NOT gemini-3.5-flash ($1.50 / $9.00)
    lite_pricing = resolve_model_pricing("gemini-3.5-flash-lite")
    assert lite_pricing is not None
    assert lite_pricing.input_per_1m_usd == pytest.approx(0.30)
    assert lite_pricing.output_per_1m_usd == pytest.approx(2.50)

    # Versioned snapshot prefix fallback also picks longest prefix (lite, not flash)
    snap_pricing = resolve_model_pricing("models/gemini-3.5-flash-lite-001")
    assert snap_pricing is not None
    assert snap_pricing.input_per_1m_usd == pytest.approx(0.30)
    assert snap_pricing.output_per_1m_usd == pytest.approx(2.50)

    # Existing gemini-3.5-flash pricing remains unchanged
    flash_pricing = resolve_model_pricing("gemini-3.5-flash")
    assert flash_pricing is not None
    assert flash_pricing.input_per_1m_usd == pytest.approx(1.50)
    assert flash_pricing.output_per_1m_usd == pytest.approx(9.00)

    # Token-based cost calculation for gemini-3.5-flash-lite
    lite_cost, lite_found = estimate_gemini_cost_usd(
        model="gemini-3.5-flash-lite",
        input_tokens=1825,
        output_tokens=303,
    )
    assert lite_found is True
    # (1825/1e6)*0.30 + (303/1e6)*2.50 = 0.0005475 + 0.0007575 = 0.001305
    assert lite_cost == pytest.approx(0.001305, abs=1e-6)

    # Zero-token fallback has zero model cost
    zero_cost, zero_found = estimate_gemini_cost_usd(
        model="gemini-3.5-flash-lite",
        input_tokens=0,
        output_tokens=0,
    )
    assert zero_found is True
    assert zero_cost == 0.0

    # Configurable overrides still work
    override_cost, found_override = estimate_gemini_cost_usd(
        model="gemini-3.5-flash-lite",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        input_price_override=1.50,
        output_price_override=7.50,
    )
    assert found_override is True
    assert override_cost == pytest.approx(9.0, abs=1e-6)


# --- 4. Multi-ticket JSONL batch processing & partial failure resilience ---


def test_pipeline_batch_continues_after_one_gemini_failure(tmp_path: Path) -> None:
    index_dir = REPO_ROOT / "index"
    if not (index_dir / "manifest.json").exists():
        index_dir = tmp_path / "index"
        build_index(tickets_path=PAST_TICKETS_PATH, modules_dir=MODULES_DIR, index_dir=index_dir)

    loaded = load_index(index_dir)
    retriever = HybridRetriever(loaded)

    call_count = 0

    def _handler(_kw: Any) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise TimeoutError("simulated timeout on first ticket")
        if call_count == 2:
            # Out-of-scope ticket
            parsed = GeminiTicketAnalysis(
                solvable_by_ai=False,
                solvable_reason="New feature request outside automated support.",
                is_clear=True,
                module="sales",
                requires_technical_team=False,
                evidence_sufficient=False,
                symptom_evidence_agreement="none",
            )
            return SimpleNamespace(
                parsed=parsed,
                text=None,
                usage_metadata=SimpleNamespace(prompt_token_count=900, candidates_token_count=100, thoughts_token_count=0),
            )
        # Supported unclear ticket
        parsed = GeminiTicketAnalysis(
            solvable_by_ai=True,
            solvable_reason="Known bank upload issue.",
            is_clear=False,
            missing_information=["sample bank file", "saved upload profile"],
            suggested_rewrite="Attach sample bank file and state which upload profile is used for FIN-BANK-014.",
            module="finance",
            requires_technical_team=False,
            evidence_sufficient=True,
            symptom_evidence_agreement="strong",
            solution_summary="Request sample file and upload profile; if header is read as transaction, start at row 2.",
            solution_steps=["Ask for sample file", "Check start row in upload profile"],
            solution_audience="functional",
            citations=[CandidateCitation(id="T-10029", quote="FIN-BANK-014")],
        )
        return SimpleNamespace(
            parsed=parsed,
            text=None,
            usage_metadata=SimpleNamespace(prompt_token_count=1100, candidates_token_count=150, thoughts_token_count=0),
        )

    settings = Settings(gemini_api_key="fake-key", index_dir=index_dir)
    analyzer = GeminiAnalyzer(settings, client=_FakeGenAIClient(_handler))
    pipeline = TicketPipeline(settings=settings, retriever=retriever, analyzer=analyzer)

    in_path = tmp_path / "batch.jsonl"
    out_path = tmp_path / "preds.jsonl"
    records = [
        _make_ticket(ticket_id="T-90011", subject="First fails", description="Will time out.").model_dump(mode="json"),
        _make_ticket(ticket_id="T-90012", subject="Add coupons", description="Build a new birthday coupon feature.").model_dump(mode="json"),
        _make_ticket(ticket_id="T-90013", subject="bank upload again", description="FIN-BANK-014 on bank file, no sample.").model_dump(mode="json"),
    ]
    in_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    preds = pipeline.predict_jsonl(in_path, out_path)
    assert len(preds) == 3
    lines = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [l["ticket_id"] for l in lines] == ["T-90011", "T-90012", "T-90013"]

    # Ticket 1: safe fallback after timeout
    assert lines[0]["visibility"] == "manual"
    assert lines[0]["citations"] == []
    assert lines[0]["debug"]["error_category"] == "timeout"
    assert lines[0]["debug"]["usage_known"] is False

    # Ticket 2: out-of-scope manual
    assert lines[1]["visibility"] == "manual"
    assert lines[1]["solution"] is None
    assert lines[1]["technical_solution"] is None
    assert lines[1]["telemetry"]["input_tokens"] == 900

    # Ticket 3: unclear supported ticket with validated citation
    assert lines[2]["visibility"] == "direct"
    assert lines[2]["clarity"]["is_clear"] is False
    assert lines[2]["clarity"]["suggested_rewrite"]
    assert [c["id"] for c in lines[2]["citations"]] == ["T-10029"]
    assert lines[2]["telemetry"]["cost_usd"] > 0

    for line in lines:
        assert validate_prediction_schema(line) == []
        Prediction.model_validate(line)


# --- 5. Explicit opt-in live Gemini smoke test (never runs in standard pytest) ---


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_GEMINI_SMOKE") != "1" or not os.environ.get("GEMINI_API_KEY"),
    reason="Opt-in live Gemini smoke test (set RUN_LIVE_GEMINI_SMOKE=1 and GEMINI_API_KEY to run).",
)
def test_live_gemini_smoke_single_ticket() -> None:
    settings = load_settings()
    pipeline = TicketPipeline.from_settings(settings)
    ticket = _make_ticket(
        ticket_id="T-99001",
        module="finance",
        subject="Need to see voided payments",
        description="Cash book shows paid items but we also need cancelled payments visible for review.",
        priority="P3",
    )
    pred = pipeline.process_ticket(ticket)
    assert pred.ticket_id == "T-99001"
    assert not (pred.debug or {}).get("fallback"), (
        f"Live Gemini smoke test fell back instead of succeeding: {pred.solvable_by_ai.reason}"
    )
    assert pred.telemetry.input_tokens > 0
    assert pred.telemetry.output_tokens > 0
    assert validate_prediction_schema(pred.to_json_dict()) == []
