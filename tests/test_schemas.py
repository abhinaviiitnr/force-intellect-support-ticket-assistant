"""Unit tests for data models, schema validation, cross-field invariants, and config."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from solution.config import ConfigurationError, load_settings
from solution.models import MetricsReport, Prediction, TicketInput
from solution.schemas import (
    validate_metrics_schema,
    validate_prediction_schema,
    validate_ticket_input_schema,
)


def _valid_ticket_dict() -> dict[str, Any]:
    return {
        "ticket_id": "T-90001",
        "created_at": "2026-11-01T10:00:00Z",
        "client_id": "C-014",
        "priority": "P2",
        "module": "inventory",
        "subject": "Stock value run stopped",
        "description": "INV-VAL-900 in batch log.",
        "attachments_text": None,
    }


def _valid_direct_prediction_dict() -> dict[str, Any]:
    return {
        "ticket_id": "T-90002",
        "solvable_by_ai": {
            "value": True,
            "confidence": 0.9,
            "reason": "Matches documented cash book display setting.",
        },
        "clarity": {
            "is_clear": True,
            "missing_information": [],
            "suggested_rewrite": None,
        },
        "classification": {"module": "finance"},
        "requires_technical_team": False,
        "visibility": "direct",
        "solution": {
            "summary": "Turn on Show cancelled in the cash book.",
            "steps": ["Open Cash Book", "Enable Show cancelled"],
            "audience": "client",
        },
        "technical_solution": None,
        "citations": [
            {
                "source_type": "module_note",
                "id": "MOD-FINANCE",
                "relevance": 0.85,
                "quote": "turn on Show cancelled",
            }
        ],
        "similar_ticket_ids": [],
        "confidence": 0.85,
        "telemetry": {
            "latency_ms": 120.5,
            "input_tokens": 500,
            "output_tokens": 120,
            "cost_usd": 0.0005,
            "model": "gemini-2.5-flash",
        },
    }


# --- TicketInput tests ---


def test_valid_ticket_input_passes_model_and_schema() -> None:
    payload = _valid_ticket_dict()
    ticket = TicketInput.model_validate(payload)
    assert ticket.ticket_id == "T-90001"
    assert ticket.priority == "P2"
    assert validate_ticket_input_schema(payload) == []


def test_ticket_input_allows_omitted_optional_fields() -> None:
    payload = {
        "ticket_id": "T-1234",
        "created_at": "2026-11-01T10:00:00Z",
        "client_id": "C-001",
        "subject": "Help",
        "description": "Something failed.",
    }
    ticket = TicketInput.model_validate(payload)
    assert ticket.priority is None
    assert ticket.module is None
    assert ticket.attachments_text is None
    assert validate_ticket_input_schema(payload) == []


@pytest.mark.parametrize(
    "bad_id",
    ["T-123", "T-1234567", "TICKET-10001", "10001", ""],
)
def test_ticket_input_rejects_invalid_ticket_id(bad_id: str) -> None:
    payload = _valid_ticket_dict()
    payload["ticket_id"] = bad_id
    with pytest.raises(ValidationError):
        TicketInput.model_validate(payload)


def test_ticket_input_rejects_invalid_priority_and_null_priority() -> None:
    payload = _valid_ticket_dict()
    payload["priority"] = "P5"
    with pytest.raises(ValidationError):
        TicketInput.model_validate(payload)

    payload["priority"] = None
    with pytest.raises(ValidationError):
        TicketInput.model_validate(payload)


def test_ticket_input_rejects_extra_fields() -> None:
    payload = _valid_ticket_dict()
    payload["unexpected"] = "nope"
    with pytest.raises(ValidationError):
        TicketInput.model_validate(payload)


def test_ticket_input_rejects_invalid_created_at() -> None:
    payload = _valid_ticket_dict()
    payload["created_at"] = "not-a-timestamp"
    with pytest.raises(ValidationError):
        TicketInput.model_validate(payload)


# --- Prediction model & boundary tests ---


def test_valid_direct_prediction_passes_model_and_schema() -> None:
    payload = _valid_direct_prediction_dict()
    pred = Prediction.model_validate(payload)
    assert pred.visibility == "direct"
    assert validate_prediction_schema(pred.to_json_dict()) == []


@pytest.mark.parametrize("valid_conf", [0.0, 0.5, 1.0])
def test_confidence_boundaries_valid(valid_conf: float) -> None:
    payload = _valid_direct_prediction_dict()
    payload["confidence"] = valid_conf
    payload["solvable_by_ai"]["confidence"] = valid_conf
    payload["citations"][0]["relevance"] = valid_conf
    pred = Prediction.model_validate(payload)
    assert pred.confidence == valid_conf


@pytest.mark.parametrize("bad_conf", [-0.01, 1.01, True, "0.5"])
def test_confidence_boundaries_invalid(bad_conf: Any) -> None:
    payload = _valid_direct_prediction_dict()
    payload["confidence"] = bad_conf
    with pytest.raises(ValidationError):
        Prediction.model_validate(payload)


def test_invalid_module_and_visibility_rejected() -> None:
    payload = _valid_direct_prediction_dict()
    payload["classification"]["module"] = "manufacturing"
    with pytest.raises(ValidationError):
        Prediction.model_validate(payload)

    payload = _valid_direct_prediction_dict()
    payload["visibility"] = "public"
    with pytest.raises(ValidationError):
        Prediction.model_validate(payload)


# --- Cross-field invariants ---


def test_unclear_ticket_requires_non_null_suggested_rewrite() -> None:
    payload = _valid_direct_prediction_dict()
    payload["clarity"] = {
        "is_clear": False,
        "missing_information": ["exact error message"],
        "suggested_rewrite": None,
    }
    with pytest.raises(ValidationError, match="suggested_rewrite"):
        Prediction.model_validate(payload)

    payload["clarity"]["suggested_rewrite"] = "   "
    with pytest.raises(ValidationError, match="suggested_rewrite"):
        Prediction.model_validate(payload)

    payload["clarity"]["suggested_rewrite"] = "Include the exact error code and document ID."
    pred = Prediction.model_validate(payload)
    assert pred.clarity.is_clear is False


def test_direct_visibility_cannot_have_null_solution() -> None:
    payload = _valid_direct_prediction_dict()
    payload["solution"] = None
    with pytest.raises(ValidationError, match="solution may only be null"):
        Prediction.model_validate(payload)


def test_manual_visibility_enforces_invariants() -> None:
    payload = _valid_direct_prediction_dict()
    payload["visibility"] = "manual"
    payload["solvable_by_ai"]["value"] = False
    payload["solution"] = None
    payload["technical_solution"] = None
    payload["requires_technical_team"] = False
    pred = Prediction.model_validate(payload)
    assert pred.visibility == "manual"

    # manual cannot have solvable_by_ai=True
    bad1 = copy.deepcopy(payload)
    bad1["solvable_by_ai"]["value"] = True
    with pytest.raises(ValidationError, match="solvable_by_ai.value must be false"):
        Prediction.model_validate(bad1)

    # manual cannot have non-null solution
    bad2 = copy.deepcopy(payload)
    bad2["solution"] = {"summary": "x", "steps": [], "audience": "client"}
    with pytest.raises(ValidationError, match="solution must be null"):
        Prediction.model_validate(bad2)


def test_technical_routing_cross_field_invariants() -> None:
    # requires_technical_team=True requires visibility=technical_restricted and non-null technical_solution
    payload = _valid_direct_prediction_dict()
    payload["requires_technical_team"] = True
    with pytest.raises(ValidationError, match="technical_restricted"):
        Prediction.model_validate(payload)

    payload["visibility"] = "technical_restricted"
    with pytest.raises(ValidationError, match="technical_solution must not be null"):
        Prediction.model_validate(payload)

    payload["technical_solution"] = {
        "root_cause_hypothesis": "Batch job lock.",
        "fix_steps": ["Clear lock and restart worker."],
    }
    pred = Prediction.model_validate(payload)
    assert pred.visibility == "technical_restricted"

    # requires_technical_team=False cannot have technical_solution or technical_restricted
    bad = _valid_direct_prediction_dict()
    bad["technical_solution"] = {
        "root_cause_hypothesis": "Should not exist",
        "fix_steps": ["Step"],
    }
    with pytest.raises(ValidationError, match="technical_solution must be null"):
        Prediction.model_validate(bad)


def test_citation_source_type_and_id_consistency() -> None:
    payload = _valid_direct_prediction_dict()
    payload["citations"] = [{"source_type": "module_note", "id": "T-10001"}]
    with pytest.raises(ValidationError, match="MOD-"):
        Prediction.model_validate(payload)

    payload["citations"] = [{"source_type": "ticket", "id": "MOD-FINANCE"}]
    with pytest.raises(ValidationError, match="T-NNNNN"):
        Prediction.model_validate(payload)


def test_telemetry_rejects_negative_and_bool_tokens() -> None:
    payload = _valid_direct_prediction_dict()
    payload["telemetry"]["input_tokens"] = -1
    with pytest.raises(ValidationError):
        Prediction.model_validate(payload)

    payload["telemetry"]["input_tokens"] = True
    with pytest.raises(ValidationError):
        Prediction.model_validate(payload)


# --- MetricsReport tests ---


def test_metrics_report_validation() -> None:
    payload = {
        "schema_version": "1.0",
        "candidate_name": "Test Candidate",
        "dataset": "practice_tickets.json",
        "n_tickets": 20,
        "metrics": {
            "solvability_accuracy": 0.85,
            "clarity_f1": 0.8333,
            "technical_routing_f1": 0.8571,
            "citation_hit_rate": 0.75,
            "avg_cost_usd_per_ticket": 0.0123,
        },
    }
    report = MetricsReport.model_validate(payload)
    assert report.n_tickets == 20
    assert validate_metrics_schema(report.model_dump(mode="json")) == []


# --- Config & CANDIDATE_NAME tests ---


def test_config_loads_gemini_and_candidate_name() -> None:
    settings = load_settings(
        env={
            "GEMINI_API_KEY": "test-key-not-real",
            "GEMINI_MODEL": "gemini-2.5-pro",
            "GEMINI_TEMPERATURE": "0.2",
            "GEMINI_TIMEOUT_SECONDS": "10.5",
            "CANDIDATE_NAME": "  A. Candidate  ",
            "INDEX_DIR": "custom_index",
        }
    )
    assert settings.gemini_model == "gemini-2.5-pro"
    assert settings.gemini_temperature == 0.2
    assert settings.gemini_timeout_seconds == 10.5
    assert settings.require_candidate_name() == "A. Candidate"
    assert settings.require_gemini_api_key() == "test-key-not-real"
    assert settings.index_dir == Path("custom_index")
    # Ensure API key is excluded from repr
    assert "test-key-not-real" not in repr(settings)


def test_config_candidate_name_missing_raises_clear_error() -> None:
    settings = load_settings(env={})
    assert settings.candidate_name == ""
    with pytest.raises(ConfigurationError, match="CANDIDATE_NAME"):
        settings.require_candidate_name()


def test_config_rejects_invalid_temperature() -> None:
    with pytest.raises(ConfigurationError, match="GEMINI_TEMPERATURE"):
        load_settings(env={"GEMINI_TEMPERATURE": "3.5"})
