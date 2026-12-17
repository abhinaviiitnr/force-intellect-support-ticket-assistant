"""Contract tests against examples/prediction.example.json, official validator, and fallback."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from solution.models import Prediction
from solution.pipeline import build_fallback_prediction
from solution.schemas import load_schema, validate_prediction_schema
from solution.security.rbac import render_ticket_view

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PREDICTION_PATH = REPO_ROOT / "examples" / "prediction.example.json"


def test_example_prediction_matches_pydantic_and_official_validator() -> None:
    raw = json.loads(EXAMPLE_PREDICTION_PATH.read_text(encoding="utf-8"))
    prediction = Prediction.model_validate(raw)
    serialized = prediction.to_json_dict()

    assert prediction.ticket_id == "T-90001"
    assert prediction.visibility == "technical_restricted"
    assert prediction.requires_technical_team is True
    assert validate_prediction_schema(serialized) == []

    # Cross-check with the repository's official validation/validate_submission.py validator
    sys.path.insert(0, str(REPO_ROOT / "validation"))
    import validate_submission  # type: ignore[import-not-found]

    official_schema = load_schema("prediction.schema.json")
    assert validate_submission.validate(serialized, official_schema) == []


def test_fallback_prediction_is_schema_valid_and_safe() -> None:
    fallback = build_fallback_prediction(
        "T-99999",
        reason="Simulated runtime failure during processing.",
        latency_ms=14.25,
        model="fallback",
    )
    serialized = fallback.to_json_dict()

    assert fallback.ticket_id == "T-99999"
    assert fallback.visibility == "manual"
    assert fallback.solvable_by_ai.value is False
    assert fallback.requires_technical_team is False
    assert fallback.solution is None
    assert fallback.technical_solution is None
    assert fallback.citations == []
    assert fallback.confidence == 0.0
    assert fallback.telemetry.latency_ms == 14.25
    assert fallback.telemetry.cost_usd == 0.0
    assert validate_prediction_schema(serialized) == []


def test_fallback_prediction_when_marked_unclear_includes_rewrite() -> None:
    fallback = build_fallback_prediction(
        "T-99998",
        is_clear=False,
        missing_information=["exact error message"],
    )
    assert fallback.clarity.is_clear is False
    assert fallback.clarity.suggested_rewrite is not None
    assert len(fallback.clarity.suggested_rewrite) > 0
    assert validate_prediction_schema(fallback.to_json_dict()) == []


def test_rbac_view_enforces_developer_only_privacy_on_example() -> None:
    raw = json.loads(EXAMPLE_PREDICTION_PATH.read_text(encoding="utf-8"))
    pred = Prediction.model_validate(raw)

    client_view = render_ticket_view(pred, role="client")
    assert "technical_solution" not in client_view
    assert "VAL_LOCK" not in json.dumps(client_view)

    support_view = render_ticket_view(pred, role="support")
    assert "technical_solution" not in support_view
    assert support_view["requires_technical_team"] is True

    functional_view = render_ticket_view(pred, role="functional")
    assert "technical_solution" not in functional_view

    unassigned_dev_view = render_ticket_view(
        pred, role="developer", user="dev_99", assigned_to="dev_17"
    )
    assert "technical_solution" not in unassigned_dev_view

    missing_user_dev_view = render_ticket_view(pred, role="developer", assigned_to="dev_17")
    assert "technical_solution" not in missing_user_dev_view

    assigned_dev_view = render_ticket_view(
        pred, role="developer", user="dev_17", assigned_to="dev_17"
    )
    assert "technical_solution" in assigned_dev_view
    assert assigned_dev_view["technical_solution"] is not None
    assert "VAL_LOCK" in json.dumps(assigned_dev_view["technical_solution"])
