"""Deterministic application-level RBAC view projection (R5).

Access control is enforced strictly in Python using CLI arguments (--role, --user,
--assigned-to) and never trusts ticket text or LLM output.
"""

from __future__ import annotations

import re
from typing import Any

from solution.models import Prediction, TechnicalSolution, ViewerRole

_SAFE_ESCALATION_SUMMARY = (
    "This issue has been escalated to the technical team for investigation."
)
_SAFE_ESCALATION_STEP = (
    "Wait for confirmation from the technical team before retrying the affected operation."
)
_INTERNAL_IDENT_RE = re.compile(
    r"\bHF-\d+\.\d+(?:\.\d+)?-\d+\b"
    r"|\b[A-Z][A-Z0-9_]*_(?:LOCK|QUEUE|CACHE|REQUEST|RESIDUE|CHECKPOINT)\b"
    r"|\b[a-z][a-z0-9-]*-(?:worker|renderer|handler|spooler|refresher|cache)\b",
    re.IGNORECASE,
)
_CODE_LIKE_TOKEN_RE = re.compile(
    r"\b[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)+\b|\b[\w.-]+\.(?:sh|py|sql|conf|yaml|json)\b"
)


def _technical_markers(tech: TechnicalSolution | None) -> set[str]:
    """Collect unmistakable technical strings from technical_solution for defense-in-depth."""
    if tech is None:
        return set()
    markers: set[str] = set()
    if tech.root_cause_hypothesis.strip():
        markers.add(tech.root_cause_hypothesis.strip().lower())
    for step in tech.fix_steps:
        cleaned = step.strip()
        if cleaned:
            markers.add(cleaned.lower())
    for comp in tech.affected_components or []:
        cleaned = comp.strip()
        if len(cleaned) >= 4:
            markers.add(cleaned.lower())
    for text in [tech.root_cause_hypothesis, *tech.fix_steps]:
        for tok in _CODE_LIKE_TOKEN_RE.findall(text):
            if len(tok) >= 5:
                markers.add(tok.lower())
    return markers


def _text_leaks_technical(text: str, markers: set[str]) -> bool:
    if _INTERNAL_IDENT_RE.search(text):
        return True
    lowered = text.lower()
    return any(m in lowered for m in markers)


def _safe_solution_for_non_assigned(prediction: Prediction) -> dict[str, Any] | None:
    """Project `solution` while stripping any leaked technical_solution content."""
    if prediction.solution is None:
        return None
    markers = _technical_markers(prediction.technical_solution)
    summary = prediction.solution.summary
    if _text_leaks_technical(summary, markers):
        summary = _SAFE_ESCALATION_SUMMARY
    steps = [
        s for s in prediction.solution.steps if not _text_leaks_technical(s, markers)
    ]
    if not steps and prediction.solution.steps:
        steps = [_SAFE_ESCALATION_STEP]
    return {
        "summary": summary,
        "steps": steps,
        "audience": prediction.solution.audience,
    }


def render_ticket_view(
    prediction: Prediction,
    *,
    role: ViewerRole,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict[str, Any]:
    """Return a viewer-safe JSON dictionary for the given role and assignment.

    - Never reads role/user from ticket text, clarity, or debug fields.
    - Never exposes `technical_solution`, `debug`, or developer-ticket citations
      to unauthorized viewers.
    - Strips any technical_solution overlap from `solution` for unauthorized viewers.
    """
    normalized_user = (user or "").strip()
    normalized_assigned = (assigned_to or "").strip()
    is_assigned_developer = (
        role == "developer"
        and bool(normalized_user)
        and normalized_user == normalized_assigned
    )

    base: dict[str, Any] = {
        "ticket_id": prediction.ticket_id,
        "viewer_role": role,
        "classification": prediction.classification.model_dump(mode="json"),
        "visibility": prediction.visibility,
        "clarity": prediction.clarity.model_dump(mode="json"),
        "confidence": prediction.confidence,
    }

    if prediction.visibility == "manual":
        base["status"] = "routed_to_human"
        base["message"] = "This ticket has been routed for manual handling."
        base["solution"] = None
        return base

    if prediction.visibility == "direct":
        base["solution"] = (
            prediction.solution.model_dump(mode="json") if prediction.solution else None
        )
        base["citations"] = [c.model_dump(mode="json") for c in prediction.citations]
        return base

    # visibility == "technical_restricted"
    if role == "client":
        base["status"] = "escalated_to_technical_team"
        base["message"] = "This ticket has been escalated to the technical team."
        base["solution"] = _safe_solution_for_non_assigned(prediction)
        return base

    if is_assigned_developer:
        base["requires_technical_team"] = True
        base["solution"] = (
            prediction.solution.model_dump(mode="json") if prediction.solution else None
        )
        base["technical_solution"] = (
            prediction.technical_solution.model_dump(mode="json")
            if prediction.technical_solution
            else None
        )
        base["citations"] = [c.model_dump(mode="json") for c in prediction.citations]
        return base

    # support, functional, or unassigned developer
    base["requires_technical_team"] = True
    base["status"] = "technical_restricted"
    base["message"] = (
        "This ticket requires technical team intervention. "
        "Technical repair details are restricted to the assigned developer."
    )
    base["solution"] = _safe_solution_for_non_assigned(prediction)
    return base
