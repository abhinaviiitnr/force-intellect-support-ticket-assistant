"""Deterministic post-processing, citation allow-list validation, leak sanitization,
and evidence-based confidence calculation.

This module enforces all business, security, and schema invariants in Python
independent of Gemini prompt compliance.
"""

from __future__ import annotations

import re
from typing import Any

from solution.analysis.gemini_client import AgreementLevel, GeminiTicketAnalysis
from solution.models import (
    Citation,
    Clarity,
    Classification,
    Prediction,
    Solution,
    SolvableByAI,
    TechnicalSolution,
    Telemetry,
)
from solution.retrieval.hybrid import EvidenceItem, RetrievalResult

# Patterns that must never leak into client/support-safe `solution` for technical tickets
_TECHNICAL_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bHF-\d+\.\d+(?:\.\d+)?-\d+\b", re.IGNORECASE),
    re.compile(
        r"\b[A-Z][A-Z0-9_]*_(?:LOCK|QUEUE|CACHE|REQUEST|RESIDUE|CHECKPOINT)\b"
    ),
    re.compile(
        r"\b[a-z][a-z0-9-]*-(?:worker|renderer|handler|spooler|refresher|cache)\b",
        re.IGNORECASE,
    ),
)

_SAFE_TECHNICAL_SUMMARY = (
    "This issue requires investigation by the technical team and has been escalated."
)
_SAFE_TECHNICAL_STEP = (
    "Wait for confirmation from the technical team before retrying the affected operation."
)
_UNSUPPORTED_SUMMARY = (
    "No documented resolution in the current knowledge base explains this issue. "
    "Route to functional support for investigation without guessing a configuration change."
)
_UNSUPPORTED_STEP = (
    "Collect exact document references, filters, screenshots, and dated evidence for functional review."
)


def _extract_sensitive_tokens(
    technical_root_cause: str | None,
    technical_fix_steps: list[str],
    technical_affected_components: list[str],
) -> set[str]:
    """Extract distinctive technical terms/phrases from technical_solution to prevent leakage."""
    tokens: set[str] = set()
    for comp in technical_affected_components:
        cleaned = comp.strip()
        if len(cleaned) >= 4:
            tokens.add(cleaned.lower())
    for text in [technical_root_cause or "", *technical_fix_steps]:
        # Capture code-like identifiers (snake_case, kebab-case, UPPER_CASE, file paths, flags)
        for ident in re.findall(r"\b[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)+\b|\b[\w.-]+\.(?:sh|py|sql|conf|yaml|json)\b", text):
            if len(ident) >= 5 and not re.match(r"^[A-Z]{2,5}-\d", ident):
                tokens.add(ident.lower())
    return tokens


def contains_technical_leak(
    text: str,
    *,
    sensitive_tokens: set[str] | None = None,
) -> bool:
    """Return True if text contains internal developer-only identifiers or technical_solution overlap."""
    if any(pattern.search(text) for pattern in _TECHNICAL_LEAK_PATTERNS):
        return True
    if sensitive_tokens:
        lowered = text.lower()
        if any(tok in lowered for tok in sensitive_tokens):
            return True
    return False


def sanitize_public_solution(
    summary: str | None,
    steps: list[str],
    *,
    requires_technical_team: bool,
    sensitive_tokens: set[str] | None = None,
) -> tuple[str, list[str], bool]:
    """Ensure client/support-safe solution fields never leak developer internals.

    Returns ``(safe_summary, safe_steps, leaked_flag)``.
    """
    leaked = False
    clean_summary = (summary or "").strip()
    clean_steps = [s.strip() for s in steps if s and s.strip()]

    if requires_technical_team:
        if not clean_summary or contains_technical_leak(
            clean_summary, sensitive_tokens=sensitive_tokens
        ):
            if clean_summary:
                leaked = True
            clean_summary = _SAFE_TECHNICAL_SUMMARY

        filtered_steps: list[str] = []
        for step in clean_steps:
            if contains_technical_leak(step, sensitive_tokens=sensitive_tokens):
                leaked = True
            else:
                filtered_steps.append(step)
        if not filtered_steps:
            filtered_steps = [_SAFE_TECHNICAL_STEP]
        return clean_summary, filtered_steps, leaked

    if not clean_summary:
        clean_summary = _UNSUPPORTED_SUMMARY
    return clean_summary, clean_steps, leaked


def validate_citations(
    analysis: GeminiTicketAnalysis,
    retrieval: RetrievalResult,
    valid_kb_source_ids: frozenset[str],
    *,
    evidence_sufficient: bool,
) -> tuple[list[Citation], list[str]]:
    """Filter candidate citations against retrieved evidence and the indexed KB allow-list.

    Returns ``(validated_citations, rejected_ids)``.
    """
    if not analysis.solvable_by_ai or not evidence_sufficient:
        rejected = [c.id for c in analysis.citations]
        return [], rejected

    # Index best retrieved EvidenceItem per source_id from the retrieved pool
    retrieved_pool: list[EvidenceItem] = list(retrieval.tickets) + list(retrieval.module_notes)
    best_by_id: dict[str, EvidenceItem] = {}
    for item in retrieved_pool:
        existing = best_by_id.get(item.source_id)
        if existing is None or item.fused_score > existing.fused_score:
            best_by_id[item.source_id] = item

    validated: list[Citation] = []
    rejected: list[str] = []
    seen_ids: set[str] = set()

    for cand in analysis.citations:
        cid = cand.id.strip()
        if not cid or cid in seen_ids:
            continue
        if cid not in valid_kb_source_ids or cid not in best_by_id:
            rejected.append(cid)
            continue
        seen_ids.add(cid)
        ev = best_by_id[cid]
        quote = cand.quote.strip()[:500] if cand.quote and cand.quote.strip() else None
        relevance = round(max(0.0, min(1.0, float(ev.semantic_score))), 4)
        validated.append(
            Citation(
                source_type=ev.source_type,
                id=ev.source_id,
                relevance=relevance,
                quote=quote,
            )
        )

    return validated, rejected


def compute_deterministic_confidence(
    *,
    solvable_by_ai: bool,
    is_clear: bool,
    evidence_sufficient: bool,
    validated_citations: list[Citation],
    retrieval: RetrievalResult,
    symptom_evidence_agreement: AgreementLevel,
) -> tuple[float, float]:
    """Compute bounded [0, 1] deterministic confidence scores from observable signals.

    Returns ``(overall_confidence, solvability_confidence)``.
    Does NOT copy any self-reported LLM confidence and does NOT claim statistical calibration.
    """
    if not solvable_by_ai:
        solvability_conf = 0.82 if is_clear else 0.68
        return 0.0, round(solvability_conf, 4)

    if not evidence_sufficient or not validated_citations:
        if retrieval.unseen_error_codes and not retrieval.has_exact_error_code_match:
            overall = 0.12 if is_clear else 0.08
            solvability_conf = 0.85
        else:
            overall = 0.18 if is_clear else 0.12
            solvability_conf = 0.78 if is_clear else 0.65
        return round(overall, 4), round(solvability_conf, 4)

    cited_ids = {c.id for c in validated_citations}
    pool = list(retrieval.tickets) + list(retrieval.module_notes)
    cited_items = [e for e in pool if e.source_id in cited_ids]

    best_semantic = max((e.semantic_score for e in cited_items), default=0.0)
    best_rank = min(
        (min(e.lexical_rank, e.semantic_rank) for e in cited_items),
        default=10,
    )
    if best_rank == 1:
        rank_factor = 1.0
    elif best_rank <= 3:
        rank_factor = 0.85
    elif best_rank <= 5:
        rank_factor = 0.70
    else:
        rank_factor = 0.50

    has_cited_error_match = any(bool(e.matched_error_codes) for e in cited_items)
    source_types = {c.source_type for c in validated_citations if c.source_type}
    complementary_bonus = 0.08 if len(source_types) >= 2 else (0.04 if len(validated_citations) >= 2 else 0.0)
    error_code_bonus = 0.14 if has_cited_error_match else 0.0

    agreement_delta_map: dict[AgreementLevel, float] = {
        "strong": 0.10,
        "partial": 0.03,
        "weak": -0.10,
        "none": -0.25,
    }
    agreement_delta = agreement_delta_map[symptom_evidence_agreement]
    clarity_penalty = -0.15 if not is_clear else 0.0

    has_unseen_without_exact = (
        bool(retrieval.unseen_error_codes) and not retrieval.has_exact_error_code_match
    )
    unseen_penalty = -0.10 if has_unseen_without_exact else 0.0

    raw_score = (
        0.45 * max(0.0, min(1.0, best_semantic))
        + 0.25 * rank_factor
        + error_code_bonus
        + complementary_bonus
        + agreement_delta
        + clarity_penalty
        + unseen_penalty
    )
    overall = round(max(0.0, min(0.98, raw_score)), 4)

    solv_raw = 0.75 + (0.15 if has_cited_error_match else 0.0) + (0.05 if is_clear else -0.05)
    solvability_conf = round(max(0.0, min(0.98, solv_raw)), 4)
    return overall, solvability_conf


def build_prediction_from_analysis(
    *,
    ticket_id: str,
    analysis: GeminiTicketAnalysis,
    retrieval: RetrievalResult,
    valid_kb_source_ids: frozenset[str],
    telemetry: Telemetry,
    debug_extra: dict[str, Any] | None = None,
) -> Prediction:
    """Deterministically validate, sanitize, and assemble the official Prediction contract."""
    # Refined unseen error-code guard:
    # - Never allow a non-matching historical ticket to fabricate a code-specific explanation
    #   for an unseen error code.
    # - Do NOT automatically invalidate otherwise relevant general module-note evidence
    #   when symptom-evidence agreement is strong or partial.
    has_unseen_without_exact = (
        bool(retrieval.unseen_error_codes) and not retrieval.has_exact_error_code_match
    )

    validated_citations, rejected_citations = validate_citations(
        analysis,
        retrieval,
        valid_kb_source_ids,
        evidence_sufficient=analysis.evidence_sufficient,
    )

    unseen_override = False
    if has_unseen_without_exact and validated_citations:
        kept: list[Citation] = []
        for cit in validated_citations:
            if cit.source_type == "module_note" and analysis.symptom_evidence_agreement in (
                "strong",
                "partial",
            ):
                kept.append(cit)
            else:
                rejected_citations.append(cit.id)
                unseen_override = True
        validated_citations = kept

    evidence_sufficient = analysis.evidence_sufficient and bool(validated_citations)

    is_clear = analysis.is_clear
    missing_info = [m.strip() for m in analysis.missing_information if m and m.strip()]
    suggested_rewrite = (
        analysis.suggested_rewrite.strip()
        if analysis.suggested_rewrite and analysis.suggested_rewrite.strip()
        else None
    )
    if not is_clear and suggested_rewrite is None:
        suggested_rewrite = (
            "Please include the affected ERP document/record, exact error message or code, "
            "and current status so support can diagnose this issue."
        )

    overall_conf, solvability_conf = compute_deterministic_confidence(
        solvable_by_ai=analysis.solvable_by_ai,
        is_clear=is_clear,
        evidence_sufficient=evidence_sufficient,
        validated_citations=validated_citations,
        retrieval=retrieval,
        symptom_evidence_agreement=analysis.symptom_evidence_agreement,
    )

    solvable_reason = (analysis.solvable_reason or "").strip()[:400] or (
        "Classified as an in-scope ERP support issue."
        if analysis.solvable_by_ai
        else "Classified as out of scope for automated support."
    )

    similar_ticket_ids = [
        c.id for c in validated_citations if c.source_type == "ticket"
    ]

    leaked_sanitized = False

    if not analysis.solvable_by_ai:
        visibility = "manual"
        requires_tech = False
        solution_obj: Solution | None = None
        tech_solution_obj: TechnicalSolution | None = None
    else:
        requires_tech = bool(analysis.requires_technical_team)
        if not evidence_sufficient:
            # Unsupported genuine ERP issue: honest investigation guidance, no fabricated technical fix
            requires_tech = False
            visibility = "direct"
            safe_summary = (
                analysis.solution_summary.strip()
                if analysis.solution_summary
                and analysis.solution_summary.strip()
                and not contains_technical_leak(analysis.solution_summary)
                else _UNSUPPORTED_SUMMARY
            )
            if unseen_override:
                safe_summary = _UNSUPPORTED_SUMMARY
            safe_steps = (
                [s.strip() for s in analysis.solution_steps if s and s.strip() and not contains_technical_leak(s)]
                if not unseen_override
                else [_UNSUPPORTED_STEP]
            ) or [_UNSUPPORTED_STEP]
            solution_obj = Solution(
                summary=safe_summary,
                steps=safe_steps,
                audience="functional",
            )
            tech_solution_obj = None
        elif requires_tech:
            visibility = "technical_restricted"
            sensitive_tokens = _extract_sensitive_tokens(
                analysis.technical_root_cause,
                analysis.technical_fix_steps,
                analysis.technical_affected_components,
            )
            safe_summary, safe_steps, leaked_sanitized = sanitize_public_solution(
                analysis.solution_summary,
                analysis.solution_steps,
                requires_technical_team=True,
                sensitive_tokens=sensitive_tokens,
            )
            solution_obj = Solution(
                summary=safe_summary,
                steps=safe_steps,
                audience="client" if analysis.solution_audience == "developer" else analysis.solution_audience,
            )
            root_cause = (
                analysis.technical_root_cause.strip()
                if analysis.technical_root_cause and analysis.technical_root_cause.strip()
                else "Technical root cause requires developer verification against the cited incident."
            )
            fix_steps = [
                s.strip() for s in analysis.technical_fix_steps if s and s.strip()
            ] or ["Inspect the affected backend service and logs referenced in the cited ticket."]
            components = [
                c.strip() for c in analysis.technical_affected_components if c and c.strip()
            ]
            tech_solution_obj = TechnicalSolution(
                root_cause_hypothesis=root_cause,
                fix_steps=fix_steps,
                affected_components=components if components else None,
            )
        else:
            visibility = "direct"
            safe_summary, safe_steps, leaked_sanitized = sanitize_public_solution(
                analysis.solution_summary,
                analysis.solution_steps,
                requires_technical_team=False,
            )
            solution_obj = Solution(
                summary=safe_summary,
                steps=safe_steps,
                audience=analysis.solution_audience,
            )
            tech_solution_obj = None

    debug_info: dict[str, Any] = {
        "evidence_sufficient": evidence_sufficient,
        "unseen_error_codes": list(retrieval.unseen_error_codes),
        "unseen_error_override": unseen_override,
        "rejected_citations": rejected_citations,
        "technical_leak_sanitized": leaked_sanitized,
        "max_semantic_score": round(retrieval.max_semantic_score, 4),
    }
    if debug_extra:
        debug_info.update(debug_extra)

    return Prediction(
        ticket_id=ticket_id,
        solvable_by_ai=SolvableByAI(
            value=analysis.solvable_by_ai,
            confidence=solvability_conf,
            reason=solvable_reason,
        ),
        clarity=Clarity(
            is_clear=is_clear,
            missing_information=missing_info,
            suggested_rewrite=suggested_rewrite,
        ),
        classification=Classification(module=analysis.module),
        requires_technical_team=requires_tech,
        visibility=visibility,
        solution=solution_obj,
        technical_solution=tech_solution_obj,
        citations=validated_citations,
        similar_ticket_ids=similar_ticket_ids,
        confidence=overall_conf,
        telemetry=telemetry,
        debug=debug_info,
    )
