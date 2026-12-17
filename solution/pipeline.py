"""End-to-end ticket prediction pipeline and safe deterministic fallback builder.

Flow per ticket:
Input ticket -> Validation -> Hybrid retrieval -> Gemini structured analysis
-> Python validation & security checks -> Final prediction
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError

from solution.analysis.gemini_client import GeminiAnalysisError, GeminiAnalyzer
from solution.analysis.postprocess import build_prediction_from_analysis
from solution.config import Settings
from solution.indexing.store import load_index
from solution.models import (
    Clarity,
    Classification,
    Prediction,
    SolvableByAI,
    TicketInput,
)
from solution.retrieval.hybrid import HybridRetriever
from solution.telemetry import LatencyTimer, build_telemetry, estimate_gemini_cost_usd

_RAW_TICKET_ID_RE = re.compile(r'"ticket_id"\s*:\s*"([^"]+)"')


def build_fallback_prediction(
    ticket_id: str,
    *,
    reason: str = "Automated processing could not complete; routed for manual handling.",
    latency_ms: float = 0.0,
    model: str = "fallback",
    is_clear: bool = True,
    missing_information: list[str] | None = None,
    suggested_rewrite: str | None = None,
    debug: dict[str, Any] | None = None,
) -> Prediction:
    """Build a schema-valid manual-escalation Prediction when processing fails.

    Guarantees:
    - Preserves `ticket_id`.
    - Never invents a solution (`solution=None`).
    - Never includes developer repair details (`technical_solution=None`).
    - Emits empty `citations` and `similar_ticket_ids`.
    - Includes valid telemetry and satisfies all cross-field invariants.
    """
    trimmed_reason = reason.strip()[:400] or "Routed for manual handling."
    missing = list(missing_information) if missing_information is not None else []
    rewrite = suggested_rewrite
    if not is_clear and (rewrite is None or not rewrite.strip()):
        rewrite = (
            "Please provide the affected module, exact error message or code, "
            "and steps to reproduce the issue."
        )

    return Prediction(
        ticket_id=ticket_id,
        solvable_by_ai=SolvableByAI(
            value=False,
            confidence=0.0,
            reason=trimmed_reason,
        ),
        clarity=Clarity(
            is_clear=is_clear,
            missing_information=missing,
            suggested_rewrite=rewrite,
        ),
        classification=Classification(module="other"),
        requires_technical_team=False,
        visibility="manual",
        solution=None,
        technical_solution=None,
        citations=[],
        similar_ticket_ids=[],
        confidence=0.0,
        telemetry=build_telemetry(
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            model=model,
        ),
        debug=debug,
    )


def build_query_from_ticket(ticket: TicketInput) -> str:
    """Construct retrieval query from untrusted ticket text (ignoring unreliable portal module)."""
    parts = [ticket.subject.strip(), ticket.description.strip()]
    if ticket.attachments_text and ticket.attachments_text.strip():
        parts.append(ticket.attachments_text.strip())
    return "\n".join(p for p in parts if p)


def _extract_best_effort_ticket_id(raw_line: str, line_no: int) -> str:
    try:
        parsed = json.loads(raw_line)
        if isinstance(parsed, dict) and isinstance(parsed.get("ticket_id"), str):
            tid = parsed["ticket_id"].strip()
            if tid:
                return tid
    except Exception:
        pass
    match = _RAW_TICKET_ID_RE.search(raw_line)
    if match and match.group(1).strip():
        return match.group(1).strip()
    return f"UNKNOWN-LINE-{line_no}"


class TicketPipeline:
    """Reusable end-to-end ticket analysis pipeline (loads retriever and client once)."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: HybridRetriever,
        analyzer: GeminiAnalyzer,
        top_k_tickets: int = 5,
        top_k_modules: int = 4,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._analyzer = analyzer
        self._top_k_tickets = top_k_tickets
        self._top_k_modules = top_k_modules

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        analyzer: GeminiAnalyzer | None = None,
        top_k_tickets: int = 5,
        top_k_modules: int = 4,
    ) -> TicketPipeline:
        loaded_index = load_index(
            settings.index_dir,
            expected_embedding_model=settings.embedding_model,
        )
        retriever = HybridRetriever(loaded_index)
        gemini = analyzer if analyzer is not None else GeminiAnalyzer(settings)
        return cls(
            settings=settings,
            retriever=retriever,
            analyzer=gemini,
            top_k_tickets=top_k_tickets,
            top_k_modules=top_k_modules,
        )

    def process_ticket(self, ticket: TicketInput) -> Prediction:
        """Run retrieval -> Gemini structured analysis -> deterministic guardrails for one ticket."""
        fallback_reason: str | None = None
        fallback_category: str | None = None
        call_res = None
        cost_usd = 0.0
        pricing_found = False

        with LatencyTimer() as total_timer:
            query = build_query_from_ticket(ticket)
            with LatencyTimer() as retrieval_timer:
                retrieval = self._retriever.retrieve(
                    query,
                    top_k_tickets=self._top_k_tickets,
                    top_k_modules=self._top_k_modules,
                )

            try:
                call_res = self._analyzer.analyze(ticket, retrieval)
                cost_usd, pricing_found = estimate_gemini_cost_usd(
                    model=call_res.model,
                    input_tokens=call_res.input_tokens,
                    output_tokens=call_res.output_tokens,
                    input_price_override=self._settings.gemini_input_price_per_1m,
                    output_price_override=self._settings.gemini_output_price_per_1m,
                )
            except GeminiAnalysisError as exc:
                fallback_reason = f"Manual review required: {exc}"
                fallback_category = exc.category
            except Exception as exc:
                fallback_reason = (
                    f"Manual review required due to unexpected processing error ({type(exc).__name__})."
                )
                fallback_category = "unexpected_pipeline_error"

        if fallback_reason is not None or call_res is None:
            return build_fallback_prediction(
                ticket.ticket_id,
                reason=fallback_reason or "Manual review required.",
                latency_ms=total_timer.elapsed_ms,
                model=self._settings.gemini_model,
                debug={
                    "fallback": True,
                    "error_category": fallback_category or "unexpected_pipeline_error",
                    "usage_known": False,
                    "retrieval_latency_ms": retrieval_timer.elapsed_ms,
                    "local_retrieval_cost_usd": 0.0,
                },
            )

        telemetry = build_telemetry(
            latency_ms=total_timer.elapsed_ms,
            input_tokens=call_res.input_tokens,
            output_tokens=call_res.output_tokens,
            cost_usd=cost_usd,
            model=call_res.model,
        )

        return build_prediction_from_analysis(
            ticket_id=ticket.ticket_id,
            analysis=call_res.analysis,
            retrieval=retrieval,
            valid_kb_source_ids=self._retriever.valid_source_ids,
            telemetry=telemetry,
            debug_extra={
                "retrieval_latency_ms": retrieval_timer.elapsed_ms,
                "gemini_latency_ms": call_res.gemini_latency_ms,
                "thoughts_tokens": call_res.thoughts_tokens,
                "usage_known": call_res.usage_known,
                "pricing_found": pricing_found,
                "local_retrieval_cost_usd": 0.0,
            },
        )

    def predict_jsonl(
        self,
        input_path: Path,
        output_path: Path,
        *,
        err_stream: TextIO | None = None,
    ) -> list[Prediction]:
        """Process every non-empty JSONL record in input_path and write one Prediction per record.

        Malformed records are never silently dropped: they emit a schema-valid manual fallback
        preserving the best-effort ticket_id while writing a diagnostic line to stderr.
        """
        if not input_path.exists():
            raise FileNotFoundError(f"Input JSONL file not found: {input_path}")

        err = err_stream if err_stream is not None else sys.stderr
        raw_lines = input_path.read_text(encoding="utf-8").splitlines()
        predictions: list[Prediction] = []

        for line_no, raw_line in enumerate(raw_lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            with LatencyTimer() as parse_timer:
                ticket: TicketInput | None = None
                parse_error: str | None = None
                try:
                    payload = json.loads(stripped)
                    if not isinstance(payload, dict):
                        parse_error = (
                            f"Expected JSON object at line {line_no}, got {type(payload).__name__}."
                        )
                    else:
                        ticket = TicketInput.model_validate(payload)
                except json.JSONDecodeError as exc:
                    parse_error = f"Malformed JSON at line {line_no}: {exc.msg}"
                except ValidationError as exc:
                    parse_error = f"Invalid ticket input at line {line_no}: {exc.errors()[0]['msg']}"

            if ticket is None:
                best_id = _extract_best_effort_ticket_id(stripped, line_no)
                print(f"Warning: {parse_error} (emitting manual fallback for {best_id})", file=err)
                predictions.append(
                    build_fallback_prediction(
                        best_id,
                        reason=f"Input validation failed: {parse_error}",
                        latency_ms=parse_timer.elapsed_ms,
                        model=self._settings.gemini_model,
                        debug={
                            "fallback": True,
                            "error_category": "invalid_input_record",
                            "usage_known": True,
                            "line_number": line_no,
                        },
                    )
                )
                continue

            pred = self.process_ticket(ticket)
            predictions.append(pred)

        write_predictions_jsonl(predictions, output_path)
        return predictions


def load_tickets_jsonl(input_path: Path) -> list[TicketInput]:
    """Read and validate incoming tickets from a JSONL file (strict mode)."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL file not found: {input_path}")

    tickets: list[TicketInput] = []
    raw_lines = input_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed JSON in {input_path} at line {line_no}: {exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError(
                f"Expected a JSON object in {input_path} at line {line_no}, got {type(payload).__name__}."
            )
        try:
            tickets.append(TicketInput.model_validate(payload))
        except ValidationError as exc:
            raise ValueError(
                f"Invalid ticket input in {input_path} at line {line_no}: {exc}"
            ) from exc
    return tickets


def write_predictions_jsonl(predictions: list[Prediction], output_path: Path) -> None:
    """Write validated Prediction objects to a JSONL file (one object per line)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for pred in predictions:
            handle.write(json.dumps(pred.to_json_dict(), ensure_ascii=False) + "\n")


def load_predictions_jsonl(predictions_path: Path) -> list[Prediction]:
    """Read and validate Prediction records from a JSONL file."""
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions JSONL file not found: {predictions_path}")

    predictions: list[Prediction] = []
    raw_lines = predictions_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload: Any = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed JSON in {predictions_path} at line {line_no}: {exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError(
                f"Expected a JSON object in {predictions_path} at line {line_no}, got {type(payload).__name__}."
            )
        try:
            predictions.append(Prediction.model_validate(payload))
        except ValidationError as exc:
            raise ValueError(
                f"Invalid prediction in {predictions_path} at line {line_no}: {exc}"
            ) from exc
    return predictions
