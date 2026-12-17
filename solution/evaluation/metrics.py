"""Official evaluation metrics calculation matching validation/VALIDATION.md exactly."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from solution.models import MetricsReport, MetricsValues, Prediction, TicketInput
from solution.pipeline import TicketPipeline
from solution.schemas import validate_metrics_schema


@dataclass(frozen=True)
class EvaluationSummary:
    """Official MetricsReport paired with latency, cost, and call-health diagnostics."""

    report: MetricsReport
    predictions: list[Prediction]
    avg_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    pct_under_15s: float
    warm_avg_latency_ms: float
    warm_p95_latency_ms: float
    total_cost_usd: float
    successful_gemini_calls: int
    fallback_count: int


def compute_binary_f1(gold_positives: list[bool], pred_positives: list[bool]) -> float:
    """Compute binary F1 exactly as specified in validation/VALIDATION.md.

    Special cases:
    - No positives in gold and no positives in predictions -> 1.0
    - No true positives when gold or predictions has positives -> 0.0
    """
    if len(gold_positives) != len(pred_positives):
        raise ValueError("gold_positives and pred_positives must have equal length.")

    tp = sum(1 for g, p in zip(gold_positives, pred_positives) if g and p)
    fp = sum(1 for g, p in zip(gold_positives, pred_positives) if (not g) and p)
    fn = sum(1 for g, p in zip(gold_positives, pred_positives) if g and (not p))

    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil((pct / 100.0) * len(ordered)) - 1
    idx = max(0, min(len(ordered) - 1, idx))
    return ordered[idx]


def compute_official_metrics(
    *,
    gold_items: list[dict[str, Any]],
    predictions: list[Prediction],
    candidate_name: str,
    dataset_name: str,
) -> EvaluationSummary:
    """Compute the 5 official metrics and diagnostic latency/cost statistics."""
    if not gold_items:
        raise ValueError("Gold dataset must contain at least one item.")
    if len(gold_items) != len(predictions):
        raise ValueError(
            f"Prediction count ({len(predictions)}) does not match gold count ({len(gold_items)})."
        )

    n = len(gold_items)

    # 1. solvability_accuracy
    solv_matches = sum(
        1
        for item, pred in zip(gold_items, predictions)
        if pred.solvable_by_ai.value == bool(item["gold"]["solvable_by_ai"])
    )
    solvability_accuracy = round(solv_matches / n, 4)

    # 2. clarity_f1 (positive = unclear, i.e., is_clear == False)
    clarity_gold_pos = [not bool(item["gold"]["is_clear"]) for item in gold_items]
    clarity_pred_pos = [not pred.clarity.is_clear for pred in predictions]
    clarity_f1 = round(compute_binary_f1(clarity_gold_pos, clarity_pred_pos), 4)

    # 3. technical_routing_f1 (positive = requires_technical_team == True)
    tech_gold_pos = [bool(item["gold"]["requires_technical_team"]) for item in gold_items]
    tech_pred_pos = [pred.requires_technical_team for pred in predictions]
    technical_routing_f1 = round(compute_binary_f1(tech_gold_pos, tech_pred_pos), 4)

    # 4. citation_hit_rate (only tickets with non-empty gold relevant_source_ids)
    eligible = [
        (item["gold"]["relevant_source_ids"], pred.citations)
        for item, pred in zip(gold_items, predictions)
        if item["gold"].get("relevant_source_ids")
    ]
    if not eligible:
        citation_hit_rate = 0.0
    else:
        hits = sum(
            1
            for gold_ids, pred_cites in eligible
            if bool({c.id for c in pred_cites} & set(gold_ids))
        )
        citation_hit_rate = round(hits / len(eligible), 4)

    # 5. avg_cost_usd_per_ticket
    total_cost = sum(pred.telemetry.cost_usd for pred in predictions)
    avg_cost = round(total_cost / n, 4)

    report = MetricsReport(
        schema_version="1.0",
        candidate_name=candidate_name,
        dataset=dataset_name,
        n_tickets=n,
        metrics=MetricsValues(
            solvability_accuracy=solvability_accuracy,
            clarity_f1=clarity_f1,
            technical_routing_f1=technical_routing_f1,
            citation_hit_rate=citation_hit_rate,
            avg_cost_usd_per_ticket=avg_cost,
        ),
    )

    latencies = [pred.telemetry.latency_ms for pred in predictions]
    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    under_15s = sum(1 for ms in latencies if ms <= 15_000.0)
    fallbacks = sum(
        1 for pred in predictions if pred.debug and pred.debug.get("fallback") is True
    )

    return EvaluationSummary(
        report=report,
        predictions=predictions,
        avg_latency_ms=round(sum(latencies) / n, 2),
        median_latency_ms=round(statistics.median(latencies), 2),
        p95_latency_ms=round(_percentile(latencies, 95.0), 2),
        max_latency_ms=round(max(latencies), 2),
        pct_under_15s=round((under_15s / n) * 100.0, 2),
        warm_avg_latency_ms=round(sum(warm_latencies) / len(warm_latencies), 2),
        warm_p95_latency_ms=round(_percentile(warm_latencies, 95.0), 2),
        total_cost_usd=round(total_cost, 6),
        successful_gemini_calls=n - fallbacks,
        fallback_count=fallbacks,
    )


def evaluate_gold_file(
    *,
    gold_path: Path,
    out_path: Path,
    pipeline: TicketPipeline,
    candidate_name: str,
) -> EvaluationSummary:
    """Run the prediction pipeline over every `input` in gold_path and write metrics.json."""
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold dataset file not found: {gold_path}")

    raw_items = json.loads(gold_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"Expected a non-empty JSON list in {gold_path}.")

    predictions: list[Prediction] = []
    for item in raw_items:
        if not isinstance(item, dict) or "input" not in item or "gold" not in item:
            raise ValueError(
                f"Each item in {gold_path} must be an object with 'input' and 'gold' keys."
            )
        ticket = TicketInput.model_validate(item["input"])
        predictions.append(pipeline.process_ticket(ticket))

    summary = compute_official_metrics(
        gold_items=raw_items,
        predictions=predictions,
        candidate_name=candidate_name,
        dataset_name=gold_path.name,
    )

    payload = summary.report.model_dump(mode="json")
    schema_errs = validate_metrics_schema(payload)
    if schema_errs:
        raise ValueError(f"Generated metrics.json failed schema validation: {schema_errs}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
