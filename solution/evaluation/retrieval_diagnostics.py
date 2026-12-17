"""Offline retrieval diagnostics over practice_tickets.json.

Practice tickets are strictly used for offline measurement here and are NEVER
loaded into the index or passed as gold context to the retriever.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from solution.retrieval.hybrid import HybridRetriever, RetrievalResult


@dataclass(frozen=True)
class TicketRetrievalDiagnostic:
    ticket_id: str
    gold_sources: list[str]
    solvable_by_ai: bool
    top3_sources: list[str]
    top5_sources: list[str]
    ticket_sources_top5: list[str]
    module_sources_top4: list[str]
    hit_at_3: bool | None
    hit_at_5: bool | None
    full_recall_at_5: bool | None
    full_recall_pooled: bool | None
    max_semantic_score: float
    unseen_error_codes: list[str]
    latency_ms: float


def _unique_preserve_order(items: list[str]) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def build_query_from_ticket_input(ticket_input: dict[str, Any]) -> str:
    """Build retrieval query purely from incoming ticket text (ignoring portal module)."""
    parts = [
        str(ticket_input.get("subject") or "").strip(),
        str(ticket_input.get("description") or "").strip(),
    ]
    attachments = ticket_input.get("attachments_text")
    if attachments and str(attachments).strip():
        parts.append(str(attachments).strip())
    return "\n".join(p for p in parts if p)


def run_retrieval_diagnostics(
    *,
    retriever: HybridRetriever,
    practice_path: Path,
    top_k_tickets: int = 5,
    top_k_modules: int = 4,
) -> dict[str, Any]:
    """Run offline retrieval evaluation on practice_tickets.json."""
    records = json.loads(practice_path.read_text(encoding="utf-8"))
    per_ticket: list[TicketRetrievalDiagnostic] = []

    for item in records:
        inp = item["input"]
        gold = item["gold"]
        query = build_query_from_ticket_input(inp)

        t0 = time.perf_counter()
        result: RetrievalResult = retriever.retrieve(
            query, top_k_tickets=top_k_tickets, top_k_modules=top_k_modules
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        combined_ids = _unique_preserve_order([e.source_id for e in result.combined])
        top3 = combined_ids[:3]
        top5 = combined_ids[:5]
        ticket_ids = _unique_preserve_order([e.source_id for e in result.tickets])
        module_ids = _unique_preserve_order([e.source_id for e in result.module_notes])
        pooled_ids = set(ticket_ids) | set(module_ids)

        gold_sources = list(gold.get("relevant_source_ids") or [])
        if gold_sources:
            gold_set = set(gold_sources)
            hit_3 = bool(gold_set & set(top3))
            hit_5 = bool(gold_set & set(top5))
            full_5 = gold_set.issubset(set(top5))
            full_pooled = gold_set.issubset(pooled_ids)
        else:
            hit_3 = None
            hit_5 = None
            full_5 = None
            full_pooled = None

        per_ticket.append(
            TicketRetrievalDiagnostic(
                ticket_id=inp["ticket_id"],
                gold_sources=gold_sources,
                solvable_by_ai=bool(gold["solvable_by_ai"]),
                top3_sources=top3,
                top5_sources=top5,
                ticket_sources_top5=ticket_ids,
                module_sources_top4=module_ids,
                hit_at_3=hit_3,
                hit_at_5=hit_5,
                full_recall_at_5=full_5,
                full_recall_pooled=full_pooled,
                max_semantic_score=round(result.max_semantic_score, 4),
                unseen_error_codes=result.unseen_error_codes,
                latency_ms=latency_ms,
            )
        )

    scored = [d for d in per_ticket if d.gold_sources]
    n_scored = len(scored)

    # Item-level recall@K (fraction of gold sources found in top-K unique combined sources)
    item_recall_3 = (
        sum(len(set(d.gold_sources) & set(d.top3_sources)) / len(d.gold_sources) for d in scored)
        / n_scored
        if n_scored
        else 0.0
    )
    item_recall_5 = (
        sum(len(set(d.gold_sources) & set(d.top5_sources)) / len(d.gold_sources) for d in scored)
        / n_scored
        if n_scored
        else 0.0
    )
    hit_rate_3 = sum(1 for d in scored if d.hit_at_3) / n_scored if n_scored else 0.0
    hit_rate_5 = sum(1 for d in scored if d.hit_at_5) / n_scored if n_scored else 0.0

    composite = [d for d in scored if len(d.gold_sources) >= 2]
    composite_both_in_pool = sum(1 for d in composite if d.full_recall_pooled)
    composite_both_in_top5 = sum(1 for d in composite if d.full_recall_at_5)

    unsupported = [d for d in per_ticket if not d.gold_sources and d.solvable_by_ai]

    return {
        "n_total": len(per_ticket),
        "n_with_gold_sources": n_scored,
        "recall_at_3": round(item_recall_3, 4),
        "recall_at_5": round(item_recall_5, 4),
        "hit_rate_at_3": round(hit_rate_3, 4),
        "hit_rate_at_5": round(hit_rate_5, 4),
        "composite_count": len(composite),
        "composite_full_recall_in_pool": composite_both_in_pool,
        "composite_full_recall_in_top5": composite_both_in_top5,
        "avg_query_latency_ms": round(
            sum(d.latency_ms for d in per_ticket) / len(per_ticket), 2
        ),
        "unsupported_diagnostics": [
            {
                "ticket_id": d.ticket_id,
                "max_semantic_score": d.max_semantic_score,
                "unseen_error_codes": d.unseen_error_codes,
                "top3_sources": d.top3_sources,
            }
            for d in unsupported
        ],
        "per_ticket": [d.__dict__ for d in per_ticket],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run offline retrieval diagnostics against practice_tickets.json."
    )
    parser.add_argument("--index-dir", type=Path, default=Path("index"))
    parser.add_argument(
        "--practice", type=Path, default=Path("data/tickets/practice_tickets.json")
    )
    args = parser.parse_args()

    retriever = HybridRetriever.from_index_dir(args.index_dir)
    report = run_retrieval_diagnostics(retriever=retriever, practice_path=args.practice)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
