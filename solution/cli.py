"""Command-line interface for the Force Intellect AI Support Ticket Assistant.

Required commands (docs/BUILD.md):
- python -m solution index --tickets data/tickets/past_tickets.json
- python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
- python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
- python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from solution.config import ConfigurationError, load_settings
from solution.evaluation.metrics import evaluate_gold_file
from solution.indexing.store import IndexErrorBase, build_index
from solution.pipeline import (
    TicketPipeline,
    load_predictions_jsonl,
)
from solution.security.rbac import render_ticket_view


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m solution",
        description="Force Intellect AI Support Ticket Assistant CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. index
    index_parser = subparsers.add_parser(
        "index",
        help="Build the local search index from past tickets and module notes.",
    )
    index_parser.add_argument(
        "--tickets",
        required=True,
        type=Path,
        help="Path to past_tickets.json knowledge base.",
    )

    # 2. predict
    predict_parser = subparsers.add_parser(
        "predict",
        help="Analyse incoming tickets JSONL and write predictions JSONL.",
    )
    predict_parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to input JSONL file (one ticket per line).",
    )
    predict_parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to output predictions JSONL file.",
    )

    # 3. evaluate
    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate the assistant on a labeled gold dataset and write metrics.json.",
    )
    evaluate_parser.add_argument(
        "--gold",
        required=True,
        type=Path,
        help="Path to labeled gold dataset JSON (e.g. data/tickets/practice_tickets.json).",
    )
    evaluate_parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output path for metrics.json.",
    )

    # 4. view
    view_parser = subparsers.add_parser(
        "view",
        help="Print a role-filtered JSON view of a single ticket prediction.",
    )
    view_parser.add_argument(
        "--predictions",
        required=True,
        type=Path,
        help="Path to predictions JSONL file.",
    )
    view_parser.add_argument(
        "--ticket-id",
        required=True,
        help="Ticket ID to display (e.g. T-90001).",
    )
    view_parser.add_argument(
        "--role",
        required=True,
        choices=["client", "support", "functional", "developer"],
        help="Viewer role.",
    )
    view_parser.add_argument(
        "--user",
        default=None,
        help="Viewer user ID (applies to developer role).",
    )
    view_parser.add_argument(
        "--assigned-to",
        default=None,
        help="Assigned developer user ID for the ticket (applies to developer role).",
    )

    return parser


def _handle_index(args: argparse.Namespace) -> int:
    tickets_path: Path = args.tickets
    try:
        settings = load_settings()
        result = build_index(
            tickets_path=tickets_path,
            modules_dir=settings.modules_dir,
            index_dir=settings.index_dir,
            embedding_model=settings.embedding_model,
        )
    except (FileNotFoundError, ValueError, ConfigurationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Indexed {result.n_tickets} historical tickets and {result.n_module_chunks} "
        f"module-note chunks ({result.total_documents} total docs, dim={result.embedding_dim}) "
        f"into {result.index_dir} ({result.index_size_bytes:,} bytes in {result.build_time_seconds:.2f}s)."
    )
    return 0


def _handle_predict(args: argparse.Namespace) -> int:
    input_path: Path = args.input
    if not input_path.exists():
        print(f"Error: input JSONL file not found: {input_path}", file=sys.stderr)
        return 1

    try:
        settings = load_settings()
        pipeline = TicketPipeline.from_settings(settings)
        predictions = pipeline.predict_jsonl(input_path, args.output, err_stream=sys.stderr)
    except (FileNotFoundError, ValueError, ConfigurationError, IndexErrorBase) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Processed {len(predictions)} ticket(s) into {args.output}.",
        file=sys.stderr,
    )
    return 0


def _handle_evaluate(args: argparse.Namespace) -> int:
    gold_path: Path = args.gold
    if not gold_path.exists():
        print(f"Error: gold dataset file not found: {gold_path}", file=sys.stderr)
        return 1

    try:
        settings = load_settings()
        candidate_name = settings.require_candidate_name()
        settings.require_gemini_api_key()
        pipeline = TicketPipeline.from_settings(settings)
        summary = evaluate_gold_file(
            gold_path=gold_path,
            out_path=args.out,
            pipeline=pipeline,
            candidate_name=candidate_name,
        )
    except (FileNotFoundError, ValueError, ConfigurationError, IndexErrorBase, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Evaluated {summary.report.n_tickets} tickets from {gold_path.name} -> {args.out}\n"
        f"  metrics: {json.dumps(summary.report.metrics.model_dump(mode='json'))}\n"
        f"  latency_ms: avg={summary.avg_latency_ms}, median={summary.median_latency_ms}, "
        f"p95={summary.p95_latency_ms}, max={summary.max_latency_ms}, "
        f"under_15s={summary.pct_under_15s}%\n"
        f"  warm_latency_ms: avg={summary.warm_avg_latency_ms}, p95={summary.warm_p95_latency_ms}\n"
        f"  gemini_calls: ok={summary.successful_gemini_calls}, fallbacks={summary.fallback_count}, "
        f"total_cost_usd={summary.total_cost_usd:.6f}",
        file=sys.stderr,
    )
    return 0


def _handle_view(args: argparse.Namespace) -> int:
    try:
        predictions = load_predictions_jsonl(args.predictions)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    match = next((p for p in predictions if p.ticket_id == args.ticket_id), None)
    if match is None:
        print(
            f"Error: ticket_id {args.ticket_id!r} not found in {args.predictions}.",
            file=sys.stderr,
        )
        return 1

    view_payload = render_ticket_view(
        match,
        role=args.role,
        user=args.user,
        assigned_to=args.assigned_to,
    )
    print(json.dumps(view_payload, indent=2, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning an integer exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "index":
        return _handle_index(args)
    if args.command == "predict":
        return _handle_predict(args)
    if args.command == "evaluate":
        return _handle_evaluate(args)
    if args.command == "view":
        return _handle_view(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
