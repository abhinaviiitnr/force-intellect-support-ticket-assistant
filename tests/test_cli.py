"""CLI argument parsing, JSONL handling, and error reporting tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from solution.cli import build_parser, main
from solution.schemas import validate_prediction_schema

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PREDICTION_PATH = REPO_ROOT / "examples" / "prediction.example.json"
PAST_TICKETS_PATH = REPO_ROOT / "data" / "tickets" / "past_tickets.json"
PRACTICE_TICKETS_PATH = REPO_ROOT / "data" / "tickets" / "practice_tickets.json"


def test_cli_argument_parsing_all_commands() -> None:
    parser = build_parser()

    ns_index = parser.parse_args(["index", "--tickets", "data/tickets/past_tickets.json"])
    assert ns_index.command == "index"
    assert ns_index.tickets == Path("data/tickets/past_tickets.json")

    ns_predict = parser.parse_args(
        ["predict", "--input", "in.jsonl", "--output", "out.jsonl"]
    )
    assert ns_predict.command == "predict"
    assert ns_predict.input == Path("in.jsonl")
    assert ns_predict.output == Path("out.jsonl")

    ns_eval = parser.parse_args(
        ["evaluate", "--gold", "data/tickets/practice_tickets.json", "--out", "m.json"]
    )
    assert ns_eval.command == "evaluate"
    assert ns_eval.gold == Path("data/tickets/practice_tickets.json")
    assert ns_eval.out == Path("m.json")

    ns_view = parser.parse_args(
        [
            "view",
            "--predictions",
            "preds.jsonl",
            "--ticket-id",
            "T-90001",
            "--role",
            "developer",
            "--user",
            "dev_17",
            "--assigned-to",
            "dev_17",
        ]
    )
    assert ns_view.command == "view"
    assert ns_view.role == "developer"
    assert ns_view.user == "dev_17"
    assert ns_view.assigned_to == "dev_17"


def test_cli_index_valid_and_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["index", "--tickets", str(PAST_TICKETS_PATH)])
    assert code == 0
    assert "60 historical tickets" in capsys.readouterr().out

    code_missing = main(["index", "--tickets", "does_not_exist.json"])
    assert code_missing == 1
    assert "not found" in capsys.readouterr().err


def test_cli_predict_jsonl_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    in_path = tmp_path / "tickets.jsonl"
    out_path = tmp_path / "predictions.jsonl"

    tickets = [
        {
            "ticket_id": "T-90001",
            "created_at": "2026-11-01T10:00:00Z",
            "client_id": "C-001",
            "priority": "P3",
            "module": "finance",
            "subject": "Cash book review",
            "description": "Need to see cancelled payments.",
            "attachments_text": None,
        },
        {
            "ticket_id": "T-90002",
            "created_at": "2026-11-02T10:00:00Z",
            "client_id": "C-002",
            "subject": "Blank PDF",
            "description": "FIN-PRINT-620 on download.",
        },
    ]
    in_path.write_text(
        "\n".join(json.dumps(t) for t in tickets) + "\n\n", encoding="utf-8"
    )

    # Without GEMINI_API_KEY, predict must still emit 1 valid fallback prediction per ticket
    monkeypatch.setattr("solution.config.load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    code = main(["predict", "--input", str(in_path), "--output", str(out_path)])
    assert code == 0

    captured = capsys.readouterr()
    assert captured.out == ""  # diagnostics go to stderr, never stdout
    assert "Processed 2 ticket(s)" in captured.err

    lines = [l for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2
    for expected_ticket, line in zip(tickets, lines):
        pred = json.loads(line)
        assert pred["ticket_id"] == expected_ticket["ticket_id"]
        assert pred["visibility"] == "manual"
        assert pred["debug"]["error_category"] == "missing_api_key"
        assert validate_prediction_schema(pred) == []


def test_cli_predict_handles_missing_and_malformed_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    out_path = tmp_path / "out.jsonl"
    assert main(["predict", "--input", str(tmp_path / "missing.jsonl"), "--output", str(out_path)]) == 1
    assert "not found" in capsys.readouterr().err

    # Malformed lines must not be silently dropped; each emits a valid fallback record
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(
        '{not valid json "ticket_id": "T-88888"\n'
        + json.dumps({"ticket_id": "T-88889"}) + "\n",
        encoding="utf-8",
    )
    assert main(["predict", "--input", str(mixed), "--output", str(out_path)]) == 0
    err = capsys.readouterr().err
    assert "Warning:" in err
    lines = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2
    assert lines[0]["ticket_id"] == "T-88888"
    assert lines[1]["ticket_id"] == "T-88889"
    for pred in lines:
        assert pred["visibility"] == "manual"
        assert validate_prediction_schema(pred) == []


def test_cli_evaluate_requires_api_key_and_does_not_write_fake_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out_metrics = tmp_path / "metrics.json"
    monkeypatch.setattr("solution.config.load_dotenv", lambda *a, **kw: False)
    monkeypatch.setenv("CANDIDATE_NAME", "Configured Candidate")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    code = main(
        ["evaluate", "--gold", str(PRACTICE_TICKETS_PATH), "--out", str(out_metrics)]
    )
    assert code == 1
    assert not out_metrics.exists()
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_cli_evaluate_requires_candidate_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("solution.config.load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("CANDIDATE_NAME", raising=False)
    out_metrics = tmp_path / "metrics.json"

    code = main(
        ["evaluate", "--gold", str(PRACTICE_TICKETS_PATH), "--out", str(out_metrics)]
    )
    assert code == 1
    assert not out_metrics.exists()
    assert "CANDIDATE_NAME" in capsys.readouterr().err


def test_cli_view_client_and_developer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preds_path = tmp_path / "predictions.jsonl"
    example = json.loads(EXAMPLE_PREDICTION_PATH.read_text(encoding="utf-8"))
    preds_path.write_text(json.dumps(example) + "\n", encoding="utf-8")

    # Client view must hide technical_solution
    code_client = main(
        [
            "view",
            "--predictions",
            str(preds_path),
            "--ticket-id",
            "T-90001",
            "--role",
            "client",
        ]
    )
    assert code_client == 0
    client_out = json.loads(capsys.readouterr().out)
    assert client_out["ticket_id"] == "T-90001"
    assert "technical_solution" not in client_out

    # Assigned developer view includes technical_solution
    code_dev = main(
        [
            "view",
            "--predictions",
            str(preds_path),
            "--ticket-id",
            "T-90001",
            "--role",
            "developer",
            "--user",
            "dev_17",
            "--assigned-to",
            "dev_17",
        ]
    )
    assert code_dev == 0
    dev_out = json.loads(capsys.readouterr().out)
    assert "technical_solution" in dev_out
    assert dev_out["technical_solution"]["root_cause_hypothesis"]

    # Missing ticket ID returns non-zero
    code_missing = main(
        [
            "view",
            "--predictions",
            str(preds_path),
            "--ticket-id",
            "T-00000",
            "--role",
            "client",
        ]
    )
    assert code_missing == 1
    assert "not found" in capsys.readouterr().err
