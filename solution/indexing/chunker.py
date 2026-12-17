"""Knowledge-base document construction for past tickets and module notes.

Only indexes:
- Historical tickets from `data/tickets/past_tickets.json`
- The five ERP module notes under `data/modules/`

Never fabricates source IDs and never indexes practice/evaluation data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

SourceType = Literal["ticket", "module_note"]

MODULE_FILE_TO_ID: dict[str, tuple[str, str]] = {
    "finance": ("MOD-FINANCE", "finance"),
    "hr_payroll": ("MOD-HR_PAYROLL", "hr_payroll"),
    "inventory": ("MOD-INVENTORY", "inventory"),
    "procurement": ("MOD-PROCUREMENT", "procurement"),
    "sales": ("MOD-SALES", "sales"),
}

_REQUIRED_TICKET_KEYS = (
    "ticket_id",
    "subject",
    "description",
    "root_cause",
    "solution",
    "resolution_steps",
    "error_codes",
    "resolved_by_role",
)


@dataclass(frozen=True)
class IndexDocument:
    """A single searchable unit in the local knowledge base index."""

    chunk_id: str
    source_id: str
    source_type: SourceType
    module: str | None
    text: str
    searchable_text: str
    error_codes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "source_type": self.source_type,
            "module": self.module,
            "text": self.text,
            "searchable_text": self.searchable_text,
            "error_codes": list(self.error_codes),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexDocument:
        return cls(
            chunk_id=str(data["chunk_id"]),
            source_id=str(data["source_id"]),
            source_type=data["source_type"],
            module=data.get("module"),
            text=str(data["text"]),
            searchable_text=str(data["searchable_text"]),
            error_codes=list(data.get("error_codes") or []),
            metadata=dict(data.get("metadata") or {}),
        )


def build_ticket_document(raw_ticket: dict[str, Any]) -> IndexDocument:
    """Build an IndexDocument from one record in past_tickets.json.

    Includes subject, description, error_codes, root_cause, solution, and
    resolution_steps in searchable_text so vague historical descriptions still
    match detailed incoming tickets.
    """
    if "input" in raw_ticket and "gold" in raw_ticket:
        raise ValueError(
            "Refusing to index a practice/gold record containing {'input', 'gold'}. "
            "Only historical tickets from past_tickets.json may be indexed."
        )

    missing = [k for k in _REQUIRED_TICKET_KEYS if k not in raw_ticket]
    if missing:
        raise ValueError(
            f"Past ticket record missing required keys {missing}: "
            f"ticket_id={raw_ticket.get('ticket_id')!r}"
        )

    ticket_id = str(raw_ticket["ticket_id"]).strip()
    subject = str(raw_ticket["subject"]).strip()
    description = str(raw_ticket["description"]).strip()
    root_cause = str(raw_ticket["root_cause"]).strip()
    solution = str(raw_ticket["solution"]).strip()
    steps = [str(s).strip() for s in (raw_ticket.get("resolution_steps") or []) if str(s).strip()]
    error_codes = [str(c).strip() for c in (raw_ticket.get("error_codes") or []) if str(c).strip()]
    portal_module = raw_ticket.get("module")
    resolved_by_role = str(raw_ticket["resolved_by_role"]).strip()
    priority = raw_ticket.get("priority")

    sections = [
        f"Subject: {subject}",
        f"Description: {description}",
    ]
    if error_codes:
        sections.append(f"Error codes: {', '.join(error_codes)}")
    sections.append(f"Root cause: {root_cause}")
    sections.append(f"Solution: {solution}")
    if steps:
        sections.append("Resolution steps: " + "; ".join(steps))

    searchable_text = "\n".join(sections)

    return IndexDocument(
        chunk_id=ticket_id,
        source_id=ticket_id,
        source_type="ticket",
        module=portal_module,
        text=searchable_text,
        searchable_text=searchable_text,
        error_codes=error_codes,
        metadata={
            "ticket_id": ticket_id,
            "resolved_by_role": resolved_by_role,
            "module": portal_module,
            "error_codes": error_codes,
            "priority": priority,
            "subject": subject,
        },
    )


def chunk_module_note(module_path: Path) -> list[IndexDocument]:
    """Split a module note .txt file into paragraph and bullet-level chunks.

    Preserves the official module-note ID (e.g. MOD-FINANCE) on every chunk
    without fabricating new source IDs.
    """
    stem = module_path.stem.lower()
    if stem not in MODULE_FILE_TO_ID:
        raise ValueError(
            f"Unknown module note file {module_path.name!r}; expected one of "
            f"{sorted(MODULE_FILE_TO_ID)}."
        )

    source_id, module_name = MODULE_FILE_TO_ID[stem]
    raw_text = module_path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    if not raw_text:
        return []

    raw_chunks: list[str] = []
    paragraph_lines: list[str] = []
    bullet_heading: str | None = None

    def flush_paragraph() -> None:
        if paragraph_lines:
            joined = " ".join(line.strip() for line in paragraph_lines if line.strip()).strip()
            if joined:
                raw_chunks.append(joined)
            paragraph_lines.clear()

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            bullet_heading = None
            continue

        if stripped.startswith("- "):
            flush_paragraph()
            bullet_text = stripped[2:].strip()
            if bullet_heading:
                raw_chunks.append(f"{bullet_heading} {bullet_text}")
            else:
                raw_chunks.append(bullet_text)
            continue

        if stripped.endswith(":") and len(stripped) <= 60:
            flush_paragraph()
            bullet_heading = stripped
            continue

        bullet_heading = None
        paragraph_lines.append(stripped)

    flush_paragraph()

    # Merge tiny single-line title header (e.g. "finance notes, support desk") into the first body paragraph
    if len(raw_chunks) >= 2 and len(raw_chunks[0]) < 45:
        raw_chunks = [f"{raw_chunks[0]}. {raw_chunks[1]}"] + raw_chunks[2:]

    docs: list[IndexDocument] = []
    for idx, chunk_text in enumerate(raw_chunks, start=1):
        chunk_id = f"{source_id}::chunk-{idx:02d}"
        searchable = f"Module: {module_name} ({source_id})\n{chunk_text}"
        docs.append(
            IndexDocument(
                chunk_id=chunk_id,
                source_id=source_id,
                source_type="module_note",
                module=module_name,
                text=chunk_text,
                searchable_text=searchable,
                error_codes=[],
                metadata={
                    "source_id": source_id,
                    "module": module_name,
                    "chunk_id": chunk_id,
                    "filename": module_path.name,
                },
            )
        )
    return docs


def load_all_module_chunks(modules_dir: Path) -> list[IndexDocument]:
    """Load and chunk all five module note files deterministically."""
    if not modules_dir.exists():
        raise FileNotFoundError(f"Modules directory not found: {modules_dir}")

    chunks: list[IndexDocument] = []
    for stem in sorted(MODULE_FILE_TO_ID):
        path = modules_dir / f"{stem}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Required module note file not found: {path}")
        chunks.extend(chunk_module_note(path))
    return chunks
