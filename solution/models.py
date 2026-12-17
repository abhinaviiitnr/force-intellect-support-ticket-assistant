"""Strict Pydantic v2 data models matching the repository JSON schemas.

Authoritative schema sources:
- data/schema/ticket_input.schema.json
- data/schema/prediction.schema.json
- data/schema/metrics.schema.json
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

TICKET_ID_PATTERN = re.compile(r"^T-[0-9]{4,6}$")
ISO_DATETIME_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")

Priority = Literal["P1", "P2", "P3", "P4"]
ERPModule = Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]
Visibility = Literal["direct", "technical_restricted", "manual"]
Audience = Literal["client", "functional", "support", "developer"]
CitationSourceType = Literal["ticket", "module_note"]
ViewerRole = Literal["client", "support", "functional", "developer"]


class TicketInput(BaseModel):
    """Incoming support ticket matching data/schema/ticket_input.schema.json."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: StrictStr
    created_at: StrictStr
    client_id: StrictStr = Field(min_length=1)
    priority: Optional[Priority] = None
    module: Optional[StrictStr] = None
    subject: StrictStr
    description: StrictStr
    attachments_text: Optional[StrictStr] = None

    @field_validator("ticket_id")
    @classmethod
    def validate_ticket_id(cls, value: str) -> str:
        if not TICKET_ID_PATTERN.match(value):
            raise ValueError(
                f"ticket_id must match pattern '^T-[0-9]{{4,6}}$', got {value!r}."
            )
        return value

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value: str) -> str:
        if not ISO_DATETIME_PATTERN.match(value):
            raise ValueError(f"created_at must be an ISO-8601 date-time string, got {value!r}.")
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(
                f"created_at must be a valid ISO-8601 date-time string, got {value!r}."
            ) from exc
        return value

    @model_validator(mode="before")
    @classmethod
    def reject_explicit_null_priority(cls, data: Any) -> Any:
        if isinstance(data, dict) and "priority" in data and data["priority"] is None:
            raise ValueError("priority cannot be null; omit the field or pass one of P1..P4.")
        return data


class SolvableByAI(BaseModel):
    """R1 decision: whether the ticket is an AI-solvable support issue."""

    model_config = ConfigDict(extra="forbid")

    value: StrictBool
    confidence: StrictFloat = Field(ge=0.0, le=1.0)
    reason: StrictStr = Field(max_length=400)


class Clarity(BaseModel):
    """R2 decision: whether the ticket has enough information to act on."""

    model_config = ConfigDict(extra="forbid")

    is_clear: StrictBool
    missing_information: list[StrictStr]
    suggested_rewrite: Optional[StrictStr]

    @model_validator(mode="after")
    def enforce_rewrite_when_unclear(self) -> Clarity:
        if not self.is_clear:
            if self.suggested_rewrite is None or not self.suggested_rewrite.strip():
                raise ValueError(
                    "clarity.suggested_rewrite must be a non-empty string when clarity.is_clear is false."
                )
        return self


class Classification(BaseModel):
    """R6 decision: ERP module classification."""

    model_config = ConfigDict(extra="forbid")

    module: ERPModule


class Solution(BaseModel):
    """Safe-to-show non-technical solution or neutral escalation summary."""

    model_config = ConfigDict(extra="forbid")

    summary: StrictStr
    steps: list[StrictStr]
    audience: Audience


class TechnicalSolution(BaseModel):
    """Developer-only repair instructions (never shown to unauthorized viewers)."""

    model_config = ConfigDict(extra="forbid")

    root_cause_hypothesis: StrictStr
    fix_steps: list[StrictStr]
    affected_components: Optional[list[StrictStr]] = None


class Citation(BaseModel):
    """Reference to an existing knowledge-base source (past ticket or module note)."""

    model_config = ConfigDict(extra="forbid")

    source_type: Optional[CitationSourceType] = None
    id: StrictStr = Field(min_length=1)
    relevance: Optional[StrictFloat] = Field(default=None, ge=0.0, le=1.0)
    quote: Optional[StrictStr] = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_source_id_consistency(self) -> Citation:
        if self.source_type == "module_note" and not self.id.startswith("MOD-"):
            raise ValueError(
                f"Citation with source_type='module_note' must use a 'MOD-*' ID, got {self.id!r}."
            )
        if self.source_type == "ticket" and not TICKET_ID_PATTERN.match(self.id):
            raise ValueError(
                f"Citation with source_type='ticket' must use a 'T-NNNNN' ID, got {self.id!r}."
            )
        return self


class Telemetry(BaseModel):
    """R8 telemetry: per-ticket latency, token counts, cost, and model name."""

    model_config = ConfigDict(extra="forbid")

    latency_ms: StrictFloat = Field(ge=0.0)
    input_tokens: StrictInt = Field(ge=0)
    output_tokens: StrictInt = Field(ge=0)
    cost_usd: StrictFloat = Field(ge=0.0)
    model: StrictStr = Field(min_length=1)


class Prediction(BaseModel):
    """Per-ticket prediction contract matching data/schema/prediction.schema.json."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: StrictStr = Field(min_length=1)
    solvable_by_ai: SolvableByAI
    clarity: Clarity
    classification: Classification
    requires_technical_team: StrictBool
    visibility: Visibility
    solution: Optional[Solution]
    technical_solution: Optional[TechnicalSolution]
    citations: list[Citation]
    similar_ticket_ids: list[StrictStr] = Field(default_factory=list)
    confidence: StrictFloat = Field(ge=0.0, le=1.0)
    telemetry: Telemetry
    debug: Optional[dict[str, Any]] = None

    @model_validator(mode="after")
    def enforce_cross_field_invariants(self) -> Prediction:
        if self.visibility == "manual":
            if self.solvable_by_ai.value is not False:
                raise ValueError(
                    "When visibility is 'manual', solvable_by_ai.value must be false."
                )
            if self.solution is not None:
                raise ValueError("When visibility is 'manual', solution must be null.")
            if self.technical_solution is not None:
                raise ValueError(
                    "When visibility is 'manual', technical_solution must be null."
                )
            if self.requires_technical_team:
                raise ValueError(
                    "When visibility is 'manual', requires_technical_team must be false."
                )
        else:
            if self.solvable_by_ai.value is not True:
                raise ValueError(
                    f"When visibility is {self.visibility!r}, solvable_by_ai.value must be true."
                )
            if self.solution is None:
                raise ValueError(
                    f"solution may only be null when visibility is 'manual' (got visibility={self.visibility!r})."
                )

        if self.requires_technical_team:
            if self.visibility != "technical_restricted":
                raise ValueError(
                    "When requires_technical_team is true, visibility must be 'technical_restricted'."
                )
            if self.technical_solution is None:
                raise ValueError(
                    "When requires_technical_team is true, technical_solution must not be null."
                )
        else:
            if self.visibility == "technical_restricted":
                raise ValueError(
                    "visibility cannot be 'technical_restricted' when requires_technical_team is false."
                )
            if self.technical_solution is not None:
                raise ValueError(
                    "technical_solution must be null when requires_technical_team is false."
                )

        return self

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize to a schema-compliant JSON dictionary, omitting unset optional fields."""
        data = self.model_dump(mode="json")
        if data.get("debug") is None:
            data.pop("debug", None)
        if data.get("technical_solution") is not None:
            if data["technical_solution"].get("affected_components") is None:
                data["technical_solution"].pop("affected_components", None)
        for citation in data.get("citations", []):
            if citation.get("source_type") is None:
                citation.pop("source_type", None)
            if citation.get("relevance") is None:
                citation.pop("relevance", None)
        return data


class MetricsValues(BaseModel):
    """The 5 required evaluation metrics defined in validation/VALIDATION.md."""

    model_config = ConfigDict(extra="forbid")

    solvability_accuracy: StrictFloat = Field(ge=0.0, le=1.0)
    clarity_f1: StrictFloat = Field(ge=0.0, le=1.0)
    technical_routing_f1: StrictFloat = Field(ge=0.0, le=1.0)
    citation_hit_rate: StrictFloat = Field(ge=0.0, le=1.0)
    avg_cost_usd_per_ticket: StrictFloat = Field(ge=0.0)


class MetricsReport(BaseModel):
    """Submission metrics file matching data/schema/metrics.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    candidate_name: StrictStr
    dataset: StrictStr
    n_tickets: StrictInt = Field(ge=1)
    metrics: MetricsValues
