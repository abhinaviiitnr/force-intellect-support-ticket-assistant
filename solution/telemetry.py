"""Latency timing, configurable Gemini API pricing, and telemetry helpers (R8).

Pricing source: https://ai.google.dev/pricing
Date checked: 2026-12-17
Notes:
- gemini-3.8-flash introductory rate (through 2026-12-31): $0.75 / 1M input, $3.75 / 1M output
  (standard rate $1.50 / $7.50 starting 2027-01-01; override via GEMINI_INPUT_PRICE_PER_1M /
  GEMINI_OUTPUT_PRICE_PER_1M as needed).
- Local FastEmbed CPU retrieval has $0.00 API cost and is tracked separately from Gemini usage.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import TracebackType

from solution.models import Telemetry

PRICING_SOURCE_URL = "https://ai.google.dev/pricing"
PRICING_CHECKED_DATE = "2026-12-17"


@dataclass(frozen=True)
class ModelPricing:
    """USD price per 1,000,000 input and output tokens."""

    input_per_1m_usd: float
    output_per_1m_usd: float


# Documented defaults (USD per 1M tokens); configurable via Settings overrides.
DEFAULT_GEMINI_PRICING_PER_1M: dict[str, ModelPricing] = {
    "gemini-3.8-flash": ModelPricing(input_per_1m_usd=0.75, output_per_1m_usd=3.75),
    "gemini-3.7-flash": ModelPricing(input_per_1m_usd=0.75, output_per_1m_usd=3.75),
    "gemini-3.5-flash-lite": ModelPricing(input_per_1m_usd=0.30, output_per_1m_usd=2.50),
    "gemini-3.5-flash": ModelPricing(input_per_1m_usd=1.50, output_per_1m_usd=9.00),
    "gemini-3.1-flash-lite": ModelPricing(input_per_1m_usd=0.25, output_per_1m_usd=1.50),
    "gemini-2.5-flash": ModelPricing(input_per_1m_usd=0.30, output_per_1m_usd=2.50),
    "gemini-2.5-pro": ModelPricing(input_per_1m_usd=1.25, output_per_1m_usd=10.00),
}


def resolve_model_pricing(
    model: str,
    *,
    input_price_override: float | None = None,
    output_price_override: float | None = None,
) -> ModelPricing | None:
    """Resolve per-1M token pricing for a Gemini model, applying explicit overrides first.

    Uses exact model-ID lookup first, then longest-prefix fallback (so e.g.
    `gemini-3.5-flash-lite-*` never accidentally matches `gemini-3.5-flash`).
    """
    normalized = model.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]

    base: ModelPricing | None = DEFAULT_GEMINI_PRICING_PER_1M.get(normalized)
    if base is None:
        for prefix, pricing in sorted(
            DEFAULT_GEMINI_PRICING_PER_1M.items(),
            key=lambda kv: len(kv[0]),
            reverse=True,
        ):
            if normalized.startswith(prefix):
                base = pricing
                break

    if input_price_override is not None and output_price_override is not None:
        return ModelPricing(
            input_per_1m_usd=input_price_override,
            output_per_1m_usd=output_price_override,
        )
    if base is None:
        return None
    return ModelPricing(
        input_per_1m_usd=(
            input_price_override
            if input_price_override is not None
            else base.input_per_1m_usd
        ),
        output_per_1m_usd=(
            output_price_override
            if output_price_override is not None
            else base.output_per_1m_usd
        ),
    )


def estimate_gemini_cost_usd(
    *,
    model: str,
    input_tokens: int,
    output_tokens: int,
    input_price_override: float | None = None,
    output_price_override: float | None = None,
) -> tuple[float, bool]:
    """Calculate estimated Gemini API cost in USD.

    Returns ``(cost_usd, pricing_found)``. When pricing is unknown for a custom model
    and no overrides are configured, returns ``(0.0, False)``.
    """
    pricing = resolve_model_pricing(
        model,
        input_price_override=input_price_override,
        output_price_override=output_price_override,
    )
    if pricing is None:
        return 0.0, False

    cost = (
        (max(0, input_tokens) / 1_000_000.0) * pricing.input_per_1m_usd
        + (max(0, output_tokens) / 1_000_000.0) * pricing.output_per_1m_usd
    )
    return round(cost, 6), True


class LatencyTimer:
    """Context manager measuring elapsed wall-clock time in milliseconds."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> LatencyTimer:
        self._start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.elapsed_ms = round((time.perf_counter() - self._start) * 1000.0, 2)


def build_telemetry(
    *,
    latency_ms: float,
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
) -> Telemetry:
    """Construct a validated Telemetry object."""
    return Telemetry(
        latency_ms=round(max(0.0, float(latency_ms)), 2),
        input_tokens=int(input_tokens),
        output_tokens=int(output_tokens),
        cost_usd=round(max(0.0, float(cost_usd)), 6),
        model=model,
    )
