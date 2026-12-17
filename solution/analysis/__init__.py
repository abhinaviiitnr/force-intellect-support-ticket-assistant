"""Gemini structured analysis and deterministic post-processing package."""

from solution.analysis.gemini_client import (
    CandidateCitation,
    GeminiAnalysisError,
    GeminiAnalyzer,
    GeminiCallResult,
    GeminiTicketAnalysis,
    build_analysis_prompt,
    build_generate_config,
    build_http_options,
)
from solution.analysis.postprocess import (
    build_prediction_from_analysis,
    compute_deterministic_confidence,
    contains_technical_leak,
    sanitize_public_solution,
    validate_citations,
)

__all__ = [
    "CandidateCitation",
    "GeminiAnalysisError",
    "GeminiAnalyzer",
    "GeminiCallResult",
    "GeminiTicketAnalysis",
    "build_analysis_prompt",
    "build_generate_config",
    "build_http_options",
    "build_prediction_from_analysis",
    "compute_deterministic_confidence",
    "contains_technical_leak",
    "sanitize_public_solution",
    "validate_citations",
]
