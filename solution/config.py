"""Application configuration loaded from environment variables and optional .env file.

Configured specifically for Google Gemini (`google-genai`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_TEMPERATURE = 0.0
DEFAULT_GEMINI_TIMEOUT_SECONDS = 12.0
DEFAULT_GEMINI_THINKING_LEVEL = "LOW"
DEFAULT_GEMINI_RETRY_ATTEMPTS = 2
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_INDEX_DIR = Path("index")
DEFAULT_MODULES_DIR = Path("data/modules")

VALID_THINKING_LEVELS = frozenset({"MINIMAL", "LOW", "MEDIUM", "HIGH"})


class ConfigurationError(ValueError):
    """Raised when an environment variable contains an invalid configuration value."""


def _parse_float(raw: str | None, default: float, name: str) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {name} must be a number, got {raw!r}."
        ) from exc


def _parse_int(raw: str | None, default: int, name: str) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {name} must be an integer, got {raw!r}."
        ) from exc


def _parse_optional_nonneg_float(raw: str | None, name: str) -> float | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {name} must be a number, got {raw!r}."
        ) from exc
    if val < 0:
        raise ConfigurationError(
            f"Environment variable {name} must be non-negative, got {val}."
        )
    return val


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Force Intellect AI Support Ticket Assistant."""

    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_temperature: float = DEFAULT_GEMINI_TEMPERATURE
    gemini_timeout_seconds: float = DEFAULT_GEMINI_TIMEOUT_SECONDS
    gemini_thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL
    gemini_retry_attempts: int = DEFAULT_GEMINI_RETRY_ATTEMPTS
    gemini_input_price_per_1m: float | None = None
    gemini_output_price_per_1m: float | None = None
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    candidate_name: str = ""
    index_dir: Path = DEFAULT_INDEX_DIR
    modules_dir: Path = DEFAULT_MODULES_DIR

    def __post_init__(self) -> None:
        if not self.gemini_model.strip():
            raise ConfigurationError("GEMINI_MODEL must not be empty.")
        if not (0.0 <= self.gemini_temperature <= 2.0):
            raise ConfigurationError(
                f"GEMINI_TEMPERATURE must be between 0.0 and 2.0, got {self.gemini_temperature}."
            )
        if self.gemini_timeout_seconds <= 0:
            raise ConfigurationError(
                f"GEMINI_TIMEOUT_SECONDS must be positive, got {self.gemini_timeout_seconds}."
            )
        if self.gemini_thinking_level.upper() not in VALID_THINKING_LEVELS:
            raise ConfigurationError(
                f"GEMINI_THINKING_LEVEL must be one of {sorted(VALID_THINKING_LEVELS)}, "
                f"got {self.gemini_thinking_level!r}."
            )
        if not (1 <= self.gemini_retry_attempts <= 3):
            raise ConfigurationError(
                f"GEMINI_RETRY_ATTEMPTS must be between 1 and 3, got {self.gemini_retry_attempts}."
            )

    def require_candidate_name(self) -> str:
        """Return the configured candidate name or raise if unset."""
        name = self.candidate_name.strip()
        if not name:
            raise ConfigurationError(
                "CANDIDATE_NAME is not configured. Set CANDIDATE_NAME in your environment or .env file."
            )
        return name

    def require_gemini_api_key(self) -> str:
        """Return the configured Gemini API key or raise if unset."""
        if not self.gemini_api_key or not self.gemini_api_key.strip():
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your environment or .env file."
            )
        return self.gemini_api_key.strip()


def load_settings(
    env: Mapping[str, str] | None = None,
    *,
    env_file: Path | str | None = None,
    load_dotenv_file: bool = True,
) -> Settings:
    """Load application settings from environment variables (and optionally .env).

    When ``env`` is provided, values are read strictly from that mapping without
    mutating ``os.environ`` (useful for deterministic testing).
    """
    if env is None:
        if load_dotenv_file:
            load_dotenv(dotenv_path=env_file, override=False)
        source: Mapping[str, str] = os.environ
    else:
        source = env

    raw_api_key = source.get("GEMINI_API_KEY")
    api_key = raw_api_key.strip() if raw_api_key and raw_api_key.strip() else None

    raw_model = source.get("GEMINI_MODEL")
    model = raw_model.strip() if raw_model and raw_model.strip() else DEFAULT_GEMINI_MODEL

    temperature = _parse_float(
        source.get("GEMINI_TEMPERATURE"), DEFAULT_GEMINI_TEMPERATURE, "GEMINI_TEMPERATURE"
    )
    timeout_seconds = _parse_float(
        source.get("GEMINI_TIMEOUT_SECONDS"),
        DEFAULT_GEMINI_TIMEOUT_SECONDS,
        "GEMINI_TIMEOUT_SECONDS",
    )
    raw_thinking = (source.get("GEMINI_THINKING_LEVEL") or "").strip().upper()
    thinking_level = raw_thinking or DEFAULT_GEMINI_THINKING_LEVEL
    retry_attempts = _parse_int(
        source.get("GEMINI_RETRY_ATTEMPTS"),
        DEFAULT_GEMINI_RETRY_ATTEMPTS,
        "GEMINI_RETRY_ATTEMPTS",
    )
    input_price = _parse_optional_nonneg_float(
        source.get("GEMINI_INPUT_PRICE_PER_1M"), "GEMINI_INPUT_PRICE_PER_1M"
    )
    output_price = _parse_optional_nonneg_float(
        source.get("GEMINI_OUTPUT_PRICE_PER_1M"), "GEMINI_OUTPUT_PRICE_PER_1M"
    )

    candidate_name = (source.get("CANDIDATE_NAME") or "").strip()

    raw_index_dir = (source.get("INDEX_DIR") or "").strip()
    index_dir = Path(raw_index_dir) if raw_index_dir else DEFAULT_INDEX_DIR

    raw_modules_dir = (source.get("MODULES_DIR") or "").strip()
    modules_dir = Path(raw_modules_dir) if raw_modules_dir else DEFAULT_MODULES_DIR

    raw_embedding_model = (source.get("EMBEDDING_MODEL") or "").strip()
    embedding_model = raw_embedding_model or DEFAULT_EMBEDDING_MODEL

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model,
        gemini_temperature=temperature,
        gemini_timeout_seconds=timeout_seconds,
        gemini_thinking_level=thinking_level,
        gemini_retry_attempts=retry_attempts,
        gemini_input_price_per_1m=input_price,
        gemini_output_price_per_1m=output_price,
        embedding_model=embedding_model,
        candidate_name=candidate_name,
        index_dir=index_dir,
        modules_dir=modules_dir,
    )
