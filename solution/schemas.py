"""Helpers to load and validate objects against the repository's official JSON schemas."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = REPO_ROOT / "data" / "schema"

_JSON_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


@lru_cache(maxsize=8)
def load_schema(schema_name: str) -> dict[str, Any]:
    """Load one of the JSON schemas under data/schema/."""
    path = SCHEMA_DIR / schema_name
    if not path.exists():
        raise FileNotFoundError(f"Schema file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _JSON_TYPES[expected])


def validate_against_schema(obj: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate a JSON-compatible object against a schema (mirrors validate_submission.py)."""
    expected_type = schema.get("type")
    if expected_type:
        allowed = expected_type if isinstance(expected_type, list) else [expected_type]
        if not any(_type_ok(obj, t) for t in allowed):
            return [f"{path}: expected {expected_type}, got {type(obj).__name__}"]
    if obj is None:
        return []

    errors: list[str] = []
    if "enum" in schema and obj not in schema["enum"]:
        errors.append(f"{path}: {obj!r} not in {schema['enum']}")
    if isinstance(obj, str) and "maxLength" in schema and len(obj) > schema["maxLength"]:
        errors.append(f"{path}: length {len(obj)} > maxLength {schema['maxLength']}")
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errors.append(f"{path}: {obj} < {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            errors.append(f"{path}: {obj} > {schema['maximum']}")
    if isinstance(obj, dict):
        for req in schema.get("required", []):
            if req not in obj:
                errors.append(f"{path}: missing '{req}'")
        if schema.get("additionalProperties") is False:
            allowed_keys = schema.get("properties", {})
            for key in obj:
                if key not in allowed_keys:
                    errors.append(f"{path}: unexpected key '{key}'")
        for key, subschema in schema.get("properties", {}).items():
            if key in obj:
                errors.extend(validate_against_schema(obj[key], subschema, f"{path}.{key}"))
    if isinstance(obj, list) and "items" in schema:
        for idx, item in enumerate(obj):
            errors.extend(validate_against_schema(item, schema["items"], f"{path}[{idx}]"))
    return errors


def validate_ticket_input_schema(payload: dict[str, Any]) -> list[str]:
    """Return a list of schema violations for an incoming ticket dict."""
    return validate_against_schema(payload, load_schema("ticket_input.schema.json"))


def validate_prediction_schema(payload: dict[str, Any]) -> list[str]:
    """Return a list of schema violations for a prediction dict."""
    return validate_against_schema(payload, load_schema("prediction.schema.json"))


def validate_metrics_schema(payload: dict[str, Any]) -> list[str]:
    """Return a list of schema violations for a metrics report dict."""
    return validate_against_schema(payload, load_schema("metrics.schema.json"))
