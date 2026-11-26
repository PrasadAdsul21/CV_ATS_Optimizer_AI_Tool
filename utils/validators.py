"""
utils/validators.py
Input + JSON schema validators.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from utils.logger import get_logger

logger = get_logger(__name__)

_SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schemas"


def _load_schema(schema_name: str) -> dict:
    """Load a JSON schema by filename (without extension)."""
    schema_path = _SCHEMA_DIR / f"{schema_name}.schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema not found: {schema_path}")
    with schema_path.open(encoding="utf-8") as fh:
        return json.load(fh)


def validate_against_schema(data: Any, schema_name: str) -> list[str]:
    """
    Validate data against a JSON schema.
    Returns a list of error messages (empty list = valid).
    """
    try:
        schema = _load_schema(schema_name)
    except FileNotFoundError as exc:
        logger.warning("Schema '%s' not found: %s", schema_name, exc)
        return []  # Lenient: skip validation if schema missing

    validator = jsonschema.Draft7Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    return [f"{'.'.join(str(p) for p in e.path) or 'root'}: {e.message}" for e in errors]


def assert_valid(data: Any, schema_name: str) -> None:
    """Raise ValueError if data does not conform to the schema."""
    errors = validate_against_schema(data, schema_name)
    if errors:
        formatted = "\n  - ".join(errors)
        raise ValueError(f"Schema validation failed for '{schema_name}':\n  - {formatted}")


def validate_file_path(path: str | Path, allowed_extensions: tuple[str, ...]) -> Path:
    """
    Validate that path exists and has an allowed extension.
    Returns a resolved Path object.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"File does not exist: {p}")
    if not p.is_file():
        raise ValueError(f"Path is not a file: {p}")
    if p.suffix.lower() not in allowed_extensions:
        raise ValueError(
            f"Unsupported file type '{p.suffix}'. Allowed: {allowed_extensions}"
        )
    return p


def validate_non_empty_string(value: str, field_name: str) -> str:
    """Raise ValueError if value is blank."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' must be a non-empty string.")
    return value.strip()
