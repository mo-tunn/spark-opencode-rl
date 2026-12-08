"""Normalize read-only Modal CLI JSON across supported CLI output shapes."""

from __future__ import annotations

import json
from collections.abc import Mapping


def _value(row: Mapping, *names: str):
    for name in names:
        if name in row:
            return row[name]
    raise ValueError(f"Modal CLI row is missing all recognized fields: {names}")


def normalize_app_rows(payload: str | bytes) -> list[dict]:
    """Return app rows with stable lowercase keys from Modal's JSON output."""
    rows = json.loads(payload)
    if not isinstance(rows, list):
        raise ValueError("Modal app list JSON must be an array")
    normalized = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Modal app list contains a non-object row")
        normalized.append({
            "app_id": str(_value(row, "app_id", "App ID")),
            "description": str(_value(row, "description", "Description")),
            "state": str(_value(row, "state", "State")),
            "tasks": int(_value(row, "tasks", "Tasks")),
            "created_at": _value(row, "created_at", "Created at"),
            "stopped_at": _value(row, "stopped_at", "Stopped at"),
        })
    return normalized
