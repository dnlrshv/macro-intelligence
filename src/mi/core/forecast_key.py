"""Deterministic forecast key, so re-extracting a document never duplicates a forecast.

The key identifies a call by exactly (forecaster, target, made_at, type), the docs/03
"cheap now" recipe. Nothing else (horizon, relative leg, values) is part of it, so a
re-extraction that reads those differently still maps to the same call.

The forecaster is the person when known, else the institution, else the normalised
unresolved name. The target is the canonical target id, else the normalised unresolved
text. ``made_at`` is kept in full: converted to UTC at microsecond precision (what a
Postgres ``timestamptz`` stores), so two calls on the same day at different times differ.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from datetime import UTC, datetime
from typing import Final

KEY_VERSION: Final = "fk2"
FORECAST_TYPES: Final = ("direction", "level", "range", "probability", "relative")

_WS = re.compile(r"\s+")


def normalise_text(value: str) -> str:
    """NFKC, case-folded, whitespace-collapsed text used inside keys."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", value).casefold()).strip()


def _utc_instant(value: datetime) -> str:
    if not isinstance(value, datetime):
        raise TypeError(f"made_at must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("made_at must be timezone-aware")
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _forecaster(
    person_id: uuid.UUID | str | None,
    institution_id: uuid.UUID | str | None,
    forecaster_text: str | None,
) -> list[str]:
    if person_id is not None:
        return ["person", str(uuid.UUID(str(person_id)))]
    if institution_id is not None:
        return ["institution", str(uuid.UUID(str(institution_id)))]
    if forecaster_text and normalise_text(forecaster_text):
        return ["unresolved", normalise_text(forecaster_text)]
    raise ValueError("a forecast needs a person, an institution or a forecaster name")


def _target(target_id: str | None, unresolved_text: str | None) -> list[str]:
    if target_id is not None and target_id.strip():
        return ["target", target_id.strip()]
    if unresolved_text and normalise_text(unresolved_text):
        return ["unresolved", normalise_text(unresolved_text)]
    raise ValueError("a forecast needs a target id or unresolved target text")


def forecast_key(
    *,
    made_at: datetime,
    forecast_type: str,
    person_id: uuid.UUID | str | None = None,
    institution_id: uuid.UUID | str | None = None,
    forecaster_text: str | None = None,
    target_id: str | None = None,
    unresolved_target_text: str | None = None,
) -> str:
    """Return ``fk2:<sha256 hex>`` for a forecast. Pure and deterministic."""
    if forecast_type not in FORECAST_TYPES:
        raise ValueError(f"unknown forecast type {forecast_type!r}")
    parts: list[object] = [
        KEY_VERSION,
        _forecaster(person_id, institution_id, forecaster_text),
        _target(target_id, unresolved_target_text),
        _utc_instant(made_at),
        forecast_type,
    ]
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return f"{KEY_VERSION}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
