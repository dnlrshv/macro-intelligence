"""Read-only trading-bot quota snapshot reader, bucket reservations, and build-lane probes.

Enforces Q2c requirements from ``docs/05-news-dataset-and-grading.md``:
- Reads ``MI_QUOTA_STATUS_PATH`` read-only with no network access.
- Validates the snapshot JSON schema (per-provider ``pct_used``, ``resets_at``, ``as_of``,
  ``confidence``, and ``buckets``, distinguishing Google's ``Gemini Models`` and
  ``Claude and GPT models`` weekly buckets).
- Treats missing snapshots and snapshots older than 30 minutes as "no quota" (fail closed).
- Reserves configurable shares of each bucket for build lanes, briefs, and Q&A before
  annotation availability is calculated.
- Checks configurable build-lane lock-file and process probes before every annotation batch.
"""

from __future__ import annotations

import errno
import fnmatch
import json
import math
import os
import re
import stat
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any

from jsonschema import Draft202012Validator

from mi.llm.types import LLMError
from mi.llm.validate import check_schema

QUOTA_STATUS_ENV = "MI_QUOTA_STATUS_PATH"
BUILD_LANE_LOCKS_ENV = "MI_BUILD_LANE_LOCKS"
BUILD_LANE_PATTERNS_ENV = "MI_BUILD_LANE_PROCESS_PATTERNS"

MAX_SNAPSHOT_AGE = timedelta(minutes=30)
FUTURE_SKEW_TOLERANCE = timedelta(minutes=5)

GOOGLE_GEMINI_GROUP = "Gemini Models"
GOOGLE_CLAUDE_GPT_GROUP = "Claude and GPT models"
PRIMARY_WINDOW = "weekly"
BURST_WINDOW = "5h"

VALID_CONFIDENCES = frozenset({"live", "cached", "estimated", "stale", "unknown"})
UNUSABLE_CONFIDENCES = frozenset({"stale", "unknown"})

QUOTA_STATUS_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "mi.llm.quota_status/1",
    "type": "object",
    "minProperties": 1,
    "additionalProperties": {"$ref": "#/$defs/provider_status"},
    "$defs": {
        "bucket": {
            "type": "object",
            "properties": {
                "group": {"type": "string", "minLength": 1},
                "window": {"type": "string", "minLength": 1},
                "pct_used": {"type": "number", "minimum": 0, "maximum": 100},
                "resets_at": {"type": "string", "minLength": 1},
            },
            "required": ["group", "window", "pct_used", "resets_at"],
            "additionalProperties": False,
        },
        "credits": {
            "type": "object",
            "properties": {
                "balance": {"type": ["string", "number", "null"]},
                "hasCredits": {"type": ["boolean", "null"]},
                "has_credits": {"type": ["boolean", "null"]},
                "unlimited": {"type": ["boolean", "null"]},
            },
            "additionalProperties": False,
        },
        "provider_status": {
            "type": "object",
            "properties": {
                "confidence": {
                    "type": "string",
                    "enum": ["live", "cached", "estimated", "stale", "unknown"],
                },
                "as_of": {"type": "string", "minLength": 1},
                "pct_used": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
                "resets_at": {"type": ["string", "null"]},
                "expiry_dates": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
                "plan_type": {"type": ["string", "null"]},
                "calibration_age_days": {"type": ["number", "null"]},
                "window_days": {"type": ["number", "null"], "exclusiveMinimum": 0},
                "credits": {
                    "anyOf": [
                        {"$ref": "#/$defs/credits"},
                        {"type": "null"},
                    ]
                },
                "buckets": {
                    "type": "array",
                    "items": {"$ref": "#/$defs/bucket"},
                },
            },
            "required": ["confidence", "as_of", "pct_used", "resets_at"],
            "additionalProperties": False,
        },
    },
}

check_schema(QUOTA_STATUS_SCHEMA)
_SCHEMA_VALIDATOR = Draft202012Validator(QUOTA_STATUS_SCHEMA)


class QuotaSnapshotError(LLMError, ValueError):
    """The quota snapshot file is missing, unreadable, or violates the snapshot schema."""


@dataclass(frozen=True)
class QuotaBucket:
    """A single provider quota bucket (e.g., Google 'Gemini Models' or 'Claude and GPT models')."""

    group: str
    window: str
    pct_used: float
    resets_at: datetime


@dataclass(frozen=True)
class ProviderQuotaStatus:
    """Validated per-provider status record from ``quota_status.json``."""

    provider: str
    confidence: str
    as_of: datetime
    pct_used: float | None
    resets_at: datetime | None
    buckets: tuple[QuotaBucket, ...] = ()
    window_days: float | None = None
    plan_type: str | None = None
    calibration_age_days: float | None = None
    expiry_dates: tuple[str, ...] = ()
    credits: Mapping[str, Any] | None = None

    def find_bucket(self, group: str, window: str = PRIMARY_WINDOW) -> QuotaBucket | None:
        target_group = group.strip().casefold()
        target_window = window.strip().casefold()
        for bucket in self.buckets:
            if (
                bucket.group.strip().casefold() == target_group
                and bucket.window.strip().casefold() == target_window
            ):
                return bucket
        return None


@dataclass(frozen=True)
class QuotaPoolSpec:
    """Identifies the snapshot provider and bucket group that back a model seat."""

    pool_id: str
    snapshot_provider: str
    bucket_group: str | None = None
    window: str = PRIMARY_WINDOW

    @property
    def display_name(self) -> str:
        if self.bucket_group:
            return f"{self.bucket_group} {self.window}"
        return f"{self.snapshot_provider} {self.window}"


@dataclass(frozen=True)
class BucketReservation:
    """Configurable percentage shares of a bucket reserved before annotation runs."""

    builds_pct: float = 0.0
    briefs_pct: float = 0.0
    qa_pct: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ("builds_pct", "briefs_pct", "qa_pct"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int | float) or not math.isfinite(val):
                raise ValueError(f"{field_name} must be a finite number")
            if not 0.0 <= float(val) <= 100.0:
                raise ValueError(f"{field_name} must be between 0 and 100, got {val}")
            object.__setattr__(self, field_name, float(val))
        if self.total_pct > 100.0 + 1e-9:
            raise ValueError(
                f"bucket reservations exceed 100%: builds={self.builds_pct}, "
                f"briefs={self.briefs_pct}, qa={self.qa_pct}"
            )

    @property
    def total_pct(self) -> float:
        return round(self.builds_pct + self.briefs_pct + self.qa_pct, 6)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> BucketReservation:
        if not isinstance(raw, Mapping):
            raise ValueError(f"bucket reservation must be a mapping, got {type(raw).__name__}")
        allowed = {
            "builds_pct",
            "builds",
            "build_lanes_pct",
            "build_lanes",
            "briefs_pct",
            "briefs",
            "qa_pct",
            "qa",
        }
        unknown = set(raw.keys()) - allowed
        if unknown:
            raise ValueError(f"unknown bucket reservation keys: {sorted(unknown)}")
        builds = raw.get(
            "builds_pct",
            raw.get("builds", raw.get("build_lanes_pct", raw.get("build_lanes", 0.0))),
        )
        briefs = raw.get("briefs_pct", raw.get("briefs", 0.0))
        qa = raw.get("qa_pct", raw.get("qa", 0.0))
        return cls(builds_pct=builds, briefs_pct=briefs, qa_pct=qa)


DEFAULT_BUCKET_RESERVATIONS: Mapping[str, BucketReservation] = MappingProxyType(
    {
        # Build lanes, briefs, and Telegram Q&A share Gemini, Codex, Baba, and native Claude.
        "gemini": BucketReservation(builds_pct=20.0, briefs_pct=5.0, qa_pct=5.0),
        GOOGLE_GEMINI_GROUP: BucketReservation(builds_pct=20.0, briefs_pct=5.0, qa_pct=5.0),
        "google:Gemini Models": BucketReservation(builds_pct=20.0, briefs_pct=5.0, qa_pct=5.0),
        "codex": BucketReservation(builds_pct=20.0, briefs_pct=5.0, qa_pct=5.0),
        "baba": BucketReservation(builds_pct=10.0, briefs_pct=5.0, qa_pct=5.0),
        "qwen": BucketReservation(builds_pct=10.0, briefs_pct=5.0, qa_pct=5.0),
        "claude": BucketReservation(builds_pct=20.0, briefs_pct=5.0, qa_pct=5.0),
        # Antigravity's separate "Claude and GPT models" bucket is dedicated to annotation by
        # default, while remaining configurable via reservations in annotation_panel.yaml.
        "agy_claude_gpt": BucketReservation(builds_pct=0.0, briefs_pct=0.0, qa_pct=0.0),
        GOOGLE_CLAUDE_GPT_GROUP: BucketReservation(builds_pct=0.0, briefs_pct=0.0, qa_pct=0.0),
        "google:Claude and GPT models": BucketReservation(
            builds_pct=0.0, briefs_pct=0.0, qa_pct=0.0
        ),
        "default": BucketReservation(builds_pct=20.0, briefs_pct=5.0, qa_pct=5.0),
    }
)


_BUCKET_RESERVATION_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        GOOGLE_GEMINI_GROUP,
        f"google:{GOOGLE_GEMINI_GROUP}",
        "gemini",
        "agy_gemini",
        "google",
        "agy",
    ),
    (
        GOOGLE_CLAUDE_GPT_GROUP,
        f"google:{GOOGLE_CLAUDE_GPT_GROUP}",
        "agy_claude_gpt",
        "claude_and_gpt",
    ),
    ("baba", "qwen"),
)


def merge_bucket_reservations(
    overrides: Mapping[str, BucketReservation],
    defaults: Mapping[str, BucketReservation] = DEFAULT_BUCKET_RESERVATIONS,
) -> dict[str, BucketReservation]:
    """Merge explicit bucket reservation overrides onto defaults so explicit config wins.

    When any alias of a bucket group (e.g. ``Gemini Models`` or ``gemini``) is explicitly
    configured, all default aliases for that bucket group are updated to the winning
    explicit reservation so unconfigured default aliases cannot shadow the override.
    """
    merged: dict[str, BucketReservation] = dict(defaults)
    if not overrides:
        return merged

    for k, v in overrides.items():
        merged[str(k)] = v

    overrides_by_folded = {k.strip().casefold(): v for k, v in overrides.items()}
    for group in _BUCKET_RESERVATION_ALIAS_GROUPS:
        winning: BucketReservation | None = None
        for alias in group:
            folded = alias.strip().casefold()
            if folded in overrides_by_folded:
                winning = overrides_by_folded[folded]
                break
        if winning is not None:
            group_folded = {a.strip().casefold() for a in group}
            for existing_key in list(merged.keys()):
                if existing_key.strip().casefold() in group_folded:
                    merged[existing_key] = winning
            for alias in group:
                if alias in defaults:
                    merged[alias] = winning
    return merged


def lookup_bucket_reservation(
    pool: QuotaPoolSpec,
    reservations: Mapping[str, BucketReservation] | None = None,
) -> BucketReservation:
    """Resolve the ``BucketReservation`` for ``pool`` from custom or default mappings."""
    table = reservations if reservations is not None else DEFAULT_BUCKET_RESERVATIONS
    candidates: list[str] = []
    if pool.bucket_group:
        candidates.append(pool.bucket_group)
        candidates.append(f"{pool.snapshot_provider}:{pool.bucket_group}")
        if pool.pool_id not in candidates:
            candidates.append(pool.pool_id)
        if pool.bucket_group.strip().casefold() == GOOGLE_GEMINI_GROUP.casefold():
            for alias in ("gemini", "agy_gemini", "google", "agy"):
                if alias not in candidates:
                    candidates.append(alias)
        elif pool.bucket_group.strip().casefold() == GOOGLE_CLAUDE_GPT_GROUP.casefold():
            for alias in ("agy_claude_gpt", "claude_and_gpt"):
                if alias not in candidates:
                    candidates.append(alias)
    else:
        candidates.append(pool.pool_id)
        if pool.snapshot_provider not in candidates:
            candidates.append(pool.snapshot_provider)
    if pool.snapshot_provider in ("baba", "qwen"):
        for alias in ("baba", "qwen"):
            if alias not in candidates:
                candidates.append(alias)
    candidates.append("default")

    by_folded = {k.strip().casefold(): v for k, v in table.items()}
    defaults_by_folded = {k.strip().casefold(): v for k, v in DEFAULT_BUCKET_RESERVATIONS.items()}

    # If a caller supplied a copy of DEFAULT_BUCKET_RESERVATIONS with an override on a single
    # alias key, prefer any candidate key whose value differs from the built-in default before
    # falling back to unmodified default entries.
    if table is not DEFAULT_BUCKET_RESERVATIONS and set(DEFAULT_BUCKET_RESERVATIONS).issubset(
        table
    ):
        for key in candidates:
            if key == "default":
                continue
            val = table.get(key)
            if val is None:
                val = by_folded.get(key.strip().casefold())
            if val is not None and val != defaults_by_folded.get(key.strip().casefold()):
                return val

    for key in candidates:
        if key in table:
            return table[key]
        folded = key.strip().casefold()
        if folded in by_folded:
            return by_folded[folded]
    return DEFAULT_BUCKET_RESERVATIONS.get(pool.pool_id, DEFAULT_BUCKET_RESERVATIONS["default"])


@dataclass(frozen=True)
class BucketAvailability:
    """Calculated quota availability for a pool after freshness and bucket reservations."""

    pool: QuotaPoolSpec
    available: bool
    reason: str
    as_of: datetime | None = None
    pct_used: float | None = None
    unused_pct: float = 0.0
    builds_reserved_pct: float = 0.0
    briefs_reserved_pct: float = 0.0
    qa_reserved_pct: float = 0.0
    bucket_reserved_pct: float = 0.0
    seat_reserve_pct: float = 0.0
    total_reserved_pct: float = 0.0
    bucket_available_pct: float = 0.0
    available_pct: float = 0.0
    resets_at: datetime | None = None
    hours_until_reset: float | None = None
    burst_pct_used: float | None = None


def resolve_quota_pool(
    provider: str,
    model: str,
    bucket: str | None = None,
) -> QuotaPoolSpec:
    """Map an MI ``(provider, model)`` pair to its quota snapshot provider and bucket."""
    prov = provider.strip().lower()
    mod = model.strip().lower()
    explicit = bucket.strip() if bucket and bucket.strip() else None

    if prov in ("agy", "google"):
        if explicit is not None:
            folded = explicit.casefold()
            if folded in {
                GOOGLE_CLAUDE_GPT_GROUP.casefold(),
                "agy_claude_gpt",
                "google:claude and gpt models",
                "claude_and_gpt",
            }:
                return QuotaPoolSpec(
                    pool_id="agy_claude_gpt",
                    snapshot_provider="google",
                    bucket_group=GOOGLE_CLAUDE_GPT_GROUP,
                    window=PRIMARY_WINDOW,
                )
            if folded in {
                GOOGLE_GEMINI_GROUP.casefold(),
                "gemini",
                "agy_gemini",
                "google:gemini models",
                "google",
                "agy",
            }:
                return QuotaPoolSpec(
                    pool_id="gemini",
                    snapshot_provider="google",
                    bucket_group=GOOGLE_GEMINI_GROUP,
                    window=PRIMARY_WINDOW,
                )
            return QuotaPoolSpec(
                pool_id=f"google:{explicit}",
                snapshot_provider="google",
                bucket_group=explicit,
                window=PRIMARY_WINDOW,
            )
        if mod.startswith(("claude-", "gpt-")):
            return QuotaPoolSpec(
                pool_id="agy_claude_gpt",
                snapshot_provider="google",
                bucket_group=GOOGLE_CLAUDE_GPT_GROUP,
                window=PRIMARY_WINDOW,
            )
        if mod.startswith("gemini-"):
            return QuotaPoolSpec(
                pool_id="gemini",
                snapshot_provider="google",
                bucket_group=GOOGLE_GEMINI_GROUP,
                window=PRIMARY_WINDOW,
            )
        return QuotaPoolSpec(
            pool_id=f"agy:{mod}",
            snapshot_provider="google",
            bucket_group=f"unmapped:{mod}",
            window=PRIMARY_WINDOW,
        )

    if prov == "codex":
        return QuotaPoolSpec(
            pool_id="codex",
            snapshot_provider="codex",
            bucket_group=explicit,
            window=PRIMARY_WINDOW,
        )
    if prov in ("baba", "qwen"):
        return QuotaPoolSpec(
            pool_id="baba",
            snapshot_provider="baba",
            bucket_group=explicit,
            window=PRIMARY_WINDOW,
        )
    if prov == "claude":
        return QuotaPoolSpec(
            pool_id="claude",
            snapshot_provider="claude",
            bucket_group=explicit,
            window=PRIMARY_WINDOW,
        )
    return QuotaPoolSpec(
        pool_id=prov,
        snapshot_provider=prov,
        bucket_group=explicit,
        window=PRIMARY_WINDOW,
    )


def _parse_iso_utc(raw: Any, field_name: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise QuotaSnapshotError(f"{field_name}: expected ISO-8601 timestamp string, got {raw!r}")
    try:
        text = raw.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise QuotaSnapshotError(f"{field_name}: invalid ISO-8601 timestamp {raw!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise QuotaSnapshotError(f"{field_name}: timestamp {raw!r} must include a timezone offset")
    return parsed.astimezone(UTC)


def _strict_float(raw: Any, field_name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw):
        raise QuotaSnapshotError(f"{field_name}: expected finite number, got {raw!r}")
    return float(raw)


def _check_utf8(value: Any, where: str) -> None:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise QuotaSnapshotError(f"{where}: invalid UTF-8 string") from exc
    elif isinstance(value, Mapping):
        for k, v in value.items():
            _check_utf8(k, where)
            _check_utf8(v, f"{where}.{k}")
    elif isinstance(value, list | tuple):
        for i, v in enumerate(value):
            _check_utf8(v, f"{where}[{i}]")


def _normalize_raw_snapshot(data: Any) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise QuotaSnapshotError("quota snapshot root must be a JSON object")
    _check_utf8(data, "root")
    top_as_of = data.get("as_of") if isinstance(data.get("as_of"), str) else None
    if (
        "providers" in data
        and isinstance(data["providers"], Mapping)
        and set(data.keys()) <= {"as_of", "providers"}
    ):
        source_map = data["providers"]
    else:
        source_map = {k: v for k, v in data.items() if k != "as_of" or isinstance(v, Mapping)}

    if not source_map:
        raise QuotaSnapshotError("quota snapshot has no provider entries")

    normalized: dict[str, Any] = {}
    for provider, entry in source_map.items():
        if not isinstance(provider, str) or not provider.strip():
            raise QuotaSnapshotError(f"invalid provider key {provider!r}")
        if not isinstance(entry, Mapping):
            raise QuotaSnapshotError(f"provider {provider!r}: entry must be an object")
        copy = dict(entry)
        if "as_of" not in copy and top_as_of is not None:
            copy["as_of"] = top_as_of
        if "confidence" not in copy:
            copy["confidence"] = (
                "live"
                if copy.get("pct_used") is not None and copy.get("resets_at") is not None
                else "unknown"
            )
        normalized[provider] = copy
    return normalized


def validate_quota_snapshot(data: Any) -> dict[str, ProviderQuotaStatus]:
    """Validate raw decoded JSON against ``QUOTA_STATUS_SCHEMA`` and semantic invariants."""
    normalized = _normalize_raw_snapshot(data)
    errors = sorted(_SCHEMA_VALIDATOR.iter_errors(normalized), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "<root>"
        raise QuotaSnapshotError(f"schema validation failed at {loc}: {first.message}")

    providers: dict[str, ProviderQuotaStatus] = {}
    for name, entry in normalized.items():
        as_of = _parse_iso_utc(entry["as_of"], f"{name}.as_of")
        confidence = str(entry["confidence"])
        pct_raw = entry["pct_used"]
        pct_used = _strict_float(pct_raw, f"{name}.pct_used") if pct_raw is not None else None
        resets_raw = entry["resets_at"]
        resets_at = (
            _parse_iso_utc(resets_raw, f"{name}.resets_at") if resets_raw is not None else None
        )
        expiry_dates: list[str] = []
        for idx, exp in enumerate(entry.get("expiry_dates") or ()):
            _parse_iso_utc(exp, f"{name}.expiry_dates[{idx}]")
            expiry_dates.append(str(exp))

        window_days_raw = entry.get("window_days")
        window_days = (
            _strict_float(window_days_raw, f"{name}.window_days")
            if window_days_raw is not None
            else None
        )
        cal_age_raw = entry.get("calibration_age_days")
        cal_age = (
            _strict_float(cal_age_raw, f"{name}.calibration_age_days")
            if cal_age_raw is not None
            else None
        )

        credits_raw = entry.get("credits")
        credits: Mapping[str, Any] | None = None
        if isinstance(credits_raw, Mapping):
            bal = credits_raw.get("balance")
            if bal is not None and not isinstance(bal, str):
                _strict_float(bal, f"{name}.credits.balance")
            credits = MappingProxyType(dict(credits_raw))

        buckets: list[QuotaBucket] = []
        seen_buckets: set[tuple[str, str]] = set()
        for idx, b_raw in enumerate(entry.get("buckets") or ()):
            group = str(b_raw["group"]).strip()
            window = str(b_raw["window"]).strip()
            if not group or not window:
                raise QuotaSnapshotError(
                    f"{name}.buckets[{idx}]: group and window must be non-empty"
                )
            key = (group.casefold(), window.casefold())
            if key in seen_buckets:
                raise QuotaSnapshotError(
                    f"{name}.buckets[{idx}]: duplicate bucket ({group!r}, {window!r})"
                )
            seen_buckets.add(key)
            b_pct = _strict_float(b_raw["pct_used"], f"{name}.buckets[{idx}].pct_used")
            b_reset = _parse_iso_utc(b_raw["resets_at"], f"{name}.buckets[{idx}].resets_at")
            buckets.append(
                QuotaBucket(group=group, window=window, pct_used=b_pct, resets_at=b_reset)
            )

        providers[name] = ProviderQuotaStatus(
            provider=name,
            confidence=confidence,
            as_of=as_of,
            pct_used=pct_used,
            resets_at=resets_at,
            buckets=tuple(buckets),
            window_days=window_days,
            plan_type=entry.get("plan_type"),
            calibration_age_days=cal_age,
            expiry_dates=tuple(expiry_dates),
            credits=credits,
        )
    return providers


@dataclass(frozen=True)
class QuotaSnapshot:
    """Immutable, validated view of the trading-bot quota snapshot."""

    providers: Mapping[str, ProviderQuotaStatus] = field(default_factory=dict)
    source_path: Path | None = None
    valid: bool = True
    error: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "providers", MappingProxyType(dict(self.providers)))

    def resolve_pool_status(
        self, pool: QuotaPoolSpec
    ) -> tuple[ProviderQuotaStatus | None, QuotaBucket | ProviderQuotaStatus | None]:
        """Resolve the provider and quota window identically for gating and accounting.

        Only Gemini may use top-level Google fields, and only without any buckets.
        A missing window must not borrow another bucket's reset for imported usage.
        """
        status = self._lookup_provider(pool.snapshot_provider) if self.valid else None
        if status is None or pool.bucket_group is None:
            return status, status
        bucket = status.find_bucket(pool.bucket_group, pool.window)
        if bucket is not None:
            return status, bucket
        if (
            not status.buckets
            and pool.bucket_group.strip().casefold() == GOOGLE_GEMINI_GROUP.casefold()
        ):
            return status, status
        return status, None

    def evaluate_pool(
        self,
        pool: QuotaPoolSpec,
        *,
        now: datetime | None = None,
        max_age: timedelta = MAX_SNAPSHOT_AGE,
        reservation: BucketReservation | None = None,
        seat_reserve_pct: float = 0.0,
    ) -> BucketAvailability:
        """Compute quota availability for ``pool``, failing closed on any missing/stale state."""
        moment = (now or datetime.now(UTC)).astimezone(UTC)
        res = reservation if reservation is not None else lookup_bucket_reservation(pool)
        seat_res = max(0.0, float(seat_reserve_pct))
        total_res = round(min(100.0, res.total_pct + seat_res), 6)

        def fail(
            reason: str,
            *,
            as_of: datetime | None = None,
            pct_used: float | None = None,
            unused_pct: float = 0.0,
            bucket_avail: float = 0.0,
            resets_at: datetime | None = None,
            hours_left: float | None = None,
            burst_pct: float | None = None,
        ) -> BucketAvailability:
            return BucketAvailability(
                pool=pool,
                available=False,
                reason=reason,
                as_of=as_of,
                pct_used=pct_used,
                unused_pct=unused_pct,
                builds_reserved_pct=res.builds_pct,
                briefs_reserved_pct=res.briefs_pct,
                qa_reserved_pct=res.qa_pct,
                bucket_reserved_pct=res.total_pct,
                seat_reserve_pct=seat_res,
                total_reserved_pct=total_res,
                bucket_available_pct=bucket_avail,
                available_pct=0.0,
                resets_at=resets_at,
                hours_until_reset=hours_left,
                burst_pct_used=burst_pct,
            )

        if not self.valid or not self.providers:
            return fail(self.error or "missing_snapshot")

        status, window_status = self.resolve_pool_status(pool)
        if status is None:
            return fail("missing_provider")

        if status.confidence in UNUSABLE_CONFIDENCES:
            return fail(f"confidence_{status.confidence}", as_of=status.as_of)

        effective_max_age_seconds = min(
            max_age.total_seconds(),
            MAX_SNAPSHOT_AGE.total_seconds(),
        )
        if effective_max_age_seconds <= 0.0:
            return fail("stale_snapshot", as_of=status.as_of)

        age_seconds = (moment - status.as_of).total_seconds()
        if age_seconds > effective_max_age_seconds:
            return fail("stale_snapshot", as_of=status.as_of)
        if age_seconds < -FUTURE_SKEW_TOLERANCE.total_seconds():
            return fail("future_snapshot", as_of=status.as_of)

        burst_pct_used: float | None = None
        if pool.bucket_group is not None:
            burst_bucket = status.find_bucket(pool.bucket_group, BURST_WINDOW)
            if burst_bucket is not None:
                burst_pct_used = burst_bucket.pct_used
        if window_status is None:
            return fail("missing_bucket", as_of=status.as_of)
        pct_used = window_status.pct_used
        resets_at = window_status.resets_at

        if pct_used is None or resets_at is None:
            return fail("missing_quota_fields", as_of=status.as_of)

        hours_left = (resets_at - moment).total_seconds() / 3600.0
        if hours_left <= 0.0:
            return fail(
                "expired_reset_window",
                as_of=status.as_of,
                pct_used=pct_used,
                resets_at=resets_at,
                hours_left=hours_left,
                burst_pct=burst_pct_used,
            )

        unused_pct = round(max(0.0, 100.0 - pct_used), 6)
        bucket_available_pct = round(max(0.0, unused_pct - res.total_pct), 6)
        available_pct = round(max(0.0, bucket_available_pct - seat_res), 6)

        if pool.bucket_group is not None:
            burst_bucket = status.find_bucket(pool.bucket_group, BURST_WINDOW)
            if burst_bucket is not None and (
                burst_bucket.resets_at <= moment
                or burst_bucket.pct_used >= 100.0
                or (100.0 - burst_bucket.pct_used) <= total_res
            ):
                return fail(
                    "burst_window_exhausted",
                    as_of=status.as_of,
                    pct_used=pct_used,
                    unused_pct=unused_pct,
                    bucket_avail=bucket_available_pct,
                    resets_at=resets_at,
                    hours_left=hours_left,
                    burst_pct=burst_bucket.pct_used,
                )

        if unused_pct <= 0.0:
            return fail(
                "quota_exhausted",
                as_of=status.as_of,
                pct_used=pct_used,
                unused_pct=0.0,
                bucket_avail=0.0,
                resets_at=resets_at,
                hours_left=hours_left,
                burst_pct=burst_pct_used,
            )

        if available_pct <= 0.0:
            return fail(
                "quota_reserved",
                as_of=status.as_of,
                pct_used=pct_used,
                unused_pct=unused_pct,
                bucket_avail=bucket_available_pct,
                resets_at=resets_at,
                hours_left=hours_left,
                burst_pct=burst_pct_used,
            )

        return BucketAvailability(
            pool=pool,
            available=True,
            reason="ok",
            as_of=status.as_of,
            pct_used=pct_used,
            unused_pct=unused_pct,
            builds_reserved_pct=res.builds_pct,
            briefs_reserved_pct=res.briefs_pct,
            qa_reserved_pct=res.qa_pct,
            bucket_reserved_pct=res.total_pct,
            seat_reserve_pct=seat_res,
            total_reserved_pct=total_res,
            bucket_available_pct=bucket_available_pct,
            available_pct=available_pct,
            resets_at=resets_at,
            hours_until_reset=round(hours_left, 6),
            burst_pct_used=burst_pct_used,
        )

    def _lookup_provider(self, provider: str) -> ProviderQuotaStatus | None:
        aliases = {"baba": "qwen", "google": "agy"}
        candidates = (provider, aliases.get(provider.casefold(), provider))
        for candidate in candidates:
            if candidate in self.providers:
                return self.providers[candidate]
        for candidate in candidates:
            for key, status in self.providers.items():
                if key.casefold() == candidate.casefold():
                    return status
        return None


def parse_quota_snapshot(
    raw_text: str | bytes,
    *,
    source_path: Path | None = None,
) -> QuotaSnapshot:
    """Parse and validate a JSON string/bytes into a :class:`QuotaSnapshot`."""
    if isinstance(raw_text, bytes):
        try:
            text = raw_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise QuotaSnapshotError("quota snapshot is not valid UTF-8") from exc
    else:
        text = raw_text
    try:
        data = json.loads(
            text,
            parse_constant=lambda c: (_ for _ in ()).throw(
                QuotaSnapshotError(f"non-finite JSON constant {c!r} is not allowed")
            ),
        )
    except json.JSONDecodeError as exc:
        raise QuotaSnapshotError(f"invalid JSON in quota snapshot: {exc}") from exc
    providers = validate_quota_snapshot(data)
    return QuotaSnapshot(providers=providers, source_path=source_path, valid=True, error=None)


def _read_regular_file_readonly(path: Path) -> bytes:
    """Read a regular file without blocking on FIFOs or writing anything."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise QuotaSnapshotError(f"{path} is not a regular file")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read(4 * 1024 * 1024)
    finally:
        if fd >= 0:
            os.close(fd)


def resolve_quota_status_path(path: str | Path | None = None) -> Path | None:
    """Return the configured ``MI_QUOTA_STATUS_PATH`` or explicit override, or ``None``."""
    if path is not None:
        text = str(path).strip()
        return Path(text) if text else None
    env_val = os.environ.get(QUOTA_STATUS_ENV, "").strip()
    if env_val:
        return Path(env_val)
    from mi.core.settings import Settings

    configured = getattr(Settings(), "quota_status_path", None)
    if configured is not None and str(configured).strip():
        return Path(configured)
    return None


def read_quota_snapshot(path: str | Path | None = None) -> QuotaSnapshot:
    """Read and validate the trading-bot quota snapshot; fail closed on any error."""
    resolved = resolve_quota_status_path(path)
    if resolved is None:
        return QuotaSnapshot(providers={}, source_path=None, valid=False, error="missing_snapshot")
    try:
        raw = _read_regular_file_readonly(resolved)
    except FileNotFoundError:
        return QuotaSnapshot(
            providers={}, source_path=resolved, valid=False, error="missing_snapshot"
        )
    except (OSError, QuotaSnapshotError):
        return QuotaSnapshot(
            providers={}, source_path=resolved, valid=False, error="invalid_snapshot"
        )
    try:
        return parse_quota_snapshot(raw, source_path=resolved)
    except QuotaSnapshotError:
        return QuotaSnapshot(
            providers={}, source_path=resolved, valid=False, error="invalid_snapshot"
        )


# --- Build-lane activity lock & process probes --------------------------------------------

# Anchor defaults at the executable (optionally launched by a shell or Node). This
# permits matching options after multiline prompts without treating prompt text as
# another provider's process. ps is a flattened command line, not lossless argv.
_BUILD_COMMAND_PREFIX = r"^(?:(?:\S*/)?(?:bash|sh|zsh|dash|ksh|node|nodejs)\s+)?(?:\S*/)?"
_AGY_PROCESS_PATTERNS = (
    _BUILD_COMMAND_PREFIX + r"seat\.sh\s+gemini-",
    _BUILD_COMMAND_PREFIX + r"agy\s[\s\S]*?--model(?:\s+|=)\S+",
)
_BABA_PROCESS_PATTERNS = (
    _BUILD_COMMAND_PREFIX + r"seat\.sh\s+qwen(?:[\d.-][\w.-]*)?(?:\s|$)",
    _BUILD_COMMAND_PREFIX + r"baba\.sh\b",
    _BUILD_COMMAND_PREFIX + r"qwen(?=\s)[\s\S]*?(?:\s-p\b|--prompt\b)",
    _BUILD_COMMAND_PREFIX + r"codex\s+exec\b[\s\S]*?model_provider\s*=\s*['\"]?baba\b",
)

DEFAULT_BUILD_LANE_PROCESS_PATTERNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "agy": _AGY_PROCESS_PATTERNS,
        "google": _AGY_PROCESS_PATTERNS,
        "codex": (
            _BUILD_COMMAND_PREFIX + r"seat\.sh\s+gpt-",
            _BUILD_COMMAND_PREFIX + r"codex\s+exec\b",
        ),
        "claude": (
            _BUILD_COMMAND_PREFIX + r"seat\.sh\s+claude-",
            _BUILD_COMMAND_PREFIX + r"claude(?=\s)[\s\S]*?(?:\s-p\b|--print\b)",
        ),
        "baba": _BABA_PROCESS_PATTERNS,
        "qwen": _BABA_PROCESS_PATTERNS,
    }
)


@dataclass(frozen=True)
class BuildLaneConfig:
    """Configurable lock-file and process probes for detecting active build lanes."""

    lock_paths: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    process_patterns: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    use_default_process_patterns: bool | None = None

    def __post_init__(self) -> None:
        norm_locks: dict[str, tuple[str, ...]] = {}
        for k, v in (self.lock_paths or {}).items():
            values = (v,) if isinstance(v, str) else v
            items = tuple(str(x) for x in values if str(x).strip())
            norm_locks[str(k).strip().lower()] = items
        norm_procs: dict[str, tuple[str, ...]] = {}
        for k, v in (self.process_patterns or {}).items():
            values = (v,) if isinstance(v, str) else v
            items = tuple(str(x) for x in values if str(x).strip())
            for pattern in items:
                re.compile(pattern)  # validate regex syntax eagerly
            norm_procs[str(k).strip().lower()] = items
        object.__setattr__(self, "lock_paths", MappingProxyType(norm_locks))
        object.__setattr__(self, "process_patterns", MappingProxyType(norm_procs))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> BuildLaneConfig:
        if not raw:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError("build_lanes config must be a mapping")
        allowed = {
            "lock_paths",
            "locks",
            "process_patterns",
            "processes",
            "use_default_process_patterns",
        }
        unknown = set(raw.keys()) - allowed
        if unknown:
            raise ValueError(f"unknown build_lanes config keys: {sorted(unknown)}")

        def _parse_group_map(val: Any, label: str) -> dict[str, tuple[str, ...]]:
            if val is None:
                return {}
            if isinstance(val, list | tuple):
                return {"*": tuple(str(x) for x in val if str(x).strip())}
            if isinstance(val, str):
                return {"*": (val,)} if val.strip() else {}
            if isinstance(val, Mapping):
                out: dict[str, tuple[str, ...]] = {}
                for k, v in val.items():
                    if isinstance(v, str):
                        out[str(k)] = (v,) if v.strip() else ()
                    elif isinstance(v, list | tuple):
                        out[str(k)] = tuple(str(x) for x in v if str(x).strip())
                    else:
                        raise ValueError(f"{label}.{k} must be a string or list of strings")
                return out
            raise ValueError(f"{label} must be a list or mapping")

        locks = _parse_group_map(raw.get("lock_paths", raw.get("locks")), "build_lanes.lock_paths")
        procs = _parse_group_map(
            raw.get("process_patterns", raw.get("processes")),
            "build_lanes.process_patterns",
        )
        use_defaults = raw.get("use_default_process_patterns")
        if use_defaults is not None and not isinstance(use_defaults, bool):
            raise ValueError("build_lanes.use_default_process_patterns must be a boolean")
        return cls(
            lock_paths=locks,
            process_patterns=procs,
            use_default_process_patterns=use_defaults,
        )


@dataclass(frozen=True)
class BuildLaneStatus:
    """Result of probing whether a build lane is currently using a provider."""

    active: bool
    provider: str
    reason: str
    matched_locks: tuple[str, ...] = ()
    matched_processes: tuple[str, ...] = ()


def _provider_probe_keys(provider: str, model: str | None = None) -> tuple[str, ...]:
    p = provider.strip().lower()
    keys: list[str] = ["*", "all", "global", p]
    if p in ("agy", "google"):
        for alias in ("agy", "google", "gemini"):
            if alias not in keys:
                keys.append(alias)
        if model:
            pool = resolve_quota_pool(provider, model)
            if pool.pool_id not in keys:
                keys.append(pool.pool_id.lower())
            if pool.bucket_group and pool.bucket_group.lower() not in keys:
                keys.append(pool.bucket_group.lower())
    elif p in ("baba", "qwen"):
        for alias in ("baba", "qwen"):
            if alias not in keys:
                keys.append(alias)
    return tuple(keys)


def _env_keyed_items(env_name: str, *, known_keys: set[str]) -> dict[str, list[str]]:
    """Parse explicit JSON probes or legacy locks/single regex without losing regex syntax.

    JSON lists contain global literal probes; maps contain provider-keyed probe lists.
    Legacy lock lists accept pathsep, comma and semicolon. Legacy regexes are single
    probes: ambiguous top-level list separators require JSON instead of guessing.
    """
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return {}
    is_process = env_name == BUILD_LANE_PATTERNS_ENV
    out: dict[str, list[str]] = {}

    def add(key: str, value: Any) -> None:
        key = key.strip().lower()
        if key not in known_keys or not isinstance(value, str) or not value.strip():
            raise ValueError("invalid build-lane probe selector or value")
        if is_process:
            re.compile(value)
        out.setdefault(key, []).append(value.strip())

    # A leading [ can also be a regex character class. Only treat it as JSON when
    # followed by a JSON string/list terminator; malformed JSON still fails closed.
    if raw.startswith("{") or re.match(r'^\[\s*(?:"|\])', raw):
        parsed = json.loads(raw)
        groups = {"*": parsed} if isinstance(parsed, list) else parsed
        if not isinstance(groups, dict) or not groups:
            raise ValueError("build-lane JSON must be a nonempty list or map")
        for key, values in groups.items():
            if not isinstance(values, list) or not values:
                raise ValueError("build-lane JSON values must be nonempty lists")
            for value in values:
                add(key, value)
        return out

    tokens = [raw] if is_process else re.split(f"[{re.escape(os.pathsep)},;]", raw)
    for token in tokens:
        item = token.strip()
        if not item:
            raise ValueError("empty build-lane probe")
        key = "*"
        # A command option (--model=...) or a path (/tmp/name=value) is literal.
        selector, sep, value = item.partition("=")
        if sep and re.fullmatch(r"[\w*][\w .:-]*", selector):
            key, item = selector.strip().lower(), value.strip()
        if is_process:
            _validate_single_env_regex(item)
        add(key, item)
    return out


def _validate_single_env_regex(pattern: str) -> None:
    """Reject ambiguous legacy lists while preserving groups, classes and {m,n}."""
    escaped = False
    in_class = False
    depth = 0
    in_quantifier = False
    for char in pattern:
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif in_class:
            if char == "]":
                in_class = False
        elif char == "[":
            in_class = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "{":
            in_quantifier = True
        elif char == "}":
            in_quantifier = False
        elif not depth and not in_quantifier and char in {os.pathsep, ",", ";"}:
            raise ValueError("ambiguous build-lane regex list; use a JSON list or map")


def _default_ps_lines() -> list[str]:
    proc = subprocess.run(
        ["ps", "-Ao", "pid=,command="],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ps exited with code {proc.returncode}")
    # Preserve literal newlines inside arguments; only a new PID begins a record.
    return re.split(r"\n(?=[ \t]*\d+[ \t])", proc.stdout.strip())


def _has_glob_magic(part: str) -> bool:
    return any(ch in part for ch in ("*", "?", "["))


def _glob_part_matches(name: str, pattern: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        return False
    return fnmatch.fnmatchcase(name, pattern)


def _ensure_dir_searchable(dir_path: Path) -> None:
    st = os.stat(dir_path)
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(errno.ENOTDIR, "not a directory", str(dir_path))
    if st.st_uid == os.geteuid() and (st.st_mode & 0o100) == 0:
        raise PermissionError(errno.EACCES, "permission denied", str(dir_path))


def _ensure_dir_readable_and_searchable(dir_path: Path) -> None:
    st = os.stat(dir_path)
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(errno.ENOTDIR, "not a directory", str(dir_path))
    if st.st_uid == os.geteuid() and (st.st_mode & 0o500) != 0o500:
        raise PermissionError(errno.EACCES, "permission denied", str(dir_path))
    os.lstat(os.path.join(str(dir_path), "."))


def _expand_lock_glob(lock_spec: str) -> list[str]:
    """Expand a glob lock specification without suppressing directory permission errors.

    Unlike :func:`glob.glob`, which catches :class:`OSError` internally and silently returns
    ``[]`` when a directory is unreadable (``mode 000``), this traversal allows ``ENOENT`` only
    when an accessible parent directory simply does not contain a literal path segment, and
    raises :class:`OSError` on any permission, loop, or non-directory error so callers fail
    closed.
    """
    path_obj = Path(lock_spec)
    if path_obj.is_absolute():
        base = Path(path_obj.anchor)
        parts = list(path_obj.parts[1:])
    else:
        base = Path(".")
        parts = list(path_obj.parts)
    if not parts:
        return []

    matches: list[str] = []

    def _walk(current: Path, idx: int) -> None:
        if idx >= len(parts):
            matches.append(str(current))
            return
        part = parts[idx]
        is_last = idx == len(parts) - 1

        if not _has_glob_magic(part):
            _ensure_dir_searchable(current)
            nxt = current / part if str(current) != "." else Path(part)
            try:
                os.lstat(nxt)
            except FileNotFoundError:
                return
            except OSError as exc:
                if exc.errno == errno.ENOENT:
                    return
                raise
            if is_last:
                matches.append(str(nxt))
                return
            _ensure_dir_searchable(nxt)
            _walk(nxt, idx + 1)
            return

        _ensure_dir_readable_and_searchable(current)
        with os.scandir(current) as it:
            entries = sorted(it, key=lambda e: e.name)

        if part == "**":
            if not is_last:
                _walk(current, idx + 1)
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                child = current / entry.name if str(current) != "." else Path(entry.name)
                st_child = os.lstat(child)
                if is_last:
                    matches.append(str(child))
                if stat.S_ISDIR(st_child.st_mode):
                    _walk(child, idx)
            return

        for entry in entries:
            if not _glob_part_matches(entry.name, part):
                continue
            child = current / entry.name if str(current) != "." else Path(entry.name)
            if is_last:
                os.lstat(child)
                matches.append(str(child))
            else:
                st_child = os.stat(child)
                if stat.S_ISDIR(st_child.st_mode):
                    _walk(child, idx + 1)

    _walk(base, 0)
    return sorted(dict.fromkeys(matches))


def probe_build_lane(
    provider: str,
    *,
    model: str | None = None,
    config: BuildLaneConfig | None = None,
    ps_fn: Callable[[], Sequence[str]] | None = None,
) -> BuildLaneStatus:
    """Check build-lane probes before a batch; fail closed without an applicable detector."""
    cfg = config or BuildLaneConfig()
    keys = _provider_probe_keys(provider, model)
    from mi.llm.providers import REGISTRY

    known_keys = {
        *REGISTRY,
        *DEFAULT_BUILD_LANE_PROCESS_PATTERNS,
        *keys,
        *cfg.lock_paths,
        *cfg.process_patterns,
        "gemini",
        "agy_claude_gpt",
        "gemini models",
        "claude and gpt models",
        "google:gemini models",
        "google:claude and gpt models",
        "local",
    }
    try:
        env_locks = _env_keyed_items(BUILD_LANE_LOCKS_ENV, known_keys=known_keys)
        env_procs = _env_keyed_items(BUILD_LANE_PATTERNS_ENV, known_keys=known_keys)
    except (ValueError, re.error):
        return BuildLaneStatus(active=True, provider=provider, reason="probe_config_error")

    # 1. Lock-file / directory / glob probes
    lock_candidates: list[str] = []
    for k in keys:
        lock_candidates.extend(cfg.lock_paths.get(k, ()))
    for k in keys:
        lock_candidates.extend(env_locks.get(k, ()))

    matched_locks: list[str] = []
    for lock_spec in dict.fromkeys(lock_candidates):
        if _has_glob_magic(lock_spec):
            try:
                expanded = _expand_lock_glob(lock_spec)
            except OSError:
                return BuildLaneStatus(
                    active=True,
                    provider=provider,
                    reason="lock_probe_error",
                    matched_locks=(lock_spec,),
                )
            matched_locks.extend(expanded)
            continue
        try:
            parent = Path(lock_spec).parent
            if str(parent):
                _ensure_dir_searchable(parent)
            os.lstat(lock_spec)
            matched_locks.append(lock_spec)
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                continue
            return BuildLaneStatus(
                active=True,
                provider=provider,
                reason="lock_probe_error",
                matched_locks=(lock_spec,),
            )

    if matched_locks:
        return BuildLaneStatus(
            active=True,
            provider=provider,
            reason="build_lane_lock",
            matched_locks=tuple(matched_locks),
        )

    # 2. Process command-line probes
    proc_patterns: list[str] = []
    for k in keys:
        proc_patterns.extend(cfg.process_patterns.get(k, ()))
    for k in keys:
        proc_patterns.extend(env_procs.get(k, ()))

    default_patterns: list[str] = []
    if cfg.use_default_process_patterns is True or (
        cfg.use_default_process_patterns is None and not proc_patterns
    ):
        for k in keys:
            default_patterns.extend(DEFAULT_BUILD_LANE_PROCESS_PATTERNS.get(k, ()))

    if not proc_patterns and not default_patterns:
        # An absent configured lock is an idle detector; an absent detector is invalid.
        # Resolve provider/model aliases and environment probes before rejecting so probes
        # for another lane cannot accidentally disable enforcement for this one.
        if not lock_candidates:
            return BuildLaneStatus(
                active=True, provider=provider, reason="missing_build_lane_detection"
            )
        return BuildLaneStatus(active=False, provider=provider, reason="ok")

    try:
        compiled = [re.compile(pat, re.IGNORECASE) for pat in dict.fromkeys(proc_patterns)]
        compiled_defaults = [
            re.compile(pat, re.IGNORECASE) for pat in dict.fromkeys(default_patterns)
        ]
    except re.error:
        return BuildLaneStatus(active=True, provider=provider, reason="process_probe_error")

    try:
        lines = list(ps_fn() if ps_fn is not None else _default_ps_lines())
    except Exception:
        return BuildLaneStatus(active=True, provider=provider, reason="process_probe_error")

    own_pid = os.getpid()
    matched_procs: list[str] = []
    for raw_line in lines:
        stripped = str(raw_line).strip()
        if not stripped:
            continue
        parts = stripped.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            if int(parts[0]) == own_pid:
                continue
            cmd = parts[1]
        else:
            cmd = stripped
        # Custom regexes retain their first-line scope. Anchored defaults inspect the
        # whole invocation so options following a multiline prompt remain visible.
        first_line = cmd.split("\n", 1)[0].split("\\012", 1)[0]
        if any(rx.search(first_line) for rx in compiled) or any(
            rx.search(cmd) for rx in compiled_defaults
        ):
            matched_procs.append(first_line[:200])

    if matched_procs:
        return BuildLaneStatus(
            active=True,
            provider=provider,
            reason="build_lane_process",
            matched_processes=tuple(matched_procs),
        )

    return BuildLaneStatus(active=False, provider=provider, reason="ok")
