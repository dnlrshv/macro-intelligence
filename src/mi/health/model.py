"""Health report types. ``to_dict`` is the stable JSON shape (``schema_version`` 1)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mi.collectors.web_backlog import WebCollection
    from mi.health.alerts import AlertResult

SCHEMA_VERSION = 1


def _iso(value: datetime | None) -> str | None:
    return value.astimezone(UTC).isoformat() if value is not None else None


@dataclass(frozen=True)
class StageHealth:
    """One pipeline stage: eligible items, how many are fully processed, and the content age
    of the oldest eligible item that is not (``None`` when there is no such item)."""

    stage: str
    description: str
    eligible: int
    processed: int
    oldest_unprocessed_at: datetime | None
    oldest_unprocessed_age_seconds: float | None

    @property
    def unprocessed(self) -> int:
        return self.eligible - self.processed

    @property
    def processed_ratio(self) -> float | None:
        return self.processed / self.eligible if self.eligible else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "description": self.description,
            "eligible": self.eligible,
            "processed": self.processed,
            "unprocessed": self.unprocessed,
            "processed_ratio": self.processed_ratio,
            "oldest_unprocessed_at": _iso(self.oldest_unprocessed_at),
            "oldest_unprocessed_age_seconds": self.oldest_unprocessed_age_seconds,
        }


@dataclass(frozen=True)
class SourceHealth:
    """A source's most recent successful collection and its yield.

    ``last_success_documents`` is the ``documents_new`` count the collection job reported
    (``None`` if it reported none). ``documents_window`` counts the source's documents first
    seen within the last ``window_days`` days.
    """

    source_id: uuid.UUID
    slug: str
    name: str
    enabled: bool
    last_success_at: datetime | None
    last_success_documents: int | None
    documents_total: int
    documents_window: int
    window_days: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": str(self.source_id),
            "slug": self.slug,
            "name": self.name,
            "enabled": self.enabled,
            "last_success_at": _iso(self.last_success_at),
            "last_success_documents": self.last_success_documents,
            "documents_total": self.documents_total,
            "documents_window": self.documents_window,
            "window_days": self.window_days,
        }


@dataclass(frozen=True)
class CollectionActivity:
    """Whether collection keeps finishing: the latest finished collect job against the most
    recent night window that has already ended (``window_start``/``window_end``).

    ``sources_expected`` counts the enabled sources a running collector should have visited in
    that window: enabled, of a collector kind that is switched on (``MI_COLLECT_ENABLE_*``), and
    created before the window opened. It is what makes a missing night an alert even when the
    jobs table is empty (scheduling never created the first job); zero means nothing is
    expected (a system with no collectable source yet)."""

    last_finished_at: datetime | None
    sources_expected: int
    window_start: datetime
    window_end: datetime

    @property
    def idle(self) -> bool:
        """Collection was expected, and no collect job finished since that window opened."""
        return self.sources_expected > 0 and (
            self.last_finished_at is None or self.last_finished_at < self.window_start
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "last_finished_at": _iso(self.last_finished_at),
            "sources_expected": self.sources_expected,
            "window_start": _iso(self.window_start),
            "window_end": _iso(self.window_end),
            "idle": self.idle,
        }


@dataclass(frozen=True)
class HealthReport:
    generated_at: datetime
    stages: tuple[StageHealth, ...]
    sources: tuple[SourceHealth, ...]
    backfill: dict[str, Any] | None = None
    window: dict[str, Any] | None = None
    web: WebCollection | None = None
    collection: CollectionActivity | None = None
    # Q9b paid-API spend vs budget (``mi.llm.spend.SpendSummary.as_dict()`` shape, plus
    # ``error`` when the ledger could not be read). Additive key: schema_version stays 1.
    llm_spend: dict[str, Any] | None = None

    def stage(self, name: str) -> StageHealth:
        for item in self.stages:
            if item.stage == name:
                return item
        raise KeyError(name)

    def to_dict(self, alerts: AlertResult | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": _iso(self.generated_at),
            "stages": [s.to_dict() for s in self.stages],
            "sources": [s.to_dict() for s in self.sources],
        }
        if self.window is not None:
            out["window"] = self.window
        if self.backfill is not None:
            out["backfill"] = self.backfill
        if self.web is not None:
            out["web_collection"] = self.web.to_dict()
        if self.collection is not None:
            out["collection_activity"] = self.collection.to_dict()
        if self.llm_spend is not None:
            out["llm_spend"] = self.llm_spend
        if alerts is not None:
            out["alerts"] = alerts.to_dict()
        return out

    def to_json(self, alerts: AlertResult | None = None, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(alerts), indent=indent, sort_keys=False)
