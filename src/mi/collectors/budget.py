"""Owner-configurable bound on one scheduled web visit.

A visit stops at the first spent dimension (wall time, newly stored documents, fetched
pages), checkpoints its crawl frontier (the resume cursor, see ``WebCollector``) and the next
night's visit continues from it, so deep backfill never hogs the whole night window.

Resolution order, per dimension: the source's ``config.visit_budget`` > ``work()``/CLI
override > ``MI_WEB_VISIT_*`` environment (through ``Settings``) > the defaults below.
``0`` or ``null`` means unlimited for that dimension, but at least one dimension must stay
bounded: a visit with every limit lifted is rejected as a configuration error (the budget is
what keeps one deep source from hogging the night window). A source's legacy
``crawl_budget_seconds`` can only tighten the wall-time limit, never lift or loosen it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mi.collectors.sources import SourceConfigError

DEFAULT_VISIT_SECONDS = 1200.0
DEFAULT_VISIT_NEW_DOCUMENTS = 300
DEFAULT_VISIT_PAGES = 600
_KEYS = ("seconds", "new_documents", "pages")


@dataclass(frozen=True)
class VisitBudget:
    seconds: float | None = DEFAULT_VISIT_SECONDS
    new_documents: int | None = DEFAULT_VISIT_NEW_DOCUMENTS
    pages: int | None = DEFAULT_VISIT_PAGES

    @property
    def bounded(self) -> bool:
        return any(v is not None for v in (self.seconds, self.new_documents, self.pages))

    def to_dict(self) -> dict[str, float | int | None]:
        return {"seconds": self.seconds, "new_documents": self.new_documents, "pages": self.pages}

    def overridden(self, raw: Mapping[str, Any] | None, *, where: str) -> VisitBudget:
        """Apply a ``{seconds, new_documents, pages}`` mapping; absent keys keep this value."""
        if raw is None:
            return self
        if not isinstance(raw, Mapping):
            raise SourceConfigError(f"{where} must be an object")
        unknown = sorted(set(raw) - set(_KEYS))
        if unknown:
            raise SourceConfigError(f"{where}: unknown key(s) {', '.join(map(str, unknown))}")
        values: dict[str, float | int | None] = self.to_dict()
        for key in _KEYS:
            if key in raw:
                values[key] = _limit(raw[key], f"{where}.{key}", integer=key != "seconds")
        merged = VisitBudget(**values)  # type: ignore[arg-type]
        if not merged.bounded:
            raise SourceConfigError(
                f"{where}: seconds, new_documents and pages are all unlimited; "
                "leave at least one of them bounded"
            )
        return merged

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> VisitBudget:
        from mi.core.settings import get_settings

        cfg = settings or get_settings()
        configured = {
            "seconds": cfg.web_visit_seconds,
            "new_documents": cfg.web_visit_new_documents,
            "pages": cfg.web_visit_pages,
        }
        # an unset variable keeps the default; an explicit 0 lifts that dimension
        return cls().overridden(
            {k: v for k, v in configured.items() if v is not None}, where="MI_WEB_VISIT"
        )

    def for_source(self, config: Mapping[str, Any]) -> VisitBudget:
        return self.overridden(config.get("visit_budget"), where="config.visit_budget")

    def capped_seconds(self, ceiling: float | None) -> VisitBudget:
        """The same budget with its wall time at most ``ceiling`` (``None``: unchanged)."""
        if ceiling is None:
            return self
        seconds = ceiling if self.seconds is None else min(self.seconds, ceiling)
        return VisitBudget(seconds, self.new_documents, self.pages)


def resolve_visit_budget(budget: VisitBudget | None, settings: Any | None = None) -> VisitBudget:
    """The budget a worker applies to every web visit: ``budget`` or the ``MI_WEB_VISIT_*``
    settings over the defaults. A budget with every dimension lifted is a configuration error."""
    resolved = budget if budget is not None else VisitBudget.from_settings(settings)
    if not resolved.bounded:
        raise SourceConfigError(
            "web visit budget: seconds, new_documents and pages are all unlimited; "
            "leave at least one of them bounded"
        )
    return resolved


def _limit(value: Any, where: str, *, integer: bool) -> float | int | None:
    if value is None or (not isinstance(value, bool) and value == 0):
        return None
    try:
        if isinstance(value, bool):
            raise TypeError("boolean")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError("must be finite and non-negative")
        if integer and number != int(number):
            raise ValueError("must be a whole number")
    except (TypeError, ValueError) as exc:
        raise SourceConfigError(f"{where}: invalid limit {value!r} ({exc})") from exc
    return int(number) if integer else number
