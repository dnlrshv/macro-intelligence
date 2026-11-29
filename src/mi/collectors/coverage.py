"""Per-source coverage: last attempt, last success and what each visit yielded."""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Engine, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mi.collectors.redact import redact_text
from mi.db.models import Source, SourceCoverage

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"  # the visit worked but some URLs failed
STATUS_ERROR = "error"
STATUS_BLOCKED = "blocked"  # authenticated source hit a bot challenge; stop & block for the day


@dataclass(frozen=True)
class VisitOutcome:
    status: str
    started_at: datetime
    finished_at: datetime
    pages_fetched: int = 0
    not_modified: int = 0
    documents_seen: int = 0
    documents_new: int = 0
    error: str | None = None


def record_visit(engine: Engine, source_id: uuid.UUID, outcome: VisitOutcome) -> None:
    """Upsert the source's coverage row. A failed visit never touches ``last_success_at``."""
    ok = outcome.status not in {STATUS_ERROR, STATUS_BLOCKED}
    values = {
        "source_id": source_id,
        "last_attempt_at": outcome.started_at,
        "last_success_at": outcome.finished_at if ok else None,
        "last_new_at": outcome.finished_at if ok and outcome.documents_new else None,
        "last_status": outcome.status,
        # callers redact already; this is the last line before the error is persisted
        "last_error": redact_text(outcome.error) if outcome.error else None,
        "last_pages_fetched": outcome.pages_fetched,
        "last_not_modified": outcome.not_modified,
        "last_documents_seen": outcome.documents_seen,
        "last_documents_new": outcome.documents_new,
        "runs": 1,
        "consecutive_failures": 0 if ok else 1,
        "total_documents_new": outcome.documents_new,
    }
    stmt = insert(SourceCoverage).values(**values)
    table = SourceCoverage.__table__
    update = {
        "last_attempt_at": stmt.excluded.last_attempt_at,
        "last_success_at": stmt.excluded.last_success_at if ok else table.c.last_success_at,
        "last_new_at": (
            stmt.excluded.last_new_at if ok and outcome.documents_new else table.c.last_new_at
        ),
        "last_status": stmt.excluded.last_status,
        "last_error": stmt.excluded.last_error,
        "last_pages_fetched": stmt.excluded.last_pages_fetched,
        "last_not_modified": stmt.excluded.last_not_modified,
        "last_documents_seen": stmt.excluded.last_documents_seen,
        "last_documents_new": stmt.excluded.last_documents_new,
        "runs": table.c.runs + 1,
        "consecutive_failures": 0 if ok else table.c.consecutive_failures + 1,
        "total_documents_new": table.c.total_documents_new + outcome.documents_new,
        "updated_at": text("now()"),
    }
    with engine.begin() as conn:
        conn.execute(stmt.on_conflict_do_update(index_elements=["source_id"], set_=update))


@dataclass(frozen=True)
class CoverageRow:
    slug: str
    enabled: bool
    region_tags: list[str]
    asset_tags: list[str]
    type_tags: list[str]
    last_attempt_at: datetime | None
    last_success_at: datetime | None
    last_status: str | None
    last_error: str | None
    last_documents_seen: int
    last_documents_new: int
    total_documents_new: int
    consecutive_failures: int

    @property
    def yield_ratio(self) -> float | None:
        """New documents per document seen on the last visit (None before the first)."""
        if self.last_status is None or self.last_documents_seen == 0:
            return None
        return self.last_documents_new / self.last_documents_seen


def coverage_rows(engine: Engine) -> list[CoverageRow]:
    """One row per source (never-visited sources included), ordered by slug."""
    query = (
        select(Source, SourceCoverage)
        .join(SourceCoverage, SourceCoverage.source_id == Source.id, isouter=True)
        .order_by(Source.slug)
    )
    rows: list[CoverageRow] = []
    with Session(engine) as session:
        for src, cov in session.execute(query).all():
            rows.append(
                CoverageRow(
                    slug=src.slug,
                    enabled=src.enabled,
                    region_tags=list(src.region_tags),
                    asset_tags=list(src.asset_tags),
                    type_tags=list(src.type_tags),
                    last_attempt_at=cov.last_attempt_at if cov else None,
                    last_success_at=cov.last_success_at if cov else None,
                    last_status=cov.last_status if cov else None,
                    last_error=cov.last_error if cov else None,
                    last_documents_seen=cov.last_documents_seen if cov else 0,
                    last_documents_new=cov.last_documents_new if cov else 0,
                    total_documents_new=cov.total_documents_new if cov else 0,
                    consecutive_failures=cov.consecutive_failures if cov else 0,
                )
            )
    return rows


def coverage_by_dimension(rows: list[CoverageRow], dimension: str) -> dict[str, dict[str, int]]:
    """Counts per tag of ``region`` / ``asset`` / ``type``: enabled sources, sources with a
    successful visit, and documents newly found on the last visits."""
    out: dict[str, dict[str, int]] = defaultdict(
        lambda: {"sources": 0, "visited": 0, "last_new_documents": 0}
    )
    for row in rows:
        if not row.enabled:
            continue
        for tag in getattr(row, f"{dimension}_tags") or ["(untagged)"]:
            out[tag]["sources"] += 1
            out[tag]["visited"] += 1 if row.last_success_at else 0
            out[tag]["last_new_documents"] += row.last_documents_new
    return dict(sorted(out.items()))
