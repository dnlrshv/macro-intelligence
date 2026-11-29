"""The ``collect.web`` queue: one open job per source, and a one-off backlog collapse.

``schedule_day`` used to enqueue a new day's visit per source whether or not yesterday's was
still queued, so a slow night window grew the queue by one job per source per day (1,239
queued jobs for 257 sources) while each queued job still ran in full. A source now has at most
one open (``queued`` or ``leased``) ``collect.web`` job; the visit itself is bounded and resumes
from a persisted cursor (see :mod:`mi.collectors.budget`), so one open job per source loses
nothing. :func:`collapse_web_backlog` removes the duplicates that already exist.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, text
from sqlalchemy.engine import Connection

from mi.db.events import record_event

WEB_JOB_KIND = "collect.web"
# Held (transaction-scoped) by ``schedule_day``'s enqueue pass and by the backlog collapse, so
# neither can act on the other's half-finished view of a source's open jobs.
SCHEDULE_LOCK = "mi.collect.web.schedule"
COLLAPSE_EVENT = "collect.web.backlog_collapsed"
SKIPPED_EVENT = "collect.web.schedule_skipped"

_OPEN = text(
    """
    SELECT payload->>'source_id' AS source_id, idempotency_key
    FROM jobs
    WHERE kind = 'collect.web' AND state IN ('queued', 'leased')
      AND payload->>'source_id' IS NOT NULL
    """
)


def _iso(value: datetime | None) -> str | None:
    return value.astimezone(UTC).isoformat() if value is not None else None


def lock_web_schedule(conn: Connection) -> None:
    """Serialise ``collect.web`` scheduling and cleanup for the rest of ``conn``'s transaction."""
    conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:name))"), {"name": SCHEDULE_LOCK})


def open_web_job_keys(conn: Connection) -> dict[str, set[str]]:
    """Idempotency keys of each source's open (queued or leased) ``collect.web`` jobs."""
    out: dict[str, set[str]] = {}
    for row in conn.execute(_OPEN):
        out.setdefault(row.source_id, set()).add(row.idempotency_key)
    return out


@dataclass(frozen=True)
class DuplicateJob:
    job_id: uuid.UUID
    slug: str | None
    source_id: str
    idempotency_key: str
    day: str | None
    attempts: int
    last_error: str | None = None
    created_at: datetime | None = None
    run_after: datetime | None = None
    # the job's attempt rows go with it (``job_attempts`` cascades); the audit event keeps them
    attempt_log: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": str(self.job_id),
            "slug": self.slug,
            "source_id": self.source_id,
            "idempotency_key": self.idempotency_key,
            "day": self.day,
            "attempts": self.attempts,
            "last_error": self.last_error,
            "created_at": _iso(self.created_at),
            "run_after": _iso(self.run_after),
            "attempt_log": list(self.attempt_log),
        }


@dataclass
class CollapseReport:
    applied: bool
    sources_with_duplicates: int = 0
    queued_before: int = 0
    kept: list[str] = field(default_factory=list)  # job ids kept
    removed: list[DuplicateJob] = field(default_factory=list)

    @property
    def queued_after(self) -> int:
        return self.queued_before - len(self.removed)


_QUEUED = text(
    """
    SELECT j.id, j.payload->>'source_id' AS source_id, j.payload->>'slug' AS slug,
           j.payload->>'day' AS day, j.idempotency_key, j.attempts, j.state::text AS state,
           j.last_error, j.created_at, j.run_after, s.slug AS source_slug
    FROM jobs AS j LEFT JOIN sources AS s ON s.id::text = j.payload->>'source_id'
    WHERE j.kind = 'collect.web' AND j.state IN ('queued', 'leased')
    ORDER BY j.payload->>'source_id', j.id
    FOR UPDATE OF j
    """
)


def collapse_web_backlog(engine: Engine, *, apply: bool = False) -> CollapseReport:
    """Collapse duplicate open ``collect.web`` jobs to one per source.

    Per source the newest queued job (highest id, i.e. latest created) is kept; when a job of
    the source is leased (running) every queued one is redundant and removed, the leased one
    is never touched. Removed rows are recorded in one ``collect.web.backlog_collapsed``
    event. Idempotent: a second run finds nothing. Dry-run (the default) changes nothing.
    """
    report = CollapseReport(applied=apply)
    with engine.begin() as conn:
        # Same lock as ``schedule_day``: a scheduler pass in flight finishes (and commits its
        # enqueues) before this looks at the queue, and none starts while it deletes.
        lock_web_schedule(conn)
        by_source: dict[str, list[Any]] = {}
        for row in conn.execute(_QUEUED):
            if row.source_id is None:
                continue
            by_source.setdefault(row.source_id, []).append(row)
            report.queued_before += row.state == "queued"
        doomed: list[DuplicateJob] = []
        for source_id, rows in by_source.items():
            queued = [r for r in rows if r.state == "queued"]
            leased = [r for r in rows if r.state == "leased"]
            keep = None if leased else (queued[-1] if queued else None)
            extra = [r for r in queued if r is not keep]
            if keep is not None:
                report.kept.append(str(keep.id))
            if not extra:
                continue
            report.sources_with_duplicates += 1
            doomed += [
                DuplicateJob(
                    r.id,
                    r.source_slug or r.slug,
                    source_id,
                    r.idempotency_key,
                    r.day,
                    r.attempts,
                    r.last_error,
                    r.created_at,
                    r.run_after,
                )
                for r in extra
            ]
        report.removed = doomed
        if apply and doomed:
            history = _attempt_log(conn, [d.job_id for d in doomed])
            doomed = [replace(d, attempt_log=tuple(history.get(d.job_id, ()))) for d in doomed]
            deleted = conn.execute(
                text("DELETE FROM jobs WHERE id = ANY(:ids) AND state = 'queued' RETURNING id"),
                {"ids": [d.job_id for d in doomed]},
            ).scalars()
            gone = set(deleted)  # a job leased meanwhile survives
            report.removed = [d for d in doomed if d.job_id in gone]
            record_event(
                conn,
                COLLAPSE_EVENT,
                entity_type="queue",
                entity_id=WEB_JOB_KIND,
                actor="collect.dedupe-web",
                payload={
                    "removed": [d.to_dict() for d in report.removed],
                    "kept": report.kept,
                    "sources": report.sources_with_duplicates,
                },
            )
    return report


def _attempt_log(
    conn: Connection, job_ids: list[uuid.UUID]
) -> dict[uuid.UUID, list[dict[str, Any]]]:
    """Every attempt row of ``job_ids`` (outcome and error included), before they cascade away."""
    out: dict[uuid.UUID, list[dict[str, Any]]] = {}
    rows = conn.execute(
        text(
            "SELECT job_id, attempt_no, worker_id, started_at, finished_at, "
            "outcome::text AS outcome, error FROM job_attempts "
            "WHERE job_id = ANY(:ids) ORDER BY job_id, attempt_no"
        ),
        {"ids": job_ids},
    )
    for r in rows:
        out.setdefault(r.job_id, []).append(
            {
                "attempt_no": r.attempt_no,
                "worker_id": r.worker_id,
                "started_at": _iso(r.started_at),
                "finished_at": _iso(r.finished_at),
                "outcome": r.outcome,
                "error": r.error,
            }
        )
    return out


def record_skipped_open(conn: Connection, day: str, skipped: dict[str, list[str]]) -> None:
    """Record the sources whose daily visit was not enqueued because one is still open."""
    record_event(
        conn,
        SKIPPED_EVENT,
        entity_type="schedule",
        entity_id=day,
        actor="collect.schedule",
        payload={"day": day, "count": len(skipped), "skipped": skipped},
    )


# -- reporting (``mi health`` and ``mi collect coverage``) --------------------------------

_STATUS_JOBS = text(
    """
    SELECT count(*) FILTER (WHERE state = 'queued') AS queued,
           count(*) FILTER (WHERE state = 'leased') AS leased,
           count(*) FILTER (WHERE state = 'queued')
             - count(DISTINCT payload->>'source_id') FILTER (WHERE state = 'queued') AS duplicates,
           min(created_at) FILTER (WHERE state = 'queued') AS oldest_queued_at
    FROM jobs WHERE kind = 'collect.web'
    """
)

# Enabled sources the web collector visits (mirrors ``collector_kind_for_source`` for the web kind).
_STATUS_SOURCES = text(
    """
    SELECT s.slug, s.tier, s.my_pick, s.created_at,
           c.last_attempt_at, c.last_success_at, c.last_status, c.last_documents_new,
           coalesce(jsonb_array_length(wf.state->'pending'), fr.pending) AS pending
    FROM sources AS s
    LEFT JOIN source_coverage AS c ON c.source_id = s.id
    LEFT JOIN web_frontier AS wf ON wf.source_id = s.id
    LEFT JOIN LATERAL (  -- checkpoints from before the cursor table: counts or raw URL lists
        SELECT coalesce((e.payload->>'pending_count')::int,
                        jsonb_array_length(e.payload->'pending')) AS pending
        FROM events AS e
        WHERE e.kind = 'collector.web.frontier' AND e.entity_id = s.id::text
        ORDER BY e.id DESC LIMIT 1
    ) AS fr ON true
    WHERE s.enabled AND s.url IS NOT NULL AND s.source_type IN ('web', 'pdf')
      AND coalesce(s.config->>'access_mode', 'public_http')
          IN ('public_http', 'public_cffi', 'public_browser', 'authenticated_manual')
      AND coalesce(s.config->>'collector_kind', 'web') = 'web'
      AND coalesce(s.config->>'collector', '') <> 'edisclosure'
    ORDER BY coalesce(c.last_attempt_at, s.created_at), s.slug
    """
)


@dataclass(frozen=True)
class WebVisit:
    """One enabled web source's last visit. ``since`` is the last attempt, or the source's
    creation time while it has never been attempted."""

    slug: str
    tier: int
    my_pick: bool
    last_attempt_at: datetime | None
    last_success_at: datetime | None
    last_status: str | None
    last_documents_new: int
    pending_urls: int | None  # unvisited URLs of the persisted resume cursor
    since: datetime
    age_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "tier": self.tier,
            "my_pick": self.my_pick,
            "last_attempt_at": _iso(self.last_attempt_at),
            "last_success_at": _iso(self.last_success_at),
            "last_status": self.last_status,
            "last_documents_new": self.last_documents_new,
            "pending_urls": self.pending_urls,
            "never_visited": self.last_attempt_at is None,
            "age_seconds": self.age_seconds,
        }


@dataclass(frozen=True)
class WebCollection:
    """The web collection backlog: queue depth and how stale each enabled source is."""

    generated_at: datetime
    queued_jobs: int
    leased_jobs: int
    duplicate_jobs: int  # queued jobs beyond one per source
    oldest_queued_at: datetime | None
    visits: tuple[WebVisit, ...]  # stalest first

    @property
    def enabled_sources(self) -> int:
        return len(self.visits)

    @property
    def never_visited(self) -> int:
        return sum(v.last_attempt_at is None for v in self.visits)

    @property
    def oldest_unvisited(self) -> WebVisit | None:
        return self.visits[0] if self.visits else None

    def to_dict(self, *, sources: bool = True) -> dict[str, Any]:
        oldest = self.oldest_unvisited
        out: dict[str, Any] = {
            "queued_jobs": self.queued_jobs,
            "leased_jobs": self.leased_jobs,
            "duplicate_jobs": self.duplicate_jobs,
            "oldest_queued_at": _iso(self.oldest_queued_at),
            "oldest_queued_age_seconds": (
                max(0.0, (self.generated_at - self.oldest_queued_at).total_seconds())
                if self.oldest_queued_at
                else None
            ),
            "enabled_sources": self.enabled_sources,
            "never_visited": self.never_visited,
            "oldest_unvisited": oldest.to_dict() if oldest else None,
        }
        if sources:
            out["sources"] = [v.to_dict() for v in self.visits]
        return out


def web_collection_status(bind: Any, now: datetime | None = None) -> WebCollection:
    """Read-only: queue depth of ``collect.web`` and per-source last visit, stalest first."""
    from mi.db.engine import connection_for

    moment = now or datetime.now(UTC)
    with connection_for(bind) as conn:
        jobs = conn.execute(_STATUS_JOBS).one()
        visits = tuple(
            WebVisit(
                slug=r.slug,
                tier=r.tier,
                my_pick=r.my_pick,
                last_attempt_at=r.last_attempt_at,
                last_success_at=r.last_success_at,
                last_status=r.last_status,
                last_documents_new=r.last_documents_new or 0,
                pending_urls=r.pending,
                since=r.last_attempt_at or r.created_at,
                age_seconds=max(
                    0.0, (moment - (r.last_attempt_at or r.created_at)).total_seconds()
                ),
            )
            for r in conn.execute(_STATUS_SOURCES)
        )
    return WebCollection(
        generated_at=moment,
        queued_jobs=jobs.queued,
        leased_jobs=jobs.leased,
        duplicate_jobs=max(0, jobs.duplicates or 0),
        oldest_queued_at=jobs.oldest_queued_at,
        visits=visits,
    )
