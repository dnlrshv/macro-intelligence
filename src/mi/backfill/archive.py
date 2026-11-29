"""Source-scoped, date-bounded archive jobs paced into spare overnight capacity."""

from __future__ import annotations

import calendar
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx
from sqlalchemy import Engine, select, text, update
from sqlalchemy.orm import Session

from mi.backfill.enumerators import InvalidListing
from mi.backfill.listing import NEXT_DAY, ListingBackfill, ListingConfig
from mi.backfill.listing_http import ListingHttp
from mi.collectors.blobs import BlobStore
from mi.collectors.http import SourceFetchStopped
from mi.collectors.redact import failure_detail
from mi.collectors.sources import SourceRef
from mi.collectors.tls import TlsTrustError
from mi.collectors.web import WebCollector
from mi.core.settings import Settings
from mi.db import queue
from mi.db.engine import session_factory
from mi.db.models import BackfillRange, Job, JobState, Source
from mi.ops.window import (
    WindowClosed,
    WindowExpired,
    allowed,
    checkpoint_work,
    heavy_work,
    runtime_window,
    utc_now,
    worker_lifecycle,
)

JOB_KIND = "backfill.archive"
LISTING_JOB_KIND = "backfill.listing"
BACKFILL_GLOBAL_FLOOR = date(2015, 1, 1)
PRIORITY = -100  # deliberately below foreground collection and extraction jobs
LEASE_SECONDS = 4 * 3600
SOURCE_STOP = "listing_stop"


def _backfill_config(config: dict[str, Any]) -> dict[str, Any]:
    backfill = config.get("backfill")
    return backfill if isinstance(backfill, dict) else {}


def _archive_url_template(config: dict[str, Any], source_slug: str) -> str:
    backfill = _backfill_config(config)
    template = backfill.get("archive_url_template") or backfill.get("sitemap_url")
    if not template:
        raise ValueError(
            f"source {source_slug} needs backfill.archive_url_template or backfill.sitemap_url"
        )
    return str(template)


def _archive_url(source: SourceRef, first: date, last: date) -> str:
    return _archive_url_template(source.config, source.slug).format(
        date_from=first.isoformat(),
        date_to=last.isoformat(),
        date_from_compact=f"{first:%Y%m%d}",
        date_to_compact=f"{last:%Y%m%d}",
    )


def _job_kind(config: dict[str, Any]) -> str:
    kind = _backfill_config(config).get("kind", "archive")
    if kind == "archive":
        return JOB_KIND
    if kind == "listing":
        return LISTING_JOB_KIND
    raise ValueError("backfill.kind must be archive or listing")


@dataclass(frozen=True)
class BackfillProgress:
    ranges_total: int
    ranges_done: int
    ranges_running: int
    documents_seen: int
    documents_new: int
    projected_finish_at: datetime | None

    @property
    def completion_ratio(self) -> float | None:
        return self.ranges_done / self.ranges_total if self.ranges_total else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ranges_total": self.ranges_total,
            "ranges_done": self.ranges_done,
            "ranges_running": self.ranges_running,
            "documents_seen": self.documents_seen,
            "documents_new": self.documents_new,
            "completion_ratio": self.completion_ratio,
            "projected_finish_at": (
                self.projected_finish_at.astimezone(UTC).isoformat()
                if self.projected_finish_at
                else None
            ),
        }


def in_nightly_window(now: datetime) -> bool:
    """Reuse the host window for backfill and extraction quota eligibility."""
    return allowed(now)


def month_ranges(date_from: date, date_to: date) -> tuple[tuple[date, date], ...]:
    """Split an inclusive range into calendar-month chunks without losing boundary days."""
    if date_to < date_from:
        raise ValueError("date_to must be on or after date_from")
    out = []
    cursor = date_from
    while cursor <= date_to:
        end = min(
            date_to,
            date(cursor.year, cursor.month, calendar.monthrange(cursor.year, cursor.month)[1]),
        )
        out.append((cursor, end))
        cursor = end + timedelta(days=1)
    return tuple(out)


def next_nightly_window(now: datetime) -> datetime:
    return now if in_nightly_window(now) else runtime_window().next_start(now)


def schedule_archive(
    engine: Engine,
    source_slug: str,
    date_from: date,
    date_to: date,
    *,
    now: datetime | None = None,
    spare_quota: bool = False,
    rescan: bool = False,
    resume_stopped: bool = False,
) -> int:
    """Persist one job per month for a source; no jobs are added without spare quota."""
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if date_from < BACKFILL_GLOBAL_FLOOR:
        raise ValueError(f"archive backfill starts on {BACKFILL_GLOBAL_FLOOR}")
    if not spare_quota:
        return 0
    with session_factory(engine)() as session:
        source = session.scalar(select(Source).where(Source.slug == source_slug))
    if source is None:
        raise ValueError(f"unknown source: {source_slug}")
    config = source.config or {}
    backfill = _backfill_config(config)
    configured_min = backfill.get("min_date", BACKFILL_GLOBAL_FLOOR.isoformat())
    try:
        floor = max(BACKFILL_GLOBAL_FLOOR, date.fromisoformat(configured_min))
    except (TypeError, ValueError) as exc:
        raise ValueError("backfill.min_date must be YYYY-MM-DD") from exc
    if date_from < floor:
        raise ValueError(f"archive backfill for {source_slug} starts on {floor}")
    kind = _job_kind(config)
    prime = backfill.get("enumerator") == "prime_sitemap"
    if kind == LISTING_JOB_KIND:
        ListingConfig.from_config(backfill)
    else:
        _archive_url_template(config, source_slug)
    if (rescan or resume_stopped) and kind != LISTING_JOB_KIND and not prime:
        raise ValueError("rescan and resume-stopped apply to listing sources and PRIME")

    n = 0
    run_after = next_nightly_window(moment)
    for first, last in month_ranges(date_from, date_to):
        with Session(engine) as session, session.begin():
            range_id = session.execute(
                text(
                    "INSERT INTO backfill_ranges (source_id, date_from, date_to) "
                    "VALUES (:source, :first, :last) ON CONFLICT (source_id, date_from, date_to) "
                    "DO UPDATE SET updated_at = backfill_ranges.updated_at RETURNING id"
                ),
                {"source": source.id, "first": first, "last": last},
            ).scalar_one()
            payload = {"range_id": str(range_id), "source_id": str(source.id), "slug": source_slug}
            if prime:
                payload["archive_profile"] = "prime_sitemap"
            queued = queue.enqueue(
                session,
                kind,
                payload,
                idempotency_key=f"{kind}:{source.id}:{first}:{last}",
                priority=PRIORITY,
                run_after=run_after,
                window_deferred=True,
                max_attempts=200,
            )
            n += queued.created
            if not queued.created and (rescan or resume_stopped):
                row = session.get(BackfillRange, range_id)
                assert row is not None
                stopped = resume_stopped and SOURCE_STOP in row.input_manifest
                if stopped or rescan:
                    updates = {}
                    if rescan and kind == LISTING_JOB_KIND:
                        updates["payload"] = {**payload, "rescan_id": str(uuid.uuid4())}
                    requeued = session.execute(
                        update(Job)
                        .where(Job.id == queued.job_id)
                        .where(Job.state == (JobState.FAILED if stopped else JobState.DONE))
                        .values(
                            state=JobState.QUEUED,
                            attempts=0,
                            run_after=run_after,
                            window_deferred_until=run_after,
                            finished_at=None,
                            last_error=None,
                            **updates,
                        )
                        .returning(Job.id)
                    ).scalar_one_or_none()
                    if requeued is not None:
                        row.state = "queued"
                        row.input_manifest = {
                            key: val
                            for key, val in row.input_manifest.items()
                            if key != SOURCE_STOP and not (rescan and key == NEXT_DAY)
                        }
                        n += 1
    return n


def collect_progress(engine: Engine, *, now: datetime | None = None) -> BackfillProgress:
    """Compute durable progress and a linear-rate finish estimate from completed ranges."""
    moment = now or datetime.now(UTC)
    with engine.connect() as conn:
        row = (
            conn.execute(
                text("""
            SELECT count(*) AS total,
                   count(*) FILTER (WHERE state = 'done') AS done,
                   count(*) FILTER (WHERE state = 'running') AS running,
                   coalesce(sum(documents_seen), 0) AS seen,
                   coalesce(sum(documents_new), 0) AS new,
                   min(started_at) FILTER (WHERE state = 'done') AS first_start,
                   max(completed_at) FILTER (WHERE state = 'done') AS last_done
            FROM backfill_ranges
        """)
            )
            .mappings()
            .one()
        )
    projection = None
    if row["total"] > row["done"] and row["done"] and row["first_start"] and row["last_done"]:
        elapsed = max(1.0, (row["last_done"] - row["first_start"]).total_seconds())
        rate = row["done"] / elapsed
        projection = moment + timedelta(seconds=(row["total"] - row["done"]) / rate)
    return BackfillProgress(
        row["total"], row["done"], row["running"], row["seen"], row["new"], projection
    )


@contextmanager
def _source_lock(engine: Engine, source: SourceRef) -> Iterator[Callable[[], None] | None]:
    """Keep overlapping range jobs from walking or writing the same source together."""
    key = {"key": f"mi.backfill.listing:{source.id}"}
    with engine.connect() as conn:
        try:
            pid, acquired = conn.execute(
                text("SELECT pg_backend_pid(), pg_try_advisory_lock(hashtextextended(:key, 0))"),
                key,
            ).one()
            conn.commit()
        except BaseException:
            conn.invalidate()
            raise
        if not acquired:
            yield None
            return

        def verify() -> None:
            current = conn.execute(text("SELECT pg_backend_pid()")).scalar_one()
            conn.commit()
            if current != pid:
                raise queue.LeaseLost(f"lost the backfill source lock for {source.slug}")

        try:
            yield verify
        finally:
            try:
                conn.rollback()
                conn.execute(text("SELECT pg_advisory_unlock(hashtextextended(:key, 0))"), key)
                conn.commit()
            except BaseException:
                # A pooled connection must never retain a session lock.
                conn.invalidate()


def _stop_range(
    engine: Engine, held: queue.Lease, range_id: uuid.UUID, exc: SourceFetchStopped
) -> None:
    with Session(engine) as session, session.begin():
        row = session.get(BackfillRange, range_id)
        assert row is not None
        row.state = "failed"
        row.input_manifest = {
            **row.input_manifest,
            SOURCE_STOP: {"reason": exc.reason, "detail": str(exc)},
        }
        queue.fail(session, held, str(exc), retry=False)


def _work_range(
    engine: Engine,
    held: queue.Lease,
    blobs: BlobStore,
    shared_client: Callable[[], ListingHttp],
    moment: datetime,
    clock: Callable[[], datetime],
) -> dict[str, Any]:
    from mi.collectors.scheduler import HEARTBEAT_SECONDS

    range_id = uuid.UUID(held.payload["range_id"])
    with Session(engine) as session:
        row = session.get(BackfillRange, range_id)
        assert row is not None
        source = session.get(Source, row.source_id)
        assert source is not None
        ref = SourceRef.from_row(source)
        first, last = row.date_from, row.date_to

    info = {"slug": ref.slug, "kind": held.kind, "date_from": str(first), "date_to": str(last)}
    kind = _job_kind(ref.config)
    prime = _backfill_config(ref.config).get("enumerator") == "prime_sitemap"
    protected = kind == LISTING_JOB_KIND or prime
    lock = _source_lock(engine, ref) if protected else nullcontext(lambda: None)
    with lock as verify:
        if verify is None:
            queue.defer(
                engine, held, runtime_window().next_start(utc_now()), "source backfill in progress"
            )
            return {**info, "status": "deferred", "reason": "source_busy"}
        with Session(engine) as session, session.begin():
            if protected and session.scalar(
                select(BackfillRange.id)
                .where(BackfillRange.source_id == ref.id)
                .where(BackfillRange.input_manifest.has_key(SOURCE_STOP))
                .limit(1)
            ):
                queue.defer(
                    session, held, runtime_window().next_start(utc_now()), "source backfill paused"
                )
                return {**info, "status": "deferred", "reason": "source_paused"}
            row = session.get(BackfillRange, range_id)
            assert row is not None
            row.state = "running"
            row.started_at = row.started_at or moment

        last_heartbeat = time.monotonic()

        def progress() -> None:
            nonlocal held, last_heartbeat
            verify()
            tick = time.monotonic()
            if tick - last_heartbeat >= HEARTBEAT_SECONDS:
                held = queue.extend_lease(engine, held, LEASE_SECONDS)
                last_heartbeat = tick

        listing = None
        cycle = None
        try:
            client = None
            if protected:
                client = shared_client()
                client.configure(ref, progress)
            if kind == LISTING_JOB_KIND:
                assert client is not None
                listing = ListingBackfill(
                    engine,
                    ref,
                    blobs,
                    client,
                    progress=progress,
                    started_at=moment,
                    now=clock,
                    rescan_id=held.payload.get("rescan_id"),
                )
                stats = listing.run(range_id, first, last)
                result = {**stats.summary(), "requests": client.requests, "status": "ok"}
            else:
                archive_ref = SourceRef(
                    ref.id,
                    ref.slug,
                    ref.name,
                    _archive_url(ref, first, last),
                    ref.license_class,
                    ref.config,
                )
                options = {"client": client, "now": clock, "resumable": True} if prime else {}
                collected = WebCollector(
                    engine,
                    archive_ref,
                    blobs,
                    progress=progress,
                    backfill=True,
                    published_at_range=(first, last),
                    **options,
                ).run()
                if prime:
                    cycle = collected.archive_cycle
                result = collected.summary()
                result.update(
                    status=collected.status,
                    error=collected.error,
                    documents_seen=collected.stats.documents_seen,
                    documents_new=collected.stats.documents_new,
                )
        except (WindowClosed, WindowExpired):
            raise
        except httpx.HTTPError as exc:
            if kind != LISTING_JOB_KIND:
                raise
            result = {
                **(listing.stats.summary() if listing else {}),
                "status": "failed",
                "reason": "http_error",
                "error": failure_detail(exc),
            }
        except (SourceFetchStopped, TlsTrustError, ValueError) as exc:
            if not protected:
                raise
            if isinstance(exc, SourceFetchStopped):
                stop = exc
            elif isinstance(exc, InvalidListing):
                stop = SourceFetchStopped("invalid_listing", failure_detail(exc))
            else:
                stop = SourceFetchStopped("source_config", failure_detail(exc))
            _stop_range(engine, held, range_id, stop)
            counts = listing.stats.summary() if listing else {}
            return {**info, **counts, "status": "failed", "reason": stop.reason, "error": str(stop)}

        with Session(engine) as session, session.begin():
            row = session.get(BackfillRange, range_id)
            assert row is not None
            if cycle is not None and cycle.complete and not cycle.catalog_failed:
                row.input_manifest = {
                    **row.input_manifest,
                    "errors": cycle.errors,
                    "error_count": cycle.error_count,
                }
                result.update(status="ok", error=None, errors=cycle.error_count)
            elif cycle is not None and not cycle.complete and result.get("budget_stop"):
                row.state = "queued"
                queue.defer(
                    session, held, runtime_window().next_start(utc_now()), result["budget_stop"]
                )
                return {**info, **result, "status": "deferred", "reason": "visit_budget"}
            if result["status"] != "ok" or (cycle is not None and cycle.catalog_failed):
                row.state = "failed"
                queue.fail(
                    session,
                    held,
                    result.get("error") or "archive catalog collection failed",
                    retry=not prime or (cycle is not None and cycle.catalog_failed),
                )
                if result["status"] == "ok":
                    result.update(status="failed", error="archive catalog collection failed")
            else:
                row.state = "done"
                if kind != LISTING_JOB_KIND or first != last:
                    row.completed_at = utc_now()
                if kind == JOB_KIND:
                    row.documents_seen = result["documents_seen"]
                    row.documents_new = result["documents_new"]
                elif first != last:
                    # Day rows carry listing counts; adding them here would double count them.
                    row.input_manifest = {
                        key: val for key, val in row.input_manifest.items() if key != NEXT_DAY
                    }
                queue.complete(session, held, result)
        return {**info, **result}


@worker_lifecycle
def work_archive(
    engine: Engine,
    *,
    settings: Settings | None = None,
    worker_id: str = "backfill",
    now: datetime | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    spare_quota: bool = False,
    max_jobs: int | None = None,
    source_slug: str | None = None,
    kind: str | None = None,
    results: list[dict[str, Any]] | None = None,
) -> int:
    """Run archive or listing jobs within the spare-quota work window."""
    from mi.ops.window import require_worker_process

    require_worker_process()
    moment = now or datetime.now(UTC)
    if not spare_quota or not in_nightly_window(moment):
        return 0
    kinds = [kind] if kind else [JOB_KIND, LISTING_JOB_KIND]
    blobs = BlobStore(settings)
    completed = 0
    with ExitStack() as stack:
        client = None

        def shared_client() -> ListingHttp:
            nonlocal client
            if client is None:
                client = ListingHttp(blobs.data_root)
                stack.callback(client.close)
            return client

        while max_jobs is None or completed < max_jobs:
            if completed and not in_nightly_window(utc_now()):
                break
            held = queue.lease(
                engine, worker_id, kinds=kinds, lease_seconds=LEASE_SECONDS, source_slug=source_slug
            )
            if held is None:
                break
            try:
                with heavy_work():
                    result = _work_range(
                        engine, held, blobs, shared_client, now or utc_now(), clock
                    )
            except (WindowExpired, WindowClosed):
                with checkpoint_work(), engine.begin() as conn:
                    conn.execute(
                        text(
                            "UPDATE backfill_ranges SET state='queued', updated_at=now() WHERE id=:id"
                        ),
                        {"id": uuid.UUID(held.payload["range_id"])},
                    )
                    queue.defer(conn, held, runtime_window().next_start(utc_now()))
                if results is not None:
                    results.append(
                        {
                            "slug": held.payload["slug"],
                            "kind": held.kind,
                            "status": "deferred",
                            "reason": "night_window",
                        }
                    )
                break
            if results is not None:
                results.append(result)
            if result["status"] == "deferred":
                if result["reason"] == "source_busy":
                    break
                continue
            completed += 1
    return completed
