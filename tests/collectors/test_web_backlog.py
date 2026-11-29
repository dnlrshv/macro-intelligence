"""Q10a: one open collect.web job per source; one-off idempotent collapse of the backlog."""

from __future__ import annotations

import threading
from datetime import date, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors.scheduler import JOB_KIND, schedule_day
from mi.collectors.web_backlog import COLLAPSE_EVENT, SKIPPED_EVENT, collapse_web_backlog
from mi.core.settings import get_settings
from mi.db import queue
from mi.db.models import Event, Job

from .conftest import add_source

pytestmark = pytest.mark.db

DAY = date(2026, 11, 19)
runner = CliRunner()


def open_jobs(engine: Engine, kind: str = JOB_KIND) -> list[Job]:
    with Session(engine) as s:
        return list(
            s.scalars(
                select(Job)
                .where(Job.kind == kind, Job.state.in_(["queued", "leased"]))
                .order_by(Job.idempotency_key)
            )
        )


def last_event(engine: Engine, kind: str) -> Event | None:
    with Session(engine) as s:
        return s.scalar(select(Event).where(Event.kind == kind).order_by(Event.id.desc()).limit(1))


def test_schedule_skips_a_source_whose_earlier_job_is_still_queued_and_records_it(
    engine: Engine,
) -> None:
    add_source(engine, "a", "https://x.example/")
    add_source(engine, "b", "https://x.example/")
    schedule_day(engine, DAY)
    nxt = schedule_day(engine, DAY + timedelta(days=1))
    assert nxt.enqueued == [] and sorted(nxt.skipped_open) == ["a", "b"]
    assert [j.idempotency_key for j in open_jobs(engine)] == [
        "collect.web:a:2026-11-19",
        "collect.web:b:2026-11-19",
    ]
    event = last_event(engine, SKIPPED_EVENT)
    assert event is not None and event.entity_id == "2026-11-20"
    assert event.payload["count"] == 2
    assert event.payload["skipped"]["a"] == ["collect.web:a:2026-11-19"]


def test_same_day_rescheduling_is_still_idempotent_not_skipped(engine: Engine) -> None:
    add_source(engine, "a", "https://x.example/")
    schedule_day(engine, DAY)
    again = schedule_day(engine, DAY)
    assert again.already_queued == ["a"] and again.skipped_open == []


def test_a_leased_job_also_blocks_the_next_day(engine: Engine) -> None:
    add_source(engine, "a", "https://x.example/")
    schedule_day(engine, DAY)
    held = queue.lease(engine, "w", kinds=[JOB_KIND])
    assert held is not None
    assert schedule_day(engine, DAY + timedelta(days=1)).skipped_open == ["a"]
    queue.complete(engine, held, {})
    after = schedule_day(engine, DAY + timedelta(days=1))
    assert after.enqueued == ["a"] and after.skipped_open == []


def test_a_deferred_or_retrying_job_stays_open(engine: Engine) -> None:
    add_source(engine, "a", "https://x.example/")
    schedule_day(engine, DAY)
    held = queue.lease(engine, "w", kinds=[JOB_KIND])
    assert held is not None
    queue.fail(engine, held, "boom")  # retry: back to queued
    assert schedule_day(engine, DAY + timedelta(days=1)).skipped_open == ["a"]


def test_other_collector_kinds_keep_enqueuing_daily(engine: Engine) -> None:
    add_source(engine, "feed", "https://x.example/rss", source_type="rss")
    schedule_day(engine, DAY, enabled_kinds=["rss"])
    nxt = schedule_day(engine, DAY + timedelta(days=1), enabled_kinds=["rss"])
    assert nxt.enqueued == ["feed"] and nxt.skipped_open == []
    assert len(open_jobs(engine, "collect.rss")) == 2


def seed_backlog(engine: Engine, sources: int = 3, days: int = 5) -> None:
    """The host1 shape: one queued job per source per day since 11-15, never coalesced."""
    for i in range(sources):
        add_source(engine, f"s{i}", "https://x.example/")
    # schedule_day now refuses to duplicate, so write the legacy backlog directly.
    with Session(engine) as s:
        rows = s.execute(text("SELECT id, slug FROM sources ORDER BY slug")).all()
    for offset in range(days):
        day = date(2026, 11, 15) + timedelta(days=offset)
        for source_id, slug in rows:
            queue.enqueue(
                engine,
                JOB_KIND,
                {"source_id": str(source_id), "slug": slug, "day": day.isoformat()},
                idempotency_key=f"collect.web:{slug}:{day.isoformat()}",
            )


def test_collapse_is_a_dry_run_by_default(engine: Engine) -> None:
    seed_backlog(engine)
    report = collapse_web_backlog(engine)
    assert not report.applied and report.queued_before == 15 and len(report.removed) == 12
    assert report.queued_after == 3 and report.sources_with_duplicates == 3
    assert len(open_jobs(engine)) == 15 and last_event(engine, COLLAPSE_EVENT) is None


def test_collapse_keeps_the_newest_job_per_source_and_is_idempotent(engine: Engine) -> None:
    seed_backlog(engine)
    report = collapse_web_backlog(engine, apply=True)
    assert report.applied and len(report.removed) == 12
    assert [j.idempotency_key for j in open_jobs(engine)] == [
        "collect.web:s0:2026-11-19",
        "collect.web:s1:2026-11-19",
        "collect.web:s2:2026-11-19",
    ]
    event = last_event(engine, COLLAPSE_EVENT)
    assert event is not None and len(event.payload["removed"]) == 12
    assert {r["day"] for r in event.payload["removed"]} == {
        "2026-11-15",
        "2026-11-16",
        "2026-11-17",
        "2026-11-18",
    }
    again = collapse_web_backlog(engine, apply=True)
    assert again.removed == [] and again.queued_before == 3 and again.sources_with_duplicates == 0
    assert len(open_jobs(engine)) == 3


def test_collapse_never_touches_a_leased_job_and_drops_its_queued_duplicates(
    engine: Engine,
) -> None:
    seed_backlog(engine, sources=1, days=3)
    held = queue.lease(engine, "w", kinds=[JOB_KIND])
    assert held is not None
    report = collapse_web_backlog(engine, apply=True)
    assert len(report.removed) == 2 and report.kept == []
    [job] = open_jobs(engine)
    assert job.state.value == "leased" and job.id == held.job_id
    queue.complete(engine, held, {})


def test_collapse_ignores_finished_jobs_and_other_kinds(engine: Engine) -> None:
    seed_backlog(engine, sources=1, days=2)
    queue.enqueue(engine, "collect.rss", {"source_id": "x"}, idempotency_key="rss-1")
    queue.enqueue(engine, "collect.rss", {"source_id": "x"}, idempotency_key="rss-2")
    done = queue.lease(engine, "w", kinds=[JOB_KIND])
    queue.complete(engine, done, {})
    collapse_web_backlog(engine, apply=True)
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(Job).where(Job.kind == "collect.rss")) == 2
        assert s.scalar(select(func.count()).select_from(Job).where(Job.state == "done")) == 1
    assert len(open_jobs(engine)) == 1


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, data_root: Path, scratch_dsn: str) -> None:
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    get_settings.cache_clear()


def test_dedupe_web_cli_defaults_to_dry_run(engine: Engine, cli_env: None) -> None:
    seed_backlog(engine, sources=2, days=4)
    dry = runner.invoke(app, ["collect", "dedupe-web"])
    assert dry.exit_code == 0, dry.output
    assert "would remove 6 duplicate" in dry.output and "queued 8 -> 2" in dry.output
    assert len(open_jobs(engine)) == 8
    done = runner.invoke(app, ["collect", "dedupe-web", "--apply"])
    assert "removed 6 duplicate" in done.output and len(open_jobs(engine)) == 2


def test_schedule_cli_reports_skipped_open_jobs(engine: Engine, cli_env: None) -> None:
    add_source(engine, "a", "https://x.example/")
    runner.invoke(app, ["collect", "schedule", "--day", "2026-11-19"])
    nxt = runner.invoke(app, ["collect", "schedule", "--day", "2026-11-20"])
    assert "enqueued 0" in nxt.output and "skipped 1 (earlier job still open)" in nxt.output


def test_coverage_cli_reports_web_backlog_and_last_visit(engine: Engine, cli_env: None) -> None:
    add_source(engine, "visited", "https://x.example/")
    add_source(engine, "never", "https://x.example/")
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO source_coverage (source_id, last_attempt_at, last_status)"
                " SELECT id, now() - interval '2 days', 'ok' FROM sources WHERE slug = 'visited'"
            )
        )
        conn.execute(
            text("UPDATE sources SET created_at = now() - interval '9 days' WHERE slug = 'never'")
        )
    schedule_day(engine, DAY)
    schedule_day(engine, DAY)  # idempotent
    out = runner.invoke(app, ["collect", "coverage"])
    assert out.exit_code == 0, out.output
    assert "web backlog: queued=2 leased=0 duplicates=0" in out.output
    assert "enabled=2 never_visited=1" in out.output
    assert "web oldest unvisited: never (never visited, 9d" in out.output
    assert "visited: ok" in out.output and "last_attempt=never" in out.output


def test_collapse_records_the_attempt_history_of_the_jobs_it_removes(engine: Engine) -> None:
    source = add_source(engine, "retrying", "https://x.example/")
    payload = {"source_id": str(source.id), "slug": "retrying"}
    queue.enqueue(
        engine, JOB_KIND, {**payload, "day": "2026-11-15"}, idempotency_key="collect.web:r:15"
    )
    held = queue.lease(engine, "worker-a", kinds=[JOB_KIND])
    assert held is not None
    queue.fail(engine, held, "HTTP 503 from upstream")  # retry: queued again with a history
    queue.enqueue(
        engine, JOB_KIND, {**payload, "day": "2026-11-16"}, idempotency_key="collect.web:r:16"
    )
    report = collapse_web_backlog(engine, apply=True)
    assert [d.idempotency_key for d in report.removed] == ["collect.web:r:15"]
    with Session(engine) as s:  # the attempt rows cascade with the job...
        assert s.scalar(select(func.count()).select_from(text("job_attempts"))) == 0
    event = last_event(engine, COLLAPSE_EVENT)
    assert event is not None
    [removed] = event.payload["removed"]
    assert removed["attempts"] == 1 and removed["last_error"] == "HTTP 503 from upstream"
    # ...so the audit event keeps their outcome and error
    [attempt] = removed["attempt_log"]
    assert attempt["attempt_no"] == 1 and attempt["worker_id"] == "worker-a"
    assert attempt["outcome"] == "failed" and attempt["error"] == "HTTP 503 from upstream"


def test_collapse_cannot_interleave_with_the_scheduler_and_leave_two_open_jobs(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scheduler saw today's job already open and goes on to enqueue it (a no-op). If the
    cleanup could delete that job in between, the enqueue would insert a replacement next to
    the leased older job: two open jobs for one source."""
    from mi.collectors import scheduler

    source = add_source(engine, "raced", "https://x.example/")
    payload = {"source_id": str(source.id), "slug": "raced"}
    queue.enqueue(
        engine,
        JOB_KIND,
        {**payload, "day": "2026-11-18"},
        idempotency_key="collect.web:raced:2026-11-18",
    )
    held = queue.lease(engine, "w", kinds=[JOB_KIND])
    assert held is not None  # yesterday's visit is running
    queue.enqueue(
        engine,
        JOB_KIND,
        {**payload, "day": "2026-11-19"},
        idempotency_key="collect.web:raced:2026-11-19",
    )
    real, workers = scheduler.open_web_job_keys, []

    def lookup_then_cleanup(conn):
        keys = real(conn)
        worker = threading.Thread(
            target=collapse_web_backlog, args=(engine,), kwargs={"apply": True}
        )
        worker.start()
        worker.join(timeout=2)  # the lock holds the cleanup back until the scheduler commits
        workers.append(worker)
        return keys

    monkeypatch.setattr(scheduler, "open_web_job_keys", lookup_then_cleanup)
    schedule_day(engine, DAY)
    for worker in workers:
        worker.join(timeout=30)
        assert not worker.is_alive()
    states = sorted(j.state.value for j in open_jobs(engine))
    assert states == ["leased"]  # one open job per source, whatever the interleaving
    queue.complete(engine, held, {})
