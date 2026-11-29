from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from mi.collectors.scheduler import schedule_day, work
from mi.collectors.web import CollectResult, VisitStats
from mi.db import migrate, queue
from mi.db.models import AttemptOutcome, Job, JobAttempt, JobState, LicenseClass, Source
from mi.ops.window import WindowExpired, runtime_window

pytestmark = pytest.mark.db
NIGHT = datetime(2026, 11, 15, 2, tzinfo=UTC)


def source(engine, kind="web", **config):
    with Session(engine) as session, session.begin():
        row = Source(
            slug=f"q8a-{uuid4().hex}",
            name="Q8a source",
            source_type=kind,
            license_class=LicenseClass.PUBLIC,
            url="https://example.org/feed",
            enabled=True,
            config={"collector_kind": kind, **config},
        )
        session.add(row)
        session.flush()
        session.expunge(row)
        return row


def ready(engine):
    # The test host clock moves without changing Postgres's clock.
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET run_after=now()-interval '1 second' WHERE state='queued'")
        )


def test_single_migration_head_and_fenced_deferral_without_retry_loss(engine, clock):
    assert migrate.heads() == ("0023",)
    assert migrate.current(engine) == migrate.heads()
    clock[0] = NIGHT
    job = queue.enqueue(engine, "collect.web", {}, max_attempts=1)
    held = queue.lease(engine, "first")
    until = runtime_window().next_start(clock[0] + timedelta(hours=10))
    queue.defer(engine, held, until)
    with pytest.raises(queue.LeaseLost):
        queue.complete(engine, held)
    with Session(engine) as session:
        row = session.get(Job, job.job_id)
        assert row.state == JobState.QUEUED and row.attempts == 0
        assert row.run_after == until
        attempt = session.scalar(select(JobAttempt))
        assert attempt.outcome == AttemptOutcome.DEFERRED and attempt.finished_at
    ready(engine)
    again = queue.lease(engine, "second")
    assert again.job_id == held.job_id and again.attempt_no == 2
    queue.complete(engine, again)
    assert queue.lease(engine, "third") is None


def test_daytime_queue_excludes_every_heavy_kind_and_backfill_light_payload(engine, clock):
    kinds = [
        "collect.web",
        "collect.imap",
        "collect.disclosures",
        "collect.rss-fulltext",
        "backfill.archive",
        "parse.document",
        "extract.triage",
        "extract.forecasts",
        "annotation.panel",
        "labels.build",
        "export.all",
    ]
    for kind in kinds:
        queue.enqueue(engine, kind, {})
    queue.enqueue(engine, "collect.rss", {"backfill": True})
    assert queue.lease_batch(engine, "day", limit=100) == []
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(JobAttempt)) == 0
    clock[0] = NIGHT
    assert len(queue.lease_batch(engine, "night", limit=100)) == len(kinds) + 1


def test_worker_stops_new_jobs_at_end_finishes_current_and_resumes_once(engine, clock, settings):
    sources = [source(engine) for _ in range(3)]
    schedule_day(engine, enabled_kinds=["web"])
    clock[0] = NIGHT
    calls = []

    def visit(ref):
        calls.append(ref.id)
        clock[0] = datetime(2026, 11, 15, 6, tzinfo=UTC)  # exactly 07:00 Zurich
        return CollectResult(ref.slug, "ok", NIGHT, clock[0], VisitStats())

    result = work(engine, settings=settings, runners={"web": visit})
    assert len(result.results) == 1 and len(calls) == 1
    with Session(engine) as session:
        assert (
            session.scalar(select(func.count()).select_from(Job).where(Job.state == JobState.DONE))
            == 1
        )
        assert session.scalar(select(func.count()).select_from(JobAttempt)) == 1
    clock[0] = NIGHT + timedelta(days=1)

    def resume(ref):
        calls.append(ref.id)
        return CollectResult(ref.slug, "ok", clock[0], clock[0], VisitStats())

    assert len(work(engine, settings=settings, runners={"web": resume}).results) == 2
    assert set(calls) == {s.id for s in sources} and len(calls) == 3
    assert not work(engine, settings=settings, runners={"web": resume}).results


def test_worker_grace_checkpoint_releases_job_and_resumes_same_identity(engine, clock, settings):
    src = source(engine)
    schedule_day(engine, enabled_kinds=["web"])
    clock[0] = NIGHT

    def interrupted(ref):
        clock[0] += timedelta(hours=5)
        raise WindowExpired()

    assert not work(engine, settings=settings, runners={"web": interrupted}).results
    with Session(engine) as session:
        held = session.scalar(select(Job))
        job_id = held.id
        assert held.state == JobState.QUEUED and held.attempts == 0
        assert held.run_after == runtime_window().next_start(clock[0])
        assert session.scalar(select(JobAttempt.outcome)) == AttemptOutcome.DEFERRED
    ready(engine)
    clock[0] = NIGHT + timedelta(days=1)
    calls = []

    def resume(ref):
        calls.append(ref.id)
        return CollectResult(ref.slug, "ok", clock[0], clock[0], VisitStats())

    work(engine, settings=settings, runners={"web": resume})
    assert calls == [src.id]
    with Session(engine) as session:
        assert session.get(Job, job_id).state == JobState.DONE
        assert session.scalar(select(func.count()).select_from(Job)) == 1
        assert list(
            session.scalars(select(JobAttempt.attempt_no).order_by(JobAttempt.attempt_no))
        ) == [1, 2]


def test_scheduler_light_poll_keys_are_hourly_and_daytime_off_is_enforced(
    engine, clock, settings, monkeypatch
):
    source(engine, "rss")
    first = schedule_day(engine, enabled_kinds=["rss"])
    assert len(first.enqueued) == 1
    assert len(schedule_day(engine, enabled_kinds=["rss"]).already_queued) == 1
    clock[0] += timedelta(hours=1)
    assert len(schedule_day(engine, enabled_kinds=["rss"]).enqueued) == 1
    monkeypatch.setenv("MI_COLLECT_DAYTIME_RSS", "off")
    assert not work(engine, settings=settings, enabled_kinds=["rss"]).results
    assert queue.lease(engine, "day") is None


def test_real_web_checkpoint_keeps_committed_document_and_replay_deduplicates(
    engine, clock, settings
):
    from mi.collectors.http import HttpResponse
    from mi.db.models import Document

    source(engine, extract={"capture_articles": True}, request_delay_seconds=0)
    clock[0] = NIGHT
    schedule_day(engine, enabled_kinds=["web"])
    interrupted = [False]

    class Client:
        def get(self, url, validators=None, **kwargs):
            if url.endswith("feed"):
                body = b'<html><body><a href="/first.html">First</a><a href="/second.html">Second</a></body></html>'
            else:
                if url.endswith("second.html") and not interrupted[0]:
                    interrupted[0] = True
                    clock[0] += timedelta(hours=5)
                    raise WindowExpired()
                body = (
                    "<html><head><title>"
                    + url
                    + "</title></head><body><article><p>"
                    + url
                    + " Economic news. " * 100
                    + "</p></article></body></html>"
                ).encode()
            return HttpResponse(url, url, 200, {"content-type": "text/html"}, body)

        def close(self):
            pass

    work(engine, settings=settings, client_factory=lambda _: Client())
    with Session(engine) as session:
        before = list(session.scalars(select(Document)))
        assert before  # At least the first captured article committed before interruption.
        ids = {d.id for d in before}
        assert session.scalar(select(Job.state)) == JobState.QUEUED
    ready(engine)
    clock[0] = NIGHT + timedelta(days=1)
    report = work(engine, settings=settings, client_factory=lambda _: Client())
    assert len(report.results) == 1 and report.results[0].status == "ok"
    with Session(engine) as session:
        after = list(session.scalars(select(Document)))
        assert ids <= {d.id for d in after}
        assert len({d.url for d in after}) == len(after)
        assert any(d.url.endswith("second.html") for d in after)
        assert session.scalar(select(Job.state)) == JobState.DONE


def test_worker_enforces_grace_deadline_even_without_progress_callbacks(
    engine, clock, settings, monkeypatch
):
    import time

    source(engine)
    schedule_day(engine, enabled_kinds=["web"])
    clock[0] = NIGHT.replace(hour=5, minute=59, second=59, microsecond=999000)
    monkeypatch.setenv("MI_WINDOW_GRACE_SECONDS", "1")
    finished = []

    def uncooperative(ref):
        time.sleep(2)
        finished.append(ref.id)
        return CollectResult(ref.slug, "ok", clock[0], clock[0], VisitStats())

    result = work(engine, settings=settings, runners={"web": uncooperative})
    assert not finished and not result.results
    with Session(engine) as session:
        assert session.scalar(select(Job.state)) == JobState.QUEUED
        assert session.scalar(select(Job.attempts)) == 0
        assert session.scalar(select(JobAttempt.outcome)) == AttemptOutcome.DEFERRED


def test_custom_host_window_controls_actual_worker_admission(engine, clock, settings, monkeypatch):
    source(engine)
    schedule_day(engine, enabled_kinds=["web"])
    # The fixture clock is noon UTC, outside the default window.
    assert not work(engine, settings=settings).results
    monkeypatch.setenv("MI_WINDOW_START", "12:00")
    monkeypatch.setenv("MI_WINDOW_END", "13:00")
    monkeypatch.setenv("MI_WINDOW_TIMEZONE", "UTC")
    calls = []

    def visit(ref):
        calls.append(ref.id)
        return CollectResult(ref.slug, "ok", clock[0], clock[0], VisitStats())

    assert len(work(engine, settings=settings, runners={"web": visit}).results) == 1
    assert len(calls) == 1


def test_threaded_worker_refuses_before_claiming_work(engine, clock, settings):
    from concurrent.futures import ThreadPoolExecutor

    source(engine)
    schedule_day(engine, enabled_kinds=["web"])
    clock[0] = NIGHT
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(work, engine, settings=settings)
        with pytest.raises(RuntimeError, match="process main thread"):
            future.result()
    with Session(engine) as session:
        assert session.scalar(select(Job.state)) == JobState.QUEUED
        assert session.scalar(select(func.count()).select_from(JobAttempt)) == 0


def test_grace_deadline_cancels_active_database_query_and_checkpoints_job(
    engine, clock, settings, monkeypatch
):
    import signal
    import time

    from mi.collectors import scheduler

    source(engine)
    schedule_day(engine, enabled_kinds=["web"])
    clock[0] = NIGHT
    backend = []

    def blocked_metadata(session, ref, days):
        # Simulate exhausting the host window during metadata lookup. Send the real
        # installed deadline signal while libpq is waiting, rather than after a query.
        assert signal.getsignal(signal.SIGALRM) not in {signal.SIG_DFL, signal.SIG_IGN}
        backend.append(session.execute(text("SELECT pg_backend_pid()")).scalar_one())
        clock[0] = NIGHT.replace(hour=6, minute=10)
        signal.setitimer(signal.ITIMER_REAL, 0.02)
        session.execute(text("SELECT pg_sleep(3)"))
        pytest.fail("database query ran past the grace deadline")

    monkeypatch.setattr(scheduler, "_blocked_same_day_reason", blocked_metadata)
    started = time.monotonic()
    result = work(engine, settings=settings)
    assert time.monotonic() - started < 1.5
    with engine.connect() as conn:
        assert not conn.execute(
            text(
                "SELECT EXISTS (SELECT 1 FROM pg_stat_activity WHERE pid=:pid AND state='active' AND query LIKE 'SELECT pg_sleep%')"
            ),
            {"pid": backend[0]},
        ).scalar_one()
    assert not result.results
    with Session(engine) as session:
        assert session.scalar(select(Job.state)) == JobState.QUEUED
        assert session.scalar(select(Job.attempts)) == 0
        assert session.scalar(select(JobAttempt.outcome)) == AttemptOutcome.DEFERRED


def test_backfill_visit_renews_its_existing_lease_before_another_worker_can_reap_it(
    engine, clock, settings, monkeypatch
):
    from datetime import date
    from types import SimpleNamespace

    from mi.backfill import archive

    clock[0] = NIGHT
    row = source(
        engine,
        backfill={
            "archive_url_template": "https://example.org/archive?from={date_from}&to={date_to}"
        },
    )
    assert (
        archive.schedule_archive(
            engine, row.slug, date(2019, 1, 1), date(2019, 1, 31), now=NIGHT, spare_quota=True
        )
        == 1
    )
    ticks = iter([0.0, 61.0])
    monkeypatch.setattr(archive, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    renewed = []
    real_extend = queue.extend_lease

    def extend(bind, held, seconds):
        refreshed = real_extend(bind, held, seconds)
        renewed.append((held, refreshed))
        return refreshed

    monkeypatch.setattr(queue, "extend_lease", extend)

    class Visit:
        def __init__(self, *args, **kwargs):
            self.progress = kwargs["progress"]

        def run(self):
            self.progress()
            assert not queue.reap_expired(engine).requeued
            return CollectResult(row.slug, "ok", NIGHT, NIGHT, VisitStats())

    monkeypatch.setattr(archive, "WebCollector", Visit)
    assert archive.work_archive(engine, settings=settings, now=NIGHT, spare_quota=True) == 1
    assert len(renewed) == 1
    old, fresh = renewed[0]
    assert old.job_id == fresh.job_id and old.lease_token == fresh.lease_token
    assert fresh.lease_until > old.lease_until
    with Session(engine) as session:
        assert session.scalar(select(Job.state)) == JobState.DONE
        assert session.scalar(select(Job.attempts)) == 1
