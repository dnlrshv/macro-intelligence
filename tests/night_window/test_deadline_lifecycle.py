"""The host deadline includes preparation, cleanup, checkpoint I/O and forced recovery."""

import time
from datetime import timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.collectors.scheduler import schedule_day, work
from mi.core.ids import sha256_text
from mi.db import queue
from mi.db.models import AttemptOutcome, Document, Job, JobAttempt, JobState, Source
from mi.extraction import pipeline
from mi.ops.window import WindowExpired
from tests.night_window.test_lifecycle import NIGHT, source

pytestmark = pytest.mark.db


def near_cutoff(clock, monkeypatch, grace=1.0):
    clock[0] = NIGHT.replace(hour=5, minute=59, second=59, microsecond=999000)
    monkeypatch.setenv("MI_WINDOW_GRACE_SECONDS", str(grace))


def test_grace_includes_owned_collector_cleanup(engine, clock, settings, monkeypatch):
    from mi.collectors import web

    source(engine)
    clock[0] = NIGHT
    schedule_day(engine, enabled_kinds=["web"])
    near_cutoff(clock, monkeypatch)
    calls = []

    class Client:
        def get(self, *args, **kwargs):
            calls.append("get")
            time.sleep(2)

        def close(self):
            calls.append("close")
            time.sleep(1.5)

    monkeypatch.setattr(web, "build_fetcher", lambda *args: Client())
    started = time.monotonic()
    result = work(engine, settings=settings)
    assert time.monotonic() - started < 1.2
    assert calls == ["get", "close"]
    assert not result.results
    with Session(engine) as session:
        assert session.scalar(select(Job.state)) == JobState.QUEUED
        assert session.scalar(select(Job.attempts)) == 0
        assert session.scalar(select(JobAttempt.outcome)) == AttemptOutcome.DEFERRED


def test_extraction_preparation_is_inside_deadline(engine, clock, monkeypatch):
    row = source(engine)
    with Session(engine) as session, session.begin():
        session.add(
            Document(
                source_id=row.id,
                title="Preparation",
                clean_text="Preparation content",
                text_sha256=sha256_text("Preparation content"),
                available_at=NIGHT,
            )
        )
    pipeline.enqueue_documents(engine, "triage", now=NIGHT)
    near_cutoff(clock, monkeypatch)
    entered = []

    def slow_document(*args, **kwargs):
        entered.append(True)
        time.sleep(1.5)
        clock[0] = NIGHT.replace(hour=6, minute=10)
        pytest.fail("preparation ran past the host deadline")

    monkeypatch.setattr(pipeline, "_document", slow_document)
    started = time.monotonic()
    result = pipeline.run_jobs(engine, "triage", now=clock[0])
    assert time.monotonic() - started < 1.2
    assert entered and result.completed == result.failed == 0
    with Session(engine) as session:
        assert session.scalar(select(Job.state)) == JobState.QUEUED
        assert session.scalar(select(Job.attempts)) == 0
        assert session.scalar(select(JobAttempt.outcome)) == AttemptOutcome.DEFERRED


def test_stalled_checkpoint_is_killed_and_next_window_recovers_once(
    engine, clock, settings, monkeypatch
):
    import signal
    import subprocess
    import sys

    from mi.collectors.web import CollectResult, VisitStats
    from tests.night_window.test_lifecycle import ready

    first, second = source(engine), source(engine)
    clock[0] = NIGHT
    schedule_day(engine, enabled_kinds=["web"])
    near_cutoff(clock, monkeypatch, grace=1.0)
    with Session(engine) as session:
        # equal-tier, never-visited web jobs lease oldest source first (not by job id)
        first_source = str(session.scalar(select(Source.id).order_by(Source.created_at).limit(1)))
        if str(first.id) != first_source:
            first, second = second, first
    code = """
import socket
import sys
import time
import uuid
from datetime import datetime
import httpx
from mi.collectors import scheduler
from mi.collectors.web import CollectResult, VisitStats
from mi.core.settings import Settings
from mi.db import queue
from mi.db.engine import make_engine
from mi.ops import window

moment = datetime.fromisoformat(sys.argv[3])
window.utc_now = scheduler.utc_now = lambda: moment
engine = make_engine(sys.argv[1])
first = uuid.UUID(sys.argv[2])
def no_network(*args, **kwargs):
    raise AssertionError('unexpected network in deadline regression')
socket.socket.connect = httpx.Client.send = no_network

def visit(ref):
    if ref.id == first:
        return CollectResult(ref.slug, 'ok', moment, moment, VisitStats())
    raise window.WindowExpired()

queue_defer = queue.defer
def stalled_defer(bind, held, until):
    time.sleep(1.5)
    queue_defer(bind, held, until)
queue.defer = stalled_defer
print('starting', flush=True)
scheduler.work(engine, settings=Settings(), runners={'web': visit}, client_factory=lambda _: None)
"""
    process = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            engine.url.render_as_string(hide_password=False),
            str(first.id),
            clock[0].isoformat(),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "starting"
        started = time.monotonic()
        _, stderr = process.communicate(timeout=8 * 60 * 60)
        assert process.returncode == -signal.SIGKILL, stderr
        assert time.monotonic() - started < 1.5
        with Session(engine) as session:
            job = session.scalar(select(Job).where(Job.state == JobState.LEASED))
            attempt = session.scalar(
                select(JobAttempt).where(JobAttempt.lease_token == job.lease_token)
            )
            held = queue.Lease(
                job.id,
                job.kind,
                job.payload,
                job.idempotency_key,
                attempt.attempt_no,
                job.max_attempts,
                job.lease_token,
                job.lease_until,
                job.leased_by,
            )
        with Session(engine) as session:
            assert session.get(Job, held.job_id).state == JobState.LEASED
            assert session.scalar(select(Job.state).where(Job.id != held.job_id)) == JobState.DONE
        clock[0] = NIGHT + timedelta(days=1)
        assert queue.reap_expired(engine).requeued == (held.job_id,)
        with pytest.raises(queue.LeaseLost):
            queue.complete(engine, held)
        with Session(engine) as session:
            job = session.get(Job, held.job_id)
            assert job.state == JobState.QUEUED and job.attempts == 0
            assert job.window_deferred_until == job.run_after
            assert (
                session.scalar(
                    select(JobAttempt.outcome).where(JobAttempt.lease_token == held.lease_token)
                )
                == AttemptOutcome.DEFERRED
            )
        ready(engine)
        calls = []

        def resume(ref):
            calls.append(ref.id)
            return CollectResult(ref.slug, "ok", clock[0], clock[0], VisitStats())

        work(engine, settings=settings, runners={"web": resume}, client_factory=lambda _: None)
        assert calls == [second.id]
        assert not work(
            engine, settings=settings, runners={"web": resume}, client_factory=lambda _: None
        ).results
        assert calls == [second.id]
        with Session(engine) as session:
            assert session.get(Job, held.job_id).state == JobState.DONE
            assert list(
                session.scalars(
                    select(JobAttempt.attempt_no)
                    .where(JobAttempt.job_id == held.job_id)
                    .order_by(JobAttempt.attempt_no)
                )
            ) == [1, 2]
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_outer_shared_client_close_is_still_inside_deadline(engine, clock, settings, monkeypatch):
    from mi.collectors import scheduler
    from mi.collectors.web import CollectResult, VisitStats

    source(engine, "rss")
    clock[0] = NIGHT
    schedule_day(engine, enabled_kinds=["rss"])
    near_cutoff(clock, monkeypatch)
    closed = []

    class Client:
        def close(self):
            closed.append(True)
            time.sleep(2)

    monkeypatch.setattr(scheduler, "PoliteClient", lambda **kwargs: Client())
    started = time.monotonic()
    with pytest.raises(WindowExpired):
        work(
            engine,
            settings=settings,
            enabled_kinds=["rss"],
            runners={
                "rss": lambda ref: CollectResult(ref.slug, "ok", clock[0], clock[0], VisitStats())
            },
        )
    assert closed and time.monotonic() - started < 1.2
    with Session(engine) as session:
        assert session.scalar(select(Job.state)) == JobState.DONE


def test_expiry_after_completion_keeps_done_job_and_attempt(engine, clock, settings, monkeypatch):
    from mi.collectors.web import CollectResult, VisitStats

    source(engine)
    clock[0] = NIGHT
    schedule_day(engine, enabled_kinds=["web"])
    complete = queue.complete

    def expire_after_commit(*args, **kwargs):
        complete(*args, **kwargs)
        raise WindowExpired()

    monkeypatch.setattr(queue, "complete", expire_after_commit)
    report = work(
        engine,
        settings=settings,
        runners={
            "web": lambda ref: CollectResult(ref.slug, "ok", clock[0], clock[0], VisitStats())
        },
        client_factory=lambda _: None,
    )
    assert len(report.results) == 1
    with Session(engine) as session:
        assert session.scalar(select(Job.state)) == JobState.DONE
        assert session.scalar(select(Job.attempts)) == 1
        assert session.scalar(select(JobAttempt.outcome)) == AttemptOutcome.DONE


def test_direct_collection_also_bounds_shared_cleanup_after_capture(
    engine, clock, settings, monkeypatch
):
    from sqlalchemy import func

    from mi.collectors import scheduler
    from tests.night_window.test_light_polling import RecordedClient

    row = source(engine, "rss", request_delay_seconds=0)
    near_cutoff(clock, monkeypatch)
    closed = []

    class Client(RecordedClient):
        def close(self):
            closed.append(True)
            time.sleep(2)

    monkeypatch.setattr(scheduler, "PoliteClient", lambda **kwargs: Client())
    started = time.monotonic()
    with pytest.raises(WindowExpired):
        scheduler.collect_now(engine, [row.slug], settings=settings)
    assert closed and time.monotonic() - started < 1.2
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 1
