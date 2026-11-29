"""Shared queue/server guards remain recoverable when graceful checkpointing fails."""

import pytest
from sqlalchemy import text

from mi.db import queue
from mi.ops.window import execution_budget, runtime_window
from tests.night_window.test_lifecycle import NIGHT

pytestmark = pytest.mark.db


def test_window_caps_leases_and_heartbeats_and_reaps_without_spending_last_retry(engine, clock):
    clock[0] = NIGHT
    queued = queue.enqueue(engine, "collect.web", {}, max_attempts=1)
    expected = runtime_window().next_start(clock[0])
    with execution_budget(1):
        held = queue.lease(engine, "window-test", lease_seconds=8 * 3600)
        renewed = queue.extend_lease(engine, held, 8 * 3600)
        assert renewed.lease_token == held.lease_token
        with engine.connect() as conn:
            seconds, recovery = conn.execute(
                text(
                    "SELECT extract(epoch FROM lease_until - clock_timestamp()), window_deferred_until "
                    "FROM jobs WHERE id=:id"
                ),
                {"id": queued.job_id},
            ).one()
            assert 0 < seconds <= 1
            assert recovery == expected
    # Simulate a killed owner after the absolute deadline, without another real sleep.
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET lease_until=now()-interval '1 second' WHERE id=:id"),
            {"id": queued.job_id},
        )
    result = queue.reap_expired(engine)
    assert result.requeued == (queued.job_id,) and not result.failed
    with engine.connect() as conn:
        job = conn.execute(
            text("SELECT state, attempts, run_after FROM jobs WHERE id=:id"), {"id": queued.job_id}
        ).one()
        assert job.state == "queued" and job.attempts == 0 and job.run_after == expected
        assert (
            conn.execute(
                text("SELECT outcome FROM job_attempts WHERE lease_token=:token"),
                {"token": held.lease_token},
            ).scalar_one()
            == "deferred"
        )
    with pytest.raises(queue.LeaseLost):
        queue.complete(engine, held)
    with pytest.raises(queue.LeaseLost):
        queue.extend_lease(engine, renewed)


def test_query_budget_supports_server_cursors_and_resets_after_transaction(engine, clock):
    clock[0] = NIGHT
    with engine.connect() as conn:
        before = conn.execute(text("SHOW statement_timeout")).scalar_one()
    with execution_budget(1), engine.connect() as conn:
        result = conn.execution_options(stream_results=True).execute(text("SELECT 42"))
        assert result.scalar_one() == 42
        seconds = conn.execute(
            text("SELECT extract(epoch FROM current_setting('statement_timeout')::interval)")
        ).scalar_one()
        assert 0 < seconds <= 1
    with engine.connect() as conn:
        assert conn.execute(text("SHOW statement_timeout")).scalar_one() == before


def test_forced_archive_checkpoint_restores_range_and_resumes_same_job(
    engine, clock, settings, monkeypatch
):
    from datetime import date, timedelta

    from mi.backfill import archive
    from mi.collectors.web import CollectResult, VisitStats
    from tests.night_window.test_lifecycle import ready, source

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
    with execution_budget(1):
        held = queue.lease(engine, "forced-archive", kinds=["backfill.archive"])
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE backfill_ranges SET state='running' WHERE id::text=:id"),
                {"id": held.payload["range_id"]},
            )
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET lease_until=now()-interval '1 second' WHERE id=:id"),
            {"id": held.job_id},
        )
    assert queue.reap_expired(engine).requeued == (held.job_id,)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT state FROM backfill_ranges")).scalar_one() == "queued"
    clock[0] = NIGHT + timedelta(days=1)
    ready(engine)
    calls = []

    class Visit:
        def __init__(self, *args, **kwargs):
            pass

        def run(self):
            calls.append(True)
            return CollectResult(row.slug, "ok", clock[0], clock[0], VisitStats())

    monkeypatch.setattr(archive, "WebCollector", Visit)
    assert archive.work_archive(engine, settings=settings, now=clock[0], spare_quota=True) == 1
    assert archive.work_archive(engine, settings=settings, now=clock[0], spare_quota=True) == 0
    assert calls == [True]
    with engine.connect() as conn:
        assert conn.execute(text("SELECT state FROM backfill_ranges")).scalar_one() == "done"
        job = conn.execute(text("SELECT id,state,attempts FROM jobs")).one()
        assert job.id == held.job_id and job.state == "done" and job.attempts == 1


def test_window_query_cap_preserves_stricter_existing_server_limits(engine, clock):
    clock[0] = NIGHT
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL statement_timeout='100ms'"))
        conn.execute(text("SET LOCAL idle_in_transaction_session_timeout='800ms'"))
        with execution_budget(1):
            query, idle = conn.execute(
                text(
                    "SELECT extract(epoch FROM current_setting('statement_timeout')::interval), "
                    "extract(epoch FROM current_setting('idle_in_transaction_session_timeout')::interval)"
                )
            ).one()
            assert float(query) <= 0.1
            assert float(idle) <= 0.8
