"""Job queue: idempotent enqueue, SKIP LOCKED leases, fencing, retries, reaper."""

from __future__ import annotations

import threading
import time
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from mi.db import queue
from mi.db.events import record_event
from mi.db.models import JobState
from mi.db.queue import LeaseLost

pytestmark = pytest.mark.db


def job_row(engine: Engine, job_id: uuid.UUID) -> dict:
    with engine.connect() as conn:
        return dict(
            conn.execute(text("SELECT * FROM jobs WHERE id = :id"), {"id": job_id}).mappings().one()
        )


def attempts(engine: Engine, job_id: uuid.UUID) -> list[dict]:
    with engine.connect() as conn:
        return [
            dict(r)
            for r in conn.execute(
                text("SELECT * FROM job_attempts WHERE job_id = :id ORDER BY attempt_no"),
                {"id": job_id},
            ).mappings()
        ]


def expire(engine: Engine, job_id: uuid.UUID) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET lease_until = now() - interval '1 second' WHERE id = :id"),
            {"id": job_id},
        )


# --- enqueue ---------------------------------------------------------------------------------


def test_enqueue_is_idempotent(clean_jobs: Engine) -> None:
    first = queue.enqueue(clean_jobs, "triage", {"doc": "a"}, idempotency_key="triage:a")
    again = queue.enqueue(clean_jobs, "triage", {"doc": "other"}, idempotency_key="triage:a")
    assert first.created and not again.created
    assert again.job_id == first.job_id
    row = job_row(clean_jobs, first.job_id)
    assert row["payload"] == {"doc": "a"}
    assert row["state"] == "queued" and row["attempts"] == 0
    assert first.job_id.version == 7


def test_enqueue_default_key_from_kind_and_payload(clean_jobs: Engine) -> None:
    a = queue.enqueue(clean_jobs, "triage", {"doc": 1, "x": [1, 2]})
    b = queue.enqueue(clean_jobs, "triage", {"x": [1, 2], "doc": 1})  # key order irrelevant
    c = queue.enqueue(clean_jobs, "extract", {"doc": 1, "x": [1, 2]})
    assert a.job_id == b.job_id and not b.created
    assert c.created and c.job_id != a.job_id
    assert queue.default_idempotency_key("k", None) == queue.default_idempotency_key("k", {})


def test_enqueue_is_idempotent_even_after_done(clean_jobs: Engine) -> None:
    r = queue.enqueue(clean_jobs, "k", idempotency_key="once")
    held = queue.lease(clean_jobs, "w")
    assert held is not None
    queue.complete(clean_jobs, held)
    assert queue.enqueue(clean_jobs, "k", idempotency_key="once") == queue.EnqueueResult(
        r.job_id, False
    )
    assert queue.lease(clean_jobs, "w") is None


def test_enqueue_concurrently_creates_one_job(clean_jobs: Engine) -> None:
    barrier = threading.Barrier(8)
    results: list[queue.EnqueueResult] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        r = queue.enqueue(clean_jobs, "k", idempotency_key="race")
        with lock:
            results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({r.job_id for r in results}) == 1
    assert sum(r.created for r in results) == 1


def test_enqueue_inside_caller_transaction_rolls_back(clean_jobs: Engine) -> None:
    with Session(clean_jobs) as s:
        queue.enqueue(s, "k", idempotency_key="tx")
        s.rollback()
    assert queue.lease(clean_jobs, "w") is None
    with Session(clean_jobs) as s:
        queue.enqueue(s, "k", idempotency_key="tx")
        s.commit()
    assert queue.lease(clean_jobs, "w") is not None


def test_enqueue_validates(clean_jobs: Engine) -> None:
    with pytest.raises(ValueError):
        queue.enqueue(clean_jobs, "")
    with pytest.raises(ValueError):
        queue.enqueue(clean_jobs, "k", max_attempts=0)


# --- lease / complete ------------------------------------------------------------------------


def test_lease_complete_records_attempt(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "triage", {"doc": "a"})
    held = queue.lease(clean_jobs, "worker-1", lease_seconds=60)
    assert held is not None
    assert held.job_id == job.job_id and held.kind == "triage" and held.payload == {"doc": "a"}
    assert held.attempt_no == 1 and held.worker_id == "worker-1"
    row = job_row(clean_jobs, job.job_id)
    assert row["state"] == "leased" and row["leased_by"] == "worker-1"
    assert row["lease_token"] == held.lease_token
    assert row["lease_until"] > datetime.now(UTC) + timedelta(seconds=30)
    [att] = attempts(clean_jobs, job.job_id)
    assert att["outcome"] == "running" and att["worker_id"] == "worker-1"
    assert att["lease_token"] == held.lease_token

    queue.complete(clean_jobs, held, {"ok": True})
    row = job_row(clean_jobs, job.job_id)
    assert row["state"] == "done" and row["result"] == {"ok": True}
    assert row["lease_token"] is None and row["finished_at"] is not None
    [att] = attempts(clean_jobs, job.job_id)
    assert att["outcome"] == "done" and att["finished_at"] is not None
    with pytest.raises(LeaseLost):
        queue.complete(clean_jobs, held)


def test_lease_order_priority_then_run_after(clean_jobs: Engine) -> None:
    now = datetime.now(UTC)
    low = queue.enqueue(clean_jobs, "k", idempotency_key="low", run_after=now - timedelta(hours=2))
    high = queue.enqueue(clean_jobs, "k", idempotency_key="high", priority=10)
    old = queue.enqueue(clean_jobs, "k", idempotency_key="old", run_after=now - timedelta(hours=3))
    future = queue.enqueue(
        clean_jobs, "k", idempotency_key="future", run_after=now + timedelta(hours=1)
    )
    got = [queue.lease(clean_jobs, "w") for _ in range(4)]
    assert [g.job_id if g else None for g in got] == [high.job_id, old.job_id, low.job_id, None]
    assert job_row(clean_jobs, future.job_id)["state"] == "queued"


def test_lease_minimum_priority_leaves_background_jobs_queued(clean_jobs: Engine) -> None:
    background = queue.enqueue(clean_jobs, "extract.triage", {"n": "background"}, priority=-100)
    foreground = queue.enqueue(clean_jobs, "extract.triage", {"n": "foreground"}, priority=0)
    assert job_row(clean_jobs, foreground.job_id)["priority"] == 0
    with clean_jobs.connect() as conn:
        assert (
            conn.execute(
                text(
                    "SELECT count(*) FROM jobs WHERE state='queued' AND priority >= -99 AND run_after <= now()"
                )
            ).scalar_one()
            == 1
        )
    held = queue.lease(clean_jobs, "foreground", minimum_priority=-99)
    assert held is not None and held.job_id == foreground.job_id
    assert job_row(clean_jobs, background.job_id)["state"] == "queued"


def test_lease_filters_by_kind(clean_jobs: Engine) -> None:
    a = queue.enqueue(clean_jobs, "triage", idempotency_key="a")
    b = queue.enqueue(clean_jobs, "extract", idempotency_key="b")
    assert queue.lease(clean_jobs, "w", kinds=["nothing"]) is None
    got = queue.lease(clean_jobs, "w", kinds=["extract"])
    assert got is not None and got.job_id == b.job_id
    got = queue.lease(clean_jobs, "w", kinds=["triage", "extract"])
    assert got is not None and got.job_id == a.job_id


def test_lease_batch(clean_jobs: Engine) -> None:
    ids = {queue.enqueue(clean_jobs, "k", {"i": i}).job_id for i in range(5)}
    batch = queue.lease_batch(clean_jobs, "w", limit=3)
    rest = queue.lease_batch(clean_jobs, "w", limit=10)
    assert len(batch) == 3 and len(rest) == 2
    assert {h.job_id for h in batch + rest} == ids
    assert len({h.lease_token for h in batch + rest}) == 5


def test_lease_skips_locked_rows_without_blocking(clean_jobs: Engine) -> None:
    """A row locked by another transaction (e.g. a worker mid-lease) is skipped, not waited on."""
    first = queue.enqueue(clean_jobs, "k", idempotency_key="first", priority=1)
    second = queue.enqueue(clean_jobs, "k", idempotency_key="second")
    with clean_jobs.connect() as other:
        tx = other.begin()
        other.execute(text("SELECT id FROM jobs WHERE id = :id FOR UPDATE"), {"id": first.job_id})
        with clean_jobs.connect() as conn, conn.begin():
            conn.execute(text("SET LOCAL statement_timeout = '5s'"))
            got = queue.lease(conn, "w2")
        assert got is not None and got.job_id == second.job_id
        tx.rollback()
    got = queue.lease(clean_jobs, "w1")
    assert got is not None and got.job_id == first.job_id


def test_uncommitted_lease_is_invisible_to_other_workers(clean_jobs: Engine) -> None:
    a = queue.enqueue(clean_jobs, "k", idempotency_key="a", priority=1)
    b = queue.enqueue(clean_jobs, "k", idempotency_key="b")
    with clean_jobs.connect() as conn1:
        tx = conn1.begin()
        h1 = queue.lease(conn1, "w1", reap=False)
        h2 = queue.lease(clean_jobs, "w2")
        assert h1 is not None and h2 is not None
        assert {h1.job_id, h2.job_id} == {a.job_id, b.job_id}
        tx.commit()


@pytest.mark.parametrize("workers", [2, 8])
def test_concurrent_workers_never_lease_the_same_job(clean_jobs: Engine, workers: int) -> None:
    n_jobs = 300
    job_ids = {queue.enqueue(clean_jobs, "k", {"i": i}).job_id for i in range(n_jobs)}
    barrier = threading.Barrier(workers)
    leased: list[uuid.UUID] = []
    lock = threading.Lock()
    errors: list[BaseException] = []

    def worker(name: str) -> None:
        try:
            barrier.wait()
            while True:
                held = queue.lease(clean_jobs, name, lease_seconds=600)
                if held is None:
                    return
                with lock:
                    leased.append(held.job_id)
                queue.complete(clean_jobs, held)
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert not errors, errors
    dupes = [j for j, c in Counter(leased).items() if c > 1]
    assert dupes == []
    assert set(leased) == job_ids
    with clean_jobs.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM job_attempts")).scalar_one() == n_jobs
        assert (
            conn.execute(text("SELECT count(*) FROM jobs WHERE state = 'done'")).scalar_one()
            == n_jobs
        )
        per_worker = conn.execute(
            text("SELECT count(DISTINCT worker_id) FROM job_attempts")
        ).scalar_one()
    assert per_worker >= 2  # real contention happened


def test_concurrent_batch_leases_are_disjoint(clean_jobs: Engine) -> None:
    for i in range(200):
        queue.enqueue(clean_jobs, "k", {"i": i})
    barrier = threading.Barrier(4)
    out: list[list[queue.Lease]] = []
    lock = threading.Lock()

    def worker(name: str) -> None:
        barrier.wait()
        got = queue.lease_batch(clean_jobs, name, limit=60)
        with lock:
            out.append(got)

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ids = [h.job_id for batch in out for h in batch]
    assert len(ids) == len(set(ids)) == 200


# --- fail / block / requeue --------------------------------------------------------------------


def test_fail_retries_with_backoff_then_fails(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k", max_attempts=2)
    held = queue.lease(clean_jobs, "w")
    assert held is not None
    before = datetime.now(UTC)
    state = queue.fail(clean_jobs, held, "boom", backoff_base_seconds=120)
    assert state is JobState.QUEUED
    row = job_row(clean_jobs, job.job_id)
    assert row["state"] == "queued" and row["last_error"] == "boom"
    assert row["run_after"] >= before + timedelta(seconds=110)
    assert queue.lease(clean_jobs, "w") is None  # backoff not elapsed
    with clean_jobs.begin() as conn:
        conn.execute(text("UPDATE jobs SET run_after = now() WHERE id = :id"), {"id": job.job_id})
    held2 = queue.lease(clean_jobs, "w")
    assert held2 is not None and held2.attempt_no == 2
    assert queue.fail(clean_jobs, held2, "boom again") is JobState.FAILED
    row = job_row(clean_jobs, job.job_id)
    assert row["state"] == "failed" and row["finished_at"] is not None
    outcomes = [
        (a["attempt_no"], a["outcome"], a["error"]) for a in attempts(clean_jobs, job.job_id)
    ]
    assert outcomes == [(1, "failed", "boom"), (2, "failed", "boom again")]
    with pytest.raises(LeaseLost):
        queue.fail(clean_jobs, held2, "late")


def test_fail_without_retry_is_terminal(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k", max_attempts=5)
    held = queue.lease(clean_jobs, "w")
    assert held is not None
    assert queue.fail(clean_jobs, held, "bad input", retry=False) is JobState.FAILED
    assert job_row(clean_jobs, job.job_id)["state"] == "failed"


def test_block_and_requeue(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k")
    held = queue.lease(clean_jobs, "w")
    assert held is not None
    queue.block(clean_jobs, held, "AUTH_EXPIRED claude")
    row = job_row(clean_jobs, job.job_id)
    assert row["state"] == "blocked" and row["last_error"] == "AUTH_EXPIRED claude"
    assert attempts(clean_jobs, job.job_id)[0]["outcome"] == "blocked"
    assert queue.lease(clean_jobs, "w") is None  # blocked jobs are not leased
    with pytest.raises(LeaseLost):
        queue.block(clean_jobs, held, "again")
    assert queue.requeue(clean_jobs, job.job_id)
    held2 = queue.lease(clean_jobs, "w")
    assert held2 is not None and held2.attempt_no == 2
    queue.complete(clean_jobs, held2)
    assert not queue.requeue(clean_jobs, job.job_id)  # done jobs stay done


def test_requeue_failed_job_gets_another_attempt(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k", max_attempts=1)
    held = queue.lease(clean_jobs, "w")
    assert held is not None
    assert queue.fail(clean_jobs, held, "x") is JobState.FAILED
    assert queue.requeue(clean_jobs, job.job_id)
    held2 = queue.lease(clean_jobs, "w")
    assert held2 is not None and held2.attempt_no == 2
    assert queue.fail(clean_jobs, held2, "y") is JobState.FAILED
    assert queue.requeue(clean_jobs, job.job_id, reset_attempts=True)
    row = job_row(clean_jobs, job.job_id)
    assert row["attempts"] == 0 and row["state"] == "queued"


def test_lease_after_reset_attempts_keeps_attempt_numbers_monotonic(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k", max_attempts=2)
    for n in (1, 2):
        held = queue.lease(clean_jobs, "w")
        assert held is not None and held.attempt_no == n
        queue.fail(clean_jobs, held, f"e{n}", backoff_base_seconds=0)
    assert job_row(clean_jobs, job.job_id)["state"] == "failed"
    assert queue.requeue(clean_jobs, job.job_id, reset_attempts=True)

    # the attempt counter restarts, attempt numbers do not (no clash with records 1 and 2)
    for n in (3, 4):
        held = queue.lease(clean_jobs, "w")
        assert held is not None and held.attempt_no == n
        assert job_row(clean_jobs, job.job_id)["attempts"] == n - 2
        queue.fail(clean_jobs, held, f"e{n}", backoff_base_seconds=0)
    assert job_row(clean_jobs, job.job_id)["state"] == "failed"  # fresh budget of 2 used up
    assert [(a["attempt_no"], a["error"]) for a in attempts(clean_jobs, job.job_id)] == [
        (1, "e1"), (2, "e2"), (3, "e3"), (4, "e4"),
    ]  # fmt: skip


# --- expiry, reaper, fencing -------------------------------------------------------------------


def test_reaper_requeues_expired_lease_and_fences_old_holder(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k", max_attempts=3)
    stale = queue.lease(clean_jobs, "dead-worker", lease_seconds=60)
    assert stale is not None
    assert queue.reap_expired(clean_jobs) == queue.ReapResult((), ())  # not expired yet
    expire(clean_jobs, job.job_id)
    result = queue.reap_expired(clean_jobs, backoff_base_seconds=0)
    assert result.requeued == (job.job_id,) and result.failed == ()
    row = job_row(clean_jobs, job.job_id)
    assert row["state"] == "queued" and "lease expired" in row["last_error"]
    [att] = attempts(clean_jobs, job.job_id)
    assert att["outcome"] == "expired" and att["finished_at"] is not None

    fresh = queue.lease(clean_jobs, "live-worker")
    assert fresh is not None and fresh.attempt_no == 2
    for op in (
        lambda: queue.complete(clean_jobs, stale),
        lambda: queue.fail(clean_jobs, stale, "x"),
        lambda: queue.block(clean_jobs, stale, "x"),
        lambda: queue.extend_lease(clean_jobs, stale),
    ):
        with pytest.raises(LeaseLost):
            op()
    queue.complete(clean_jobs, fresh)
    assert job_row(clean_jobs, job.job_id)["state"] == "done"


def test_reaper_fails_job_out_of_attempts(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k", max_attempts=1)
    held = queue.lease(clean_jobs, "w")
    assert held is not None
    expire(clean_jobs, job.job_id)
    assert queue.reap_expired(clean_jobs).failed == (job.job_id,)
    row = job_row(clean_jobs, job.job_id)
    assert row["state"] == "failed" and row["finished_at"] is not None


def test_short_lease_expires_and_is_reaped(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k")
    first = queue.lease(clean_jobs, "w1", lease_seconds=0.2)
    assert first is not None
    assert queue.lease(clean_jobs, "w2") is None
    time.sleep(0.5)
    queue.reap_expired(clean_jobs, backoff_base_seconds=0)
    second = queue.lease(clean_jobs, "w2")
    assert second is not None and second.job_id == job.job_id and second.attempt_no == 2


def test_lease_with_reap_reclaims_without_separate_reaper(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k")
    first = queue.lease(clean_jobs, "w1", lease_seconds=60)
    assert first is not None
    expire(clean_jobs, job.job_id)
    # reaped by lease(); default backoff then delays it, so push run_after back
    assert queue.lease(clean_jobs, "w2") is None
    assert job_row(clean_jobs, job.job_id)["state"] == "queued"
    with clean_jobs.begin() as conn:
        conn.execute(text("UPDATE jobs SET run_after = now() WHERE id = :id"), {"id": job.job_id})
    second = queue.lease(clean_jobs, "w2")
    assert second is not None and second.attempt_no == 2


def test_extend_lease_prevents_reaping(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k")
    held = queue.lease(clean_jobs, "w", lease_seconds=1)
    assert held is not None
    extended = queue.extend_lease(clean_jobs, held, lease_seconds=600)
    assert extended.lease_until > held.lease_until
    assert extended.lease_token == held.lease_token
    time.sleep(1.2)
    assert queue.reap_expired(clean_jobs) == queue.ReapResult((), ())
    assert attempts(clean_jobs, job.job_id)[0]["lease_until"] == extended.lease_until
    queue.complete(clean_jobs, extended)


def test_complete_atomic_with_caller_writes(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k")
    held = queue.lease(clean_jobs, "w")
    assert held is not None
    with Session(clean_jobs) as s:
        record_event(s, "job.work", entity_type="job", entity_id=held.job_id)
        queue.complete(s, held)
        s.rollback()  # work failed after all: neither the event nor completion persist
    assert job_row(clean_jobs, job.job_id)["state"] == "leased"
    with Session(clean_jobs) as s:
        ev = record_event(s, "job.work", entity_type="job", entity_id=held.job_id, payload={"n": 1})
        queue.complete(s, held)
        s.commit()
    assert job_row(clean_jobs, job.job_id)["state"] == "done"
    with clean_jobs.connect() as conn:
        row = conn.execute(text("SELECT * FROM events WHERE id = :id"), {"id": ev}).mappings().one()
    assert row["entity_id"] == str(held.job_id) and row["payload"] == {"n": 1}
    assert ev.version == 7


def test_lease_validates_arguments(clean_jobs: Engine) -> None:
    with pytest.raises(ValueError):
        queue.lease(clean_jobs, "")
    with pytest.raises(ValueError):
        queue.lease_batch(clean_jobs, "w", limit=0)
    with pytest.raises(ValueError):
        queue.lease(clean_jobs, "w", lease_seconds=0)


def test_jobs_lease_fields_constraint(clean_jobs: Engine) -> None:
    job = queue.enqueue(clean_jobs, "k")
    with pytest.raises(Exception, match="lease_fields"), clean_jobs.begin() as conn:
        conn.execute(text("UPDATE jobs SET state = 'leased' WHERE id = :id"), {"id": job.job_id})
