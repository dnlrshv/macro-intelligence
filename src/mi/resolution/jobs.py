"""Queue entry points for schedulers; queue leases retain normal retry/audit behavior."""

from __future__ import annotations

from dataclasses import asdict

from sqlalchemy import Engine

from mi.db import queue
from mi.resolution.data import json_value
from mi.resolution.engine import resolve
from mi.resolution.leaderboard import build_leaderboard
from mi.scoring import DEFAULT_POLICY, ScoringPolicy
from mi.scoring.timestamps import utc_instant

JOB_KINDS = ("resolution.resolve", "resolution.leaderboard")


def enqueue(
    engine: Engine, kind: str, *, as_of: object, policy: ScoringPolicy = DEFAULT_POLICY
) -> queue.EnqueueResult:
    if kind not in JOB_KINDS:
        raise ValueError(f"unknown resolution job kind: {kind}")
    return queue.enqueue(
        engine,
        kind,
        {"as_of": utc_instant(as_of, "as_of").isoformat(), "policy": json_value(policy.as_dict())},
        max_attempts=200,
    )


def run_job(engine: Engine, kind: str, payload: dict) -> dict:
    if kind not in JOB_KINDS:
        raise ValueError(f"unknown resolution job kind: {kind}")
    runner = resolve if kind == "resolution.resolve" else build_leaderboard
    policy = ScoringPolicy(**payload.get("policy", DEFAULT_POLICY.as_dict()))
    return asdict(runner(engine, as_of=payload["as_of"], policy=policy))


def work_one(engine: Engine, kind: str, *, worker_id: str = "mi-resolution") -> bool:
    """Process one queued job. Errors are recorded, retried by the queue, and propagated."""
    if kind not in JOB_KINDS:
        raise ValueError(f"unknown resolution job kind: {kind}")
    held = queue.lease(engine, kinds=[kind], worker_id=worker_id, lease_seconds=8 * 60 * 60)
    if held is None:
        return False
    try:
        result = run_job(engine, held.kind, held.payload)
    except Exception as exc:
        queue.fail(engine, held, f"{type(exc).__name__}: resolution job failed")
        raise
    queue.complete(engine, held, result)
    return True
