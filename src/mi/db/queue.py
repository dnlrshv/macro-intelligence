"""Postgres job queue: idempotent enqueue, SKIP LOCKED leases, attempt records, reaper.

Lifecycle::

    enqueue -> queued --lease--> leased --complete--> done
                 ^                  |---fail(retry, attempts left)--> queued (after backoff)
                 |                  |---fail(no retry / attempts used up)--> failed
                 |                  |---block--> blocked   (needs attention, e.g. auth expired)
                 +---reap (lease expired, attempts left)---+   (attempts used up -> failed)

Every lease writes a ``job_attempts`` row; its outcome is set when the attempt ends.
``jobs.attempts`` counts attempts against ``max_attempts`` (and drives backoff); a
``requeue(reset_attempts=True)`` sets it back to 0. ``attempt_no`` is separate and
monotonic per job (one past the highest recorded attempt), so it never repeats.
A lease is fenced by its ``lease_token``: once a lease was reaped (or the job moved on),
``complete``/``fail``/``block``/``extend_lease`` with the old token raise :class:`LeaseLost`.

Each function takes an ``Engine`` (runs and commits its own transaction), a ``Connection``
or a ``Session`` (runs inside the caller's transaction, so e.g. ``complete`` can commit
atomically with the job's own writes; the caller commits).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from sqlalchemy import Connection, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.types import Text

from mi.core.ids import uuid7
from mi.db.engine import Bind, connection_for
from mi.db.models import JobState

DEFAULT_LEASE_SECONDS = 300
DEFAULT_MAX_ATTEMPTS = 5
BACKOFF_BASE_SECONDS = 30
BACKOFF_MAX_SECONDS = 3600


class LeaseLost(RuntimeError):
    """The lease expired and was reclaimed, or the job is no longer leased with this token."""


@dataclass(frozen=True)
class EnqueueResult:
    job_id: uuid.UUID
    created: bool


@dataclass(frozen=True)
class Lease:
    job_id: uuid.UUID
    kind: str
    payload: dict[str, Any]
    idempotency_key: str
    attempt_no: int
    max_attempts: int
    lease_token: uuid.UUID
    lease_until: datetime
    worker_id: str


@dataclass(frozen=True)
class ReapResult:
    requeued: tuple[uuid.UUID, ...]
    failed: tuple[uuid.UUID, ...]


def default_idempotency_key(kind: str, payload: dict[str, Any] | None) -> str:
    """``<kind>:<sha256 of canonical JSON payload>``."""
    canonical = json.dumps(payload or {}, sort_keys=True, separators=(",", ":"), default=str)
    return f"{kind}:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


def _backoff_sql() -> str:
    # attempts already counts the failed attempt: 1 -> base, 2 -> 2*base, ... capped.
    return (
        "make_interval(secs => least(:backoff_max,"
        " :backoff_base * power(2, greatest(attempts - 1, 0))))"
    )


_ENQUEUE = text(
    """
    INSERT INTO jobs (id, kind, payload, idempotency_key, priority, run_after, max_attempts, window_deferred_until)
    VALUES (:id, :kind, :payload, :key, :priority, coalesce(:run_after, now()), :max_attempts, :window_deferred_until)
    ON CONFLICT (idempotency_key) DO NOTHING
    RETURNING id
    """
).bindparams(bindparam("payload", type_=JSONB))


def enqueue(
    bind: Bind,
    kind: str,
    payload: dict[str, Any] | None = None,
    *,
    idempotency_key: str | None = None,
    priority: int = 0,
    run_after: datetime | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    window_deferred: bool = False,
) -> EnqueueResult:
    """Insert a job unless one with the same idempotency key exists (in any state).

    Without an explicit key the key is derived from ``kind`` and the payload.
    ``window_deferred`` marks a window-only due time so the owner can run it now
    without overriding retry backoff or upstream FloodWait deadlines.
    """
    if window_deferred and run_after is None:
        raise ValueError("window_deferred requires an explicit run_after")
    if not kind:
        raise ValueError("job kind must be non-empty")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    key = idempotency_key or default_idempotency_key(kind, payload)
    with connection_for(bind) as conn:
        new_id = conn.execute(
            _ENQUEUE,
            {
                "id": uuid7(),
                "kind": kind,
                "payload": payload or {},
                "key": key,
                "priority": priority,
                "run_after": run_after,
                "window_deferred_until": run_after if window_deferred else None,
                "max_attempts": max_attempts,
            },
        ).scalar_one_or_none()
        if new_id is not None:
            return EnqueueResult(new_id, True)
        existing = conn.execute(
            text("SELECT id FROM jobs WHERE idempotency_key = :key"), {"key": key}
        ).scalar_one()
        return EnqueueResult(existing, False)


# Archive jobs are backfill by kind, even without a payload flag.
# Baseline extraction payloads have no backfill flag. Consult the authoritative document
# as well as the payload so existing jobs keep their identity and still obey quota gating.
# Compare UUIDs as text: unrelated/malformed payloads must not break generic queue leasing.
_BACKFILL_JOB = """(
    j.kind IN ('backfill.archive', 'backfill.listing')
    OR coalesce(j.payload->>'backfill' = 'true', false)
    OR (j.kind IN ('extract.triage', 'extract.forecasts') AND EXISTS (
        SELECT 1 FROM documents AS d
        WHERE d.id::text = j.payload->>'document_id' AND d.backfill
    ))
)"""

# Which collect.web job runs next follows its source: the owner's picks first (flagged
# sources, or sources/institutions in the ``:pick_owner``'s ``my_picks``; no owner, no table
# picks), then ``sources.tier`` (1 = tier-1), then the least recently visited (never visited
# first), then the oldest source, then a stable hash of the source id - never alphabetical
# (a bulk import has one ``created_at`` and slug-ordered job ids).
_WEB_SOURCE_ORDER = """
                 CASE WHEN ws.my_pick OR EXISTS (
                          SELECT 1 FROM my_picks AS mp
                          WHERE mp.owner_id = :pick_owner
                            AND (mp.source_id = ws.id
                                 OR (ws.institution_id IS NOT NULL
                                     AND mp.institution_id = ws.institution_id))
                      ) THEN 0 ELSE 1 END,
                 coalesce(ws.tier, 3),
                 wc.last_attempt_at ASC NULLS FIRST,
                 ws.created_at ASC,
                 md5(ws.id::text)"""

# A due job. Checked again on the row being locked, so a job changed meanwhile is skipped.
_DUE = f"""j.state = 'queued'
          AND (j.run_after <= now() OR (:run_now AND j.window_deferred_until IS NOT NULL
               AND j.run_after = j.window_deferred_until))
          AND (:window_open OR (
              NOT (j.kind LIKE 'collect.%' OR j.kind LIKE 'backfill.%'
                   OR j.kind LIKE 'extract.%' OR j.kind LIKE 'parse.%'
                   OR j.kind LIKE 'annotation.%' OR j.kind LIKE 'labels.%'
                   OR j.kind LIKE 'export%')
              OR (j.kind = ANY(CAST(:light_kinds AS text[])) AND NOT {_BACKFILL_JOB})
          ))
          AND (CAST(:kinds AS text[]) IS NULL OR j.kind = ANY(CAST(:kinds AS text[])))
          AND (CAST(:source_slug AS text) IS NULL OR j.payload->>'slug' = :source_slug)
          AND (j.kind NOT IN ('backfill.archive', 'backfill.listing') OR NOT EXISTS (
              SELECT 1 FROM backfill_ranges AS r
              WHERE r.source_id = (SELECT id FROM sources WHERE slug = j.payload->>'slug')
                AND r.input_manifest ? 'listing_stop'
          ))
          AND (j.payload->>'archive_profile' IS DISTINCT FROM 'prime_sitemap' OR NOT EXISTS (
              SELECT 1 FROM jobs AS earlier
              WHERE earlier.kind = 'backfill.archive'
                AND earlier.payload->>'archive_profile' = 'prime_sitemap'
                AND earlier.payload->>'source_id' = j.payload->>'source_id'
                AND earlier.state IN ('queued', 'leased') AND earlier.id < j.id
          ))
          AND (CAST(:minimum_priority AS integer) IS NULL OR j.priority >= :minimum_priority)
          AND (:allow_backfill OR NOT {_BACKFILL_JOB})"""

# Jobs lease by (effective priority DESC, run_after, id), whatever their kind, except that
# collect.web jobs reorder by ``_WEB_SOURCE_ORDER`` among themselves: within one priority, the
# web jobs between two consecutive jobs of other kinds (in that base order) form a cohort,
# leased in source order before the job that closes it. So a job of another kind is preceded by
# exactly the web jobs that preceded it before - none due later can jump it - and a web-only
# worker (``--kind web``) leases its whole queue in source order. Stateless: leasing a web job
# never moves another job across a cohort boundary.
_LEASE = text(
    f"""
    WITH due AS (
        SELECT j.id, j.kind, j.payload, j.run_after,
               CASE WHEN {_BACKFILL_JOB} THEN -100 ELSE j.priority END AS effective_priority
        FROM jobs AS j
        WHERE {_DUE}
    ), cohorts AS (
        SELECT d.*,
               count(*) FILTER (WHERE d.kind <> 'collect.web') OVER (
                   PARTITION BY d.effective_priority ORDER BY d.run_after, d.id
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
               ) AS cohort
        FROM due AS d
    ), ranked AS (
        SELECT c.id, c.effective_priority,
               row_number() OVER (
                   ORDER BY c.effective_priority DESC, c.cohort, c.kind <> 'collect.web',
                            {_WEB_SOURCE_ORDER},
                            c.run_after, c.id
               ) AS lease_rank
        FROM cohorts AS c
        LEFT JOIN sources AS ws
               ON c.kind = 'collect.web' AND ws.id::text = c.payload->>'source_id'
        LEFT JOIN source_coverage AS wc ON wc.source_id = ws.id
    ), picked AS (
        SELECT j.id, r.effective_priority, r.lease_rank
        FROM jobs AS j
        JOIN ranked AS r ON r.id = j.id
        WHERE {_DUE}
        ORDER BY r.lease_rank
        LIMIT :limit
        FOR UPDATE OF j SKIP LOCKED
    ), leased AS (
        UPDATE jobs AS j
        SET state = 'leased',
            attempts = j.attempts + 1,
            lease_token = gen_random_uuid(),
            lease_until = clock_timestamp() + make_interval(secs => least(:lease_seconds, coalesce(:budget_seconds, :lease_seconds))),
            window_deferred_until = :recovery_at,
            leased_by = :worker_id,
            updated_at = now()
        FROM picked
        WHERE j.id = picked.id
        RETURNING j.id, j.kind, j.payload, j.idempotency_key, j.attempts, j.max_attempts,
                  j.lease_token, j.lease_until, picked.effective_priority, j.run_after,
                  picked.lease_rank,
                  (SELECT coalesce(max(a.attempt_no), 0) + 1 FROM job_attempts AS a
                   WHERE a.job_id = j.id) AS attempt_no
    ), attempt AS (
        INSERT INTO job_attempts (id, job_id, attempt_no, worker_id, lease_token, lease_until)
        SELECT mi_uuid7(), id, attempt_no, :worker_id, lease_token, lease_until FROM leased
    )
    SELECT * FROM leased ORDER BY lease_rank
    """
).bindparams(bindparam("kinds", type_=ARRAY(Text)))


def lease_batch(
    bind: Bind,
    worker_id: str,
    *,
    limit: int = 1,
    kinds: Sequence[str] | None = None,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
    reap: bool = True,
    minimum_priority: int | None = None,
    allow_backfill: bool = True,
    pick_owner: str | None = None,
    source_slug: str | None = None,
) -> list[Lease]:
    """Lease up to ``limit`` due jobs. Concurrent callers never receive the same job.

    With ``reap`` (default) expired leases are reclaimed first, so a dead worker's jobs come
    back without a separate reaper process.
    """
    if not worker_id:
        raise ValueError("worker_id must be non-empty")
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if lease_seconds <= 0:
        raise ValueError("lease_seconds must be > 0")
    from mi.ops.window import allowed, daytime_mode, lease_recovery, override_active

    window_open = allowed()
    light_kinds = [
        f"collect.{kind}" for kind in ("rss", "telegram") if daytime_mode(kind) == "light"
    ]
    budget_seconds, recovery_at = lease_recovery()
    if reap:
        reap_expired(bind)
    with connection_for(bind) as conn:
        rows = conn.execute(
            _LEASE,
            {
                "window_open": window_open,
                "run_now": override_active(),
                "light_kinds": light_kinds,
                "kinds": list(kinds) if kinds is not None else None,
                "minimum_priority": minimum_priority,
                "allow_backfill": allow_backfill,
                "pick_owner": pick_owner,
                "source_slug": source_slug,
                "limit": limit,
                "lease_seconds": float(lease_seconds),
                "budget_seconds": budget_seconds,
                "recovery_at": recovery_at,
                "worker_id": worker_id,
            },
        ).mappings()
        return [
            Lease(
                job_id=r["id"],
                kind=r["kind"],
                payload=r["payload"],
                idempotency_key=r["idempotency_key"],
                attempt_no=r["attempt_no"],
                max_attempts=r["max_attempts"],
                lease_token=r["lease_token"],
                lease_until=r["lease_until"],
                worker_id=worker_id,
            )
            for r in rows
        ]


def lease(
    bind: Bind,
    worker_id: str,
    *,
    kinds: Sequence[str] | None = None,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
    reap: bool = True,
    minimum_priority: int | None = None,
    allow_backfill: bool = True,
    pick_owner: str | None = None,
    source_slug: str | None = None,
) -> Lease | None:
    """Lease the next due job, or ``None`` when nothing is due. ``pick_owner`` is the owner
    whose ``my_picks`` rank ``collect.web`` jobs first."""
    leases = lease_batch(
        bind,
        worker_id,
        limit=1,
        kinds=kinds,
        lease_seconds=lease_seconds,
        reap=reap,
        minimum_priority=minimum_priority,
        allow_backfill=allow_backfill,
        pick_owner=pick_owner,
        source_slug=source_slug,
    )
    return leases[0] if leases else None


def _finish_attempt(conn: Connection, token: uuid.UUID, outcome: str, error: str | None) -> None:
    conn.execute(
        text(
            "UPDATE job_attempts SET outcome = CAST(:outcome AS job_attempt_outcome),"
            " finished_at = now(), error = :error WHERE lease_token = :token"
        ),
        {"outcome": outcome, "error": error, "token": token},
    )


def complete(bind: Bind, held: Lease, result: dict[str, Any] | None = None) -> None:
    """Mark the job done. Raises :class:`LeaseLost` if the lease is no longer held."""
    with connection_for(bind) as conn:
        row = conn.execute(
            text(
                """
                UPDATE jobs SET state = 'done', result = :result, last_error = NULL, window_deferred_until = NULL,
                    lease_token = NULL, lease_until = NULL, leased_by = NULL,
                    finished_at = now(), updated_at = now()
                WHERE id = :id AND state = 'leased' AND lease_token = :token
                RETURNING id
                """
            ).bindparams(bindparam("result", type_=JSONB)),
            {"id": held.job_id, "token": held.lease_token, "result": result},
        ).first()
        if row is None:
            raise LeaseLost(f"job {held.job_id}: lease {held.lease_token} is no longer held")
        _finish_attempt(conn, held.lease_token, "done", None)


def fail(
    bind: Bind,
    held: Lease,
    error: str,
    *,
    retry: bool = True,
    backoff_base_seconds: float = BACKOFF_BASE_SECONDS,
    backoff_max_seconds: float = BACKOFF_MAX_SECONDS,
) -> JobState:
    """Record a failed attempt. Re-queues with exponential backoff while attempts remain
    and ``retry`` is true; otherwise the job ends ``failed``. Returns the new state."""
    with connection_for(bind) as conn:
        state = conn.execute(
            text(
                f"""
                UPDATE jobs SET
                    state = CASE WHEN :retry AND attempts < max_attempts
                                 THEN 'queued'::job_state ELSE 'failed'::job_state END,
                    run_after = CASE WHEN :retry AND attempts < max_attempts
                                     THEN now() + {_backoff_sql()} ELSE run_after END,
                    finished_at = CASE WHEN :retry AND attempts < max_attempts
                                       THEN NULL ELSE now() END,
                    last_error = :error, window_deferred_until = NULL,
                    lease_token = NULL, lease_until = NULL, leased_by = NULL,
                    updated_at = now()
                WHERE id = :id AND state = 'leased' AND lease_token = :token
                RETURNING state
                """
            ),
            {
                "id": held.job_id,
                "token": held.lease_token,
                "retry": retry,
                "error": error,
                "backoff_base": float(backoff_base_seconds),
                "backoff_max": float(backoff_max_seconds),
            },
        ).scalar_one_or_none()
        if state is None:
            raise LeaseLost(f"job {held.job_id}: lease {held.lease_token} is no longer held")
        _finish_attempt(conn, held.lease_token, "failed", error)
        return JobState(state)


def block(bind: Bind, held: Lease, reason: str) -> None:
    """Park the job as ``blocked`` (needs attention); :func:`requeue` releases it."""
    with connection_for(bind) as conn:
        row = conn.execute(
            text(
                """
                UPDATE jobs SET state = 'blocked', last_error = :reason, window_deferred_until = NULL,
                    lease_token = NULL, lease_until = NULL, leased_by = NULL,
                    updated_at = now()
                WHERE id = :id AND state = 'leased' AND lease_token = :token
                RETURNING id
                """
            ),
            {"id": held.job_id, "token": held.lease_token, "reason": reason},
        ).first()
        if row is None:
            raise LeaseLost(f"job {held.job_id}: lease {held.lease_token} is no longer held")
        _finish_attempt(conn, held.lease_token, "blocked", reason)


def extend_lease(bind: Bind, held: Lease, lease_seconds: float = DEFAULT_LEASE_SECONDS) -> Lease:
    """Heartbeat: push the lease expiry to now + ``lease_seconds``."""
    if lease_seconds <= 0:
        raise ValueError("lease_seconds must be > 0")
    from mi.ops.window import lease_recovery

    budget_seconds, recovery_at = lease_recovery()
    with connection_for(bind) as conn:
        until = conn.execute(
            text(
                """
                UPDATE jobs SET lease_until = clock_timestamp() + make_interval(secs => least(:secs, coalesce(:budget_seconds, :secs))),
                    window_deferred_until = coalesce(window_deferred_until, :recovery_at),
                    updated_at = now()
                WHERE id = :id AND state = 'leased' AND lease_token = :token
                RETURNING lease_until
                """
            ),
            {
                "id": held.job_id,
                "token": held.lease_token,
                "secs": float(lease_seconds),
                "budget_seconds": budget_seconds,
                "recovery_at": recovery_at,
            },
        ).scalar_one_or_none()
        if until is None:
            raise LeaseLost(f"job {held.job_id}: lease {held.lease_token} is no longer held")
        conn.execute(
            text("UPDATE job_attempts SET lease_until = :until WHERE lease_token = :token"),
            {"until": until, "token": held.lease_token},
        )
        return replace(held, lease_until=until)


_REAP = text(
    f"""
    WITH expired AS (
        SELECT id, lease_token FROM jobs
        WHERE state = 'leased' AND lease_until < clock_timestamp()
        ORDER BY lease_until
        LIMIT :limit
        FOR UPDATE SKIP LOCKED
    ), reaped AS (
        UPDATE jobs AS j SET
            state = CASE WHEN j.window_deferred_until IS NOT NULL THEN 'queued'::job_state
                         WHEN j.attempts >= j.max_attempts THEN 'failed'::job_state
                         ELSE 'queued'::job_state END,
            run_after = CASE WHEN j.window_deferred_until IS NOT NULL THEN j.window_deferred_until
                             WHEN j.attempts >= j.max_attempts THEN j.run_after
                             ELSE now() + {_backoff_sql()} END,
            attempts = CASE WHEN j.window_deferred_until IS NOT NULL THEN greatest(0, j.attempts - 1)
                            ELSE j.attempts END,
            finished_at = CASE WHEN j.window_deferred_until IS NULL AND j.attempts >= j.max_attempts THEN now() END,
            last_error = CASE WHEN j.window_deferred_until IS NOT NULL THEN 'night window forced checkpoint'
                             ELSE 'lease expired (attempt ' || j.attempts || ')' END,
            lease_token = NULL, lease_until = NULL, leased_by = NULL,
            updated_at = now()
        FROM expired
        WHERE j.id = expired.id
        RETURNING j.id, j.state, expired.lease_token AS old_token,
                  j.window_deferred_until, j.kind, j.payload
    ), attempt AS (
        UPDATE job_attempts AS a
        SET outcome = CASE WHEN reaped.window_deferred_until IS NOT NULL THEN 'deferred'::job_attempt_outcome
                           ELSE 'expired'::job_attempt_outcome END,
            finished_at = now(),
            error = CASE WHEN reaped.window_deferred_until IS NOT NULL THEN 'night window forced checkpoint'
                         ELSE 'lease expired' END
        FROM reaped
        WHERE a.lease_token = reaped.old_token
    ), archive_reset AS (
        UPDATE backfill_ranges AS r SET state='queued', updated_at=now()
        FROM reaped
        WHERE reaped.kind IN ('backfill.archive', 'backfill.listing')
              AND reaped.window_deferred_until IS NOT NULL
              AND r.id::text = reaped.payload->>'range_id'
    )
    SELECT id, state FROM reaped
    """
)


def reap_expired(
    bind: Bind,
    *,
    limit: int = 1000,
    backoff_base_seconds: float = BACKOFF_BASE_SECONDS,
    backoff_max_seconds: float = BACKOFF_MAX_SECONDS,
) -> ReapResult:
    """Reclaim expired leases. Window-bounded leases carry next-window recovery even
    if their worker was killed before checkpoint I/O; those become deferred without
    spending retries. Other dead workers retain normal retry/backoff semantics."""
    with connection_for(bind) as conn:
        rows = conn.execute(
            _REAP,
            {
                "limit": limit,
                "backoff_base": float(backoff_base_seconds),
                "backoff_max": float(backoff_max_seconds),
            },
        ).all()
    requeued = tuple(r.id for r in rows if r.state == JobState.QUEUED.value)
    failed = tuple(r.id for r in rows if r.state == JobState.FAILED.value)
    return ReapResult(requeued=requeued, failed=failed)


def requeue(bind: Bind, job_id: uuid.UUID, *, reset_attempts: bool = False) -> bool:
    """Move a ``blocked`` or ``failed`` job back to ``queued``. Returns False otherwise.

    ``reset_attempts`` gives the job a fresh ``max_attempts`` budget; attempt numbers keep
    counting up from the recorded attempts."""
    with connection_for(bind) as conn:
        row = conn.execute(
            text(
                """
                UPDATE jobs SET state = 'queued', run_after = now(), finished_at = NULL, window_deferred_until = NULL,
                    attempts = CASE WHEN :reset THEN 0 ELSE attempts END,
                    max_attempts = CASE WHEN NOT :reset AND attempts >= max_attempts
                                        THEN attempts + 1 ELSE max_attempts END,
                    updated_at = now()
                WHERE id = :id AND state IN ('blocked', 'failed')
                RETURNING id
                """
            ),
            {"id": job_id, "reset": reset_attempts},
        ).first()
        return row is not None


def defer(
    bind: Bind, held: Lease, until: datetime, reason: str = "night window checkpoint"
) -> None:
    """Fenced checkpoint, preserving job identity without spending its retry allowance."""
    with connection_for(bind) as conn:
        row = conn.execute(
            text("""
            UPDATE jobs SET state='queued', run_after=:until, window_deferred_until=:until, attempts=greatest(0, attempts-1),
                lease_token=NULL, lease_until=NULL, leased_by=NULL, updated_at=now(), last_error=:reason
            WHERE id=:id AND state='leased' AND lease_token=:token RETURNING id
        """),
            {"id": held.job_id, "token": held.lease_token, "until": until, "reason": reason},
        ).first()
        if row is None:
            raise LeaseLost(f"job {held.job_id}: checkpoint lease lost")
        _finish_attempt(conn, held.lease_token, "deferred", reason)
