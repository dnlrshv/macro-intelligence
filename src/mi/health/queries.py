"""Pipeline health, read from the persisted records (nothing here writes).

Stage mapping (docs/01 "Health metric": one number per stage plus the oldest unprocessed
item's age). Document stages work on ``documents``; the last two on forecasts:

=========== ============================================= ====================================
stage       eligible                                       fully processed
=========== ============================================= ====================================
collected   every document                                 raw capture stored: ``blob_sha`` or
                                                           ``clean_text`` is set
parsed      collected documents                            ``clean_text`` is set
triaged     parsed documents                               an ``extraction_runs`` row with
                                                           ``task = 'triage'`` for the document
extracted   triaged documents                              an ``extraction_runs`` row with
                                                           ``task = 'extraction'``
resolved    current (not superseded) forecasts whose       at least one ``resolutions`` row
            horizon has passed (``horizon_end``, or        with ``evaluated_at`` set
            ``made_at`` + 3 months when horizonless)
scored      evaluated resolutions of current forecasts     at least one ``scores`` row for it
=========== ============================================= ====================================

An ``extraction_runs`` row counts via ``document_id`` or ``document_ids``. Job state is never
read for stages: a queued or failed job is not progress, only a persisted output is.

Content age is ``published_at`` (fallback ``available_at`` for documents with no publication
date) for document stages and the forecast's ``made_at`` for forecast stages. ``first_seen_at``,
blob and file timestamps are never used. An item's age is ``now`` minus that timestamp.

Source success: a ``jobs`` row with ``kind`` in :data:`COLLECT_JOB_KINDS` (legacy ``'collect'``
plus ``'collect.web'``, ``'collect.rss'``, ``'collect.telegram'``, ``'collect.imap'``,
``'collect.email'``, and ``'collect.disclosures'``), ``state = 'done'`` and
``payload.source_id`` = the source id; ``result.documents_new`` (integer) is the run's yield.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import SQLAlchemyError

from mi.collectors.web_backlog import web_collection_status
from mi.db.engine import Bind, connection_for
from mi.health.model import CollectionActivity, HealthReport, SourceHealth, StageHealth
from mi.ops.window import daytime_mode, runtime_window

STAGES = ("collected", "parsed", "triaged", "extracted", "resolved", "scored")

COLLECT_JOB_KIND = "collect"
COLLECT_JOB_KINDS = (
    "collect",
    "collect.web",
    "collect.rss",
    "collect.telegram",
    "collect.imap",
    "collect.email",
    "collect.disclosures",
)
_COLLECT_KINDS_SQL = ", ".join(f"'{k}'" for k in COLLECT_JOB_KINDS)
# Every job kind a collector worker finishes: also collect.rss-fulltext (the RSS worker's second
# kind), which has no collect_health source row of its own. See also the scheduler's
# COLLECT_JOB_KINDS (tests keep the two in step).
ACTIVITY_JOB_KINDS = (*COLLECT_JOB_KINDS, "collect.rss-fulltext", "collect.web-fulltext")
_ACTIVITY_KINDS_SQL = ", ".join(f"'{k}'" for k in ACTIVITY_JOB_KINDS)
COLLECT_SOURCE_KEY = "source_id"
COLLECT_YIELD_KEY = "documents_new"
TRIAGE_TASK = "triage"
EXTRACTION_TASK = "extraction"
SOFT_HORIZON_MONTHS = 3  # shortest horizonless resolution horizon (docs: 3/6/12)
DEFAULT_WINDOW_DAYS = 30

DOC_TS = "coalesce(d.published_at, d.available_at)"
_CAPTURED = "(d.blob_sha IS NOT NULL OR d.clean_text IS NOT NULL)"
_PARSED = "d.clean_text IS NOT NULL"


def _has_run(task: str) -> str:
    return (
        "EXISTS (SELECT 1 FROM extraction_runs er"
        f" WHERE er.task = '{task}' AND (er.document_id = d.id OR d.id = ANY(er.document_ids)))"
    )


_CURRENT_FORECAST = "f.superseded_at IS NULL AND f.superseded_by_id IS NULL"
_FORECAST_DUE = (
    f"{_CURRENT_FORECAST} AND"
    f" coalesce(f.horizon_end, f.made_at + interval '{SOFT_HORIZON_MONTHS} months') <= :now"
)
_EVALUATED = (
    "EXISTS (SELECT 1 FROM resolutions r WHERE r.forecast_id = f.id AND r.evaluated_at IS NOT NULL)"
)


@dataclass(frozen=True)
class StageSpec:
    name: str
    description: str
    source: str  # FROM clause
    eligible: str  # SQL boolean
    done: str  # SQL boolean
    content_ts: str  # SQL timestamptz


_DOCS = "documents d"
_SPECS = (
    StageSpec("collected", "documents with a stored raw capture", _DOCS, "true", _CAPTURED, DOC_TS),
    StageSpec("parsed", "captured documents with parsed text", _DOCS, _CAPTURED, _PARSED, DOC_TS),
    StageSpec(
        "triaged",
        "parsed documents with a triage run",
        _DOCS,
        _PARSED,
        _has_run(TRIAGE_TASK),
        DOC_TS,
    ),
    StageSpec(
        "extracted",
        "triaged documents with an extraction run",
        _DOCS,
        _has_run(TRIAGE_TASK),
        _has_run(EXTRACTION_TASK),
        DOC_TS,
    ),
    StageSpec(
        "resolved",
        "due forecasts with an evaluated resolution",
        "forecasts f",
        _FORECAST_DUE,
        _EVALUATED,
        "f.made_at",
    ),
    StageSpec(
        "scored",
        "evaluated resolutions of current forecasts with a score",
        "resolutions r JOIN forecasts f ON f.id = r.forecast_id",
        f"r.evaluated_at IS NOT NULL AND {_CURRENT_FORECAST}",
        "EXISTS (SELECT 1 FROM scores s WHERE s.resolution_id = r.id)",
        "f.made_at",
    ),
)
assert tuple(s.name for s in _SPECS) == STAGES


def _stage_sql(spec: StageSpec) -> str:
    return f"""
        SELECT count(*) FILTER (WHERE {spec.eligible}) AS eligible,
               count(*) FILTER (WHERE ({spec.eligible}) AND ({spec.done})) AS processed,
               min({spec.content_ts}) FILTER (
                   WHERE ({spec.eligible}) AND NOT ({spec.done})) AS oldest
        FROM {spec.source}
    """


_SOURCES_SQL = text(
    f"""
    SELECT s.id, s.slug, s.name, s.enabled,
           lastrun.finished AS last_success_at,
           lastrun.documents_new AS last_success_documents,
           coalesce(docs.total, 0) AS documents_total,
           coalesce(docs.in_window, 0) AS documents_window
    FROM sources s
    LEFT JOIN LATERAL (
        SELECT coalesce(j.finished_at, j.updated_at) AS finished,
               CASE WHEN jsonb_typeof(j.result -> '{COLLECT_YIELD_KEY}') = 'number'
                         AND (j.result ->> '{COLLECT_YIELD_KEY}') ~ '^[0-9]+$'
                    THEN (j.result ->> '{COLLECT_YIELD_KEY}')::bigint END AS documents_new
        FROM jobs j
        WHERE j.kind IN ({_COLLECT_KINDS_SQL}) AND j.state = 'done'
          AND j.payload ->> '{COLLECT_SOURCE_KEY}' = s.id::text
        ORDER BY coalesce(j.finished_at, j.updated_at) DESC
        LIMIT 1
    ) lastrun ON true
    LEFT JOIN (
        SELECT d.source_id, count(*) AS total,
               count(*) FILTER (WHERE d.first_seen_at >= :since) AS in_window
        FROM documents d GROUP BY d.source_id
    ) docs ON docs.source_id = s.id
    ORDER BY s.slug
    """
)


def _stages(conn: Connection, now: datetime) -> tuple[StageHealth, ...]:
    out = []
    for spec in _SPECS:
        row = conn.execute(text(_stage_sql(spec)), {"now": now}).one()
        oldest: datetime | None = row.oldest
        age = max(0.0, (now - oldest).total_seconds()) if oldest is not None else None
        out.append(
            StageHealth(
                stage=spec.name,
                description=spec.description,
                eligible=row.eligible,
                processed=row.processed,
                oldest_unprocessed_at=oldest,
                oldest_unprocessed_age_seconds=age,
            )
        )
    return tuple(out)


def _sources(conn: Connection, now: datetime, window_days: int) -> tuple[SourceHealth, ...]:
    rows = conn.execute(_SOURCES_SQL, {"since": now - timedelta(days=window_days)})
    return tuple(
        SourceHealth(
            source_id=r.id,
            slug=r.slug,
            name=r.name,
            enabled=r.enabled,
            last_success_at=r.last_success_at,
            last_success_documents=r.last_success_documents,
            documents_total=r.documents_total,
            documents_window=r.documents_window,
            window_days=window_days,
        )
        for r in rows
    )


def _expected_collection_sources(conn: Connection, window_start: datetime) -> int:
    """Enabled sources, created before ``window_start``, whose collector kind is switched on
    (the scheduler's own rules: ``collector_kind_for_source``, ``resolve_enabled_kinds``)."""
    from mi.collectors.scheduler import (
        DEFAULT_ENABLED_KINDS,
        SourceConfigError,
        collector_kind_for_source,
        resolve_enabled_kinds,
    )

    try:
        active = resolve_enabled_kinds()
    except SourceConfigError:  # a malformed flag is the scheduler's error to report
        active = dict(DEFAULT_ENABLED_KINDS)
    rows = conn.execute(
        text(
            "SELECT slug, url, source_type, type_tags, config, enabled FROM sources"
            " WHERE enabled AND created_at < :start"
        ),
        {"start": window_start},
    ).mappings()
    return sum(
        1
        for row in rows
        if active.get(collector_kind_for_source(SimpleNamespace(**row)) or "", False)  # type: ignore[arg-type]
    )


def _collection_activity(conn: Connection, moment: datetime) -> CollectionActivity:
    """The latest finished collect job (``state = 'done'``, any kind the scheduler runs) and the
    last night window to end."""
    last_finished = conn.execute(
        text(f"""
        SELECT max(coalesce(finished_at, updated_at)) FROM jobs
        WHERE state = 'done' AND kind IN ({_ACTIVITY_KINDS_SQL})
        """)
    ).scalar_one()
    start, end = runtime_window().last_completed(moment)
    return CollectionActivity(last_finished, _expected_collection_sources(conn, start), start, end)


def _llm_spend(conn: Connection, now: datetime) -> dict[str, Any]:
    """Paid-API spend vs budget this month (Q9b), fail-soft: an unreadable ledger or budget
    file yields the section with an ``error`` instead of failing the whole report."""
    from mi.annotation.budget import budget_payload
    from mi.annotation.panel import load_panel_config
    from mi.llm.pricing import load_price_table, packaged_price_table
    from mi.llm.spend import SpendGuard, load_budgets, packaged_budgets
    from mi.llm.types import LLMError

    notes: list[str] = []
    try:
        budgets = load_budgets()
    except (LLMError, OSError, ValueError, RuntimeError) as exc:  # no data root, bad override
        budgets = packaged_budgets()
        notes.append(f"budgets: packaged defaults ({type(exc).__name__}: {exc})")
    try:
        prices = load_price_table()
    except (LLMError, OSError, ValueError, RuntimeError) as exc:
        prices = packaged_price_table()
        notes.append(f"prices: packaged table ({type(exc).__name__}: {exc})")
    panel = None
    try:
        panel = load_panel_config()
    except (LLMError, OSError, ValueError, RuntimeError) as exc:  # no data root, bad panel
        notes.append(f"seat caps unavailable ({type(exc).__name__}: {exc})")
    try:
        # SpendGuard only reads here (SELECTs): a Connection bind keeps it inside our READ ONLY
        # transaction (the session joins it and never commits). Runs last in the report.
        guard = SpendGuard(cast(Engine, conn), prices=prices, budgets=budgets, now=lambda: now)
        # Same panel-aware payload as `mi annotate budget`: seat weekly caps and remaining.
        out = budget_payload(guard.summary(), panel)
    except (SQLAlchemyError, LLMError, OSError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "accounts": [], "seats": []}
    if notes:
        out["notes"] = notes
    return out


def collect_health(
    bind: Bind,
    *,
    now: datetime | Callable[[], datetime] | None = None,
    window_days: int = DEFAULT_WINDOW_DAYS,
) -> HealthReport:
    """Build the report. Read-only: given an Engine the transaction is ``READ ONLY`` and is
    rolled back; given a Connection/Session only SELECTs are issued."""
    if window_days < 1:
        raise ValueError("window_days must be >= 1")
    moment = now() if callable(now) else now
    if moment is None:
        moment = datetime.now(UTC)
    if moment.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    with connection_for(bind) as conn:
        if isinstance(bind, Engine):  # first statement of our own transaction
            conn.execute(text("SET TRANSACTION READ ONLY"))
        progress = (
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
        projected = None
        if (
            progress["total"] > progress["done"]
            and progress["done"]
            and progress["first_start"]
            and progress["last_done"]
        ):
            elapsed = max(1.0, (progress["last_done"] - progress["first_start"]).total_seconds())
            projected = moment + timedelta(
                seconds=(progress["total"] - progress["done"]) / (progress["done"] / elapsed)
            )
        backfill = {
            "ranges_total": progress["total"],
            "ranges_done": progress["done"],
            "ranges_running": progress["running"],
            "documents_seen": progress["seen"],
            "documents_new": progress["new"],
            "completion_ratio": progress["done"] / progress["total"] if progress["total"] else None,
            "projected_finish_at": projected.astimezone(UTC).isoformat() if projected else None,
        }
        per_source = []
        rows = conn.execute(
            text("""
            SELECT s.slug, count(*) AS total,
                   count(*) FILTER (WHERE r.state = 'done') AS done,
                   count(*) FILTER (WHERE r.state = 'running') AS running,
                   coalesce(sum(r.documents_seen), 0) AS seen,
                   coalesce(sum(r.documents_new), 0) AS new,
                   min(r.started_at) FILTER (WHERE r.state = 'done') AS first_start,
                   max(r.completed_at) FILTER (WHERE r.state = 'done') AS last_done
            FROM backfill_ranges r JOIN sources s ON s.id = r.source_id
            GROUP BY s.slug ORDER BY s.slug
        """)
        ).mappings()
        for item in rows:
            finish = None
            if (
                item["total"] > item["done"]
                and item["done"]
                and item["first_start"]
                and item["last_done"]
            ):
                elapsed = max(1.0, (item["last_done"] - item["first_start"]).total_seconds())
                finish = moment + timedelta(
                    seconds=(item["total"] - item["done"]) / (item["done"] / elapsed)
                )
            per_source.append(
                {
                    "source": item["slug"],
                    "ranges_total": item["total"],
                    "ranges_done": item["done"],
                    "ranges_running": item["running"],
                    "documents_seen": item["seen"],
                    "documents_new": item["new"],
                    "completion_ratio": item["done"] / item["total"] if item["total"] else None,
                    "projected_finish_at": finish.astimezone(UTC).isoformat() if finish else None,
                }
            )
        backfill["sources"] = per_source
        stages = _stages(conn, moment)
        window = runtime_window().status(moment)
        # Backlog outputs remain authoritative. Queue counts additionally include work
        # without a document yet (collection, full-text, exports, backfill).
        queued = dict(
            conn.execute(
                text("SELECT kind, count(*) FROM jobs WHERE state='queued' GROUP BY kind")
            ).all()
        )
        deferred = {
            s.stage: (
                s.unprocessed
                if not window["inside"]
                and s.stage in {"collected", "parsed", "triaged", "extracted"}
                else 0
            )
            for s in stages
        }
        deferred.update(
            {"annotation": 0, "reaction_labels": 0, "exports": 0, "backfill": 0, "full_text": 0}
        )
        for kind, count in queued.items():
            if window["inside"]:
                continue
            if (
                kind in {"collect.rss", "collect.telegram"}
                and daytime_mode(kind.split(".")[1]) == "light"
            ):
                continue
            stage = (
                "triaged"
                if kind == "extract.triage"
                else "extracted"
                if kind == "extract.forecasts"
                else "parsed"
                if kind.startswith("parse.")
                else "full_text"
                if kind == "collect.rss-fulltext"
                else "backfill"
                if kind.startswith("backfill.")
                else "annotation"
                if kind.startswith("annotation.")
                else "reaction_labels"
                if kind.startswith("labels.")
                else "exports"
                if kind.startswith("export")
                else "collected"
                if kind.startswith("collect.")
                else None
            )
            if stage in {"triaged", "extracted", "parsed"}:
                deferred[stage] = max(deferred[stage], count)
            elif stage:
                deferred[stage] += count
        # Panel cells are selected directly rather than queued. Count documents still
        # missing any successful current-revision annotation as a document backlog.
        if not window["inside"]:
            deferred["annotation"] += conn.execute(
                text("""
                SELECT count(*) FROM documents d WHERE d.clean_text IS NOT NULL AND d.clean_text != ''
                AND NOT EXISTS (SELECT 1 FROM annotations a WHERE a.document_id=d.id
                    AND a.content_version=d.content_version AND a.ok)
            """)
            ).scalar_one()
            deferred["reaction_labels"] += conn.execute(
                text("""
                SELECT count(*) FROM reaction_returns r WHERE NOT EXISTS (
                    SELECT 1 FROM reaction_evaluations e WHERE e.return_id=r.id AND e.final)
            """)
            ).scalar_one()
        window["deferred"] = deferred
        return HealthReport(
            generated_at=moment,
            stages=stages,
            window=window,
            sources=_sources(conn, moment, window_days),
            backfill=backfill,
            web=web_collection_status(conn, moment),
            collection=_collection_activity(conn, moment),
            # Last: a database error it absorbs leaves the transaction aborted (see _llm_spend).
            llm_spend=_llm_spend(conn, moment),
        )
