"""Queue-backed batching for cheap triage and strong forecast extraction."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import Engine, false, select, text
from sqlalchemy.orm import Session

from mi import llm
from mi.annotation.selection import REASON_AWAITING_FULL_TEXT, SelectionPolicy
from mi.annotation.triage import record_prefilter_skips
from mi.backfill.archive import in_nightly_window, next_nightly_window
from mi.collectors.premium import awaiting_premium_full_text
from mi.core.redistribution import WITHHELD, redistributable_body, withholds_premium_body
from mi.db import queue
from mi.db.models import Document as StoredDocument
from mi.db.models import ExtractionResult, Source
from mi.extraction.contracts import EXTRACTION_SCHEMA, TRIAGE_SCHEMA
from mi.extraction.prompts import FORECAST_PROMPT, TRIAGE_PROMPT
from mi.extraction.store import input_signature, store_result
from mi.llm.batching import complete_batched, pack
from mi.llm.context import call_context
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

Stage = Literal["triage", "forecasts"]
# Jobs can span multi-hour subscription waits. No short queue lease should reclaim live work.
LEASE_SECONDS = 8 * 60 * 60
MAX_ATTEMPTS = 200
CONTRACT_VERSION = "1"


@dataclass(frozen=True)
class WorkResult:
    enqueued: int = 0
    completed: int = 0
    skipped: int = 0
    failed: int = 0


class PremiumBodyWithheld(ValueError):
    """The current owner policy withholds this premium-session body."""


class PremiumSummaryPending(ValueError):
    """The publisher's premium article fetch is still owed for this summary."""


def _document(session: Session, document_id: uuid.UUID, *, awaiting: Any = None) -> llm.Document:
    stored = session.execute(
        select(
            StoredDocument.id,
            StoredDocument.clean_text,
            StoredDocument.source_id,
            StoredDocument.title,
            StoredDocument.authors,
            StoredDocument.published_at,
            StoredDocument.published_at_confidence,
            StoredDocument.backfill,
            StoredDocument.meta,
            (awaiting if awaiting is not None else false()).label("awaiting_full_text"),
        ).where(StoredDocument.id == document_id)
    ).first()
    if stored is None:
        raise ValueError(f"document {document_id} no longer exists")
    if withholds_premium_body(stored.meta):
        raise PremiumBodyWithheld(f"document {document_id}: {WITHHELD}")
    if stored.awaiting_full_text:
        raise PremiumSummaryPending(f"document {document_id}: {REASON_AWAITING_FULL_TEXT}")
    source = session.get(Source, stored.source_id)
    return llm.Document(
        str(stored.id),
        stored.clean_text or "",
        {
            "source_id": str(stored.source_id),
            "reporting_source": source.name,
            "source_institution_id": str(source.institution_id) if source.institution_id else None,
            "title": stored.title,
            "authors": stored.authors,
            "published_at": stored.published_at.isoformat() if stored.published_at else None,
            "published_at_confidence": stored.published_at_confidence.value,
            "backfill": stored.backfill,
        },
    )


def _document_refs(engine: Engine, batch: list[llm.Document]) -> dict[str, dict[str, Any]]:
    """``{document id: {content_version, text_sha256}}`` for the call log."""
    ids = [uuid.UUID(d.id) for d in batch]
    with Session(engine) as session:
        rows = session.execute(
            select(
                StoredDocument.id, StoredDocument.content_version, StoredDocument.text_sha256
            ).where(StoredDocument.id.in_(ids))
        ).all()
    return {
        str(row.id): {"content_version": row.content_version, "text_sha256": row.text_sha256}
        for row in rows
    }


def latest_triage(session: Session, document: llm.Document) -> ExtractionResult | None:
    """Use the latest triage; stale text/metadata must be triaged again first."""
    result = session.scalar(
        select(ExtractionResult)
        .where(
            ExtractionResult.document_id == uuid.UUID(document.id),
            ExtractionResult.stage == "triage",
            ExtractionResult.input_signature == input_signature(document),
            ExtractionResult.data["status"].astext.is_distinct_from("discarded"),
        )
        .order_by(ExtractionResult.created_at.desc(), ExtractionResult.id.desc())
        .limit(1)
    )
    return result if result and result.input_signature == input_signature(document) else None


def _record_owed_summaries(engine: Engine) -> None:
    with Session(engine) as session, session.begin():
        record_prefilter_skips(session, SelectionPolicy(), awaiting_only=True)


def enqueue_documents(
    engine: Engine,
    stage: Stage,
    *,
    limit: int = 100,
    reextract: bool = False,
    now: datetime | None = None,
) -> int:
    """Schedule up to limit new jobs. Repeated default invocations are idempotent.

    Explicit re-extraction gets fresh jobs and snapshots; existing calls remain unchanged.
    """
    if stage not in {"triage", "forecasts"}:
        raise ValueError("stage must be triage or forecasts")
    if limit < 1:
        raise ValueError("limit must be positive")
    count = 0
    moment = now or datetime.now(UTC)
    _record_owed_summaries(engine)
    with Session(engine) as session, session.begin():
        ids = session.scalars(
            select(StoredDocument.id)
            .where(redistributable_body(StoredDocument.meta), ~awaiting_premium_full_text(session))
            .order_by(StoredDocument.id)
        )
        for document_id in ids:
            document = _document(session, document_id)
            triage = latest_triage(session, document) if stage == "forecasts" else None
            if stage == "forecasts" and (triage is None or not triage.data["has_forecasts"]):
                continue
            payload = {
                "document_id": str(document_id),
                "input_signature": input_signature(document),
                "contract_version": CONTRACT_VERSION,
                "backfill": bool(document.meta.get("backfill")),
            }
            if triage:
                payload["triage_result_id"] = str(triage.id)
            if reextract:
                payload["reextract"] = str(uuid.uuid4())
            count += queue.enqueue(
                session,
                f"extract.{stage}",
                payload,
                priority=-100 if payload["backfill"] else 0,
                run_after=(next_nightly_window(moment) if payload["backfill"] else None),
                window_deferred=bool(payload["backfill"]),
                max_attempts=MAX_ATTEMPTS,
            ).created
            if count == limit:
                break
    return count


@worker_lifecycle
def run_jobs(
    engine: Engine,
    stage: Stage,
    *,
    limit: int = 100,
    provider: Any = None,
    window_days: int = 7,
    worker_id: str | None = None,
    spare_quota: bool | None = None,
    now: datetime | None = None,
) -> WorkResult:
    """Lease jobs, batch through mi.llm, and fence atomic result/completion writes."""
    if stage not in {"triage", "forecasts"}:
        raise ValueError("stage must be triage or forecasts")
    if limit < 1 or window_days < 0:
        raise ValueError("limit must be positive and window_days nonnegative")
    from mi.ops.window import require_worker_process

    require_worker_process()
    worker_id = worker_id or f"extraction-{uuid.uuid4()}"
    run_id = str(uuid.uuid4())  # groups this invocation's calls in llm_calls
    held = queue.lease_batch(
        engine,
        worker_id,
        limit=limit,
        kinds=[f"extract.{stage}"],
        lease_seconds=LEASE_SECONDS,
        minimum_priority=(
            -99
            if spare_quota is not True or not in_nightly_window(now or datetime.now(UTC))
            else None
        ),
        allow_backfill=(spare_quota is True and in_nightly_window(now or datetime.now(UTC))),
    )
    documents = []
    by_id = {}
    completed = skipped = failed = 0
    try:
        if held:
            _record_owed_summaries(engine)
        for job in held:
            try:
                with Session(engine) as session:
                    document_id = uuid.UUID(job.payload["document_id"])
                    document = _document(
                        session,
                        document_id,
                        awaiting=awaiting_premium_full_text(session, document_ids=(document_id,)),
                    )
                    if input_signature(document) != job.payload["input_signature"]:
                        raise ValueError("document changed after enqueue; schedule its new version")
                    triage = latest_triage(session, document) if stage == "forecasts" else None
                    if stage == "forecasts" and (
                        triage is None
                        or not triage.data["has_forecasts"]
                        or str(triage.id) != job.payload.get("triage_result_id")
                    ):
                        queue.complete(
                            engine, job, {"skipped": "no current forecast-positive triage"}
                        )
                        skipped += 1
                        continue
                # Explicit re-extractions can queue the same document twice. Process in separate
                # invocations rather than aliasing two leased jobs onto one batch document ID.
                if document.id in by_id:
                    queue.fail(engine, job, "another extraction of this document is in this batch")
                    failed += 1
                    continue
                by_id[document.id] = job
                documents.append(document)
            except PremiumSummaryPending:
                queue.defer(
                    engine, job, runtime_window().next_start(utc_now()), REASON_AWAITING_FULL_TEXT
                )
                skipped += 1
            except PremiumBodyWithheld:
                # The owner policy may make a previously queued document ineligible.
                queue.complete(engine, job, {"skipped": WITHHELD})
                skipped += 1
            except ValueError as exc:
                queue.fail(engine, job, str(exc), retry=False)
                failed += 1
        # Persist each successful batch before calling the next; a later provider failure must
        # not discard paid-for work already completed by earlier batches.
        for batch in pack(documents):
            # A leased batch is not permission to start later batches after cutoff.
            if not allowed():
                raise WindowClosed("next extraction batch waits for night")
            with heavy_work():
                try:
                    for document in batch:
                        queue.extend_lease(engine, by_id[document.id], LEASE_SECONDS)
                    # Q9b call log: bind the worker's engine so every call (CLI or API) gets an
                    # llm_calls row with the exact document versions/hashes it saw.
                    with call_context(
                        engine=engine,
                        seat=f"extraction:{stage}",
                        run_id=run_id,
                        delivery="sync",
                        document_refs=_document_refs(engine, batch),
                    ):
                        outputs = complete_batched(
                            provider if provider is not None else llm.Router(),
                            "triage" if stage == "triage" else "extraction",
                            TRIAGE_PROMPT
                            if stage == "triage"
                            else f"{FORECAST_PROMPT}\nHindsight window: {window_days} days.",
                            TRIAGE_SCHEMA if stage == "triage" else EXTRACTION_SCHEMA,
                            batch,
                        )
                except llm.LLMError as exc:
                    for document in batch:
                        queue.fail(engine, by_id[document.id], str(exc))
                        failed += 1
                    continue
                for document in batch:
                    job = by_id[document.id]
                    try:
                        with Session(engine) as session, session.begin():
                            # Fence document edits during the remote call as well as edits while queued.
                            session.execute(
                                select(StoredDocument.id)
                                .where(StoredDocument.id == uuid.UUID(document.id))
                                .with_for_update()
                            )
                            discarded = None
                            if input_signature(
                                _document(session, uuid.UUID(document.id))
                            ) != input_signature(document):
                                discarded = "document changed during model call"
                            if stage == "forecasts":
                                triage = latest_triage(session, document)
                                if (
                                    triage is None
                                    or not triage.data["has_forecasts"]
                                    or str(triage.id) != job.payload["triage_result_id"]
                                ):
                                    discarded = "triage changed during model call"
                            result = store_result(
                                session,
                                stage,
                                document,
                                outputs[document.id],
                                window_days=window_days,
                                discarded=discarded,
                            )
                            rejected = discarded or result.data.get("status") == "rejected"
                            if rejected:
                                queue.fail(
                                    session, job, result.data["reason"], retry=not bool(discarded)
                                )
                            else:
                                queue.complete(
                                    session, job, {"extraction_result_id": str(result.id)}
                                )
                        if rejected:
                            failed += 1
                        else:
                            completed += 1
                    except ValueError as exc:
                        queue.fail(engine, job, str(exc), retry=False)
                        failed += 1
    except (WindowClosed, WindowExpired):
        for job in held:
            # Earlier batches already committed results or failures. Only release
            # tokens still owned here, locking against a concurrent reaper.
            with checkpoint_work(), engine.begin() as conn:
                owned = conn.execute(
                    text(
                        "SELECT id FROM jobs WHERE id=:id AND state='leased' AND lease_token=:token FOR UPDATE"
                    ),
                    {"id": job.job_id, "token": job.lease_token},
                ).scalar_one_or_none()
                if owned is not None:
                    queue.defer(conn, job, runtime_window().next_start(utc_now()))
    return WorkResult(completed=completed, skipped=skipped, failed=failed)


def extract(
    engine: Engine,
    stage: Stage,
    *,
    limit: int = 100,
    reextract: bool = False,
    provider: Any = None,
    window_days: int = 7,
    spare_quota: bool | None = None,
    now: datetime | None = None,
) -> WorkResult:
    if window_days < 0:
        raise ValueError("window_days must be nonnegative")
    enqueued = enqueue_documents(engine, stage, limit=limit, reextract=reextract, now=now)
    result = run_jobs(
        engine,
        stage,
        limit=limit,
        provider=provider,
        window_days=window_days,
        spare_quota=spare_quota,
        now=now,
    )
    return WorkResult(enqueued, result.completed, result.skipped, result.failed)
