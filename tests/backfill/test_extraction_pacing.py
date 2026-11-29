import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import bindparam, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session

from mi.backfill.archive import in_nightly_window
from mi.core.ids import uuid7
from mi.db import migrate, queue
from mi.db.models import Document, Job, JobState, Source
from mi.extraction.pipeline import (
    CONTRACT_VERSION,
    _document,
    enqueue_documents,
    latest_triage,
    run_jobs,
)
from mi.extraction.store import input_signature
from tests.extraction.conftest import FakeProvider


def test_backfill_extraction_job_is_low_priority_and_nightly_spare_quota_gated(engine):
    with Session(engine) as session, session.begin():
        source = Source(slug="llm-backfill-fixture", name="Fixture", source_type="web")
        session.add(source)
        session.flush()
        document = Document(source_id=source.id, clean_text="historic outlook", backfill=True)
        session.add(document)
        session.flush()
        document_id = document.id

    queued_at = datetime(2026, 10, 30, 2, tzinfo=UTC)
    assert enqueue_documents(engine, "triage", now=queued_at) == 1
    with Session(engine) as session:
        job = next(
            row
            for row in session.scalars(select(Job).where(Job.kind == "extract.triage"))
            if row.payload["document_id"] == str(document_id)
        )
    assert job is not None
    assert job.priority == -100 and job.payload["backfill"] is True
    assert job.run_after.astimezone(UTC) == queued_at

    default_run = run_jobs(
        engine,
        "triage",
        provider=object(),
        now=queued_at,
    )
    assert default_run.completed == 0

    # A caller without quota, or one running after the overnight window, cannot lease it.
    daytime = run_jobs(
        engine,
        "triage",
        provider=object(),
        spare_quota=True,
        now=datetime(2026, 10, 30, 12, tzinfo=UTC),
    )
    default_daytime = run_jobs(
        engine,
        "triage",
        provider=object(),
        now=datetime(2026, 10, 30, 12, tzinfo=UTC),
    )
    no_quota = run_jobs(
        engine,
        "triage",
        provider=object(),
        spare_quota=False,
        now=queued_at,
    )
    assert daytime.completed == default_daytime.completed == no_quota.completed == 0
    with Session(engine) as session:
        job = session.scalar(select(Job).where(Job.kind == "extract.triage"))
        assert job is not None and job.state is JobState.QUEUED
        assert session.get(Document, document_id).backfill is True


def test_backfill_enqueue_without_now_schedules_next_night(engine):
    with Session(engine) as session, session.begin():
        source = Source(
            slug=f"llm-default-time-{uuid.uuid4().hex[:8]}", name="Fixture", source_type="web"
        )
        session.add(source)
        session.flush()
        document = Document(source_id=source.id, clean_text="historic outlook", backfill=True)
        session.add(document)
        session.flush()
        document_id = document.id
    enqueue_documents(engine, "triage")
    with Session(engine) as session:
        job = next(
            row
            for row in session.scalars(select(Job).where(Job.kind == "extract.triage"))
            if row.payload["document_id"] == str(document_id)
        )
    assert job.run_after is not None and in_nightly_window(job.run_after)


def enqueue_legacy_job(engine, stage, document_id):
    """The baseline enqueue payload has no backfill field, even for historical documents."""
    with Session(engine) as session:
        document = _document(session, document_id)
        payload = {
            "document_id": str(document_id),
            "input_signature": input_signature(document),
            "contract_version": CONTRACT_VERSION,
        }
        if stage == "forecasts":
            payload["triage_result_id"] = str(latest_triage(session, document).id)
    # Seed the historical queue contract rather than calling today's queue API
    # against a schema that deliberately predates its window column.
    kind = f"extract.{stage}"
    with engine.begin() as conn:
        job_id = conn.execute(
            text("""
                INSERT INTO jobs (id, kind, payload, idempotency_key, run_after, max_attempts)
                VALUES (:id, :kind, :payload, :key, :after, 200) RETURNING id
            """).bindparams(bindparam("payload", type_=JSONB)),
            {
                "id": uuid7(),
                "kind": kind,
                "payload": payload,
                "key": queue.default_idempotency_key(kind, payload),
                "after": datetime.now(UTC) - timedelta(minutes=1),
            },
        ).scalar_one()
    return queue.EnqueueResult(job_id, True)


@pytest.mark.parametrize("stage", ["triage", "forecasts"])
@pytest.mark.parametrize("lease_limit", [1, 2])
def test_pre_upgrade_backfill_job_at_default_priority_stays_gated(
    engine, backfill_dsn, stage, lease_limit
):
    migrate.downgrade(backfill_dsn, "0005")
    assert migrate.current(engine) == ("0005",)
    night = datetime.now(UTC).replace(hour=2, minute=0, second=0, microsecond=0)
    noon = night.replace(hour=12)
    with Session(engine) as session, session.begin():
        source = Source(
            slug=f"legacy-backfill-{uuid.uuid4().hex[:8]}", name="Fixture", source_type="web"
        )
        session.add(source)
        session.flush()
        document_id = session.scalar(
            text(
                "INSERT INTO documents (source_id, clean_text, backfill)"
                " VALUES (:s, 'historic outlook', true) RETURNING id"
            ),
            {"s": source.id},
        )
        foreground_id = session.scalar(
            text(
                "INSERT INTO documents (source_id, clean_text, backfill)"
                " VALUES (:s, 'current outlook', false) RETURNING id"
            ),
            {"s": source.id},
        )

    triage = {
        "summary": "Outlook",
        "key_points": [],
        "doc_type": "outlook",
        "region_tags": [],
        "sector_tags": [],
        "asset_tags": [],
        "has_forecasts": True,
    }
    provider = FakeProvider(
        {
            str(doc_id): {"triage": triage, "extraction": {"views": [], "forecasts": []}}
            for doc_id in (document_id, foreground_id)
        }
    )
    if stage == "forecasts":
        # Seed the baseline triage storage contract on the historical schema. Modern
        # queue workers require 0017; this fixture proves legacy payloads survive upgrade.
        from mi.extraction.contracts import TRIAGE_SCHEMA
        from mi.extraction.prompts import TRIAGE_PROMPT
        from mi.extraction.store import store_result
        from mi.llm.batching import complete_batched

        with Session(engine) as session, session.begin():
            documents = [_document(session, doc_id) for doc_id in (document_id, foreground_id)]
            outputs = complete_batched(provider, "triage", TRIAGE_PROMPT, TRIAGE_SCHEMA, documents)
            completed = [store_result(session, "triage", doc, outputs[doc.id]) for doc in documents]
            assert len(completed) == 2
        provider.calls.clear()
        provider.preflights.clear()
    queued = enqueue_legacy_job(engine, stage, document_id)
    with Session(engine) as session:
        original = session.execute(
            text("SELECT payload, idempotency_key, priority FROM jobs WHERE id=:id"),
            {"id": queued.job_id},
        ).one()
        original_payload = dict(original.payload)
        original_key = original.idempotency_key
        assert "backfill" not in original_payload
        assert original.priority == 0

    migrate.upgrade(backfill_dsn)
    assert migrate.current(engine) == migrate.heads()
    for context in (
        {"now": noon},
        {"now": noon, "spare_quota": True},
        {"now": night},
        {"now": night, "spare_quota": False},
    ):
        # Keep the sentinel: any unexpected provider execution must fail loudly.
        result = run_jobs(engine, stage, provider=object(), **context)
        assert result.completed == result.failed == result.skipped == 0
        with Session(engine) as session:
            job = session.get(Job, queued.job_id)
            assert job is not None and job.state is JobState.QUEUED and job.priority == 0
            assert job.attempts == 0
            assert job.payload == original_payload and job.idempotency_key == original_key
            assert session.get(Document, document_id).backfill is True

    foreground_job = enqueue_legacy_job(engine, stage, foreground_id)
    result = run_jobs(
        engine, stage, provider=provider, spare_quota=True, now=night, limit=lease_limit
    )
    assert result.completed == lease_limit and result.failed == result.skipped == 0
    assert [d.id for d in provider.calls[0][2]] == [str(foreground_id), str(document_id)][
        :lease_limit
    ]
    if lease_limit == 1:
        with Session(engine) as session:
            assert session.get(Job, foreground_job.job_id).state is JobState.DONE
            assert session.get(Job, queued.job_id).state is JobState.QUEUED
        assert run_jobs(engine, stage, provider=object(), now=night).completed == 0
        result = run_jobs(engine, stage, provider=provider, spare_quota=True, now=night)
        assert result.completed == 1 and result.failed == result.skipped == 0
        assert [d.id for d in provider.calls[1][2]] == [str(document_id)]
    with Session(engine) as session:
        job = session.get(Job, queued.job_id)
        assert job.state is JobState.DONE and job.attempts == 1 and job.priority == 0
        assert job.payload == original_payload and job.idempotency_key == original_key
