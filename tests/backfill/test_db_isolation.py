"""Committed collector/extraction state must never leak into the next backfill test."""

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.db import queue
from mi.db.models import BackfillRange, Document, Job, JobAttempt, Source


@pytest.mark.parametrize("case", ["first", "second"])
def test_each_backfill_test_starts_with_an_empty_database(engine, case):
    with Session(engine) as session, session.begin():
        for model in (Source, Document, Job, JobAttempt, BackfillRange):
            assert session.scalar(select(func.count()).select_from(model)) == 0
        source = Source(slug=case, name="Isolation fixture", source_type="web")
        session.add(source)
        session.flush()
        document = Document(source_id=source.id, clean_text="Queued foreground extraction")
        session.add(document)
        session.flush()
        queue.enqueue(session, "extract.triage", {"document_id": str(document.id)})
    # Intentionally leave committed rows, as real collectors and extraction workers do.
