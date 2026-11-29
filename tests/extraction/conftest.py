"""Offline provider and independently isolated PostgreSQL databases."""

from __future__ import annotations

import copy
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from mi.core.ids import sha256_text
from mi.db import migrate
from mi.db.engine import make_engine
from mi.db.models import Document, Institution, Person, PublishedAtConfidence, Source, Target
from mi.llm import LLMResult, Provenance
from mi.llm.prompt import render_prompt, schema_version
from mi.llm.validate import parse_and_validate
from tests.work_window_clock import host_work_clock  # noqa: F401


@pytest.fixture
def fixture_docs():
    path = Path(__file__).parents[1] / "fixtures" / "extraction" / "documents.json"
    return json.loads(path.read_text())


class FakeProvider:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []
        self.preflights = []
        self.on_call = None
        self.error = None

    def preflight(self, task):
        self.preflights.append(task)
        return self

    def complete(self, task, prompt, json_schema, documents):
        self.calls.append((task, prompt, list(documents), json_schema))
        if self.error:
            raise self.error
        if self.on_call:
            self.on_call(task, documents)
        # Deliberately reverse output order, so positional result assignment fails.
        raw = {
            "results": [
                {"doc_id": d.id, "result": copy.deepcopy(self.outputs[d.id][task])}
                for d in reversed(documents)
            ]
        }
        rendered = render_prompt(task, prompt, json_schema, documents)
        data, errors = parse_and_validate(json.dumps(raw), json_schema)
        assert not errors, errors
        provenance = Provenance(
            task,
            "fake",
            "api",
            "cheap" if task == "triage" else "strong",
            sha256_text(rendered),
            schema_version(json_schema),
            1,
            str(uuid.uuid4()),
            datetime.now(UTC).isoformat(),
            1,
        )
        return LLMResult(data, json.dumps(raw), provenance)


@pytest.fixture
def engine():
    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MI_TEST_PG_DSN is not set")
    url = make_url(dsn)
    name = f"mi_extraction_{uuid.uuid4().hex}"
    admin = make_engine(dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    created = False
    bind = None
    try:
        try:
            with admin.connect() as conn:
                conn.execute(text(f'CREATE DATABASE "{name}"'))
            created = True
        finally:
            admin.dispose()
        isolated_dsn = url.set(database=name).render_as_string(hide_password=False)
        bind = make_engine(isolated_dsn, poolclass=NullPool)
        migrate.upgrade(isolated_dsn)
        yield bind
    finally:
        if bind is not None:
            bind.dispose()
        if created:
            try:
                with admin.connect() as conn:
                    conn.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
            finally:
                admin.dispose()


@pytest.fixture
def corpus(engine, fixture_docs):
    outputs = {}
    docs = {}
    with Session(engine) as session, session.begin():
        bank = Institution(name="Example Bank", slug="example-bank")
        jane = Person(name="Jane Doe", slug="jane")
        session.add_all([bank, jane])
        session.flush()
        sources = {}
        for publisher in ("bank", "reporter", "heldout"):
            source = Source(
                slug=publisher,
                name=f"Publisher {publisher}",
                source_type="web",
                institution_id=bank.id if publisher == "bank" else None,
            )
            session.add(source)
            session.flush()
            sources[publisher] = source.id
        session.add(Target(id="US.CPI.YOY", name="US CPI year on year", kind="macro"))
        for row in fixture_docs:
            document = Document(
                source_id=sources[row["publisher"]],
                title=row["label"],
                clean_text=row["text"],
                text_sha256=sha256_text(row["text"]),
                published_at=datetime.fromisoformat(row["published_at"]),
                published_at_confidence=PublishedAtConfidence.HIGH,
                backfill=row["backfill"],
            )
            session.add(document)
            session.flush()
            docs[row["label"]] = document.id
            outputs[str(document.id)] = {"triage": row["triage"], "extraction": row["extraction"]}
    return docs, FakeProvider(outputs)
