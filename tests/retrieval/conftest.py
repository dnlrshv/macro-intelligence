"""Postgres fixtures for retrieval tests (marked ``db``; need MI_TEST_PG_DSN).

Each session gets its own freshly created, migrated database on the test server, dropped at
the end; each test runs in a transaction that is rolled back.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import Connection, Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from mi.core.settings import normalise_pg_dsn
from mi.db import migrate
from mi.db.engine import make_engine


@pytest.fixture(scope="session")
def retrieval_engine() -> Iterator[Engine]:
    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MI_TEST_PG_DSN is not set")
    url = make_url(normalise_pg_dsn(dsn))
    name = f"{url.database}_ret_{uuid.uuid4().hex[:8]}"
    admin = make_engine(
        url.render_as_string(hide_password=False),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    created = False
    engine = None
    try:
        try:
            with admin.connect() as conn:
                conn.execute(text(f'CREATE DATABASE "{name}"'))
            created = True
        finally:
            admin.dispose()
        scratch = url.set(database=name).render_as_string(hide_password=False)
        migrate.upgrade(scratch)
        engine = make_engine(scratch, poolclass=NullPool)
        yield engine
    finally:
        if engine is not None:
            engine.dispose()
        if created:
            try:
                with admin.connect() as conn:
                    conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            finally:
                admin.dispose()


@pytest.fixture
def conn(retrieval_engine: Engine) -> Iterator[Connection]:
    with retrieval_engine.connect() as connection:
        trans = connection.begin()
        try:
            yield connection
        finally:
            trans.rollback()
