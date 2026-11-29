"""Isolated PostgreSQL fixture for institutional persistence tests."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from mi.core.settings import normalise_pg_dsn
from mi.db import migrate
from mi.db.engine import make_engine


@pytest.fixture(scope="session")
def institutional_engine() -> Iterator[Engine]:
    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MI_TEST_PG_DSN is not set")
    dsn = normalise_pg_dsn(dsn)
    url = make_url(dsn)
    name = f"mi_institutional_{uuid.uuid4().hex[:16]}"
    admin = make_engine(dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    created = False
    engine = None
    try:
        try:
            with admin.connect() as conn:
                conn.exec_driver_sql(f'CREATE DATABASE "{name}"')
            created = True
        finally:
            admin.dispose()
        isolated_dsn = url.set(database=name).render_as_string(hide_password=False)
        migrate.upgrade(isolated_dsn)
        engine = make_engine(isolated_dsn, poolclass=NullPool)
        yield engine
    finally:
        if engine is not None:
            engine.dispose()
        if created:
            try:
                with admin.connect() as conn:
                    conn.exec_driver_sql(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            finally:
                admin.dispose()
