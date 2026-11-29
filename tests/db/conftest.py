"""Postgres fixtures. DB tests need MI_TEST_PG_DSN and are skipped without it.

The session wipes the ``public`` schema of the test database once, migrates it to head, and
hands out one engine. Tests create their own uniquely keyed rows; ``extraction_runs`` and
``events`` are append-only (even TRUNCATE is refused), so nothing is truncated globally.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from psycopg.errors import InsufficientPrivilege
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.pool import NullPool

from mi.core.settings import normalise_pg_dsn
from mi.db import migrate
from mi.db.engine import make_engine
from tests.work_window_clock import host_work_clock  # noqa: F401

_ENGINES: dict[str, Engine] = {}
_ENGINE_REFS: dict[str, int] = {}


def is_insufficient_privilege(exc: BaseException) -> bool:
    return isinstance(exc, InsufficientPrivilege) or isinstance(
        getattr(exc, "orig", None), InsufficientPrivilege
    )


@pytest.fixture(scope="session")
def pg_dsn() -> str:
    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MI_TEST_PG_DSN is not set")
    return normalise_pg_dsn(dsn)


def reset_database(dsn: str) -> None:
    engine = make_engine(dsn, poolclass=NullPool)
    try:
        with engine.begin() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
            conn.execute(text("CREATE SCHEMA public"))
            conn.execute(text("DROP EXTENSION IF EXISTS vector"))
    finally:
        engine.dispose()


@pytest.fixture(scope="session")
def engine(pg_dsn: str) -> Iterator[Engine]:
    eng = _ENGINES.get(pg_dsn)
    if eng is None:
        reset_database(pg_dsn)
        migrate.upgrade(pg_dsn)
        eng = make_engine(pg_dsn, poolclass=NullPool)
        _ENGINES[pg_dsn] = eng
    _ENGINE_REFS[pg_dsn] = _ENGINE_REFS.get(pg_dsn, 0) + 1
    try:
        yield eng
    finally:
        _ENGINE_REFS[pg_dsn] -= 1
        if _ENGINE_REFS[pg_dsn] <= 0:
            _ENGINE_REFS.pop(pg_dsn, None)
            cached = _ENGINES.pop(pg_dsn, None)
            if cached is not None:
                cached.dispose()


@pytest.fixture
def clean_jobs(engine: Engine) -> Engine:
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE jobs, job_attempts"))
    return engine


@pytest.fixture
def scratch_dsn(pg_dsn: str) -> Iterator[str]:
    """A brand-new empty database on the test server (skipped without CREATEDB rights)."""
    url = make_url(pg_dsn)
    name = f"{url.database}_scratch_{uuid.uuid4().hex[:8]}"
    admin = make_engine(pg_dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    created = False
    try:
        try:
            with admin.connect() as conn:
                conn.execute(text(f'CREATE DATABASE "{name}"'))
            created = True
        except (InsufficientPrivilege, DBAPIError) as exc:  # pragma: no cover - server privileges
            if not is_insufficient_privilege(exc):
                raise
            pytest.skip(f"cannot create a scratch database: {exc}")
        finally:
            admin.dispose()
        yield url.set(database=name).render_as_string(hide_password=False)
    finally:
        if created:
            try:
                with admin.connect() as conn:
                    conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            finally:
                admin.dispose()
