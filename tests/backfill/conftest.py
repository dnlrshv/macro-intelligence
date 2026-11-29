from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from mi.core.settings import Settings
from mi.db import migrate
from mi.db.engine import make_engine
from tests.work_window_clock import host_work_clock  # noqa: F401


@pytest.fixture
def backfill_dsn() -> Iterator[str]:
    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MI_TEST_PG_DSN is not set")
    url = make_url(dsn)
    name = f"{url.database}_backfill_{uuid.uuid4().hex[:8]}"
    admin = make_engine(dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    created = False
    try:
        try:
            with admin.connect() as conn:
                conn.execute(text(f'CREATE DATABASE "{name}"'))
            created = True
        finally:
            admin.dispose()
        scratch = url.set(database=name).render_as_string(hide_password=False)
        # Collectors and workers commit using their own connections. A database per test
        # isolates every table, including append-only audit rows that cannot be deleted.
        migrate.upgrade(scratch)
        yield scratch
    finally:
        if created:
            try:
                with admin.connect() as conn:
                    conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            finally:
                admin.dispose()


@pytest.fixture
def engine(backfill_dsn: str) -> Iterator[Engine]:
    db = make_engine(backfill_dsn, poolclass=NullPool)
    yield db
    db.dispose()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    root = tmp_path / "data"
    root.mkdir()
    return Settings(data_root=root, allow_any_data_root=True)


@pytest.fixture
def clean_backfill_rows(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "DELETE FROM job_attempts WHERE job_id IN (SELECT id FROM jobs WHERE kind='backfill.archive')"
            )
        )
        conn.execute(text("DELETE FROM jobs WHERE kind='backfill.archive'"))
        conn.execute(text("DELETE FROM backfill_ranges"))
