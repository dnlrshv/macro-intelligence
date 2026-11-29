"""Guard the annotation fixtures against erasing the supplied database."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from mi.db.engine import make_engine
from tests.annotation import conftest as fixtures


@pytest.mark.parametrize("test_dsn", [None, ""])
def test_pg_dsn_never_falls_back_to_runtime_database(monkeypatch, test_dsn):
    monkeypatch.setenv("MI_POSTGRES_DSN", "postgresql://unused/runtime_database")
    if test_dsn is None:
        monkeypatch.delenv("MI_TEST_PG_DSN", raising=False)
    else:
        monkeypatch.setenv("MI_TEST_PG_DSN", test_dsn)

    with pytest.raises(pytest.skip.Exception, match="MI_TEST_PG_DSN is not set"):
        fixtures.pg_dsn.__wrapped__()


@pytest.mark.parametrize("failure", ["migration", "test_body"])
def test_isolated_database_is_cleaned_up_after_failure(monkeypatch, failure):
    admin, bound = MagicMock(), MagicMock()
    factory = MagicMock(side_effect=[admin, bound])
    upgrade = MagicMock(
        side_effect=RuntimeError("migration failed") if failure == "migration" else None
    )
    monkeypatch.setattr(fixtures, "make_engine", factory)
    monkeypatch.setattr(fixtures.migrate, "upgrade", upgrade)
    source_dsn = "postgresql+psycopg://tester:secret@localhost:55433/source?sslmode=disable"
    fixture = fixtures.engine.__wrapped__(source_dsn)

    with pytest.raises(RuntimeError, match="failed"):
        if failure == "migration":
            next(fixture)
        else:
            assert next(fixture) is bound
            fixture.throw(RuntimeError("test body failed"))

    isolated_dsn = upgrade.call_args.args[0]
    isolated_url = make_url(isolated_dsn)
    assert isolated_url.database.startswith("mi_annotation_")
    assert isolated_url.database != "source"
    assert isolated_url.set(database="source") == make_url(source_dsn)
    statements = [
        str(call.args[0])
        for call in admin.connect.return_value.__enter__.return_value.execute.call_args_list
    ]
    assert statements == [
        f'CREATE DATABASE "{isolated_url.database}"',
        f'DROP DATABASE IF EXISTS "{isolated_url.database}" WITH (FORCE)',
    ]
    factory.assert_any_call(source_dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    assert admin.dispose.call_count == 2
    if failure == "test_body":
        factory.assert_any_call(isolated_dsn, poolclass=NullPool)
        bound.dispose.assert_called_once()


@pytest.mark.db
def test_engine_preserves_source_database_and_removes_isolated_database(pg_dsn):
    source = make_engine(pg_dsn)
    sentinel = f"annotation_sentinel_{uuid.uuid4().hex}"
    fixture = fixtures.engine.__wrapped__(pg_dsn)
    try:
        with source.begin() as conn:
            original_annotations = conn.scalar(text("SELECT to_regclass('public.annotations')"))
            conn.execute(text(f'CREATE TABLE "{sentinel}" (value integer)'))
            conn.execute(text(f'INSERT INTO "{sentinel}" VALUES (42)'))
        try:
            isolated = next(fixture)
            name = isolated.url.database
            assert name != source.url.database
            assert name.startswith("mi_annotation_")
            with isolated.connect() as conn:
                assert (
                    conn.scalar(text("SELECT to_regclass('public.annotations')")) == "annotations"
                )
                assert conn.scalar(text(f"SELECT to_regclass('public.{sentinel}')")) is None
            with source.connect() as conn:
                assert conn.scalar(text(f'SELECT value FROM "{sentinel}"')) == 42
                assert (
                    conn.scalar(text("SELECT to_regclass('public.annotations')"))
                    == original_annotations
                )
        finally:
            fixture.close()
        with source.connect() as conn:
            assert conn.scalar(text(f'SELECT value FROM "{sentinel}"')) == 42
            assert (
                conn.scalar(
                    text("SELECT count(*) FROM pg_database WHERE datname = :name"), {"name": name}
                )
                == 0
            )
    finally:
        with source.begin() as conn:
            conn.execute(text(f'DROP TABLE IF EXISTS "{sentinel}"'))
        source.dispose()
