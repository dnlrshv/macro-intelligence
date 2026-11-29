"""Offline integration tests on disposable local Postgres databases, per Q8a TEST ENV."""

import os
import socket
import uuid
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from mi.core.settings import Settings, get_settings, normalise_pg_dsn
from mi.db import migrate
from mi.db.engine import make_engine
from mi.ops import window
from mi.ops.pgtools import PgToolError, libpq_connection

LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
NONEXISTENT_PGPASS = "/nonexistent/mi_test_pgpass"
NONEXISTENT_PGSERVICEFILE = "/nonexistent/mi_test_pg_service.conf"
NONEXISTENT_PGSYSCONFDIR = "/nonexistent/mi_test_pg_sysconf"


def sanitize_pg_env(monkeypatch: pytest.MonkeyPatch | None = None) -> dict[str, str]:
    assert not os.path.exists(NONEXISTENT_PGPASS)
    assert not os.path.exists(NONEXISTENT_PGSERVICEFILE)
    assert not os.path.exists(NONEXISTENT_PGSYSCONFDIR)
    for key in tuple(os.environ):
        if key.startswith("PG"):
            if monkeypatch is not None:
                monkeypatch.delenv(key, raising=False)
            else:
                os.environ.pop(key, None)
    neutral = {
        "PGPASSFILE": NONEXISTENT_PGPASS,
        "PGSERVICEFILE": NONEXISTENT_PGSERVICEFILE,
        "PGSYSCONFDIR": NONEXISTENT_PGSYSCONFDIR,
    }
    for key, value in neutral.items():
        if monkeypatch is not None:
            monkeypatch.setenv(key, value)
        else:
            os.environ[key] = value
    return {"passfile": NONEXISTENT_PGPASS}


def validate_test_pg_dsn(dsn: str) -> str:
    raw = dsn.strip()
    assert raw, "test DSN must not be blank"
    try:
        normalised = normalise_pg_dsn(raw)
        libpq_connection(normalised)
        url = make_url(normalised)
    except (PgToolError, ArgumentError, ValueError) as exc:
        raise AssertionError(str(exc)) from exc
    query = dict(url.query)
    host = url.host if url.host is not None else query.get("host")
    assert (
        isinstance(host, str)
        and "," not in host
        and (host in LOOPBACK_HOSTS or (host.startswith("/") and not host.startswith("//")))
    ), f"test DSN host must be loopback or local unix socket directory, got {host!r}"
    if url.port is not None:
        assert 1 <= url.port <= 65535, f"test DSN port must be in 1..65535, got {url.port!r}"
    if "port" in query:
        raw_port = query["port"]
        assert (
            isinstance(raw_port, str)
            and raw_port.isascii()
            and raw_port.isdigit()
            and 1 <= int(raw_port) <= 65535
        ), f"test DSN query port must be an integer in 1..65535, got {raw_port!r}"
    assert not url.password, "test DSN must not contain a password"
    assert url.database and url.database != "mi", (
        f"test DSN must target a non-production database, got {url.database!r}"
    )
    return normalised


def _read_pg_dsn() -> str:
    sanitize_pg_env()
    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn or not dsn.strip():
        pytest.skip("MI_TEST_PG_DSN is not set")
    return validate_test_pg_dsn(dsn)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    sanitize_pg_env(monkeypatch)

    def refuse(*args, **kwargs):
        pytest.fail("unexpected network call; inject a recorded response")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(httpx.Client, "send", refuse)


@pytest.fixture
def clock(monkeypatch):
    value = [datetime(2026, 11, 15, 12, tzinfo=UTC)]
    monkeypatch.setattr(window, "utc_now", lambda: value[0])
    # Modules import this helper directly; keep every consumer on the same host clock.
    for name in [
        "mi.collectors.scheduler",
        "mi.collectors.rss",
        "mi.extraction.pipeline",
        "mi.backfill.archive",
    ]:
        import importlib

        module = importlib.import_module(name)
        if hasattr(module, "utc_now"):
            monkeypatch.setattr(module, "utc_now", lambda: value[0])
    return value


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    get_settings.cache_clear()
    yield Settings()
    get_settings.cache_clear()


@pytest.fixture
def pg_dsn() -> str:
    return _read_pg_dsn()


@pytest.fixture
def engine(pg_dsn: str | None = None):
    connect_args = sanitize_pg_env()
    dsn = validate_test_pg_dsn(pg_dsn) if pg_dsn is not None else _read_pg_dsn()
    url = make_url(dsn)
    name = f"mi_q8a_{uuid.uuid4().hex}"
    assert name != url.database and name.startswith("mi_q8a_")
    test_url = url.set(database=name)
    assert test_url.database == name and test_url.database != url.database
    test_dsn = validate_test_pg_dsn(test_url.render_as_string(hide_password=False))
    admin = make_engine(dsn, isolation_level="AUTOCOMMIT", connect_args=connect_args)
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
        try:
            migrate.upgrade(test_dsn)
            bound = make_engine(test_dsn, connect_args=connect_args)
            try:
                assert bound.url.database == name and not bound.url.password
                yield bound
            finally:
                bound.dispose()
        finally:
            with admin.connect() as conn:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    finally:
        admin.dispose()


@pytest.fixture
def write_snapshot(request, tmp_path, monkeypatch):
    from tests.annotation.conftest import write_snapshot as fixture

    return fixture.__wrapped__(tmp_path, monkeypatch)


@pytest.fixture
def inference(monkeypatch):
    from tests.annotation.test_runner import inference as fixture

    return fixture.__wrapped__(monkeypatch)
