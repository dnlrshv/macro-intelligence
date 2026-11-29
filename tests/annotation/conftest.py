"""Annotation storage and quota tests with isolated database and offline fixtures."""

from __future__ import annotations

import json
import os
import socket
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from mi.core.settings import get_settings, normalise_pg_dsn
from mi.db import migrate
from mi.db.engine import make_engine
from mi.llm.quota import GOOGLE_CLAUDE_GPT_GROUP, GOOGLE_GEMINI_GROUP, QUOTA_STATUS_ENV
from tests.work_window_clock import host_work_clock  # noqa: F401

FIXED_NOW = datetime(2026, 11, 11, 22, 0, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee no network access occurs in any Q2c test."""

    def _refuse(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"network access is forbidden in Q2c tests: {args!r}")

    monkeypatch.setattr(urllib.request, "urlopen", _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.delenv("MI_ANNOTATION_KILL_SWITCH", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    get_settings.cache_clear()
    try:
        yield root
    finally:
        get_settings.cache_clear()


@pytest.fixture
def write_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
    def _writer(
        *,
        as_of: str = "2026-11-11T21:50:00Z",
        gemini_pct_used: float = 20.0,
        gemini_resets_at: str = "2026-11-12T10:00:00Z",
        claude_gpt_pct_used: float = 0.0,
        claude_gpt_resets_at: str = "2026-11-18T10:00:00Z",
        codex_pct_used: float = 30.0,
        codex_resets_at: str = "2026-11-12T18:00:00Z",
        baba_pct_used: float = 10.0,
        baba_resets_at: str = "2026-11-15T10:00:00Z",
    ) -> Path:
        # Burst windows must share the snapshot's clock, including when callers override as_of.
        burst_reset = (
            (datetime.fromisoformat(as_of) + timedelta(hours=4)).isoformat().replace("+00:00", "Z")
        )
        payload = {
            "codex": {
                "confidence": "live",
                "as_of": as_of,
                "pct_used": codex_pct_used,
                "resets_at": codex_resets_at,
                "expiry_dates": [],
            },
            "baba": {
                "confidence": "estimated",
                "as_of": as_of,
                "pct_used": baba_pct_used,
                "resets_at": baba_resets_at,
                "expiry_dates": [],
            },
            "google": {
                "confidence": "live",
                "as_of": as_of,
                "pct_used": gemini_pct_used,
                "resets_at": gemini_resets_at,
                "expiry_dates": [],
                "window_days": 7,
                "buckets": [
                    {
                        "group": GOOGLE_GEMINI_GROUP,
                        "window": "weekly",
                        "pct_used": gemini_pct_used,
                        "resets_at": gemini_resets_at,
                    },
                    {
                        "group": GOOGLE_GEMINI_GROUP,
                        "window": "5h",
                        "pct_used": 5.0,
                        "resets_at": burst_reset,
                    },
                    {
                        "group": GOOGLE_CLAUDE_GPT_GROUP,
                        "window": "weekly",
                        "pct_used": claude_gpt_pct_used,
                        "resets_at": claude_gpt_resets_at,
                    },
                    {
                        "group": GOOGLE_CLAUDE_GPT_GROUP,
                        "window": "5h",
                        "pct_used": 0.0,
                        "resets_at": burst_reset,
                    },
                ],
            },
        }
        path = tmp_path / "quota_status.json"
        path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        monkeypatch.setenv(QUOTA_STATUS_ENV, str(path))
        return path

    return _writer


@pytest.fixture(scope="session")
def pg_dsn() -> str:
    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MI_TEST_PG_DSN is not set")
    return normalise_pg_dsn(dsn)


@pytest.fixture(scope="session")
def engine(pg_dsn: str) -> Iterator[Engine]:
    url = make_url(pg_dsn)
    name = f"mi_annotation_{uuid.uuid4().hex}"
    isolated_dsn = url.set(database=name).render_as_string(hide_password=False)
    admin = make_engine(pg_dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    created = False
    bound = None
    try:
        try:
            with admin.connect() as conn:
                conn.execute(text(f'CREATE DATABASE "{name}"'))
            created = True
        finally:
            admin.dispose()
        migrate.upgrade(isolated_dsn)
        bound = make_engine(isolated_dsn, poolclass=NullPool)
        yield bound
    finally:
        if bound is not None:
            bound.dispose()
        if created:
            try:
                with admin.connect() as conn:
                    conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            finally:
                admin.dispose()


def _admin(pg_dsn: str) -> Engine:
    return make_engine(pg_dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)


def _drop_database(pg_dsn: str, name: str) -> None:
    admin = _admin(pg_dsn)
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def migrated_template(pg_dsn: str) -> Iterator[str]:
    """A migrated database, built once per worker, that :func:`fresh_engine` clones."""
    name = f"mi_annotation_tmpl_{uuid.uuid4().hex[:16]}"
    admin = _admin(pg_dsn)
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
    finally:
        admin.dispose()
    try:
        migrate.upgrade(make_url(pg_dsn).set(database=name).render_as_string(hide_password=False))
        yield name
    finally:
        _drop_database(pg_dsn, name)


@pytest.fixture
def fresh_engine(pg_dsn: str, migrated_template: str) -> Iterator[Engine]:
    """A fresh, migrated database for one test (a clone of :func:`migrated_template`).

    Paid API seats of a first-party provider all bill to the provider's one account
    (``mi.llm.billing``), so tests of its ledger, budget and billing stops each get their own
    database instead of a private account name in the shared one."""
    name = f"mi_annotation_{uuid.uuid4().hex[:16]}"
    admin = _admin(pg_dsn)
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}" TEMPLATE "{migrated_template}"'))
    finally:
        admin.dispose()
    bound = make_engine(
        make_url(pg_dsn).set(database=name).render_as_string(hide_password=False),
        poolclass=NullPool,
    )
    try:
        yield bound
    finally:
        bound.dispose()
        _drop_database(pg_dsn, name)


@pytest.fixture
def teacher_engine(fresh_engine: Engine) -> Engine:
    """An isolated runner database with a valid fake target and a current sync marker."""
    from sqlalchemy.orm import Session

    from mi.db.events import record_event
    from mi.db.models import Target
    from mi.registry.loader import REGISTRY_SYNC_EVENT, registry_version

    with Session(fresh_engine) as session, session.begin():
        session.add(Target(id="FIXTURE.TARGET", name="Fake target registry", kind="macro"))
        record_event(
            session, REGISTRY_SYNC_EVENT, payload={"target_registry_version": registry_version()}
        )
    return fresh_engine
