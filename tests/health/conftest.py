"""Health tests: DB tests run inside a transaction that is rolled back (``extraction_runs`` is
append-only, so rows could not be cleaned up otherwise), against a private database."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from psycopg.errors import InsufficientPrivilege
from sqlalchemy import Connection, Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.pool import NullPool

from mi.db import migrate
from mi.db.engine import make_engine
from tests.db.conftest import (  # noqa: F401  (re-exported fixtures)
    is_insufficient_privilege,
    pg_dsn,
    scratch_dsn,
)
from tests.work_window_clock import host_work_clock  # noqa: F401

NOW = datetime(2026, 10, 28, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _no_system_log(monkeypatch: pytest.MonkeyPatch) -> None:
    """``mi health-watch`` reads refusals back from the system log (mi.health.syslog_recovery).
    In-process tests here read none, unless they replace this; the real ``log show`` is exercised
    in test_syslog_recovery.py."""
    monkeypatch.setattr("mi.health.syslog_recovery.read_records", lambda minutes: [])


SHA = "a" * 64


def days_ago(n: float) -> datetime:
    return NOW - timedelta(days=n)


@pytest.fixture(scope="session")
def health_engine(pg_dsn: str) -> Iterator[Engine]:  # noqa: F811
    url = make_url(pg_dsn)
    name = f"{url.database}_health_{uuid.uuid4().hex[:8]}"
    admin = make_engine(pg_dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    created = False
    engine = None
    try:
        try:
            with admin.connect() as conn:
                conn.execute(text(f'CREATE DATABASE "{name}"'))
            created = True
        except (InsufficientPrivilege, DBAPIError) as exc:  # pragma: no cover - server privileges
            if not is_insufficient_privilege(exc):
                raise
            pytest.skip(f"cannot create a database: {exc}")
        finally:
            admin.dispose()
        dsn = url.set(database=name).render_as_string(hide_password=False)
        migrate.upgrade(dsn)
        engine = make_engine(dsn, poolclass=NullPool)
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
def conn(health_engine: Engine) -> Iterator[Connection]:
    connection = health_engine.connect()
    trans = connection.begin()
    try:
        yield connection
    finally:
        trans.rollback()
        connection.close()


class Seed:
    """Row builders (raw SQL) bound to one connection."""

    def __init__(self, conn: Connection) -> None:
        self.conn = conn

    def _one(self, sql: str, params: dict[str, Any]) -> uuid.UUID:
        return self.conn.execute(text(sql), params).scalar_one()

    def source(
        self,
        slug: str | None = None,
        *,
        enabled: bool = True,
        url: str | None = None,
        source_type: str = "web",
        created_at: datetime | None = None,
    ) -> uuid.UUID:
        """``url`` makes it a collectable source; ``created_at`` defaults to the database's now."""
        slug = slug or f"src-{uuid.uuid4().hex[:8]}"
        return self._one(
            "INSERT INTO sources (slug, name, source_type, enabled, url, created_at)"
            " VALUES (:slug, :slug, :type, :enabled, :url, coalesce(:created, now()))"
            " RETURNING id",
            {
                "slug": slug,
                "enabled": enabled,
                "url": url,
                "type": source_type,
                "created": created_at,
            },
        )

    def document(
        self,
        source_id: uuid.UUID,
        *,
        published_at: datetime | None = None,
        available_at: datetime | None = None,
        first_seen_at: datetime | None = None,
        blob: bool = True,
        parsed: bool = True,
    ) -> uuid.UUID:
        blob_sha = None
        if blob:
            blob_sha = uuid.uuid4().hex + uuid.uuid4().hex
            self.conn.execute(
                text("INSERT INTO blobs (sha256, uri, size_bytes) VALUES (:s, 'x', 1)"),
                {"s": blob_sha},
            )
        first_seen = first_seen_at or NOW
        return self._one(
            """
            INSERT INTO documents (source_id, blob_sha, published_at, published_at_confidence,
                                   first_seen_at, available_at, clean_text, text_sha256)
            VALUES (:src, :blob, CAST(:pub AS timestamptz),
                    CASE WHEN CAST(:pub AS timestamptz) IS NULL THEN 'unknown'
                         ELSE 'high' END::published_at_confidence,
                    :seen, :avail, :txt, :tsha)
            RETURNING id
            """,
            {
                "src": source_id,
                "blob": blob_sha,
                "pub": published_at,
                "seen": first_seen,
                "avail": available_at or first_seen,
                "txt": "body" if parsed else None,
                "tsha": SHA if parsed else None,
            },
        )

    def run(self, task: str, document_id: uuid.UUID | None, *, document_ids: list | None = None):
        return self._one(
            """
            INSERT INTO extraction_runs (task, provider, mode, model, prompt_sha, schema_version,
                                         document_id, document_ids, raw_json)
            VALUES (:task, 'p', 'api', 'm', :sha, '1', :doc, :docs, '{}'::jsonb) RETURNING id
            """,
            {"task": task, "sha": SHA, "doc": document_id, "docs": document_ids or []},
        )

    def forecast(
        self,
        *,
        made_at: datetime,
        horizon_end: datetime | None = None,
        superseded: bool = False,
        superseded_by: uuid.UUID | None = None,
    ) -> uuid.UUID:
        return self._one(
            """
            INSERT INTO forecasts (forecast_key, forecaster_text, unresolved_target_text,
                                   forecast_type, probability, made_at, horizon_end, superseded_at,
                                   superseded_by_id)
            VALUES (:key, 'f', 't', 'probability', 0.5, :made, :hor,
                    CASE WHEN :sup THEN now() END, :sup_by)
            RETURNING id
            """,
            {
                "key": "fk1:" + uuid.uuid4().hex + uuid.uuid4().hex,
                "made": made_at,
                "hor": horizon_end,
                "sup": superseded,
                "sup_by": superseded_by,
            },
        )

    def resolution(self, forecast_id: uuid.UUID, *, evaluated_at: datetime | None) -> uuid.UUID:
        return self._one(
            "INSERT INTO resolutions (forecast_id, horizon_mult, evaluated_at, input_snapshot,"
            " outcome) VALUES (:f, 1, :ev, '{}'::jsonb, 'hit') RETURNING id",
            {"f": forecast_id, "ev": evaluated_at},
        )

    def score(self, forecast_id: uuid.UUID, resolution_id: uuid.UUID) -> uuid.UUID:
        return self._one(
            "INSERT INTO scores (forecast_id, resolution_id, metric, policy_version)"
            " VALUES (:f, :r, 'brier', 'v1') RETURNING id",
            {"f": forecast_id, "r": resolution_id},
        )

    def collect_job(
        self,
        source_id: uuid.UUID | None,
        *,
        state: str = "done",
        finished_at: datetime | None = None,
        result: dict | None = None,
        kind: str = "collect",
    ) -> uuid.UUID:
        payload = {} if source_id is None else {"source_id": str(source_id)}
        leased = state == "leased"
        return self._one(
            """
            INSERT INTO jobs (kind, payload, idempotency_key, state, result, finished_at,
                              lease_token, lease_until)
            VALUES (:kind, CAST(:payload AS jsonb), :key, CAST(:state AS job_state),
                    CAST(:result AS jsonb), :fin,
                    CASE WHEN :leased THEN gen_random_uuid() END,
                    CASE WHEN :leased THEN now() + interval '1 hour' END)
            RETURNING id
            """,
            {
                "kind": kind,
                "payload": json.dumps(payload),
                "key": uuid.uuid4().hex,
                "state": state,
                "result": None if result is None else json.dumps(result),
                "fin": finished_at,
                "leased": leased,
            },
        )


@pytest.fixture
def seed(conn: Connection) -> Seed:
    return Seed(conn)
