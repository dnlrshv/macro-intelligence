"""Engine and session helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Connection, Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from mi.core.settings import get_settings, normalise_pg_dsn

# Where a DB helper runs: an Engine (own transaction, committed on success) or the caller's
# Connection/Session transaction (the caller commits).
Bind = Engine | Connection | Session


def make_engine(dsn: str | None = None, **kwargs: Any) -> Engine:
    """Engine for ``dsn`` (default ``MI_PG_DSN``)."""
    url = normalise_pg_dsn(dsn) if dsn else get_settings().require_pg_dsn()
    kwargs.setdefault("pool_pre_ping", True)
    return create_engine(url, **kwargs)


def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def connection_for(bind: Bind) -> Iterator[Connection]:
    """A connection for ``bind``: a new committed transaction for an Engine, otherwise the
    caller's own connection/transaction."""
    if isinstance(bind, Engine):
        with bind.begin() as conn:
            yield conn
    elif isinstance(bind, Session):
        yield bind.connection()
    else:
        yield bind


@event.listens_for(Engine, "before_cursor_execute")
def _window_query_deadline(conn, cursor, statement, parameters, context, executemany) -> None:
    from mi.ops.window import remaining_seconds

    seconds = remaining_seconds()
    if seconds is not None and conn.dialect.name == "postgresql":
        # LOCAL settings reset with commit/rollback and cover queries/transactions still
        # in the server when the independent watchdog has to kill the client process.
        millis = max(1, int(seconds * 1000))
        # The application's cursor may be a named/server-side cursor for streamed
        # documents. SET must use a regular cursor on that same transaction, and
        # must tighten rather than replace any stricter owner/server timeout.
        with cursor.connection.cursor() as settings_cursor:
            settings_cursor.execute(
                "SELECT set_config('statement_timeout', least(nullif("
                "(extract(epoch FROM current_setting('statement_timeout')::interval)*1000)::bigint, 0), "
                "%s)::text, true), "
                "set_config('idle_in_transaction_session_timeout', least(nullif("
                "(extract(epoch FROM current_setting('idle_in_transaction_session_timeout')::interval)*1000)::bigint, 0), "
                "%s)::text, true)",
                (millis, millis),
            )
