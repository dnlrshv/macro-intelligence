"""Alembic environment. The URL comes from ``config.attributes["dsn"]`` (set by
``mi.db.migrate``), an existing ``config.attributes["connection"]``, or ``MI_PG_DSN``."""

from __future__ import annotations

from typing import Any

from alembic import context
from sqlalchemy import create_engine, pool

from mi.core.settings import get_settings, normalise_pg_dsn
from mi.db import models  # noqa: F401 - registers tables on Base.metadata
from mi.db.base import Base

config = context.config
target_metadata = Base.metadata


def _dsn() -> str:
    dsn = config.attributes.get("dsn") or config.get_main_option("sqlalchemy.url")
    return normalise_pg_dsn(dsn) if dsn else get_settings().require_pg_dsn()


def _configure(**kwargs: Any) -> None:
    context.configure(
        target_metadata=target_metadata,
        compare_type=True,
        transaction_per_migration=True,
        **kwargs,
    )


def run_migrations_offline() -> None:
    _configure(url=_dsn(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        _configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
        return
    engine = create_engine(_dsn(), poolclass=pool.NullPool)
    with engine.connect() as conn:
        _configure(connection=conn)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
