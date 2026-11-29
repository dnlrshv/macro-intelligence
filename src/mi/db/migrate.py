"""Programmatic Alembic commands (used by ``mi db`` and tests)."""

from __future__ import annotations

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine

from mi.core.settings import get_settings, normalise_pg_dsn

SCRIPT_LOCATION = "mi.db:migrations"


def alembic_config(dsn: str | None = None) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", SCRIPT_LOCATION)
    # Passed as an attribute, not an ini option, so '%' in passwords needs no escaping.
    cfg.attributes["dsn"] = normalise_pg_dsn(dsn) if dsn else get_settings().require_pg_dsn()
    return cfg


def script_directory() -> ScriptDirectory:
    cfg = Config()
    cfg.set_main_option("script_location", SCRIPT_LOCATION)
    return ScriptDirectory.from_config(cfg)


def heads() -> tuple[str, ...]:
    return tuple(script_directory().get_heads())


def upgrade(dsn: str | None = None, revision: str = "head") -> None:
    command.upgrade(alembic_config(dsn), revision)


def downgrade(dsn: str | None = None, revision: str = "base") -> None:
    command.downgrade(alembic_config(dsn), revision)


def current(engine: Engine) -> tuple[str, ...]:
    """Revisions the database is stamped at (empty when unmigrated)."""
    with engine.connect() as conn:
        return tuple(MigrationContext.configure(conn).get_current_heads())
