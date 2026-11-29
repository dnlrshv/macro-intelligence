"""Process-wide settings, read from ``MI_*`` environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from mi.core.redistribution import (
    DEFAULT_PREMIUM_BODIES,
    DEFAULT_PREMIUM_SUMMARY_GRACE_DAYS,
    PremiumBodyPolicy,
)

DEFAULT_DATA_ROOT = Path("/Volumes/mi-archive/market-intelligence")


class Settings(BaseSettings):
    """Runtime configuration.

    ``MI_DATA_ROOT``           root for blobs, logs, caches and exports (ARCHIVE).
    ``MI_PG_DSN``              SQLAlchemy URL of the Postgres database.
    ``MI_ALLOW_ANY_DATA_ROOT`` tests/CI only: skip the data-root volume checks.
    ``MI_QUOTA_STATUS_PATH``   read-only path to the trading-bot quota_status.json snapshot.
    ``MI_OWNER_ID``            the owner whose ``my_picks`` rank web collection first (unset: only
                               the ``sources.my_pick`` flag does).
    ``MI_WEB_VISIT_SECONDS`` / ``MI_WEB_VISIT_NEW_DOCUMENTS`` / ``MI_WEB_VISIT_PAGES``
                               per-visit budget of a scheduled web collection (0 = unlimited);
                               a source overrides it with ``config.visit_budget``.
    ``MI_PREMIUM_BODIES``      owner redistribution policy for premium-session bodies.
    ``MI_PREMIUM_SUMMARY_GRACE_DAYS``
                               grace before a missing or expired session releases its summaries.
    """

    model_config = SettingsConfigDict(env_prefix="MI_", extra="ignore", frozen=True)

    data_root: Path = DEFAULT_DATA_ROOT
    pg_dsn: str | None = Field(default=None, repr=False)
    allow_any_data_root: bool = False
    quota_status_path: Path | None = None
    owner_id: str | None = None
    web_visit_seconds: float | None = None
    web_visit_new_documents: int | None = None
    web_visit_pages: int | None = None

    premium_bodies: PremiumBodyPolicy = DEFAULT_PREMIUM_BODIES
    premium_summary_grace_days: int = Field(DEFAULT_PREMIUM_SUMMARY_GRACE_DAYS, ge=0)

    @field_validator("quota_status_path", mode="before")
    @classmethod
    def _normalise_quota_status_path(cls, value: Path | str | None) -> Path | None:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return Path(value.strip()) if isinstance(value, str) else value

    @field_validator("pg_dsn")
    @classmethod
    def _normalise_dsn(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return normalise_pg_dsn(value.strip())

    def require_pg_dsn(self) -> str:
        if not self.pg_dsn:
            raise RuntimeError("MI_PG_DSN is not set")
        return self.pg_dsn


def normalise_pg_dsn(dsn: str) -> str:
    """Make plain ``postgres(ql)://`` URLs use the psycopg 3 driver."""
    for prefix in ("postgresql://", "postgres://"):
        if dsn.startswith(prefix):
            return "postgresql+psycopg://" + dsn[len(prefix) :]
    return dsn


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
