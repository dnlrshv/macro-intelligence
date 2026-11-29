"""Fixtures for the importer tests. DB tests reuse the session database of ``tests/db``."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine

from mi.core.settings import Settings, get_settings
from mi.db import migrate
from mi.db.engine import make_engine
from tests.db.conftest import engine, pg_dsn, scratch_dsn  # noqa: F401 - fixtures
from tests.importers import legacy_fixture as lf
from tests.work_window_clock import host_work_clock  # noqa: F401


@pytest.fixture(autouse=True)
def _isolate_mi_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("MI_DATA_ROOT", "MI_PG_DSN", "MI_ALLOW_ANY_DATA_ROOT"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_root=tmp_path / "data", allow_any_data_root=True)


@pytest.fixture
def fx(tmp_path: Path) -> lf.Fixture:
    return lf.build(tmp_path)


@pytest.fixture
def pg(scratch_dsn: str) -> Iterator[Engine]:  # noqa: F811
    """An empty, migrated database of its own for every test."""
    migrate.upgrade(scratch_dsn)
    eng = make_engine(scratch_dsn)
    yield eng
    eng.dispose()
