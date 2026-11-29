"""The health command reports missing Chromium before touching Postgres (offline)."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import get_settings
from tests.collectors.fake_playwright import World


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
@pytest.mark.parametrize("override", [False, True], ids=["default-path", "effective-path"])
def test_health_fails_missing_chromium_before_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, as_json: bool, override: bool
) -> None:
    browsers = tmp_path / ("cache/ms-playwright" if override else "playwright-browsers")
    if override:
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(browsers))
    else:
        monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    executable = browsers / "chromium-current" / "chrome"
    world = World(executable_path=str(executable))
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setenv("MI_PG_DSN", "postgresql+psycopg://unused@localhost:55433/unused")
    monkeypatch.setattr("mi.collectors.browser.default_playwright", world.factory)
    database = Mock(side_effect=AssertionError("browser check must precede database access"))
    monkeypatch.setattr("mi.db.engine.make_engine", database)
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(app, ["health", *(["--json"] if as_json else [])])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 2, result.output
    assert "browser chromium check failed" in result.output
    assert str(executable) in result.output
    assert "uv run playwright install chromium" in result.output
    assert world.launch_attempts == []
    assert world.started == world.stopped == 1
    assert world.env_at_start["PLAYWRIGHT_BROWSERS_PATH"] == str(browsers)
    database.assert_not_called()


def test_health_checks_installed_chromium_without_launching_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime

    from mi.health.model import HealthReport

    world = World()
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setenv("MI_PG_DSN", "postgresql+psycopg://unused@localhost:55433/unused")
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    monkeypatch.setattr("mi.collectors.browser.default_playwright", world.factory)
    engine = Mock()
    monkeypatch.setattr("mi.db.engine.make_engine", Mock(return_value=engine))
    monkeypatch.setattr(
        "mi.health.queries.collect_health",
        Mock(return_value=HealthReport(datetime.now(UTC), (), ())),
    )
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(app, ["health", "--json"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert world.started == world.stopped == 1
    assert world.launch_attempts == []
    assert world.env_at_start["PLAYWRIGHT_BROWSERS_PATH"] == str(tmp_path / "playwright-browsers")
    engine.dispose.assert_called_once()


def test_health_guards_data_root_before_starting_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.core.guard import DataRootError

    world = World()
    monkeypatch.setenv("MI_PG_DSN", "postgresql+psycopg://unused@localhost:55433/unused")
    monkeypatch.setattr("mi.collectors.browser.default_playwright", world.factory)
    monkeypatch.setattr(
        "mi.core.guard.check_data_root", Mock(side_effect=DataRootError("volume not mounted"))
    )
    database = Mock(side_effect=AssertionError("must not access database"))
    monkeypatch.setattr("mi.db.engine.make_engine", database)
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(app, ["health"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 2 and "volume not mounted" in result.output
    assert world.started == 0
    database.assert_not_called()


@pytest.mark.parametrize("installed", ["full-only", "shell-only"])
def test_health_preflight_uses_public_headless_launch_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed: str
) -> None:
    from mi.collectors.browser import BrowserUnavailableError, check_chromium_executable

    full, shell = tmp_path / "full-chromium", tmp_path / "headless-shell"
    (full if installed == "full-only" else shell).touch()
    world = World(executable_path=str(full), headless_executable_path=str(shell))
    monkeypatch.setattr("mi.collectors.browser.default_playwright", world.factory)
    if installed == "shell-only":
        assert check_chromium_executable(tmp_path) == shell
    else:
        with pytest.raises(BrowserUnavailableError, match=str(shell)):
            check_chromium_executable(tmp_path)
    assert world.launch_attempts == []
    assert world.started == world.stopped == 1
