"""`mi db upgrade|current|export`."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import inspect
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import get_settings
from mi.db import migrate
from mi.db.engine import make_engine

runner = CliRunner()


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MI_PG_DSN", "MI_DATA_ROOT", "MI_ALLOW_ANY_DATA_ROOT"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_db_help_lists_commands() -> None:
    result = runner.invoke(app, ["db", "--help"])
    assert result.exit_code == 0
    for cmd in ("upgrade", "current", "export"):
        assert cmd in result.output


def test_db_commands_need_dsn() -> None:
    for args in (["db", "current"], ["db", "upgrade"], ["db", "export"]):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, args
        assert "MI_PG_DSN" in result.output


@pytest.mark.db
def test_upgrade_and_current_on_empty_database(
    scratch_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    before = runner.invoke(app, ["db", "current"])
    assert before.exit_code == 0 and "(none)" in before.output
    assert runner.invoke(app, ["db", "current", "--check"]).exit_code == 1

    (head,) = migrate.heads()
    assert head == "0023"
    up = runner.invoke(app, ["db", "upgrade"])
    assert up.exit_code == 0, up.output
    assert f"{head} (head)" in up.output

    after = runner.invoke(app, ["db", "current", "--check"])
    assert after.exit_code == 0 and after.output.strip() == f"{head} (head)"
    engine = make_engine(scratch_dsn)
    try:
        assert "forecasts" in inspect(engine).get_table_names()
    finally:
        engine.dispose()
    assert runner.invoke(app, ["db", "upgrade"]).exit_code == 0  # idempotent


@pytest.mark.db
def test_export_command(
    engine: object, pg_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_PG_DSN", pg_dsn)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    result = runner.invoke(app, ["db", "export", "--day", "2026-10-27"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "exports" / "2026-10-27" / "manifest.json").is_file()
    assert "exported" in result.output
    bad = runner.invoke(app, ["db", "export", "--day", "yesterday"])
    assert bad.exit_code == 2


@pytest.mark.db
def test_export_command_refuses_bad_data_root(
    engine: object, pg_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_PG_DSN", pg_dsn)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "absent"))
    result = runner.invoke(app, ["db", "export"])
    assert result.exit_code == 2
    assert "data root refused" in result.output
    assert not (tmp_path / "absent").exists()
