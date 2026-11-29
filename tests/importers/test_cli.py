"""``mi import jsonl``."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import get_settings
from tests.importers.helpers import FIXTURES, make_source

runner = CliRunner()


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pg_dsn: str) -> Iterator[Path]:
    root = tmp_path / "data"
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setenv("MI_PG_DSN", pg_dsn)
    get_settings.cache_clear()
    yield root
    get_settings.cache_clear()


def test_import_group_is_registered() -> None:
    result = runner.invoke(app, ["import", "--help"])
    assert result.exit_code == 0
    assert "jsonl" in result.output


@pytest.mark.db
def test_cli_imports_and_is_idempotent(engine: Engine, cli_env: Path) -> None:
    slug = make_source(engine, "telegram", "https://t.me/s/ProfitKing", authors=["A"])
    args = ["import", "jsonl", str(FIXTURES / "telegram.jsonl"), "--source", slug]
    first = runner.invoke(app, args)
    # malformed lines are reported through the exit code, valid ones are imported
    assert first.exit_code == 1, first.output
    summary = json.loads(first.stdout.strip().splitlines()[-1])
    assert (summary["new"], summary["invalid"]) == (3, 4)
    second = runner.invoke(app, args)
    again = json.loads(second.stdout.strip().splitlines()[-1])
    assert (again["new"], again["unchanged"]) == (0, 3)
    assert len(list((cli_env / "blobs").rglob("*.html"))) == 3


@pytest.mark.db
def test_cli_clean_file_exits_zero(engine: Engine, cli_env: Path, tmp_path: Path) -> None:
    slug = make_source(engine, "sponsr", "https://sponsr.ru/crimsonanalytics/")
    path = tmp_path / "ok.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": 1,
                "date": "2025-01-01T00:00:00",
                "available": True,
                "html": "<p>x</p>",
                "url": "https://sponsr.ru/crimsonanalytics/1/",
            }
        )
        + "\n"
    )
    result = runner.invoke(app, ["import", "jsonl", str(path), "--source", slug])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["new"] == 1


@pytest.mark.db
def test_cli_unknown_source_exits_2_with_message(engine: Engine, cli_env: Path) -> None:
    result = runner.invoke(
        app, ["import", "jsonl", str(FIXTURES / "sponsr.jsonl"), "--source", "nope"]
    )
    assert result.exit_code == 2
    assert "unknown source 'nope'" in result.output
    assert not cli_env.exists()


@pytest.mark.db
def test_cli_unsupported_source_exits_2(engine: Engine, cli_env: Path) -> None:
    slug = make_source(engine, None, "https://example.com/")
    result = runner.invoke(
        app, ["import", "jsonl", str(FIXTURES / "sponsr.jsonl"), "--source", slug]
    )
    assert result.exit_code == 2
    assert "no supported JSONL format" in result.output


@pytest.mark.db
def test_cli_missing_file_exits_2(engine: Engine, cli_env: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["import", "jsonl", str(tmp_path / "gone.jsonl"), "--source", "crimsonanalytics"]
    )
    assert result.exit_code == 2
    assert "input file not found" in result.output


def test_cli_requires_source_option() -> None:
    result = runner.invoke(app, ["import", "jsonl", str(FIXTURES / "sponsr.jsonl")])
    assert result.exit_code == 2


def test_cli_without_database_dsn_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MI_PG_DSN", raising=False)
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app, ["import", "jsonl", str(FIXTURES / "sponsr.jsonl"), "--source", "x"]
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 2
    assert "MI_PG_DSN" in result.output


@pytest.mark.db
def test_cli_unguarded_data_root_exits_2(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pg_dsn: str
) -> None:
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "plain"))
    monkeypatch.delenv("MI_ALLOW_ANY_DATA_ROOT", raising=False)
    monkeypatch.setenv("MI_PG_DSN", pg_dsn)
    get_settings.cache_clear()
    try:
        slug = make_source(engine, "sponsr", "https://sponsr.ru/crimsonanalytics/")
        result = runner.invoke(
            app, ["import", "jsonl", str(FIXTURES / "sponsr.jsonl"), "--source", slug]
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 2
    assert "data root refused" in result.output
    assert not (tmp_path / "plain" / "blobs").exists()
