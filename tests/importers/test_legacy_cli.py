"""`mi import legacy --duckdb PATH --archive-root PATH --since DATE`."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine, text
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import get_settings
from tests.importers import legacy_fixture as lf

runner = CliRunner()


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MI_PG_DSN", "MI_DATA_ROOT", "MI_ALLOW_ANY_DATA_ROOT"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def args(fx: lf.Fixture, *extra: str) -> list[str]:
    return [
        "import",
        "legacy",
        "--duckdb",
        str(fx.duckdb),
        "--archive-root",
        str(fx.archive_root),
        "--config-dir",
        str(fx.config_dir),
        *extra,
    ]


def test_import_group_and_legacy_command_are_registered() -> None:
    top = runner.invoke(app, ["--help"])
    assert top.exit_code == 0 and "import" in top.output
    result = runner.invoke(app, ["import", "legacy", "--help"])
    assert result.exit_code == 0
    for option in ("--duckdb", "--archive-root", "--since"):
        assert option in result.output


def test_duckdb_and_archive_root_are_required() -> None:
    result = runner.invoke(app, ["import", "legacy"])
    assert result.exit_code == 2
    assert "--duckdb" in result.output


def test_needs_a_database(fx: lf.Fixture) -> None:
    result = runner.invoke(app, args(fx))
    assert result.exit_code == 2 and "MI_PG_DSN" in result.output


def test_bad_inputs_are_reported(
    fx: lf.Fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MI_PG_DSN", "postgresql://nobody@localhost:1/none")
    bad_since = runner.invoke(app, args(fx, "--since", "yesterday"))
    assert bad_since.exit_code == 2 and "--since" in bad_since.output
    missing_db = runner.invoke(
        app,
        [
            "import",
            "legacy",
            "--duckdb",
            str(tmp_path / "x.duckdb"),
            "--archive-root",
            str(fx.archive_root),
        ],
    )
    assert missing_db.exit_code == 2 and "not found" in missing_db.output
    missing_root = runner.invoke(
        app,
        ["import", "legacy", "--duckdb", str(fx.duckdb), "--archive-root", str(tmp_path / "nope")],
    )
    assert missing_root.exit_code == 2 and "archive root" in missing_root.output


@pytest.mark.db
def test_cli_imports_prints_progress_and_is_repeatable(
    pg: Engine, fx: lf.Fixture, scratch_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    first = runner.invoke(app, args(fx, "--batch-size", "4"))
    assert first.exit_code == 0, first.output
    assert "4/9 documents" in first.output and "9/9 documents" in first.output
    assert "done: 9 imported, 0 unchanged" in first.output
    second = runner.invoke(app, args(fx))
    assert second.exit_code == 0 and "done: 0 imported, 9 unchanged" in second.output
    with pg.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM documents")).scalar_one() == 9


@pytest.mark.db
def test_cli_since_filters(
    pg: Engine, fx: lf.Fixture, scratch_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    result = runner.invoke(app, args(fx, "--since", "2026-01-01"))
    assert result.exit_code == 0, result.output
    assert "8 documents to consider (since 2026-01-01)" in result.output
    with pg.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM documents")).scalar_one() == 8


@pytest.mark.db
def test_cli_exits_1_when_a_document_could_not_be_imported(
    pg: Engine, fx: lf.Fixture, scratch_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime

    from mi.importers.legacy import load

    real = load.map_document

    def poison(doc, **kwargs):
        mapped = real(doc, **kwargs)
        if doc.content_hash == lf.sha("e"):
            mapped.row["published_at"] = datetime(1800, 1, 1, tzinfo=UTC)
            mapped.row["published_at_confidence"] = "high"
        return mapped

    monkeypatch.setattr(load, "map_document", poison)
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    result = runner.invoke(app, args(fx))
    assert result.exit_code == 1
    assert lf.sha("e") in result.output and "1 failed" in result.output
    with pg.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM documents")).scalar_one() == 8
