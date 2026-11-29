import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import Settings
from mi.registry.moex import coverage_report


def test_registry_cli_exposes_sync_and_weekly_review_commands() -> None:
    result = CliRunner().invoke(app, ["registry", "--help"])
    assert result.exit_code == 0
    assert "sync" in result.output
    assert "review" in result.output
    assert "coverage" in result.output
    assert "refresh-moex" in result.output


@pytest.fixture
def coverage_database(engine, monkeypatch):
    from mi.registry import cli
    from mi.registry.loader import load_registry

    load_registry(engine)
    monkeypatch.setattr(cli, "_engine", lambda: engine)


@pytest.mark.db
@pytest.mark.usefixtures("coverage_database")
def test_registry_coverage_command_reports_renamed_symbols() -> None:
    result = CliRunner().invoke(app, ["registry", "coverage"])
    report = coverage_report()
    assert result.exit_code == 0
    assert "SOLID" not in result.output
    assert f"MOEX securities: {report['securities']}" in result.output
    assert f"open bindings: {report['open_bindings']}" in result.output
    assert "YNDX, YDEX, TCSG, T, POLY" in result.output
    for symbol in ("YNDX", "YDEX", "TCSG", "T", "POLY"):
        binding = report["required_symbols"][symbol]
        assert f"{symbol}: target={binding['target_id']}" in result.output
        assert f"status={binding['status']}" in result.output


@pytest.mark.db
@pytest.mark.usefixtures("coverage_database")
def test_registry_coverage_fails_when_required_symbol_is_marked_missing(monkeypatch) -> None:
    from mi.registry import moex

    report = coverage_report()
    report["required_symbols"]["YNDX"] = {
        "present": False,
        "target_id": "",
        "status": "",
        "valid_from": "",
        "valid_to": "",
    }
    monkeypatch.setattr(moex, "coverage_report", lambda: report)

    result = CliRunner().invoke(app, ["registry", "coverage"])

    assert result.exit_code == 1
    assert "Missing required symbols: YNDX" in result.output


def test_refresh_moex_rejects_output_when_configured_data_root_is_missing(
    tmp_path, monkeypatch
) -> None:
    from mi.core import guard

    data_root = tmp_path / "missing-data-root"
    destination = tmp_path / "outside" / "moex.csv"
    monkeypatch.setattr(
        guard,
        "get_settings",
        lambda: Settings(data_root=data_root, allow_any_data_root=False),
    )

    result = CliRunner().invoke(app, ["registry", "refresh-moex", "--output", str(destination)])

    assert result.exit_code == 2
    assert "does not exist" in result.output
    assert not destination.exists()


def test_refresh_moex_rejects_output_outside_guarded_data_root(tmp_path, monkeypatch) -> None:
    from mi.registry import moex

    data_root = tmp_path / "worktree-data"
    data_root.mkdir()
    destination = tmp_path / "outside.csv"
    monkeypatch.setattr(moex, "check_data_root", lambda: data_root)

    result = CliRunner().invoke(app, ["registry", "refresh-moex", "--output", str(destination)])

    assert result.exit_code == 2
    assert "must be inside MI_DATA_ROOT" in result.output
    assert not destination.exists()
