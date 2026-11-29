"""The operational entry point requires an explicit clock and guards before opening DB."""

from uuid import uuid4

from typer.testing import CliRunner

from mi.cli import app


def test_labels_cli_requires_explicit_vintage_and_evaluation_time():
    runner = CliRunner()
    result = runner.invoke(app, ["labels", "build"])
    assert result.exit_code == 2
    assert "--vintage" in result.output
    result = runner.invoke(app, ["labels", "build", "--vintage", str(uuid4())])
    assert result.exit_code == 2 and "--evaluated-at" in result.output


def test_labels_cli_rejects_naive_time_before_opening_db(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("DB must not open for an invalid evaluation clock")

    monkeypatch.setattr("mi.db.engine.make_engine", forbidden)
    result = CliRunner().invoke(
        app, ["labels", "build", "--vintage", str(uuid4()), "--evaluated-at", "2026-03-12T12:00:00"]
    )
    assert result.exit_code == 2
    assert "aware ISO timestamp" in result.output


def test_labels_cli_guard_rejects_unsafe_root_before_opening_db(monkeypatch, tmp_path):
    from mi.core.settings import Settings

    settings = Settings(data_root=tmp_path / "unmounted", allow_any_data_root=False)
    monkeypatch.setattr("mi.core.settings.get_settings", lambda: settings)
    monkeypatch.setattr(
        "mi.db.engine.make_engine",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unsafe DB open")),
    )
    result = CliRunner().invoke(
        app,
        ["labels", "build", "--vintage", str(uuid4()), "--evaluated-at", "2026-03-12T12:00:00Z"],
    )
    assert result.exit_code == 2
    assert "unmounted" in result.output or "data-root guard" in result.output
    assert not settings.data_root.exists()
