import json
from pathlib import Path

import pytest
from sqlalchemy import event, text
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import get_settings
from tests.grading.test_data_db import annotate, seed
from tests.grading.test_engine import calendar, grade, plan, rows


def arguments(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(plan().model_dump_json())
    return ["grade", "report", "--plan", str(path)]


def forbidden(*args, **kwargs):
    raise AssertionError("database must not open")


def test_cli_requires_protocol_and_rejects_invalid_format_clock_before_db(tmp_path, monkeypatch):
    monkeypatch.setattr("mi.db.engine.make_engine", forbidden)
    runner = CliRunner()
    result = runner.invoke(app, ["grade", "report"])
    assert result.exit_code == 2 and "--plan" in result.output
    args = arguments(tmp_path)
    result = runner.invoke(app, [*args, "--format", "html"])
    assert result.exit_code == 2 and "markdown or json" in result.output
    path = Path(args[-1])
    raw = json.loads(path.read_text())
    raw["evaluated_at"] = "2027-01-01T00:00:00"
    path.write_text(json.dumps(raw))
    result = runner.invoke(app, args)
    assert result.exit_code == 2 and "aware instant" in result.output


def test_cli_guards_root_and_rejects_escape_and_symlink_outputs_before_db(tmp_path, monkeypatch):
    monkeypatch.setattr("mi.db.engine.make_engine", forbidden)
    args = arguments(tmp_path)
    result = CliRunner().invoke(app, [*args, "--output", str(tmp_path / "outside.json")])
    assert result.exit_code == 2 and "beneath MI_DATA_ROOT" in result.output
    root = get_settings().data_root
    (root / "linked").symlink_to(tmp_path, target_is_directory=True)
    result = CliRunner().invoke(app, [*args, "--output", "linked/escape.json"])
    assert result.exit_code == 2 and "symlinks" in result.output
    result = CliRunner().invoke(app, [*args, "--output", "../escape.json"])
    assert result.exit_code == 2 and "beneath MI_DATA_ROOT" in result.output
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "0")
    get_settings.cache_clear()
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "marker" in result.output or "data-root guard" in result.output
    assert not (tmp_path / "outside.json").exists()


def test_markdown_reports_both_strata_daily_ic_coverage_and_inference():
    from mi.grading.report import markdown

    report = grade(rows(), {"test": calendar()}, plan())
    rendered = markdown(report)
    assert "## Prospective" in rendered and "## Retrospective" in rendered
    assert "2026-10-01" in rendered and "sealed" in rendered
    assert "Coverage" in rendered and "ESS" in rendered and "Adjusted p" in rendered
    assert "Rank IC" in rendered and report["daily_ic"][0]["trade_date"] in rendered
    assert "bakeoff" in rendered and "leaderboard" in rendered
    assert "raw reaction" in rendered and "excess reaction" in rendered


@pytest.mark.db
@pytest.mark.parametrize("format", ["markdown", "json"])
def test_cli_real_readonly_db_report_stdout_and_guarded_file(engine, tmp_path, monkeypatch, format):
    from sqlalchemy.orm import Session

    # Commit the fixture so the CLI's independent read-only snapshot can see it.
    with Session(engine) as session, session.begin():
        cfg, docs, _ = seed(session)
        annotate(session, docs[0], cfg)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(cfg.model_dump_json())
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    get_settings.cache_clear()
    statements = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    monkeypatch.setattr("mi.db.engine.make_engine", lambda *args, **kwargs: engine)
    event.listen(engine, "before_cursor_execute", capture)
    args = ["grade", "report", "--plan", str(protocol), "--format", format]
    try:
        first = CliRunner().invoke(app, args)
        assert first.exit_code == 0, first.output
        second = CliRunner().invoke(app, [*args, "--output", f"grading/report.{format}"])
        assert second.exit_code == 0, second.output
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    destination = get_settings().data_root / f"grading/report.{format}"
    assert destination.read_text().rstrip() == first.output.rstrip()
    assert destination.stat().st_mode & 0o777 == 0o600
    assert any("REPEATABLE READ READ ONLY" in s for s in statements)
    with engine.connect() as connection:
        assert connection.scalar(text("SHOW transaction_read_only")) == "off"
    if format == "json":
        report = json.loads(first.output)
        assert report["protocol"]["vintage_id"] == str(cfg.vintage_id)
        assert report["metrics"] and report["holdout"] == "sealed"
        assert all(
            isinstance(metric[key], int)
            for metric in report["metrics"]
            for key in ("candidate_dates", "dates_below_min_cross_section", "dates_degenerate")
        )
    else:
        assert "# Per-seat predictive grading" in first.output
