"""Table rendering and the ``mi health`` command."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from functools import partial
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import get_settings
from mi.db import migrate
from mi.db.engine import make_engine
from mi.health import AlertThresholds, collect_health, render_table, run_alerts
from mi.health.render import format_age
from tests.collectors.fake_playwright import World
from tests.health.conftest import NOW, Seed, days_ago

runner = CliRunner()


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "MI_PG_DSN",
        "MI_DATA_ROOT",
        "MI_ALLOW_ANY_DATA_ROOT",
        "MI_HEALTH_ALERT_MAX_AGE_HOURS",
    ):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (None, "-"),
        (0, "0m"),
        (59, "0m"),
        (3 * 60, "3m"),
        (3600 + 120, "1h 02m"),
        (2 * 86400 + 5 * 3600, "2d 05h"),
        (400 * 86400, "400d 00h"),
    ],
)
def test_format_age(seconds: float | None, expected: str) -> None:
    assert format_age(seconds) == expected


def test_cli_health_is_registered() -> None:
    result = runner.invoke(app, ["--help"])
    assert "health" in result.output
    help_ = runner.invoke(app, ["health", "--help"])
    assert help_.exit_code == 0
    for opt in ("--json", "--alert-max-age-hours", "--alert-stage", "--fail-on-alert"):
        assert opt in help_.output


def test_cli_needs_dsn() -> None:
    result = runner.invoke(app, ["health"])
    assert result.exit_code == 2 and "MI_PG_DSN" in result.output


@pytest.mark.parametrize(
    "arg", ["parsed", "nope=3", "parsed=abc", "parsed=-1", "parsed=nan", "parsed=inf"]
)
def test_cli_rejects_bad_alert_stage(arg: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MI_PG_DSN", "postgresql://u@localhost:1/none")
    result = runner.invoke(app, ["health", "--alert-stage", arg])
    assert result.exit_code == 2
    assert result.output.startswith("error:")


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_cli_rejects_non_finite_max_age(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The option's ``min=0`` range check lets NaN and inf through; the thresholds must not."""
    monkeypatch.setenv("MI_PG_DSN", "postgresql://u@localhost:1/none")
    from_flag = runner.invoke(app, ["health", "--alert-max-age-hours", value])
    monkeypatch.setenv("MI_HEALTH_ALERT_MAX_AGE_HOURS", value)
    from_env = runner.invoke(app, ["health"])
    for result in (from_flag, from_env):
        assert result.exit_code == 2, result.output
        assert result.output.startswith("error:") and "finite" in result.output


@pytest.fixture
def populated_dsn(scratch_dsn: str, monkeypatch: pytest.MonkeyPatch, tmp_path) -> str:
    # Keep every stage's age on the seed clock, including the parsed document awaiting triage.
    monkeypatch.setattr("mi.health.queries.collect_health", partial(collect_health, now=NOW))
    migrate.upgrade(scratch_dsn)
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as c:
            seed = Seed(c)
            src = seed.source("ecb-press")
            seed.document(src, published_at=days_ago(3), parsed=False)
            seed.document(src, published_at=days_ago(1))
            # finished inside the last night window (00:30-07:00 Zurich = 23:30Z-06:00Z), so the
            # collection-activity check stays quiet
            seed.collect_job(src, finished_at=NOW - timedelta(hours=5), result={"documents_new": 2})
            seed.source("never-run")
    finally:
        engine.dispose()
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setattr("mi.collectors.browser.default_playwright", World().factory)
    get_settings.cache_clear()
    return scratch_dsn


@pytest.mark.db
def test_cli_table(populated_dsn: str) -> None:
    result = runner.invoke(app, ["health"])
    assert result.exit_code == 0, result.output
    out = result.output
    for name in ("collected", "parsed", "triaged", "extracted", "resolved", "scored"):
        assert name in out
    assert "oldest unprocessed" in out
    assert "ecb-press" in out and "never-run" in out and "never" in out
    parsed_line = next(line for line in out.splitlines() if line.startswith("parsed"))
    assert "2" in parsed_line and "1" in parsed_line and "3d" in parsed_line
    assert "ALERTS" not in out


@pytest.mark.db
def test_cli_json(populated_dsn: str) -> None:
    result = runner.invoke(app, ["health", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["schema_version"] == 1
    parsed = next(s for s in data["stages"] if s["stage"] == "parsed")
    assert (parsed["eligible"], parsed["processed"]) == (2, 1)
    assert 3 * 86400 <= parsed["oldest_unprocessed_age_seconds"] < 3 * 86400 + 600
    assert {s["slug"] for s in data["sources"]} == {"ecb-press", "never-run"}
    assert data["alerts"] == {"triggered": False, "checked": [], "alerts": []}


@pytest.mark.db
def test_cli_alert_threshold_and_exit_code(populated_dsn: str) -> None:
    over = runner.invoke(app, ["health", "--alert-max-age-hours", "24"])
    assert (
        over.exit_code == 0
        and "ALERTS" in over.output
        and "parsed" in over.output.split("ALERTS")[1]
    )
    failing = runner.invoke(app, ["health", "--alert-max-age-hours", "24", "--fail-on-alert"])
    assert failing.exit_code == 1
    under = runner.invoke(app, ["health", "--alert-max-age-hours", "100", "--fail-on-alert"])
    assert under.exit_code == 0 and "ALERTS" not in under.output
    stage_only = runner.invoke(
        app, ["health", "--json", "--alert-stage", "parsed=1", "--alert-stage", "collected=500"]
    )
    alerts = json.loads(stage_only.output)["alerts"]
    assert [a["stage"] for a in alerts["alerts"]] == ["parsed"]
    assert alerts["checked"] == ["collected", "parsed"]


@pytest.mark.db
@pytest.mark.parametrize(
    "wall_clock",
    [NOW + timedelta(hours=77), NOW.replace(year=2036)],
    ids=["after-100h-boundary", "ten-years-later"],
)
def test_cli_fixture_ages_are_independent_of_wall_clock(
    populated_dsn: str, monkeypatch: pytest.MonkeyPatch, wall_clock: datetime
) -> None:
    clock = Mock(wraps=datetime)
    clock.now.return_value = wall_clock
    monkeypatch.setattr("mi.health.queries.datetime", clock)

    result = runner.invoke(
        app, ["health", "--json", "--alert-max-age-hours", "100", "--fail-on-alert"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["generated_at"] == NOW.isoformat()
    stages = {stage["stage"]: stage for stage in data["stages"]}
    assert stages["parsed"]["oldest_unprocessed_age_seconds"] == 3 * 86400
    assert stages["triaged"]["oldest_unprocessed_age_seconds"] == 86400
    assert data["alerts"]["triggered"] is False


@pytest.mark.db
def test_cli_threshold_from_env(populated_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MI_HEALTH_ALERT_MAX_AGE_HOURS", "1")
    assert "ALERTS" in runner.invoke(app, ["health"]).output


@pytest.mark.db
def test_render_table_from_report_lists_alerts(conn, seed: Seed) -> None:
    src = seed.source("x")
    seed.document(src, published_at=days_ago(10), parsed=False)
    report = collect_health(conn, now=NOW)
    alerts = run_alerts(report, AlertThresholds(default_seconds=86400))
    table = render_table(report, alerts)
    assert "10d 00h" in table and "ALERTS" in table and "x" in table
