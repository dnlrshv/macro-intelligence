"""The existing daily probe publishes safe metadata for read-only health consumers."""

import json
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors.probe import ProbeReport, SessionProbeResult
from mi.core.settings import get_settings


@pytest.fixture(autouse=True)
def settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize("ok", [True, False])
def test_probe_command_persists_report_even_on_failed_probe(tmp_path, monkeypatch, ok):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    report = ProbeReport(
        datetime(2026, 11, 16, 22, tzinfo=UTC),
        (SessionProbeResult("wsj", "", ok, not ok, days_remaining=2),),
    )
    monkeypatch.setattr("mi.collectors.probe.probe_sessions", lambda *a, **kw: report)
    result = CliRunner().invoke(app, ["collect", "probe-sessions", "--no-send", "--json"])
    assert result.exit_code == (0 if ok else 1), result.output
    destination = tmp_path / "health/session-probes.json"
    assert json.loads(destination.read_text()) == report.to_dict() == json.loads(result.output)
    assert destination.stat().st_mode & 0o777 == 0o600


def test_probe_snapshot_refuses_symlink_parent(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "health").symlink_to(outside, target_is_directory=True)
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setattr(
        "mi.collectors.probe.probe_sessions",
        lambda *a, **kw: ProbeReport(datetime.now(UTC), ()),
    )
    result = CliRunner().invoke(app, ["collect", "probe-sessions", "--no-send"])
    assert result.exit_code != 0
    assert not list(outside.iterdir())


def test_snapshot_failure_does_not_suppress_existing_session_alerts(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    (tmp_path / "health").symlink_to(tmp_path / "absent", target_is_directory=True)
    report = ProbeReport(datetime.now(UTC), (SessionProbeResult("wsj", "", False, True),))
    monkeypatch.setattr("mi.collectors.probe.probe_sessions", lambda *a, **kw: report)
    deliver = Mock()
    monkeypatch.setattr("mi.collectors.probe.deliver_session_alerts", deliver)
    result = CliRunner().invoke(app, ["collect", "probe-sessions"])
    assert result.exit_code == 1
    deliver.assert_called_once()
    assert "session health snapshot unavailable" in result.output
