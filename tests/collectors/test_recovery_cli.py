"""Shared CLI integration uses the same probe and recovery registry operations."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors.diagnose import Diagnosis
from mi.core.settings import get_settings


def test_diagnose_cli_unknown_legacy_and_explicit_url_use_same_probe(data_root, monkeypatch):
    import mi.collectors.diagnose as module

    monkeypatch.delenv("MI_PG_DSN", raising=False)
    get_settings.cache_clear()
    seen = []

    def run(self, source, *, candidates):
        seen.append((source.slug, source.url, candidates))
        return Diagnosis(
            source.slug, source.url, "2026-11-15", classification="bot_wall", reason="fixture"
        )

    monkeypatch.setattr(module.Diagnoser, "diagnose", run)
    runner = CliRunner()
    result = runner.invoke(app, ["collect", "diagnose", "ft_markets", "--no-record", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["classification"] == "bot_wall"
    assert json.loads(result.output)["registry_present"] is None
    assert seen[0][0] == "ft_markets"
    unknown = runner.invoke(app, ["collect", "diagnose", "unknown", "--no-record"])
    assert unknown.exit_code == 2 and "explicit public --url" in unknown.output
    explicit = runner.invoke(
        app,
        [
            "collect",
            "diagnose",
            "unknown",
            "--url",
            "https://research.example/",
            "--candidate",
            "https://research.example/feed",
            "--no-record",
        ],
    )
    assert explicit.exit_code == 0, explicit.output
    assert seen[-1] == ("unknown", "https://research.example/", ["https://research.example/feed"])


def test_diagnose_refuses_unmounted_root_before_network(monkeypatch, tmp_path):
    from mi.collectors.diagnose import Diagnoser

    called = Mock()
    monkeypatch.setattr(Diagnoser, "diagnose", called)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "unmounted"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "0")
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(app, ["collect", "diagnose", "ft_markets", "--no-record"])
        assert result.exit_code == 2 and "volume not mounted" in result.output
        called.assert_not_called()
    finally:
        get_settings.cache_clear()


@pytest.mark.db
def test_diagnose_prefers_actual_registry_row_and_records_under_guarded_root(
    engine, scratch_dsn, data_root, monkeypatch
):
    from pathlib import Path

    from mi.collectors.diagnose import Diagnoser

    from .conftest import add_source

    ref = add_source(engine, "ft_markets", "https://research.example/current")
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    get_settings.cache_clear()

    def probe(self, source, *, candidates):
        assert source.id == ref.id and source.url == ref.url
        return Diagnosis(
            source.slug,
            source.url,
            "2026-11-15",
            classification="layout_changed",
            reason="fixture",
            samples={"01.txt": "public fixture"},
        )

    monkeypatch.setattr(Diagnoser, "diagnose", probe)
    result = CliRunner().invoke(app, ["collect", "diagnose", "ft_markets", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["registry_present"] is True
    path = Path(payload["recorded_at"])
    assert path.is_relative_to(data_root)
    assert (path / "01.txt").read_text() == "public fixture"


def test_recover_sources_cli_lists_scope_without_mutation_and_applies_only_when_requested(
    data_root, monkeypatch
):
    from mi.collectors import cli, recovery

    engine = SimpleNamespace(dispose=Mock())
    monkeypatch.setattr(cli, "_engine", lambda: engine)
    monkeypatch.setattr(
        recovery,
        "recovery_scope",
        lambda e: [recovery.RecoveryScope("missing", False, True, None, ("absent_from_registry",))],
    )
    apply = Mock(return_value={"missing": "disabled"})
    monkeypatch.setattr(recovery, "apply_recovery", apply)
    runner = CliRunner()
    listing = runner.invoke(app, ["collect", "recover-sources"])
    assert listing.exit_code == 0, listing.output
    assert json.loads(listing.output)[0]["present"] is False
    apply.assert_not_called()
    changed = runner.invoke(app, ["collect", "recover-sources", "--source", "missing", "--apply"])
    assert changed.exit_code == 0, changed.output
    apply.assert_called_once_with(engine, ["missing"])
    assert json.loads(changed.output) == {"missing": "disabled"}
