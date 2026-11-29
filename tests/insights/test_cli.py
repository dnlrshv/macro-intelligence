from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from mi.cli import app


def test_mi_alerts_is_registered_and_sends_only_to_configured_owner_chats(monkeypatch):
    runner = CliRunner()
    config = SimpleNamespace(owner_id="alice", allowed_chat_ids=frozenset({42, 77}))
    settings = SimpleNamespace(data_root=Path("/external/data"), require_pg_dsn=lambda: "dsn")
    database = Mock()
    report = SimpleNamespace(
        messages=lambda: ["Divergence alert"], to_dict=lambda: {"alerts": ["Divergence alert"]}
    )
    api = Mock()
    api.__enter__ = Mock(return_value=api)
    api.__exit__ = Mock(return_value=None)
    bot_api = Mock(return_value=api)
    token_loader = Mock(return_value="token")
    collect = Mock(return_value=report)
    monkeypatch.setattr("mi.core.settings.Settings", lambda: settings)
    monkeypatch.setattr("mi.db.engine.make_engine", lambda dsn: database)
    monkeypatch.setattr("mi.telegram.config.TelegramSettings", lambda: config)
    monkeypatch.setattr("mi.telegram.config.load_token", token_loader)
    monkeypatch.setattr("mi.telegram.api.BotAPI", bot_api)
    monkeypatch.setattr("mi.insights.repository.collect_insights", collect)

    result = runner.invoke(app, ["alerts"])
    assert result.exit_code == 0, result.output
    assert "Divergence alert" in result.output
    assert [call.args[0] for call in api.send_text.call_args_list] == [42, 77]
    assert all(call.args[1] == "Divergence alert" for call in api.send_text.call_args_list)
    token_loader.assert_called_once_with(config, settings)
    assert collect.call_args.kwargs["calendar_path"] == Path(
        "/external/data/config/release-calendar.yaml"
    )
    database.dispose.assert_called_once()


def test_mi_alerts_supports_json_without_delivery(monkeypatch):
    monkeypatch.setenv("MI_OWNER_ID", "alice")
    config = SimpleNamespace(owner_id="alice", allowed_chat_ids=frozenset({42}))
    settings = SimpleNamespace(data_root=Path("/external/data"), require_pg_dsn=lambda: "dsn")
    database = Mock()
    report = SimpleNamespace(messages=lambda: ["Alert"], to_dict=lambda: {"alerts": ["Alert"]})
    api = Mock()
    monkeypatch.setattr("mi.core.settings.Settings", lambda: settings)
    monkeypatch.setattr("mi.db.engine.make_engine", lambda dsn: database)
    monkeypatch.setattr("mi.telegram.config.TelegramSettings", lambda: config)
    monkeypatch.setattr("mi.telegram.config.load_token", Mock(side_effect=AssertionError("sent")))
    monkeypatch.setattr("mi.telegram.api.BotAPI", api)
    monkeypatch.setattr("mi.insights.repository.collect_insights", lambda *a, **kw: report)
    result = CliRunner().invoke(app, ["alerts", "--json", "--no-send"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"alerts": ["Alert"]}
    api.assert_not_called()


@pytest.mark.parametrize("flags", [["--no-send"], ["--json"], ["--json", "--no-send"]])
def test_evaluation_modes_require_owner_but_no_telegram_configuration(monkeypatch, flags):
    monkeypatch.setenv("MI_OWNER_ID", "alice")
    monkeypatch.delenv("MI_TELEGRAM_ALLOWED_CHAT_IDS", raising=False)
    monkeypatch.delenv("MI_TELEGRAM_BOT_TOKEN", raising=False)
    settings = SimpleNamespace(data_root=Path("/external/data"), require_pg_dsn=lambda: "dsn")
    database = Mock()
    report = SimpleNamespace(messages=lambda: ["Alert"], to_dict=lambda: {"alerts": ["Alert"]})
    collect = Mock(return_value=report)
    monkeypatch.setattr("mi.core.settings.Settings", lambda: settings)
    monkeypatch.setattr("mi.db.engine.make_engine", lambda dsn: database)
    monkeypatch.setattr("mi.insights.repository.collect_insights", collect)
    token = Mock(side_effect=AssertionError("loaded delivery credentials"))
    monkeypatch.setattr("mi.telegram.config.load_token", token)
    result = CliRunner().invoke(app, ["alerts", *flags])
    assert result.exit_code == 0, result.output
    assert collect.call_args.kwargs["owner_id"] == "alice"
    token.assert_not_called()
    database.dispose.assert_called_once()
    if "--json" in flags:
        assert json.loads(result.output) == {"alerts": ["Alert"]}


def test_no_send_rejects_missing_owner_without_evaluating(monkeypatch):
    monkeypatch.delenv("MI_OWNER_ID", raising=False)
    collect = Mock()
    monkeypatch.setattr("mi.insights.repository.collect_insights", collect)
    result = CliRunner().invoke(app, ["alerts", "--no-send"])
    assert result.exit_code == 2
    assert "MI_OWNER_ID" in result.output
    collect.assert_not_called()
