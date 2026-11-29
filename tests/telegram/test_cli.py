from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from mi.cli import app


def test_private_services_share_one_top_level_group():
    assert sum(group.name == "serve" for group in app.registered_groups) == 1
    commands = get_command(app).commands["serve"].commands
    assert {"api", "mcp", "telegram"} <= set(commands)


@pytest.mark.parametrize(
    ("command", "help_text"),
    [("api", "--allow-wildcard"), ("mcp", "--transport"), ("telegram", "poll")],
)
def test_all_private_service_commands_remain_accessible(command, help_text):
    result = CliRunner().invoke(app, ["serve", command, "--help"], color=False)
    assert result.exit_code == 0, result.output
    assert help_text in result.output.lower()


def test_mi_serve_mcp_defaults_to_stdio_without_http_listener(monkeypatch):
    run_stdio = AsyncMock()
    run_http = Mock()
    monkeypatch.setattr("mi.mcp.server.run_stdio", run_stdio)
    monkeypatch.setattr("uvicorn.run", run_http)
    result = CliRunner().invoke(app, ["serve", "mcp"])
    assert result.exit_code == 0, result.output
    run_stdio.assert_awaited_once_with()
    run_http.assert_not_called()


def test_mi_serve_telegram_is_registered():
    commands = get_command(app).commands
    assert "serve" in commands
    assert "telegram" in commands["serve"].commands
    result = CliRunner().invoke(app, ["serve", "telegram", "--help"])
    assert result.exit_code == 0
    assert "poll" in result.output.lower()


def test_cli_runs_real_bot_with_shared_engine_and_disposes_resources(
    bot_server, core_settings, monkeypatch
):
    from mi.telegram import cli
    from mi.telegram.api import BotAPI as RealBotAPI
    from mi.telegram.bot import TelegramBot

    monkeypatch.setenv("MI_OWNER_ID", "alice")
    monkeypatch.setenv("MI_TELEGRAM_ALLOWED_CHAT_IDS", "[42]")
    monkeypatch.setenv("MI_TELEGRAM_BOT_TOKEN", "123:fake")
    monkeypatch.setattr(cli, "Settings", lambda: core_settings)
    engine = Mock()
    engine.brief.return_value = SimpleNamespace(markdown="Cited reply [id:0]")
    db = Mock()
    observed = []

    @contextmanager
    def backend(owner_id):
        observed.append(owner_id)
        try:
            yield engine, lambda: ["Gold"]
        finally:
            db.dispose()

    monkeypatch.setattr(cli, "brief_backend", backend)
    monkeypatch.setattr(cli, "BotAPI", lambda token: RealBotAPI(token, base_url=bot_server.url))
    # Stop only at the service boundary; execute actual long polling and dispatch.
    monkeypatch.setattr(TelegramBot, "run", lambda self, **kw: self.poll_once())
    bot_server.replies["getUpdates"].append(
        (
            200,
            {
                "ok": True,
                "result": [{"update_id": 1, "message": {"chat": {"id": 42}, "text": "/watchlist"}}],
            },
        )
    )
    result = CliRunner().invoke(app, ["serve", "telegram"])
    assert result.exit_code == 0, result.output
    assert observed == ["alice"]
    engine.brief.assert_called_once_with("Gold", owner_id="alice", since_last=False)
    db.dispose.assert_called_once()
    assert [call[0] for call in bot_server.calls] == ["getUpdates", "sendMessage"]


def test_cli_configuration_error_is_safe_and_starts_no_network(monkeypatch):
    monkeypatch.delenv("MI_TELEGRAM_ALLOWED_CHAT_IDS", raising=False)
    monkeypatch.delenv("MI_OWNER_ID", raising=False)
    monkeypatch.setenv("MI_TELEGRAM_BOT_TOKEN", "123:secret")
    result = CliRunner().invoke(app, ["serve", "telegram"])
    assert result.exit_code == 1
    assert "Telegram configuration" in result.output
    assert "123:secret" not in result.output


def test_cli_refuses_second_poller_for_same_bot_token_before_opening_db(
    bot_server, core_settings, monkeypatch
):
    import hashlib

    from mi.telegram import cli
    from mi.telegram.config import TelegramSettings
    from mi.telegram.state import TelegramState

    monkeypatch.setenv("MI_OWNER_ID", "alice")
    monkeypatch.setenv("MI_TELEGRAM_ALLOWED_CHAT_IDS", "[42]")
    monkeypatch.setenv("MI_TELEGRAM_BOT_TOKEN", "123:fake")
    monkeypatch.setattr(cli, "Settings", lambda: core_settings)
    backend = Mock()
    monkeypatch.setattr(cli, "brief_backend", backend)

    config = TelegramSettings(owner_id="alice", allowed_chat_ids={42})
    first_state = TelegramState(core_settings, config)
    fp = hashlib.sha256(b"123:fake").hexdigest()[:16]
    with first_state.poller_lock(fp):
        result = CliRunner().invoke(app, ["serve", "telegram"])
    assert result.exit_code == 1
    assert "Telegram poller conflict" in result.output
    assert "123:fake" not in result.output
    backend.assert_not_called()
    assert bot_server.calls == []


def test_production_backend_uses_existing_brief_store_watchlist_and_disposes(monkeypatch):
    from mi.briefs.engine import BriefEngine
    from mi.briefs.store import BriefLogStore
    from mi.telegram import cli

    database = Mock()
    monkeypatch.setattr(cli, "make_engine", lambda: database)
    topics_query = Mock(return_value=["Gold"])
    forecasts_query = Mock(return_value=[])
    monkeypatch.setattr(cli, "watchlist_topics", topics_query)
    monkeypatch.setattr(cli, "forecasts_for_hits", forecasts_query)
    with cli.brief_backend("alice") as (engine, topics):
        assert isinstance(engine, BriefEngine)
        assert isinstance(engine.log_store, BriefLogStore)
        assert engine.log_store.bind is database
        assert engine.bind is database
        assert topics() == ["Gold"]
        topics_query.assert_called_once_with(database, "alice")
        assert engine.forecast_lookup(["hit"]) == []
        forecasts_query.assert_called_once_with(database, ["hit"])
    database.dispose.assert_called_once()
