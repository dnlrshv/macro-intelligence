from __future__ import annotations

import logging
import re

import pytest
from pydantic import SecretStr, ValidationError

from mi.core.guard import DataRootError
from mi.core.settings import Settings
from mi.llm.types import SandboxError
from mi.telegram.api import BotAPI, BotAPIError
from mi.telegram.config import TelegramSettings, load_token

TOKEN = "123456:secret_DO_NOT_LOG"


def test_configuration_is_fail_closed_and_uses_environment(monkeypatch):
    monkeypatch.setenv("MI_OWNER_ID", "alice")
    monkeypatch.setenv("MI_TELEGRAM_ALLOWED_CHAT_IDS", "[42,-100123]")
    monkeypatch.setenv("MI_TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("MI_TELEGRAM_DAILY_CALL_CAP", "7")
    config = TelegramSettings()
    assert config.allowed_chat_ids == frozenset({42, -100123})
    assert config.owner_id == "alice"
    assert config.daily_call_cap == 7
    assert config.bot_token.get_secret_value() == TOKEN
    assert TOKEN not in repr(config)
    monkeypatch.delenv("MI_TELEGRAM_ALLOWED_CHAT_IDS")
    with pytest.raises(ValidationError):
        TelegramSettings()
    for values in ({"daily_call_cap": -1}, {"cache_ttl_seconds": 0}):
        with pytest.raises(ValidationError):
            TelegramSettings(allowed_chat_ids={42}, **values)


def test_token_from_env_or_guarded_secrets_file(core_settings, monkeypatch):
    monkeypatch.setenv("MI_OWNER_ID", "alice")
    config = TelegramSettings(allowed_chat_ids={42})
    secret = core_settings.data_root / "secrets" / "telegram-token"
    secret.parent.mkdir()
    secret.write_text(TOKEN + "\n")
    assert load_token(config, core_settings).get_secret_value() == TOKEN
    configured = config.model_copy(update={"bot_token": SecretStr("environment-token")})
    assert load_token(configured, core_settings).get_secret_value() == "environment-token"
    secret.unlink()
    with pytest.raises(RuntimeError, match="token"):
        load_token(config, core_settings)


def test_token_file_cannot_escape_data_root(core_settings, tmp_path):
    base = {"owner_id": "alice", "allowed_chat_ids": {42}}
    for path in ("../outside-token", "/tmp/outside-token"):
        with pytest.raises(ValueError):
            TelegramSettings(**base, token_file=path)
    outside = tmp_path.parent / f"{tmp_path.name}-secret"
    outside.write_text(TOKEN)
    (tmp_path / "secrets").symlink_to(outside.parent, target_is_directory=True)
    config = TelegramSettings(**base, token_file=f"secrets/{outside.name}")
    with pytest.raises(SandboxError) as error:
        load_token(config, core_settings)
    assert TOKEN not in str(error.value)
    outside.unlink()


def test_unmounted_root_is_rejected_before_writes(tmp_path):
    config = TelegramSettings(owner_id="alice", allowed_chat_ids={42}, bot_token=TOKEN)
    missing = tmp_path / "unmounted"
    core = Settings(data_root=missing, allow_any_data_root=False)
    with pytest.raises(DataRootError):
        load_token(config, core)
    assert not missing.exists()


def test_httpx_long_polling_and_offset_use_fake_bot_api(bot_server):
    bot_server.replies["getUpdates"].append((200, {"ok": True, "result": [{"update_id": 9}]}))
    with BotAPI(SecretStr(TOKEN), base_url=bot_server.url) as api:
        assert api.get_updates(offset=8) == [{"update_id": 9}]
    method, body, path = bot_server.calls[0]
    assert method == "getUpdates"
    assert path == f"/bot{TOKEN}/getUpdates"
    assert body == {"offset": 8, "timeout": 50, "allowed_updates": ["message"]}


def test_long_unicode_markdown_is_split_escaped_and_preserved(bot_server):
    original = "# Topic_* [citation:1] (url) `code` \\ !\n" + "😀*_[x]" * 2000
    with BotAPI(SecretStr(TOKEN), base_url=bot_server.url) as api:
        api.send_text(42, original)
    messages = [body for method, body, _ in bot_server.calls if method == "sendMessage"]
    assert len(messages) > 2
    assert all(m["chat_id"] == 42 and m["parse_mode"] == "MarkdownV2" for m in messages)
    assert all(m["link_preview_options"] == {"is_disabled": True} for m in messages)
    assert "".join(re.sub(r"\\(.)", r"\1", m["text"], flags=re.S) for m in messages) == original


@pytest.mark.parametrize("status", [200, 401, 429, 500])
def test_token_never_appears_in_http_logs_or_errors(bot_server, caplog, status):
    caplog.set_level(logging.DEBUG)
    bot_server.replies["getUpdates"].append(
        (status, {"ok": False, "description": TOKEN, "parameters": {"retry_after": 2}})
    )
    with BotAPI(SecretStr(TOKEN), base_url=bot_server.url) as api:
        with pytest.raises(BotAPIError) as error:
            api.get_updates(offset=0)
        assert TOKEN not in str(error.value)
        assert error.value.retry_after == 2
    assert TOKEN not in caplog.text
    assert TOKEN not in repr(error.value)


def test_rate_limited_chunk_retries_in_place_without_repeating_prior_chunks(
    bot_server, monkeypatch
):
    delays = []
    monkeypatch.setattr("time.sleep", delays.append)
    bot_server.replies["sendMessage"].extend(
        [
            (200, {"ok": True, "result": {"message_id": 1}}),
            (429, {"ok": False, "parameters": {"retry_after": 3}}),
            (200, {"ok": True, "result": {"message_id": 2}}),
        ]
    )
    with BotAPI(SecretStr(TOKEN), base_url=bot_server.url) as api:
        api.send_text(42, "x" * 4096 + "tail")
    assert delays == [3]
    assert [body["text"] for _, body, _ in bot_server.calls] == ["x" * 4096, "tail", "tail"]


def test_transport_errors_hide_token_even_in_tracebacks(bot_server, monkeypatch, caplog):
    import traceback

    import httpx

    with BotAPI(SecretStr(TOKEN), base_url=bot_server.url) as api:

        def fail(*args, **kwargs):
            raise httpx.ConnectError(TOKEN)

        monkeypatch.setattr(api._client, "post", fail)
        with pytest.raises(BotAPIError) as error:
            api.get_updates(offset=0)
    assert TOKEN not in "".join(traceback.format_exception(error.value))
    assert TOKEN not in caplog.text
