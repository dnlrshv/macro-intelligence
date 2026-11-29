from __future__ import annotations

import logging
import re
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from mi.llm.types import SandboxError
from mi.telegram.api import BotAPI, BotAPIError
from mi.telegram.bot import TelegramBot
from mi.telegram.config import TelegramSettings
from mi.telegram.state import DailyCapReached, PollerConflictError, TelegramState


def update(number, text=None, chat=42):
    message = {"chat": {"id": chat}, "message_id": number}
    if text is not None:
        message["text"] = text
    return {"update_id": number, "message": message}


def messages(server):
    return [
        re.sub(r"\\(.)", r"\1", body["text"], flags=re.S)
        for method, body, _ in server.calls
        if method == "sendMessage"
    ]


@pytest.fixture
def setup_bot(bot_server, core_settings):
    config = TelegramSettings(owner_id="alice", allowed_chat_ids={42}, daily_call_cap=3)
    clock = Mock(return_value=datetime(2026, 10, 30, 23, 59, tzinfo=UTC))
    engine = Mock()
    engine.brief.side_effect = lambda topic, **kw: SimpleNamespace(markdown=f"# {topic}\n[cited:1]")
    topics = Mock(return_value=["Japan", "Gold"])
    state = TelegramState(core_settings, config, now=clock)
    with BotAPI(SecretStr("123:fake"), base_url=bot_server.url) as api:
        bot = TelegramBot(api, config, engine=engine, state=state, watchlist=topics)
        yield SimpleNamespace(
            bot=bot,
            engine=engine,
            topics=topics,
            state=state,
            config=config,
            clock=clock,
            api=api,
            server=bot_server,
            core=core_settings,
        )


def poll(ctx, *updates):
    ctx.server.replies["getUpdates"].append((200, {"ok": True, "result": list(updates)}))
    ctx.bot.poll_once()


def test_allowlist_ignores_and_logs_before_engine_or_reply(setup_bot, caplog):
    ctx = setup_bot
    caplog.set_level(logging.INFO)
    poll(ctx, update(1, "secret question", chat=666), update(2, "/status", chat=-10))
    ctx.engine.brief.assert_not_called()
    ctx.topics.assert_not_called()
    assert messages(ctx.server) == []
    assert "666" in caplog.text and "-10" in caplog.text
    assert "secret question" not in caplog.text
    assert ctx.state.offset == 3


def test_text_and_brief_commands_use_existing_engine_and_owner(setup_bot):
    ctx = setup_bot
    poll(ctx, update(1, "What about Japan?"), update(2, "/brief Gold"))
    assert ctx.engine.brief.call_args_list[0].args == ("What about Japan?",)
    assert ctx.engine.brief.call_args_list[1].args == ("Gold",)
    assert all(
        call.kwargs == {"owner_id": "alice", "since_last": False}
        for call in ctx.engine.brief.call_args_list
    )
    assert messages(ctx.server) == ["# What about Japan?\n[cited:1]", "# Gold\n[cited:1]"]


def test_watchlist_briefs_and_delta_use_shared_contracts(setup_bot):
    ctx = setup_bot
    poll(ctx, update(1, "/watchlist"), update(2, "/delta Japan"))
    ctx.topics.assert_called_once_with()
    assert [call.args[0] for call in ctx.engine.brief.call_args_list] == ["Japan", "Gold", "Japan"]
    assert ctx.engine.brief.call_args_list[-1].kwargs == {"owner_id": "alice", "since_last": True}
    assert len(messages(ctx.server)) == 3


def test_status_and_empty_watchlist_spend_no_calls(setup_bot):
    ctx = setup_bot
    ctx.topics.return_value = []
    poll(ctx, update(1, "/status"), update(2, "/watchlist"))
    assert "0/3" in messages(ctx.server)[0]
    assert "UTC" in messages(ctx.server)[0]
    assert "read-only" in messages(ctx.server)[0]
    assert "empty" in messages(ctx.server)[1].lower()
    ctx.engine.brief.assert_not_called()


def test_missing_arguments_unknown_commands_and_nontext_never_generate(setup_bot):
    ctx = setup_bot
    poll(
        ctx,
        *(
            update(i, value)
            for i, value in enumerate(
                [
                    "/brief",
                    "/delta ",
                    "/watchlist add Oil",
                    "/status extra",
                    "/exec rm -rf /",
                    None,
                    " ",
                ],
                1,
            )
        ),
    )
    ctx.engine.brief.assert_not_called()
    assert len(messages(ctx.server)) == 5
    assert all("Usage:" in message for message in messages(ctx.server))


def test_daily_cap_cache_restart_expiry_and_utc_rollover(setup_bot):
    ctx = setup_bot
    poll(ctx, update(1, "/brief Japan"), update(2, "Japan"), update(3, "/delta Japan"))
    assert ctx.engine.brief.call_count == 2  # Plain text and /brief share a cache.
    reloaded = TelegramState(ctx.core, ctx.config, now=ctx.clock)
    ctx.bot.state = reloaded
    poll(ctx, update(4, "/brief Japan"), update(5, "/brief Gold"), update(6, "/brief Oil"))
    assert ctx.engine.brief.call_count == 3
    assert "daily" in messages(ctx.server)[-1].lower()
    # Cached replies remain available at the cap; status does not spend a call.
    poll(ctx, update(7, "/brief Japan"), update(8, "/status"))
    assert ctx.engine.brief.call_count == 3
    assert "3/3" in messages(ctx.server)[-1]
    ctx.clock.return_value += timedelta(seconds=901)  # UTC date rolls over and cache expires.
    poll(ctx, update(9, "/brief Japan"))
    assert ctx.engine.brief.call_count == 4
    assert ctx.bot.state.used == 1


def test_cache_expiry_within_same_day_spends_another_call(setup_bot):
    ctx = setup_bot
    ctx.clock.return_value -= timedelta(hours=1)
    poll(ctx, update(1, "Japan"))
    ctx.clock.return_value += timedelta(seconds=901)
    poll(ctx, update(2, "Japan"))
    assert ctx.engine.brief.call_count == 2
    assert ctx.state.used == 2


def test_failed_brief_counts_toward_cap_and_does_not_cache_or_leak_error(setup_bot, caplog):
    ctx = setup_bot
    ctx.engine.brief.side_effect = RuntimeError("private evidence 123:fake")
    poll(ctx, update(1, "Japan"), update(2, "Japan"))
    assert ctx.state.used == 2
    assert ctx.engine.brief.call_count == 2
    assert all("unavailable" in message for message in messages(ctx.server))
    assert "private evidence" not in caplog.text
    assert "123:fake" not in caplog.text


def test_watchlist_cap_applies_per_topic(setup_bot):
    ctx = setup_bot
    ctx.topics.return_value = ["Japan", "Gold", "Oil", "France"]
    poll(ctx, update(1, "/watchlist"))
    assert ctx.engine.brief.call_count == 3
    assert "daily" in messages(ctx.server)[-1].lower()


def test_poll_offset_survives_restart_and_duplicate_updates_are_ignored(setup_bot):
    ctx = setup_bot
    poll(ctx, update(10, "Japan"), update(10, "Japan"))
    assert len(messages(ctx.server)) == 1
    ctx.bot.state = TelegramState(ctx.core, ctx.config, now=ctx.clock)
    poll(ctx, update(9, "Oil"), update(11, "Gold"))
    polls = [body for method, body, _ in ctx.server.calls if method == "getUpdates"]
    assert [body["offset"] for body in polls] == [0, 11]
    assert ctx.engine.brief.call_count == 2
    assert ctx.bot.state.offset == 12
    assert {method for method, _, _ in ctx.server.calls} == {"getUpdates", "sendMessage"}


@pytest.mark.parametrize("status", [403, 429, 500])
def test_polling_retries_api_failure_until_stopped(setup_bot, status):
    ctx = setup_bot
    ctx.server.replies["getUpdates"].append(
        (status, {"ok": False, "parameters": {"retry_after": 2}})
    )
    stop = Mock()
    stop.is_set.side_effect = [False, False, True]
    ctx.bot.run(stop=stop)
    stop.wait.assert_called_once_with(2)
    assert len(ctx.server.calls) == 2
    assert ctx.state.offset == 0


def test_cap_is_atomic_across_concurrent_state_instances(setup_bot):
    ctx = setup_bot
    errors = []
    successes = []

    def work(index):
        try:
            state = TelegramState(ctx.core, ctx.config, now=ctx.clock)
            successes.append(state.brief(f"topic-{index}", False, lambda: "brief"))
        except DailyCapReached:
            pass
        except Exception as exc:
            errors.append(exc)

    workers = [threading.Thread(target=work, args=(i,)) for i in range(12)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert errors == []
    assert len(successes) == 3
    assert ctx.state.used == 3


def test_state_writes_are_guarded_and_refuse_symlink_escape(core_settings, tmp_path):
    config = TelegramSettings(owner_id="alice", allowed_chat_ids={42})
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (tmp_path / "cache").symlink_to(outside, target_is_directory=True)
    state = TelegramState(core_settings, config)
    with pytest.raises(SandboxError):
        state.brief("Japan", False, lambda: "brief")
    assert list(outside.iterdir()) == []
    outside.rmdir()


def test_cache_is_owner_scoped_and_delta_is_a_separate_entry(setup_bot):
    ctx = setup_bot
    poll(ctx, update(1, "Japan"), update(2, "/delta Japan"))
    bob = ctx.config.model_copy(update={"owner_id": "bob"})
    ctx.bot.config = bob
    ctx.bot.state = TelegramState(ctx.core, bob, now=ctx.clock)
    poll(ctx, update(3, "Japan"))
    assert ctx.engine.brief.call_count == 3
    assert ctx.engine.brief.call_args.kwargs["owner_id"] == "bob"


@pytest.mark.parametrize("status", [400, 403, 404])
def test_permanent_delivery_failure_does_not_block_other_chats(setup_bot, caplog, status):
    ctx = setup_bot
    ctx.bot.config = ctx.config.model_copy(update={"allowed_chat_ids": frozenset({42, 43})})
    offsets = []
    failures = []
    for _ in range(3):
        # Replay both updates to verify the persisted cursor suppresses redelivery.
        ctx.server.replies["sendMessage"].clear()
        ctx.server.replies["sendMessage"].extend(
            [
                (status, {"ok": False, "description": "private question 123:fake"}),
                (200, {"ok": True, "result": {"message_id": 2}}),
            ]
        )
        try:
            poll(ctx, update(1, "/brief Japan"), update(2, "/status", chat=43))
        except BotAPIError as error:
            failures.append(error.status)
        offsets.append(
            next(
                body["offset"]
                for method, body, _ in reversed(ctx.server.calls)
                if method == "getUpdates"
            )
        )
        ctx.bot.state = TelegramState(ctx.core, ctx.config, now=ctx.clock)

    assert offsets == [0, 3, 3], f"poll offsets {offsets}; delivery errors {failures}"
    assert failures == []
    assert ctx.bot.state.offset == 3
    sends = [body for method, body, _ in ctx.server.calls if method == "sendMessage"]
    assert [body["chat_id"] for body in sends] == [42, 43]
    assert "read-only" in messages(ctx.server)[-1]
    assert ctx.engine.brief.call_count == 1
    assert ctx.state.used == 1
    assert "permanent" in caplog.text.lower() and str(status) in caplog.text
    assert "private question" not in caplog.text
    assert "123:fake" not in caplog.text


@pytest.mark.parametrize("status", [401, 408, 500, 502, 503])
def test_delivery_failure_retries_cached_generation_without_acknowledging(setup_bot, status):
    ctx = setup_bot
    ctx.server.replies["sendMessage"].append((status, {"ok": False}))
    with pytest.raises(BotAPIError):
        poll(ctx, update(1, "Japan"))
    assert ctx.state.offset == 0
    poll(ctx, update(1, "Japan"))
    assert ctx.engine.brief.call_count == 1
    assert ctx.state.used == 1
    assert ctx.state.offset == 2


def test_corrupt_state_cannot_reset_quota(setup_bot):
    ctx = setup_bot
    poll(ctx, update(1, "Japan"))
    (ctx.core.data_root / "cache/telegram/state.json").write_text('{"used": -10}')
    generate = Mock(return_value="unsafe")
    with pytest.raises(RuntimeError, match="invalid Telegram state"):
        ctx.state.brief("Gold", False, generate)
    generate.assert_not_called()


def test_state_rechecks_mounted_root_before_every_operation(setup_bot, monkeypatch):
    from mi.core.guard import DataRootError

    ctx = setup_bot
    poll(ctx, update(1, "Japan"))
    path = ctx.core.data_root / "cache/telegram/state.json"
    original = path.read_bytes()
    guard = Mock(side_effect=DataRootError("volume unmounted"))
    monkeypatch.setattr("mi.telegram.state.check_data_root", guard)
    generate = Mock(return_value="brief")
    for operation in (
        lambda: ctx.state.brief("Gold", False, generate),
        lambda: ctx.state.acknowledge(9),
        lambda: ctx.state.used,
        lambda: ctx.state.offset,
    ):
        with pytest.raises(DataRootError):
            operation()
    generate.assert_not_called()
    assert guard.call_count == 4
    assert path.read_bytes() == original


def test_unmount_during_generation_prevents_post_generation_cache_write(setup_bot, monkeypatch):
    import json

    from mi.core.guard import DataRootError
    from mi.telegram import state as state_module

    ctx = setup_bot
    original_guard = state_module.check_data_root
    mounted = True

    def guard(settings):
        if not mounted:
            raise DataRootError("volume unmounted during generation")
        return original_guard(settings)

    def generate():
        nonlocal mounted
        mounted = False
        return "must not be cached under an unmounted volume"

    monkeypatch.setattr(state_module, "check_data_root", guard)
    with pytest.raises(DataRootError):
        ctx.state.brief("Japan", False, generate)
    stored = json.loads((ctx.core.data_root / "cache/telegram/state.json").read_text())
    assert stored["used"] == 1  # Reservation was safely persisted before the unmount.
    assert stored["cache"] == {}


def test_second_poller_for_same_token_is_refused_via_lock_file(setup_bot):
    ctx = setup_bot
    fp = ctx.api.token_fingerprint
    assert len(fp) == 16 and "123:fake" not in fp
    with ctx.state.poller_lock(fp) as lock_path:
        assert lock_path.is_file()
        assert (lock_path.stat().st_mode & 0o777) == 0o600
        assert "123:fake" not in lock_path.read_text()
        with pytest.raises(PollerConflictError, match="refusing to start a second Telegram poller"):
            ctx.bot.run()
        assert ctx.server.calls == []  # Refused before any getUpdates network call.

    # Once the first poller releases the lock, the next poller can start cleanly.
    ctx.server.replies["getUpdates"].append((200, {"ok": True, "result": [update(1, "/status")]}))
    stop = Mock()
    stop.is_set.side_effect = [False, True]
    ctx.bot.run(stop=stop)
    assert [m for m, _, _ in ctx.server.calls] == ["getUpdates", "sendMessage"]


def test_poller_stops_immediately_on_409_conflict_across_tailnet_hosts(setup_bot):
    ctx = setup_bot
    ctx.server.replies["getUpdates"].append(
        (409, {"ok": False, "description": "Conflict: terminated by other getUpdates request"})
    )
    stop = Mock()
    stop.is_set.return_value = False
    with pytest.raises(PollerConflictError, match="409 Conflict"):
        ctx.bot.run(stop=stop)
    stop.wait.assert_not_called()
    assert len(ctx.server.calls) == 1


def test_cache_keeps_briefs_from_allow_out_of_a_withhold_restart(setup_bot):
    ctx = setup_bot
    allowed = TelegramState(ctx.core.model_copy(update={"premium_bodies": "allow"}), ctx.config)
    withheld = TelegramState(ctx.core.model_copy(update={"premium_bodies": "withhold"}), ctx.config)
    assert allowed.brief("Japan", False, lambda: "premium evidence") == "premium evidence"
    assert withheld.brief("Japan", False, lambda: "public evidence") == "public evidence"
    assert allowed.brief("Japan", False, lambda: "new") == "premium evidence"
    assert withheld.used == 2
