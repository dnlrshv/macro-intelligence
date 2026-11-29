"""Q10c: a LaunchAgent that keeps failing to start, and a night with no finished collection,
raise a health alert with the reason (offline; the DB-backed parts are marked ``db``)."""

from __future__ import annotations

import itertools
import json
import os
import shutil
import socket
import tempfile
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import Engine, text
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import Settings, get_settings
from mi.health import AlertThresholds, HealthReport, collect_health, evaluate_alerts
from mi.health.alerts import COLLECT_IDLE_STAGE, DB_STAGE, SERVICE_STAGE, Alert
from mi.health.model import CollectionActivity
from mi.health.notify import REPEAT_AFTER, STATE_PATH, notify_alerts
from mi.health.services import (
    REPEAT_SECONDS,
    STALE_AFTER,
    failure_streak,
    parse_events,
    read_tail,
    repeated,
    service_failures,
)
from mi.llm.sandbox import write_private
from mi.ops.window import NightWindow
from tests.health.conftest import NOW, Seed

runner = CliRunner()
T0 = datetime(2026, 11, 22, 3, 0, tzinfo=UTC)
REASON = "refused: a symlink below /data/tmp is dangling (target /data/tmp/x does not exist)"


def stamp(at: datetime) -> str:
    return at.strftime("%Y-%m-%dT%H:%M:%SZ")


_inv_numbers = itertools.count(1_700_000_000)


def new_inv() -> str:
    """A fresh invocation id, as ops/bin/mi-service makes it (start time and pid)."""
    return f"{next(_inv_numbers)}-4242"


def refusal(
    at: datetime, svc: str = "workers", reason: str = REASON, inv: str | None = None
) -> str:
    return f"{stamp(at)} mi-service[{svc}:{inv or new_inv()}]: exit 78: {reason}\n"


def started(at: datetime, svc: str = "workers", inv: str | None = None) -> str:
    return f"{stamp(at)} mi-service[{svc}:{inv or new_inv()}]: starting {svc}\n"


def exited(at: datetime, status: int, svc: str = "workers", inv: str | None = None) -> str:
    return f"{stamp(at)} mi-service[{svc}:{inv or new_inv()}]: exited with status {status}\n"


def invocation(at: datetime, status: int, svc: str = "workers") -> str:
    """One invocation that started and then exited with ``status``."""
    inv = new_inv()
    return started(at, svc, inv) + exited(at, status, svc, inv)


def minutes(*offsets: int, **kw) -> str:
    return "".join(refusal(T0 + timedelta(minutes=m), **kw) for m in offsets)


def streak(text: str):
    return failure_streak("workers", parse_events(text))


def streak_at(text: str, now: datetime):
    """The streak as a watcher sampling at ``now`` sees it: a start that has not ended by then
    counts only once it has run STABLE_SECONDS (``streak`` samples at the real time, long after
    T0, when every such start in these logs has)."""
    return failure_streak("workers", parse_events(text), now)


# --- the service log -> failure streak -----------------------------------------------------


def test_three_consecutive_refusals_are_a_repeating_failure_with_the_reason() -> None:
    failure = streak(minutes(0, 1, 2))
    assert failure is not None
    assert (failure.failures, failure.reason) == (3, REASON)
    assert failure.first_at == T0 and failure.last_at == T0 + timedelta(minutes=2)
    assert repeated(failure, T0 + timedelta(minutes=3))


def test_two_quick_refusals_are_not_yet_repeating() -> None:
    failure = streak(minutes(0, 1))
    assert failure is not None and not repeated(failure, T0 + timedelta(minutes=2))


def test_a_failure_that_lasts_past_thirty_minutes_repeats_even_if_few() -> None:
    failure = streak(minutes(0))
    assert failure is not None
    assert not repeated(failure, T0 + timedelta(seconds=REPEAT_SECONDS))
    assert repeated(failure, T0 + timedelta(seconds=REPEAT_SECONDS + 1))


def test_a_successful_start_ends_the_streak() -> None:
    log = minutes(0, 1, 2) + started(T0 + timedelta(minutes=3))
    assert streak(log) is None


def test_a_start_that_exits_non_zero_afterwards_is_a_failed_invocation() -> None:
    log = (
        minutes(0)
        + invocation(T0 + timedelta(minutes=1), 3)
        + invocation(T0 + timedelta(minutes=2), 3)
    )
    failure = streak(log)
    assert failure is not None and failure.failures == 3
    assert failure.reason == "exited with status 3"
    # a start the service survived, before the failures, ends the streak only at its own place
    healthy = started(T0 - timedelta(hours=1)) + log
    assert streak(healthy).failures == 3  # type: ignore[union-attr]
    ran = minutes(0) + started(T0 + timedelta(minutes=1))
    assert streak(ran) is None


def test_three_invocations_that_exit_after_start_are_three_failures() -> None:
    """The service exits 17 each time (the wrapper logs only a start and the exit)."""
    failure = streak("".join(invocation(T0 + timedelta(minutes=m), 17) for m in (0, 1, 2)))
    assert failure is not None and failure.failures == 3
    assert repeated(failure, T0 + timedelta(minutes=3))


def test_a_refusal_never_pairs_with_an_earlier_start() -> None:
    """Two refusals, a start that worked, one later refusal: the later refusal is its own
    invocation, one failure (it used to merge with the first two into a streak of three)."""
    log = minutes(0, 1) + started(T0 + timedelta(minutes=2)) + minutes(3)
    failure = streak(log)
    assert failure is not None and failure.failures == 1
    assert not repeated(failure, T0 + timedelta(minutes=4))


def test_an_older_failure_a_start_and_two_new_refusals_are_two_failures() -> None:
    log = minutes(0) + started(T0 + timedelta(minutes=1)) + minutes(2, 3)
    failure = streak(log)
    assert failure is not None and failure.failures == 2


def test_interleaved_invocations_are_told_apart_by_their_id() -> None:
    a, b = new_inv(), new_inv()
    log = (
        started(T0, inv=a)
        + started(T0 + timedelta(minutes=1), inv=b)
        + exited(T0 + timedelta(minutes=2), 5, inv=a)
        + refusal(T0 + timedelta(minutes=3))
    )
    failure = streak(log)  # a failed, b (still running) did not: it breaks the streak
    assert failure is not None and failure.failures == 1
    assert failure.first_at == T0 + timedelta(minutes=3)


def test_a_failure_after_the_start_of_the_same_invocation_is_one_failure() -> None:
    inv = new_inv()
    log = started(T0, inv=inv) + refusal(T0 + timedelta(seconds=1), inv=inv, reason="refused: x")
    failure = streak(log)
    assert failure is not None and failure.failures == 1 and failure.reason == "refused: x"


def test_lines_without_an_invocation_id_count_as_one_invocation_each() -> None:
    log = f"{stamp(T0)} mi-service[workers]: exit 78: refused: x\n" * 3
    failure = streak(log)
    assert failure is not None and failure.failures == 3


def test_unrelated_lines_are_ignored() -> None:
    log = "postgres noise\n" + minutes(0) + "garbage mi-service: starting\n" + minutes(1, 2)
    failure = streak(log)
    assert failure is not None and failure.failures == 3
    assert parse_events(f"{stamp(T0)} mi-service[workers:1-2]: collector web is disabled\n") == []
    assert (
        parse_events(f"{stamp(T0)} mi-service: removed stale browser temp dir /x (older)\n") == []
    )


def test_a_clean_exit_is_not_a_failure() -> None:
    inv = new_inv()
    assert (
        streak(
            started(T0, inv=inv) + f"{stamp(T0)} mi-service[workers:{inv}]: exited with status 0\n"
        )
        is None
    )


def test_old_history_is_not_an_alert() -> None:
    failure = streak(minutes(0, 1, 2))
    assert failure is not None
    assert not repeated(failure, T0 + timedelta(minutes=2) + STALE_AFTER + timedelta(seconds=1))


def test_service_failures_read_every_services_log(tmp_path: Path) -> None:
    (tmp_path / "workers.log").write_text(minutes(0, 1, 2))
    (tmp_path / "collect-web.log").write_text(minutes(0, svc="collect-web", reason="refused: x"))
    (tmp_path / "scheduler.log").write_text(started(T0, "scheduler"))
    (tmp_path / "unrelated.log").write_text(minutes(0, 1, 2, svc="unrelated"))
    found = service_failures(tmp_path, now=T0 + timedelta(hours=1))
    assert [(f.service, f.failures) for f in found] == [("collect-web", 1), ("workers", 3)]
    assert service_failures(tmp_path / "missing", now=T0) == ()


def test_a_symlinked_log_is_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside.log"
    outside.write_text(minutes(0, 1, 2))
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "workers.log").symlink_to(outside)
    assert read_tail(logs / "workers.log") is None
    assert service_failures(logs, now=T0 + timedelta(hours=1)) == ()


def test_only_the_tail_of_a_huge_log_is_read(tmp_path: Path) -> None:
    log = tmp_path / "workers.log"
    log.write_text("x" * 600_000 + "\n" + minutes(0, 1, 2))
    (found,) = service_failures(tmp_path, now=T0 + timedelta(hours=1))
    assert found.failures == 3


# --- review round 2: pending restarts, unterminated output, unreadable lines -----------------


def crash_loop(*offsets: int) -> str:
    """Starts that each exited 17 (a service crashing), at T0 + ``offsets`` minutes."""
    return "".join(invocation(T0 + timedelta(minutes=m), 17) for m in offsets)


def test_a_restart_that_is_still_running_does_not_hide_the_crashes_before_it() -> None:
    from mi.health.services import STABLE_SECONDS

    log = crash_loop(0, 1, 2) + started(T0 + timedelta(minutes=3))
    now = T0 + timedelta(minutes=4)
    failure = streak_at(log, now)
    assert failure is not None and failure.failures == 3
    assert failure.reason == "exited with status 17"
    assert failure.running_since == T0 + timedelta(minutes=3)
    assert repeated(failure, now)
    # it hides them once it has run STABLE_SECONDS without failing: a successful start
    assert streak_at(log, T0 + timedelta(minutes=3, seconds=STABLE_SECONDS)) is None
    # or as soon as it ends well
    inv = new_inv()
    ended = crash_loop(0, 1, 2) + started(T0 + timedelta(minutes=3), inv=inv)
    for end in ("exited cleanly", "stopped by a signal (status 143)", "exited with status 0"):
        line = f"{stamp(T0 + timedelta(minutes=3))} mi-service[workers:{inv}]: {end}\n"
        assert streak_at(ended + line, now) is None, end


def test_a_young_start_between_failures_of_interleaved_invocations_hides_neither() -> None:
    a, b = new_inv(), new_inv()
    log = (
        started(T0, inv=a)
        + started(T0 + timedelta(minutes=1), inv=b)
        + exited(T0 + timedelta(minutes=2), 5, inv=a)
        + refusal(T0 + timedelta(minutes=3))
    )
    young = streak_at(log, T0 + timedelta(minutes=4))  # b may be the next crash
    assert young is not None and young.failures == 2
    assert young.running_since == T0 + timedelta(minutes=1)
    stable = streak_at(log, T0 + timedelta(minutes=1, seconds=1800))
    assert stable is not None and stable.failures == 1  # b ran long enough: it ends the streak


def test_a_crash_loop_sampled_between_its_restarts_is_reported_every_time(tmp_path: Path) -> None:
    """A KeepAlive agent crashing every minute is restarted by launchd: most samples see a start
    that has not ended yet. Every sample reports the loop."""
    log = tmp_path / "workers.log"
    text = ""
    for m in range(6):
        inv = new_inv()
        at = T0 + timedelta(minutes=m)
        text += started(at, inv=inv)
        log.write_text(text)  # sampled while this start runs
        found = service_failures(tmp_path, now=at + timedelta(seconds=30))
        if m >= 3:
            assert [(f.service, f.failures) for f in found] == [("workers", m)]
        text += exited(at + timedelta(seconds=40), 17, inv=inv)
        log.write_text(text)  # and after it crashed
        if m >= 2:
            found = service_failures(tmp_path, now=at + timedelta(seconds=50))
            assert [(f.service, f.failures) for f in found] == [("workers", m + 1)]


def test_the_alert_says_a_start_is_still_running(tmp_path: Path) -> None:
    (tmp_path / "workers.log").write_text(crash_loop(0, 1, 2) + started(T0 + timedelta(minutes=3)))
    now = T0 + timedelta(minutes=4)
    failures = service_failures(tmp_path, now=now)
    report = HealthReport(generated_at=now, stages=(), sources=())
    (alert,) = evaluate_alerts(report, AlertThresholds(), failures).alerts
    assert alert.message == (
        "service workers: 3 consecutive failed start(s) since 2026-11-22 03:00Z; last reason: "
        "exited with status 17 (a start at 2026-11-22 03:03Z has not ended yet)"
    )


def test_a_record_after_unterminated_output_is_found() -> None:
    """The service's last line had no newline and the wrapper's record followed on the same
    line (a writer the wrapper cannot see can still race it): the record is at its end."""
    inv = new_inv()
    log = "".join(
        started(T0 + timedelta(minutes=m), inv=f"{inv}{m}")
        + "fatal: no newline"
        + exited(T0 + timedelta(minutes=m, seconds=5), 17, inv=f"{inv}{m}")
        for m in (0, 1, 2)
    )
    failure = streak(log)  # each start is pending, if its exit is not found
    assert failure is not None and failure.failures == 3
    assert failure.reason == "exited with status 17"
    # the last record on such a line wins; a record at the start of a line is read as it is
    odd = f"x {stamp(T0)} mi-service: noise {refusal(T0, inv='1-1')}"
    assert [e.reason for e in parse_events(odd)] == [REASON]
    quoted = refusal(T0, reason=f"refused: {stamp(T0)} mi-service[workers:2-2]: starting workers")
    (event,) = parse_events(quoted)
    assert event.failed and event.reason.endswith("starting workers")


def test_an_impossible_timestamp_is_skipped_not_fatal(tmp_path: Path) -> None:
    """Review round 2 (P2): one line with month 99 in api.log raised ValueError and stopped the
    scan before it reached the workers' three refusals."""
    (tmp_path / "api.log").write_text(
        "2026-99-01T00:00:00Z mi-service[api:123-456]: exited with status 1\n"
    )
    (tmp_path / "workers.log").write_text(
        "2026-02-30T00:00:00Z mi-service[workers:9-9]: exit 78: refused: x\n" + minutes(0, 1, 2)
    )
    found = service_failures(tmp_path, now=T0 + timedelta(hours=1))
    assert [(f.service, f.failures) for f in found] == [("workers", 3)]


def test_a_fifo_in_place_of_a_log_does_not_block_the_scan(tmp_path: Path) -> None:
    """Review round 2 (P2): opening a FIFO for reading waits for a writer, so the watcher hung
    there and never reported anything."""
    import subprocess
    import sys

    os.mkfifo(tmp_path / "api.log")
    (tmp_path / "workers.log").write_text(minutes(0, 1, 2))
    probe = (
        "import sys; from datetime import datetime; from pathlib import Path; "
        "from mi.health.services import service_failures; "
        "print([f.service for f in service_failures(Path(sys.argv[1]), "
        "datetime.fromisoformat(sys.argv[2]))])"
    )
    now = (T0 + timedelta(hours=1)).isoformat()
    result = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path), now],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['workers']"
    assert read_tail(tmp_path / "api.log") is None


def test_a_log_directory_that_leaves_the_data_root_is_not_read(tmp_path: Path) -> None:
    from mi.health.services import service_log_dir

    root = tmp_path / "root"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "workers.log").write_text(minutes(0, 1, 2))
    (root / "logs").mkdir(parents=True)
    assert service_log_dir(root) == root / "logs" / "services"  # absent: nothing to read yet
    (root / "logs" / "services").symlink_to(outside)
    assert service_log_dir(root) is None
    inside = root / "elsewhere"
    inside.mkdir()
    (root / "logs" / "services").unlink()
    (root / "logs" / "services").symlink_to(inside)  # a link that stays inside is fine
    assert service_log_dir(root) == root / "logs" / "services"


def test_recovered_refusals_merge_with_the_log_by_invocation(tmp_path: Path) -> None:
    """Refusals that only syslog had (mi.health.syslog_recovery) count with the log's own
    invocations, in time order, and an invocation in both counts once."""
    both = refusal(T0, inv="7-7")
    (tmp_path / "workers.log").write_text(both + started(T0 + timedelta(minutes=5)))
    recovered = [both.strip(), refusal(T0 + timedelta(minutes=1)).strip()]
    recovered.append(refusal(T0 + timedelta(minutes=2)).strip())
    found = service_failures(tmp_path, now=T0 + timedelta(minutes=6), recovered=recovered)
    (failure,) = found
    assert failure.failures == 3 and failure.first_at == T0
    # without a log directory at all, the recovered records alone
    (alone,) = service_failures(None, now=T0 + timedelta(minutes=6), recovered=recovered)
    assert alone.failures == 3
    # a start after them that ended well ends that streak
    ended = started(T0 + timedelta(minutes=5), inv="8-8")
    ended += f"{stamp(T0 + timedelta(minutes=5))} mi-service[workers:8-8]: exited cleanly\n"
    (tmp_path / "workers.log").write_text(ended)
    assert service_failures(tmp_path, now=T0 + timedelta(minutes=6), recovered=recovered) == ()


# --- alerts -------------------------------------------------------------------------------


def bare_report() -> HealthReport:
    return HealthReport(generated_at=T0 + timedelta(hours=1), stages=(), sources=())


def test_a_repeating_failure_raises_an_alert_with_the_refusal_reason(tmp_path: Path) -> None:
    (tmp_path / "workers.log").write_text(minutes(0, 1, 2))
    failures = service_failures(tmp_path, now=bare_report().generated_at)
    result = evaluate_alerts(bare_report(), AlertThresholds(), failures)
    (alert,) = result.alerts
    assert alert.stage == SERVICE_STAGE and alert.subject == "workers"
    assert "workers" in alert.message and "3 consecutive" in alert.message
    assert REASON in alert.message
    assert result.triggered and result.to_dict()["alerts"][0]["message"] == alert.message


def test_without_service_failures_nothing_changes() -> None:
    assert not evaluate_alerts(bare_report(), AlertThresholds()).triggered
    assert not evaluate_alerts(bare_report(), AlertThresholds(), ()).triggered


def activity(**kw) -> CollectionActivity:
    window = NightWindow()
    start, end = window.last_completed(NOW)
    fields = {
        "last_finished_at": None,
        "sources_expected": 1,
        "window_start": start,
        "window_end": end,
    }
    return CollectionActivity(**{**fields, **kw})


def test_collection_idle_for_a_whole_night_alerts() -> None:
    last = NOW - timedelta(days=2)
    report = HealthReport(
        generated_at=NOW, stages=(), sources=(), collection=activity(last_finished_at=last)
    )
    (alert,) = evaluate_alerts(report, AlertThresholds()).alerts
    assert alert.stage == COLLECT_IDLE_STAGE
    assert "no collect job finished" in alert.message and "night window" in alert.message


def test_collection_that_finished_in_the_last_window_is_fine() -> None:
    inside = activity().window_start + timedelta(hours=2)
    report = HealthReport(
        generated_at=NOW, stages=(), sources=(), collection=activity(last_finished_at=inside)
    )
    assert not evaluate_alerts(report, AlertThresholds()).triggered


def test_collection_that_never_finished_alerts_only_while_a_source_expects_a_visit() -> None:
    def alerts(expected: int):
        report = HealthReport(
            generated_at=NOW,
            stages=(),
            sources=(),
            collection=activity(last_finished_at=None, sources_expected=expected),
        )
        return evaluate_alerts(report, AlertThresholds()).alerts

    (alert,) = alerts(2)
    assert "no collect job has ever finished" in alert.message
    assert "2 enabled source(s)" in alert.message
    assert alerts(0) == ()


@pytest.mark.parametrize(
    ("moment", "start", "end"),
    [
        # after the window of the same date
        ("2026-11-22T12:00:00+00:00", "2026-11-21T23:30:00+00:00", "2026-11-22T06:00:00+00:00"),
        # inside a window: the previous one is the last completed
        ("2026-11-22T03:00:00+00:00", "2026-11-20T23:30:00+00:00", "2026-11-21T06:00:00+00:00"),
        # the night DST ends in Europe/Zurich (2026-10-25 03:00 local): +02:00 start, +01:00 end
        ("2026-10-25T12:00:00+00:00", "2026-10-24T22:30:00+00:00", "2026-10-25T06:00:00+00:00"),
    ],
)
def test_last_completed_window_follows_the_host_timezone(moment: str, start: str, end: str) -> None:
    got_start, got_end = NightWindow().last_completed(datetime.fromisoformat(moment))
    assert (got_start.isoformat(), got_end.isoformat()) == (start, end)
    assert got_start.astimezone(ZoneInfo("Europe/Zurich")).strftime("%H:%M") == "00:30"


# --- delivery ------------------------------------------------------------------------------


def alert(subject: str = "workers", text: str = "service workers: 3 consecutive") -> Alert:
    return Alert(SERVICE_STAGE, 0.0, 0.0, 3, 0, subject=subject, detail=text)


def test_new_alerts_are_sent_once_and_repeated_only_after_the_interval(tmp_path: Path) -> None:
    sent: list[list[str]] = []
    settings = Settings(data_root=tmp_path, allow_any_data_root=True)

    def send(messages: list[str], _settings: Settings) -> int:
        sent.append(messages)
        return 1

    first = notify_alerts([alert()], tmp_path, settings, now=T0, send=send)
    assert [a.subject for a in first] == ["workers"] and len(sent) == 1
    again = notify_alerts([alert()], tmp_path, settings, now=T0 + timedelta(minutes=10), send=send)
    assert again == [] and len(sent) == 1
    other = notify_alerts(
        [alert(), alert("scheduler", "service scheduler: down")],
        tmp_path,
        settings,
        now=T0 + timedelta(minutes=20),
        send=send,
    )
    assert [a.subject for a in other] == ["scheduler"]
    assert sent[-1] == ["service scheduler: down"]
    later = notify_alerts([alert()], tmp_path, settings, now=T0 + REPEAT_AFTER, send=send)
    assert [a.subject for a in later] == ["workers"]


def test_a_cleared_alert_is_forgotten_so_a_recurrence_is_new(tmp_path: Path) -> None:
    sent: list[list[str]] = []
    settings = Settings(data_root=tmp_path, allow_any_data_root=True)

    def send(messages: list[str], _settings: Settings) -> int:
        sent.append(messages)
        return 1

    notify_alerts([alert()], tmp_path, settings, now=T0, send=send)
    notify_alerts([], tmp_path, settings, now=T0 + timedelta(minutes=10), send=send)
    assert notify_alerts([alert()], tmp_path, settings, now=T0 + timedelta(minutes=20), send=send)
    assert len(sent) == 2


def test_a_failed_send_is_retried_next_run(tmp_path: Path) -> None:
    settings = Settings(data_root=tmp_path, allow_any_data_root=True)

    def boom(_messages: list[str], _settings: Settings) -> int:
        raise RuntimeError("telegram down")

    with pytest.raises(RuntimeError):
        notify_alerts([alert()], tmp_path, settings, now=T0, send=boom)
    assert not (tmp_path / STATE_PATH).exists()
    assert notify_alerts(
        [alert()], tmp_path, settings, now=T0 + timedelta(minutes=1), send=lambda m, s: 1
    )


def test_alerts_reach_the_owner_chats_through_the_telegram_bot_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in list(os.environ):
        if name == "MI_OWNER_ID" or name.startswith("MI_TELEGRAM_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("MI_OWNER_ID", "owner")
    monkeypatch.setenv("MI_TELEGRAM_ALLOWED_CHAT_IDS", "[101,202]")
    write_private(tmp_path, "secrets/telegram-token", "SYNTHETIC-TEST-TOKEN")
    settings = Settings(data_root=tmp_path, allow_any_data_root=True)
    sent: list[dict] = []

    def handle(_transport, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.telegram.org" and request.url.path.endswith("/sendMessage")
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {}})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    delivered = notify_alerts([alert(text=f"service workers: {REASON}")], tmp_path, settings)
    assert len(delivered) == 1
    assert sorted(m["chat_id"] for m in sent) == [101, 202]
    assert "dangling" in sent[0]["text"]


# --- DB: collection activity from the persisted collect jobs ---------------------------------


URL = "https://example.test/feed"


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The collector kinds the watcher's environment switches on: web only (the default)."""
    for kind in ("WEB", "RSS", "TELEGRAM", "IMAP", "DISCLOSURES"):
        monkeypatch.delenv(f"MI_COLLECT_ENABLE_{kind}", raising=False)


def window_start(conn) -> datetime:
    report = collect_health(conn, now=NOW).collection
    assert report is not None
    return report.window_start


@pytest.mark.db
def test_no_collectable_source_means_nothing_is_expected(conn, seed: Seed, flags: None) -> None:
    empty = collect_health(conn, now=NOW).collection
    assert empty is not None and empty.sources_expected == 0 and not empty.idle
    seed.source("no-url", created_at=NOW - timedelta(days=3))  # not collectable: no url
    seed.source("off", enabled=False, url=URL, created_at=NOW - timedelta(days=3))
    seed.source("fresh", url=URL, created_at=NOW - timedelta(hours=1))  # after the window opened
    seed.source("mail", url=URL, source_type="email", created_at=NOW - timedelta(days=3))
    nothing = collect_health(conn, now=NOW).collection
    assert nothing is not None and nothing.sources_expected == 0 and not nothing.idle


@pytest.mark.db
def test_an_enabled_source_with_no_job_ever_is_a_missed_night(
    conn, seed: Seed, flags: None
) -> None:
    """The review's probe: an enabled web source three days old and an empty job table (the
    scheduler never created the first job). No job existing used to silence the alert."""
    seed.source("a", url=URL, created_at=NOW - timedelta(days=3))
    report = collect_health(conn, now=NOW)
    assert report.collection is not None
    assert report.collection.sources_expected == 1 and report.collection.last_finished_at is None
    assert report.collection.idle
    (alert,) = evaluate_alerts(report, AlertThresholds()).alerts
    assert alert.stage == COLLECT_IDLE_STAGE and "no collect job has ever finished" in alert.message


@pytest.mark.db
def test_a_source_of_a_switched_off_collector_is_not_expected(
    conn, seed: Seed, monkeypatch: pytest.MonkeyPatch, flags: None
) -> None:
    seed.source("feed", url=URL, source_type="rss", created_at=NOW - timedelta(days=3))
    off = collect_health(conn, now=NOW).collection
    assert off is not None and off.sources_expected == 0  # rss is off by default
    monkeypatch.setenv("MI_COLLECT_ENABLE_RSS", "1")
    on = collect_health(conn, now=NOW).collection
    assert on is not None and on.sources_expected == 1 and on.idle
    monkeypatch.setenv("MI_COLLECT_ENABLE_WEB", "0")
    seed.source("page", url=URL, created_at=NOW - timedelta(days=3))
    still = collect_health(conn, now=NOW).collection
    assert still is not None and still.sources_expected == 1  # the web source stays unexpected


@pytest.mark.db
def test_collect_health_reports_the_last_finished_collect_job(
    conn, seed: Seed, flags: None
) -> None:
    src = seed.source("a", url=URL, created_at=NOW - timedelta(days=3))
    seed.collect_job(src, kind="collect.web", state="queued")
    queued_only = collect_health(conn, now=NOW).collection
    assert queued_only is not None and queued_only.sources_expected == 1 and queued_only.idle
    start = queued_only.window_start
    seed.collect_job(src, kind="collect.rss", finished_at=start - timedelta(hours=3))
    seed.collect_job(src, kind="extract.triage", finished_at=start + timedelta(hours=1))
    stale = collect_health(conn, now=NOW).collection
    assert stale is not None and stale.idle  # extraction jobs are not collection
    assert stale.last_finished_at == start - timedelta(hours=3)
    seed.collect_job(src, kind="collect.web", finished_at=start + timedelta(hours=2))
    fresh = collect_health(conn, now=NOW).collection
    assert fresh is not None and not fresh.idle
    assert fresh.last_finished_at == start + timedelta(hours=2)
    assert (
        json.loads(collect_health(conn, now=NOW).to_json())["collection_activity"]["idle"] is False
    )


@pytest.mark.db
def test_an_rss_fulltext_job_that_finished_in_the_window_is_activity(
    conn, seed: Seed, flags: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The RSS worker also runs collect.rss-fulltext jobs; one finishing in the night is
    collection (the report used to flag idleness during active collection)."""
    monkeypatch.setenv("MI_COLLECT_ENABLE_RSS", "1")
    src = seed.source("feed", url=URL, source_type="rss", created_at=NOW - timedelta(days=3))
    start = window_start(conn)
    seed.collect_job(src, kind="collect.rss-fulltext", finished_at=start + timedelta(hours=2))
    report = collect_health(conn, now=NOW).collection
    assert report is not None and not report.idle
    assert report.last_finished_at == start + timedelta(hours=2)


def test_health_counts_every_job_kind_the_scheduler_runs() -> None:
    from mi.collectors.scheduler import COLLECT_JOB_KINDS
    from mi.health.queries import ACTIVITY_JOB_KINDS

    assert set(COLLECT_JOB_KINDS) <= set(ACTIVITY_JOB_KINDS)


def test_the_table_shows_collection_activity_and_flags_idleness() -> None:
    from mi.health import render_table

    idle = HealthReport(
        generated_at=NOW,
        stages=(),
        sources=(),
        collection=activity(last_finished_at=NOW - timedelta(days=2)),
    )
    table = render_table(idle, evaluate_alerts(idle, AlertThresholds()))
    assert "Collection activity" in table and "IDLE" in table
    assert "ALERTS" in table and "no collect job finished" in table
    fine = HealthReport(
        generated_at=NOW,
        stages=(),
        sources=(),
        collection=activity(last_finished_at=activity().window_start + timedelta(hours=1)),
    )
    assert "IDLE" not in render_table(fine, evaluate_alerts(fine, AlertThresholds()))


@pytest.mark.db
def test_a_failed_collect_job_does_not_count_as_finished(conn, seed: Seed, flags: None) -> None:
    src = seed.source("a", url=URL, created_at=NOW - timedelta(days=3))
    start = collect_health(conn, now=NOW).collection.window_start  # type: ignore[union-attr]
    seed.collect_job(
        src, kind="collect.web", state="failed", finished_at=start + timedelta(hours=1)
    )
    report = collect_health(conn, now=NOW)
    assert report.collection is not None and report.collection.idle
    assert [a.stage for a in evaluate_alerts(report, AlertThresholds()).alerts] == [
        COLLECT_IDLE_STAGE
    ]


# --- `mi health-watch` ------------------------------------------------------------------------


@pytest.fixture
def watch_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("MI_PG_DSN", "MI_HEALTH_ALERT_MAX_AGE_HOURS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setenv("MI_OWNER_ID", "owner")
    monkeypatch.setenv("MI_TELEGRAM_ALLOWED_CHAT_IDS", "[101]")
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_health_watch_alerts_on_failing_services_even_when_the_database_is_down(
    watch_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC)
    logs = watch_env / "logs" / "services"
    logs.mkdir(parents=True)
    (logs / "workers.log").write_text(
        "".join(refusal(now - timedelta(minutes=m)) for m in (3, 2, 1))
    )
    sent: list[list[str]] = []
    monkeypatch.setattr(
        "mi.health.notify.deliver_messages", lambda messages, settings: sent.append(messages) or 1
    )
    result = runner.invoke(app, ["health-watch"])
    assert result.exit_code == 0, result.output
    (messages,) = sent
    assert any("service workers" in m and "dangling" in m for m in messages)
    assert any("cannot read the database" in m for m in messages)  # no MI_PG_DSN
    again = runner.invoke(app, ["health-watch"])
    assert again.exit_code == 0 and len(sent) == 1  # not repeated within the interval


def test_health_watch_is_quiet_when_all_is_well(
    watch_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_PG_DSN", "postgresql+psycopg://x@127.0.0.1:1/none")
    get_settings.cache_clear()
    monkeypatch.setattr(
        "mi.health.queries.collect_health",
        lambda engine: HealthReport(generated_at=datetime.now(UTC), stages=(), sources=()),
    )
    sent: list[list[str]] = []
    monkeypatch.setattr(
        "mi.health.notify.deliver_messages", lambda messages, settings: sent.append(messages) or 1
    )
    result = runner.invoke(app, ["health-watch"])
    assert result.exit_code == 0, result.output
    assert "0 alert(s)" in result.output and sent == []


# --- the database check is bounded: it cannot hold back the service alerts -----------------------
#
# Review round 3: the watcher works out the service alerts first and sends them after the database
# check, and nothing bounded that check's waits: a migration holding a lock on a table it reads, a
# statement that runs on (a stalling disk), a server that takes the connection and never answers,
# each held back alerts that were ready to go for as long as it lasted (and launchd starts no
# second watcher while one runs). Each now fails the check within its bound, and the alerts go out
# with the database alert. The tests below shorten the bounds; the last one checks the real ones.

BOUND = 30.0  # seconds a test waits for a watcher whose database waits end within a few


def failing_workers(root: Path) -> None:
    """Three refusals of workers, just now: a repeating failure the watcher must report."""
    now = datetime.now(UTC)
    logs = root / "logs" / "services"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "workers.log").write_text(
        "".join(refusal(now - timedelta(minutes=m)) for m in (3, 2, 1))
    )


def shorten_bounds(monkeypatch: pytest.MonkeyPatch, **bounds: int) -> None:
    """Shorter ``mi.health.cli.WATCH_*`` bounds, for a quick test. ``raising=False``: a watcher
    without such a bound (as before review round 3) then just waits, which is what these tests
    catch."""
    for name, value in bounds.items():
        monkeypatch.setattr(f"mi.health.cli.{name}", value, raising=False)


def sent_messages(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    sent: list[list[str]] = []
    monkeypatch.setattr(
        "mi.health.notify.deliver_messages", lambda messages, settings: sent.append(messages) or 1
    )
    return sent


def watch_in_background() -> tuple[threading.Thread, list]:
    """``mi health-watch`` in a thread, so that a test can tell how long it waits."""
    results: list = []
    thread = threading.Thread(
        target=lambda: results.append(runner.invoke(app, ["health-watch"])), daemon=True
    )
    thread.start()
    return thread, results


def watch_while_locked(engine: Engine) -> tuple[bool, list]:
    """Runs the watcher while another session holds an ACCESS EXCLUSIVE lock on a table its
    check reads, as a migration would. Whether it finished within BOUND seconds, and its result."""
    with engine.connect() as locker:
        locker.execute(text("LOCK TABLE backfill_ranges IN ACCESS EXCLUSIVE MODE"))
        thread, results = watch_in_background()
        thread.join(BOUND)
        finished = not thread.is_alive()
        locker.rollback()  # lets a watcher that is still waiting finish
    thread.join(BOUND)
    return finished, results


def assert_alerts_went_out(
    finished: bool, results: list, sent: list[list[str]], database_error: str
) -> None:
    assert finished, f"mi health-watch was still waiting for the database after {BOUND:.0f} s"
    (result,) = results
    assert result.exit_code == 0, result.output
    (messages,) = sent
    assert any(
        m.startswith("service workers: 3 consecutive failed start(s)") and "dangling" in m
        for m in messages
    ), messages
    assert any(
        m.startswith("health check cannot read the database") and database_error in m
        for m in messages
    ), messages


@pytest.fixture
def watch_db(watch_env: Path, monkeypatch: pytest.MonkeyPatch, health_engine: Engine) -> Engine:
    """The watcher's database: a migrated one on the test server."""
    monkeypatch.setenv("MI_PG_DSN", health_engine.url.render_as_string(hide_password=False))
    get_settings.cache_clear()
    return health_engine


def test_a_lock_on_the_database_cannot_hold_back_the_service_alerts(
    watch_env: Path, watch_db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    shorten_bounds(monkeypatch, WATCH_LOCK_TIMEOUT_MS=1000)
    failing_workers(watch_env)
    sent = sent_messages(monkeypatch)
    finished, results = watch_while_locked(watch_db)
    assert_alerts_went_out(finished, results, sent, "canceling statement due to lock timeout")


def test_a_database_statement_that_runs_on_cannot_hold_back_the_service_alerts(
    watch_env: Path, watch_db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The statement bound alone (no lock bound) ends a statement that does not finish."""
    shorten_bounds(monkeypatch, WATCH_STATEMENT_TIMEOUT_MS=1000, WATCH_LOCK_TIMEOUT_MS=0)
    failing_workers(watch_env)
    sent = sent_messages(monkeypatch)
    finished, results = watch_while_locked(watch_db)
    assert_alerts_went_out(finished, results, sent, "canceling statement due to statement timeout")


@pytest.fixture
def silent_server() -> Iterator[str]:
    """A Postgres socket that takes connections and never answers (a stalled server): its DSN."""
    directory = Path(tempfile.mkdtemp(prefix="mipg", dir="/tmp"))  # socket paths are short
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(directory / ".s.PGSQL.5432"))
        server.listen(16)  # connections queue up; none is ever accepted or answered
        yield f"postgresql+psycopg://mi@/mi?host={directory}&port=5432"
    finally:
        server.close()  # resets the queued connections: a watcher still waiting fails then
        shutil.rmtree(directory, ignore_errors=True)


def test_a_database_server_that_does_not_answer_cannot_hold_back_the_service_alerts(
    watch_env: Path, silent_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_PG_DSN", silent_server)
    get_settings.cache_clear()
    shorten_bounds(monkeypatch, WATCH_CONNECT_TIMEOUT_SECONDS=2)
    failing_workers(watch_env)
    sent = sent_messages(monkeypatch)
    thread, results = watch_in_background()
    thread.join(BOUND)
    assert_alerts_went_out(not thread.is_alive(), results, sent, "connection timeout expired")


def test_the_watcher_checks_the_database_in_a_session_whose_waits_are_bounded(
    watch_db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real bounds, as the server and the client of the watcher's session have them: a
    connection start within 15 s, each statement within 2 minutes, each lock wait within 30 s."""
    seen: dict[str, str | None] = {}

    def collect(engine: Engine) -> HealthReport:
        with engine.connect() as conn:
            for name in ("statement_timeout", "lock_timeout"):
                seen[name] = conn.exec_driver_sql(f"SHOW {name}").scalar_one()
            client = conn.connection.dbapi_connection.info.get_parameters()  # type: ignore[union-attr]
            seen["connect_timeout"] = client.get("connect_timeout")
        return HealthReport(generated_at=datetime.now(UTC), stages=(), sources=())

    monkeypatch.setattr("mi.health.queries.collect_health", collect)
    sent = sent_messages(monkeypatch)
    result = runner.invoke(app, ["health-watch"])
    assert result.exit_code == 0, result.output
    assert sent == []  # the check ran: no database alert
    assert seen == {"statement_timeout": "2min", "lock_timeout": "30s", "connect_timeout": "15"}


def test_db_stage_constant_is_distinct() -> None:
    assert len({DB_STAGE, SERVICE_STAGE, COLLECT_IDLE_STAGE}) == 3
