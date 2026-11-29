"""Q10c review round 2: refusals that only reached syslog are recovered by the health watch.

The data volume missing, an unsafe log path, a missing checkout or environment file: mi-service
(or the LaunchAgent's launcher) can write the refusal nowhere but syslog. ``mi health-watch``
reads those records back (``log show``), keeps the ones no service log has under the data root,
and reports them; a system log it cannot read is itself reported.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import get_settings
from mi.health.services import STALE_AFTER
from mi.health.syslog_recovery import (
    MAX_PER_SERVICE,
    OVERLAP,
    PREDICATE,
    STATE_PATH,
    SyslogUnavailable,
    load_recovered,
    query_unified_log,
    recover_refusals,
)
from tests.health.test_service_alerts import REASON, refusal, stamp, started

T0 = datetime(2026, 11, 22, 3, 0, tzinfo=UTC)
STALE_MINUTES = int(STALE_AFTER.total_seconds() // 60)

# What `log show --style ndjson` printed on macOS 15.7 for `logger -t mi-service[q10c-probe] --
# <record>` (host2, 2026-11-22), then its summary line. A notice went to stderr.
REAL_EVENT = (
    '{"timezoneName":"","messageType":"Default","eventType":"logEvent","source":null,'
    '"formatString":"%s","userID":501,"activityIdentifier":0,"subsystem":"","category":"",'
    '"threadID":130158926,"senderImageUUID":"87505E5D-DB1E-394B-826A-80559807D752",'
    '"backtrace":{"frames":[{"imageOffset":1707,"imageUUID":"87505E5D-DB1E-394B-826A-80559807D752"}]},'
    '"bootUUID":"FC9D89A4-D3FB-4FD2-A1BB-012E60F24813","processImagePath":"\\/usr\\/bin\\/logger",'
    '"senderImagePath":"\\/usr\\/bin\\/logger","timestamp":"2026-11-22 17:08:57.746108+0100",'
    '"machTimestamp":1476095409684138,"eventMessage":"2026-11-22T00:00:00Z '
    'mi-service[q10c-probe:1795363737-38289]: exit 78: refused: probe message for format check",'
    '"processImageUUID":"87505E5D-DB1E-394B-826A-80559807D752","traceID":12528436510724,'
    '"processID":38303,"senderProgramCounter":1707,"parentActivityIdentifier":0}'
)
REAL_SUMMARY = '{"count":1,"finished":1}'
REAL_NOTICE = "Wall Clock adjustment detected - results might be strange while using --end"


def fake_log(tmp_path: Path, body: str) -> Path:
    """A `log` command on PATH that records its arguments and runs ``body``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    tool = bin_dir / "log"
    tool.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" >"{tmp_path}/log-args"\n{body}\n')
    tool.chmod(0o755)
    return bin_dir


# --- reading the unified log ----------------------------------------------------------------


def test_the_unified_log_query_returns_the_messages_of_logger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out.ndjson"
    output.write_text(f"{REAL_EVENT}\n{REAL_SUMMARY}\n")
    bin_dir = fake_log(tmp_path, f'cat "{output}"; echo "{REAL_NOTICE}" >&2')
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    assert query_unified_log(75) == [
        "2026-11-22T00:00:00Z mi-service[q10c-probe:1795363737-38289]: exit 78: refused: "
        "probe message for format check"
    ]
    args = (tmp_path / "log-args").read_text().splitlines()
    assert args == ["show", "--style", "ndjson", "--last", "75m", "--predicate", PREDICATE]


@pytest.mark.parametrize(
    ("body", "timeout", "expected"),
    [
        ("echo \"log: Must be admin to run 'show' command\" >&2; exit 64", 120, "status 64: log"),
        ("exec sleep 30", 1, "did not finish within 1 s"),
    ],
    ids=["refused", "hung"],
)
def test_a_failing_unified_log_query_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, timeout: float, expected: str
) -> None:
    monkeypatch.setenv("PATH", f"{fake_log(tmp_path, body)}:/usr/bin:/bin")
    with pytest.raises(SyslogUnavailable, match=expected):
        query_unified_log(5, timeout=timeout)


def test_no_unified_log_command_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SyslogUnavailable, match="no `log` command"):
        query_unified_log(5)


def test_the_real_system_log_returns_a_record_logger_just_logged() -> None:
    """The query, run against the real unified log: `logger` (what mi-service and the launcher
    use) and `log show` with the production predicate. Elsewhere there is no unified log."""
    probe = (
        f"{stamp(datetime.now(UTC))} mi-service[q10c-selftest:{int(time.time())}-{os.getpid()}]: "
        f"exit 78: refused: unified log self-test {uuid.uuid4().hex}"
    )
    if sys.platform != "darwin":
        with pytest.raises(SyslogUnavailable):
            query_unified_log(5)
        return
    subprocess.run(["logger", "-t", "mi-service[q10c-selftest]", "--", probe], check=True)
    deadline = time.monotonic() + 90
    while probe not in query_unified_log(5):
        assert time.monotonic() < deadline, "the record never showed up in `log show`"
        time.sleep(2)


# --- recovering refusals --------------------------------------------------------------------


class Syslog:
    """A stand-in reader: serves ``messages``, remembers how far back it was asked to read."""

    def __init__(self, *messages: str, error: str | None = None) -> None:
        self.messages = [m.strip() for m in messages]
        self.error = error
        self.asked: list[int] = []

    def __call__(self, minutes: int) -> list[str]:
        self.asked.append(minutes)
        if self.error is not None:
            raise SyslogUnavailable(self.error)
        return list(self.messages)


def state(root: Path) -> dict:
    return json.loads((root / STATE_PATH).read_text())


def test_refusals_only_syslog_has_are_recovered_and_kept(tmp_path: Path) -> None:
    logs = tmp_path / "logs" / "services"
    logs.mkdir(parents=True)
    in_log = refusal(T0, inv="5-5")
    (logs / "workers.log").write_text(in_log)
    wanted = [
        refusal(T0 + timedelta(minutes=1), "backup", "refused: /Volumes/archive/mi does not exist"),
        refusal(T0 + timedelta(minutes=2)),
    ]
    syslog = Syslog(
        *wanted,
        wanted[0],  # the same record twice: kept once
        in_log,  # the service log has it already
        started(T0, "workers"),  # not a refusal
        refusal(T0, "unknown-agent"),  # not an MI service
        f"{stamp(T0)} mi-service[workers]: exit 78: refused: no invocation id",
        refusal(T0 - STALE_AFTER - timedelta(minutes=1)),  # too old to alert
        "an unrelated message",
    )
    now = T0 + timedelta(minutes=5)
    recovery = recover_refusals(tmp_path, logs, now, read=syslog)
    assert recovery.error is None
    assert list(recovery.records) == [w.strip() for w in wanted]
    assert syslog.asked == [STALE_MINUTES]  # the first run looks back as far as can alert
    assert state(tmp_path) == {"read_until": now.isoformat(), "records": list(recovery.records)}
    assert load_recovered(tmp_path) == recovery.records
    # the next run reads on from there (with an overlap) and keeps what it had
    later = now + timedelta(minutes=10)
    again = recover_refusals(tmp_path, logs, later, read=Syslog(*wanted))
    assert again.records == recovery.records
    assert state(tmp_path)["read_until"] == later.isoformat()
    next_syslog = Syslog()
    recover_refusals(tmp_path, logs, later + timedelta(minutes=10), read=next_syslog)
    assert next_syslog.asked == [int((timedelta(minutes=10) + OVERLAP).total_seconds() // 60)]


def test_recovered_refusals_expire_with_the_alert_horizon(tmp_path: Path) -> None:
    recover_refusals(tmp_path, None, T0, read=Syslog(refusal(T0)))
    assert len(load_recovered(tmp_path)) == 1
    much_later = T0 + STALE_AFTER + timedelta(minutes=1)
    syslog = Syslog()
    assert recover_refusals(tmp_path, None, much_later, read=syslog).records == ()
    assert syslog.asked == [STALE_MINUTES]  # never further back than that, however long ago


def test_only_the_newest_refusals_of_a_service_are_kept(tmp_path: Path) -> None:
    flood = [refusal(T0 + timedelta(seconds=s)) for s in range(MAX_PER_SERVICE + 5)]
    other = refusal(T0, "backup")
    recovery = recover_refusals(tmp_path, None, T0 + timedelta(hours=1), read=Syslog(other, *flood))
    assert len(recovery.records) == MAX_PER_SERVICE + 1
    assert recovery.records[0] == other.strip() and recovery.records[-1] == flood[-1].strip()


def test_an_unreadable_system_log_is_an_error_and_keeps_the_cursor(tmp_path: Path) -> None:
    recover_refusals(tmp_path, None, T0, read=Syslog(refusal(T0)))
    before = state(tmp_path)
    recovery = recover_refusals(
        tmp_path, None, T0 + timedelta(minutes=10), read=Syslog(error="`log show` exited with 64")
    )
    assert recovery.error == "cannot read the system log: `log show` exited with 64"
    assert recovery.records == tuple(before["records"])
    assert state(tmp_path) == before  # read again from there next time


def test_records_that_cannot_be_kept_are_still_returned(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    (root / "health").symlink_to(outside)
    record = refusal(T0)
    recovery = recover_refusals(root, None, T0, read=Syslog(record))
    assert recovery.records == (record.strip(),)
    assert recovery.error is not None and "cannot keep" in recovery.error
    assert not list(outside.iterdir())


# --- `mi health-watch` ------------------------------------------------------------------------


@pytest.fixture
def watch_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("MI_PG_DSN", "MI_HEALTH_ALERT_MAX_AGE_HOURS", "MI_HEALTH_WATCH_DEGRADED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setenv("MI_OWNER_ID", "owner")
    monkeypatch.setenv("MI_TELEGRAM_ALLOWED_CHAT_IDS", "[101]")
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    messages: list[str] = []
    monkeypatch.setattr(
        "mi.health.notify.deliver_messages",
        lambda batch, settings: messages.extend(batch) or 1,
    )
    return messages


def test_the_watcher_reports_refusals_it_recovered_from_syslog(
    watch_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC)
    gone = "refused: /Volumes/archive/mi does not exist (is /Volumes/archive mounted?)"
    records = [refusal(now - timedelta(minutes=m), "backup", gone) for m in (30, 20, 10)]
    monkeypatch.setattr("mi.health.syslog_recovery.read_records", lambda minutes: records)
    messages = sent(monkeypatch)
    result = CliRunner().invoke(app, ["health-watch"])
    assert result.exit_code == 0, result.output
    assert any(m.startswith("service backup: 3 consecutive") and gone in m for m in messages)
    assert len(load_recovered(watch_root)) == 3  # kept for the next runs and for `mi health`


def test_the_watcher_says_when_it_cannot_read_the_system_log(
    watch_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(minutes: int) -> list[str]:
        raise SyslogUnavailable("`log show` exited with status 64: log: Must be admin")

    monkeypatch.setattr("mi.health.syslog_recovery.read_records", unreadable)
    logs = watch_root / "logs" / "services"
    logs.mkdir(parents=True)
    now = datetime.now(UTC)
    (logs / "workers.log").write_text(
        "".join(refusal(now - timedelta(minutes=m)) for m in (3, 2, 1))
    )
    messages = sent(monkeypatch)
    result = CliRunner().invoke(app, ["health-watch"])
    assert result.exit_code == 0, result.output
    assert any("service workers" in m and REASON in m for m in messages)  # the rest still runs
    assert any(
        m.startswith("health-watch: cannot read the system log") and "Must be admin" in m
        for m in messages
    ), messages


def test_alerts_never_carry_a_credential_shaped_value(
    watch_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever free-form text reaches an alert (an exception, a reason) is masked first."""
    canary = "synthetic-" + "credential-canary"
    token = "123456789:" + "A" * 35

    def failing_engine(dsn: str, **_kw: object) -> object:
        raise RuntimeError(
            f"cannot connect to postgresql+psycopg://mi:{canary}@db.example/mi "
            f"(password={canary}) via https://api.telegram.org/bot{token}/getMe"
        )

    monkeypatch.setenv("MI_PG_DSN", "postgresql+psycopg://mi@/mi?host=/nowhere")
    get_settings.cache_clear()
    monkeypatch.setattr("mi.db.engine.make_engine", failing_engine)
    messages = sent(monkeypatch)
    result = CliRunner().invoke(app, ["health-watch"])
    assert result.exit_code == 0, result.output
    (db_alert,) = [m for m in messages if "cannot read the database" in m]
    assert canary not in result.output and token not in result.output
    assert all(canary not in m and token not in m for m in messages)
    assert "postgresql+psycopg://mi:***@db.example/mi" in db_alert and "password=***" in db_alert


def test_the_health_command_merges_the_kept_refusals_read_only(watch_root: Path) -> None:
    from mi.health.services import service_failures, service_log_dir

    now = datetime.now(UTC)
    records = [refusal(now - timedelta(minutes=m), "scheduler") for m in (3, 2, 1)]
    recover_refusals(watch_root, None, now, read=Syslog(*records))
    found = service_failures(service_log_dir(watch_root), recovered=load_recovered(watch_root))
    assert [(f.service, f.failures) for f in found] == [("scheduler", 3)]
