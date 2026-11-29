"""LaunchAgent start failures, read from the service logs (Q10c; nothing here writes).

``ops/bin/mi-service`` writes one record per invocation to
``MI_DATA_ROOT/logs/services/<service>.log``. Every line carries the invocation's id
(``mi-service[<service>:<id>]``, the id is the start time and pid of the wrapper)::

    2026-11-22T03:15:09Z mi-service[workers:1763780109-4242]: starting workers
    2026-11-22T03:15:09Z mi-service[workers:1763780110-4250]: exit 78: refused: ...
    2026-11-22T03:15:10Z mi-service[workers:1763780109-4242]: exited with status 17

An invocation fails when it is refused (exit 78, EX_CONFIG) or when the wrapper or the service
it runs exits non-zero (``exited with status N``). It ends well with ``exited cleanly`` or
``stopped by a signal (status N)`` (a launchd stop). One that started and has not ended yet is
*pending*: still running, or killed outright before it could say so. Lines are grouped by
invocation id, so a refusal never pairs with another invocation's start, and a service that
exits after a successful start is still a failure.

A service that keeps failing (:data:`REPEAT_STARTS` consecutive failed invocations, or still
failing :data:`REPEAT_SECONDS` after the first of them) is reported with the reason from its last
failure, so a refusal such as a dangling cache link (incident 2026-11-20..22: 46 h of exit 78 that
nothing reported) reaches the owner the same night. An invocation that ended well ends the
streak, and so does one that has been running for :data:`STABLE_SECONDS`; a younger pending one
neither ends nor extends it, so a crash loop is still reported while launchd is restarting the
service (a KeepAlive agent is pending most of the time). Lines without an id (another writer, an
older wrapper) count as one invocation each.

A record is found at the start of a line, or at the end of one that the service left
unterminated (the wrapper starts its records on a new line, but another writer can still race
it). Refusals that never reached a service log (the data volume was missing, the log path was
unsafe) are recovered from syslog by :mod:`mi.health.syslog_recovery` and merged in by invocation
id.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPEAT_STARTS = 3
REPEAT_SECONDS = 30 * 60
# A start that has been running this long without failing is a successful one: it ends a streak.
# Shorter-lived starts of a crash loop (launchd restarts a KeepAlive agent every 60 s) do not.
STABLE_SECONDS = 30 * 60
# A failure streak whose last line is older than this belongs to a service that no longer runs
# (retired, renamed); it is history, not an alert.
STALE_AFTER = timedelta(hours=72)
TAIL_BYTES = 256 * 1024
SERVICE_NAMES = frozenset(
    {
        "postgres",
        "api",
        "mcp",
        "telegram",
        "workers",
        "scheduler",
        "backup",
        "session-probes",
        "annotation-panel",
        "collect-web",
        "collect-rss",
        "collect-telegram",
        "collect-imap",
        "collect-disclosures",
        "health-watch",
    }
)

_RECORD = (
    r"(?P<ts>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) mi-service"
    r"(?:\[(?P<svc>[\w-]+?)(?::(?P<inv>\d+-\d+))?\])?: (?P<rest>.*)"
)
_AT_START = re.compile(rf"^{_RECORD}$")
# The last record on a line, after output that was not terminated by a newline.
_AT_END = re.compile(rf"^.*{_RECORD}$")
_START = re.compile(r"^starting [\w-]+$")
_REFUSED = re.compile(r"^exit 78: (?P<reason>.*)$")
_EXITED = re.compile(r"^exited with status (?P<status>[1-9]\d*)$")
_ENDED = re.compile(r"^(?:exited cleanly|exited with status 0|stopped by a signal \(status \d+\))$")


@dataclass(frozen=True)
class Record:
    """One ``mi-service`` record: ``line`` is the record itself, without anything before it."""

    at: datetime
    service: str | None
    inv: str | None
    rest: str
    line: str


def parse_record(line: str) -> Record | None:
    """The record on ``line``, or ``None`` (no record, or one with an impossible time)."""
    match = _AT_START.match(line)
    if match is None and " mi-service" in line:
        match = _AT_END.match(line)
    if match is None:
        return None
    try:
        at = datetime.strptime(match["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except ValueError:
        return None
    return Record(at, match["svc"], match["inv"], match["rest"], line[match.start("ts") :])


def is_refusal(record: Record) -> bool:
    return _REFUSED.match(record.rest) is not None


@dataclass(frozen=True)
class ServiceEvent:
    """One invocation of a service: how it ended (or that it has not yet), when, and why."""

    at: datetime  # when its outcome was logged; for a pending one, when it started
    failed: bool
    reason: str = ""
    pending: bool = False  # started, and no outcome logged yet
    began: datetime | None = None  # its first record (``at`` when unknown)
    inv: str | None = None

    @property
    def start(self) -> datetime:
        return self.began or self.at


@dataclass(frozen=True)
class ServiceFailure:
    """A service whose latest starts all failed."""

    service: str
    failures: int  # consecutive failed invocations (within the part of the log that was read)
    first_at: datetime
    last_at: datetime
    reason: str  # why the latest start failed, as logged
    running_since: datetime | None = None  # the latest start that has not ended yet

    def age_seconds(self, now: datetime) -> float:
        return (now - self.first_at).total_seconds()

    def to_dict(self) -> dict[str, object]:
        return {
            "service": self.service,
            "failures": self.failures,
            "first_at": self.first_at.isoformat(),
            "last_at": self.last_at.isoformat(),
            "reason": self.reason,
            "running_since": self.running_since.isoformat() if self.running_since else None,
        }


def parse_events(text: str | Iterable[str]) -> list[ServiceEvent]:
    """The invocations in a service log (its text, or its lines), in the order they began."""
    events: list[ServiceEvent] = []
    by_id: dict[str, int] = {}  # invocation id -> index in ``events``
    lines = text.splitlines() if isinstance(text, str) else text
    for line in lines:
        record = parse_record(line)
        if record is None:
            continue
        rest = record.rest
        if _START.match(rest):
            failed, pending, reason = False, True, ""
        elif refused := _REFUSED.match(rest):
            failed, pending, reason = True, False, refused["reason"].strip()
        elif exited := _EXITED.match(rest):
            failed, pending, reason = True, False, f"exited with status {exited['status']}"
        elif _ENDED.match(rest):
            failed, pending, reason = False, False, ""
        else:
            continue
        inv = record.inv
        index = by_id.get(inv) if inv else None
        if index is None:
            if inv:
                by_id[inv] = len(events)
            events.append(ServiceEvent(record.at, failed, reason, pending, record.at, inv))
            continue
        known = events[index]
        if known.failed or pending:  # a failure is final; a repeated start changes nothing
            continue
        events[index] = ServiceEvent(record.at, failed, reason, False, known.began, inv)
    return events


def merge_events(
    logged: list[ServiceEvent], recovered: Iterable[ServiceEvent]
) -> list[ServiceEvent]:
    """``logged`` (a service log) plus the ``recovered`` invocations it does not have, in the
    order they began."""
    seen = {event.inv for event in logged if event.inv}
    extra = [event for event in recovered if event.inv and event.inv not in seen]
    if not extra:
        return logged
    return sorted([*logged, *extra], key=lambda event: event.start)


def failure_streak(
    service: str, events: list[ServiceEvent], now: datetime | None = None
) -> ServiceFailure | None:
    """The failed invocations at the end of ``events``, or ``None`` when the latest one ended
    well or has been running for :data:`STABLE_SECONDS` by ``now``. A pending invocation younger
    than that is skipped: it may be the next crash of a loop."""
    moment = now or datetime.now(UTC)
    stable = timedelta(seconds=STABLE_SECONDS)
    streak: list[ServiceEvent] = []
    running_since: datetime | None = None
    for event in reversed(events):
        if event.pending:
            if moment - event.start >= stable:
                break
            if running_since is None:
                running_since = event.start
            continue
        if not event.failed:
            break
        streak.append(event)
    if not streak:
        return None
    return ServiceFailure(
        service,
        failures=len(streak),
        first_at=streak[-1].at,
        last_at=streak[0].at,
        reason=streak[0].reason,
        running_since=running_since,
    )


def repeated(failure: ServiceFailure, now: datetime) -> bool:
    """Whether ``failure`` is a repeating one: enough consecutive failed starts, or still
    failing long after the first, and recent (:data:`STALE_AFTER`)."""
    if now - failure.last_at > STALE_AFTER:
        return False
    return failure.failures >= REPEAT_STARTS or failure.age_seconds(now) > REPEAT_SECONDS


def read_tail(path: Path, size: int = TAIL_BYTES) -> str | None:
    """The last ``size`` bytes of the regular file ``path`` (a symlink is never followed, a FIFO
    never waited on), or ``None`` when there is none to read."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None
        os.lseek(fd, max(0, info.st_size - size), os.SEEK_SET)
        return os.read(fd, size).decode("utf-8", errors="replace")
    except OSError:
        return None
    finally:
        os.close(fd)


def service_log_dir(root: Path) -> Path | None:
    """``root/logs/services``, unless it resolves outside ``root`` (mi-service refuses to write
    there then, so whatever it holds is not this host's record)."""
    log_dir = root / "logs" / "services"
    try:
        if not log_dir.resolve().is_relative_to(root.resolve()):
            return None
    except (OSError, RuntimeError):
        return None
    return log_dir


def logged_events(log_dir: Path | None, service: str) -> list[ServiceEvent]:
    if log_dir is None:
        return []
    text = read_tail(log_dir / f"{service}.log")
    return [] if text is None else parse_events(text)


def recovered_events(records: Iterable[str]) -> dict[str, list[ServiceEvent]]:
    """Recovered record lines (:mod:`mi.health.syslog_recovery`), parsed per service."""
    lines: dict[str, list[str]] = {}
    for line in records:
        record = parse_record(line)
        if record is not None and record.service in SERVICE_NAMES:
            lines.setdefault(record.service, []).append(line)
    return {service: parse_events(found) for service, found in lines.items()}


def service_failures(
    log_dir: Path | None, now: datetime | None = None, *, recovered: Iterable[str] = ()
) -> tuple[ServiceFailure, ...]:
    """Every service whose starts keep failing, sorted by service name: from its log in
    ``log_dir`` (``None``: no safe log directory) and the ``recovered`` records."""
    moment = now or datetime.now(UTC)
    extra = recovered_events(recovered)
    found: list[ServiceFailure] = []
    for service in sorted(SERVICE_NAMES):
        events = merge_events(logged_events(log_dir, service), extra.get(service, ()))
        failure = failure_streak(service, events, moment)
        if failure is not None and repeated(failure, moment):
            found.append(failure)
    return tuple(found)
