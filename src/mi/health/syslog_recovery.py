"""Refusals that only reached syslog, recovered for the health watch (Q10c).

``ops/bin/mi-service`` sends every refusal to syslog as its whole record (time, service,
invocation id, reason; see :mod:`mi.health.services`), and so does the LaunchAgent's launcher
when the checkout it would run is missing (:data:`mi.ops.render.LAUNCHER`). For some refusals
syslog is the only place there is: without the data volume nothing may be written under its mount
point (no service log, no Telegram token), an unsafe log path is not written through, and without
the checkout or the environment file nothing even knows where the log is.

``mi health-watch`` reads those records back from the macOS unified log (``log show``) on every
run, from where the previous run stopped (with :data:`OVERLAP`; the first run, or one after a
long outage, looks back :data:`~mi.health.services.STALE_AFTER`). It keeps the refusals that no
service log holds in ``health/recovered-refusals.json`` under the data root, for as long as they
can still alert, and the service check merges them with the logs by invocation id. So the first
watcher run that can run again (the data volume and the checkout are back) reports what was
refused meanwhile. A system log that cannot be read is reported, not ignored.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mi.health.services import (
    SERVICE_NAMES,
    STALE_AFTER,
    is_refusal,
    logged_events,
    parse_record,
)
from mi.llm.sandbox import SandboxError, read_private, write_private

# The records are logged by `logger` (ops/bin/mi-service, the launcher in the plists).
PREDICATE = 'process == "logger" AND eventMessage CONTAINS " mi-service["'
STATE_PATH = "health/recovered-refusals.json"
OVERLAP = timedelta(minutes=10)
QUERY_TIMEOUT_SECONDS = 600.0
MAX_PER_SERVICE = 1000

Reader = Callable[[int], list[str]]


class SyslogUnavailable(RuntimeError):
    """The system log could not be read."""


def query_unified_log(minutes: int, *, timeout: float = QUERY_TIMEOUT_SECONDS) -> list[str]:
    """The messages ``logger`` logged in the last ``minutes`` that carry an ``mi-service``
    record, oldest first (``log show --style ndjson``, the macOS unified log)."""
    command = ["log", "show", "--style", "ndjson", "--last", f"{minutes}m"]
    try:
        proc = subprocess.run(
            [*command, "--predicate", PREDICATE],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SyslogUnavailable("there is no `log` command (the macOS unified log)") from exc
    except subprocess.TimeoutExpired as exc:
        raise SyslogUnavailable(f"`log show` did not finish within {timeout:.0f} s") from exc
    except OSError as exc:
        raise SyslogUnavailable(f"`log show` could not run ({type(exc).__name__})") from exc
    if proc.returncode != 0:
        said = [line.strip() for line in (proc.stderr or "").splitlines() if line.strip()]
        detail = f": {said[-1][:200]}" if said else ""
        raise SyslogUnavailable(f"`log show` exited with status {proc.returncode}{detail}")
    messages: list[str] = []
    for line in proc.stdout.splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue  # not an event (a notice of `log` itself)
        message = item.get("eventMessage") if isinstance(item, dict) else None
        if isinstance(message, str):
            messages.append(message)
    return messages


def read_records(minutes: int) -> list[str]:
    """What the recovery reads syslog through (tests replace it)."""
    return query_unified_log(minutes)


@dataclass(frozen=True)
class Recovery:
    """The recovered refusal records (the lines themselves, oldest first) and, when the system
    log could not be read or the records not kept, why."""

    records: tuple[str, ...]
    error: str | None = None


def _load(root: Path) -> tuple[datetime | None, list[str]]:
    try:
        raw = read_private(root, STATE_PATH)
        data = json.loads(raw) if raw else {}
    except (OSError, SandboxError, ValueError):
        return None, []
    if not isinstance(data, dict):
        return None, []
    records = [line for line in data.get("records", []) if isinstance(line, str)]
    until = data.get("read_until")
    try:
        read_until = datetime.fromisoformat(until) if isinstance(until, str) else None
    except ValueError:
        read_until = None
    if read_until is not None and read_until.tzinfo is None:
        read_until = None
    return read_until, records


def load_recovered(root: Path) -> tuple[str, ...]:
    """The refusal records kept by earlier watcher runs (read-only: ``mi health``)."""
    return tuple(_load(root)[1])


def _key(line: str) -> tuple[str, str] | None:
    record = parse_record(line)
    if record is None or record.service is None or record.inv is None:
        return None
    return record.service, record.inv


def _newest_per_service(lines: list[str]) -> list[str]:
    count: dict[str, int] = {}
    kept: list[str] = []
    for line in reversed(lines):
        key = _key(line)
        if key is None or count.get(key[0], 0) >= MAX_PER_SERVICE:
            continue
        count[key[0]] = count.get(key[0], 0) + 1
        kept.append(line)
    return kept[::-1]


def recover_refusals(
    root: Path, log_dir: Path | None, now: datetime | None = None, *, read: Reader | None = None
) -> Recovery:
    """Read the refusal records syslog got since the last run and keep the ones that no service
    log in ``log_dir`` has (see the module doc). Never raises for an unreadable system log or an
    unwritable state file: the error comes back with the records known so far."""
    moment = now or datetime.now(UTC)
    horizon = moment - STALE_AFTER
    read_until, kept = _load(root)
    kept = [line for line in kept if (r := parse_record(line)) is not None and r.at >= horizon]
    since = horizon
    if read_until is not None and read_until <= moment:
        since = max(read_until - OVERLAP, horizon)
    minutes = max(1, math.ceil((moment - since).total_seconds() / 60))
    try:
        messages = (read or read_records)(minutes)
    except SyslogUnavailable as exc:
        return Recovery(tuple(kept), f"cannot read the system log: {exc}")
    known = {key for line in kept if (key := _key(line)) is not None}
    for service in SERVICE_NAMES:
        known.update((service, e.inv) for e in logged_events(log_dir, service) if e.inv)
    found: list[str] = []
    for message in messages:
        record = parse_record(message)
        if (
            record is None
            or record.service not in SERVICE_NAMES
            or record.inv is None
            or not is_refusal(record)
            or record.at < horizon
            or (record.service, record.inv) in known
        ):
            continue
        known.add((record.service, record.inv))
        found.append(record.line)
    records = _newest_per_service([*kept, *found])
    state = {"read_until": moment.isoformat(), "records": records}
    try:
        write_private(root, STATE_PATH, json.dumps(state) + "\n")
    except (OSError, SandboxError) as exc:
        reason = f"cannot keep the refusals recovered from the system log ({type(exc).__name__})"
        return Recovery(tuple(records), reason)
    return Recovery(tuple(records))
