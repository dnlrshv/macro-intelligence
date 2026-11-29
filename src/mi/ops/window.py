"""One DST-aware host work window, shared by queues, collectors and batch entry points.

Calendar boundaries are civil times. Gaps advance to the first real minute; ambiguous
starts use the first occurrence and ambiguous ends the last. Runtime configuration is
exported by ops.render, so services never need to read a checkout config or secret file.
"""

from __future__ import annotations

import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time as monotonic_time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from functools import wraps
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_override = ContextVar("mi_window_override", default=False)
_active: ContextVar[_ExecutionBudget | None] = ContextVar("mi_window_active", default=None)


class WindowClosed(ValueError):
    """No new heavy job may start until the next host window."""


class WindowExpired(KeyboardInterrupt):
    """Checkpoint at the grace deadline, including cancellation of in-flight libpq I/O.

    Psycopg cancels active server queries for KeyboardInterrupt/SystemExit, so a bare
    BaseException would leave that query running after the worker had checkpointed.
    Ordinary collector Exception handlers still must not consume this control signal.
    """


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class NightWindow:
    start: str = "00:30"
    end: str = "07:00"
    timezone: str = "Europe/Zurich"
    grace_seconds: float = 600

    def __post_init__(self) -> None:
        for value in (self.start, self.end):
            if not isinstance(value, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
                raise ValueError("window start/end must be HH:MM")
        if self.start == self.end:
            raise ValueError("window start and end must differ")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
            raise ValueError("window timezone must name an IANA timezone") from exc
        if (
            isinstance(self.grace_seconds, bool)
            or not math.isfinite(self.grace_seconds)
            or self.grace_seconds < 0
        ):
            raise ValueError("window grace_seconds must be finite and nonnegative")

    @property
    def env(self) -> dict[str, str]:
        return {
            "MI_WINDOW_START": self.start,
            "MI_WINDOW_END": self.end,
            "MI_WINDOW_TIMEZONE": self.timezone,
            "MI_WINDOW_GRACE_SECONDS": str(self.grace_seconds),
        }

    def _boundary(self, day: date, value: str, *, end: bool = False) -> datetime:
        wall = datetime.combine(day, time.fromisoformat(value))
        zone = ZoneInfo(self.timezone)
        # Civil time can jump forward by a whole day (IANA Pacific/Apia).
        for _ in range(1441):
            valid = set()
            for fold in (0, 1):
                candidate = wall.replace(tzinfo=zone, fold=fold).astimezone(UTC)
                if candidate.astimezone(zone).replace(tzinfo=None) == wall:
                    valid.add(candidate)
            if valid:
                return max(valid) if end else min(valid)
            wall += timedelta(minutes=1)
        raise ValueError("cannot resolve window boundary")  # pragma: no cover

    def _intervals(self, moment: datetime) -> Iterator[tuple[datetime, datetime]]:
        if moment.tzinfo is None:
            raise ValueError("window clock must be timezone-aware")
        day = moment.astimezone(ZoneInfo(self.timezone)).date()
        for offset in range(-2, 4):
            first = day + timedelta(days=offset)
            last = first + timedelta(days=self.end < self.start)
            yield self._boundary(first, self.start), self._boundary(last, self.end, end=True)

    def contains(self, moment: datetime) -> bool:
        return any(start <= moment < end for start, end in self._intervals(moment))

    def end_at(self, moment: datetime) -> datetime:
        for start, end in self._intervals(moment):
            if start <= moment < end:
                return end
        raise WindowClosed(f"outside work window; next start {self.next_start(moment).isoformat()}")

    def last_completed(self, moment: datetime) -> tuple[datetime, datetime]:
        """The most recent window that has ended by ``moment``, as (start, end)."""
        return max((start, end) for start, end in self._intervals(moment) if end <= moment)

    def next_start(self, moment: datetime) -> datetime:
        return min(start for start, _ in self._intervals(moment) if start > moment)

    def status(self, moment: datetime) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "timezone": self.timezone,
            "grace_seconds": self.grace_seconds,
            "inside": self.contains(moment),
            "next_start": self.next_start(moment).isoformat(),
        }


def runtime_window() -> NightWindow:
    return NightWindow(
        start=os.environ.get("MI_WINDOW_START", "00:30"),
        end=os.environ.get("MI_WINDOW_END", "07:00"),
        timezone=os.environ.get("MI_WINDOW_TIMEZONE", "Europe/Zurich"),
        grace_seconds=float(os.environ.get("MI_WINDOW_GRACE_SECONDS", "600")),
    )


def override_active() -> bool:
    return _override.get()


def allowed(moment: datetime | None = None) -> bool:
    budget = _active.get()
    return _override.get() or (
        not (budget and budget.expired) and runtime_window().contains(moment or utc_now())
    )


def daytime_mode(kind: str) -> str:
    mode = os.environ.get(
        f"MI_COLLECT_DAYTIME_{kind.upper()}", "light" if kind in {"rss", "telegram"} else "off"
    )
    if mode not in {"light", "off"} or (mode == "light" and kind not in {"rss", "telegram"}):
        raise ValueError(f"invalid daytime mode for {kind}: {mode}")
    return mode


@contextmanager
def override_window() -> Iterator[None]:
    """Owner CLI only: scoped to this invocation, never a persistent environment switch."""
    token = _override.set(True)
    try:
        yield
    finally:
        _override.reset(token)


def require_worker_process() -> None:
    if not _override.get() and threading.current_thread() is not threading.main_thread():
        raise RuntimeError("window-controlled workers must run in a process main thread")


@contextmanager
def heavy_work(
    *, window: NightWindow | None = None, now: Callable[[], datetime] | None = None
) -> Iterator[None]:
    budget = _active.get()
    if budget and budget.expired and not _override.get():
        raise WindowExpired()
    if _override.get() or budget:
        yield
        return
    window = window or runtime_window()
    moment = (now or utc_now)()
    deadline = window.end_at(moment) + timedelta(seconds=window.grace_seconds)
    with execution_budget((deadline - moment).total_seconds()):
        yield


@dataclass
class _ExecutionBudget:
    deadline: float
    recovery_at: datetime
    watchdog_fd: int
    interval: float
    custody: socket.socket
    expired: bool = False


def execution_deadline() -> float | None:
    """Absolute monotonic lifecycle deadline for independently owned child startup.

    Pass the original deadline to the child owner before spawning: converting a
    remaining duration after startup would extend the hard deadline.
    """
    budget = _active.get()
    return budget.deadline if budget else None


def execution_custody_fd() -> int | None:
    """Borrow the pre-exec registration endpoint, distinct from the worker lifeline."""
    budget = _active.get()
    return budget.custody.fileno() if budget else None


def remaining_seconds() -> float | None:
    """Remaining lifecycle time, also used to cap database queries and queue leases."""
    budget = _active.get()
    return max(0.000001, budget.deadline - monotonic_time.monotonic()) if budget else None


def lease_recovery() -> tuple[float | None, datetime | None]:
    budget = _active.get()
    return (remaining_seconds(), budget.recovery_at) if budget else (None, None)


@contextmanager
def deadline_process_group(pgid: int) -> Iterator[None]:
    """Retain custody until group termination and leader reaping finish.

    Registration is idempotent: the bootstrap already obtained custody before
    exec. This later write also supports direct callers; it cannot release that
    earlier custody. Only successful cleanup below permits deregistration.
    """
    budget = _active.get()
    if budget:
        os.write(budget.watchdog_fd, f"+{pgid}\n".encode())
    try:
        yield
    except BaseException:
        # The watchdog retains ownership if cancellation interrupts child cleanup.
        raise
    else:
        if budget:
            os.write(budget.watchdog_fd, f"-{pgid}\n".encode())


@contextmanager
def checkpoint_work() -> Iterator[None]:
    """Use the reserved recovery time; the independent hard deadline remains armed."""
    budget = _active.get()
    if budget:
        budget.expired = True
        signal.setitimer(signal.ITIMER_REAL, 0)
    try:
        yield
    finally:
        if budget:
            signal.setitimer(signal.ITIMER_REAL, budget.interval, budget.interval)


@contextmanager
def execution_budget(seconds: float) -> Iterator[None]:
    """Bound the entire lifecycle, reserving time for unwind and durable checkpoints.

    Repeating soft interrupts break blocked cleanup too. A separate watchdog enforces
    the absolute deadline even during checkpoint I/O or uninterruptible native cleanup.
    Queue leases carry a durable recovery marker before work starts, so a hard stop
    is reclaimed as a fenced deferral at the next window, without spending retries.
    """
    if _override.get() or _active.get():
        yield
        return
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("heavy work requires the main thread for its bounded window deadline")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_timer[0]:
        raise RuntimeError("cannot replace an existing process deadline")
    seconds = max(0.000001, seconds)
    deadline = monotonic_time.monotonic() + seconds
    reserve = min(30.0, seconds / 2)
    reader, writer = os.pipe()
    custody_reader = custody_writer = None
    try:
        custody_reader, custody_writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        # A fresh interpreter avoids unsafe Python after fork in a multi-threaded
        # browser/provider host. Pass only lifecycle channels, never DB/client handles.
        watchdog = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-S",
                str(Path(__file__).with_name("_deadline_watchdog.py")),
                str(reader),
                str(os.getpid()),
                str(deadline),
                str(custody_reader.fileno()),
            ],
            pass_fds=(reader, custody_reader.fileno()),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except BaseException:
        os.close(reader)
        os.close(writer)
        if custody_reader is not None:
            custody_reader.close()
        if custody_writer is not None:
            custody_writer.close()
        raise
    os.close(reader)
    custody_reader.close()
    budget = _ExecutionBudget(
        deadline,
        runtime_window().next_start(utc_now()),
        writer,
        min(1.0, reserve / 3),
        custody_writer,
    )

    def expire(signum, frame):
        budget.expired = True
        raise WindowExpired()

    token = _active.set(budget)
    signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(
            signal.ITIMER_REAL,
            max(0.000001, deadline - reserve - monotonic_time.monotonic()),
            budget.interval,
        )
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        # Closing the pipe reaps any registered child groups as well. The watchdog
        # still owns the hard deadline until it observes this lifecycle's completion.
        os.close(writer)
        custody_writer.close()
        try:
            watchdog.wait(timeout=max(0.000001, deadline - monotonic_time.monotonic()))
        except subprocess.TimeoutExpired:
            # Even watchdog teardown belongs to the original absolute deadline.
            watchdog.kill()
            os.kill(os.getpid(), signal.SIGKILL)
        signal.signal(signal.SIGALRM, previous_handler)
        _active.reset(token)


def worker_lifecycle[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Start protection before leasing/preparation; retain it through final client close."""

    @wraps(fn)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        require_worker_process()
        moment = utc_now()
        window = runtime_window()
        seconds = (
            (window.end_at(moment) - moment).total_seconds() + window.grace_seconds
            if window.contains(moment)
            else 60.0
        )
        with execution_budget(seconds):
            return fn(*args, **kwargs)

    return wrapped


def heavy[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Enforce policy before any I/O, retaining the function's CLI signature."""

    @wraps(fn)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        with heavy_work():
            return fn(*args, **kwargs)

    return wrapped


def require_light_access(kind: str, source, *, mode: str | None = None, headers=None) -> None:
    """Validate effective access after owner feed overrides, before creating any client."""
    mode = (
        mode
        or source.config.get("access_mode")
        or ("telegram_mtproto" if kind == "telegram" else "public_http")
    )
    headers = headers if headers is not None else (source.config.get("request_headers") or {})
    premium = str(source.license_class) in {"premium", "private"}
    authenticated = any(
        str(key).lower() in {"authorization", "cookie", "proxy-authorization"} for key in headers
    )
    modes = {"public_http", "telegram_mtproto"} if kind == "telegram" else {"public_http"}
    if mode not in modes or premium or authenticated or source.config.get("backfill") is True:
        raise WindowClosed(
            "premium, authenticated, browser and backfill collection waits for the night window"
        )


@contextmanager
def collector_work(engine, source, kind: str) -> Iterator[None]:
    """Daytime exceptions are native, public feed/channel polling, once per source/hour.

    The atomic database slot is shared by direct CLI calls and all worker processes.
    Heavy work uses its normal bounded deadline; a manual override bypasses only time/pacing.
    """
    if allowed():
        with heavy_work():
            yield
        return
    if daytime_mode(kind) != "light":
        raise WindowClosed(
            f"{kind} deferred until {runtime_window().next_start(utc_now()).isoformat()}"
        )
    require_light_access(kind, source)
    from sqlalchemy import text

    from mi.db.engine import connection_for

    moment = utc_now()
    with connection_for(engine) as conn:
        reserved = conn.execute(
            text("""
            INSERT INTO collector_poll_slots (source_id, last_started_at) VALUES (:id, :at)
            ON CONFLICT (source_id) DO UPDATE SET last_started_at=EXCLUDED.last_started_at
            WHERE collector_poll_slots.last_started_at <= :at - interval '1 hour'
            RETURNING source_id
        """),
            {"id": source.id, "at": moment},
        ).scalar_one_or_none()
    if reserved is None:
        raise WindowClosed("light polling is limited to once per source per hour")
    # Daytime polling is bounded too: a runaway history crawl must not occupy the Mac all day.
    with execution_budget(60):
        yield


def collector(kind: str):
    def decorate(fn):
        @wraps(fn)
        def wrapped(self, *args, **kwargs):
            if getattr(self, "_backfill", False) and not allowed():
                raise WindowClosed("backfill collection waits for the night window")
            with collector_work(self.engine, self.source, kind):
                return fn(self, *args, **kwargs)

        return wrapped

    return decorate


def window_command(fn):
    """Render a deferred batch consistently without turning checkpoints into source failures."""

    @wraps(fn)
    def wrapped(*args, **kwargs):
        import typer

        try:
            return fn(*args, **kwargs)
        except (WindowClosed, WindowExpired):
            typer.echo(
                f"deferred to next window: {runtime_window().next_start(utc_now()).isoformat()}"
            )

    return wrapped
