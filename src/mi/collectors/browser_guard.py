"""Hard lifecycle bounds for the Chromium of every :class:`~mi.collectors.browser.BrowserClient`.

On 2026-11-18 prod's headed Chromium launches timed out under memory pressure and left about 51
Chromium processes behind (1.26 GB); macOS then logged the owner out. The mechanism: Playwright's
driver (a Node process, our child) launches Chromium *detached*, in its own process group. When
the driver is killed (our lifecycle watchdog uses SIGKILL), its exit handlers never run, so
nothing kills that group and Chromium is re-parented to launchd. These bounds close every gap:

* **Memory preflight.** No launch while the host's available memory is below a floor
  (``MI_BROWSER_MIN_FREE_MB``, default :data:`DEFAULT_MIN_FREE_MB`; ``0`` disables), checked
  before waiting for a slot and again right before spawning (a slot wait can be long).
* **One browser per process.** A second client in the same process cannot launch while another
  one's browser is alive (:class:`BrowserBusyError`).
* **Global cap.** At most ``MI_BROWSER_MAX_CONCURRENT`` (default 1) Chromium browsers run at once
  across every process sharing the data root: each launched browser holds an ``flock`` slot
  under ``<data_root>/browser-tmp/slots/`` (released by the kernel if its process dies). A busy
  cap is waited for up to ``MI_BROWSER_SLOT_WAIT_SECONDS``.
* **Whole-tree teardown.** :class:`BrowserProcesses` records the browser's tree: the driver's
  descendants, every process carrying this launch's marker switch in its argv
  (:func:`new_launch_marker`; Chromium ignores unknown switches), the members of each process
  group found and, again, all of their descendants (a helper Chromium starts in a group of its own
  under a re-parented Chromium included). It SIGKILLs each group and then the driver: after a
  launch timeout or failure, after any timed-out browser call, on every close where a graceful
  close left something running, when a client is dropped unclosed, on SIGTERM and at interpreter
  exit. The tree cannot grow while it is enumerated: the driver (the only process that launches
  a Chromium) is stopped first (SIGSTOP), so a launch in flight (even the SIGTERM handler
  interrupting one) leaves its Chromium a child of the stopped driver; each process found is
  stopped too, until a fresh table shows nothing new, and only then is everything killed. The
  marker finds Chromium even when the driver died between spawning it and answering ``launch``
  (its group is then re-parented to launchd and no ancestry scan from the driver reaches it).
  The process table, argv included, is read from the kernel (:func:`kernel_process_table`:
  libproc and ``sysctl`` on macOS, ``/proc`` on Linux; no ``ps``, no fork), ``ps`` being only its
  fallback on macOS, so no cleanup (the SIGTERM handler's included) depends on ``ps`` being able
  to fork or answer under memory pressure, nor on the driver still being alive. A listing counts
  only for what it could read: the kernel can fail to copy a live process's argv
  (``ENOMEM``/``EIO`` under the same memory pressure; Linux then shows the part it copied, which
  can end on an argument boundary), so a process whose argv was not read whole (on Linux: as the
  argv area its ``stat`` shows, :func:`_linux_command`), or read blanked (Chromium blanks it on
  Linux while it rewrites its title at startup, :func:`_blanked`), is listed with no command
  (asked again first, in case it was exiting, mid-exec or mid-rewrite), never as one without the
  marker; while one runs outside the recorded tree, a marked tree is not confirmed gone (custody
  stays, below), and nothing unidentified is signalled. A live process that cannot be read at
  all leaves no readable table (``ps`` would silently leave it out too). Should no table be
  readable at all, the stopped driver's own children are still asked of the kernel directly
  (:func:`child_processes`) and their groups killed: Chromium is the driver's child until the
  driver dies, so a launch in flight, whose group no table has shown yet, still leaves no
  Chromium (e.g. when SIGTERM interrupts it). Chromium's helpers share its group; only
  its crash handler starts in a group of its own, re-parented to launchd at once (no ancestry
  scan ever reaches it), and it exits by itself once no Chromium process is left. With a
  deadline watchdog active (:func:`mi.ops.window.execution_budget`) the groups are also
  registered with it, so they are killed even if this process is SIGKILLed. The SIGTERM handler is
  chained once, at import (on the main thread, so a first browser on a worker thread is covered),
  takes only reentrant locks, so it cannot deadlock on a critical section the main thread was in,
  and waits (bounded) until the trees are confirmed gone before the default exit.
* **Custody until confirmed gone.** A close that cannot confirm the tree is gone (survivors after
  SIGKILL, an unreadable process table, or a process whose argv could not be read whole that may
  carry the launch marker) keeps everything that counts it: the global slot stays
  held, the tree stays registered for SIGTERM/exit and with the watchdog, and this process
  launches no other browser (:class:`BrowserBusyError`) until a later check (every new launch
  attempt, :func:`reap_quarantined`) confirms it gone. A client dropped without ``close()`` hands
  its tree and slot over the same way (:func:`abandon`). A failed launch is retried only once
  the failed attempt's processes are confirmed gone.
* **Custody beyond the process.** Process exit frees the ``flock``, but a browser can outlive
  its process: a SIGKILL outside a deadline watchdog's custody (no handler runs), or SIGTERM or
  exit while no process table can be read at all (neither the kernel's nor ``ps``'s) and the
  driver is already gone (its Chromium re-parented to launchd, so only the marker leads to it;
  the handler still exits, after its bounded wait). Before each launch the slot gets a record of the
  launch marker (``slot-N.tree``, removed only when the slot is released, i.e. once the browser
  is confirmed gone). Whoever takes that slot next first kills whatever still carries the marker
  (its descendants and their groups included) and uses the slot only once that is confirmed
  gone (never while a process whose argv cannot be read whole may carry it): until then the
  left-behind browser still counts against the cap.

Process discovery and signalling are injectable (``table``/``children``/``kill``/``killpg``) so
tests can use a fake launcher with real stand-in processes; an injected ``table`` is the whole
table (one that raises stands for no readable table at all, a ``None`` command for an argv that
could not be read whole).
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import errno
import fcntl
import json
import logging
import mmap
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from mi.collectors.safepaths import (
    UnsafePathError,
    check_not_escaping,
    open_dir_nofollow,
    private_dir,
)

log = logging.getLogger(__name__)

# Every browser's scratch lives in one directory directly under the data root,
# ``<data_root>/browser-tmp``: the per-run directories (the Playwright driver's and Chromium's
# temporary directory: Chromium's profile, Playwright's artifacts, Chromium's singleton socket),
# downloads, the global slots and the launch breaker's state. It is not below ``TMPDIR`` and is no
# cache directory, so no service's cache-link scan reads it; only the services that can launch a
# browser check it, as a root of its own (``mi_contained_browser_tmp``, ops/lib/volume-guard.sh).
BROWSER_ROOT_DIRNAME = "browser-tmp"
SLOTS_DIRNAME = "slots"

ENV_MAX_CONCURRENT = "MI_BROWSER_MAX_CONCURRENT"
ENV_MIN_FREE_MB = "MI_BROWSER_MIN_FREE_MB"
ENV_SLOT_WAIT_SECONDS = "MI_BROWSER_SLOT_WAIT_SECONDS"
ENV_START_FAILURES = "MI_BROWSER_START_FAILURES"
ENV_START_COOLDOWN_SECONDS = "MI_BROWSER_START_COOLDOWN_SECONDS"
DEFAULT_MAX_CONCURRENT = 1
DEFAULT_MIN_FREE_MB = 1024
DEFAULT_SLOT_WAIT_SECONDS = 120.0
# Launch circuit breaker (see LaunchBreaker): consecutive failed starts before launching stops,
# and for how long.
DEFAULT_START_FAILURES = 3
DEFAULT_START_COOLDOWN_SECONDS = 600.0
# The breaker's state file and its lock, in <data_root>/browser-tmp; how long the one probe attempt
# after a cooldown holds the right to launch (a prober that dies cannot block the rest longer);
# how long a failed start counts as "in a row" with the next one.
BREAKER_STATE_NAME = "launch-breaker.json"
BREAKER_LOCK_NAME = "launch-breaker.lock"
MAX_BREAKER_STATE_BYTES = 4096
PROBE_LEASE_SECONDS = 120.0
FAILURE_MEMORY_SECONDS = 3600.0
# How long SIGTERM lets the Playwright driver close its Chromium and exit by itself before the
# tree is killed (BrowserProcesses.terminate).
TERM_GRACE_SECONDS = 3.0
SLOT_POLL_SECONDS = 0.5
KILL_WAIT_SECONDS = 5.0
PS_TIMEOUT_SECONDS = 10.0
QUARANTINE_REAP_SECONDS = 1.0
# Table passes while freezing a tree (each finds and stops what the previous one missed).
FREEZE_PASSES = 8
MARKER_SWITCH = "--mi-browser-tag"
_MARKER_RE = re.compile(re.escape(MARKER_SWITCH) + r"=\d+-[0-9a-f]{24}")
# slot-N.tree next to slot-N.lock: the launch marker of the browser that slot is held for.
TREE_RECORD_SUFFIX = ".tree"
MAX_TREE_RECORD_BYTES = 4096
# A listed process whose argv (or, on Linux, status) could not be read whole is asked again this
# many times, this far apart, within the same listing: one that was exiting or mid-exec resolves.
UNREAD_RETRIES = 3
UNREAD_RETRY_SECONDS = 0.01

# pid, ppid, pgid, command (argv joined by spaces; None: it could not be read whole, see
# process_table)
ProcessRow = tuple[int, int, int, str | None]


def new_launch_marker() -> str:
    """A unique Chromium switch for one launch, e.g. ``--mi-browser-tag=4242-9f...``."""
    return f"{MARKER_SWITCH}={os.getpid()}-{secrets.token_hex(12)}"


class BrowserUnavailableError(RuntimeError):
    """Playwright or its Chromium is missing or failed to launch. Not a per-page failure."""


class BrowserMemoryPressureError(BrowserUnavailableError):
    """The host has less available memory than the configured floor; nothing was launched."""


class BrowserBusyError(BrowserUnavailableError):
    """The per-process browser or every global browser slot is taken; nothing was launched."""


class BrowserLaunchSuspendedError(BrowserUnavailableError):
    """Launching is suspended after repeated failed starts (:class:`LaunchBreaker`); nothing was
    spawned and no scratch directory was made."""


class BrowserRunDeadlineError(BrowserUnavailableError):
    """The caller's run deadline (``BrowserSettings.run_deadline``) was reached before or during
    a fetch: the fetch was not started, or was abandoned and returns nothing. Names the phase
    (pacing, slot wait, launch, page, navigation, ...), never a URL or a secret."""


@dataclass(frozen=True)
class BrowserLimits:
    max_concurrent: int = DEFAULT_MAX_CONCURRENT
    min_free_mb: int = DEFAULT_MIN_FREE_MB
    slot_wait_seconds: float = DEFAULT_SLOT_WAIT_SECONDS
    start_failures: int = DEFAULT_START_FAILURES
    start_cooldown_seconds: float = DEFAULT_START_COOLDOWN_SECONDS

    def __post_init__(self) -> None:
        if self.max_concurrent < 1:
            raise ValueError(f"{ENV_MAX_CONCURRENT} must be at least 1")
        if self.min_free_mb < 0:
            raise ValueError(f"{ENV_MIN_FREE_MB} must be >= 0")
        if self.slot_wait_seconds < 0:
            raise ValueError(f"{ENV_SLOT_WAIT_SECONDS} must be >= 0")
        if self.start_failures < 0:
            raise ValueError(f"{ENV_START_FAILURES} must be >= 0")
        if self.start_cooldown_seconds < 0:
            raise ValueError(f"{ENV_START_COOLDOWN_SECONDS} must be >= 0")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> BrowserLimits:
        environ = os.environ if env is None else env

        def value(name: str, default: Any, kind: Callable[[str], Any]) -> Any:
            raw = environ.get(name, "").strip()
            if not raw:
                return default
            try:
                return kind(raw)
            except ValueError as exc:
                raise BrowserUnavailableError(f"{name} is not a valid number: {raw!r}") from exc

        try:
            return cls(
                max_concurrent=value(ENV_MAX_CONCURRENT, DEFAULT_MAX_CONCURRENT, int),
                min_free_mb=value(ENV_MIN_FREE_MB, DEFAULT_MIN_FREE_MB, int),
                slot_wait_seconds=value(ENV_SLOT_WAIT_SECONDS, DEFAULT_SLOT_WAIT_SECONDS, float),
                start_failures=value(ENV_START_FAILURES, DEFAULT_START_FAILURES, int),
                start_cooldown_seconds=value(
                    ENV_START_COOLDOWN_SECONDS, DEFAULT_START_COOLDOWN_SECONDS, float
                ),
            )
        except ValueError as exc:
            raise BrowserUnavailableError(str(exc)) from exc


# -- launch circuit breaker ----------------------------------------------------------------


@dataclass
class _BreakerState:
    """What the breaker remembers for one data root (the JSON file's content)."""

    failures: int = 0  # consecutive failed starts
    last_failure: float = 0.0  # wall clock of the latest one
    until: float = 0.0  # no launch before this (cooldown, or a probe's lease)
    probe: str = ""  # who holds the probe lease that ``until`` is (empty: a cooldown)


def _stricter(a: _BreakerState, b: _BreakerState) -> _BreakerState:
    """Of two states for one data root, what suspends launching at least as long as either: the
    longer run of failures, the later failure, and the later cooldown or lease (with its
    holder)."""
    later = a if a.until >= b.until else b
    return _BreakerState(
        failures=max(a.failures, b.failures),
        last_failure=max(a.last_failure, b.last_failure),
        until=later.until,
        probe=later.probe,
    )


class LaunchBreaker:
    """Stops a failing launch from being retried by every visit, in every process.

    On the night of 2026-11-23 a collector whose Playwright driver kept dying at start
    (``Connection.init: Connection closed while reading from the driver``) made 27 launch
    attempts in a row, one per visit, each making a driver, a profile and a scratch directory:
    about fifty directories, and (before the containment fix) every service refused to start
    beside them. The generic worker (``collect work``) drains the jobs that are due and exits;
    launchd starts a fresh interpreter 60 s later, so a count kept in memory restarted with every
    worker (27 queued visits made 27 driver starts over nine workers). The state is therefore a
    small file in the data root, ``browser-tmp/launch-breaker.json``, read and written under an
    ``flock`` so that every process sharing the data root (collect-web, workers, premium RSS,
    session probes, concurrent runs) shares one count.

    ``MI_BROWSER_START_FAILURES`` (default 3; ``0`` disables) consecutive failed starts, from any
    process, suspend launching for ``MI_BROWSER_START_COOLDOWN_SECONDS`` (default 600): each
    launch attempt in that time ends at once with :class:`BrowserLaunchSuspendedError`, before any
    slot, driver, profile or scratch directory is made. After the cooldown exactly one process
    gets to make one probe attempt (it holds a lease of :data:`PROBE_LEASE_SECONDS`, so a prober
    that dies does not block the rest for ever; the others stay suspended meanwhile); its failure
    suspends launching again at once, its success closes the breaker. A start that fails for a
    reason that is not the browser's (a deadline, a busy slot, memory pressure, an unsafe path)
    does not count, and a failure count older than :data:`FAILURE_MEMORY_SECONDS` is forgotten.

    The state is read and written through one directory descriptor (:meth:`_locked`), so
    replacing ``browser-tmp`` or anything above it cannot redirect it. A file that cannot be read
    or written (unsafe path, full or read-only volume, a state that cannot be replaced) is not a
    reason to stop collecting: the breaker then works from this process's own count, which the
    file cannot lower until a write reaches it again, and says so in the log.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._memory: dict[str, _BreakerState] = {}  # this process's own state, per data root
        self._unsaved: set[str] = set()  # data roots whose file is behind ``_memory``
        self._warned: set[str] = set()

    # -- the state file --------------------------------------------------------------------

    @contextlib.contextmanager
    def _locked(self, key: str, *, create: bool) -> Iterator[int | None]:
        """The breaker's directory, ``<data_root>/browser-tmp``, as a descriptor, with the lock
        file in it ``flock``-ed (``None``: no file can be used). The directory is opened from ``/``
        one component at a time without following a symlink (:func:`open_dir_nofollow`, as the
        run directories' parent is held), and the lock, the state, its staging file and the
        rename that replaces the state all go through that one descriptor: no name is looked up
        from the root again, so replacing the directory or any component above it (by a symlink,
        or by another directory) cannot send a read or a write anywhere else, nor part the state
        from the lock that guards it. With ``create`` the directory and the lock file are made;
        without it nothing is written for a data root that has no browser state yet."""
        dir_fd: int | None = None
        lock_fd: int | None = None
        try:
            directory = check_not_escaping(Path(key), BROWSER_ROOT_DIRNAME)
            dir_fd = open_dir_nofollow(directory, create=create)
            flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if create else 0)
            lock_fd = os.open(BREAKER_LOCK_NAME, flags, 0o600, dir_fd=dir_fd)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        except (OSError, UnsafePathError) as exc:
            for fd in (lock_fd, dir_fd):
                if fd is not None:
                    os.close(fd)
            lock_fd = dir_fd = None
            if create and key not in self._warned:
                self._warned.add(key)
                log.warning(
                    "launch breaker: cannot use its state file (%s); counting in this process only",
                    type(exc).__name__,
                )
        try:
            yield dir_fd
        finally:
            if lock_fd is not None:
                os.close(lock_fd)  # closing releases the flock
            if dir_fd is not None:
                os.close(dir_fd)

    @staticmethod
    def _read(dir_fd: int) -> _BreakerState | None:
        """The state the file holds (a fresh one when there is none yet, or it is damaged: the
        next write repairs it); ``None`` when it cannot be read."""
        try:
            handle = os.open(BREAKER_STATE_NAME, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
        except FileNotFoundError:
            return _BreakerState()
        except OSError:
            return None
        try:
            raw = os.read(handle, MAX_BREAKER_STATE_BYTES)
        except OSError:
            return None
        finally:
            os.close(handle)
        try:
            data = json.loads(raw)
            return _BreakerState(
                failures=max(0, int(data["failures"])),
                last_failure=float(data["last_failure"]),
                until=float(data["until"]),
                probe=str(data.get("probe", "")),
            )
        except (ValueError, KeyError, TypeError):
            return _BreakerState()

    def _load(self, key: str, dir_fd: int | None) -> _BreakerState:
        """The state to act on. Normally the file's. This process's own when the file cannot be
        used, and when its last state never reached the file (a write failed, or no file was
        usable then): the file is behind it, so it may not lower its count; then the stricter of
        the two counts (what another process wrote meanwhile counts too)."""
        memory = self._memory.get(key)
        disk = None if dir_fd is None else self._read(dir_fd)
        if disk is None:
            return replace(memory) if memory is not None else _BreakerState()
        if memory is not None and key in self._unsaved:
            return _stricter(disk, memory)
        return disk

    def _save(self, key: str, dir_fd: int | None, state: _BreakerState) -> None:
        """Keep ``state`` as this process's own, and write it to the file through ``dir_fd``: a
        staging file of this write's own, then a rename over the state. A write that fails (full
        or failing volume, a file that cannot be replaced) is logged, and until one succeeds
        :meth:`_load` does not let the file lower this state: the process keeps counting its own
        failed starts, so they stay bounded even while nothing can be stored."""
        self._memory[key] = replace(state)
        if dir_fd is None:
            self._unsaved.add(key)
            return
        body = json.dumps(
            {
                "failures": state.failures,
                "last_failure": state.last_failure,
                "until": state.until,
                "probe": state.probe,
            }
        ).encode()
        staging = f"{BREAKER_STATE_NAME}.{os.getpid()}-{secrets.token_hex(4)}.new"
        try:
            self._write(dir_fd, staging, body)
            os.replace(staging, BREAKER_STATE_NAME, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except OSError as exc:
            with contextlib.suppress(OSError):
                os.unlink(staging, dir_fd=dir_fd)
            self._unsaved.add(key)
            log.warning(
                "launch breaker: cannot write its state (%s); this process keeps its own count",
                type(exc).__name__,
            )
            return
        self._unsaved.discard(key)

    @staticmethod
    def _write(dir_fd: int, name: str, body: bytes) -> None:
        """Create ``name`` (new, never through a link) in ``dir_fd`` and write ``body`` to it."""
        handle = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd
        )
        try:
            if os.write(handle, body) != len(body):
                raise OSError(errno.EIO, "short write")
        finally:
            os.close(handle)

    # -- the breaker -----------------------------------------------------------------------

    def check(self, key: str, limits: BrowserLimits, now: float, holding: str = "") -> str:
        """Raise :class:`BrowserLaunchSuspendedError` while launching is suspended. Returns the
        probe lease this attempt holds (``""`` when it is an ordinary attempt); give it to
        :meth:`settle` when the attempt ends without :meth:`failed` or :meth:`succeeded`.

        Asked again after waiting for a slot (the state may have changed meanwhile, e.g. the
        launches ahead in the queue failed), pass the lease the first call returned as
        ``holding``: it is still this attempt's."""
        if limits.start_failures == 0:
            return ""
        # One locked section: of the processes that find the cooldown over, one takes the lease.
        # (Failures were recorded in the file, so its directory exists whenever there is a state
        # to act on; a data root without browser state has no failures.)
        with self._lock, self._locked(key, create=False) as fd:
            state = self._load(key, fd)
            if state.failures < limits.start_failures:
                return ""
            if holding and state.probe == holding:
                return holding
            ceiling = max(limits.start_cooldown_seconds, PROBE_LEASE_SECONDS)
            if state.until - now > ceiling:
                # further ahead than a cooldown can be: the clock was set back since. Count the
                # cooldown from now (once: the file keeps it) instead of waiting out the difference.
                state.until = now + ceiling
                self._save(key, fd, state)
            if now < state.until:
                self._refuse(state, limits, state.until - now)
            lease = min(PROBE_LEASE_SECONDS, limits.start_cooldown_seconds)
            if lease <= 0:  # no cooldown configured: nothing to be exclusive about
                return ""
            probe = secrets.token_hex(6)
            state.until, state.probe = now + lease, probe
            self._save(key, fd, state)
            return probe

    @staticmethod
    def _refuse(state: _BreakerState, limits: BrowserLimits, left: float) -> None:
        if state.probe:
            raise BrowserLaunchSuspendedError(
                f"browser launching is suspended: another process is making the one launch "
                f"attempt that follows {state.failures} failed starts in a row "
                f"({ENV_START_FAILURES}={limits.start_failures}, "
                f"{ENV_START_COOLDOWN_SECONDS}={limits.start_cooldown_seconds:g}); "
                f"its lease ends in {left:.0f} s; nothing was launched"
            )
        raise BrowserLaunchSuspendedError(
            f"browser launching is suspended for {left:.0f} s more after {state.failures} "
            f"failed starts in a row ({ENV_START_FAILURES}={limits.start_failures}, "
            f"{ENV_START_COOLDOWN_SECONDS}={limits.start_cooldown_seconds:g}); "
            "nothing was launched"
        )

    def failed(self, key: str, limits: BrowserLimits, now: float) -> None:
        if limits.start_failures == 0:
            return
        with self._lock, self._locked(key, create=True) as fd:
            state = self._load(key, fd)
            forgotten = max(FAILURE_MEMORY_SECONDS, limits.start_cooldown_seconds)
            if state.failures < limits.start_failures and now - state.last_failure > forgotten:
                state = _BreakerState()  # an old failure is not "in a row" with this one
                # (an open breaker is never forgotten: its probe failing suspends it again)
            state.failures += 1
            state.last_failure, state.probe = now, ""
            state.until = 0.0
            if state.failures >= limits.start_failures:
                state.until = now + limits.start_cooldown_seconds
                log.error(
                    "browser start failed %d times in a row: launching is suspended for %g s",
                    state.failures,
                    limits.start_cooldown_seconds,
                )
            self._save(key, fd, state)

    def succeeded(self, key: str) -> None:
        with self._lock, self._locked(key, create=False) as fd:
            if fd is None:
                self._memory.pop(key, None)
                self._unsaved.discard(key)
                return
            state = self._load(key, fd)
            if state.failures or state.until or state.probe:
                # (should this write fail, the file still counts for everyone: conservative)
                self._save(key, fd, _BreakerState())
            else:
                self._memory.pop(key, None)
                self._unsaved.discard(key)

    def settle(self, key: str, probe: str) -> None:
        """A probe attempt ended without telling anything about the browser (a deadline, a busy
        slot): give its lease back so that the next attempt can probe."""
        if not probe:
            return
        with self._lock, self._locked(key, create=False) as fd:
            state = self._load(key, fd)
            if state.probe == probe:
                state.until, state.probe = 0.0, ""
                self._save(key, fd, state)


launch_breaker = LaunchBreaker()


# -- memory preflight ------------------------------------------------------------------------

_VM_PAGE_SIZE_RE = re.compile(r"page size of (\d+) bytes")
_VM_LINE_RE = re.compile(r"^Pages (free|inactive|speculative):\s+(\d+)\.?\s*$", re.MULTILINE)


def parse_vm_stat(text: str) -> int | None:
    """Available bytes from ``vm_stat`` output: free + inactive + speculative pages (what can be
    handed out without compressing or swapping)."""
    size = _VM_PAGE_SIZE_RE.search(text)
    pages = dict(_VM_LINE_RE.findall(text))
    if size is None or "free" not in pages:
        return None
    return int(size.group(1)) * sum(int(v) for v in pages.values())


def _darwin_available_bytes() -> int | None:
    try:
        out = subprocess.run(
            ["/usr/bin/vm_stat"], capture_output=True, text=True, check=True, timeout=10
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_vm_stat(out)


def _linux_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def available_memory_bytes() -> int | None:
    """The host's available memory, or ``None`` when it cannot be measured here."""
    if sys.platform == "darwin":
        return _darwin_available_bytes()
    if sys.platform.startswith("linux"):
        return _linux_available_bytes()
    return None


def check_memory(limits: BrowserLimits, read: Callable[[], int | None] | None = None) -> int | None:
    """Raise :class:`BrowserMemoryPressureError` below the floor; returns the MB measured.

    An unmeasurable host is not refused (logged): the floor guards a known shortage only."""
    if limits.min_free_mb <= 0:
        return None
    available = (read or available_memory_bytes)()
    if available is None:
        log.warning("cannot measure available memory; launching Chromium without the preflight")
        return None
    available_mb = available // (1024 * 1024)
    if available_mb < limits.min_free_mb:
        raise BrowserMemoryPressureError(
            f"refusing to launch Chromium under memory pressure: {available_mb} MB available "
            f"< floor {limits.min_free_mb} MB ({ENV_MIN_FREE_MB})"
        )
    return available_mb


# -- one browser per process -----------------------------------------------------------------

# Reentrant: a dropped client's finalizer (abandon) can run on a thread already holding it.
_process_lock = threading.RLock()
_process_owner: weakref.ref[Any] | None = None


# Browsers whose processes could not be confirmed gone, with the slot each still holds (none for
# a browser that never took one: the native e-disclosure fetcher's).
_quarantined: list[tuple[BrowserProcesses, BrowserSlot | None]] = []


def quarantine(processes: BrowserProcesses, slot: BrowserSlot | None = None) -> None:
    """Keep custody of a browser tree that could not be confirmed gone (see the module doc): it
    stays registered for SIGTERM and exit, is killed and checked again before every launch of
    this process (:func:`reap_quarantined`), and its cleanups (the run directory's removal) run
    once it is confirmed gone; ``slot``, if any, stays held until then."""
    with _process_lock:
        _quarantined.append((processes, slot))
    log.error(
        "browser processes could not be confirmed gone; keeping custody of them%s and "
        "refusing further launches in this process until they are",
        " and their browser slot" if slot is not None else "",
    )


def abandon(processes: BrowserProcesses | None, slot: BrowserSlot) -> None:
    """A client was dropped without ``close()`` (its finalizer): kill its tree and free its slot
    only once the tree is confirmed gone, keeping custody (quarantine) until then. Never raises.

    No Playwright call is made (the client's objects belong to whichever thread made them)."""
    if processes is None or not processes.tracked:
        if processes is not None:
            processes.finish()  # nothing to kill: run its cleanups (the scratch directory)
        slot.release()
        return
    log.warning("a browser client was dropped without close(); killing its browser processes")
    with _process_lock:
        _quarantined.append((processes, slot.transfer()))
    with contextlib.suppress(Exception):
        processes.kill()
        reap_quarantined()


def reap_quarantined(*, wait_seconds: float = QUARANTINE_REAP_SECONDS) -> bool:
    """Kill and re-check every quarantined tree; release those now gone. ``True``: none left."""
    with _process_lock:
        held = list(_quarantined)
    for entry in held:
        processes, slot = entry
        if processes.ensure_gone(wait_seconds=wait_seconds):
            processes.finish()
            if slot is not None:
                slot.release()
            with _process_lock, contextlib.suppress(ValueError):
                _quarantined.remove(entry)
    with _process_lock:
        return not _quarantined


def claim_process_browser(owner: object) -> None:
    """Reserve this process's single browser for ``owner`` (idempotent for the same owner)."""
    global _process_owner
    if not reap_quarantined():
        raise BrowserBusyError(
            "an earlier Chromium of this process could not be confirmed gone after SIGKILL; "
            "no other browser is launched until it is (its browser slot stays held)"
        )
    with _process_lock:
        current = _process_owner() if _process_owner is not None else None
        if current is not None and current is not owner:
            raise BrowserBusyError(
                "another Chromium is already running in this process (one browser per process)"
            )
        _process_owner = weakref.ref(owner)


def process_browser_owner() -> Any:
    """The client currently holding this process's browser, or ``None``."""
    with _process_lock:
        return _process_owner() if _process_owner is not None else None


def release_process_browser(owner: object) -> None:
    global _process_owner
    with _process_lock:
        current = _process_owner() if _process_owner is not None else None
        if current is None or current is owner:
            _process_owner = None


# -- global cap across processes ---------------------------------------------------------------


class BrowserSlot:
    """One of ``limits.max_concurrent`` ``flock`` slots under the data root.

    The kernel drops a lock when its process ends, but a browser can outlive its process: a
    teardown that could not be confirmed (SIGTERM or exit with no readable process table at all,
    a quarantined tree) or a SIGKILL. So the slot also carries a write-ahead record of the browser
    it is held for (:meth:`record_tree`: the launch marker, written before anything is spawned,
    removed only by :meth:`release`, i.e. once that browser is confirmed gone). Whoever takes the
    slot next finds a record left by a process that ended without releasing it, kills whatever
    still carries that marker (with its descendants and their groups) and uses the slot only once
    that is confirmed gone; until then the slot stays taken (it still counts against the cap)."""

    def __init__(
        self,
        data_root: Path,
        limits: BrowserLimits,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        processes: Callable[..., BrowserProcesses] | None = None,
    ) -> None:
        self._data_root = data_root
        self._limits = limits
        self._sleep = sleep
        self._monotonic = monotonic
        self._processes = processes  # None: BrowserProcesses (injectable for tests)
        self._fd: int | None = None
        self._record: Path | None = None  # the held slot's tree record (see the class doc)

    @property
    def held(self) -> bool:
        return self._fd is not None

    def acquire(self, max_wait: float | None = None) -> None:
        """Take a free slot, waiting up to ``slot_wait_seconds`` (and at most ``max_wait``, the
        caller's remaining run time, when given). A slot whose record names a browser left by an
        ended process is used only once that browser is confirmed gone (see the class doc)."""
        if self._fd is not None:
            return
        try:
            slots = private_dir(self._data_root, BROWSER_ROOT_DIRNAME, SLOTS_DIRNAME, mode=0o700)
        except UnsafePathError as exc:
            raise BrowserUnavailableError(f"unsafe browser slot path: {exc}") from exc
        wait = self._limits.slot_wait_seconds
        started = self._monotonic()
        if max_wait is not None:
            wait = max(0.0, min(wait, max_wait))
        deadline = started + wait
        reported: set[int] = set()
        while True:
            left_behind = 0
            for index in range(self._limits.max_concurrent):
                fd = self._try_slot(slots, index)
                if fd is None:
                    continue
                record = slots / f"slot-{index}{TREE_RECORD_SUFFIX}"
                # Confirming a kill takes a moment even when busy slots are not waited for;
                # only the caller's run time bounds it.
                reap_wait = QUARANTINE_REAP_SECONDS
                if max_wait is not None:
                    reap_wait = max(0.0, min(reap_wait, started + max_wait - self._monotonic()))
                try:
                    reaped = self._reap_left_behind(record, reap_wait)
                except BaseException:
                    os.close(fd)
                    raise
                if not reaped:
                    os.close(fd)  # still taken: that browser may run (the kernel drops the lock)
                    left_behind += 1
                    if index not in reported:  # once per slot, not on every poll
                        reported.add(index)
                        log.error(
                            "browser slot %d is still taken: a browser its previous holder left "
                            "behind cannot be confirmed gone",
                            index,
                        )
                    continue
                self._fd, self._record = fd, record
                return
            left = deadline - self._monotonic()
            if left <= 0:
                detail = (
                    f"; {left_behind} still held by a browser an ended process left running"
                    if left_behind
                    else ""
                )
                raise BrowserBusyError(
                    f"all {self._limits.max_concurrent} browser slot(s) are busy "
                    f"({ENV_MAX_CONCURRENT}){detail}; waited {wait:g}s"
                )
            self._sleep(min(SLOT_POLL_SECONDS, left))

    def _reap_left_behind(self, record: Path, wait_seconds: float) -> bool:
        """Kill the browser named by a record that an ended holder of this slot left (only the
        lock's holder gets here) and confirm it gone. ``False``: it may still run."""
        marker = _read_tree_record(record)
        if marker is None:
            return True
        tree = (self._processes or BrowserProcesses)(None, marker=marker)
        if not tree.ensure_gone(wait_seconds=wait_seconds, quiet=True):
            return False
        if tree.groups or tree.pids:
            log.warning("killed a browser that an ended process left running (%s)", record.stem)
        tree.finish()
        _remove_tree_record(record)
        return True

    def record_tree(self, marker: str) -> None:
        """Note, before anything is spawned, the launch marker of the browser this slot is held
        for (removed by :meth:`release`). Raises :class:`BrowserUnavailableError` when that is
        impossible: a browser that could outlive this process uncounted is never launched."""
        record = self._record
        if self._fd is None or record is None:
            raise BrowserUnavailableError("no browser slot is held")
        if not _MARKER_RE.fullmatch(marker):
            raise ValueError("not a browser launch marker")
        staging = record.with_name(record.name + ".new")
        try:
            fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            try:
                os.write(fd, json.dumps({"marker": marker, "pid": os.getpid()}).encode())
            finally:
                os.close(fd)
            os.replace(staging, record)
        except OSError as exc:
            raise BrowserUnavailableError(
                f"cannot write the browser slot record: {type(exc).__name__}"
            ) from exc

    @staticmethod
    def _try_slot(slots: Path, index: int) -> int | None:
        try:
            fd = os.open(
                slots / f"slot-{index}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
            )
        except OSError as exc:
            raise BrowserUnavailableError(
                f"cannot open browser slot lock: {type(exc).__name__}"
            ) from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                return None
            raise BrowserUnavailableError(
                f"cannot lock browser slot: {type(exc).__name__}"
            ) from exc
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
        return fd

    def transfer(self) -> BrowserSlot:
        """Move the held lock (if any) and its record to a new slot object; this one is left
        empty."""
        other = BrowserSlot(
            self._data_root,
            self._limits,
            sleep=self._sleep,
            monotonic=self._monotonic,
            processes=self._processes,
        )
        other._fd, self._fd = self._fd, None
        other._record, self._record = self._record, None
        return other

    def release(self) -> None:
        """Free the slot: only once its browser is confirmed gone (or none was launched). Its
        record goes first, then the lock."""
        fd, self._fd = self._fd, None
        record, self._record = self._record, None
        if fd is None:
            return
        if record is not None:
            _remove_tree_record(record)
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _read_tree_record(record: Path) -> str | None:
    """The launch marker a slot's record names, or ``None`` without a (usable) record."""
    try:
        fd = os.open(record, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise BrowserUnavailableError(
            f"cannot read the browser slot record: {type(exc).__name__}"
        ) from exc
    try:
        raw = os.read(fd, MAX_TREE_RECORD_BYTES)
    finally:
        os.close(fd)
    try:
        marker = json.loads(raw).get("marker")
    except (ValueError, AttributeError):
        marker = None
    if not isinstance(marker, str) or not _MARKER_RE.fullmatch(marker):
        # Records are replaced atomically, so this one was never written by a launch.
        log.error("ignoring a malformed browser slot record %s", record.name)
        _remove_tree_record(record)
        return None
    return marker


def _remove_tree_record(record: Path) -> None:
    try:
        record.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        log.warning("cannot remove browser slot record %s: %s", record.name, type(exc).__name__)


# -- the browser's OS processes ----------------------------------------------------------------


def process_table(platform: str = sys.platform) -> list[ProcessRow]:
    """This user's live processes as (pid, ppid, pgid, command): read from the kernel
    (:func:`kernel_process_table`: no ``ps``, no fork) where it can be asked, else (not on Linux)
    from ``ps`` (:func:`ps_process_table`). Raises when neither can be read, and when the kernel's
    listing is incomplete (:class:`ProcessListingIncomplete`; ``ps`` would leave out the same
    processes, silently). On Linux ``ps`` reads the very ``/proc`` files the kernel listing does
    and shows a cut-short argv as a whole one (see :func:`_linux_command`): it is no fallback.

    Only our own user's processes are listed (Chromium and its driver run as us). The command
    (untruncated argv) is only ever matched against a launch marker, never logged. It is ``None``
    where it could not be read whole (e.g. ``ENOMEM``/``EIO`` under memory pressure, or on Linux
    only part of it, or only the blanked area of a process rewriting its title, see
    :func:`_blanked`; the kernel's listing asks again before giving up): such a process may carry
    any marker, so no marker search over that table can tell a browser gone
    (:meth:`BrowserProcesses.alive`). Zombies are left out: they hold no memory and an unreaped
    child (our own driver, until its transport reaps it) must not count as a survivor."""
    rows = kernel_process_table()
    if rows is not None:
        return rows
    if platform.startswith("linux"):
        raise OSError(errno.EIO, "cannot list processes from /proc (ps reads the same files)")
    return ps_process_table()


class ProcessListingIncomplete(OSError):
    """The kernel listed a process whose owner, parent or group could not be read, although it had
    not exited: a table without it could miss a browser process (a member of a recorded group
    included), so there is no readable table."""


# What ps prints instead of an argv it cannot read: the process's short name, "(name)" on macOS,
# "[name]" with Linux's procps.
_PS_UNREAD_DARWIN_RE = re.compile(r"\(.*\)")
_PS_UNREAD_RE = re.compile(r"\[.*\]")


def ps_command(command: str, platform: str = sys.platform) -> str | None:
    """A ``ps`` command column as a :data:`ProcessRow` command: ``None`` for ps's stand-in for an
    argv it could not read (or no command at all)."""
    unread = _PS_UNREAD_DARWIN_RE if platform == "darwin" else _PS_UNREAD_RE
    if not command or unread.fullmatch(command):
        return None
    return command


def ps_process_table() -> list[ProcessRow]:
    """:func:`process_table` from ``ps`` (macOS and Linux). Raises when ``ps`` cannot be run (it
    must fork: under memory pressure it may not be able to, or time out) or fails."""
    out = subprocess.run(
        ["ps", "-ww", "-U", str(os.getuid()), "-o", "pid=,ppid=,pgid=,stat=,command="],
        capture_output=True,
        text=True,
        check=True,
        timeout=PS_TIMEOUT_SECONDS,
    ).stdout
    rows: list[ProcessRow] = []
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 4 or not all(p.isdigit() for p in parts[:3]):
            continue
        if parts[3].startswith("Z"):
            continue
        command = ps_command(parts[4] if len(parts) == 5 else "")
        rows.append((int(parts[0]), int(parts[1]), int(parts[2]), command))
    return rows


ChildRow = tuple[int, int]  # pid, pgid
_LIBPROC_PATH = "/usr/lib/libproc.dylib"
_MAX_CHILDREN = 4096
_MAX_PIDS = 1 << 20
_libproc: Any = None
_libc: Any = None
_argmax: int | None = None
# <sys/proc_info.h>, <sys/proc.h>, <sys/sysctl.h>
_PROC_PIDTBSDINFO = 3
_SZOMB = 5
_CTL_KERN = 1
_KERN_ARGMAX = 8
_KERN_PROCARGS2 = 49


class _ProcBsdInfo(ctypes.Structure):
    """``struct proc_bsdinfo`` (``PROC_PIDTBSDINFO``) of ``<sys/proc_info.h>``: 136 bytes."""

    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),  # MAXCOMLEN
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


def kernel_process_table() -> list[ProcessRow] | None:
    """:func:`process_table` read from the kernel, without ``ps`` and without forking (libproc
    and ``sysctl`` on macOS, ``/proc`` on Linux), commands (argv) included.

    It still works when ``ps`` cannot be run (unable to fork, or timing out, under memory
    pressure), so a cleanup (the SIGTERM handler's included) still finds a Chromium whose driver
    is gone, re-parented to launchd, which only its launch marker leads to. ``None`` when the
    kernel cannot be asked here, or when the listing fails its self-check: this process's own
    row must read back as ``os.getpid()``/``os.getppid()``/``os.getpgrp()``, so a misread
    listing never chooses what is signalled. What the kernel could not read is never dropped
    silently: a live process's argv not read whole is listed as ``None``, and a live process that
    could not be read at all raises :class:`ProcessListingIncomplete` (``ps``, which reads the
    same kernel interfaces, is not asked instead)."""
    try:
        rows = _platform_process_table()
    except ProcessListingIncomplete as exc:
        log.warning("the kernel's process listing is incomplete: %s", exc.strerror)
        raise
    except Exception as exc:  # never fatal to a cleanup: ps (not on Linux) is still asked
        log.warning("cannot list processes from the kernel: %s", type(exc).__name__)
        return None
    if rows is None:
        return None
    me = (os.getpid(), os.getppid(), os.getpgrp())
    if not any((pid, ppid, pgid) == me for pid, ppid, pgid, _command in rows):
        log.warning("the kernel's process listing failed its self-check; not used")
        return None
    return rows


def _platform_process_table() -> list[ProcessRow] | None:
    if sys.platform == "darwin":
        return _darwin_process_table()
    if sys.platform.startswith("linux"):
        return _linux_process_table()
    return None


class _Unreadable(Exception):
    """A listed process (not an exited one) whose owner, parent or group could not be read."""


class _Exited(Exception):
    """A listed process exited while it was being read."""


def _read_rows(pids: Iterable[int], read: Callable[[int], ProcessRow | None]) -> list[ProcessRow]:
    """The rows of ``pids``: ``read`` returns a process's row, ``None`` for one that is not listed
    (exited, a zombie, not ours), or raises :class:`_Unreadable`.

    A process that could not be read, or whose argv could not be read whole, is asked again (up
    to :data:`UNREAD_RETRIES` times): one that has exited meanwhile is left out, one that was
    mid-exec reads now. A live process whose argv stays unreadable keeps ``None``, and one that
    stays unreadable altogether raises :class:`ProcessListingIncomplete`: neither is ever taken
    for a process that is gone."""
    rows: dict[int, ProcessRow] = {}
    unreadable: set[int] = set()

    def ask(pid: int) -> None:
        try:
            row = read(pid)
        except _Unreadable:
            unreadable.add(pid)
            return
        unreadable.discard(pid)
        if row is None:
            rows.pop(pid, None)
        else:
            rows[pid] = row

    for pid in pids:
        ask(pid)
    for _ in range(UNREAD_RETRIES):
        again = unreadable | {pid for pid, row in rows.items() if row[3] is None}
        if not again:
            break
        time.sleep(UNREAD_RETRY_SECONDS)
        for pid in sorted(again):
            ask(pid)
    if unreadable:
        raise ProcessListingIncomplete(
            errno.EIO, f"{len(unreadable)} live process(es) could not be read"
        )
    return list(rows.values())


def _darwin_libraries() -> tuple[Any, Any]:
    """libproc and libc, with the prototypes of the calls that are not all ``int``."""
    global _libproc, _libc
    if _libproc is None:
        libproc = ctypes.CDLL(_LIBPROC_PATH, use_errno=True)
        libproc.proc_pidinfo.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        libproc.proc_pidinfo.restype = ctypes.c_int
        _libproc = libproc
    if _libc is None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.sysctl.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        libc.sysctl.restype = ctypes.c_int
        _libc = libc
    return _libproc, _libc


def _darwin_process_table() -> list[ProcessRow] | None:
    libproc, libc = _darwin_libraries()
    size = max(int(libproc.proc_listallpids(None, 0)), 64) + 256  # room for new processes
    while True:
        pids = (ctypes.c_int * size)()
        count = libproc.proc_listallpids(pids, ctypes.sizeof(pids))
        if count < 0:
            return None
        if count < size:
            break
        if size >= _MAX_PIDS:
            return None
        size *= 4  # the list may have been cut at the buffer's end: ask again
    uid = os.getuid()
    info = _ProcBsdInfo()
    args = ctypes.create_string_buffer(_darwin_argmax(libc))

    def read(pid: int) -> ProcessRow | None:
        got = libproc.proc_pidinfo(
            pid, _PROC_PIDTBSDINFO, 0, ctypes.byref(info), ctypes.sizeof(info)
        )
        if got != ctypes.sizeof(info):
            # Exited meanwhile (a zombie is not found either), or not ours to ask: another
            # effective user's, which no browser of ours (launched as us, never setuid) can be.
            return None
        if info.pbi_ruid != uid or info.pbi_status == _SZOMB:
            return None
        return (pid, int(info.pbi_ppid), int(info.pbi_pgid), _darwin_command(libc, pid, args))

    return _read_rows((pid for pid in pids[:count] if pid > 0), read)


def _darwin_argmax(libc: Any) -> int:
    """``kern.argmax``: no process's argv and environment are larger (KERN_PROCARGS2 needs room
    for all of it)."""
    global _argmax
    if _argmax is None:
        mib = (ctypes.c_int * 2)(_CTL_KERN, _KERN_ARGMAX)
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if libc.sysctl(mib, 2, ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
            raise OSError(ctypes.get_errno(), "sysctl kern.argmax failed")
        if value.value <= 0:
            raise ValueError("sysctl kern.argmax returned no size")
        _argmax = value.value
    return _argmax


def _darwin_command(libc: Any, pid: int, buffer: Any) -> str | None:
    """``pid``'s argv joined by spaces (as ``ps -ww`` shows it), or ``None`` when it cannot be
    read: the sysctl fails (``ENOMEM``/``EIO`` when the kernel cannot copy it under memory
    pressure, ``EINVAL`` once the process is exiting) or returns no well-formed argv (mid-exec).

    ``KERN_PROCARGS2`` returns ``argc``, the executable path, its NUL padding, the ``argc``
    arguments, then the environment, which is never looked at."""
    mib = (ctypes.c_int * 3)(_CTL_KERN, _KERN_PROCARGS2, pid)
    size = ctypes.c_size_t(ctypes.sizeof(buffer))
    if libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) != 0:
        return None
    raw = ctypes.string_at(buffer, min(size.value, ctypes.sizeof(buffer)))
    if len(raw) < 4:
        return None
    argc = int.from_bytes(raw[:4], sys.byteorder)
    pos = raw.find(b"\0", 4)  # the end of the executable path
    if pos < 0:
        return None
    while pos < len(raw) and raw[pos] == 0:
        pos += 1
    argv: list[str] = []
    while len(argv) < argc and pos < len(raw):
        end = raw.find(b"\0", pos)
        if end < 0:
            end = len(raw)
        argv.append(raw[pos:end].decode("utf-8", "replace"))
        pos = end + 1
    return " ".join(argv)


# Reading /proc/<pid>/*: ENOENT/ESRCH, the process has exited; EPERM, the hidepid=1 mount option
# hides it from us (one we may not ptrace: another user's), as hidepid=2 hides the same processes
# from the listing itself. Chromium's browser process, the one carrying the launch marker, runs
# as us and stays readable. Any other error is a failed read, never taken for a process gone.
_GONE_ERRNOS = frozenset({errno.ENOENT, errno.ESRCH})
_HIDDEN_ERRNOS = frozenset({errno.EPERM})
# /proc/<pid>/stat fields 48-51 (Linux 3.5+): arg_start, arg_end, env_start, env_end, the bounds
# of the argv and environment areas /proc/<pid>/cmdline reads, shown as 0 to a reader that may
# not ptrace-read the process. Indices count from field 3 (the state, right after the comm).
_STAT_ARG_START = 48 - 3
_STAT_ENV_END = 51 - 3
_PAGE_SIZE = mmap.PAGESIZE
# More than any argv and environment take (the kernel caps them at 6 MiB): a misread.
_MAX_CMDLINE_READ = 1 << 24


def _proc_read(path: str, size: int | None = None) -> bytes:
    """``path``'s content; with ``size``, what one ``read(2)`` of at most ``size`` bytes into a
    page-aligned buffer returns (:func:`_whole_argv` relies on both)."""
    if size is None:
        with open(path, "rb") as handle:
            return handle.read()
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        with mmap.mmap(-1, size) as buffer:
            return buffer[: os.readv(fd, [buffer])]
    finally:
        os.close(fd)


def _proc_owner(path: str) -> int:
    """The owner of a ``/proc/<pid>/`` file: the process's effective user, or root while the
    process is not dumpable (the kernel's ``task_dump_owner``)."""
    return os.stat(path).st_uid


def _linux_process_table(proc: str = "/proc") -> list[ProcessRow]:
    uid = os.getuid()
    pids = [int(name) for name in os.listdir(proc) if name.isdigit()]
    return _read_rows(pids, lambda pid: _linux_row(proc, pid, uid))


def _stat_fields(stat: bytes) -> list[bytes]:
    # "pid (comm) state ppid pgrp ...": comm may contain spaces and parentheses
    return stat[stat.rfind(b")") + 2 :].split()


def _linux_row(proc: str, pid: int, uid: int) -> ProcessRow | None:
    """``pid``'s row from ``proc`` (see :func:`_read_rows`), its argv from
    :func:`_linux_command`: ``None`` unless the kernel showed all of it."""
    base = os.path.join(proc, str(pid))
    try:
        status = _proc_read(os.path.join(base, "status"))
        stat = _proc_read(os.path.join(base, "stat"))
    except OSError as exc:
        if exc.errno in _GONE_ERRNOS or exc.errno in _HIDDEN_ERRNOS:
            return None
        raise _Unreadable from exc
    if _linux_real_uid(status) != uid:
        return None
    fields = _stat_fields(stat)
    if len(fields) < 3 or not fields[1].isdigit() or not fields[2].isdigit():
        raise _Unreadable
    if fields[0] in (b"Z", b"X"):
        return None
    ppid, pgid = int(fields[1]), int(fields[2])
    try:
        command = _linux_command(base, status, _argv_area(fields), pgid)
    except _Exited:
        return None
    return (pid, ppid, pgid, command)


def _linux_command(
    base: str, status: bytes, area: tuple[int, int, int] | None, pgid: int
) -> str | None:
    """The argv of the process at ``base`` (``area``: its argv area, from its ``stat``), joined
    by spaces; ``None`` unless the kernel showed all of it. Raises :class:`_Exited` once the
    process has exited.

    ``cmdline`` reads empty while a process is set up or torn down, fails (``ENOMEM``), or reads
    only part of the argv: the kernel copies it page by page and returns what it copied before a
    page it could not copy (under memory pressure; ``get_mm_cmdline`` in fs/proc/base.c), and
    that part can end on an argument boundary, its NUL included. So a read counts only once the
    argv area in ``stat`` shows it whole (:func:`_whole_argv`), ``stat`` being read again after
    it (an exec in between moves the area), and only if it names a program: Chromium blanks its
    argv while it rewrites its title at startup (:func:`_blanked`). The kernel shows the area
    only to a reader that may ptrace-read the process; one hiding it from us (all 0) counts as
    read only when it cannot be a browser we launched (that keeps our credentials and stays
    dumpable): it has other credentials, or is not dumpable (``(sd-pam)``, an sshd session).
    Otherwise (a security module between us, say) it is ``None`` too. Only a kernel thread
    (group 0) shows no argv at all."""
    stat = os.path.join(base, "stat")
    try:
        if area is None:
            raw = _proc_read(os.path.join(base, "cmdline"))
        elif area[2] > _MAX_CMDLINE_READ:
            return None
        else:
            raw = _proc_read(os.path.join(base, "cmdline"), area[2])
        if not raw:
            return "" if pgid == 0 else None
        again = _argv_area(_stat_fields(_proc_read(stat)))
        owner = _proc_owner(stat) if area is None else None
    except OSError as exc:
        if exc.errno in _GONE_ERRNOS:
            raise _Exited from exc
        return None
    if again != area:
        return None  # it exec'd while being read: asked again
    if area is None:
        if owner is None or _may_be_launched_by_us(status, owner):
            return None
    elif not _whole_argv(raw, area[0], area[1]) or _blanked(raw):
        return None
    return " ".join(arg.decode("utf-8", "replace") for arg in raw.split(b"\0") if arg)


def _argv_area(fields: list[bytes]) -> tuple[int, int, int] | None:
    """From ``stat`` fields: the argv area as ``(arg_start, arg_end, size)``, ``size`` being the
    most ``cmdline`` returns (a title written over the argv may run on into the environment area
    right after it); ``None`` where the kernel shows no area."""
    try:
        arg_start, arg_end, env_start, env_end = map(
            int, fields[_STAT_ARG_START : _STAT_ENV_END + 1]
        )
    except ValueError:
        return None
    if not 0 < arg_start < arg_end:
        return None
    end = env_end if env_start == arg_end and env_end >= env_start else arg_end
    return arg_start, arg_end, end - arg_start


def _whole_argv(raw: bytes, arg_start: int, arg_end: int, page: int = _PAGE_SIZE) -> bool:
    """Whether ``raw``, one ``read(2)`` of ``cmdline`` into a page-aligned buffer, is all the
    kernel shows (Linux 4.18+) of the argv area ``[arg_start, arg_end)``: the whole area, which
    ends in a NUL, or a title the process wrote over it (setproctitle: the kernel then shows the
    string at ``arg_start`` up to its NUL, at most a page on Linux 5.3+).

    A title can be shorter than the area (Chromium's, when the path of its executable is shorter
    than its ``argv[0]``; Perl's ``$0``): one string, NUL-ended, like a read cut short right after
    ``argv[0]``. But the kernel copies whole pages of the process into a page of its own, stopping
    at the first it cannot get, and from there into the buffer, so a cut can only end on a page
    boundary of the process (``arg_start + len``) or of the buffer (``len``). Such a string ending
    anywhere else is the title; ending on a page boundary, it may be a cut. Before Linux 4.18
    the kernel shows a title without its NUL, so there it never counts as whole."""
    if not raw or raw[-1] != 0:
        return False
    if len(raw) >= arg_end - arg_start:
        return True
    return b"\0" not in raw[:-1] and len(raw) < page and (arg_start + len(raw)) % page != 0


def _blanked(raw: bytes) -> bool:
    """Whether ``raw``, a ``cmdline`` read the kernel showed whole, names no program: its first
    string (``argv[0]``, or the title) is empty. The process has blanked its argv area, as a title
    rewrite in progress does. Every Chromium on Linux rewrites its title at startup
    (``setproctitle``, base/process/set_process_title_linux.cc): it zeroes the area, sets only the
    area's last byte and reads its own ``cmdline`` (a probe for a Linux 4.18-5.2 bug), zeroes the
    area again, and only then writes the title (its argv joined by spaces, the launch marker
    included). A read in between is whole yet carries no marker: one NUL (Linux 5.3+), the area's
    NULs with that byte and one NUL more (4.18-5.2), or the area all NUL. Such a read is no argv:
    ``None`` (unknown), asked again within the listing (the title normally follows within
    microseconds; until it does, no marker search confirms anything gone). A process started with
    an empty ``argv[0]`` (or none: Linux 5.18+ then shows one empty argument) stays unknown while
    it runs."""
    return raw[0] == 0


def _may_be_launched_by_us(status: bytes, owner: int) -> bool:
    """Whether a process could be a browser we launched: it is dumpable (``owner``, the owner of
    its ``/proc`` files, is our effective user) and its real, effective and saved user and group
    ids (``status``) are ours, as with any program our driver starts. Unknown ids count as ours."""
    euid, egid = os.geteuid(), os.getegid()
    uids, gids = _linux_ids(status, b"Uid:"), _linux_ids(status, b"Gid:")
    return (
        owner == euid
        and (uids is None or all(i == euid for i in uids[:3]))
        and (gids is None or all(i == egid for i in gids[:3]))
    )


def _linux_ids(status: bytes, key: bytes) -> tuple[int, ...] | None:
    """The ids on ``status``'s ``Uid:``/``Gid:`` line (real, effective, saved, filesystem)."""
    for line in status.splitlines():
        if line.startswith(key):
            try:
                return tuple(int(part) for part in line.split()[1:])
            except ValueError:
                return None
    return None


def _linux_real_uid(status: bytes) -> int | None:
    for line in status.splitlines():
        if line.startswith(b"Uid:"):
            parts = line.split()
            return int(parts[1]) if len(parts) > 1 else None
    return None


def child_processes(pid: int) -> list[ChildRow] | None:
    """``pid``'s live (non-zombie) direct children as (pid, pgid), read from the kernel without
    ``ps`` and without forking (libproc on macOS, ``/proc`` on Linux), so it still works when
    the process table cannot be read (``ps`` unable to fork or timing out under memory
    pressure). ``None`` when the kernel cannot be asked here."""
    try:
        if sys.platform == "darwin":
            return _darwin_children(pid)
        if sys.platform.startswith("linux"):
            return _linux_children(pid)
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("cannot list child processes: %s", type(exc).__name__)
    return None


def _darwin_children(pid: int) -> list[ChildRow] | None:
    libproc = _darwin_libraries()[0]
    size = 64
    while True:
        buffer = (ctypes.c_int * size)()
        count = libproc.proc_listchildpids(pid, buffer, ctypes.sizeof(buffer))
        if count < 0:
            return None
        if count < size:
            break
        if size >= _MAX_CHILDREN:
            return None
        size *= 4  # the list may have been cut at the buffer's end: ask again
    children = []
    for child in buffer[:count]:
        try:
            children.append((child, os.getpgid(child)))
        except OSError:  # exited (a zombie has no group to ask for) or not ours to ask
            continue
    return children


def _linux_children(pid: int) -> list[ChildRow] | None:
    children = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as handle:
                stat = handle.read()
        except OSError:
            continue
        # "pid (comm) state ppid pgrp ...": comm may contain spaces and parentheses
        fields = stat[stat.rfind(b")") + 2 :].split()
        if len(fields) >= 3 and fields[0] != b"Z" and int(fields[1]) == pid:
            children.append((int(name), int(fields[2])))
    return children


_live: weakref.WeakSet[BrowserProcesses] = weakref.WeakSet()
# Reentrant: the SIGTERM handler runs on the main thread between bytecodes and takes this lock,
# possibly while the main thread itself is inside one of its critical sections.
_live_lock = threading.RLock()
_atexit_registered = False
_sigterm_installed = False
_previous_sigterm: Any = None
_in_sigterm = False
_warned_off_main = False


class BrowserProcesses:
    """The Playwright driver of one client and the Chromium process groups it launched."""

    def __init__(
        self,
        driver_pid: int | None,
        *,
        marker: str | None = None,
        table: Callable[[], list[ProcessRow]] = process_table,
        children: Callable[[int], list[ChildRow] | None] = child_processes,
        kill: Callable[[int, int], None] = os.kill,
        killpg: Callable[[int, int], None] = os.killpg,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.driver_pid = driver_pid
        self.marker = marker  # this launch's argv switch (new_launch_marker), if it has one
        self.groups: set[int] = set()  # Chromium's own (detached) process groups
        self.pids: set[int] = set()  # descendants sharing our own group, killed one by one
        self._cleanups: list[Callable[[], object]] = []  # run by finish(): the tree is gone
        self._table = table
        self._children = children
        self._kill = kill
        self._killpg = killpg
        self._sleep = sleep
        self._monotonic = monotonic
        self._lock = threading.RLock()
        self._custody = contextlib.ExitStack()
        self._custody_budget: Any = None
        self._registered = False
        self._unread = 0  # the last alive(): processes whose unreadable argv left it unknown

    @property
    def tracked(self) -> bool:
        """A driver to follow, or a marker (a slot record's browser has no driver left: only
        what carries its marker, their descendants and groups are its tree)."""
        return self.driver_pid is not None or self.marker is not None

    def register(self) -> None:
        """Make SIGTERM and interpreter exit kill this tree too."""
        if not self.tracked or self._registered:
            return
        self._registered = True
        with _live_lock:
            _live.add(self)
        _install_handlers()

    def _read(self) -> list[ProcessRow] | None:
        try:
            return self._table()
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("cannot list browser processes: %s", type(exc).__name__)
            return None

    def _record(self, rows: list[ProcessRow]) -> int:
        """Record the browser's tree (see the module doc): the driver's descendants, every
        process carrying this launch's marker (the marker still finds a Chromium whose driver
        died before answering ``launch``, re-parented to launchd), the members of every group
        found or recorded before, and all of their descendants, to a fixpoint.

        Returns how many listed processes may still belong to the tree unrecorded: with a marker,
        those whose argv could not be read whole (any of them may carry it) and that are not
        part of the tree anyway (nor this process, the driver or a kernel process). Nothing is
        recorded, or ever signalled, on such a guess; while one runs the tree's extent is
        unknown."""
        own, me = os.getpgrp(), os.getpid()
        children: dict[int, list[int]] = {}
        members: dict[int, list[int]] = {}
        group_of: dict[int, int] = {}
        for pid, ppid, pgid, _command in rows:
            children.setdefault(ppid, []).append(pid)
            members.setdefault(pgid, []).append(pid)
            group_of[pid] = pgid
        with self._lock:
            known_groups, known_pids = set(self.groups), set(self.pids)
        roots = [pid for group in known_groups for pid in members.get(group, ())]
        roots += [pid for pid in known_pids if pid in group_of]
        unread: list[int] = []
        if self.marker:
            for pid, _ppid, pgid, command in rows:
                if command is None:
                    if pid not in (me, self.driver_pid) and pgid != 0:
                        unread.append(pid)
                # Exact argv token: the marker is unique per launch and ends at a space or the end.
                elif self.marker in command.split():
                    roots.append(pid)
        found: set[int] = set()
        pending = [*children.get(self.driver_pid, ()), *roots]  # type: ignore[arg-type]
        while pending:
            pid = pending.pop()
            if pid in found or pid == me or pid == self.driver_pid:
                continue
            found.add(pid)
            pending.extend(children.get(pid, ()))
            group = group_of.get(pid)
            if group is not None and group not in (own, 0, 1):
                pending.extend(members.get(group, ()))
        self._add((pid, group_of[pid]) for pid in found)
        return sum(1 for pid in unread if pid not in found)

    def _add(self, found: Iterable[ChildRow]) -> None:
        """Record processes of the tree: their own groups, or the process itself when it
        shares our group (or has none to kill)."""
        own = os.getpgrp()
        new_groups: set[int] = set()
        with self._lock:
            for pid, pgid in found:
                if pgid in (own, 0, 1):
                    self.pids.add(pid)
                elif pgid not in self.groups:
                    new_groups.add(pgid)
            self.groups |= new_groups
        for group in sorted(new_groups):
            self._hand_to_watchdog(group)

    def _record_children(self) -> None:
        """Without any readable process table (neither the kernel's nor ``ps``'s), still
        record the groups of the driver's own children, asking the kernel for just those
        (:func:`child_processes`). Chromium is one of them until the driver dies, so the browser
        of a launch still in flight, whose group no table has shown yet, is killed too (e.g. by
        the SIGTERM cleanup before the default exit), not left to the slot's next holder. Only a
        driver that is still this process's child is asked: a dead driver's pid may have been
        reused."""
        driver = self.driver_pid
        if driver is None:
            return
        ours = self._children(os.getpid())
        if not ours or driver not in {pid for pid, _pgid in ours}:
            return
        found = self._children(driver)
        if found:
            self._add(found)

    def refresh(self) -> bool:
        """Record the browser's processes now; ``False`` when the process table is unreadable."""
        if not self.tracked:
            return True
        rows = self._read()
        if rows is None:
            return False
        self._record(rows)
        return True

    def _hand_to_watchdog(self, group: int) -> None:
        from mi.ops import window

        budget = window._active.get()
        if budget is None:
            return
        self._custody_budget = budget
        try:
            self._custody.enter_context(window.deadline_process_group(group))
        except OSError as exc:
            log.warning("cannot register browser group with the deadline watchdog: %s", exc)

    def alive(self) -> set[int] | None:
        """This browser's processes that still run (new marker/descendant groups included), or
        ``None`` when that is unknown, which is never reported as gone: the process table cannot
        be read, or a process whose argv could not be read whole may carry the marker (see
        :meth:`_record`)."""
        self._unread = 0
        if not self.tracked:
            return set()
        rows = self._read()
        if rows is None:
            return None
        self._unread = self._record(rows)
        if self._unread:
            return None
        with self._lock:
            return {
                pid
                for pid, _ppid, pgid, _command in rows
                if pgid in self.groups or pid in self.pids or pid == self.driver_pid
            }

    def kill(self, *, include_driver: bool = True) -> None:
        """SIGKILL every Chromium group, the stray descendants and then the driver.

        Nothing can start while the tree is enumerated (see the module doc): the driver is
        stopped first, each process found is stopped too until a fresh table shows nothing new,
        and then everything recorded is killed (even if ``ps`` failed). A driver that is kept
        (``include_driver=False``: a launch retry) is resumed afterwards."""
        if not self.tracked:
            return
        driver = self.driver_pid
        if driver is not None:
            self._signal(self._kill, driver, signal.SIGSTOP)
        try:
            self._freeze()
        finally:
            with self._lock:
                groups, pids = set(self.groups), set(self.pids)
            for group in groups:
                self._signal(self._killpg, group, signal.SIGKILL)
            for pid in pids:
                self._signal(self._kill, pid, signal.SIGKILL)
            if driver is not None:
                resume = signal.SIGKILL if include_driver else signal.SIGCONT
                self._signal(self._kill, driver, resume)

    def _freeze(self) -> None:
        """Stop every process of the tree, re-reading the table until a pass finds nothing new.
        With the table unreadable, the stopped driver's own children are still recorded."""
        stopped_groups: set[int] = set()
        stopped_pids: set[int] = set()
        for _ in range(FREEZE_PASSES):
            if not self.refresh():
                self._record_children()
                return
            with self._lock:
                groups, pids = self.groups - stopped_groups, self.pids - stopped_pids
            if not groups and not pids:
                return
            for group in groups:
                self._signal(self._killpg, group, signal.SIGSTOP)
            for pid in pids:
                self._signal(self._kill, pid, signal.SIGSTOP)
            stopped_groups |= groups
            stopped_pids |= pids

    @staticmethod
    def _signal(send: Callable[[int, int], None], target: int, signum: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            send(target, signum)

    def ensure_gone(
        self,
        *,
        wait_seconds: float = KILL_WAIT_SECONDS,
        include_driver: bool = True,
        quiet: bool = False,
    ) -> bool:
        """Kill whatever is left and wait (bounded) until nothing tracked runs. ``False`` when
        something survived or the process table could not be read to confirm it (logged unless
        ``quiet``: a caller that polls logs once itself).

        ``include_driver=False`` (before a launch retry): Chromium's processes are always killed
        (the driver is stopped meanwhile and then resumed) and only they must be gone."""
        if not self.tracked:
            return True
        if include_driver and self.alive() == set():
            return True
        self.kill(include_driver=include_driver)
        deadline = self._monotonic() + wait_seconds
        while True:
            left = self._survivors(include_driver=include_driver)
            if left == set():
                return True
            if self._monotonic() >= deadline:
                break
            self._sleep(0.05)
            self.kill(include_driver=include_driver)
        if quiet:
            pass
        elif left is None and self._unread:
            log.error(
                "cannot confirm the browser processes are gone: the argv of %d process(es) "
                "could not be read whole (any may carry this browser's launch marker)",
                self._unread,
            )
        elif left is None:
            log.error("cannot confirm the browser processes are gone: process table unreadable")
        else:
            log.error("browser processes survived SIGKILL: %s", sorted(left))
        return False

    def terminate(self, *, wait_seconds: float = TERM_GRACE_SECONDS) -> bool:
        """Ask the Playwright driver to stop and wait (bounded) until it has exited: a SIGTERM
        makes the driver close its Chromium and delete its throwaway profile itself, as it does
        on a clean close. ``True`` when the driver is gone; whatever then still runs (a Chromium
        the driver did not get to close, a driver that did not answer in time) is for
        :meth:`kill`, which always follows. A launch already in flight when the driver is asked
        to stop is found by :meth:`kill` through its marker, as one whose driver died."""
        driver = self.driver_pid
        if driver is None:
            return False
        # Record the tree first, while the driver is alive: its Chromium groups are then known
        # by their own ids once the driver is gone (a Chromium it leaves behind is re-parented
        # to launchd, where no ancestry scan reaches it). With no readable process table that
        # cannot be done, and the driver must stay what :meth:`kill` freezes and follows: no
        # graceful stage then.
        if not self.refresh():
            return False
        self._signal(self._kill, driver, signal.SIGTERM)
        deadline = self._monotonic() + wait_seconds
        while True:
            try:
                left = self.alive()
            except Exception:  # a table that fails must not hold up the stop
                return False
            if left is not None and driver not in left:
                return True
            if self._monotonic() >= deadline:
                return False
            self._sleep(0.05)

    def _survivors(self, *, include_driver: bool) -> set[int] | None:
        left = self.alive()
        if left is not None and not include_driver:
            left.discard(self.driver_pid)  # type: ignore[arg-type]
        return left

    def on_finish(self, cleanup: Callable[[], object]) -> None:
        """Run ``cleanup`` (once) when :meth:`finish` says the tree is confirmed gone, whichever
        path gets there: a close, a dropped client's finalizer or a later quarantine reap."""
        with self._lock:
            self._cleanups.append(cleanup)

    def run_cleanups(self) -> None:
        """Run (once) the cleanups registered with :meth:`on_finish`. Only for a tree that is
        confirmed gone."""
        with self._lock:
            cleanups, self._cleanups = self._cleanups, []
        for cleanup in cleanups:
            try:
                cleanup()
            except Exception as exc:  # a cleanup that fails must not keep the slot held
                log.warning("browser cleanup failed: %s: %s", type(exc).__name__, exc)

    def finish(self) -> None:
        """Teardown is complete (the tree is confirmed gone): run the cleanups registered with
        :meth:`on_finish`, release watchdog custody and the signal registration."""
        from mi.ops import window

        self.run_cleanups()
        with _live_lock:
            _live.discard(self)
        self._registered = False
        if self._custody_budget is not None and window._active.get() is self._custody_budget:
            with contextlib.suppress(OSError):
                self._custody.close()
        else:
            # The lifecycle that took custody has ended (its descriptor is closed and may be
            # reused): never write to it. Its watchdog already reaped the groups.
            self._custody.pop_all()
        self._custody_budget = None


class PendingStart:
    """A browser start that has not yet registered its tree: the scratch directory exists (or
    the driver is being spawned) but :class:`BrowserProcesses` is not yet there to follow it.

    A SIGTERM in that window (a launchd stop during the Playwright handshake, which can take
    tens of seconds under load) used to find nothing to stop: the driver kept running, and the
    scratch directory stayed behind. The start registers itself here from its first step
    (:func:`starting`); :meth:`stop` asks the driver (found by ``find_driver``, which
    :func:`mi.collectors.browser.default_playwright` attaches while it starts one) to exit, kills
    what is left and, once nothing of it runs, runs ``cleanup`` (the scratch directory's removal).
    """

    def __init__(self, cleanup: Callable[[], object] | None = None) -> None:
        self.cleanup = cleanup
        self.find_driver: Callable[[], int | None] | None = None

    def stop(self, *, wait_seconds: float = KILL_WAIT_SECONDS) -> None:
        pid: int | None = None
        if self.find_driver is not None:
            with contextlib.suppress(Exception):
                pid = self.find_driver()
        gone = True
        if pid is not None:
            tree = BrowserProcesses(pid)
            with contextlib.suppress(Exception):
                tree.terminate()
            with contextlib.suppress(Exception):
                tree.kill()
            try:
                gone = tree.ensure_gone(wait_seconds=wait_seconds)
            except Exception:
                gone = False
        if gone and self.cleanup is not None:
            with contextlib.suppress(Exception):
                self.cleanup()


_pending: set[PendingStart] = set()
_current_start: contextvars.ContextVar[PendingStart | None] = contextvars.ContextVar(
    "mi_browser_pending_start", default=None
)


@contextlib.contextmanager
def starting(cleanup: Callable[[], object] | None = None) -> Iterator[PendingStart]:
    """Cover a browser start until its tree is registered (or the start has failed and cleaned
    up): SIGTERM and interpreter exit stop it (:class:`PendingStart`)."""
    pending = PendingStart(cleanup)
    token = _current_start.set(pending)
    with _live_lock:
        _pending.add(pending)
    _install_handlers()
    try:
        yield pending
    finally:
        with _live_lock:
            _pending.discard(pending)
        _current_start.reset(token)


@contextlib.contextmanager
def driver_starting(find_driver: Callable[[], int | None]) -> Iterator[None]:
    """A Playwright driver is being started by this thread: tell the start in flight
    (:func:`starting`) how to find it, or cover just this step when none is in flight."""
    pending = _current_start.get()
    if pending is not None:
        pending.find_driver = find_driver
        yield  # the start's owner ends the cover, once it holds the tree
        return
    with starting() as own:
        own.find_driver = find_driver
        yield


def kill_all_live(*, wait_seconds: float = KILL_WAIT_SECONDS) -> None:
    """Stop every registered browser tree of this process (the driver is first asked to close
    its Chromium itself, :meth:`BrowserProcesses.terminate`), kill what is left and wait
    (bounded, ``wait_seconds`` per tree) until each is confirmed gone (signal handler / atexit):
    the process exits right after, and with it go the browser slots' locks. A tree not
    confirmed gone keeps its slot's record, so the slot's next holder reaps it before launching
    anything (BrowserSlot)."""
    with _live_lock:
        trees = list(_live)
        pending = list(_pending)
    for start in pending:
        with contextlib.suppress(Exception):
            start.stop(wait_seconds=wait_seconds)
    for tree in trees:
        # A launchd stop: let the driver close its Chromium and delete its profile itself
        # (briefly); the kill below takes whatever it left.
        with contextlib.suppress(Exception):
            tree.terminate()
    for tree in trees:
        with contextlib.suppress(Exception):
            tree.kill()
    for tree in trees:
        with contextlib.suppress(Exception):
            if tree.ensure_gone(wait_seconds=wait_seconds):
                tree.run_cleanups()  # the process ends here: its scratch directory goes too


def _on_sigterm(signum: int, frame: Any) -> None:
    global _in_sigterm
    if _in_sigterm:  # a handler chained after ours called back into it
        return
    _in_sigterm = True
    try:
        kill_all_live()
        previous = _previous_sigterm
        if callable(previous):
            previous(signum, frame)
        elif previous == signal.SIG_IGN:
            return
        else:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
    finally:
        _in_sigterm = False


def _install_handlers(*, warn: bool = True) -> None:
    """Register the atexit hook (from any thread) and chain the SIGTERM handler once (only
    possible on the main thread). Runs at import, normally on the main thread, so a process
    whose first browser starts on a worker thread is covered too, and again on every tree
    registration in case the import ran off the main thread. If it still cannot be installed,
    that is logged: only the atexit hook and, under a deadline budget, the watchdog apply."""
    global _atexit_registered, _sigterm_installed, _previous_sigterm, _warned_off_main
    with _live_lock:
        if not _atexit_registered:
            import atexit

            atexit.register(kill_all_live)
            _atexit_registered = True
        if _sigterm_installed:
            return
        if threading.current_thread() is not threading.main_thread():
            if warn and not _warned_off_main:
                _warned_off_main = True
                log.warning(
                    "browser SIGTERM cleanup is not installed (not on the main thread); only "
                    "the atexit hook and the deadline watchdog apply"
                )
            return
        _previous_sigterm = signal.getsignal(signal.SIGTERM)
        try:
            signal.signal(signal.SIGTERM, _on_sigterm)
        except ValueError:  # not the main interpreter
            return
        _sigterm_installed = True


_install_handlers(warn=False)
