"""Lifecycle hard bounds of every BrowserClient Chromium (Q10b; offline, no real browser).

The fake launcher (``fake_browser_processes``) runs real stand-in processes: a driver child that
launches a detached "Chromium" group with a helper, and never cleans it up itself, like a
SIGKILLed Playwright driver. Every test checks the real process table.
"""

from __future__ import annotations

import contextlib
import errno
import gc
import json
import mmap
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from mi.collectors import browser, browser_guard
from mi.collectors.browser import BrowserClient, BrowserSettings
from mi.collectors.browser_guard import (
    BrowserBusyError,
    BrowserLimits,
    BrowserMemoryPressureError,
    BrowserProcesses,
    BrowserSlot,
    BrowserUnavailableError,
    parse_vm_stat,
    process_table,
    reap_quarantined,
)

from . import fake_browser_processes
from .fake_browser_processes import ProcessLauncher, live_group_members, wait_until_dead
from .fake_playwright import World
from .test_browser import HEALTHY, URL

REPO = Path(__file__).resolve().parents[2]
MB = 1024 * 1024
NO_FLOOR = BrowserLimits(min_free_mb=0, slot_wait_seconds=0)


@pytest.fixture
def launcher() -> ProcessLauncher:
    launcher = ProcessLauncher()
    launcher.world.page(URL, HEALTHY)
    yield launcher
    launcher.cleanup()


def client(
    launcher: ProcessLauncher, root: Path, *, timeout: float = 1.0, **kw: object
) -> BrowserClient:
    return BrowserClient(
        BrowserSettings(
            data_root=root,
            delay_seconds=0,
            timeout_seconds=timeout,
            limits=kw.pop("limits", NO_FLOOR),  # type: ignore[arg-type]
            **kw,  # type: ignore[arg-type]
        ),
        playwright_factory=launcher.factory,
        sleep=lambda _s: None,
        hop_transport=launcher.world.hop_transport(),
    )


def _kill_group(group: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, signal.SIGKILL)


# -- whole-tree teardown -------------------------------------------------------------------------


def test_launch_timeout_kills_the_whole_chromium_group_and_is_not_retried(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    launcher.launch_hangs = True
    stalled = client(launcher, tmp_path)
    with pytest.raises(BrowserUnavailableError, match="launch timed out after 1s"):
        stalled.get(URL)
    # One attempt: under memory pressure every retry would add a browser.
    assert len(launcher.world.launch_attempts) == 1
    (group,) = launcher.chromium_groups
    assert wait_until_dead(group) == []  # Chromium and its helper, not only the driver
    assert launcher.drivers[0].wait(timeout=5) is not None
    stalled.close()

    # The slot and this process's browser claim were released: the next launch works.
    launcher.launch_hangs = False
    with client(launcher, tmp_path) as fresh:
        assert "monetary policy" in fresh.get(URL).text


def test_failure_after_launch_leaves_no_chromium(launcher: ProcessLauncher, tmp_path: Path) -> None:
    launcher.context_error = "Target page, context or browser has been closed"
    with client(launcher, tmp_path) as broken, pytest.raises(BrowserUnavailableError):
        broken.get(URL)
    (group,) = launcher.chromium_groups
    assert wait_until_dead(group) == []


@pytest.mark.parametrize("hangs", [True, False], ids=["launch-hangs", "launch-fails"])
def test_a_driver_lost_mid_launch_still_leaves_no_chromium(
    launcher: ProcessLauncher, tmp_path: Path, hangs: bool
) -> None:
    """The driver dies after spawning its detached Chromium group but before ``launch``
    answers: Chromium is re-parented to launchd, so no ancestry scan from the driver finds it.
    The launch marker in Chromium's argv does."""
    launcher.driver_dies_mid_launch = True
    launcher.launch_hangs = hangs
    lost = client(launcher, tmp_path)
    with pytest.raises(BrowserUnavailableError):
        lost.get(URL)
    group = launcher.chromium_groups[0]
    assert wait_until_dead(group) == []
    (marker,) = [a for a in launcher.world.launch_attempts[0]["args"] if "mi-browser-tag" in a]
    assert marker.startswith("--mi-browser-tag=")
    lost.close()
    # Confirmed gone: the slot and this process's claim are free again.
    launcher.driver_dies_mid_launch = launcher.launch_hangs = False
    with client(launcher, tmp_path) as fresh:
        assert "monetary policy" in fresh.get(URL).text


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _slot_is_held(root: Path) -> bool:
    probe = BrowserSlot(root, BrowserLimits(max_concurrent=1, min_free_mb=0, slot_wait_seconds=0))
    try:
        probe.acquire()
    except BrowserBusyError:
        return True
    probe.release()
    return False


def test_an_unreadable_process_table_is_never_taken_for_a_dead_browser(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    broken = {"ps": False}
    clock = _Clock()

    def table() -> list:
        if broken["ps"]:
            raise subprocess.CalledProcessError(1, ["ps"])
        return process_table()

    def processes(driver_pid: int | None, **kw: object) -> BrowserProcesses:
        return BrowserProcesses(
            driver_pid,
            table=table,
            sleep=clock.sleep,
            monotonic=clock,
            **kw,  # type: ignore[arg-type]
        )

    blind = BrowserClient(
        BrowserSettings(data_root=tmp_path, delay_seconds=0, timeout_seconds=1.0, limits=NO_FLOOR),
        playwright_factory=launcher.factory,
        sleep=lambda _s: None,
        hop_transport=launcher.world.hop_transport(),
        processes=processes,
    )
    try:
        assert "monetary policy" in blind.get(URL).text
        broken["ps"] = True
        blind.close()  # cannot confirm anything is gone
        # The global slot stays held and this process launches no other browser.
        assert _slot_is_held(tmp_path)
        with pytest.raises(BrowserBusyError, match="could not be confirmed gone"):
            client(launcher, tmp_path).get(URL)
        assert len(launcher.world.launch_attempts) == 1
    finally:
        broken["ps"] = False
        launcher.cleanup()
        assert reap_quarantined()
    assert not _slot_is_held(tmp_path)
    with client(launcher, tmp_path) as fresh:
        assert "monetary policy" in fresh.get(URL).text


def _first_launch_fails_after_spawning(
    launcher: ProcessLauncher, monkeypatch: pytest.MonkeyPatch, then: Callable[[], None]
) -> None:
    """The first ``launch`` spawns Chromium (and its helper), runs ``then`` and fails with a
    generic (not a timeout) error, as a launch whose driver loses the browser does."""
    original = fake_browser_processes._Chromium.launch

    def launch(self: Any, **kwargs: Any) -> Any:
        browser = original(self, **kwargs)
        if len(launcher.chromium_groups) == 1:
            then()
            raise RuntimeError("Browser.launch: Target page, context or browser has been closed")
        return browser

    monkeypatch.setattr(fake_browser_processes._Chromium, "launch", launch)


def test_a_failed_launch_is_retried_once_its_chromium_is_gone(
    launcher: ProcessLauncher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _first_launch_fails_after_spawning(launcher, monkeypatch, then=lambda: None)
    with client(launcher, tmp_path, timeout=10.0) as retried:
        assert "monetary policy" in retried.get(URL).text
    assert len(launcher.world.launch_attempts) == 2
    # The failed attempt's Chromium and helper were gone before the retry was launched.
    assert launcher.launches_seen_alive[1] == []
    assert wait_until_dead(launcher.chromium_groups[0]) == []


def test_a_failed_launch_is_not_retried_while_its_chromium_may_still_run(
    launcher: ProcessLauncher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3: a launch attempt spawned Chromium and its helper, then failed with a generic
    error while process discovery was unavailable (``ps`` failing, e.g. unable to fork under
    memory pressure). The retry resumed the driver and launched a second Chromium next to the
    untracked first one, under the same slot. An attempt whose processes cannot be confirmed
    gone is now never retried: the launch fails, and the slot stays held (quarantine) until a
    later check confirms the tree gone."""
    blind = {"ps": False}
    clock = _Clock()

    def table() -> list:
        if blind["ps"]:
            raise subprocess.CalledProcessError(1, ["ps"])
        return process_table()

    def processes(driver_pid: int | None, **kw: object) -> BrowserProcesses:
        return BrowserProcesses(
            driver_pid,
            table=table,
            sleep=clock.sleep,
            monotonic=clock,
            **kw,  # type: ignore[arg-type]
        )

    _first_launch_fails_after_spawning(launcher, monkeypatch, then=lambda: blind.update(ps=True))
    failing = BrowserClient(
        BrowserSettings(data_root=tmp_path, delay_seconds=0, timeout_seconds=1.0, limits=NO_FLOOR),
        playwright_factory=launcher.factory,
        sleep=lambda _s: None,
        hop_transport=launcher.world.hop_transport(),
        processes=processes,
    )
    try:
        with pytest.raises(BrowserUnavailableError, match="could not be confirmed gone"):
            failing.get(URL)
        assert len(launcher.world.launch_attempts) == 1  # no second Chromium next to the first
        assert len(launcher.chromium_groups) == 1
        assert _slot_is_held(tmp_path)  # custody of the unconfirmed tree: its slot stays held
    finally:
        blind["ps"] = False
        failing.close()
        launcher.cleanup()
        assert reap_quarantined()
    assert not _slot_is_held(tmp_path)


def test_a_browser_whose_processes_cannot_be_listed_is_never_used(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    """Round 3 (advisor): with the process table unreadable right after the launch, the tree
    stayed empty and the browser was used anyway; a SIGTERM then killed only the driver, and
    Chromium was re-parented to launchd. A browser whose tree could not be recorded is now
    closed unused, and its slot stays held until the tree is confirmed gone."""
    blind = {"ps": True}
    clock = _Clock()

    def table() -> list:
        if blind["ps"]:
            raise subprocess.CalledProcessError(1, ["ps"])
        return process_table()

    unknown = BrowserClient(
        BrowserSettings(data_root=tmp_path, delay_seconds=0, timeout_seconds=1.0, limits=NO_FLOOR),
        playwright_factory=launcher.factory,
        sleep=lambda _s: None,
        hop_transport=launcher.world.hop_transport(),
        processes=lambda pid, **kw: BrowserProcesses(
            pid,
            table=table,
            sleep=clock.sleep,
            monotonic=clock,
            **kw,  # type: ignore[arg-type]
        ),
    )
    try:
        with pytest.raises(BrowserUnavailableError, match="could not be listed"):
            unknown.get(URL)
        assert launcher.world.navigations == []  # never used
        assert launcher.world.browsers[0].closed  # closed while its driver was alive
        assert _slot_is_held(tmp_path)  # not confirmed gone: custody kept
    finally:
        blind["ps"] = False
        unknown.close()
        launcher.cleanup()
        assert reap_quarantined()
    assert not _slot_is_held(tmp_path)


def test_survivors_of_sigkill_keep_their_slot_and_stay_registered(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    clock = _Clock()

    def processes(driver_pid: int | None, **kw: object) -> BrowserProcesses:
        return BrowserProcesses(
            driver_pid,
            kill=lambda _pid, _sig: None,  # e.g. an uninterruptible (stuck in the kernel) process
            killpg=lambda _pgid, _sig: None,
            sleep=clock.sleep,
            monotonic=clock,
            **kw,  # type: ignore[arg-type]
        )

    stuck = BrowserClient(
        BrowserSettings(data_root=tmp_path, delay_seconds=0, timeout_seconds=1.0, limits=NO_FLOOR),
        playwright_factory=launcher.factory,
        sleep=lambda _s: None,
        hop_transport=launcher.world.hop_transport(),
        processes=processes,
    )
    try:
        stuck.get(URL)
        (group,) = launcher.chromium_groups
        stuck.close()
        assert live_group_members(group)  # survived
        assert _slot_is_held(tmp_path)
        tree = next(iter(browser_guard._live))  # still killed on SIGTERM / at exit
        assert group in tree.groups
    finally:
        launcher.cleanup()
        assert reap_quarantined()
    assert not _slot_is_held(tmp_path) and not browser_guard._live


def test_timed_out_navigation_kills_a_wedged_browser_without_graceful_waits(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    launcher.goto_hangs = True
    launcher.close_hangs = True  # a wedged browser never answers close() either
    wedged = client(launcher, tmp_path, timeout=0.5)
    started = time.monotonic()
    with pytest.raises(httpx.TransportError, match="deadline exceeded during navigation"):
        wedged.get(URL)
    elapsed = time.monotonic() - started
    (group,) = launcher.chromium_groups
    assert wait_until_dead(group) == []
    # page/navigation allowances plus the kill, but no per-object graceful close allowance
    assert elapsed < 0.5 * 2 + 3
    wedged.close()


def test_close_verifies_that_no_browser_process_survives(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    with client(launcher, tmp_path) as healthy:
        assert "monetary policy" in healthy.get(URL).text
        (group,) = launcher.chromium_groups
        assert live_group_members(group)  # running while in use
    # The stand-in driver exits without killing Chromium (as a SIGKILLed driver does).
    assert wait_until_dead(group) == []


def test_driver_watchdog_kills_chromium_groups_before_the_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = ProcessLauncher()
    try:
        driver = launcher.spawn_driver()
        assert driver.stdin is not None and driver.stdout is not None
        driver.stdin.write("launch []\n")
        driver.stdin.flush()
        group = int(driver.stdout.readline())
        launcher.chromium_groups.append(group)
        manager = SimpleNamespace(
            _connection=SimpleNamespace(_transport=SimpleNamespace(_proc=driver))
        )
        monkeypatch.setattr(browser, "DEFAULT_TIMEOUT_SECONDS", 0.2)
        with (
            pytest.raises(BrowserUnavailableError, match="lifecycle deadline"),
            browser._driver_watchdog(manager),
        ):
            time.sleep(1.0)  # a hung driver handshake/stop
        assert driver.wait(timeout=5) is not None
        assert wait_until_dead(group) == []
    finally:
        launcher.cleanup()


_CHILD = textwrap.dedent(
    """
    import os, sys, time
    from pathlib import Path
    from mi.collectors.browser import BrowserClient, BrowserSettings
    from mi.collectors.browser_guard import BrowserLimits
    from tests.collectors.fake_browser_processes import ProcessLauncher
    from tests.collectors.test_browser import HEALTHY, URL

    launcher = ProcessLauncher()
    launcher.world.page(URL, HEALTHY)
    armed = []
    blind = []
    notes = []  # files noting every signal the browser cleanup sends ("unread-*" modes)

    def noted(kind, send):
        def signal_(target, signum):
            for path in notes:
                with open(path, "a") as out:
                    out.write(f"{kind} {target} {int(signum)}\\n")
            return send(target, signum)
        return signal_

    def table():
        # "race": right after the cleanup has read the process table, the driver starts another
        # tagged Chromium, as a launch in flight would (unless it can no longer start anything).
        import json, select, subprocess
        from mi.collectors.browser_guard import process_table
        if blind:
            # Process discovery has become unavailable (e.g. ps cannot fork) for good.
            raise subprocess.CalledProcessError(1, ["ps"])
        rows = process_table()
        if armed:
            marker = armed.pop()
            driver = launcher.drivers[0]
            driver.stdin.write("launch " + json.dumps([marker]) + "\\n")
            driver.stdin.flush()
            if select.select([driver.stdout], [], [], 2.0)[0]:
                driver.stdout.readline()
        return rows

    from mi.collectors.browser_guard import BrowserProcesses
    client = BrowserClient(
        BrowserSettings(data_root=Path(sys.argv[1]), delay_seconds=0,
                        limits=BrowserLimits(min_free_mb=0, slot_wait_seconds=0)),
        playwright_factory=launcher.factory,
        hop_transport=launcher.world.hop_transport(),
        processes=lambda pid, **kw: BrowserProcesses(
            pid, table=table, kill=noted("pid", os.kill), killpg=noted("group", os.killpg), **kw
        ),
    )

    def fetch():
        client.get(URL)
        print(launcher.chromium_groups[0], flush=True)

    if sys.argv[2] == "budget":
        from mi.ops.window import execution_budget
        with execution_budget(300):
            fetch()
            time.sleep(600)
    elif sys.argv[2] == "worker":
        # The first (and only) browser of this process starts on a worker thread.
        import threading
        worker = threading.Thread(target=fetch)
        worker.start()
        worker.join()
        time.sleep(600)
    elif sys.argv[2] == "race":
        fetch()
        marker = client._processes.marker
        print(marker, flush=True)
        armed.append(marker)
        time.sleep(600)
    elif sys.argv[2] in ("blind-launch", "nofork-orphan"):
        # SIGTERM lands while a launch is in flight (Chromium and its helper spawned, launch not
        # answered yet), so the tree was never recorded. "blind-launch": no process table can
        # be read at all any more (neither the kernel's nor ps's), through the whole SIGTERM
        # cleanup. "nofork-orphan": nothing can fork any more (so ps cannot run, as under the
        # memory pressure of 2026-11-18), and the driver itself died first (e.g. killed by the
        # OS), so Chromium is no child of it: re-parented to launchd, only its launch marker
        # still leads to it.
        import errno, os, signal, subprocess
        from tests.collectors import fake_browser_processes
        spawn = fake_browser_processes._Chromium.launch

        def refuse(*_args, **_kwargs):
            raise OSError(errno.EAGAIN, "Resource temporarily unavailable")

        def launch(self, **kwargs):
            spawn(self, **kwargs)
            if sys.argv[2] == "nofork-orphan":
                launcher.drivers[0].kill()
                launcher.drivers[0].wait()
                subprocess.Popen.__init__ = refuse
                subprocess.run = refuse
                os.fork = refuse
                os.posix_spawn = refuse
                os.posix_spawnp = refuse
            else:
                blind.append(True)
            print(launcher.chromium_groups[0], flush=True)
            print(next(a for a in kwargs["args"] if a.startswith("--mi-browser-tag=")), flush=True)
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(600)

        fake_browser_processes._Chromium.launch = launch
        fetch()
    elif sys.argv[2] in ("unread-orphan", "unread-known"):
        # The kernel cannot read the argv of the processes listed in <root>/argv-faults, as when
        # it cannot copy it under memory pressure (ENOMEM), and every signal the cleanup sends is
        # noted in <root>/signals. A tagged Chromium whose argv cannot be read is left behind by
        # a driver that died before any table showed it. "unread-orphan": SIGTERM lands while
        # that launch is in flight, so no group of this browser was ever recorded.
        # "unread-known": the browser launched (its group recorded), then the driver started a
        # second tagged Chromium (as a launch in flight would) and died.
        import json, os, signal
        from tests.collectors import fake_browser_processes
        root = Path(sys.argv[1])
        faults = root / "argv-faults"
        fake_browser_processes.fail_argv_reads(lambda: fake_browser_processes.listed_pids(faults))

        def leave_behind(group, marker, driver):
            for _ in range(250):  # its helper has started
                if len(fake_browser_processes.live_group_members(group)) >= 2:
                    break
                time.sleep(0.02)
            driver.kill()
            driver.wait()
            with open(faults, "a") as out:
                out.write(f"{group}\\n")
            print(group, flush=True)
            print(marker, flush=True)
            print(driver.pid, flush=True)
            notes.append(root / "signals")
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(600)

        if sys.argv[2] == "unread-orphan":
            spawn = fake_browser_processes._Chromium.launch

            def launch(self, **kwargs):
                spawn(self, **kwargs)
                print(launcher.chromium_groups[0], flush=True)
                marker = next(a for a in kwargs["args"] if a.startswith("--mi-browser-tag="))
                leave_behind(launcher.chromium_groups[0], marker, launcher.drivers[0])

            fake_browser_processes._Chromium.launch = launch
            fetch()
        else:
            fetch()
            marker = client._processes.marker
            driver = launcher.drivers[0]
            driver.stdin.write("launch " + json.dumps([marker]) + "\\n")
            driver.stdin.flush()
            leave_behind(int(driver.stdout.readline()), marker, driver)
    elif sys.argv[2] == "locked":
        # SIGTERM arrives while the main thread is inside a browser_guard critical section.
        import os, signal
        from mi.collectors import browser_guard
        fetch()
        with browser_guard._live_lock:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(600)
    else:
        fetch()
        time.sleep(600)
    """
)


def _child(tmp_path: Path, mode: str) -> tuple[subprocess.Popen, int]:
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(tmp_path), mode],
        cwd=REPO,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "MI_BROWSER_MIN_FREE_MB": "0"},
    )
    assert proc.stdout is not None
    line = proc.stdout.readline()
    assert line.strip().isdigit(), "the child process failed to launch its fake browser"
    return proc, int(line)


def test_sigterm_kills_the_browser_tree_and_keeps_the_default_exit(tmp_path: Path) -> None:
    proc, group = _child(tmp_path, "plain")
    try:
        assert live_group_members(group)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == -signal.SIGTERM  # the default action still applies
        assert wait_until_dead(group) == []
    finally:
        proc.kill()
        _kill_group(group)


@pytest.mark.parametrize("mode", ["worker", "locked"])
def test_sigterm_cleanup_covers_worker_threads_and_cannot_deadlock(
    tmp_path: Path, mode: str
) -> None:
    """``worker``: the process's first browser started on a worker thread, where no signal
    handler can be installed. ``locked``: SIGTERM lands while the main thread holds the lock
    the handler needs. Either way the tree dies and the default exit still applies."""
    proc, group = _child(tmp_path, mode)
    try:
        assert live_group_members(group) or mode == "locked"
        if mode == "worker":
            proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == -signal.SIGTERM
        assert wait_until_dead(group) == []
    finally:
        proc.kill()
        _kill_group(group)


def _tagged(marker: str) -> list[int]:
    """Live (non-zombie) processes whose argv carries ``marker``."""
    out = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,stat=,command="], capture_output=True, text=True, check=True
    ).stdout
    found = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and not parts[1].startswith("Z") and marker in parts[2].split():
            found.append(int(parts[0]))
    return found


def test_sigterm_during_a_launch_leaves_no_chromium(tmp_path: Path) -> None:
    """Round 2: the SIGTERM cleanup read the process table once, killed what it found and the
    driver, then the default action ended the process (freeing its slot). A Chromium the
    driver started right after that read (a launch in flight) survived. The driver is now
    stopped before the tree is read, so nothing new can start while it is killed."""
    proc, group = _child(tmp_path, "race")
    assert proc.stdout is not None
    marker = proc.stdout.readline().strip()
    assert marker.startswith("--mi-browser-tag=")
    try:
        assert live_group_members(group)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == -signal.SIGTERM  # the default action still applies
        assert wait_until_dead(group) == []
        deadline = time.monotonic() + 5
        while _tagged(marker) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _tagged(marker) == []  # no tagged Chromium of that process survived it
    finally:
        proc.kill()
        _kill_group(group)
        for pid in _tagged(marker):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(pid), signal.SIGKILL)


def _unreadable_table() -> list:
    raise subprocess.CalledProcessError(1, ["ps"])


def test_sigterm_during_a_launch_with_ps_unreadable_leaves_no_chromium(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    """Round 3 supplement: SIGTERM landed while a launch was in flight (Chromium and its helper
    spawned, ``launch`` not answered) just as ``ps`` became unreadable for good, as under the
    memory pressure of 2026-11-18. No table had shown Chromium's group yet, so the handler
    killed only the driver and exited, and Chromium ran on until the slot's next holder reaped
    it. Chromium is still the stopped driver's child: the cleanup now asks the kernel for the
    driver's children directly (no ``ps``, no fork) and kills their groups before the default
    exit. (Since round 4 the process table itself is read from the kernel, ``ps`` being only
    its fallback; here no table can be read at all, the kernel's included.)"""
    proc, group = _child(tmp_path, "blind-launch")
    try:
        assert proc.wait(timeout=30) == -signal.SIGTERM  # the default action still applies
        assert wait_until_dead(group) == []  # Chromium and its helper died with the process
        # Nothing could be confirmed without a table: the slot keeps its record, and its next
        # holder finds nothing left and launches.
        record = tmp_path / "browser-tmp" / "slots" / "slot-0.tree"
        assert record.is_file()
        with client(launcher, tmp_path, timeout=10.0) as fresh:
            assert "monetary policy" in fresh.get(URL).text
        assert not record.exists()
    finally:
        proc.kill()
        _kill_group(group)


def test_sigterm_with_its_driver_dead_and_ps_unable_to_fork_leaves_no_chromium(
    tmp_path: Path,
) -> None:
    """Round 4: SIGTERM landed during a launch whose driver had already died (Chromium
    re-parented to launchd, so only its launch marker leads to it) while ``ps`` could not run
    (no fork possible, as under the memory pressure of 2026-11-18). Without a ``ps`` table and
    without a driver to ask for its children, the cleanup found no Chromium group, the handler
    exited, and Chromium and its helper ran on until the slot's next holder, if any, reaped
    them. The process table, argv included, is now read from the kernel itself (no ``ps``, no
    fork): the marker finds them, and they die with the process, no later slot holder needed."""
    proc, group = _child(tmp_path, "nofork-orphan")
    try:
        assert proc.stdout is not None
        marker = proc.stdout.readline().strip()
        assert marker.startswith("--mi-browser-tag=")
        assert proc.wait(timeout=30) == -signal.SIGTERM  # the default action still applies
        assert wait_until_dead(group) == []  # Chromium and its helper died with the process
        assert _tagged(marker) == []
    finally:
        proc.kill()
        _kill_group(group)


def _bystander() -> subprocess.Popen:
    """A test-owned process unrelated to any browser, in a session of its own."""
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)", "--not-a-browser"],
        start_new_session=True,
    )


def _untouched(proc: subprocess.Popen) -> bool:
    """Still running, and not stopped: no SIGKILL or SIGSTOP reached it."""
    if proc.poll() is not None:
        return False
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(proc.pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("T")


def _noting(sent: list[tuple[str, int, int]]) -> Callable[..., BrowserProcesses]:
    """``BrowserProcesses`` that note every signal they send, as (kind, target, signal)."""

    def kill(pid: int, sig: int) -> None:
        sent.append(("pid", pid, sig))
        os.kill(pid, sig)

    def killpg(pgid: int, sig: int) -> None:
        sent.append(("group", pgid, sig))
        os.killpg(pgid, sig)

    return lambda pid, **kw: BrowserProcesses(pid, kill=kill, killpg=killpg, **kw)


def _noted(path: Path) -> set[tuple[str, int]]:
    """(kind, target) of every signal a child's browser cleanup noted in ``path``."""
    if not path.exists():
        return set()
    return {(line.split()[0], int(line.split()[1])) for line in path.read_text().splitlines()}


@pytest.mark.parametrize("mode", ["unread-orphan", "unread-known"])
def test_sigterm_and_the_slot_s_next_holder_never_take_an_unreadable_argv_for_a_gone_browser(
    launcher: ProcessLauncher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Round 5: the kernel can fail to copy a live process's argv (``KERN_PROCARGS2`` returning
    ``ENOMEM``/``EIO`` on macOS, a ``/proc/<pid>/cmdline`` read on Linux) under the memory
    pressure of 2026-11-18. The listing turned that into an empty command (macOS) or dropped
    the process (Linux), and still passed its self-check. A tagged Chromium whose driver died
    before any table showed its group ("unread-orphan": a launch that SIGTERM interrupted;
    "unread-known": a second Chromium next to a browser whose group was recorded) was then lost:
    the SIGTERM cleanup took the empty marker search for proof it was gone, and so did the slot's
    next holder, which deleted the slot's record and launched another Chromium next to it. An
    unreadable argv now leaves the tree unknown, never gone: the record stays and the slot stays
    taken until that process reads again, when its marker leads to it and it is killed first.
    Nothing unidentified is ever signalled: a bystander whose argv cannot be read either stays
    untouched throughout."""
    faults = tmp_path / "argv-faults"
    record = tmp_path / "browser-tmp" / "slots" / "slot-0.tree"
    bystander = _bystander()
    proc: subprocess.Popen | None = None
    groups: list[int] = []  # the child's Chromium groups (each its own session): test-owned
    try:
        faults.write_text(f"{bystander.pid}\n")
        proc, first = _child(tmp_path, mode)
        groups.append(first)
        assert proc.stdout is not None
        left = int(proc.stdout.readline())  # the tagged Chromium whose argv cannot be read
        groups.append(left)
        marker = proc.stdout.readline().strip()
        driver = int(proc.stdout.readline())
        assert marker.startswith("--mi-browser-tag=")
        assert proc.wait(timeout=60) == -signal.SIGTERM  # the default action still applies
        if mode == "unread-known":
            assert left != first
            assert wait_until_dead(first) == []  # the recorded group died with the process
        # The left-behind Chromium (and its helper) could not be identified: never signalled,
        assert len(live_group_members(left)) == 2
        known = {("group", first)} if mode == "unread-known" else set()
        assert _noted(tmp_path / "signals") <= {("pid", driver)} | known
        # and never confirmed gone either: the slot keeps its record.
        assert record.is_file() and marker in record.read_text()

        fake_browser_processes.fail_argv_reads(
            lambda: fake_browser_processes.listed_pids(faults), monkeypatch.setattr
        )
        sent: list[tuple[str, int, int]] = []
        alive_at_launch: list[list[int]] = []
        launch = fake_browser_processes._Chromium.launch

        def watched(self: Any, **kwargs: Any) -> Any:
            alive_at_launch.append(live_group_members(left))
            return launch(self, **kwargs)

        monkeypatch.setattr(fake_browser_processes._Chromium, "launch", watched)

        def next_holder() -> BrowserClient:
            return BrowserClient(
                BrowserSettings(
                    data_root=tmp_path, delay_seconds=0, timeout_seconds=10.0, limits=NO_FLOOR
                ),
                playwright_factory=launcher.factory,
                sleep=lambda _s: None,
                hop_transport=launcher.world.hop_transport(),
                processes=_noting(sent),
            )

        # A next holder that cannot read every argv cannot tell that browser gone, so it
        # launches nothing: with the bystander's argv unreadable too, or with only the
        # left-behind Chromium's.
        for unread in ({bystander.pid, left}, {left}):
            faults.write_text("".join(f"{pid}\n" for pid in unread))
            blocked = next_holder()
            with pytest.raises(BrowserBusyError, match="left running"):
                blocked.get(URL)
            blocked.close()
            assert launcher.world.launch_attempts == [] and alive_at_launch == []
            assert len(live_group_members(left)) == 2 and record.is_file()
        assert sent == []  # nothing was signalled on a guess

        # Once its argv reads again, its marker leads to it: it dies before anything launches.
        faults.write_text("")
        with next_holder() as recovered:
            assert "monetary policy" in recovered.get(URL).text
        assert alive_at_launch == [[]]
        assert wait_until_dead(left) == []
        assert not record.exists()
        targets = {(kind, target) for kind, target, _sig in sent}
        assert ("group", left) in targets
        ours = {("group", g) for g in launcher.chromium_groups}
        ours |= {("pid", d.pid) for d in launcher.drivers}
        assert targets <= {("group", left)} | ours
        assert _untouched(bystander)
    finally:
        if proc is not None:
            proc.kill()
            proc.wait()
        for group in groups:
            _kill_group(group)
        bystander.kill()
        bystander.wait()


def test_a_driver_lost_mid_launch_with_its_chromium_argv_unreadable_keeps_custody(
    launcher: ProcessLauncher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 5, within the process: the driver dies right after spawning Chromium, before
    ``launch`` answers, and Chromium's argv cannot be read from then on. The failed attempt was
    taken for gone, retried, and the client closed as if Chromium were gone, freeing its global
    slot while it ran on. Now that attempt cannot be confirmed gone: it is not retried, and the
    tree stays in custody (its slot held, this process launching nothing else) until its argv
    reads again; it is then reaped by its marker. Only identified processes are signalled."""
    monkeypatch.setattr(browser_guard, "UNREAD_RETRY_SECONDS", 0.0, raising=False)
    faults: set[int] = set()
    fake_browser_processes.fail_argv_reads(lambda: faults, monkeypatch.setattr)
    bystander = _bystander()
    faults.add(bystander.pid)
    launcher.driver_dies_mid_launch = True
    spawn = fake_browser_processes._Chromium.launch

    def launch(self: Any, **kwargs: Any) -> Any:
        try:
            return spawn(self, **kwargs)
        finally:
            faults.update(launcher.chromium_groups)  # its argv cannot be read from now on

    monkeypatch.setattr(fake_browser_processes._Chromium, "launch", launch)
    sent: list[tuple[str, int, int]] = []
    clock = _Clock()
    noting = _noting(sent)
    lost = BrowserClient(
        BrowserSettings(data_root=tmp_path, delay_seconds=0, timeout_seconds=1.0, limits=NO_FLOOR),
        playwright_factory=launcher.factory,
        sleep=lambda _s: None,
        hop_transport=launcher.world.hop_transport(),
        # each confirmation poll advances the clock by 1s: the bounded waits end after a few
        processes=lambda pid, **kw: noting(
            pid, sleep=lambda _s: clock.sleep(1.0), monotonic=clock, **kw
        ),
    )
    try:
        with pytest.raises(BrowserUnavailableError, match="could not be confirmed gone"):
            lost.get(URL)
        (group,) = launcher.chromium_groups
        driver = launcher.drivers[0].pid
        assert len(launcher.world.launch_attempts) == 1  # no second Chromium next to it
        assert len(live_group_members(group)) == 2  # running on, unidentified
        assert _slot_is_held(tmp_path)  # custody: its slot stays held
        assert not reap_quarantined()
        other = client(launcher, tmp_path)
        with pytest.raises(BrowserBusyError, match="could not be confirmed gone"):
            other.get(URL)  # and this process launches nothing else meanwhile
        other.close()
        assert {(kind, target) for kind, target, _sig in sent} <= {("pid", driver)}

        faults.discard(group)  # its argv reads again: its marker leads to it, and it is killed
        assert not reap_quarantined()  # the bystander's argv, still unreadable, may carry it too
        assert wait_until_dead(group) == []
        assert _slot_is_held(tmp_path)
        faults.clear()
        assert reap_quarantined()
        assert not _slot_is_held(tmp_path)
        assert {(kind, target) for kind, target, _sig in sent} <= {
            ("pid", driver),
            ("group", group),
        }
        assert ("group", group) in {(kind, target) for kind, target, _sig in sent}
        assert _untouched(bystander)
    finally:
        faults.clear()
        lost.close()
        launcher.cleanup()
        reap_quarantined()
        bystander.kill()
        bystander.wait()


def test_a_process_whose_argv_cannot_be_read_leaves_a_marked_tree_unknown_never_gone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Round 5: a listed process whose argv could not be read (``None``) may carry the launch
    marker. While one runs outside the recorded tree, a marked tree is not reported gone (nor
    alive): it is unknown, and nothing but what is identified is ever signalled. One inside the
    tree anyway, this process, the driver or a kernel process (group 0) leaves it known, and so
    does any process for a tree without a marker."""
    marker = "--mi-browser-tag=4242-" + "c" * 24
    me, own = os.getpid(), os.getpgrp()
    rows: list[browser_guard.ProcessRow] = [
        (me, os.getppid(), own, None),
        (400, me, own, None),  # the driver
        (500, 1, 500, None),  # Chromium, re-parented to launchd: its argv cannot be read
        (501, 500, 500, "/chromium --type=renderer"),
        (600, 1, 600, "/unrelated --daemon"),
        (2, 0, 0, None),  # a kernel process
    ]
    sent: list[tuple[str, int, int]] = []
    tree = BrowserProcesses(
        400,
        marker=marker,
        table=lambda: list(rows),
        kill=lambda pid, sig: sent.append(("pid", pid, sig)),
        killpg=lambda pgid, sig: sent.append(("group", pgid, sig)),
        sleep=lambda _s: None,
    )
    assert tree.alive() is None
    assert not tree.ensure_gone(wait_seconds=0)
    assert "the argv of 1 process(es) could not be read" in caplog.text
    assert {target for _kind, target, _sig in sent} == {400}  # the driver only
    assert not tree.groups and not tree.pids

    rows[2] = (500, 1, 500, f"/chromium --no-sandbox {marker}")  # it reads again
    rows.append((700, 1, 700, None))  # another process whose argv cannot be read
    assert tree.alive() is None  # still unknown: that one may carry the marker as well
    rows[-1] = (700, 1, 700, "/bin/sleep 5")
    assert tree.alive() == {400, 500, 501}
    rows[3] = (501, 500, 500, None)  # a member of a recorded group: part of the tree anyway
    assert tree.alive() == {400, 500, 501}

    unmarked = BrowserProcesses(400, table=lambda: list(rows))  # e.g. the driver watchdog's
    rows[4] = (600, 1, 600, None)
    assert unmarked.alive() == {400}  # no marker to look for: an argv never matters
    assert tree.alive() is None


def test_the_kernel_lists_a_live_process_whose_argv_cannot_be_read_with_no_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 5: a failed argv read (the kernel could not copy it, under memory pressure) became
    an empty command on macOS and dropped the process on Linux, and the listing passed its
    self-check all the same. Such a process is now listed, parent and group read as usual, with
    no command (``None``): unknown, never a process without the marker. A process whose argv
    read fails once (it was mid-exec, say) is asked again within the same listing, and reads."""
    marker = browser_guard.new_launch_marker()
    stand_in = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", marker], start_new_session=True
    )

    class FailOnce:
        def __init__(self) -> None:
            self.left = 1

        def __contains__(self, pid: object) -> bool:
            if pid == stand_in.pid and self.left:
                self.left -= 1
                return True
            return False

    try:
        failing: Any = {stand_in.pid}
        fake_browser_processes.fail_argv_reads(lambda: failing, monkeypatch.setattr)
        _refuse_forks(monkeypatch)  # from the kernel: ps is never asked
        rows = {row[0]: row for row in browser_guard.process_table()}
        assert rows[stand_in.pid] == (stand_in.pid, os.getpid(), stand_in.pid, None)
        assert rows[os.getpid()][3]  # every other argv still reads
        failing = FailOnce()
        rows = {row[0]: row for row in browser_guard.process_table()}
        assert failing.left == 0
        command = rows[stand_in.pid][3]
        assert command is not None and marker in command.split()
    finally:
        monkeypatch.undo()
        _kill_group(stand_in.pid)  # its own session: test-owned
        stand_in.wait()


def test_the_macos_argv_reader_never_takes_a_failed_read_for_an_empty_argv() -> None:
    """Round 5: a failed ``KERN_PROCARGS2`` read returned an empty command, which no marker
    matched. It is now ``None``, and so is a reply with no readable argv in it."""
    import ctypes

    replies: list[bytes | None] = [None, b"", b"\x01\x00", (1).to_bytes(4, sys.byteorder) + b"/x"]

    class Libc:
        @staticmethod
        def sysctl(mib: Any, count: int, buffer: Any, size: Any, _new: Any, _len: int) -> int:
            reply = replies.pop(0)
            if reply is None:
                ctypes.set_errno(errno.ENOMEM)  # the kernel could not copy it
                return -1
            ctypes.memmove(buffer, reply, len(reply))
            size._obj.value = len(reply)
            return 0

    buffer = ctypes.create_string_buffer(4096)
    for _ in range(4):
        assert browser_guard._darwin_command(Libc(), 4242, buffer) is None


# Where a fake process's argv area starts: off a page boundary, like the strings Linux puts at
# the top of a new process's stack.
_ARG_START = 0x7FFC_4000_0000 + 0x2A8


def _linux_stat(pid: int, stat: str, area: tuple[int, int, int, int] = (0, 0, 0, 0)) -> str:
    """``/proc/<pid>/stat`` as Linux writes it: ``stat`` is fields 2-5, "(comm) state ppid pgrp",
    ``area`` fields 48-51 (arg_start, arg_end, env_start, env_end), which Linux shows as 0 to a
    reader that may not ptrace-read the process."""
    return " ".join([str(pid), stat, *["0"] * 42, *map(str, area), "0"])


def _linux_proc(
    root: Path,
    pid: int,
    stat: str,
    cmdline: bytes | None,
    uid: int,
    *,
    argv: int | None = None,
    arg_start: int = _ARG_START,
    env: int = 64,
    gid: int | None = None,
) -> Path:
    """A fake ``/proc/<pid>``; ``cmdline=None``: a directory there, so reading it fails. Its
    ``stat`` shows an argv area of ``argv`` bytes from ``arg_start`` (by default all of
    ``cmdline``, i.e. it was read whole; 0: none shown), followed by ``env`` bytes of environment,
    its ``status`` the ids ``uid``/``gid``."""
    entry = root / str(pid)
    entry.mkdir()
    gid = os.getegid() if gid is None else gid
    (entry / "status").write_text(
        f"Name:\tx\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nGid:\t{gid}\t{gid}\t{gid}\t{gid}\n"
    )
    size = len(cmdline or b"") if argv is None else argv
    end = arg_start + size
    area = (arg_start, end, end, end + env) if size else (0, 0, 0, 0)
    (entry / "stat").write_text(_linux_stat(pid, stat, area))
    if cmdline is None:
        (entry / "cmdline").mkdir()
    else:
        (entry / "cmdline").write_bytes(cmdline)
    return entry


def test_the_linux_listing_keeps_a_live_process_whose_argv_it_could_not_read(
    tmp_path: Path,
) -> None:
    """Round 5: a live process whose ``cmdline`` could not be read was dropped as if it had
    exited, and one whose argv read empty (the kernel shows none while it cannot copy it, or
    while a process is set up or torn down) was listed as having no marker. Both are now listed
    with no command (``None``); only a kernel thread (group 0) has an empty one. A live process
    whose ``status`` or ``stat`` cannot be read leaves no table at all."""
    uid = os.getuid()
    tag = "--mi-browser-tag=1-" + "a" * 24
    _linux_proc(tmp_path, 500, "(chrome) S 1 500", None, uid)  # reading cmdline fails
    _linux_proc(tmp_path, 501, "(chrome) S 500 500", b"/opt/chrome\0--type=renderer\0", uid)
    _linux_proc(tmp_path, 502, "(chrome) R 1 502", b"", uid)  # no argv shown: not readable
    _linux_proc(tmp_path, 2, "(kthreadd) S 0 0", b"", uid)  # a kernel thread (e.g. as root)
    _linux_proc(tmp_path, 503, "(chrome) S 1 503", b"/opt/chrome\0" + tag.encode() + b"\0", uid)
    assert sorted(browser_guard._linux_process_table(str(tmp_path))) == [
        (2, 0, 0, ""),
        (500, 1, 500, None),
        (501, 500, 500, "/opt/chrome --type=renderer"),
        (502, 1, 502, None),
        (503, 1, 503, f"/opt/chrome {tag}"),
    ]
    (tmp_path / "501" / "status").unlink()
    (tmp_path / "501" / "status").mkdir()  # its owner cannot be read: it could be anything
    with pytest.raises(OSError, match="could not be read"):
        browser_guard._linux_process_table(str(tmp_path))


def test_the_linux_listing_tells_an_exited_or_hidden_process_from_an_unreadable_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only ``ENOENT``/``ESRCH`` (exited) and ``EPERM`` (hidden from us by ``hidepid=1``, as
    ``hidepid=2`` hides it from the listing itself) leave a process out. Any other failure
    (``ENOMEM``) is asked again within the listing: one that reads then is listed, an argv that
    does not is ``None``, and a ``status`` that does not leaves no table."""
    monkeypatch.setattr(browser_guard, "UNREAD_RETRY_SECONDS", 0.0)
    uid = os.getuid()
    for pid in (500, 501, 502, 503, 504):
        _linux_proc(tmp_path, pid, f"(x) S 1 {pid}", f"/bin/x{pid}\0".encode(), uid)
    errors: dict[str, list[int]] = {
        "500/cmdline": [errno.ENOMEM] * 9,  # never reads
        "501/status": [errno.ENOMEM],  # reads when asked again
        "502/status": [errno.EPERM],  # hidepid=1
        "503/cmdline": [errno.ESRCH],  # exited before its argv was read
    }
    read = browser_guard._proc_read

    def proc_read(path: str, *size: int) -> bytes:
        key = "/".join(Path(path).parts[-2:])
        if errors.get(key):
            code = errors[key].pop(0)
            raise OSError(code, os.strerror(code), path)
        return read(path, *size)

    monkeypatch.setattr(browser_guard, "_proc_read", proc_read)
    fake_browser_processes.fail_argv_reads(lambda: {504}, monkeypatch.setattr, platform="linux")
    assert sorted(browser_guard._linux_process_table(str(tmp_path))) == [
        (500, 1, 500, None),
        (501, 1, 501, "/bin/x501"),
        (504, 1, 504, None),
    ]
    errors["501/status"] = [errno.ENOMEM] * 9
    with pytest.raises(browser_guard.ProcessListingIncomplete):
        browser_guard._linux_process_table(str(tmp_path))


def _argv(*args: str) -> bytes:
    """An argv area as Linux lays it out: each argument NUL-ended."""
    return b"".join(arg.encode() + b"\0" for arg in args)


def _ending_on_a_page(part: bytes) -> int:
    """An ``arg_start`` for which a read of ``part`` ends where a page of the process begins."""
    return 0x7FFC_4000 * mmap.PAGESIZE - len(part)


def test_the_linux_listing_never_takes_an_argv_cut_short_for_a_whole_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 6: when Linux cannot copy a later page of a process's argv (under memory pressure),
    ``/proc/<pid>/cmdline`` returns the part before it, which can end on an argument boundary,
    its NUL included. That part was listed as the whole argv, without the launch marker it cut
    off. The argv area ``stat`` shows (fields 48-51) tells now: a read short of it is no command
    (``None``: unknown), NUL-ended or not, ``argv[0]`` alone included (a cut ends on a page
    boundary of the process); so is a read made while the process exec'd (its area moved)."""
    monkeypatch.setattr(browser_guard, "UNREAD_RETRY_SECONDS", 0.0)
    uid = os.getuid()
    tag = "--mi-browser-tag=1-" + "a" * 24
    argv = _argv("/opt/chrome", "--no-sandbox", tag, "--remote-debugging-pipe")
    whole = f"/opt/chrome --no-sandbox {tag} --remote-debugging-pipe"
    cut = {
        501: _argv("/opt/chrome", "--no-sandbox"),  # on the argument boundary before the marker
        502: _argv("/opt/chrome"),  # argv[0] alone
        503: _argv("/opt/chrome", "--no-sandbox") + tag[:9].encode(),  # within the marker
    }
    _linux_proc(tmp_path, 500, "(chrome) S 1 500", argv, uid)
    for pid, part in cut.items():
        start = _ending_on_a_page(part)
        _linux_proc(
            tmp_path, pid, f"(chrome) S 1 {pid}", part, uid, argv=len(argv), arg_start=start
        )
    assert sorted(browser_guard._linux_process_table(str(tmp_path))) == [
        (500, 1, 500, whole),
        (501, 1, 501, None),
        (502, 1, 502, None),
        (503, 1, 503, None),
    ]
    for pid in cut:
        (tmp_path / str(pid) / "cmdline").write_bytes(argv)  # the page reads again
    assert {row[3] for row in browser_guard._linux_process_table(str(tmp_path))} == {whole}

    read = browser_guard._proc_read
    stat = tmp_path / "500" / "stat"
    elsewhere = _ARG_START + 7 * mmap.PAGESIZE
    moved = (elsewhere, elsewhere + len(argv), elsewhere + len(argv), elsewhere + len(argv) + 64)

    def exec_while_read(path: str, *size: int) -> bytes:
        data = read(path, *size)
        if Path(path).parts[-2:] == ("500", "cmdline"):
            stat.write_text(_linux_stat(500, "(chrome) S 1 500", moved))  # it exec'd
        return data

    monkeypatch.setattr(browser_guard, "_proc_read", exec_while_read)
    assert browser_guard._linux_row(str(tmp_path), 500, uid) == (500, 1, 500, None)
    monkeypatch.setattr(browser_guard, "_proc_read", read)
    assert browser_guard._linux_row(str(tmp_path), 500, uid) == (500, 1, 500, whole)


def test_the_linux_listing_still_reads_titles_and_argv_it_is_not_shown_the_area_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 6, what reading an argv only once ``stat`` shows it whole leaves readable. A process
    that wrote a title over its argv (setproctitle) is shown up to the title's NUL, at most a
    page: a padded title (systemd, Node's ``process.title``) or a longer one (Chromium, when its
    executable's path is longer than its ``argv[0]``) reads as before, and so does a shorter one
    (Chromium launched through a wrapper, Perl's ``$0``) unless it ends on a page boundary of the
    process, where a cut ends too. A title the kernel cuts at a page is unknown: the rest of it is
    never shown. Linux hides the argv area from a reader that may not ptrace-read the process: one
    with other credentials or not dumpable (``(sd-pam)``, an sshd session) cannot be a browser we
    launched and reads as before; one with our credentials, still dumpable, is unknown."""
    monkeypatch.setattr(browser_guard, "UNREAD_RETRY_SECONDS", 0.0)
    uid, page = os.getuid(), mmap.PAGESIZE
    tag = "--mi-browser-tag=1-" + "b" * 24
    longer = f"/opt/chromium/chrome --no-sandbox {tag}".encode() + b"\0"
    padded = b"systemd-user\0" + b"\0" * 40
    shorter = f"/opt/google/chrome/chrome --no-sandbox {tag}".encode() + b"\0"
    wrapped = len(_argv("/usr/bin/google-chrome-stable", "--no-sandbox", tag))
    _linux_proc(tmp_path, 600, "(chrome) S 1 600", longer, uid, argv=len(_argv("chrome", tag)))
    _linux_proc(tmp_path, 601, "(systemd) S 1 601", padded, uid)
    _linux_proc(tmp_path, 602, "(chrome) S 1 602", shorter, uid, argv=wrapped)
    start = _ending_on_a_page(shorter)
    _linux_proc(tmp_path, 603, "(chrome) S 1 603", shorter, uid, argv=wrapped, arg_start=start)
    _linux_proc(tmp_path, 604, "(chrome) S 1 604", b"x" * page, uid, argv=16, env=2 * page)
    _linux_proc(tmp_path, 605, "((sd-pam)) S 1 605", b"(sd-pam)\0", uid, argv=0)
    setgid = os.getegid() + 1  # e.g. an ssh-agent installed setgid
    _linux_proc(tmp_path, 606, "(ssh-agent) S 1 606", _argv("ssh-agent"), uid, argv=0, gid=setgid)
    _linux_proc(tmp_path, 607, "(chrome) S 1 607", _argv("/opt/chrome", tag), uid, argv=0)
    owner = browser_guard._proc_owner
    not_dumpable = str(tmp_path / "605" / "stat")
    monkeypatch.setattr(
        browser_guard, "_proc_owner", lambda path: 0 if path == not_dumpable else owner(path)
    )
    assert sorted(browser_guard._linux_process_table(str(tmp_path))) == [
        (600, 1, 600, f"/opt/chromium/chrome --no-sandbox {tag}"),
        (601, 1, 601, "systemd-user"),
        (602, 1, 602, f"/opt/google/chrome/chrome --no-sandbox {tag}"),
        (603, 1, 603, None),
        (604, 1, 604, None),
        (605, 1, 605, "(sd-pam)"),
        (606, 1, 606, "ssh-agent"),
        (607, 1, 607, None),
    ]


def test_a_cut_linux_argv_never_lets_a_browser_left_running_pass_for_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 6: a browser left running by a process that ended (its driver gone before its
    group was recorded) is found by its launch marker alone. When Linux could not copy the page
    of its argv holding the marker, ``cmdline`` read the part before it, ending on an argument
    boundary with its NUL, and the slot's next holder took the browser for gone, removed the
    slot's record and launched another. Now the slot stays taken (its record kept) and nothing is
    signalled; once the argv reads whole, the browser's group is killed, and only then is the slot
    released. A fake ``/proc`` and recorded signals: no process is launched or signalled."""
    monkeypatch.setattr(browser_guard, "UNREAD_RETRY_SECONDS", 0.0)
    proc = tmp_path / "proc"
    proc.mkdir()
    uid, pid = os.getuid(), 424242
    marker = browser_guard.new_launch_marker()
    argv = _argv("/opt/chrome", "--no-sandbox", marker, "--remote-debugging-pipe")
    sent: list[tuple[str, int, int]] = []

    def kill(target: int, sig: int) -> None:
        sent.append(("pid", target, sig))

    def killpg(group: int, sig: int) -> None:
        sent.append(("group", group, sig))
        if sig == signal.SIGKILL:
            shutil.rmtree(proc / str(group))  # the fake browser goes with its group

    def processes(driver_pid: int | None, **kw: Any) -> BrowserProcesses:
        return BrowserProcesses(
            driver_pid,
            table=lambda: browser_guard._linux_process_table(str(proc)),
            kill=kill,
            killpg=killpg,
            sleep=lambda _s: None,
            **kw,
        )

    slot = BrowserSlot(tmp_path, NO_FLOOR, processes=processes)
    record = tmp_path / "slot-0.tree"
    record.write_text(json.dumps({"marker": marker, "pid": 4242}))
    for part in (_argv("/opt/chrome", "--no-sandbox"), _argv("/opt/chrome")):
        start = _ending_on_a_page(part)
        entry = _linux_proc(
            proc, pid, f"(chrome) S 1 {pid}", part, uid, argv=len(argv), arg_start=start
        )
        assert not slot._reap_left_behind(record, 0)
        assert record.is_file() and not sent
        shutil.rmtree(entry)
    _linux_proc(proc, pid, f"(chrome) S 1 {pid}", argv, uid)  # the page reads again
    assert slot._reap_left_behind(record, 1.0)
    assert not record.exists()
    assert sent == [("group", pid, signal.SIGSTOP), ("group", pid, signal.SIGKILL)]


def _blanked_by_chromium(argv: bytes) -> dict[str, bytes]:
    """What ``/proc/<pid>/cmdline`` shows of the argv area holding ``argv`` while Chromium's title
    rewrite at startup (``setproctitle`` in base/process/set_process_title_linux.cc) has blanked
    it, each read whole: the area zeroed but for its last byte, as Linux 5.3+ and 4.18-5.2 show
    it (Chromium then reads its own ``cmdline``, probing for a 4.18-5.2 bug), and the area all
    zeroed (before that probe, and again before the title is written)."""
    return {
        "probe-5.3+": b"\0",
        "probe-4.18-5.2": b"\0" * (len(argv) - 1) + b".\0",
        "zeroed": b"\0" * len(argv),
    }


def _title(argv: bytes) -> bytes:
    """The title Chromium writes over ``argv`` (its executable's path being ``argv[0]``): the
    arguments joined by spaces, NUL-ended."""
    return argv[:-1].replace(b"\0", b" ") + b"\0"


def test_the_linux_listing_never_takes_an_argv_blanked_by_a_title_rewrite_for_a_whole_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 7: every Chromium on Linux rewrites its process title at startup. It zeroes its argv
    area, sets only the area's last byte and reads its own ``cmdline`` (a probe for a Linux
    4.18-5.2 bug), zeroes the area again, and only then writes the title, its argv joined by
    spaces. A read in between is whole: one NUL (Linux 5.3+), the area's NULs with that byte and
    one NUL more (4.18-5.2), or the area all NUL. Each was listed as a command without the launch
    marker (empty, or ``"."``). A blanked argv names no program: it is now no command (``None``,
    unknown, asked again within the listing), and the title reads with its marker once written.
    A title padded with NULs (Chromium's own on 4.18-5.2 when started through its wrapper) and an
    argv with an empty argument after ``argv[0]`` still read as before."""
    monkeypatch.setattr(browser_guard, "UNREAD_RETRY_SECONDS", 0.0)
    uid = os.getuid()
    tag = "--mi-browser-tag=1-" + "d" * 24
    argv = _argv("/opt/google/chrome/chrome", "--no-sandbox", tag, "--remote-debugging-pipe")
    blanked = _blanked_by_chromium(argv).values()
    for pid, cmdline in zip((500, 501, 502), blanked, strict=True):
        _linux_proc(tmp_path, pid, f"(chrome) S 1 {pid}", cmdline, uid, argv=len(argv))
    wrapped = _argv("/usr/bin/google-chrome-stable", "--no-sandbox", tag)
    shorter = f"/opt/google/chrome/chrome --no-sandbox {tag}"
    padded = shorter.encode().ljust(len(wrapped), b"\0")
    _linux_proc(tmp_path, 503, "(chrome) S 1 503", padded, uid)
    _linux_proc(tmp_path, 504, "(sh) S 1 504", _argv("/bin/sh", "-c", "", "sh"), uid)
    assert sorted(browser_guard._linux_process_table(str(tmp_path))) == [
        (500, 1, 500, None),
        (501, 1, 501, None),
        (502, 1, 502, None),
        (503, 1, 503, shorter),
        (504, 1, 504, "/bin/sh -c sh"),
    ]
    for pid in (500, 501, 502):  # the title is written
        (tmp_path / str(pid) / "cmdline").write_bytes(_title(argv))
    rows = browser_guard._linux_process_table(str(tmp_path))
    assert {row[3] for row in rows if row[0] < 503} == {_title(argv)[:-1].decode()}


@pytest.mark.parametrize("blank", ["probe-5.3+", "probe-4.18-5.2", "zeroed"])
def test_a_browser_left_running_while_it_blanks_its_argv_keeps_its_slot_until_its_title_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank: str
) -> None:
    """Round 7: a browser left running by a process that ended (its driver gone before its group
    was recorded) is found by its launch marker alone. A slot's next holder that listed it while
    Chromium had its argv blanked for its title rewrite at startup read an argv without the
    marker, took the browser for gone, removed the slot's record and took the slot. Now every
    holder finds the slot still taken while the argv stays blank: the record stays under the data
    root and nothing is signalled. Once the title is written (here while the listing asks again)
    the marker leads to the browser: its group is killed, and only then is the slot taken and
    its record removed. A fake ``/proc`` and recorded signals: no process is launched or
    signalled."""
    monkeypatch.setattr(browser_guard, "UNREAD_RETRY_SECONDS", 0.0)
    proc = tmp_path / "proc"
    proc.mkdir()
    uid, pid = os.getuid(), 424243
    marker = browser_guard.new_launch_marker()
    argv = _argv("/opt/google/chrome/chrome", "--no-sandbox", marker, "--remote-debugging-pipe")
    sent: list[tuple[str, int, int]] = []
    clock = _Clock()  # each confirmation poll advances it: the bounded waits end at once

    def kill(target: int, sig: int) -> None:
        sent.append(("pid", target, sig))

    def killpg(group: int, sig: int) -> None:
        sent.append(("group", group, sig))
        if sig == signal.SIGKILL:
            shutil.rmtree(proc / str(group))  # the fake browser goes with its group

    def processes(driver_pid: int | None, **kw: Any) -> BrowserProcesses:
        return BrowserProcesses(
            driver_pid,
            table=lambda: browser_guard._linux_process_table(str(proc)),
            kill=kill,
            killpg=killpg,
            sleep=clock.sleep,
            monotonic=clock,
            **kw,
        )

    def holder() -> BrowserSlot:  # the slot's next holder, in any process sharing the data root
        return BrowserSlot(tmp_path / "data", NO_FLOOR, processes=processes)

    record = tmp_path / "data" / "browser-tmp" / "slots" / "slot-0.tree"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"marker": marker, "pid": 4242}))  # left by an ended process
    blanked = _blanked_by_chromium(argv)[blank]
    entry = _linux_proc(proc, pid, f"(chrome) S 1 {pid}", blanked, uid, argv=len(argv))
    for _ in range(2):  # every attempt, while its argv stays blank
        blocked = holder()
        with pytest.raises(BrowserBusyError, match="left running"):
            blocked.acquire()
        assert not blocked.held
        assert record.is_file() and marker in record.read_text()
    assert sent == []

    read = browser_guard._proc_read

    def title_written(path: str, *size: int) -> bytes:  # right after its argv was read blank
        data = read(path, *size)
        if Path(path) == entry / "cmdline":
            (entry / "cmdline").write_bytes(_title(argv))
        return data

    monkeypatch.setattr(browser_guard, "_proc_read", title_written)
    recovered = holder()
    recovered.acquire()
    assert recovered.held and not record.exists()
    assert sent == [("group", pid, signal.SIGSTOP), ("group", pid, signal.SIGKILL)]
    recovered.release()


def test_an_incomplete_kernel_listing_is_no_table_and_ps_is_not_asked_instead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``ps`` reads the same kernel interfaces and leaves out what it cannot read, silently: an
    incomplete kernel listing is no readable table, never replaced by ps's."""

    def incomplete() -> list:
        raise browser_guard.ProcessListingIncomplete(errno.EIO, "1 process could not be read")

    def ps() -> list:
        raise AssertionError("ps must not be asked")

    monkeypatch.setattr(browser_guard, "_platform_process_table", incomplete)
    monkeypatch.setattr(browser_guard, "ps_process_table", ps)
    with pytest.raises(browser_guard.ProcessListingIncomplete):
        browser_guard.kernel_process_table()
    with pytest.raises(browser_guard.ProcessListingIncomplete):
        browser_guard.process_table()
    tree = BrowserProcesses(None, marker="--mi-browser-tag=1-" + "b" * 24)
    assert tree.alive() is None and not tree.refresh()


def test_ps_s_stand_in_for_an_unreadable_argv_is_no_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``ps`` prints the short name instead of an argv it cannot read, ``(name)`` on macOS and
    ``[name]`` with procps: no command, never one without the marker."""
    assert browser_guard.ps_command("(Chromium)", "darwin") is None
    assert browser_guard.ps_command("[chrome]", "linux") is None
    assert browser_guard.ps_command("", "darwin") is None
    assert browser_guard.ps_command("(sd-pam)", "linux") == "(sd-pam)"  # a real argv there
    assert browser_guard.ps_command("/bin/x --a", "darwin") == "/bin/x --a"
    unread = "(Chromium)" if sys.platform == "darwin" else "[chrome]"
    out = f"  500     1   500 S    {unread}\n  501   500   500 S    /opt/chrome --type=x\n"
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout=out, returncode=0)
    )
    assert browser_guard.ps_process_table() == [
        (500, 1, 500, None),
        (501, 500, 500, "/opt/chrome --type=x"),
    ]


def test_a_browser_left_running_by_a_sigkilled_process_keeps_its_slot_until_reaped(
    launcher: ProcessLauncher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3: a browser can outlive its process (until round 4 also a SIGTERM with no process
    table and its driver dead, see the test above; still a SIGKILL outside a deadline
    watchdog's custody, where no handler runs: its driver exits once its pipe closes, and
    Chromium, re-parented to launchd, runs on). The kernel then dropped the slot's lock and the
    next browser launched next to the orphan. The slot's record of the launch marker now
    outlives the process: the slot's next holder kills whatever still carries that marker and
    takes the slot only once that is confirmed gone; until then the slot stays taken."""
    proc, group = _child(tmp_path, "plain")
    try:
        assert live_group_members(group)
        proc.kill()  # no handler runs, and no deadline watchdog had custody of the browser
        assert proc.wait(timeout=30) == -signal.SIGKILL
        assert live_group_members(group)  # it runs on

        alive_at_launch: list[list[int]] = []
        launch = fake_browser_processes._Chromium.launch

        def watched(self: Any, **kwargs: Any) -> Any:
            alive_at_launch.append(live_group_members(group))
            return launch(self, **kwargs)

        monkeypatch.setattr(fake_browser_processes._Chromium, "launch", watched)
        # A process that cannot confirm the left-behind browser gone launches nothing.
        blind = BrowserClient(
            BrowserSettings(data_root=tmp_path, delay_seconds=0, limits=NO_FLOOR),
            playwright_factory=launcher.factory,
            hop_transport=launcher.world.hop_transport(),
            processes=lambda pid, **kw: BrowserProcesses(pid, table=_unreadable_table, **kw),
        )
        with pytest.raises(BrowserBusyError, match="left running"):
            blind.get(URL)
        blind.close()
        assert alive_at_launch == [] and launcher.world.launch_attempts == []
        assert live_group_members(group)

        # One that can read the process table reaps it (by its launch marker) first.
        with client(launcher, tmp_path, timeout=10.0) as fresh:
            assert "monetary policy" in fresh.get(URL).text
        assert alive_at_launch == [[]]  # Chromium and its helper were gone before the launch
        assert not (tmp_path / "browser-tmp" / "slots" / "slot-0.tree").exists()
    finally:
        proc.kill()
        _kill_group(group)


def test_every_launch_records_its_marker_with_its_slot_until_confirmed_gone(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    record = tmp_path / "browser-tmp" / "slots" / "slot-0.tree"
    with client(launcher, tmp_path) as healthy:
        assert "monetary policy" in healthy.get(URL).text
        (marker,) = [a for a in launcher.world.launch_attempts[0]["args"] if "mi-browser-tag" in a]
        assert record.is_file() and marker in record.read_text()
    assert not record.exists()  # released: the browser was confirmed gone


def test_a_helper_in_its_own_group_under_a_reparented_chromium_is_killed() -> None:
    """Round 2: discovery walked only the driver's descendants and the tagged processes' own
    groups. With the driver gone (Chromium re-parented to launchd), a helper Chromium started
    in a group of its own was never found. Every descendant of the tree is part of it."""
    marker = "--mi-browser-tag=4242-abc"
    rows = [
        (500, 1, 500, f"/chromium --no-sandbox {marker}"),  # tagged, re-parented to launchd
        (501, 500, 500, "/chromium --type=renderer"),
        (502, 500, 502, "/chrome_crashpad_handler --database=/x"),  # a group of its own
        (503, 502, 502, "/chrome_crashpad_handler --monitor-self"),
        (600, 1, 600, "/unrelated --daemon"),
    ]
    sent: list[tuple[str, int, int]] = []
    tree = BrowserProcesses(
        400,  # the driver: already gone
        marker=marker,
        table=lambda: list(rows),
        kill=lambda pid, sig: sent.append(("pid", pid, sig)),
        killpg=lambda pgid, sig: sent.append(("group", pgid, sig)),
    )
    assert tree.alive() == {500, 501, 502, 503}
    tree.kill()
    killed = {target for kind, target, sig in sent if kind == "group" and sig == signal.SIGKILL}
    assert killed == {500, 502}
    assert not any(target == 600 for _kind, target, _sig in sent)


def test_an_unreadable_table_still_kills_the_stopped_drivers_own_children() -> None:
    """Round 3 supplement: with ``ps`` unreadable, a browser whose group no table had shown yet
    (a launch in flight) was not killed at all. The stopped driver's children are asked of the
    kernel directly; a driver that is no longer this process's child (dead, its pid possibly
    reused by an unrelated process) is never asked."""
    me, own = os.getpid(), os.getpgrp()
    listing = {me: [(400, own)], 400: [(500, 500), (501, own)], 999: [(700, 700)]}
    asked: list[int] = []
    sent: list[tuple[str, int, int]] = []

    def children(pid: int) -> list[tuple[int, int]]:
        asked.append(pid)
        return listing.get(pid, [])

    def tree(driver: int) -> BrowserProcesses:
        return BrowserProcesses(
            driver,
            table=_unreadable_table,
            children=children,
            kill=lambda pid, sig: sent.append(("pid", pid, sig)),
            killpg=lambda pgid, sig: sent.append(("group", pgid, sig)),
        )

    blind = tree(400)
    blind.kill()
    assert sent[0] == ("pid", 400, signal.SIGSTOP)  # nothing new can start meanwhile
    assert ("group", 500, signal.SIGKILL) in sent  # Chromium's own group
    assert ("pid", 501, signal.SIGKILL) in sent  # a child sharing our group: only itself
    assert sent[-1] == ("pid", 400, signal.SIGKILL)
    assert blind.alive() is None  # still unknown: nothing is confirmed gone without a table

    sent.clear()
    asked.clear()
    tree(999).kill()  # not our child: its pid may belong to an unrelated process now
    assert asked == [me]
    assert not [entry for entry in sent if entry[0] == "group" or entry[1] == 700]


def test_the_kernel_lists_a_child_and_its_group_without_ps_or_a_fork(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:

        def refuse(*_args: object, **_kwargs: object) -> None:
            raise OSError("no fork: the process table is unreadable here")

        monkeypatch.setattr(subprocess, "run", refuse)
        monkeypatch.setattr(subprocess.Popen, "__init__", refuse)
        monkeypatch.setattr(os, "fork", refuse)
        monkeypatch.setattr(os, "posix_spawn", refuse, raising=False)
        listed = browser_guard.child_processes(os.getpid())
        assert listed is not None and (child.pid, child.pid) in listed
    finally:
        monkeypatch.undo()
        child.kill()
        child.wait()


def _refuse_forks(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError("no fork: ps cannot run here")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess.Popen, "__init__", refuse)
    monkeypatch.setattr(os, "fork", refuse)
    monkeypatch.setattr(os, "posix_spawn", refuse, raising=False)
    monkeypatch.setattr(os, "posix_spawnp", refuse, raising=False)


def test_the_kernel_lists_processes_with_their_argv_as_ps_does_without_a_fork(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 4: the process table (parents, groups and argv, so a launch marker is found) comes
    from the kernel, without ``ps`` and without a fork; it must read exactly what ``ps`` reads.
    A test-owned stand-in "Chromium" (its own session, tagged) and its helper are compared."""
    marker = browser_guard.new_launch_marker()
    helper = "import time; time.sleep(60)"
    chromium = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys, time; "
            f"p = subprocess.Popen([sys.executable, '-c', {helper!r}]); "
            "print(p.pid, flush=True); time.sleep(60)",
            "--no-sandbox",
            marker,
        ],
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert chromium.stdout is not None
        helper_pid = int(chromium.stdout.readline())
        by_ps = {row[0]: row for row in browser_guard.ps_process_table()}
        _refuse_forks(monkeypatch)
        rows = browser_guard.kernel_process_table()
        listed = browser_guard.process_table()  # raises if it has to fall back to ps
        monkeypatch.undo()
        assert rows is not None
        assert chromium.pid in {row[0] for row in listed}
        by_kernel = {row[0]: row for row in rows}
        assert by_kernel[os.getpid()][:3] == (os.getpid(), os.getppid(), os.getpgrp())
        assert by_kernel[chromium.pid][:3] == (chromium.pid, os.getpid(), chromium.pid)
        assert by_kernel[helper_pid][:3] == (helper_pid, chromium.pid, chromium.pid)
        assert marker in by_kernel[chromium.pid][3].split()
        for pid in (chromium.pid, helper_pid):
            assert by_kernel[pid][:3] == by_ps[pid][:3]
            assert by_kernel[pid][3].split() == by_ps[pid][3].split()
    finally:
        monkeypatch.undo()
        _kill_group(chromium.pid)  # the stand-in's own session: test-owned
        chromium.wait()


def test_the_kernel_never_lists_a_zombie() -> None:
    exited = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        deadline = time.monotonic() + 10
        state = ""
        while not state.startswith("Z") and time.monotonic() < deadline:
            time.sleep(0.02)
            state = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(exited.pid)], capture_output=True, text=True
            ).stdout.strip()
        assert state.startswith("Z")  # exited and not reaped yet
        rows = browser_guard.kernel_process_table()
        assert rows is not None and exited.pid not in {row[0] for row in rows}
    finally:
        exited.wait()


def test_a_kernel_listing_failing_its_self_check_is_never_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A listing that misreads this process's own parent or group (e.g. a misread layout) could
    pick unrelated processes to signal: it is dropped, and ``ps`` is asked instead, except on
    Linux (round 6): there ``ps`` reads the very ``/proc`` files the kernel listing does and
    shows an argv cut short as a whole one, so no kernel listing is no table."""
    me = (os.getpid(), os.getppid(), os.getpgrp())
    from_ps = [(*me, "from ps")]
    monkeypatch.setattr(browser_guard, "ps_process_table", lambda: from_ps)
    misread = [(os.getpid(), os.getppid() + 1, os.getpgrp(), "python"), (4242, 1, 4242, "x")]
    monkeypatch.setattr(browser_guard, "_platform_process_table", lambda: misread)
    assert browser_guard.kernel_process_table() is None
    assert browser_guard.process_table(platform="darwin") is from_ps
    with pytest.raises(OSError, match="ps reads the same files"):
        browser_guard.process_table(platform="linux")

    def broken() -> list:
        raise RuntimeError("the kernel cannot be asked")

    monkeypatch.setattr(browser_guard, "_platform_process_table", broken)
    assert browser_guard.kernel_process_table() is None
    assert browser_guard.process_table(platform="darwin") is from_ps
    with pytest.raises(OSError, match="ps reads the same files"):
        browser_guard.process_table(platform="linux")

    def no_signal(*_args: object) -> None:
        raise AssertionError("nothing is signalled without a table")

    tree = BrowserProcesses(
        None,
        marker="--mi-browser-tag=1-" + "d" * 24,
        table=lambda: browser_guard.process_table(platform="linux"),
        kill=no_signal,
        killpg=no_signal,
    )
    assert tree.alive() is None and not tree.ensure_gone(wait_seconds=0)  # unknown, never gone
    good = [(*me, "python"), (4242, 1, 4242, "x")]
    monkeypatch.setattr(browser_guard, "_platform_process_table", lambda: good)
    for platform in ("darwin", "linux"):
        assert browser_guard.process_table(platform=platform) is good  # the kernel's comes first


def test_the_linux_listing_reads_parent_group_state_owner_and_argv(tmp_path: Path) -> None:
    uid = os.getuid()

    def proc(pid: int, stat: str, argv: list[str], *, owner: int = uid) -> None:
        cmdline = b"".join(a.encode() + b"\0" for a in argv)
        _linux_proc(tmp_path, pid, stat, cmdline, owner)

    tag = "--mi-browser-tag=1-" + "a" * 24
    proc(500, "(chrome (main) x) S 1 500", ["/opt/chrome", "--no-sandbox", tag])
    proc(501, "(chrome) S 500 500", ["/opt/chrome", "--type=renderer"])
    proc(502, "(chrome) Z 500 500", [])  # a zombie
    proc(503, "(other) S 1 503", ["/bin/other"], owner=uid + 1)  # another user's
    (tmp_path / "self").mkdir()  # not a process id
    (tmp_path / "504").mkdir()  # exited meanwhile: nothing to read
    assert sorted(browser_guard._linux_process_table(str(tmp_path))) == [
        (500, 1, 500, f"/opt/chrome --no-sandbox {tag}"),
        (501, 500, 500, "/opt/chrome --type=renderer"),
    ]


def test_the_macos_argv_reader_keeps_argv_never_the_environment() -> None:
    import ctypes

    blob = (
        (3).to_bytes(4, sys.byteorder)
        + b"/Applications/Chromium.app/Contents/MacOS/Chromium\0\0\0\0"
        + b"Chromium\0--no-sandbox\0--mi-browser-tag=1-abc\0"
        + b"SECRET_TOKEN=environment-value\0"
    )
    asked: list[list[int]] = []

    class Libc:
        @staticmethod
        def sysctl(mib: Any, count: int, buffer: Any, size: Any, _new: Any, _len: int) -> int:
            asked.append(list(mib)[:count])
            ctypes.memmove(buffer, blob, len(blob))
            size._obj.value = len(blob)
            return 0

    command = browser_guard._darwin_command(Libc(), 4242, ctypes.create_string_buffer(4096))
    assert command == "Chromium --no-sandbox --mi-browser-tag=1-abc"
    assert asked == [[1, 49, 4242]]  # CTL_KERN, KERN_PROCARGS2, pid
    assert ctypes.sizeof(browser_guard._ProcBsdInfo) == 136  # struct proc_bsdinfo


def test_a_sigkilled_worker_leaves_its_chromium_to_the_deadline_watchdog(tmp_path: Path) -> None:
    """Even a SIGKILLed process (no handler can run) leaves no Chromium: its groups were handed
    to the lifecycle watchdog, which reaps them when the worker's pipe closes."""
    proc, group = _child(tmp_path, "budget")
    try:
        assert live_group_members(group)
        proc.kill()
        proc.wait(timeout=20)
        assert wait_until_dead(group, seconds=10) == []
    finally:
        _kill_group(group)


def test_a_dropped_client_keeps_its_slot_until_its_chromium_is_gone(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    """Round 2: a client dropped without close() freed its global slot from its finalizer while
    its Chromium (and helper) still ran, and the weak process registry let go of the tree, so a
    second client launched next to it at cap 1. The finalizer now kills the tree first, keeps
    custody (slot, SIGTERM/exit registration) and frees the slot once the tree is gone."""
    first = client(launcher, tmp_path)
    assert "monetary policy" in first.get(URL).text
    (group,) = launcher.chromium_groups
    assert len(live_group_members(group)) == 2  # Chromium and its helper
    del first
    gc.collect()
    with client(launcher, tmp_path) as second:
        assert "monetary policy" in second.get(URL).text
    # When the second browser was launched, nothing of the first one was running any more.
    assert launcher.launches_seen_alive[1] == []
    assert wait_until_dead(group) == []
    assert reap_quarantined() and not _slot_is_held(tmp_path)


# -- one browser per process, global cap ---------------------------------------------------------


def _plain(world: World, root: Path, limits: BrowserLimits | None = None, **kw) -> BrowserClient:
    return BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=0, limits=limits),
        playwright_factory=world.factory,
        hop_transport=world.hop_transport(),
        **kw,
    )


def test_one_browser_per_process(tmp_path: Path) -> None:
    world = World()
    world.page(URL, HEALTHY)
    # Separate data roots: separate global slots, so only the per-process bound applies.
    first, second = _plain(world, tmp_path / "a"), _plain(world, tmp_path / "b")
    first.get(URL)
    with pytest.raises(BrowserBusyError, match="one browser per process"):
        second.get(URL)
    assert len(world.browsers) == 1 and world.started == 1
    first.close()
    assert "monetary policy" in second.get(URL).text
    second.close()


def _hold_slot(root: Path) -> subprocess.Popen:
    slots = root / "browser-tmp" / "slots"
    slots.mkdir(parents=True, exist_ok=True)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, os, sys, time\n"
            "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)\n"
            "fcntl.flock(fd, fcntl.LOCK_EX)\n"
            "print('locked', flush=True)\n"
            "time.sleep(600)\n",
            str(slots / "slot-0.lock"),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"
    return holder


def test_global_cap_refuses_while_another_process_holds_the_only_slot(tmp_path: Path) -> None:
    holder = _hold_slot(tmp_path)
    try:
        world = World()
        world.page(URL, HEALTHY)
        capped = _plain(
            world, tmp_path, BrowserLimits(max_concurrent=1, min_free_mb=0, slot_wait_seconds=0)
        )
        with pytest.raises(BrowserBusyError, match="MI_BROWSER_MAX_CONCURRENT"):
            capped.get(URL)
        assert world.started == 0 and world.launch_attempts == []  # nothing was spawned
        capped.close()
        roomier = _plain(
            world, tmp_path, BrowserLimits(max_concurrent=2, min_free_mb=0, slot_wait_seconds=0)
        )
        assert "monetary policy" in roomier.get(URL).text
        roomier.close()
    finally:
        holder.kill()
        holder.wait()


def test_global_cap_waits_for_a_slot_to_free(tmp_path: Path) -> None:
    holder = _hold_slot(tmp_path)
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        holder.kill()  # the other process finishes and the kernel drops its lock
        holder.wait()

    try:
        world = World()
        world.page(URL, HEALTHY)
        with _plain(
            world,
            tmp_path,
            BrowserLimits(max_concurrent=1, min_free_mb=0, slot_wait_seconds=60),
            sleep=sleep,
        ) as patient:
            assert "monetary policy" in patient.get(URL).text
        assert waits and world.started == 1
    finally:
        holder.kill()
        holder.wait()


def test_slot_lock_lives_under_the_data_root(tmp_path: Path) -> None:
    world = World()
    world.page(URL, HEALTHY)
    with _plain(world, tmp_path, BrowserLimits(min_free_mb=0, slot_wait_seconds=0)) as one:
        one.get(URL)
        slots = tmp_path / "browser-tmp" / "slots"
        assert (slots / "slot-0.lock").is_file()
        assert (slots.stat().st_mode & 0o777) == 0o700


# -- memory preflight ------------------------------------------------------------------------


def test_memory_floor_refuses_to_launch_before_anything_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_BROWSER_MIN_FREE_MB", "2048")
    world = World()
    world.page(URL, HEALTHY)
    starved = _plain(world, tmp_path, available_memory=lambda: 1000 * MB)
    with pytest.raises(BrowserMemoryPressureError, match=r"1000 MB available < floor 2048 MB"):
        starved.get(URL)
    assert world.started == 0 and world.launch_attempts == []
    starved.close()
    with _plain(world, tmp_path, available_memory=lambda: 4096 * MB) as fine:
        assert "monetary policy" in fine.get(URL).text


def test_memory_floor_zero_disables_the_preflight(tmp_path: Path) -> None:
    world = World()
    world.page(URL, HEALTHY)
    with _plain(
        world,
        tmp_path,
        BrowserLimits(min_free_mb=0, slot_wait_seconds=0),
        available_memory=lambda: 1,
    ) as client_:
        assert "monetary policy" in client_.get(URL).text


def test_limits_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MI_BROWSER_MAX_CONCURRENT", "2")
    monkeypatch.setenv("MI_BROWSER_MIN_FREE_MB", "1536")
    monkeypatch.setenv("MI_BROWSER_SLOT_WAIT_SECONDS", "5")
    assert BrowserLimits.from_env() == BrowserLimits(
        max_concurrent=2, min_free_mb=1536, slot_wait_seconds=5.0
    )
    monkeypatch.setenv("MI_BROWSER_MAX_CONCURRENT", "0")
    with pytest.raises(BrowserUnavailableError, match="MI_BROWSER_MAX_CONCURRENT"):
        BrowserLimits.from_env()
    monkeypatch.setenv("MI_BROWSER_MAX_CONCURRENT", "many")
    with pytest.raises(BrowserUnavailableError, match="not a valid number"):
        BrowserLimits.from_env()


def test_vm_stat_available_memory() -> None:
    sample = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               10000.\n"
        "Pages active:                            200000.\n"
        "Pages inactive:                           20000.\n"
        "Pages speculative:                         2000.\n"
        "Pages wired down:                         90000.\n"
        "Pages purgeable:                           5000.\n"
    )
    assert parse_vm_stat(sample) == 16384 * (10000 + 20000 + 2000)
    assert parse_vm_stat("garbage") is None


def test_memory_is_measured_again_after_the_slot_wait_before_anything_spawns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reading taken before a (possibly long) slot wait is stale by the time the slot frees:
    2 GiB before the wait, 256 MiB once the slot is ours -> nothing is launched."""
    monkeypatch.setenv("MI_BROWSER_MIN_FREE_MB", "1024")
    world = World()
    world.page(URL, HEALTHY)
    readings = iter([2048 * MB, 256 * MB])
    stale = _plain(world, tmp_path, available_memory=lambda: next(readings))
    with pytest.raises(BrowserMemoryPressureError, match=r"256 MB available < floor 1024 MB"):
        stale.get(URL)
    assert world.started == 0 and world.launch_attempts == []
    # Neither the global slot nor this process's browser claim is kept by the refusal.
    assert browser_guard.process_browser_owner() is None
    probe = BrowserSlot(
        tmp_path, BrowserLimits(max_concurrent=1, min_free_mb=0, slot_wait_seconds=0)
    )
    probe.acquire()
    probe.release()
    stale.close()
