"""Q10d round 1: a stop (SIGTERM, then launchd's SIGKILL after ``ExitTimeOut`` 60 s) reaches a
browser at every moment of its life, not only once it is running.

* **During the Playwright handshake.** ``BrowserClient`` makes its scratch directory first and the
  driver handshake takes a while (tens of seconds on a loaded host); the cleanup used to be
  registered when the handshake returned, so a stop in between left the directory and the driver
  behind. These tests go through the production startup path (``default_playwright``, the installed
  ``sync_playwright`` and its pipe transport) with only the Node driver executable a stand-in
  (``PLAYWRIGHT_NODEJS_PATH``) that never answers.
* **Native e-disclosure** starts Playwright itself, not through ``BrowserClient``; its driver tree
  was never registered, so a stop left its Chromium and profile behind.
* **During a failed start's cleanup** (round 3 review). The native fetcher closes a start that
  failed while that start is still pending, and the pending start's cleanup is the same run
  directory removal. A stop that arrived while that removal ran made the SIGTERM handler, on the
  same thread, wait for the lock the interrupted removal held: the process hung until launchd's
  SIGKILL.
* The already-started ``BrowserClient`` path is ``test_browser_stop_path.py``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from mi.collectors.browser import RunScratch
from mi.collectors.browser_guard import driver_starting, kill_all_live, starting

from .fake_browser_processes import ProcessLauncher, wait_until_dead
from .test_browser_profile_cleanup import leftovers

REPO = Path(__file__).resolve().parents[2]

CLIENT_CHILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from mi.collectors.browser import BrowserClient, BrowserSettings
    from mi.collectors.browser_guard import BrowserLimits
    from tests.collectors.test_browser import URL

    BrowserClient(
        BrowserSettings(
            data_root=Path(sys.argv[1]), delay_seconds=0,
            limits=BrowserLimits(min_free_mb=0, slot_wait_seconds=0),
        )
    ).get(URL)
    """
)

EDISCLOSURE_CHILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from mi.core.settings import Settings
    from mi.edisclosure.collector import PlaywrightEdisclosureFetcher

    fetcher = PlaywrightEdisclosureFetcher(
        settings=Settings(data_root=Path(sys.argv[1]), allow_any_data_root=True),
        headless=True, settle_ms=0,
    )
    fetcher.fetch("https://e-disclosure.ru/")
    """
)

# The fetcher against stand-in processes: the driver is the fake of fake_browser_processes, handed
# out through the installed ``playwright.sync_api.sync_playwright`` (the real default_playwright).
EDISCLOSURE_RUNNING_CHILD = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    import playwright.sync_api
    from mi.core.settings import Settings
    from mi.edisclosure.collector import PlaywrightEdisclosureFetcher
    from tests.collectors.fake_browser_processes import ProcessLauncher

    launcher = ProcessLauncher(
        profiles=True, playwright_removes_profile=False, driver_closes_on_sigterm=True
    )
    playwright.sync_api.sync_playwright = launcher.factory
    fetcher = PlaywrightEdisclosureFetcher(
        settings=Settings(data_root=Path(sys.argv[1]), allow_any_data_root=True),
        headless=True, settle_ms=0,
    )
    fetcher._ensure_started()
    print("READY", launcher.chromium_groups[0], launcher.profile_dirs[0], flush=True)
    time.sleep(600)
    """
)

# A native start that fails; the stop (SIGTERM, raised on this thread, as the handler always runs
# on the main thread) arrives while the fetcher's own cleanup removes the run directory, inside the
# start's pending cover. ``chromium``: the stand-in driver of fake_browser_processes, and Chromium
# runs when the start fails (its context does not open). ``driver``: the installed sync_playwright,
# whose Node driver (a stand-in, PLAYWRIGHT_NODEJS_PATH) exits before the handshake, as on the
# night of the incident ("Connection.init: Connection closed while reading from the driver").
EDISCLOSURE_FAILED_START_CHILD = textwrap.dedent(
    """
    import json, shutil, signal, sys
    from pathlib import Path
    import playwright.sync_api
    from mi.core.settings import Settings
    from mi.edisclosure.collector import PlaywrightEdisclosureFetcher
    from tests.collectors.fake_browser_processes import ProcessLauncher

    root, how = Path(sys.argv[1]), sys.argv[2]
    launcher = None
    if how == "chromium":
        launcher = ProcessLauncher(
            profiles=True,
            playwright_removes_profile=False,
            context_error="Browser.newContext: Target page, context or browser has been closed",
        )
        playwright.sync_api.sync_playwright = launcher.factory
    real_rmtree = shutil.rmtree

    def rmtree(path, *args, **kwargs):
        if kwargs.get("dir_fd") is not None and str(path).startswith("playwright-artifacts-mi-"):
            # RunScratch.remove holds its lock: the run directory's removal is under way.
            shutil.rmtree = real_rmtree
            seen = {
                "run": str(root / "browser-tmp" / path),
                "groups": launcher.chromium_groups if launcher else [],
                "drivers": [driver.pid for driver in launcher.drivers] if launcher else [],
                "profiles": [str(p) for p in launcher.profile_dirs] if launcher else [],
            }
            print("STOPPING", json.dumps(seen), flush=True)
            signal.raise_signal(signal.SIGTERM)
        return real_rmtree(path, *args, **kwargs)

    shutil.rmtree = rmtree
    fetcher = PlaywrightEdisclosureFetcher(
        settings=Settings(data_root=root, allow_any_data_root=True), headless=True, settle_ms=0
    )
    try:
        fetcher.fetch("https://e-disclosure.ru/")
    except Exception as exc:
        print("START FAILED", type(exc).__name__, exc, flush=True)
    print("NOT STOPPED", flush=True)
    """
)


def gone(pid: int) -> bool:
    out = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()
    return not out or out.startswith("Z")


def wait_for(path: Path, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} did not appear"
        time.sleep(0.05)


@pytest.fixture
def stuck_driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Node driver that starts and never answers the handshake. Returns the file holding its
    pid."""
    pid_file = tmp_path / "driver.pid"
    driver = tmp_path / "node"
    driver.write_text(f'#!/bin/sh\necho $$ > "{pid_file}"\nexec sleep 600\n')
    driver.chmod(0o755)
    monkeypatch.setenv("PLAYWRIGHT_NODEJS_PATH", str(driver))
    return pid_file


def stop_during_handshake(source: str, root: Path, pid_file: Path) -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", source, str(root)],
        cwd=REPO,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env={**os.environ, "MI_BROWSER_MIN_FREE_MB": "0"},
    )
    pid = 0
    try:
        wait_for(pid_file)
        pid = int(pid_file.read_text())
        time.sleep(0.5)  # the transport has taken hold of the process it spawned
        assert proc.poll() is None  # still in the handshake
        assert len(leftovers(root)) == 1  # the run directory exists, no browser tree yet
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == -signal.SIGTERM  # the default action still applies
        deadline = time.monotonic() + 10
        while not gone(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert gone(pid), "the stand-in driver was left running"
        assert leftovers(root) == []
    finally:
        proc.kill()
        proc.wait()
        if proc.stderr is not None:
            proc.stderr.close()
        if pid and not gone(pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def test_sigterm_during_the_driver_handshake_stops_the_driver_and_removes_the_scratch(
    tmp_path: Path, stuck_driver: Path
) -> None:
    stop_during_handshake(CLIENT_CHILD, tmp_path / "data", stuck_driver)


def test_sigterm_during_the_driver_handshake_of_native_edisclosure(
    tmp_path: Path, stuck_driver: Path
) -> None:
    stop_during_handshake(EDISCLOSURE_CHILD, tmp_path / "data", stuck_driver)


def test_sigterm_closes_the_browser_of_native_edisclosure_and_deletes_its_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = tmp_path / "closed"
    closed.mkdir()
    monkeypatch.setenv("MI_FAKE_CLOSED_DIR", str(closed))
    root = tmp_path / "data"
    proc = subprocess.Popen(
        [sys.executable, "-c", EDISCLOSURE_RUNNING_CHILD, str(root)],
        cwd=REPO,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "MI_BROWSER_MIN_FREE_MB": "0"},
    )
    group = 0
    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline().split()
        assert ready[:1] == ["READY"], "the child failed to start its fake browser"
        group, profile = int(ready[1]), Path(ready[2])
        assert profile.is_dir() and (profile / "SingletonLock").is_symlink()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == -signal.SIGTERM
        assert wait_until_dead(group) == []  # Chromium and its helper
        assert len(list(closed.glob("closed-*"))) == 1  # asked to close, not killed
        assert not profile.exists()
        assert leftovers(root) == []
    finally:
        proc.kill()
        proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if group:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)


def test_closing_the_edisclosure_fetcher_leaves_no_profile_and_no_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The normal path: Playwright (here the fake, as after a crash) did not delete the profile
    and left Chromium running; the fetcher's own close does what BrowserClient's does."""
    import playwright.sync_api

    from mi.core.settings import Settings
    from mi.edisclosure.collector import PlaywrightEdisclosureFetcher

    launcher = ProcessLauncher(profiles=True, playwright_removes_profile=False)
    try:
        monkeypatch.setattr(playwright.sync_api, "sync_playwright", launcher.factory)
        fetcher = PlaywrightEdisclosureFetcher(
            settings=Settings(data_root=tmp_path, allow_any_data_root=True),
            headless=True,
            settle_ms=0,
        )
        fetcher._ensure_started()
        (profile,) = launcher.profile_dirs
        (group,) = launcher.chromium_groups
        assert profile.parent.name.startswith("playwright-artifacts-mi-")  # a run directory
        fetcher.close()
        assert wait_until_dead(group) == []
        assert not profile.exists()
        assert leftovers(tmp_path) == []
    finally:
        launcher.cleanup()


@pytest.mark.parametrize("inconclusive", ["survivors", "error"])
def test_an_edisclosure_tree_not_confirmed_gone_stays_in_custody_until_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inconclusive: str
) -> None:
    """Round 2 review: the fetcher's close dropped its tree and run directory even when its
    teardown could not confirm the tree gone (``ensure_gone`` false, or raising). The signal
    registry holds trees weakly, so a later SIGTERM could no longer find that Chromium, and the
    run directory (with the descriptor it holds) was lost until the worker exited. browser_guard
    now keeps custody (quarantine): registered for SIGTERM and exit, no other launch of this
    process meanwhile, and the run directory removed once the tree is confirmed gone."""
    import gc

    import playwright.sync_api

    from mi.collectors import browser_guard
    from mi.collectors.browser_guard import BrowserBusyError, BrowserProcesses, reap_quarantined
    from mi.core.settings import Settings
    from mi.edisclosure.collector import BrowserStartError, PlaywrightEdisclosureFetcher

    from .fake_browser_processes import live_group_members

    def fetcher() -> PlaywrightEdisclosureFetcher:
        return PlaywrightEdisclosureFetcher(
            settings=Settings(data_root=tmp_path, allow_any_data_root=True),
            headless=True,
            settle_ms=0,
        )

    def unconfirmed(_self: BrowserProcesses, **_kw: object) -> bool:
        if inconclusive == "error":
            raise OSError("the process table cannot be read")
        return False

    launcher = ProcessLauncher(profiles=True, playwright_removes_profile=False)
    real_ensure_gone = BrowserProcesses.ensure_gone
    try:
        monkeypatch.setattr(playwright.sync_api, "sync_playwright", launcher.factory)
        first = fetcher()
        first._ensure_started()
        (profile,) = launcher.profile_dirs
        (group,) = launcher.chromium_groups
        run = profile.parent
        monkeypatch.setattr(BrowserProcesses, "ensure_gone", unconfirmed)
        first.close()
        del first
        gc.collect()
        (held,) = [tree for tree, _slot in browser_guard._quarantined]
        assert held in browser_guard._live  # still what SIGTERM and exit stop
        (cleanup,) = held._cleanups
        scratch = cleanup.__self__  # the run directory's RunScratch, kept with the tree
        assert scratch._parent_fd is not None
        assert run.is_dir() and live_group_members(group)  # not pulled from under its Chromium
        if inconclusive == "survivors":
            with pytest.raises(BrowserStartError, match="could not be confirmed gone") as raised:
                fetcher().fetch("https://e-disclosure.ru/")
            assert isinstance(raised.value.__cause__, BrowserBusyError)
            assert len(launcher.drivers) == 1  # nothing else was launched meanwhile
        # a later SIGTERM (or interpreter exit) finds the tree, stops it and removes the run
        monkeypatch.setattr(BrowserProcesses, "ensure_gone", real_ensure_gone)
        kill_all_live()
        assert wait_until_dead(group) == []
        assert not run.exists() and scratch._parent_fd is None
        assert reap_quarantined() and browser_guard._quarantined == []
    finally:
        monkeypatch.undo()
        launcher.cleanup()
        reap_quarantined()


# --- the pending start (browser_guard) -----------------------------------------------------


def test_a_pending_start_is_stopped_with_its_driver_and_its_cleanup_runs(tmp_path: Path) -> None:
    """What the SIGTERM handler and interpreter exit do (kill_all_live) to a start that has no
    tree yet: the driver it can find is killed, and then its scratch cleanup runs."""
    launcher = ProcessLauncher()
    removed: list[bool] = []
    try:
        driver = launcher.spawn_driver()
        with (
            starting(lambda: removed.append(driver.poll() is not None)),
            driver_starting(lambda: driver.pid),
        ):
            kill_all_live()
        assert driver.wait(timeout=10) is not None
        assert removed == [True]  # cleaned only after the driver was gone
        kill_all_live()  # nothing pending any more: nothing happens twice
        assert removed == [True]
    finally:
        launcher.cleanup()


def test_a_pending_start_whose_driver_cannot_be_confirmed_gone_keeps_its_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Chromium that may still use the profile is not pulled from under it: the stale-scratch
    sweep of the next start takes the directory once it is old and unused."""
    from mi.collectors import browser_guard

    launcher = ProcessLauncher()
    removed: list[bool] = []
    monkeypatch.setattr(browser_guard.BrowserProcesses, "ensure_gone", lambda self, **kw: False)
    try:
        driver = launcher.spawn_driver()
        with starting(lambda: removed.append(True)) as pending:
            pending.find_driver = lambda: driver.pid
            pending.stop(wait_seconds=0.1)
        assert removed == []
    finally:
        launcher.cleanup()


# --- a stop during the cleanup of a failed start (round 3 review) -------------------------------


@pytest.mark.parametrize("how", ["chromium", "driver"])
def test_a_stop_in_the_cleanup_of_a_failed_native_start_ends_the_process_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """PlaywrightEdisclosureFetcher._start closes a failed start while the start is still pending,
    and the pending start's cleanup is the run directory's removal (RunScratch.remove). A SIGTERM
    while that close removed the directory ran the handler on the same thread; it stopped the
    pending start and removed the directory again, waiting on a plain lock the interrupted
    removal held: the collector hung until launchd's SIGKILL (ExitTimeOut 60 s). Now the stop
    ends the process at once (SIGTERM's own action) with nothing of the browser left: no driver,
    no Chromium, no profile, no run directory (the handler finishes the removal it
    interrupted)."""
    root = tmp_path / "data"
    pid_file = tmp_path / "driver.pid"
    if how == "driver":
        node = tmp_path / "node"
        node.write_text(f'#!/bin/sh\necho $$ > "{pid_file}"\nexit 1\n')
        node.chmod(0o755)
        monkeypatch.setenv("PLAYWRIGHT_NODEJS_PATH", str(node))
    errors = tmp_path / "child.stderr"
    seen: dict[str, Any] = {}
    # stderr goes to a file: the stand-in Chromium inherits it, so a pipe would not reach EOF.
    with errors.open("w") as err:
        proc = subprocess.Popen(
            [sys.executable, "-c", EDISCLOSURE_FAILED_START_CHILD, str(root), how],
            cwd=REPO,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            env={**os.environ, "MI_BROWSER_MIN_FREE_MB": "0"},
        )
        try:
            try:
                out, _ = proc.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, _ = proc.communicate()
                pytest.fail(
                    f"the stop hung in the failed start's cleanup: {out}{errors.read_text()}"
                )
            first, _, rest = out.partition("\n")
            assert first.startswith("STOPPING "), out + errors.read_text()
            seen = json.loads(first.removeprefix("STOPPING "))
            assert proc.returncode == -signal.SIGTERM, out + errors.read_text()
            assert "NOT STOPPED" not in rest
            drivers = seen["drivers"] or [int(pid_file.read_text())]
            assert all(gone(pid) for pid in drivers)
            assert all(wait_until_dead(group) == [] for group in seen["groups"])
            assert (len(seen["groups"]), len(seen["profiles"])) == (
                (1, 1) if how == "chromium" else (0, 0)
            )
            assert not any(os.path.lexists(profile) for profile in seen["profiles"])
            assert not os.path.lexists(seen["run"])
            assert leftovers(root) == []
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
            for group in seen.get("groups", []):
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(group, signal.SIGKILL)


def run_directory(tmp_path: Path) -> tuple[RunScratch, Path]:
    """A run directory as a killed Chromium leaves it: its profile, with dangling Singleton*
    links and a subdirectory. Returns it and its profile."""
    scratch = tmp_path / "browser-tmp"
    scratch.mkdir()
    run = RunScratch(scratch)
    profile = run.path / "playwright_chromiumdev_profile-AbC123"
    (profile / "Default").mkdir(parents=True)
    (profile / "Default" / "Cookies").write_text("cookie jar")
    (profile / "SingletonLock").symlink_to("somehost-4242")
    (profile / "SingletonCookie").symlink_to("1234567890")
    return run, profile


def closes_of(fd: int, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Every os.close of ``fd`` from now on (it stays open until then, so no other descriptor
    can have its number)."""
    closed: list[int] = []
    real_close = os.close

    def close(number: int) -> None:
        if number == fd:
            closed.append(number)
        real_close(number)

    monkeypatch.setattr(os, "close", close)
    return closed


def test_the_handler_finishes_a_run_directory_removal_it_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The handler's own path (kill_all_live, a pending start whose cleanup is this removal) run
    between two steps of that same removal, on the same thread, part of the directory already
    gone. It must not wait for the removal it interrupted: it removes what is left, and leaves
    the descriptor open for the interrupted call. Should the handler return (a chained handler
    that does not end the process), that call goes on, finds its next entries gone, and closes
    the descriptor, once, with no warning."""
    from mi.collectors import browser_guard

    run, profile = run_directory(tmp_path)
    fd = run._parent_fd
    assert fd is not None
    closed = closes_of(fd, monkeypatch)
    real_unlink = os.unlink
    in_handler: list[tuple[bool, int | None]] = []
    pending: list[Any] = []
    removed: list[bool] = []

    def unlink(path: Any, *args: Any, dir_fd: int | None = None, **kwargs: Any) -> None:
        real_unlink(path, *args, dir_fd=dir_fd, **kwargs)
        if dir_fd is not None and not in_handler and not pending:
            # one link of the profile is gone, the rest not yet: here the SIGTERM handler runs
            with starting(run.remove) as start:
                pending.append(start)
                kill_all_live(wait_seconds=1)
            in_handler.append((os.path.lexists(run.path), run._parent_fd))

    monkeypatch.setattr(os, "unlink", unlink)
    caplog.set_level(logging.INFO, logger="mi.collectors.browser")
    # The removal runs on a thread of its own, so that a handler waiting for it cannot hang the
    # test: re-entry is per thread either way.
    remover = threading.Thread(target=lambda: removed.append(run.remove()), daemon=True)
    remover.start()
    remover.join(timeout=20)
    try:
        assert not remover.is_alive(), "the handler waited for the removal it interrupted"
        assert in_handler == [(False, fd)]  # all gone, the descriptor left to the interrupted call
        assert removed == [True] and closed == [fd] and run._parent_fd is None
        assert not os.path.lexists(profile) and not os.path.lexists(run.path)
        assert "cannot remove" not in caplog.text
        assert run.remove() is True and closed == [fd]  # once
    finally:
        for start in pending:  # never left for a later test's kill_all_live
            browser_guard._pending.discard(start)


def test_another_thread_still_waits_for_a_run_directory_removal_under_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock is re-entrant for the thread that holds it only: a removal asked for from another
    thread (a finalizer, a watchdog) still waits until the one under way has finished, and the
    descriptor is closed once."""
    run, profile = run_directory(tmp_path)
    fd = run._parent_fd
    assert fd is not None
    closed = closes_of(fd, monkeypatch)
    real_rmtree = shutil.rmtree
    entered, release = threading.Event(), threading.Event()

    def rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        entered.set()
        assert release.wait(timeout=20)
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    results: dict[str, bool] = {}
    first = threading.Thread(target=lambda: results.setdefault("first", run.remove()))
    first.start()
    try:
        assert entered.wait(timeout=20)
        second = threading.Thread(target=lambda: results.setdefault("second", run.remove()))
        second.start()
        second.join(timeout=0.5)
        assert second.is_alive() and "second" not in results  # waiting for the first
    finally:
        release.set()
        first.join(timeout=20)
    second.join(timeout=20)
    assert results == {"first": True, "second": True}
    assert closed == [fd] and not os.path.lexists(profile) and not os.path.lexists(run.path)
