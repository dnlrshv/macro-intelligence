"""Q10d: the stop path. A launchd stop (SIGTERM, then SIGKILL after ``ExitTimeOut`` 60 s) of a
service with a browser open closes Chromium cleanly and deletes its profile.

The process under test is a real child running a real :class:`BrowserClient` against stand-in
driver/Chromium processes (``fake_browser_processes``). The stand-in driver behaves as
Playwright's does on SIGTERM: it closes the browser it launched (Chromium is told to close, not
killed) and removes the throwaway profile. Without the graceful stage the SIGTERM handler went
straight to SIGKILL for the whole tree, so Chromium never got the chance to close.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from mi.collectors.browser_guard import BrowserProcesses, kill_all_live

from .fake_browser_processes import ProcessLauncher, wait_until_dead
from .test_browser import HEALTHY, URL
from .test_browser_lifecycle import client
from .test_browser_profile_cleanup import leftovers

REPO = Path(__file__).resolve().parents[2]

STOP_CHILD = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from mi.collectors.browser import BrowserClient, BrowserSettings
    from mi.collectors.browser_guard import BrowserLimits
    from tests.collectors.fake_browser_processes import ProcessLauncher
    from tests.collectors.test_browser import HEALTHY, URL

    launcher = ProcessLauncher(
        profiles=True, playwright_removes_profile=False, driver_closes_on_sigterm=True
    )
    launcher.world.page(URL, HEALTHY)
    browser = BrowserClient(
        BrowserSettings(
            data_root=Path(sys.argv[1]), delay_seconds=0,
            limits=BrowserLimits(min_free_mb=0, slot_wait_seconds=0),
        ),
        playwright_factory=launcher.factory,
        hop_transport=launcher.world.hop_transport(),
    )
    browser.get(URL)
    print("READY", launcher.chromium_groups[0], launcher.profile_dirs[0], flush=True)
    time.sleep(600)
    """
)


@pytest.fixture
def closed_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where the stand-in Chromium notes that it was asked to close (not killed)."""
    directory = tmp_path / "closed"
    directory.mkdir()
    monkeypatch.setenv("MI_FAKE_CLOSED_DIR", str(directory))
    return directory


def run_child(root: Path) -> tuple[subprocess.Popen, int, Path]:
    proc = subprocess.Popen(
        [sys.executable, "-c", STOP_CHILD, str(root)],
        cwd=REPO,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "MI_BROWSER_MIN_FREE_MB": "0"},
    )
    assert proc.stdout is not None
    ready = proc.stdout.readline().split()
    assert ready[:1] == ["READY"], "the child failed to launch its fake browser"
    return proc, int(ready[1]), Path(ready[2])


def test_sigterm_closes_chromium_cleanly_and_deletes_the_profile(
    tmp_path: Path, closed_dir: Path
) -> None:
    root = tmp_path / "data"
    proc, group, profile = run_child(root)
    try:
        assert profile.is_dir() and (profile / "SingletonLock").is_symlink()
        started = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == -signal.SIGTERM  # the default action still applies
        assert time.monotonic() - started < 20  # far inside launchd's ExitTimeOut of 60 s
        assert wait_until_dead(group) == []  # Chromium and its helper
        assert len(list(closed_dir.glob("closed-*"))) == 1  # told to close, not SIGKILLed
        assert not profile.exists()
        assert leftovers(root) == []  # no profile, no per-run directory
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()  # type: ignore[union-attr]
        if group:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)


def test_a_driver_that_ignores_sigterm_is_killed_after_the_grace_period(
    tmp_path: Path, closed_dir: Path
) -> None:
    """The graceful stage is bounded: a wedged driver (here the plain stand-in, which has no
    SIGTERM handler of its own but leaves Chromium behind) is followed by the kill, and the
    profile still goes."""
    launcher = ProcessLauncher(profiles=True, playwright_removes_profile=False)
    launcher.world.page(URL, HEALTHY)
    try:
        c = client(launcher, tmp_path, timeout=3.0)
        c.get(URL)
        (profile,) = launcher.profile_dirs
        (group,) = launcher.chromium_groups
        kill_all_live()
        assert wait_until_dead(group) == []
        assert not profile.exists()
        assert leftovers(tmp_path) == []
        c.close()
    finally:
        launcher.cleanup()


def test_terminate_asks_the_driver_to_close_and_waits_for_it(
    tmp_path: Path, closed_dir: Path
) -> None:
    launcher = ProcessLauncher(
        profiles=True, playwright_removes_profile=False, driver_closes_on_sigterm=True
    )
    launcher.world.page(URL, HEALTHY)
    try:
        c = client(launcher, tmp_path, timeout=3.0)
        c.get(URL)
        (profile,) = launcher.profile_dirs
        (group,) = launcher.chromium_groups
        tree = c._processes
        assert isinstance(tree, BrowserProcesses)
        assert tree.terminate() is True  # the driver is gone: it closed its Chromium first
        assert launcher.drivers[0].wait(timeout=5) == 0
        assert wait_until_dead(group) == []
        assert len(list(closed_dir.glob("closed-*"))) == 1
        assert not profile.exists()  # the driver removed it, as Playwright does on a close
        c.close()
        assert leftovers(tmp_path) == []
    finally:
        launcher.cleanup()
