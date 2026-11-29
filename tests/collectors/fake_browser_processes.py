"""A fake Playwright launcher backed by real stand-in processes (no browser, no network).

Mirrors what matters for lifecycle bounds:

* the *driver* is a child of the test process (Playwright's Node driver is ours);
* on ``launch`` the driver spawns *Chromium* **detached**, in its own process group (Playwright
  passes ``detached: true`` on POSIX), and Chromium spawns a *helper* in that group (renderer,
  GPU...);
* when the driver goes away, nothing kills Chromium: its exit handlers do not run when it is
  SIGKILLed (our lifecycle watchdog), so Chromium is re-parented to launchd. The stand-in driver
  models exactly that by never killing Chromium itself.

``launch_hangs`` / ``close_hangs`` / ``goto_hangs`` make the corresponding RPC never answer (the
client's bounded RPC must time out). ``driver_dies_mid_launch`` SIGKILLs the driver right after it
spawned Chromium, before ``launch`` answers (Chromium is then re-parented to launchd): with
``launch_hangs`` the RPC never answers, otherwise it fails like a lost driver connection.
Chromium gets the launch ``args`` in its argv, as real Chromium does. Pages are served by the
regular fake ``World``.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import errno
import json
import os
import secrets
import shutil
import signal
import socket
import string
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .fake_playwright import FakeBrowser, FakeContext, FakePage, World, _FakeSync

HELPER = "import time; time.sleep(600)"
CHROMIUM = (
    "import subprocess, sys, time\n"
    f"subprocess.Popen([sys.executable, '-c', {HELPER!r}])\n"
    "time.sleep(600)\n"
)
DRIVER = (
    "import json, subprocess, sys\n"
    "for line in sys.stdin:\n"
    "    if line.startswith('launch '):\n"
    "        args = json.loads(line[len('launch '):])\n"
    f"        p = subprocess.Popen([sys.executable, '-c', {CHROMIUM!r}, *args],\n"
    "                             start_new_session=True)\n"
    "        print(p.pid, flush=True)\n"
    # EOF: exit without touching Chromium (a SIGKILLed driver never cleans up)
)


# A driver that closes Chromium itself on SIGTERM, as Playwright's real one does (it closes every
# browser it launched, which deletes the throwaway profile, and exits). Chromium, on SIGTERM, notes
# in $MI_FAKE_CLOSED_DIR that it was asked to close rather than killed, and exits. Selected with
# ``ProcessLauncher.driver_closes_on_sigterm``.
CHROMIUM_CLOSING = (
    "import os, signal, subprocess, sys, time\n"
    f"subprocess.Popen([sys.executable, '-c', {HELPER!r}])\n"
    "def bye(*_):\n"
    "    path = os.path.join(os.environ['MI_FAKE_CLOSED_DIR'], 'closed-%d' % os.getpid())\n"
    "    open(path, 'w').close()\n"
    "    sys.exit(0)\n"
    "signal.signal(signal.SIGTERM, bye)\n"
    "time.sleep(600)\n"
)
DRIVER_CLOSING = (
    "import json, os, shutil, signal, subprocess, sys\n"
    "launched = []\n"
    "def stop(*_):\n"
    "    for p, profile in launched:\n"
    "        os.killpg(p.pid, signal.SIGTERM)\n"
    "    for p, profile in launched:\n"
    "        p.wait()\n"
    "        if profile:\n"
    "            shutil.rmtree(profile, ignore_errors=True)\n"
    "    sys.exit(0)\n"
    "signal.signal(signal.SIGTERM, stop)\n"
    "for line in sys.stdin:\n"
    "    if line.startswith('launch '):\n"
    "        args = json.loads(line[len('launch '):])\n"
    f"        p = subprocess.Popen([sys.executable, '-c', {CHROMIUM_CLOSING!r}, *args],\n"
    "                             start_new_session=True)\n"
    "        prefix = '--user-data-dir='\n"
    "        profile = next((a[len(prefix):] for a in args if a.startswith(prefix)), None)\n"
    "        launched.append((p, profile))\n"
    "        print(p.pid, flush=True)\n"
)


def bind_socket(path: Path) -> bool:
    """Leave a Unix socket file at ``path``, as Chromium's process singleton does (bound; still
    there after a kill). A test's data root makes a path too long to bind (104 bytes on macOS;
    Chromium itself may use 253 there): it is bound at a short path and renamed into place.
    ``False``: no socket could be put there (another file system)."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        if len(os.fsencode(path)) < 100:
            sock.bind(str(path))
            return True
        short = Path(tempfile.mkdtemp(prefix="mi-sock-", dir="/tmp"))
        try:
            sock.bind(str(short / "s"))
            os.rename(short / "s", path)
            return True
        except OSError:
            return False
        finally:
            shutil.rmtree(short, ignore_errors=True)


# The C library's mkdtemp(3) completes XXXXXX from [A-Za-z0-9] (macOS and glibc alike).
MKDTEMP_CHARS = string.ascii_letters + string.digits


def libc_mkdtemp(parent: str | Path, prefix: str) -> Path:
    """A new private directory ``parent/<prefix>XXXXXX``, named as Playwright's driver and
    Chromium name their temporary directories: both call mkdtemp(3) (Node's ``fs.mkdtemp`` through
    libuv, Chromium's ``base::CreateNewTempDirectory``), six random characters of [A-Za-z0-9].
    Not ``tempfile.mkdtemp``: it appends eight of [a-z0-9_], so about one name in five holds an
    underscore, which no Playwright profile has. The ops guard knows Chromium's profile by its
    real name (``profile_re`` in ops/lib/volume-guard.sh); beside a stand-in profile named by
    tempfile, every browser service refused to start (Q10d merge CI, 2026-11-24)."""
    parent = Path(os.path.abspath(parent))
    for _ in range(100):
        path = parent / (prefix + "".join(secrets.choice(MKDTEMP_CHARS) for _ in range(6)))
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return path
    raise FileExistsError(errno.EEXIST, "no unused name", str(parent / f"{prefix}XXXXXX"))


def chromium_singleton(profile: Path, *, host: str = "somehost-4242") -> Path:
    """What Chromium's process singleton (chrome/browser/process_singleton_posix.cc) makes for
    ``profile``: a socket directory ``<bundle id>.XXXXXX`` in Chromium's temporary directory
    (``MAC_CHROMIUM_TMPDIR`` on macOS, else ``TMPDIR``) holding the bound socket and a second
    ``SingletonCookie`` link, and in the profile ``SingletonLock`` -> host-pid,
    ``SingletonSocket`` -> the socket's absolute path, ``SingletonCookie`` -> the cookie token,
    plus ``RunningChromeVersion`` -> the version. Returns the socket directory."""
    temp = os.environ.get("MAC_CHROMIUM_TMPDIR") or os.environ["TMPDIR"]
    sockets = libc_mkdtemp(temp, "org.chromium.Chromium.")
    (profile / "SingletonLock").symlink_to(host)
    (profile / "SingletonSocket").symlink_to(sockets / "SingletonSocket")
    (profile / "SingletonCookie").symlink_to("1234567890")
    (sockets / "SingletonCookie").symlink_to("1234567890")
    (profile / "RunningChromeVersion").symlink_to("142.0.7444.0")
    bind_socket(sockets / "SingletonSocket")
    return sockets


async def _never() -> None:
    await asyncio.sleep(3600)


def live_group_members(pgid: int) -> list[int]:
    """Non-zombie processes whose process group is ``pgid``."""
    out = subprocess.run(
        ["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True, check=True
    ).stdout
    members = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == str(pgid) and not parts[2].startswith("Z"):
            members.append(int(parts[0]))
    return members


def wait_until_dead(pgid: int, seconds: float = 5.0) -> list[int]:
    """Members of ``pgid`` still alive after up to ``seconds`` (launchd reaps orphans async)."""
    deadline = time.monotonic() + seconds
    while True:
        members = live_group_members(pgid)
        if not members or time.monotonic() >= deadline:
            return members
        time.sleep(0.05)


def listed_pids(path: Path) -> set[int]:
    """The process ids written (whitespace-separated) to ``path``; none without the file."""
    try:
        return {int(word) for word in path.read_text().split()}
    except FileNotFoundError:
        return set()


def fail_argv_reads(
    failing: Callable[[], set[int]],
    patch: Callable[[Any, str, Any], None] = setattr,
    *,
    platform: str = sys.platform,
) -> None:
    """From now on the kernel process listing cannot read the argv of the processes ``failing()``
    names, as when the kernel cannot copy it (``ENOMEM`` under memory pressure): on macOS their
    ``KERN_PROCARGS2`` sysctl fails, on Linux reading their ``/proc/<pid>/cmdline`` does. All the
    rest (parents, groups, every other argv) still reads. ``patch`` installs it: ``setattr`` (a
    child process), or ``monkeypatch.setattr`` to have it undone after the test."""
    from mi.collectors import browser_guard

    if platform == "darwin":
        libc = browser_guard._darwin_libraries()[1]

        class Libc:
            def __getattr__(self, name: str) -> Any:
                return getattr(libc, name)

            @staticmethod
            def sysctl(mib: Any, count: int, *rest: Any) -> int:
                if count == 3 and mib[1] == browser_guard._KERN_PROCARGS2 and mib[2] in failing():
                    ctypes.set_errno(errno.ENOMEM)
                    return -1
                return libc.sysctl(mib, count, *rest)

        patch(browser_guard, "_libc", Libc())
        return
    read = browser_guard._proc_read

    def proc_read(path: str, *size: int) -> bytes:
        directory, name = os.path.split(path)
        if name == "cmdline" and int(os.path.basename(directory)) in failing():
            raise OSError(errno.ENOMEM, os.strerror(errno.ENOMEM), path)
        return read(path, *size)

    patch(browser_guard, "_proc_read", proc_read)


@dataclass
class ProcessLauncher:
    world: World = field(default_factory=World)
    launch_hangs: bool = False
    close_hangs: bool = False
    goto_hangs: bool = False
    driver_dies_mid_launch: bool = False
    context_error: str | None = None
    # Real Playwright makes a throwaway profile in $TMPDIR (``playwright_chromiumdev_profile-*``,
    # named by mkdtemp(3): ``libc_mkdtemp``), passes it to Chromium as --user-data-dir and deletes
    # it on a clean ``Browser.close()``. With ``profiles`` the fake does the same;
    # ``playwright_removes_profile=False`` models the leftover of a crash (Chromium's Singleton*
    # links dangle).
    profiles: bool = False
    playwright_removes_profile: bool = True
    # The driver makes the profile before it spawns Chromium (real Playwright does): with this
    # it dies in between, so no Chromium argv ever names the profile.
    fail_after_profile: bool = False
    # The driver closes its Chromium (SIGTERM, not SIGKILL) and removes the profile when it
    # is itself sent SIGTERM; needs ``MI_FAKE_CLOSED_DIR`` in the environment.
    driver_closes_on_sigterm: bool = False
    profile_dirs: list[Path] = field(default_factory=list)
    drivers: list[subprocess.Popen] = field(default_factory=list)
    chromium_groups: list[int] = field(default_factory=list)
    launches_seen_alive: list[list[int]] = field(default_factory=list)

    def factory(self) -> _Manager:
        return _Manager(self)

    def spawn_driver(self) -> subprocess.Popen:
        driver = subprocess.Popen(
            [sys.executable, "-c", DRIVER_CLOSING if self.driver_closes_on_sigterm else DRIVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.drivers.append(driver)
        return driver

    def cleanup(self) -> None:
        """Test teardown safety net: nothing a failing test left behind may outlive it."""
        for group in self.chromium_groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        for driver in self.drivers:
            with contextlib.suppress(ProcessLookupError):
                driver.kill()
            with contextlib.suppress(Exception):
                driver.wait(timeout=5)
            for stream in (driver.stdin, driver.stdout):
                with contextlib.suppress(Exception):
                    stream.close()


class _Manager:
    def __init__(self, launcher: ProcessLauncher) -> None:
        self._launcher = launcher
        self._driver: subprocess.Popen | None = None

    def __enter__(self) -> _Runtime:
        self._driver = self._launcher.spawn_driver()
        self._launcher.world.started += 1
        # where Playwright's real manager keeps its driver (browser._driver_pid reads it), so that
        # code which starts the driver through ``default_playwright`` can follow this stand-in
        self._connection = SimpleNamespace(_transport=SimpleNamespace(_proc=self._driver))
        return _Runtime(self._launcher, self._driver)

    def __exit__(self, *_exc: object) -> None:
        self._launcher.world.stopped += 1
        driver = self._driver
        if driver is None:
            return
        with contextlib.suppress(Exception):
            driver.stdin.close()  # graceful stop: the driver exits, Chromium is left running
        with contextlib.suppress(subprocess.TimeoutExpired):
            driver.wait(timeout=5)


class _Runtime:
    def __init__(self, launcher: ProcessLauncher, driver: subprocess.Popen) -> None:
        self.chromium = _Chromium(launcher, driver)
        self.driver_pid = driver.pid

    def executable_path(self, *, headed: bool) -> Path:
        return Path(__file__)


class _Chromium(_FakeSync):
    def __init__(self, launcher: ProcessLauncher, driver: subprocess.Popen) -> None:
        self._launcher = launcher
        self._driver = driver

    def launch(self, **kwargs: Any) -> Any:
        launcher = self._launcher
        launcher.world.launch_attempts.append(kwargs)
        launcher.launches_seen_alive.append(
            [m for g in launcher.chromium_groups for m in live_group_members(g)]
        )
        assert self._driver.stdin is not None and self._driver.stdout is not None
        if self._driver.poll() is not None:
            raise RuntimeError("Connection closed: the driver is gone")
        chromium_args = list(kwargs.get("args") or [])
        if launcher.profiles:
            profile = libc_mkdtemp(os.environ["TMPDIR"], "playwright_chromiumdev_profile-")
            (profile / "Default").mkdir()
            chromium_singleton(profile)
            launcher.profile_dirs.append(profile)
            chromium_args.append(f"--user-data-dir={profile}")
            if launcher.fail_after_profile:
                raise RuntimeError("Browser.launch: the driver died before spawning Chromium")
        self._driver.stdin.write(f"launch {json.dumps(chromium_args)}\n")
        self._driver.stdin.flush()
        group = int(self._driver.stdout.readline())
        launcher.chromium_groups.append(group)
        deadline = time.monotonic() + 5
        while len(live_group_members(group)) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)  # Chromium has started its helper
        if launcher.driver_dies_mid_launch:
            self._driver.kill()  # e.g. SIGKILLed by the OS or an operator mid-launch
            self._driver.wait(timeout=5)
            if not launcher.launch_hangs:
                raise RuntimeError(
                    "Browser.launch: Connection closed while reading from the driver"
                )
        if launcher.launch_hangs:
            return self._sync(_never())
        browser = _Browser(launcher, kwargs)
        launcher.world.browsers.append(browser)
        return browser


class _Browser(FakeBrowser):
    def __init__(self, launcher: ProcessLauncher, kwargs: dict[str, Any]) -> None:
        super().__init__(launcher.world, kwargs)
        self._launcher = launcher

    def new_context(self, **kwargs: Any) -> FakeContext:
        if self._launcher.context_error:
            raise RuntimeError(self._launcher.context_error)
        context = _Context(self._launcher, kwargs)
        self.contexts.append(context)
        return context

    def close(self) -> None:
        if self._launcher.close_hangs:
            return self._sync(_never())
        if self._launcher.profiles and self._launcher.playwright_removes_profile:
            for profile in self._launcher.profile_dirs:
                shutil.rmtree(profile, ignore_errors=True)
        self.closed = True


class _Context(FakeContext):
    def __init__(self, launcher: ProcessLauncher, kwargs: dict[str, Any]) -> None:
        super().__init__(launcher.world, kwargs)
        self._launcher = launcher

    def new_page(self) -> FakePage:
        page = _Page(self._launcher, self)
        self.pages.append(page)
        return page

    def close(self) -> None:
        if self._launcher.close_hangs:
            return self._sync(_never())
        self.closed = True


class _Page(FakePage):
    def __init__(self, launcher: ProcessLauncher, context: FakeContext) -> None:
        super().__init__(launcher.world, context)
        self._launcher = launcher

    def goto(self, url: str, wait_until: str = "load", timeout: float = 30000) -> Any:
        if self._launcher.goto_hangs:
            self._world.navigations.append({"url": url})
            return self._sync(_never())
        return super().goto(url, wait_until=wait_until, timeout=timeout)
