"""Q10c: a crashed Chromium's leftovers must not stop every LaunchAgent from starting.

Incident 2026-11-20..22 (host1): a Chromium crash left ``tmp/browser/playwright_chromiumdev_profile-*``
with dangling SingletonCookie/SingletonLock symlinks; ``mi-service`` refused every launch (exit 78)
for ~46 h. ``mi-service`` now sweeps stale Playwright temp directories (only those, only when idle
and old, never following symlinks) before the containment check, and the refusal reason lands in
the service log. The sweep's allowlist is exactly ``playwright_chromiumdev_profile-*`` and
``playwright-artifacts-*`` (binding spec); a browser run's private directory is named
``playwright-artifacts-mi-<pid>-<random>``, so it is one of them. Since Q10d the browser scratch
lives in its own root, ``MI_DATA_ROOT/browser-tmp``, which only the browser services sweep and
check (tests/ops/test_live_browser_profiles.py); they sweep the old location, ``TMPDIR/browser``,
too. Scripts run against the fake volumes of ``tests/ops/conftest.py``.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from mi.collectors.browser import RUN_DIR_PREFIX
from mi.ops import OPS_DIR
from tests.ops.conftest import FakeHost, write_exe
from tests.ops.test_shell import run_wrapper

HOUR = 3600
REPO = Path(__file__).resolve().parents[2]
# The services that launch a browser sweep and check the browser root (Q10d); the others never look.
SERVICES = ["session-probes", "collect-web", "collect-telegram", "collect-disclosures"]
BROWSER = "session-probes"  # the service the sweep tests start


def browser_dir(host: FakeHost) -> Path:
    """The browser scratch root, MI_DATA_ROOT/browser-tmp (made if missing)."""
    path = host.cfg.data_root / "browser-tmp"
    path.mkdir(parents=True, exist_ok=True)
    return path


def crashed_profile(
    host: FakeHost,
    name: str = "playwright_chromiumdev_profile-bebXqj",
    *,
    age: float = 6 * HOUR,
    base: Path | None = None,
) -> Path:
    """The profile a crashed Chromium left directly in ``base`` (default: the browser root):
    dangling Singleton* links, ``age`` seconds old. Only the sweep takes it: no browser run
    makes a profile there, so the start check accepts its links only once it is gone."""
    profile = (browser_dir(host) if base is None else base) / name
    (profile / "Default").mkdir(parents=True)
    (profile / "Default" / "Cookies").write_text("cookie jar")
    (profile / "SingletonCookie").symlink_to("1234567890")
    (profile / "SingletonLock").symlink_to("host.local-4242")
    (profile / "SingletonSocket").symlink_to("/tmp/scoped_dirAb12Cd/SingletonSocket")
    old = time.time() - age
    os.utime(profile, (old, old))
    return profile


def start(host: FakeHost, service: str = "workers") -> subprocess.CompletedProcess:
    return (
        run_wrapper(host, "mi-service")
        if service == "workers"
        else host.run("mi-service", service, str(host.env_file))
    )


def service_log(host: FakeHost, service: str = "workers") -> str:
    return (host.cfg.log_dir / f"{service}.log").read_text()


@pytest.fixture
def idle_lsof(fake_host: FakeHost) -> None:
    """Pin lsof to 'nothing has anything open' so the host's real processes cannot interfere."""
    write_exe(fake_host.stub_bin / "lsof", "#!/bin/bash\nexit 1\n")


def lsof_as_on_macos(host: FakeHost, *, unreadable: str = "") -> None:
    """Stand in for macOS lsof (/usr/sbin/lsof 4.91) with lsof's own option handling (main.c):
    options apply strictly left to right, and a +D tree is scanned as soon as +D is read, under
    the warning setting in force at that point. Warnings are on by default ("+|-w Warnings (+)"
    in ``lsof -h``); -t (terse output) also selects -w, which turns them off, and +w turns them
    back on. With ``unreadable``, the scanned tree holds that subdirectory and lsof cannot open
    it (arg.c enter_dir): it skips the subtree, finds no open file and exits 1, and only a
    warning, printed only while warnings are on, says the scan was incomplete. Any other option
    is refused as illegal (status 1, a message on stderr)."""
    write_exe(
        host.stub_bin / "lsof",
        "#!/bin/bash\n"
        f"unreadable={shlex.quote(unreadable)} warnings=on\n"
        + textwrap.dedent(
            """\
            while (($#)); do
              case $1 in
                -t | -w) warnings=off ;; # -t selects -w
                +w) warnings=on ;;
                +D)
                  (($# >= 2)) || { echo "lsof: +D not followed by a directory path" >&2; exit 1; }
                  if [[ -n $unreadable && -d $2/$unreadable && $warnings == on ]]; then
                    echo "lsof: WARNING: can't opendir($2/$unreadable): Permission denied" >&2
                  fi
                  shift ;;
                *) echo "lsof: illegal option: $1" >&2; exit 1 ;;
              esac
              shift
            done
            exit 1 # no open file below the tree
            """
        ),
    )


def test_a_fresh_profile_with_dangling_singleton_links_no_longer_refuses(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    """The incident of 2026-11-23/24: a fresh (live) profile's Singleton* links dangle by design
    and used to refuse every start; since Q10d, in a browser run's directory of the browser root,
    they are accepted (the run is kept, not swept, and nothing is refused).
    tests/ops/test_live_browser_profiles.py has the rest."""
    run = dir_with_crashed_profile(fake_host, RUN_NAME, age=5)
    result = start(fake_host, BROWSER)
    assert result.returncode == 0, service_log(fake_host, BROWSER)
    assert "dangling" not in service_log(fake_host, BROWSER)
    assert os.path.islink(run / PROFILE_NAME / "SingletonLock")


def test_a_fresh_profile_outside_a_run_directory_is_kept_but_refused(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    """No browser run makes a profile directly in the browser root: its dangling links are not
    Chromium's links in a run, so a browser service refuses while the grace keeps it."""
    profile = crashed_profile(fake_host, age=5)
    assert start(fake_host, BROWSER).returncode == 78
    assert "dangling" in service_log(fake_host, BROWSER)
    assert os.path.islink(profile / "SingletonLock")


@pytest.mark.parametrize("service", SERVICES)
def test_stale_playwright_profile_with_dangling_links_no_longer_blocks_start(
    fake_host: FakeHost, idle_lsof: None, service: str
) -> None:
    profile = crashed_profile(fake_host)
    result = start(fake_host, service)
    assert result.returncode == 0, result.stdout + result.stderr
    if service == BROWSER:  # the collectors' kind flags are off in the fake host: they skip
        assert (fake_host.cfg.pg_root / "mi-args").exists()  # the service ran
    assert not os.path.lexists(profile)
    log = service_log(fake_host, service)
    assert "removed stale browser temp dir" in log and str(profile) in log


def test_stale_artifacts_dir_is_swept_too(fake_host: FakeHost, idle_lsof: None) -> None:
    artifacts = browser_dir(fake_host) / "playwright-artifacts-Zk3a9Q"
    artifacts.mkdir()
    (artifacts / "trace.zip").write_text("x")
    old = time.time() - 6 * HOUR
    os.utime(artifacts, (old, old))
    assert start(fake_host, BROWSER).returncode == 0
    assert not artifacts.exists()


def test_every_removal_is_logged(fake_host: FakeHost, idle_lsof: None) -> None:
    names = ["playwright_chromiumdev_profile-aaaaaa", "playwright_chromiumdev_profile-bbbbbb"]
    profiles = [crashed_profile(fake_host, n) for n in names]
    assert start(fake_host, BROWSER).returncode == 0
    log = service_log(fake_host, BROWSER)
    for profile in profiles:
        assert f"removed stale browser temp dir {profile}" in log


def test_a_young_profile_is_left_alone_within_the_grace_period(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    profile = dir_with_crashed_profile(fake_host, RUN_NAME, age=60) / PROFILE_NAME
    result = start(fake_host, BROWSER)
    assert result.returncode == 0  # kept; its Singleton* links do not refuse the start
    assert os.path.lexists(profile / "SingletonLock")


def test_a_profile_used_by_a_live_chromium_is_left_alone(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    profile = dir_with_crashed_profile(fake_host, RUN_NAME) / PROFILE_NAME
    live = subprocess.Popen(  # a "Chromium" whose --user-data-dir points at the profile
        [sys.executable, "-c", "import time; time.sleep(60)", f"--user-data-dir={profile}"]
    )
    try:
        result = start(fake_host, BROWSER)
    finally:
        live.kill()
        live.wait()
    assert result.returncode == 0
    assert os.path.lexists(profile / "SingletonLock")
    assert "removed stale" not in service_log(fake_host, BROWSER)


def test_a_profile_with_files_open_by_a_process_is_left_alone(fake_host: FakeHost) -> None:
    profile = dir_with_crashed_profile(fake_host, RUN_NAME) / PROFILE_NAME
    write_exe(fake_host.stub_bin / "lsof", "#!/bin/bash\necho 4242\n")  # something holds it open
    result = start(fake_host, BROWSER)
    assert result.returncode == 0
    assert os.path.lexists(profile / "SingletonLock")


def test_real_lsof_sees_an_open_file_in_the_profile(fake_host: FakeHost) -> None:
    profile = dir_with_crashed_profile(fake_host, RUN_NAME) / PROFILE_NAME
    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys, time; f = open(sys.argv[1]); time.sleep(60)",
         str(profile / "Default" / "Cookies")]
    )  # fmt: skip
    time.sleep(0.5)
    try:
        result = start(fake_host, BROWSER)
    finally:
        holder.kill()
        holder.wait()
    assert result.returncode == 0
    assert os.path.lexists(profile / "SingletonLock")


@pytest.mark.parametrize(
    "stub",
    [
        'echo "lsof: WARNING: can\'t stat() apfs file system" >&2\nexit 2\n',
        "echo 'lsof: cannot read directory' >&2\nexit 1\n",
        "exit 127\n",
    ],
    ids=["error-exit-2", "warning-with-exit-1", "crashed"],
)
def test_an_inconclusive_lsof_scan_keeps_the_profile(fake_host: FakeHost, stub: str) -> None:
    """lsof that could not finish its scan (a traversal error, a non-0/1 status, anything on
    stderr) proves nothing: the profile may be in use, so it is kept (fail closed)."""
    profile = dir_with_crashed_profile(fake_host, RUN_NAME) / PROFILE_NAME
    write_exe(fake_host.stub_bin / "lsof", "#!/bin/bash\n" + stub)
    result = start(fake_host, BROWSER)
    assert result.returncode == 0
    assert os.path.lexists(profile / "SingletonLock")
    log = service_log(fake_host, BROWSER)
    assert "keeping browser temp dir" in log and "removed stale" not in log


def test_lsof_that_finds_nothing_cleanly_allows_the_sweep(fake_host: FakeHost) -> None:
    profile = crashed_profile(fake_host)
    write_exe(fake_host.stub_bin / "lsof", "#!/bin/bash\nexit 1\n")  # exit 1, no output: no files
    assert start(fake_host, BROWSER).returncode == 0
    assert not os.path.lexists(profile)


def test_an_lsof_scan_that_skipped_a_subtree_it_could_not_read_keeps_the_profile(
    fake_host: FakeHost,
) -> None:
    """Review round 4: lsof skips a subtree it cannot open and still ends "nothing open"
    (status 1, no output); only its warning says the scan was incomplete. The sweep ran
    ``lsof -t``, and -t also turns warnings off, so it took such a scan for an idle profile and
    removed the profile. It now turns warnings back on (+w after -t, before +D): the warning
    arrives, and the profile is kept with the warning as the logged reason."""
    run = dir_with_crashed_profile(fake_host, RUN_NAME)
    profile = run / PROFILE_NAME
    lsof_as_on_macos(fake_host, unreadable=f"{PROFILE_NAME}/Default")
    result = start(fake_host, BROWSER)
    assert result.returncode == 0  # kept; its Singleton* links do not refuse the start
    assert (profile / "Default" / "Cookies").read_text() == "cookie jar"
    assert os.path.lexists(profile / "SingletonLock")
    assert removed_dirs(fake_host) == []
    warning = (
        f"lsof: WARNING: can't opendir(./{run.name}/{PROFILE_NAME}/Default): Permission denied"
    )
    reason = f"lsof could not verify it (status 1: {warning})"
    assert f"keeping browser temp dir {run} ({reason})" in service_log(fake_host, BROWSER)


def test_a_complete_lsof_scan_with_warnings_on_still_allows_the_sweep(fake_host: FakeHost) -> None:
    """The same lsof with nothing it cannot read: warnings on, nothing to warn about, nothing
    open (status 1, no output). The profile goes: turning warnings on does not make every scan
    inconclusive."""
    profile = crashed_profile(fake_host)
    lsof_as_on_macos(fake_host)
    assert start(fake_host, BROWSER).returncode == 0, service_log(fake_host, BROWSER)
    assert not os.path.lexists(profile)
    assert removed_dirs(fake_host) == [str(profile)]


def test_real_lsof_sees_a_file_held_open_by_a_process_that_does_not_name_the_path(
    fake_host: FakeHost,
) -> None:
    """The holder's argv does not contain the directory, so the process-table check cannot find
    it: only lsof can."""
    profile = dir_with_crashed_profile(fake_host, RUN_NAME) / PROFILE_NAME
    holder = subprocess.Popen(
        [sys.executable, "-c", "import os, time; f = open(os.environ['HELD']); time.sleep(60)"],
        env={**os.environ, "HELD": str(profile / "Default" / "Cookies")},
    )
    time.sleep(0.5)
    try:
        result = start(fake_host, BROWSER)
    finally:
        holder.kill()
        holder.wait()
    assert result.returncode == 0
    assert os.path.lexists(profile / "SingletonLock")
    assert "keeping browser temp dir" in service_log(fake_host, BROWSER)


@pytest.mark.skipif(
    sys.platform != "darwin" or os.geteuid() == 0,
    reason="the macOS lsof, run by a user who cannot open a mode 000 directory",
)
def test_real_lsof_reports_a_subtree_it_cannot_read_and_the_profile_is_kept(
    fake_host: FakeHost,
) -> None:
    """The installed lsof itself (macOS /usr/sbin/lsof): with the sweep's flags it warns about
    a subdirectory of the profile that it cannot open, so the profile is kept. With ``-t``
    alone it said nothing and exited 1, and the sweep removed what it could of the profile."""
    run = dir_with_crashed_profile(fake_host, RUN_NAME)
    profile = run / PROFILE_NAME
    locked = profile / "Default"
    locked.chmod(0)
    try:
        result = start(fake_host, BROWSER)
    finally:
        locked.chmod(0o755)
    # kept, and the unreadable subtree cannot be checked for links: a browser service refuses
    assert result.returncode == 78
    assert "cannot be read" in service_log(fake_host, BROWSER)
    assert (locked / "Cookies").read_text() == "cookie jar"
    assert os.path.lexists(profile / "SingletonLock")
    assert removed_dirs(fake_host) == []
    log = service_log(fake_host, BROWSER)
    assert f"keeping browser temp dir {run} (lsof could not verify it (status 1: " in log
    assert f"can't opendir(./{run.name}/{PROFILE_NAME}/Default): Permission denied" in log


RUN_NAME = f"{RUN_DIR_PREFIX}4242-0a1b2c3d4e5f"  # playwright-artifacts-mi-<pid>-<random>
PROFILE_NAME = "playwright_chromiumdev_profile-xYz123"


def dir_with_crashed_profile(
    host: FakeHost, name: str, *, age: float = 6 * HOUR, base: Path | None = None
) -> Path:
    """A directory directly below ``base`` (default: the browser root) holding a crashed
    Chromium's profile, ``PROFILE_NAME``, and its process singleton (dangling Singleton* links;
    the socket directory, with its own cookie link, in the run directory, Chromium's temporary
    directory). With ``RUN_NAME``, what a hard-killed browser run leaves: its private directory
    (RunScratch) with what its driver and Chromium made there."""
    from tests.collectors.fake_browser_processes import bind_socket

    run = (browser_dir(host) if base is None else base) / name
    profile = run / PROFILE_NAME
    sockets = run / "org.chromium.Chromium.AbCd12"
    (profile / "Default").mkdir(parents=True)
    (profile / "Default" / "Cookies").write_text("cookie jar")
    sockets.mkdir()
    (profile / "SingletonLock").symlink_to("somehost-4242")
    (profile / "SingletonCookie").symlink_to("1234567890")
    (profile / "RunningChromeVersion").symlink_to("142.0.7444.0")
    (profile / "SingletonSocket").symlink_to(sockets / "SingletonSocket")
    (sockets / "SingletonCookie").symlink_to("1234567890")
    bind_socket(sockets / "SingletonSocket")
    old = time.time() - age
    for path in (profile, sockets, run):
        os.utime(path, (old, old))
    return run


def removed_dirs(host: FakeHost, service: str = BROWSER) -> list[str]:
    """The directories the sweep logged as removed, in order."""
    removed = r"removed stale browser temp dir (.+) \(older than"
    return re.findall(removed, service_log(host, service))


def test_a_stale_per_run_scratch_directory_with_its_profile_is_swept(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    run = dir_with_crashed_profile(fake_host, RUN_NAME)
    assert run.name.startswith("playwright-artifacts-")
    assert start(fake_host, BROWSER).returncode == 0
    assert not os.path.lexists(run)
    assert f"removed stale browser temp dir {run}" in service_log(fake_host, BROWSER)


def test_a_fresh_or_live_per_run_scratch_directory_is_left_alone(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    run = dir_with_crashed_profile(fake_host, RUN_NAME, age=60)
    assert (
        start(fake_host, BROWSER).returncode == 0
    )  # kept either way: its Singleton* links do not refuse the start
    assert os.path.lexists(run)
    old = time.time() - 6 * HOUR
    os.utime(run, (old, old))
    profile = run / PROFILE_NAME
    live = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", f"--user-data-dir={profile}"]
    )
    try:
        assert start(fake_host, BROWSER).returncode == 0
    finally:
        live.kill()
        live.wait()
    assert os.path.lexists(run)


# A real BrowserClient (stand-in driver and Chromium processes, tests/collectors) is killed
# outright mid-run: no close(), finalizer, atexit or signal handler of it runs.
HARD_KILLED_CLIENT = textwrap.dedent(
    """
    import json, os, signal, sys
    from pathlib import Path
    from mi.collectors.browser import BrowserClient, BrowserSettings
    from mi.collectors.browser_guard import BrowserLimits
    from tests.collectors.fake_browser_processes import ProcessLauncher
    from tests.collectors.test_browser import HEALTHY, URL

    # The driver makes its profile in $TMPDIR and, as after a crash or a kill, nothing removes
    # it: Chromium's Singleton* links in it dangle.
    launcher = ProcessLauncher(profiles=True, playwright_removes_profile=False)
    launcher.world.page(URL, HEALTHY)
    client = BrowserClient(
        BrowserSettings(data_root=Path(sys.argv[1]), delay_seconds=0,
                        limits=BrowserLimits(min_free_mb=0, slot_wait_seconds=0)),
        playwright_factory=launcher.factory,
        hop_transport=launcher.world.hop_transport(),
    )
    client.get(URL)
    (profile,) = launcher.profile_dirs
    print(json.dumps({"profile": str(profile), "groups": launcher.chromium_groups}), flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
    """
)


def test_what_a_hard_killed_browser_client_leaves_is_swept_once_its_chromium_is_gone(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    """Recovery after a hard kill, end to end with the client's real directory naming: the
    killed client's private TMPDIR holds its profile with dangling Singleton* links. The sweep
    keeps it while the orphaned Chromium (spawned detached, so it outlives the client) runs from
    it, and the next start after Chromium is gone removes it."""
    from tests.collectors.fake_browser_processes import wait_until_dead

    root = fake_host.cfg.data_root
    errors = fake_host.base / "hard-killed-client.stderr"
    # stderr goes to a file: the orphaned Chromium inherits it and keeps it open, so a pipe
    # would not reach EOF; stdout is the child's alone.
    with errors.open("w") as err:
        child = subprocess.Popen(
            [sys.executable, "-c", HARD_KILLED_CLIENT, str(root)],
            cwd=REPO,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        )
        try:
            out, _ = child.communicate(timeout=120)
        finally:
            if child.poll() is None:  # it hung before killing itself: a failure, not a leak
                child.kill()
                child.wait()
    assert child.returncode == -signal.SIGKILL, out + errors.read_text()
    left = json.loads(out)
    groups: list[int] = left["groups"]
    try:
        profile = Path(left["profile"])
        run = profile.parent
        assert run.parent == browser_dir(fake_host)  # the client's own run, in the browser root
        assert os.path.islink(profile / "SingletonLock")
        assert not os.path.exists(profile / "SingletonLock")  # dangling
        old = time.time() - 6 * HOUR  # long past the grace period
        os.utime(run, (old, old))
        assert start(fake_host, BROWSER).returncode == 0, service_log(
            fake_host, BROWSER
        )  # kept, and its Singleton* links do not refuse it
        assert os.path.lexists(profile / "SingletonLock")
        assert f"keeping browser temp dir {run}" in service_log(fake_host, BROWSER)
        for group in groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        assert all(wait_until_dead(group) == [] for group in groups)
        result = start(fake_host, BROWSER)
        assert result.returncode == 0, service_log(fake_host, BROWSER)
        assert not os.path.lexists(run)
        assert removed_dirs(fake_host) == [str(run)]
        # what else the client made in the browser root is not the sweep's
        assert (browser_dir(fake_host) / "downloads").is_dir()
        assert (browser_dir(fake_host) / "slots").is_dir()
    finally:
        for group in groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)


# --- the allowlist is exactly playwright_chromiumdev_profile-* and playwright-artifacts-* ------


SWEPT = [
    "playwright_chromiumdev_profile-aB3dE9",
    "playwright-artifacts-Zk3a9Q",
    "playwright-artifacts-mi-4242-0a1b2c3d4e5f",  # a BrowserClient's private TMPDIR
]
KEPT = [
    "mi-run-1234-abcdefabcdef",  # the name an earlier draft gave the private TMPDIR
    "playwright_firefoxdev_profile-cC4fG1",
    "playwright_chromiumdev_profile",
    "xplaywright-artifacts-1",
    "chromium-artifacts-2",
    "scratch-profile",
    "downloads",
    "slots",
]


def test_the_sweep_removes_exactly_the_two_allowlisted_name_patterns(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    """Every candidate is a stale (6 h), unused, real directory directly in the browser root,
    without links: only the two binding patterns are removed, every other name stays."""
    base = browser_dir(fake_host)
    old = time.time() - 6 * HOUR
    for name in SWEPT + KEPT:
        (base / name / "Default").mkdir(parents=True)
        (base / name / "Default" / "Cookies").write_text("cookie jar")
        os.utime(base / name, (old, old))
    assert start(fake_host, BROWSER).returncode == 0
    assert sorted(p.name for p in base.iterdir()) == sorted(KEPT)
    assert sorted(removed_dirs(fake_host)) == sorted(str(base / name) for name in SWEPT)


def test_an_unrelated_stale_mi_run_directory_is_not_swept(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    """A stale, unused mi-run-* directory, even one holding a Playwright profile, is not on the
    allowlist: the sweep neither removes it nor descends into it."""
    unrelated = browser_dir(fake_host) / "mi-run-4242-0a1b2c3d4e5f"
    profile = unrelated / "playwright_chromiumdev_profile-xYz123"
    (profile / "Default").mkdir(parents=True)
    (profile / "Default" / "Cookies").write_text("cookie jar")
    old = time.time() - 6 * HOUR
    for path in (profile, unrelated):
        os.utime(path, (old, old))
    assert start(fake_host, BROWSER).returncode == 0
    assert (profile / "Default" / "Cookies").read_text() == "cookie jar"
    assert removed_dirs(fake_host) == []


def test_dangling_links_in_an_unrelated_stale_mi_run_directory_still_refuse(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    """The guard is not weakened for it either: the profile in a stale mi-run-* directory keeps
    its dangling links, and they refuse the start (exit 78) even though the sweep ran and took
    the allowlisted profile next to it."""
    unrelated = dir_with_crashed_profile(fake_host, "mi-run-4242-0a1b2c3d4e5f")
    sweepable = crashed_profile(fake_host)
    result = start(fake_host, BROWSER)
    assert result.returncode == 78
    assert not (fake_host.cfg.pg_root / "mi-args").exists()  # the service did not run
    assert not os.path.lexists(sweepable)
    lock = unrelated / PROFILE_NAME / "SingletonLock"
    assert os.path.islink(lock) and os.readlink(lock) == "somehost-4242"
    assert removed_dirs(fake_host) == [str(sweepable)]
    (refusal,) = [
        line for line in service_log(fake_host, BROWSER).splitlines() if "exit 78" in line
    ]
    assert "dangling" in refusal and str(unrelated) in refusal


def test_only_playwright_named_directories_are_swept(fake_host: FakeHost, idle_lsof: None) -> None:
    other = browser_dir(fake_host) / "scratch-profile"
    other.mkdir()
    (other / "SingletonLock").symlink_to("nowhere")
    old = time.time() - 6 * HOUR
    os.utime(other, (old, old))
    crashed_profile(fake_host)
    result = start(fake_host, BROWSER)
    assert result.returncode == 78 and "dangling" in service_log(fake_host, BROWSER)
    assert os.path.lexists(other / "SingletonLock")


def test_dangling_links_elsewhere_still_refuse(fake_host: FakeHost, idle_lsof: None) -> None:
    """The containment guard is not weakened: a dangling link in a cache is refused, even with
    a sweepable profile next to it."""
    crashed_profile(fake_host)
    link = fake_host.cfg.data_root / "cache" / "xdg" / "dangling"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(fake_host.cfg.data_root / "missing")
    result = start(fake_host, BROWSER)
    assert result.returncode == 78
    assert "dangling" in service_log(fake_host, BROWSER)
    assert not (fake_host.cfg.pg_root / "mi-args").exists()


def test_symlinks_are_never_followed_while_sweeping(
    fake_host: FakeHost, tmp_path: Path, idle_lsof: None
) -> None:
    outside = tmp_path / "outside"
    (outside / "keep").mkdir(parents=True)
    (outside / "keep" / "precious").write_text("data")
    profile = crashed_profile(fake_host)
    (profile / "escape").symlink_to(outside)  # a link out of the stale profile
    (profile / "Default" / "up").symlink_to(outside / "keep")
    old = time.time() - 6 * HOUR
    os.utime(profile, (old, old))  # adding the links touched it
    # a top-level look-alike that is a symlink, not a directory
    lookalike = browser_dir(fake_host) / "playwright-artifacts-linked"
    lookalike.symlink_to(outside)
    assert start(fake_host, BROWSER).returncode == 78  # the look-alike symlink leaves the data root
    assert not os.path.lexists(profile)
    assert (outside / "keep" / "precious").read_text() == "data"
    assert os.path.lexists(lookalike)  # never followed, never removed


@pytest.mark.parametrize("where", ["browser-tmp", "tmp/browser"])
def test_a_symlinked_browser_directory_is_not_swept(
    fake_host: FakeHost, tmp_path: Path, idle_lsof: None, where: str
) -> None:
    """Neither the browser root nor the old location is entered through a symlink: the stale
    directory it leads to stays, and the start check refuses the link."""
    outside = tmp_path / "outside"
    stale = outside / "playwright_chromiumdev_profile-xyz"
    stale.mkdir(parents=True)
    old = time.time() - 6 * HOUR
    os.utime(stale, (old, old))
    link = fake_host.cfg.data_root.joinpath(*where.split("/"))
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)
    result = start(fake_host, BROWSER)
    assert result.returncode == 78
    assert stale.exists()


def swap_during_lsof(host: FakeHost, path: Path, outside: Path) -> Path:
    """An lsof that, while the sweep waits for it, moves ``path`` aside (inside the data root)
    and puts a symlink to ``outside`` in its place, then reports nothing open. Returns where the
    checked directory ends up."""
    moved = path.with_name(path.name + "-moved")
    write_exe(
        host.stub_bin / "lsof",
        "#!/bin/bash\n"
        f"if [[ ! -L {shlex.quote(str(path))} ]]; then\n"
        f"  mv -- {shlex.quote(str(path))} {shlex.quote(str(moved))}\n"
        f"  ln -s -- {shlex.quote(str(outside))} {shlex.quote(str(path))}\n"
        "fi\nexit 1\n",
    )
    return moved


@pytest.mark.parametrize("swapped", ["browser-tmp", "tmp/browser", "tmp"])
def test_a_directory_swapped_for_a_symlink_mid_sweep_cannot_redirect_the_removal(
    fake_host: FakeHost, tmp_path: Path, swapped: str
) -> None:
    """Review round 2: the sweep checked TMPDIR/browser, then removed each candidate by its
    absolute path after lsof. Replacing TMPDIR/browser (or TMPDIR) by a symlink while lsof runs
    sent that removal to a same-named directory outside the data root. The removal now resolves
    against the directory the sweep entered and checked, so only the checked profile goes: in
    the browser root (Q10d) as in the old location."""
    root = fake_host.cfg.data_root
    if swapped == "browser-tmp":
        base = path = browser_dir(fake_host)
    else:
        base = root / "tmp" / "browser"
        base.mkdir(parents=True)
        path = base if swapped == "tmp/browser" else root / "tmp"
    profile = crashed_profile(fake_host, base=base)
    relative = profile.relative_to(path)
    outside = tmp_path / "outside"
    twin = outside / relative
    (twin / "Default").mkdir(parents=True)
    (twin / "sentinel").write_text("must survive")
    old = time.time() - 6 * HOUR
    os.utime(twin, (old, old))
    moved = swap_during_lsof(fake_host, path, outside)
    result = start(fake_host, BROWSER)
    assert (twin / "sentinel").read_text() == "must survive", service_log(fake_host, BROWSER)
    assert (twin / "Default").is_dir()
    # what was checked, and only that, was removed: it now lies in the moved directory
    assert not os.path.lexists(moved / relative)
    assert os.path.islink(path) and removed_dirs(fake_host) == [str(profile)]
    # the guard then judges the symlinked directory itself: it leaves the data root
    assert result.returncode == 78
    assert not (fake_host.cfg.pg_root / "mi-args").exists()


def test_a_candidate_swapped_for_a_symlink_mid_sweep_is_not_followed(
    fake_host: FakeHost, tmp_path: Path
) -> None:
    """The candidate itself replaced by a symlink while lsof runs: only the link may go."""
    profile = crashed_profile(fake_host)
    outside = tmp_path / "outside"
    (outside / "Default").mkdir(parents=True)
    (outside / "sentinel").write_text("must survive")
    swap_during_lsof(fake_host, profile, outside)
    start(fake_host, BROWSER)
    assert (outside / "sentinel").read_text() == "must survive"
    assert (outside / "Default").is_dir()
    assert str(profile) not in removed_dirs(fake_host)


def test_grace_period_is_configurable_through_the_environment(
    fake_host: FakeHost, idle_lsof: None
) -> None:
    run = dir_with_crashed_profile(fake_host, RUN_NAME, age=2 * HOUR)
    fake_host.env_file.write_text(
        fake_host.env_file.read_text() + "\nMI_BROWSER_TMP_GRACE_MINUTES=240\n"
    )
    assert (
        start(fake_host, BROWSER).returncode == 0
    )  # kept, and its Singleton* links do not refuse the start
    assert os.path.lexists(run)


# --- the refusal reason reaches the service log --------------------------------------------


@pytest.mark.parametrize("service", SERVICES)
def test_cache_refusals_are_written_to_the_service_log(fake_host: FakeHost, service: str) -> None:
    link = fake_host.cfg.data_root / "cache" / "xdg" / "dangling"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(fake_host.cfg.data_root / "missing")
    result = start(fake_host, service)
    assert result.returncode == 78
    log = service_log(fake_host, service)
    assert "refused" in log and "dangling" in log and str(link.parent) in log
    assert "exit 78" in log


def test_tmpdir_refusal_is_written_to_the_service_log(fake_host: FakeHost, tmp_path: Path) -> None:
    (fake_host.cfg.data_root / "tmp").symlink_to(tmp_path)
    assert start(fake_host).returncode == 78
    assert "outside" in service_log(fake_host)


def test_a_failing_start_step_is_logged_with_its_status(fake_host: FakeHost) -> None:
    write_exe(fake_host.cfg.mi_bin, "#!/bin/bash\nexit 3\n")
    fake_host.env_file.write_text(fake_host.env_file.read_text() + "\nMI_COLLECT_ENABLE_WEB=1\n")
    result = start(fake_host, "collect-web")
    assert result.returncode == 3
    log = service_log(fake_host, "collect-web")
    assert "exited with status 3" in log


def test_a_clean_start_does_not_log_a_failure(fake_host: FakeHost) -> None:
    assert start(fake_host).returncode == 0
    log = service_log(fake_host)
    assert "starting workers" in log
    assert "refused" not in log and "exited with status" not in log


# --- the health-watch agent and the log it reads ---------------------------------------------


def test_health_watch_runs_mi_health_watch_through_the_same_guards(fake_host: FakeHost) -> None:
    assert start(fake_host, "health-watch").returncode == 0
    assert (fake_host.cfg.pg_root / "mi-args").read_text().split() == ["health-watch"]
    assert "starting health-watch" in service_log(fake_host, "health-watch")


def test_health_watch_is_rendered_as_a_periodic_background_agent(fake_host: FakeHost) -> None:
    from tests.ops.test_render import load_plist

    plist = load_plist(fake_host.base / "rendered", "health-watch")
    assert plist["Label"] == "com.mi.health-watch"
    assert plist["ProgramArguments"][4:] == ["health-watch", str(fake_host.env_file)]
    assert plist["StartInterval"] == 600 and "StartCalendarInterval" not in plist
    assert "KeepAlive" not in plist and plist["ProcessType"] == "Background"
    assert plist["StandardOutPath"] == plist["StandardErrorPath"] == "/dev/null"
    assert plist["EnvironmentVariables"]["TMPDIR"].endswith("/tmp")


def test_repeated_refusals_in_the_service_log_become_a_health_alert(fake_host: FakeHost) -> None:
    """End to end: what mi-service writes is what `mi health` reads (the 46 h incident would
    have alerted after three starts)."""
    from datetime import UTC, datetime

    from mi.health import AlertThresholds, HealthReport, evaluate_alerts
    from mi.health.services import service_failures

    link = fake_host.cfg.data_root / "cache" / "xdg" / "dangling"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(fake_host.cfg.data_root / "missing")
    for _ in range(3):
        assert start(fake_host).returncode == 78
    now = datetime.now(UTC)
    failures = service_failures(fake_host.cfg.log_dir, now=now)
    report = HealthReport(generated_at=now, stages=(), sources=())
    (alert,) = evaluate_alerts(report, AlertThresholds(), failures).alerts
    assert alert.subject == "workers" and "3 consecutive" in alert.message
    assert "dangling" in alert.message
    # once the link is fixed the service starts, and the alert clears
    link.unlink()
    assert start(fake_host).returncode == 0
    assert service_failures(fake_host.cfg.log_dir, now=datetime.now(UTC)) == ()


# --- one record per invocation: a service that exits after start is a failed start -------------


def dangling_cache_link(host: FakeHost) -> Path:
    link = host.cfg.data_root / "cache" / "xdg" / "dangling"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(host.cfg.data_root / "missing")
    return link


def failures_of(host: FakeHost, service: str = "workers"):
    from datetime import UTC, datetime

    from mi.health.services import failure_streak, parse_events

    events = parse_events(service_log(host, service))
    return failure_streak(service, events), datetime.now(UTC)


def test_a_service_that_exits_after_start_is_a_failed_start_each_time(fake_host: FakeHost) -> None:
    """Three workers invocations that exit 17 once the service is running (the wrapper used to
    exec, so it could not report that): three failures, with the status."""
    write_exe(fake_host.cfg.mi_bin, "#!/bin/bash\nexit 17\n")
    for _ in range(3):
        assert start(fake_host).returncode == 17  # the service's own status, as before
    failure, now = failures_of(fake_host)
    assert failure is not None and failure.failures == 3
    assert failure.reason == "exited with status 17"
    from mi.health.services import repeated

    assert repeated(failure, now)


def test_a_service_killed_by_a_signal_is_a_failed_start(fake_host: FakeHost) -> None:
    write_exe(fake_host.cfg.mi_bin, "#!/bin/bash\nkill -SEGV $$\n")
    assert start(fake_host).returncode == 128 + 11
    failure, _ = failures_of(fake_host)
    assert failure is not None and failure.reason == "exited with status 139"


def test_a_successful_start_between_refusals_ends_the_streak(fake_host: FakeHost) -> None:
    """Two refusals, a start that worked, then one later refusal: one failure, not three."""
    link = dangling_cache_link(fake_host)
    assert [start(fake_host).returncode for _ in range(2)] == [78, 78]
    link.unlink()
    assert start(fake_host).returncode == 0
    link.symlink_to(fake_host.cfg.data_root / "missing")
    assert start(fake_host).returncode == 78
    failure, now = failures_of(fake_host)
    assert failure is not None and failure.failures == 1
    from mi.health.services import repeated

    assert not repeated(failure, now)


def test_every_log_line_of_an_invocation_carries_its_id(fake_host: FakeHost) -> None:
    assert start(fake_host).returncode == 0
    assert start(fake_host).returncode == 0
    import re

    ids = re.findall(r"mi-service\[workers:(\d+-\d+)\]: starting workers", service_log(fake_host))
    assert len(ids) == 2 and ids[0] != ids[1]


FAKE_SERVICE = """#!{python}
import os, signal, sys, time
root = os.environ["MI_PG_ROOT"]
def stop(signum, frame):
    open(os.path.join(root, "service-signal"), "w").write(signal.Signals(signum).name)
    sys.exit(int(os.environ.get("STOP_STATUS", "0")))
signal.signal(signal.SIGTERM, stop)
open(os.path.join(root, "service-started"), "w").write(str(os.getpid()))
while True:
    time.sleep(0.1)
""".replace("{python}", sys.executable)


@pytest.mark.parametrize("status", [0, 143])
def test_launchd_stop_reaches_the_service_as_sigterm_and_is_not_a_failure(
    fake_host: FakeHost, status: int
) -> None:
    """Shutdown semantics: SIGTERM to the wrapper (launchctl stop) is SIGTERM to the service, the
    wrapper exits only after it, with its status; a stop is not recorded as a failed start."""
    cfg = fake_host.cfg
    write_exe(cfg.mi_bin, FAKE_SERVICE)
    proc = subprocess.Popen(
        ["/bin/bash", str(OPS_DIR / "bin" / "mi-service"), "workers", str(fake_host.env_file)],
        env={**fake_host.env(), "STOP_STATUS": str(status)},
    )
    started = cfg.pg_root / "service-started"
    deadline = time.monotonic() + 30
    while not started.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert started.exists()
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == status
    assert (cfg.pg_root / "service-signal").read_text() == "SIGTERM"
    failure, _ = failures_of(fake_host)
    assert failure is None
    assert "exited with status" not in service_log(fake_host)


def test_the_service_is_a_child_that_shares_the_launchd_process_group(fake_host: FakeHost) -> None:
    """Not detached into a group of its own: launchd's SIGKILL after ExitTimeOut reaches it."""
    cfg = fake_host.cfg
    write_exe(cfg.mi_bin, FAKE_SERVICE)
    proc = subprocess.Popen(
        ["/bin/bash", str(OPS_DIR / "bin" / "mi-service"), "workers", str(fake_host.env_file)],
        env=fake_host.env(),
        start_new_session=True,
    )
    try:
        started = cfg.pg_root / "service-started"
        deadline = time.monotonic() + 30
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert os.getpgid(int(started.read_text())) == proc.pid
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def test_an_exit_after_unterminated_output_is_still_a_failed_start(fake_host: FakeHost) -> None:
    """Review round 2: a service that printed a last line without a newline and exited 17, three
    times. Each exit record was appended to that line, the scan (which looks for a record at the
    start of a line) found none of them: zero failures. A record now starts a line of its own."""
    from mi.health.services import service_failures

    write_exe(fake_host.cfg.mi_bin, "#!/bin/bash\nprintf 'fatal: no newline'\nexit 17\n")
    assert [start(fake_host).returncode for _ in range(3)] == [17] * 3
    log = service_log(fake_host)
    exits = re.findall(r"^\S+ mi-service\[workers:\d+-\d+\]: exited with status 17$", log, re.M)
    assert len(exits) == 3, log
    assert log.count("fatal: no newline\n") == 3  # the service's output is kept as it was
    failure, now = failures_of(fake_host)
    assert failure is not None and failure.failures == 3
    assert failure.reason == "exited with status 17"
    assert [f.service for f in service_failures(fake_host.cfg.log_dir, now)] == ["workers"]


def wait_for(path: Path, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert path.exists(), path


def test_a_restart_that_is_still_running_does_not_hide_the_crashes_before_it(
    fake_host: FakeHost,
) -> None:
    """Review round 2: three exits with status 17 made an alertable streak, but as soon as the
    next start logged `starting` the scan found no failure while that child still ran. launchd
    restarts a crash-looping KeepAlive agent every 60 s, so a watcher sampling the log would
    mostly see such a start. It hides nothing now until it has run for STABLE_SECONDS, or ends."""
    from datetime import UTC, datetime, timedelta

    from mi.health.services import service_failures

    cfg = fake_host.cfg
    write_exe(cfg.mi_bin, "#!/bin/bash\nexit 17\n")
    assert [start(fake_host).returncode for _ in range(3)] == [17] * 3
    write_exe(cfg.mi_bin, FAKE_SERVICE)
    worker = subprocess.Popen(
        ["/bin/bash", str(OPS_DIR / "bin" / "mi-service"), "workers", str(fake_host.env_file)],
        env=fake_host.env(),
    )
    try:
        wait_for(cfg.pg_root / "service-started")
        assert worker.poll() is None
        found = service_failures(cfg.log_dir)
        assert [(f.service, f.failures, f.reason) for f in found] == [
            ("workers", 3, "exited with status 17")
        ]
        assert found[0].running_since is not None
        # a start that has run that long without failing is a successful one
        from mi.health.services import STABLE_SECONDS

        later = datetime.now(UTC) + timedelta(seconds=STABLE_SECONDS)
        assert service_failures(cfg.log_dir, now=later) == ()
    finally:
        worker.send_signal(signal.SIGTERM)
        assert worker.wait(timeout=30) == 0
    assert "stopped by a signal (status 0)" in service_log(fake_host)
    assert service_failures(cfg.log_dir) == ()  # a stop ends it too


def test_a_clean_end_is_recorded_and_ends_a_streak_at_once(fake_host: FakeHost) -> None:
    """The wrapper now says how every started invocation ended, so a job that succeeds after
    failures (a nightly backup) ends the streak when it ends, not STABLE_SECONDS later."""
    from mi.health.services import service_failures

    link = dangling_cache_link(fake_host)
    assert [start(fake_host).returncode for _ in range(3)] == [78] * 3
    assert [f.service for f in service_failures(fake_host.cfg.log_dir)] == ["workers"]
    link.unlink()
    assert start(fake_host).returncode == 0
    assert re.search(
        r"mi-service\[workers:\d+-\d+\]: exited cleanly$", service_log(fake_host), re.M
    )
    assert service_failures(fake_host.cfg.log_dir) == ()


# --- a shared guard failure must not silence the alert about it --------------------------------

WATCHER = """#!{python}
import json, os, sys
from pathlib import Path
os.environ["MI_ALLOW_ANY_DATA_ROOT"] = "1"
import mi.health.notify as notify
out = Path(os.environ["MI_DATA_ROOT"]) / "sent-alerts.jsonl"
def deliver(messages, settings):
    with out.open("a") as fh:
        fh.write(json.dumps(messages) + "\\n")
    return 1
notify.deliver_messages = deliver
Path(os.environ["MI_PG_ROOT"], "mi-env").write_text(
    "tmp=" + os.environ["TMPDIR"] + "\\nxdg=" + os.environ.get("XDG_CACHE_HOME", "") + "\\n"
    + "degraded=" + os.environ.get("MI_HEALTH_WATCH_DEGRADED", "") + "\\n"
)
from mi.cli import app
app(args=sys.argv[1:])
""".replace("{python}", sys.executable)


def sent_alerts(host: FakeHost) -> list[str]:
    path = host.cfg.data_root / "sent-alerts.jsonl"
    if not path.exists():
        return []
    import json

    return [m for line in path.read_text().splitlines() for m in json.loads(line)]


def test_health_watch_still_alerts_when_a_shared_cache_link_stops_every_other_service(
    fake_host: FakeHost,
) -> None:
    """The review scenario, through the real wrapper and the real `mi health-watch`: a dangling
    link in a cache dir makes workers, scheduler and backup refuse three times each; the
    watcher meets the same guard and must still run, and report the reason."""
    write_exe(fake_host.cfg.mi_bin, WATCHER)
    link = dangling_cache_link(fake_host)
    for service in ("workers", "scheduler", "backup"):
        for _ in range(3):
            result = start(fake_host, service)
            assert result.returncode == 78
    assert not (fake_host.cfg.data_root / "sent-alerts.jsonl").exists()
    result = start(fake_host, "health-watch")
    assert result.returncode == 0, service_log(fake_host, "health-watch")
    messages = sent_alerts(fake_host)
    for service in ("workers", "scheduler", "backup"):
        assert any(f"service {service}:" in m and "dangling" in m for m in messages), messages
    assert any("health-watch" in m and "dangling" in m for m in messages)  # its own refusal
    log = service_log(fake_host, "health-watch")
    assert "degraded start" in log and "starting health-watch" in log
    assert not os.path.exists(fake_host.cfg.data_root / "missing")  # nothing written through it
    assert os.path.islink(link)


def test_a_degraded_health_watch_gets_fresh_directories_inside_the_data_root(
    fake_host: FakeHost,
) -> None:
    """It runs, but with TMPDIR and the caches pointed at directories of its own, never at the
    refused ones; other services are not given that way out."""
    write_exe(fake_host.cfg.mi_bin, WATCHER)
    dangling_cache_link(fake_host)
    assert start(fake_host, "health-watch").returncode == 0
    env = (fake_host.cfg.pg_root / "mi-env").read_text()
    root = str(fake_host.cfg.data_root)
    safe = f"{root}/health-watch-safe/"
    assert f"tmp={safe}TMPDIR" in env and f"xdg={safe}XDG_CACHE_HOME" in env
    assert "dangling" in env.split("degraded=")[1]
    assert os.path.isdir(f"{safe}TMPDIR")
    assert start(fake_host, "workers").returncode == 78


def test_health_watch_with_a_healthy_host_is_not_degraded(fake_host: FakeHost) -> None:
    write_exe(fake_host.cfg.mi_bin, WATCHER)
    assert start(fake_host, "health-watch").returncode == 0
    env = (fake_host.cfg.pg_root / "mi-env").read_text()
    assert "degraded=\n" in env and "health-watch-safe" not in env
    assert "degraded start" not in service_log(fake_host, "health-watch")


def test_health_watch_refuses_an_unsafe_safe_directory(fake_host: FakeHost, tmp_path: Path) -> None:
    """The fallback directories are checked like any other: a link off the volume still refuses."""
    dangling_cache_link(fake_host)
    (fake_host.cfg.data_root / "health-watch-safe").symlink_to(tmp_path)
    result = start(fake_host, "health-watch")
    assert result.returncode == 78
    assert "outside" in service_log(fake_host, "health-watch")
    assert not list(tmp_path.iterdir())


def test_health_watch_reports_refusals_when_the_shared_log_directory_leaves_the_data_root(
    fake_host: FakeHost, tmp_path: Path
) -> None:
    """Review round 2: with logs/services a symlink out of the data root, workers, scheduler and
    backup refused three starts each (to syslog only: no log is written through that link), and
    the watcher refused at the same guard before it could report anything. It now writes its
    own log to a file of its own, runs degraded, and recovers the others' refusals from syslog."""
    cfg = fake_host.cfg
    cfg.log_dir.parent.mkdir()
    cfg.log_dir.symlink_to(tmp_path)
    write_exe(cfg.mi_bin, WATCHER)
    for service in ("workers", "scheduler", "backup"):
        assert [start(fake_host, service).returncode for _ in range(3)] == [78] * 3
    watcher = start(fake_host, "health-watch")
    assert watcher.returncode == 0, watcher.stderr
    assert not list(tmp_path.iterdir())  # nothing was written through the link
    messages = sent_alerts(fake_host)
    for service in ("workers", "scheduler", "backup"):
        assert any(
            f"service {service}: 3 consecutive failed start(s)" in m and "outside" in m
            for m in messages
        ), messages
    assert any(
        m.startswith("service health-watch: started in a degraded mode") and "outside" in m
        for m in messages
    )
    own = (cfg.data_root / "health-watch-safe" / "health-watch.log").read_text()
    assert "degraded start" in own and "starting health-watch" in own and "exited cleanly" in own
    assert start(fake_host, "workers").returncode == 78  # the others get no such way out


def test_health_watch_refuses_when_its_fallback_log_is_unsafe_too(
    fake_host: FakeHost, tmp_path: Path
) -> None:
    cfg = fake_host.cfg
    (tmp_path / "logs").mkdir()
    (tmp_path / "safe").mkdir()
    cfg.log_dir.parent.mkdir()
    cfg.log_dir.symlink_to(tmp_path / "logs")
    (cfg.data_root / "health-watch-safe").symlink_to(tmp_path / "safe")
    write_exe(cfg.mi_bin, WATCHER)
    result = start(fake_host, "health-watch")
    assert result.returncode == 78
    assert "its fallback log" in result.stderr and "outside" in result.stderr
    assert not list((tmp_path / "logs").iterdir()) and not list((tmp_path / "safe").iterdir())
    assert not (cfg.pg_root / "mi-env").exists()  # the watcher never ran


# --- a service log that takes no append -------------------------------------------------------
#
# Review round 3: the log path was checked (inside the data root, a regular file or absent), but a
# log this account cannot append to passed that check: one a manual `sudo` start left owned by
# root, one made read-only, any log on a data volume remounted read-only. The redirect into it
# then failed, and bash exited 1 before anything recorded the invocation, with its error on
# stderr, which launchd sends to /dev/null: no syslog record, no outcome, nothing to alert on;
# and health-watch, whose log shares that directory, went down the same way without trying its
# fallback log.

LOG_CAUSES = ["read-only-log", "read-only-log-directory"]


class ReadOnly:
    """Makes files (0444) and directories (0555) read-only for this account; ``undo`` (and the
    test's teardown) makes them writable again."""

    def __init__(self) -> None:
        self.paths: list[Path] = []

    def __call__(self, path: Path) -> None:
        path.chmod(0o555 if path.is_dir() else 0o444)
        self.paths.append(path)

    def undo(self) -> None:
        while self.paths:
            path = self.paths.pop()
            path.chmod(0o755 if path.is_dir() else 0o644)


@pytest.fixture
def read_only(fake_host: FakeHost) -> Iterator[ReadOnly]:
    made = ReadOnly()
    try:
        yield made
    finally:
        made.undo()  # before the fake host is removed


def unwritable_logs(read_only: ReadOnly, cause: str, *logs: Path) -> dict[Path, str | None]:
    """``logs`` take no append: each an existing read-only file, or, with no file yet, in a
    read-only directory. Returns what each holds (``None``: absent)."""
    for log in logs:
        log.parent.mkdir(parents=True, exist_ok=True)
        if cause == "read-only-log":
            log.write_text("an earlier line\n")
            read_only(log)
    if cause == "read-only-log-directory":
        for parent in dict.fromkeys(log.parent for log in logs):
            read_only(parent)
    return contents(*logs)


def contents(*paths: Path) -> dict[Path, str | None]:
    return {path: path.read_text() if path.exists() else None for path in paths}


def syslog_records(host: FakeHost) -> list[str]:
    """The records mi-service sent to syslog (``logger -t TAG -- RECORD``, the stub)."""
    path = Path(f"{host.mounts}.logger")
    lines = path.read_text().splitlines() if path.exists() else []
    return [line.partition(" -- ")[2] for line in lines]


def cannot_append(log: Path) -> str:
    return f"refused: cannot open {log} for appending (Permission denied)"


@pytest.mark.parametrize("cause", LOG_CAUSES)
def test_a_service_log_that_takes_no_append_is_a_refusal_with_its_reason(
    fake_host: FakeHost, read_only: ReadOnly, cause: str
) -> None:
    """Refused like an unsafe log path: exit 78, the whole record (with the system's reason) in
    syslog for health-watch to recover, nothing appended to the log, the service never run."""
    cfg = fake_host.cfg
    log = cfg.log_dir / "workers.log"
    before = unwritable_logs(read_only, cause, log)
    result = start(fake_host)
    assert result.returncode == 78, result.stderr
    record = re.compile(
        rf"\S+ mi-service\[workers:\d+-\d+\]: exit 78: {re.escape(cannot_append(log))}"
    )
    (logged,) = syslog_records(fake_host)
    assert record.fullmatch(logged), logged
    assert f"{logged}\n" in result.stderr
    assert contents(log) == before
    assert not (cfg.pg_root / "mi-args").exists()  # the service never ran


@pytest.mark.parametrize("cause", LOG_CAUSES)
def test_health_watch_runs_from_its_fallback_log_when_the_service_logs_take_no_append(
    fake_host: FakeHost, read_only: ReadOnly, cause: str
) -> None:
    """Shared by every agent: workers refuse (to syslog only), and the watcher, whose own log
    takes no append either, logs to its fallback log, runs degraded and reports both, with the
    reason."""
    cfg = fake_host.cfg
    write_exe(cfg.mi_bin, WATCHER)
    own, workers = cfg.log_dir / "health-watch.log", cfg.log_dir / "workers.log"
    before = unwritable_logs(read_only, cause, own, workers)
    assert [start(fake_host).returncode for _ in range(3)] == [78] * 3
    watcher = start(fake_host, "health-watch")
    assert watcher.returncode == 0, watcher.stderr
    fallback = (cfg.data_root / "health-watch-safe" / "health-watch.log").read_text()
    assert (
        "degraded start (alerting only, writes nothing through the refused path): "
        f"{cannot_append(own)}\n"
    ) in fallback
    assert "starting health-watch" in fallback and "exited cleanly" in fallback
    messages = sent_alerts(fake_host)
    assert any(
        m.startswith("service health-watch: started in a degraded mode")
        and m.endswith(cannot_append(own))
        for m in messages
    ), messages
    assert any(
        m.startswith("service workers: 3 consecutive failed start(s)")
        and m.endswith(cannot_append(workers))
        for m in messages
    ), messages
    assert contents(own, workers) == before  # nothing was appended to either
    assert start(fake_host).returncode == 78  # the others get no such way out


@pytest.mark.parametrize("cause", LOG_CAUSES)
def test_health_watch_refuses_to_syslog_when_its_fallback_log_takes_no_append_either(
    fake_host: FakeHost, read_only: ReadOnly, cause: str
) -> None:
    """A data volume remounted read-only, say: no log takes a line, so syslog is the record (both
    reasons), and the first watcher run once the logs take appends again reports the refusals."""
    cfg = fake_host.cfg
    write_exe(cfg.mi_bin, WATCHER)
    own = cfg.log_dir / "health-watch.log"
    fallback = cfg.data_root / "health-watch-safe" / "health-watch.log"
    before = unwritable_logs(read_only, cause, own, fallback)
    reason = f"{cannot_append(own)}; its fallback log: {cannot_append(fallback)}"
    for _ in range(3):
        result = start(fake_host, "health-watch")
        assert result.returncode == 78, result.stderr
        assert f"exit 78: {reason}\n" in result.stderr
    logged = syslog_records(fake_host)
    assert len(logged) == 3 and all(r.endswith(f" exit 78: {reason}") for r in logged), logged
    assert contents(own, fallback) == before
    assert not (cfg.pg_root / "mi-env").exists()  # the watcher never ran
    read_only.undo()
    assert start(fake_host, "health-watch").returncode == 0, service_log(fake_host, "health-watch")
    assert any(
        m.startswith("service health-watch: 3 consecutive failed start(s)") and reason in m
        for m in sent_alerts(fake_host)
    ), sent_alerts(fake_host)


# --- a volume that is genuinely missing -------------------------------------------------------


@pytest.mark.parametrize("service", ["workers", "health-watch"])
def test_a_missing_postgres_volume_is_in_the_service_log_of_the_data_volume(
    fake_host: FakeHost, service: str
) -> None:
    """The refusal of the second volume used to precede the log: syslog was its only record."""
    cfg = fake_host.cfg
    fake_host.mount((cfg.data_volume, "apfs"))  # the Postgres volume is not mounted
    write_exe(cfg.mi_bin, WATCHER)
    result = start(fake_host, service)
    log = service_log(fake_host, service)
    assert "refused" in log and str(cfg.pg_volume) in log
    assert not cfg.pg_root.joinpath("mi-args").exists() and not (cfg.pg_root / "logs").exists()
    if service == "workers":
        assert result.returncode == 78 and "exit 78" in log
    else:
        assert result.returncode == 0 and "degraded start" in log  # alerts: the DB is unreachable


@pytest.mark.parametrize("service", ["workers", "health-watch"])
def test_a_missing_data_volume_writes_nothing_and_is_only_observable_in_syslog(
    fake_host: FakeHost, service: str
) -> None:
    """The safe failure-observation path (docs/ops.md, "exit 78"): without the data volume there
    is no log, no token and no alert state, so nothing is written under the mount point; the
    reason goes to syslog (`logger`) and to the agent's stderr, and launchd shows the exit 78."""
    cfg = fake_host.cfg
    fake_host.mount((cfg.pg_volume, "apfs"))  # the data volume is not mounted
    before = sorted(cfg.data_volume.rglob("*"))
    result = start(fake_host, service)
    assert result.returncode == 78
    assert f"mi-service[{service}:" in result.stderr and "refused" in result.stderr
    assert "refused" in Path(f"{fake_host.mounts}.logger").read_text()
    assert sorted(cfg.data_volume.rglob("*")) == before  # not a file or directory created
    assert not cfg.log_dir.exists()
    assert not (cfg.pg_root / "mi-args").exists()
