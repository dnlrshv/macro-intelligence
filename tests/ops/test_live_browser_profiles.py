"""Q10d: a live (or just-killed) Chromium profile must never stop a service from starting.

Incident 2026-11-23/24 (host1, with Q10c deployed): a Chromium profile below ``TMPDIR/browser``
held SingletonLock/SingletonSocket/SingletonCookie/RunningChromeVersion symlinks that dangle by
design (a host-pid, a socket path, a token, a version). ``mi_contained_caches`` refused them, so
api, mcp, telegram, workers and the scheduler all stayed down while one collector had a browser
open.

Option 2 of the binding spec: all browser scratch now lives in a dedicated root,
``MI_DATA_ROOT/browser-tmp``, which no cache-link scan reads (it is not below ``TMPDIR``), so the
services without a browser (api, mcp, telegram, scheduler, backup, health-watch, ...) neither scan
nor sweep it. The services that can launch a browser (collect-web, collect-rss, collect-telegram,
collect-disclosures, session-probes and workers) check the root as a containment root of its own
(``mi_contained_browser_tmp``): no link may leave it, dangle or loop, except Chromium's own
process-singleton links exactly where and as Chromium makes them in a browser run's directory
``playwright-artifacts-mi-<pid>-<12 hex>`` (the run pins Chromium's temporary directory there,
``MAC_CHROMIUM_TMPDIR``): the three tokens and the socket link in its
``playwright_chromiumdev_profile-*``, and the second cookie link in Chromium's socket directory in
the same run directory. Every target lies in the run directory; none leaves the root (a socket
path elsewhere, e.g. the internal disk's ``/var/folders``, is refused).

The upgrade (round 3 review): the browser scratch before Q10d, ``TMPDIR/browser``, may still hold
the profile of a Q10c browser that is open, or was just killed by the restart. The scan of
``TMPDIR`` leaves that one directory out for every service, so the upgrade stops nobody and needs
no manual step; everything else below ``TMPDIR`` is checked as before. Scripts run against the
fake volumes of ``tests/ops/conftest.py``.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from mi.collectors.browser_guard import BROWSER_ROOT_DIRNAME
from tests.collectors.fake_browser_processes import bind_socket
from tests.ops.conftest import FakeHost, write_exe
from tests.ops.test_service_start_resilience import (
    REPO,
    browser_dir,
    service_log,
)

NON_BROWSER = [
    "api",
    "mcp",
    "telegram",
    "scheduler",
    "backup",
    "health-watch",
    "annotation-panel",
    "collect-imap",
]
# `workers` runs the enabled collector kinds (web visits among them) and collect-rss opens a
# session browser for premium full text: they launch Chromium like collect-web does.
BROWSER = [
    "collect-web",
    "collect-rss",
    "collect-telegram",
    "collect-disclosures",
    "session-probes",
    "workers",
]
# health-watch is the one agent that starts "degraded" instead of refusing (it must still alert
# on the others): it never exits 78 for a guard refusal.
REFUSING = [svc for svc in NON_BROWSER if svc != "health-watch"]
TOKENS = {
    "SingletonLock": "host.local-4242",
    "SingletonCookie": "1234567890",
    "RunningChromeVersion": "142.0.7444.0",
}
SINGLETONS = [*TOKENS, "SingletonSocket"]
LIVE_PROFILE = "playwright_chromiumdev_profile-bebXqj"
RUN_DIR = "playwright-artifacts-mi-4242-0123456789ab"
SOCKET_DIR = "org.chromium.Chromium.AbCd12"


@pytest.fixture(autouse=True)
def idle_lsof(fake_host: FakeHost) -> None:
    """Pin lsof to 'nothing has anything open' so the host's real processes cannot interfere."""
    write_exe(fake_host.stub_bin / "lsof", "#!/bin/bash\nexit 1\n")


def start(host: FakeHost, service: str) -> subprocess.CompletedProcess:
    return host.run("mi-service", service, str(host.env_file))


@dataclass
class Run:
    """A browser run's directory as Chromium and Playwright fill it."""

    run: Path
    profile: Path
    sockets: Path  # Chromium's process-singleton socket directory


def live_run(
    host: FakeHost,
    *,
    run_dir: str = RUN_DIR,
    profile_dir: str = LIVE_PROFILE,
    age: float = 5,
    state: str = "running",
) -> Run:
    """What a browser run has in browser-tmp while its Chromium runs (``state``):

    - ``running`` (or killed: the same files): the profile's four singleton links, Chromium's
      socket directory in the run directory (its temporary directory, MAC_CHROMIUM_TMPDIR) with
      the bound socket and a second SingletonCookie link;
    - ``linking``: Chromium has made its links but not bound the socket yet;
    - ``socket-dir-gone``: Chromium removed its socket directory, the profile's links stayed;
    - ``profile-gone``: the driver removed the profile of a Chromium that crashed; Chromium's
      socket directory (socket and cookie) stayed.

    ``age`` seconds old."""
    run = browser_dir(host) / run_dir
    profile = run / profile_dir
    sockets = run / SOCKET_DIR
    (profile / "Default").mkdir(parents=True)
    sockets.mkdir()
    for name, token in TOKENS.items():
        (profile / name).symlink_to(token)
    (profile / "SingletonSocket").symlink_to(sockets / "SingletonSocket")
    (sockets / "SingletonCookie").symlink_to(TOKENS["SingletonCookie"])
    if state in ("running", "profile-gone"):
        assert bind_socket(sockets / "SingletonSocket")
        assert (sockets / "SingletonSocket").is_socket()
    if state == "socket-dir-gone":
        shutil.rmtree(sockets)
    if state == "profile-gone":
        shutil.rmtree(profile)
    old = time.time() - age
    for path in (profile, sockets, run):
        if path.exists():
            os.utime(path, (old, old))
    return Run(run, profile, sockets)


def intact(live: Run) -> bool:
    return (
        all(os.path.islink(live.profile / name) for name in SINGLETONS)
        and (live.profile / "Default").is_dir()
    )


def logged_by(host: FakeHost, service: str) -> tuple[subprocess.CompletedProcess, str]:
    """Start ``service``; what this one invocation added to its log."""
    try:
        before = len(service_log(host, service))
    except FileNotFoundError:
        before = 0
    result = start(host, service)
    return result, service_log(host, service)[before:]


def refused(host: FakeHost, service: str) -> str:
    """Start ``service``: it must refuse (exit 78) because of the browser root."""
    result, log = logged_by(host, service)
    assert result.returncode == 78, result.stdout + result.stderr + log
    assert "exit 78" in log and BROWSER_ROOT_DIRNAME in log, log
    return log


def accepted(host: FakeHost, service: str = "collect-web") -> None:
    """Start ``service``: it must start, neither refused nor degraded."""
    result, log = logged_by(host, service)
    assert result.returncode == 0, result.stdout + result.stderr + log
    assert "exit 78" not in log and "degraded start" not in log, log


# --- a live browser stops nobody -----------------------------------------------------------------


@pytest.mark.parametrize("service", NON_BROWSER)
def test_a_live_browser_run_does_not_stop_a_service_without_a_browser(
    fake_host: FakeHost, service: str
) -> None:
    live = live_run(fake_host)
    accepted(fake_host, service)
    assert intact(live)  # and it was not touched either


@pytest.mark.parametrize("state", ["running", "linking", "socket-dir-gone", "profile-gone"])
@pytest.mark.parametrize("service", BROWSER)
def test_a_live_browser_run_does_not_stop_a_browser_service_either(
    fake_host: FakeHost, service: str, state: str
) -> None:
    """The collector that launches browsers restarts beside another one's open browser, in
    every state Chromium's singleton can be in (the 10-minute grace has not elapsed, so the
    sweep keeps it too)."""
    live = live_run(fake_host, state=state)
    accepted(fake_host, service)
    assert live.run.is_dir()
    if state != "profile-gone":
        assert intact(live)


def test_the_whole_fleet_starts_beside_one_live_browser_run(fake_host: FakeHost) -> None:
    """The incident replayed: one collector has a browser open; every agent is (re)started."""
    live = live_run(fake_host)
    codes = {svc: start(fake_host, svc).returncode for svc in [*NON_BROWSER, *BROWSER]}
    assert codes == dict.fromkeys(codes, 0)
    assert intact(live)


# A real BrowserClient (stand-in driver and Chromium processes, tests/collectors) holds a browser
# open in another process: the profile and Chromium's singleton socket are made by the client's own
# code paths (RunScratch, MAC_CHROMIUM_TMPDIR) and the stand-in Chromium's process singleton.
LIVE_CLIENT = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path
    from mi.collectors.browser import BrowserClient, BrowserSettings
    from mi.collectors.browser_guard import BrowserLimits
    from tests.collectors.fake_browser_processes import ProcessLauncher
    from tests.collectors.test_browser import HEALTHY, URL

    launcher = ProcessLauncher(profiles=True)
    launcher.world.page(URL, HEALTHY)
    client = BrowserClient(
        BrowserSettings(data_root=Path(sys.argv[1]), delay_seconds=0,
                        limits=BrowserLimits(min_free_mb=0, slot_wait_seconds=0)),
        playwright_factory=launcher.factory,
        hop_transport=launcher.world.hop_transport(),
    )
    try:
        client.get(URL)
        (profile,) = launcher.profile_dirs
        print(json.dumps({"profile": str(profile), "groups": launcher.chromium_groups}), flush=True)
        sys.stdin.read()  # until the test is done
    finally:
        client.close()
        launcher.cleanup()
    """
)
# Python's tempfile appends eight random characters of [a-z0-9_] to a name, so about one draw in
# five holds an underscore; no profile Playwright's driver makes does (mkdtemp(3): six of
# [A-Za-z0-9]), and the browser services know Chromium's profile by that name. In the merge CI of
# Q10d (2026-11-24) the stand-in still named its profile with tempfile, drew an underscore, and
# every browser service refused to start (exit 78). This prelude makes every tempfile draw of the
# client hold one.
UNDERSCORE_DRAWS = textwrap.dedent(
    """
    import itertools, tempfile
    draws = (f"u_{i:06d}" for i in itertools.count())
    tempfile._get_candidate_names = lambda: draws
    """
)


@pytest.mark.parametrize("draws", ["", UNDERSCORE_DRAWS], ids=["as-drawn", "underscore-draws"])
def test_every_service_starts_beside_a_real_clients_open_browser(
    fake_host: FakeHost, draws: str
) -> None:
    """End to end: the layout the collectors make is the one the browser services accept,
    whatever Python's tempfile draws in the client (the stand-in names Chromium's profile as
    Playwright does, not with tempfile)."""
    root = fake_host.cfg.data_root
    errors = fake_host.base / "live-client.stderr"
    groups: list[int] = []
    # stderr goes to a file: the stand-in Chromium inherits it, so a pipe would not reach EOF.
    with errors.open("w") as err:
        child = subprocess.Popen(
            [sys.executable, "-c", draws + LIVE_CLIENT, str(root)],
            cwd=REPO,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            env={**os.environ, "MI_BROWSER_MIN_FREE_MB": "0"},
        )
        try:
            assert child.stdout is not None and child.stdin is not None
            line = child.stdout.readline()
            assert line, errors.read_text()
            opened = json.loads(line)
            groups = opened["groups"]
            profile = Path(opened["profile"])
            run = profile.parent
            assert run.parent == browser_dir(fake_host).resolve()
            sockets = [p for p in run.iterdir() if p.name.startswith("org.chromium.Chromium.")]
            assert len(sockets) == 1 and (sockets[0] / "SingletonCookie").is_symlink()
            assert os.readlink(profile / "SingletonSocket") == str(sockets[0] / "SingletonSocket")
            results = {svc: start(fake_host, svc) for svc in [*NON_BROWSER, *BROWSER]}
            codes = {svc: result.returncode for svc, result in results.items()}
            refusals = "".join(result.stderr for result in results.values() if result.returncode)
            assert codes == dict.fromkeys(codes, 0), refusals + errors.read_text()
            assert profile.is_dir()  # nobody touched it
            child.stdin.close()
            assert child.wait(timeout=60) == 0, errors.read_text()
            assert not run.exists()  # the client's own close removed its run directory
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            for group in groups:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(group, signal.SIGKILL)


# --- the services without a browser never look at it ------------------------------------------


@pytest.mark.parametrize("service", NON_BROWSER)
def test_services_without_a_browser_do_not_scan_the_browser_root_at_all(
    fake_host: FakeHost,
    tmp_path: Path,
    service: str,
) -> None:
    """Whatever is in browser-tmp (a link that dangles, one that leaves the volume, a directory
    nobody may read, even the root itself as a link off the volume) is none of their
    business."""
    base = browser_dir(fake_host)
    junk = base / "whatever"
    junk.mkdir()
    (junk / "dangling").symlink_to("nowhere")
    (junk / "escaping").symlink_to("/etc/hosts")
    sealed = base / "sealed"
    sealed.mkdir()
    (sealed / "x").write_text("x")
    sealed.chmod(0)
    try:
        accepted(fake_host, service)
    finally:
        sealed.chmod(0o700)
    shutil.rmtree(base)
    base.symlink_to(tmp_path)
    accepted(fake_host, service)


@pytest.mark.parametrize("service", NON_BROWSER)
def test_services_without_a_browser_do_not_sweep_the_browser_root(
    fake_host: FakeHost,
    service: str,
) -> None:
    live = live_run(fake_host, age=6 * 3600)
    accepted(fake_host, service)
    assert intact(live)
    assert "browser temp dir" not in service_log(fake_host, service)


# --- the upgrade: what a Q10c browser has in the old location stops nobody ----------------------

# The native e-disclosure fetcher and the guided login of Q10c made their profile directly in the
# old location (no run directory); Q10c's BrowserClient made it in its run directory there.
Q10C_PROFILE = "playwright_chromiumdev_profile-Zx81Qa"


def old_location(host: FakeHost) -> Path:
    """``TMPDIR/browser``: every browser's scratch before Q10d (Q10c and earlier)."""
    return host.cfg.data_root / "tmp" / "browser"


def q10c_browsers(host: FakeHost, *, state: str, age: float = 5) -> list[Path]:
    """What Q10c's browsers have in the old location, ``age`` seconds old: BrowserClient's run
    directory with Chromium's profile in it, the native fetcher's profile directly there, the
    slots and the downloads. Q10c did not pin Chromium's temporary directory, so on macOS each
    profile's ``SingletonSocket`` names a socket in the internal disk's ``/var/folders``, outside
    the data root: ``live``, the browser is open and its socket is there (bound outside the data
    root here); ``killed``, the restart killed it and every singleton link dangles. Returns the
    two profiles."""
    base = old_location(host)
    profiles = [base / RUN_DIR / LIVE_PROFILE, base / Q10C_PROFILE]
    for i, profile in enumerate(profiles):
        (profile / "Default").mkdir(parents=True)
        (profile / "Default" / "Cookies").write_text("cookie jar")
        for name, token in TOKENS.items():
            (profile / name).symlink_to(token)
        sockets = host.base / "var-folders" / "T" / f".org.chromium.Chromium.Q10c{i}"
        if state == "live":
            sockets.mkdir(parents=True)
            assert bind_socket(sockets / "SingletonSocket")
        (profile / "SingletonSocket").symlink_to(sockets / "SingletonSocket")
    (base / "slots").mkdir()
    (base / "slots" / "slot-0.lock").write_text("")
    (base / "downloads").mkdir()
    old = time.time() - age
    for path in (*profiles, profiles[0].parent):
        os.utime(path, (old, old))
    return profiles


def untouched(profiles: list[Path]) -> bool:
    return all(
        all(os.path.islink(profile / name) for name in SINGLETONS)
        and (profile / "Default" / "Cookies").read_text() == "cookie jar"
        for profile in profiles
    )


@pytest.mark.parametrize("state", ["live", "killed"])
@pytest.mark.parametrize("service", [*NON_BROWSER, *BROWSER])
def test_a_q10c_browser_in_the_old_location_stops_no_service(
    fake_host: FakeHost, service: str, state: str
) -> None:
    """Round 3 review: the upgrade to Q10d restarts every agent while a Q10c collector may have
    a browser open (or the restart has just killed it). Its profile in ``TMPDIR/browser`` made
    every service exit 78 (its singleton links dangle, or a live one's socket lies outside the
    data root) until a browser service's sweep removed it after the 10-minute grace, or for as
    long as that Chromium ran. Now no service starts degraded or refused, and nothing is
    removed from under the browser (it is young: the browser services' sweep keeps it)."""
    profiles = q10c_browsers(fake_host, state=state)
    accepted(fake_host, service)
    assert untouched(profiles)


def test_the_whole_fleet_restarts_beside_an_open_q10c_browser(fake_host: FakeHost) -> None:
    """The upgrade replayed: a Q10c collector has its browser open; every agent is restarted
    on Q10d, and so is every agent again a minute later (launchd's throttle)."""
    profiles = q10c_browsers(fake_host, state="live")
    for _ in range(2):
        codes = {svc: start(fake_host, svc).returncode for svc in [*NON_BROWSER, *BROWSER]}
        assert codes == dict.fromkeys(codes, 0)
    assert untouched(profiles)


def test_mi_ops_runs_beside_an_open_q10c_browser(fake_host: FakeHost) -> None:
    """``ops/bin/mi-ops`` makes the same TMPDIR check before ``mi ops`` (backup, migrate ...)."""
    profiles = q10c_browsers(fake_host, state="live")
    result = fake_host.run("mi-ops", str(fake_host.env_file), "backup")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (fake_host.cfg.pg_root / "mi-args").read_text() == "ops\nbackup\n"
    assert untouched(profiles)


@pytest.mark.parametrize("service", NON_BROWSER)
def test_services_without_a_browser_never_read_the_old_location(
    fake_host: FakeHost, tmp_path: Path, service: str
) -> None:
    """Spec (2): a service without a browser does not scan browser scratch at all, the old
    location's included. Whatever a Q10c browser left there (stale here, 6 h) is neither
    judged nor swept by it: a directory in a profile nobody may read, a link that loops, one
    that leaves the volume, and then the old location itself unreadable."""
    profiles = q10c_browsers(fake_host, state="killed", age=6 * 3600)
    (profiles[0] / "Default" / "loop").symlink_to("loop")
    (profiles[1] / "Default" / "escaping").symlink_to(tmp_path)
    sealed = profiles[1] / "Default" / "Cache"
    sealed.mkdir()
    (sealed / "data_0").write_text("x")
    sealed.chmod(0)
    base = old_location(fake_host)
    try:
        accepted(fake_host, service)
        base.chmod(0)
        accepted(fake_host, service)
    finally:
        base.chmod(0o700)
        sealed.chmod(0o700)
    assert untouched(profiles)
    assert "browser temp dir" not in service_log(fake_host, service)


@pytest.mark.parametrize(
    "where",
    [
        "tmp/stray",  # directly in TMPDIR, beside the old location
        "tmp/session/browser/stray",  # in a directory called browser deeper below TMPDIR
        "tmp/browser-x/stray",  # in a directory with a name like it
        "cache/xdg/browser/stray",  # in another cache directory's own browser directory
    ],
)
@pytest.mark.parametrize("service", ["api", "collect-web"])
def test_only_the_old_location_itself_is_left_out_of_the_tmpdir_scan(
    fake_host: FakeHost, service: str, where: str
) -> None:
    """The rest of TMPDIR (and every other cache directory) is checked as before, with a Q10c
    browser's profile in the old location or not."""
    q10c_browsers(fake_host, state="killed")
    stray = fake_host.cfg.data_root / where
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.symlink_to("nowhere")
    result, log = logged_by(fake_host, service)
    assert result.returncode == 78, log
    assert "dangling" in log and "exit 78" in log, log
    assert f"realpath: {stray}: " in log  # named by its full path, the stray link itself


@pytest.mark.parametrize("target", ["absolute", "relative", "profile"])
@pytest.mark.parametrize("service", ["api", "collect-web"])
def test_a_link_into_the_old_location_is_followed_like_any_other(
    fake_host: FakeHost, service: str, target: str
) -> None:
    """Leaving the old location out of the TMPDIR scan opens no way around it: a link elsewhere
    below TMPDIR that leads into it makes the directory it leads to a scan of its own, as any
    directory a link leads to is, so the killed Q10c profile's dangling links refuse there."""
    profiles = q10c_browsers(fake_host, state="killed")
    base = old_location(fake_host)
    alias = base.parent / "alias"
    alias.symlink_to(
        {"absolute": base, "relative": Path("browser"), "profile": profiles[1]}[target]
    )
    result, log = logged_by(fake_host, service)
    assert result.returncode == 78, log
    assert "dangling" in log and "exit 78" in log, log
    assert f"realpath: {base}/" in log  # a singleton link of the old location, reached via alias


@pytest.mark.parametrize("service", BROWSER)
def test_browser_services_sweep_stale_leftovers_of_the_old_location(
    fake_host: FakeHost, service: str
) -> None:
    """After an upgrade TMPDIR/browser may still hold a profile a killed browser left there:
    the first browser service start removes it once it is stale and unused (and nothing else
    there), after which every service starts again."""
    old_base = fake_host.cfg.data_root / "tmp" / "browser"
    stale = old_base / RUN_DIR / LIVE_PROFILE
    (stale / "Default").mkdir(parents=True)
    for name, token in TOKENS.items():
        (stale / name).symlink_to(token)
    (old_base / "slots").mkdir()
    (old_base / "slots" / "slot-0.lock").write_text("")
    then = time.time() - 6 * 3600
    for path in (stale, stale.parent):
        os.utime(path, (then, then))
    accepted(fake_host, service)
    assert not os.path.lexists(stale.parent)
    assert (old_base / "slots" / "slot-0.lock").exists()  # not on the allowlist: left alone
    assert f"removed stale browser temp dir {stale.parent}" in service_log(fake_host, service)
    accepted(fake_host, "api")


@pytest.mark.parametrize("service", REFUSING)
def test_a_symlinked_tmp_browser_is_still_judged_by_every_service(
    fake_host: FakeHost, tmp_path: Path, service: str
) -> None:
    """A link named like the old location is an ordinary link below TMPDIR: refused when it
    leaves the data root."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (fake_host.cfg.data_root / "tmp").mkdir(parents=True, exist_ok=True)
    (fake_host.cfg.data_root / "tmp" / "browser").symlink_to(elsewhere)
    result = start(fake_host, service)
    assert result.returncode == 78
    assert "not inside" in service_log(fake_host, service)


@pytest.mark.parametrize("service", REFUSING)
def test_other_dangling_links_below_tmpdir_still_refuse_every_service(
    fake_host: FakeHost, service: str
) -> None:
    (fake_host.cfg.data_root / "tmp").mkdir(parents=True, exist_ok=True)
    (fake_host.cfg.data_root / "tmp" / "stray").symlink_to("nowhere")
    result = start(fake_host, service)
    assert result.returncode == 78
    assert "dangling" in service_log(fake_host, service)


def test_the_shell_names_the_root_the_collectors_use(fake_host: FakeHost) -> None:
    from mi.ops import OPS_DIR

    guard = str(OPS_DIR / "lib" / "volume-guard.sh")
    out = subprocess.run(
        ["/bin/bash", "-c", 'source "$1"; mi_browser_tmp', "_", guard],
        env={**os.environ, "MI_DATA_ROOT": str(fake_host.cfg.data_root)},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out == f"{fake_host.cfg.data_root / BROWSER_ROOT_DIRNAME}\n"


# --- a browser service checks the root: only Chromium's links, only where Chromium makes them --


@pytest.mark.parametrize("service", BROWSER)
def test_any_other_dangling_link_in_a_run_refuses_browser_services(
    fake_host: FakeHost, service: str
) -> None:
    live = live_run(fake_host)
    (live.profile / "Default" / "Cookies").symlink_to("nowhere")
    assert "dangling" in refused(fake_host, service)
    (live.profile / "Default" / "Cookies").unlink()
    (live.profile / "SingletonLockX").symlink_to("host-1")  # not one of the four names
    assert "dangling" in refused(fake_host, service)
    (live.profile / "SingletonLockX").unlink()
    (live.run / "stray").symlink_to("nowhere")  # directly in the run directory
    assert "dangling" in refused(fake_host, service)
    (live.run / "stray").unlink()
    accepted(fake_host, service)


@pytest.mark.parametrize("name", sorted(TOKENS))
@pytest.mark.parametrize(
    "where",
    [
        "root",  # directly in browser-tmp
        "profile-in-root",  # a profile directly in browser-tmp, not in a run directory
        "run-dir",  # directly in the run directory, no profile between
        "other-dir",  # in a directory of browser-tmp that is no run directory
        "profile-subdir",  # below the profile directory, not directly in it
        "too-deep",  # the profile two levels down in the run directory
        "slots",
        "downloads",
    ],
)
def test_the_singleton_tokens_may_dangle_only_directly_in_a_runs_profile(
    fake_host: FakeHost,
    name: str,
    where: str,
) -> None:
    base = browser_dir(fake_host)
    place = {
        "root": base,
        "profile-in-root": base / LIVE_PROFILE,
        "run-dir": base / RUN_DIR,
        "other-dir": base / "elsewhere-dir",
        "profile-subdir": base / RUN_DIR / LIVE_PROFILE / "Default",
        "too-deep": base / RUN_DIR / "nested" / LIVE_PROFILE,
        "slots": base / "slots",
        "downloads": base / "downloads",
    }[where]
    place.mkdir(parents=True, exist_ok=True)
    (place / name).symlink_to(TOKENS[name])
    assert "dangling" in refused(fake_host, "session-probes")


@pytest.mark.parametrize(
    "run_dir",
    [
        "playwright-artifacts-evil",  # any directory called playwright-artifacts-*
        "playwright-artifacts-AbCdEf",  # Playwright's own artifacts directory, no profile in it
        "playwright-artifacts-mi-4242",  # the runs' prefix, not their whole name
        "playwright-artifacts-mi-4242-0123456789a",  # 11 hex characters
        "playwright-artifacts-mi-4242-0123456789ABC",  # not the hex digits it makes
        "playwright-artifacts-mi-x-0123456789ab",  # not a pid
        "playwright-artifacts-mi-4242-0123456789abc",  # 13
    ],
)
@pytest.mark.parametrize("service", ["collect-web", "workers", "collect-rss"])
def test_a_run_directory_must_have_the_exact_shape(
    fake_host: FakeHost, service: str, run_dir: str
) -> None:
    live_run(fake_host, run_dir=run_dir)
    assert "dangling" in refused(fake_host, service)


@pytest.mark.parametrize(
    "profile",
    [
        "playwright_chromiumdev_profile-",  # nothing after the dash
        "playwright_chromiumdev_profile-a_b",  # mkdtemp never makes it
        "playwright_firefox_profile-bebXqj",
        "chromium-profile-bebXqj",
    ],
)
def test_only_the_profile_directory_names_playwright_makes_may_dangle(
    fake_host: FakeHost, profile: str
) -> None:
    live_run(fake_host, profile_dir=profile, state="linking")
    assert "dangling" in refused(fake_host, "collect-web")


def test_a_singleton_lock_that_loops_on_itself_refuses_in_a_genuine_profile(
    fake_host: FakeHost,
) -> None:
    """``-e`` is false for a loop as for a dangling link; a loop is no token."""
    live = live_run(fake_host)
    (live.profile / "SingletonLock").unlink()
    (live.profile / "SingletonLock").symlink_to("SingletonLock")
    assert "dangling or loops" in refused(fake_host, "collect-web")


def test_a_loop_through_two_singleton_links_refuses(fake_host: FakeHost) -> None:
    live = live_run(fake_host)
    for name, target in (
        ("SingletonLock", "SingletonCookie"),
        ("SingletonCookie", "SingletonLock"),
    ):
        (live.profile / name).unlink()
        (live.profile / name).symlink_to(target)
    assert "dangling or loops" in refused(fake_host, "collect-web")


@pytest.mark.parametrize(
    "target",
    [
        "/nonexistent-outside/volume/token",  # missing, absolute, off the volume
        "../../../../../outside-missing",  # missing, off the volume
        "sub/token",  # a path, not a token
        "../token",
    ],
)
@pytest.mark.parametrize("name", sorted(TOKENS))
def test_a_singleton_token_that_is_a_path_refuses(
    fake_host: FakeHost, name: str, target: str
) -> None:
    live = live_run(fake_host)
    (live.profile / name).unlink()
    (live.profile / name).symlink_to(target)
    log = refused(fake_host, "collect-web")
    assert "dangling" in log or "not inside" in log


def socket_target(host: FakeHost, where: str) -> str:
    base = browser_dir(host)
    return {
        # the internal disk's per-user temporary directory, where macOS Chromium puts its
        # socket without MAC_CHROMIUM_TMPDIR (round 2 review: no longer accepted by name)
        "var-folders": "/var/folders/xx/T/.org.chromium.Chromium.AbCd12/SingletonSocket",
        "tmp-dot-less": "/tmp/org.chromium.Chromium.AbCd12/SingletonSocket",
        "tmp-scoped-dir": "/tmp/scoped_dirAbCd12/SingletonSocket",
        "off-volume": "/nonexistent-outside/volume/SingletonSocket",
        "data-root": f"{host.cfg.data_root}/tmp/{SOCKET_DIR}/SingletonSocket",
        "root": f"{base}/{SOCKET_DIR}/SingletonSocket",
        "other-run": f"{base}/playwright-artifacts-mi-4243-0123456789ab/{SOCKET_DIR}/SingletonSocket",
        "deeper": f"{base}/{RUN_DIR}/{SOCKET_DIR}/x/SingletonSocket",
        "dotdot": f"{base}/{RUN_DIR}/x/../{SOCKET_DIR}/SingletonSocket",
        "dot": f"{base}/{RUN_DIR}/./SingletonSocket",
        "double-slash": f"{base}/{RUN_DIR}//{SOCKET_DIR}/SingletonSocket",
        "not-the-socket": f"{base}/{RUN_DIR}/{SOCKET_DIR}/SingletonLock",
        "in-the-run-itself": f"{base}/{RUN_DIR}/SingletonSocket",
        "relative": f"{SOCKET_DIR}/SingletonSocket",
    }[where]


@pytest.mark.parametrize(
    "where",
    [
        "var-folders",
        "tmp-dot-less",
        "tmp-scoped-dir",
        "off-volume",
        "data-root",
        "root",
        "other-run",
        "deeper",
        "dotdot",
        "dot",
        "double-slash",
        "not-the-socket",
        "in-the-run-itself",
        "relative",
    ],
)
def test_a_singleton_socket_may_dangle_only_into_chromiums_socket_directory_of_its_run(
    fake_host: FakeHost, where: str
) -> None:
    live = live_run(fake_host, state="socket-dir-gone")
    (live.profile / "SingletonSocket").unlink()
    (live.profile / "SingletonSocket").symlink_to(socket_target(fake_host, where))
    log = refused(fake_host, "collect-web")
    assert "dangling" in log or "not inside" in log


def test_a_singleton_socket_through_a_linked_socket_directory_refuses(
    fake_host: FakeHost, tmp_path: Path
) -> None:
    """The socket directory's name in the run directory leads off the volume: a write through
    the dangling socket link would land there."""
    outside = tmp_path / "outside"
    outside.mkdir()
    live = live_run(fake_host, state="socket-dir-gone")
    (live.run / SOCKET_DIR).symlink_to(outside)
    log = refused(fake_host, "collect-web")
    assert "not inside" in log or "dangling" in log


@pytest.mark.parametrize("outside", ["off-volume", "data-root"])
@pytest.mark.parametrize("name", SINGLETONS)
def test_a_singleton_link_that_resolves_outside_the_browser_root_still_refuses(
    fake_host: FakeHost, name: str, outside: str
) -> None:
    """Dangling is tolerated because it points at nothing; a link that reaches a file or
    directory outside the root is a way out of it, whatever it is called (inside the data root
    but outside browser-tmp included)."""
    live = live_run(fake_host)
    elsewhere = fake_host.cfg.data_root / "cache" / "elsewhere"
    elsewhere.parent.mkdir(parents=True, exist_ok=True)
    elsewhere.write_text("x")
    (live.profile / name).unlink()
    (live.profile / name).symlink_to("/etc/hosts" if outside == "off-volume" else elsewhere)
    assert "not inside" in refused(fake_host, "collect-web")


def test_a_live_socket_link_resolves_inside_the_run(fake_host: FakeHost) -> None:
    live = live_run(fake_host)
    assert os.path.realpath(live.profile / "SingletonSocket") == str(
        live.sockets / "SingletonSocket"
    )
    accepted(fake_host)


@pytest.mark.parametrize("state", ["linking", "profile-gone"])
def test_the_socket_directorys_cookie_is_accepted_only_in_chromiums_socket_directory(
    fake_host: FakeHost, state: str
) -> None:
    """Chromium's socket directory is recognised by its socket (``profile-gone``) or by the
    profile of its run that names it (``linking``: Chromium links the socket before it binds
    it). The same cookie in another directory of the run, or in one that neither holds a socket
    nor is named by a profile, refuses."""
    live = live_run(fake_host, state=state)
    accepted(fake_host)
    other = live.run / "org.chromium.Chromium.ZzZz99"
    other.mkdir()
    (other / "SingletonCookie").symlink_to(TOKENS["SingletonCookie"])
    assert "dangling" in refused(fake_host, "collect-web")
    shutil.rmtree(other)
    accepted(fake_host)


def test_a_socket_directory_cookie_named_by_another_runs_profile_refuses(
    fake_host: FakeHost,
) -> None:
    named = live_run(fake_host, state="linking")
    other = browser_dir(fake_host) / "playwright-artifacts-mi-4243-0123456789ab" / SOCKET_DIR
    other.mkdir(parents=True)
    (other / "SingletonCookie").symlink_to(TOKENS["SingletonCookie"])
    assert named.sockets.is_dir()
    assert "dangling" in refused(fake_host, "collect-web")


@pytest.mark.parametrize("target", ["../token", "/nonexistent/token", "x/token", ""])
def test_the_socket_directorys_cookie_must_be_a_token(fake_host: FakeHost, target: str) -> None:
    live = live_run(fake_host)
    (live.sockets / "SingletonCookie").unlink()
    if target:
        (live.sockets / "SingletonCookie").symlink_to(target)
    else:  # a link to itself: a loop
        (live.sockets / "SingletonCookie").symlink_to("SingletonCookie")
    log = refused(fake_host, "collect-web")
    assert "dangling" in log or "not inside" in log


def test_a_directory_link_that_leaves_the_root_refuses_browser_services(
    fake_host: FakeHost,
    tmp_path: Path,
) -> None:
    live = live_run(fake_host)
    (live.profile / "Default" / "escape").symlink_to(tmp_path)
    assert "not inside" in refused(fake_host, "collect-web")


@pytest.mark.parametrize("inside_data_root", [False, True])
def test_a_symlinked_browser_root_refuses_browser_services(
    fake_host: FakeHost, tmp_path: Path, inside_data_root: bool
) -> None:
    """The root must be a directory of its own: a link, even to a directory inside the data
    root, would make another directory the browser root (and its singleton links acceptable
    there). The collectors refuse it too (safepaths: no symlinked component)."""
    target = fake_host.cfg.data_root / "cache" / "xdg" if inside_data_root else tmp_path
    target.mkdir(parents=True, exist_ok=True)
    root = browser_dir(fake_host)
    shutil.rmtree(root)
    root.symlink_to(target)
    assert "symlink" in refused(fake_host, "collect-web")


def test_the_browser_root_of_a_browser_service_must_be_readable(
    fake_host: FakeHost,
) -> None:
    sealed = browser_dir(fake_host) / "sealed"
    sealed.mkdir()
    (sealed / "x").write_text("x")
    sealed.chmod(0)
    try:
        assert "cannot be read" in refused(fake_host, "collect-web")
    finally:
        sealed.chmod(0o700)


def test_the_health_watch_alert_path_is_not_degraded_by_a_live_browser(
    fake_host: FakeHost,
) -> None:
    live_run(fake_host)
    write_exe(fake_host.cfg.mi_bin, '#!/bin/bash\nenv > "$MI_PG_ROOT/env-seen"\n')
    assert start(fake_host, "health-watch").returncode == 0
    assert "MI_HEALTH_WATCH_DEGRADED" not in (fake_host.cfg.pg_root / "env-seen").read_text()
    assert "degraded start" not in service_log(fake_host, "health-watch")


def test_health_watch_starts_degraded_not_refused_when_tmpdir_has_a_stray_dangling_link(
    fake_host: FakeHost,
) -> None:
    (fake_host.cfg.data_root / "tmp").mkdir(parents=True, exist_ok=True)
    (fake_host.cfg.data_root / "tmp" / "stray").symlink_to("nowhere")
    assert start(fake_host, "health-watch").returncode == 0
    assert "degraded start" in service_log(fake_host, "health-watch")


@pytest.mark.parametrize("service", ["workers", "collect-rss"])
def test_workers_and_premium_rss_contain_the_browser_root_like_collect_web(
    fake_host: FakeHost, service: str
) -> None:
    """Both can launch Chromium (workers: web visits and premium RSS; collect-rss: the premium
    full-text session), so an ordinary dangling link in browser scratch refuses them as it does
    collect-web, while a live browser run does not."""
    live_run(fake_host)
    accepted(fake_host, service)
    (browser_dir(fake_host) / "stray").symlink_to("nowhere")
    assert "dangling" in refused(fake_host, service)


@pytest.mark.parametrize("service", ["workers", "collect-rss"])
def test_workers_and_premium_rss_sweep_stale_browser_scratch(
    fake_host: FakeHost, service: str
) -> None:
    """A browser killed by a stop leaves its run directory; the next start of any service that
    can launch one removes what is old (stale), as collect-web does."""
    live = live_run(fake_host, age=6 * 3600)
    accepted(fake_host, service)
    assert not live.run.exists()
    assert "browser temp dir" in service_log(fake_host, service)
