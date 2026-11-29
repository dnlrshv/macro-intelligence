"""Q10d: a launch that keeps failing cannot spawn dozens of drivers and profiles.

Incident 2026-11-23 (host1, 01:23-02:19Z): the Playwright driver kept dying at start (``Connection.init:
Connection closed while reading from the driver``); one long-running collector process made 27
launch attempts in a row, one per visit, and left about fifty profile/artifact directories.
:class:`~mi.collectors.browser_guard.LaunchBreaker` now suspends launching for every process of
the data root after ``MI_BROWSER_START_FAILURES`` (default 3) consecutive failed starts, for
``MI_BROWSER_START_COOLDOWN_SECONDS`` (default 600): later attempts end at once with
:class:`BrowserLaunchSuspendedError`, before any slot, driver, profile or scratch directory.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mi.collectors.browser import LAUNCH_ATTEMPTS, BrowserClient, BrowserSettings
from mi.collectors.browser_guard import (
    DEFAULT_START_COOLDOWN_SECONDS,
    DEFAULT_START_FAILURES,
    BrowserLaunchSuspendedError,
    BrowserLimits,
    BrowserMemoryPressureError,
    BrowserUnavailableError,
)

from .fake_browser_processes import ProcessLauncher
from .test_browser import HEALTHY, URL
from .test_browser_profile_cleanup import leftovers

DRIVER_DIED = "Connection.init: Connection closed while reading from the driver"


class DeadDriver:
    """``sync_playwright()`` whose driver dies while it starts, counting how often it was tried."""

    def __init__(self) -> None:
        self.starts = 0

    def __call__(self) -> DeadDriver:
        return self

    def __enter__(self) -> Any:
        self.starts += 1
        raise RuntimeError(DRIVER_DIED)

    def __exit__(self, *_exc: object) -> None:
        return None


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def launcher() -> Iterator[ProcessLauncher]:
    launcher = ProcessLauncher()
    launcher.world.page(URL, HEALTHY)
    yield launcher
    launcher.cleanup()


def visit(
    root: Path,
    factory: Any,
    clock: Clock,
    *,
    limits: BrowserLimits | None = None,
    available_memory: Any = None,
) -> BrowserClient:
    """One web visit's client (the collector builds one per visit)."""
    return BrowserClient(
        BrowserSettings(
            data_root=root,
            delay_seconds=0,
            timeout_seconds=2.0,
            limits=limits or BrowserLimits(min_free_mb=0, slot_wait_seconds=0),
        ),
        playwright_factory=factory,
        sleep=lambda _s: None,
        monotonic=clock,
        wall_clock=clock,  # the breaker's state is shared between processes: wall-clock times
        available_memory=available_memory,
    )


def try_visit(root: Path, factory: Any, clock: Clock, **kw: Any) -> str:
    client = visit(root, factory, clock, **kw)
    try:
        client.get(URL)
    except BrowserLaunchSuspendedError:
        return "suspended"
    except BrowserUnavailableError as exc:
        assert DRIVER_DIED in str(exc) or "memory" in str(exc).lower() or "launch" in str(exc)
        return "failed"
    finally:
        client.close()
    return "ok"


def test_defaults_are_three_failures_and_ten_minutes() -> None:
    limits = BrowserLimits()
    assert (limits.start_failures, limits.start_cooldown_seconds) == (3, 600.0)
    assert (DEFAULT_START_FAILURES, DEFAULT_START_COOLDOWN_SECONDS) == (3, 600.0)


def test_the_knobs_come_from_the_environment() -> None:
    limits = BrowserLimits.from_env(
        {"MI_BROWSER_START_FAILURES": "5", "MI_BROWSER_START_COOLDOWN_SECONDS": "30"}
    )
    assert (limits.start_failures, limits.start_cooldown_seconds) == (5, 30.0)
    with pytest.raises(BrowserUnavailableError, match="MI_BROWSER_START_FAILURES"):
        BrowserLimits.from_env({"MI_BROWSER_START_FAILURES": "-1"})
    with pytest.raises(BrowserUnavailableError, match="MI_BROWSER_START_COOLDOWN_SECONDS"):
        BrowserLimits.from_env({"MI_BROWSER_START_COOLDOWN_SECONDS": "-5"})


def test_the_night_of_27_failed_launches_makes_three_attempts(tmp_path: Path) -> None:
    """The incident replayed: 27 visits, each starting a driver that dies."""
    dead, clock = DeadDriver(), Clock()
    outcomes = [try_visit(tmp_path, dead, clock) for _ in range(27)]
    assert dead.starts == 3
    assert outcomes == ["failed"] * 3 + ["suspended"] * 24
    assert leftovers(tmp_path) == []  # no scratch directory of any attempt is left


def test_a_suspended_attempt_launches_nothing_and_says_how_to_tune_it(tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path, dead, clock)
    client = visit(tmp_path, dead, clock)
    with pytest.raises(BrowserLaunchSuspendedError, match="MI_BROWSER_START_FAILURES=3") as info:
        client.get(URL)
    assert "MI_BROWSER_START_COOLDOWN_SECONDS" in str(info.value)
    assert "nothing was launched" in str(info.value)
    client.close()
    assert dead.starts == 3
    assert leftovers(tmp_path) == []


def test_real_launch_failures_leave_at_most_the_bounded_number_of_profiles(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    """The same with real stand-in processes: the driver dies after making Chromium's profile."""
    launcher.profiles = True
    launcher.playwright_removes_profile = False
    launcher.fail_after_profile = True
    clock = Clock()
    for _ in range(27):
        try_visit(tmp_path, launcher.factory, clock)
    # three failed starts (each tries Chromium LAUNCH_ATTEMPTS times); unbounded, 27 starts
    # would have made 81 profiles
    assert len(launcher.drivers) == 3
    assert len(launcher.profile_dirs) == 3 * LAUNCH_ATTEMPTS
    assert leftovers(tmp_path) == []
    assert not any(profile.exists() for profile in launcher.profile_dirs)


def test_after_the_cooldown_one_attempt_is_made_and_its_failure_suspends_again(
    tmp_path: Path,
) -> None:
    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path, dead, clock)
    clock.now += 599
    assert try_visit(tmp_path, dead, clock) == "suspended"
    clock.now += 2  # the 600 s are over
    assert try_visit(tmp_path, dead, clock) == "failed"
    assert dead.starts == 4
    assert try_visit(tmp_path, dead, clock) == "suspended"  # at once, not after three more
    assert dead.starts == 4


def test_a_successful_start_closes_the_breaker(launcher: ProcessLauncher, tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    assert [try_visit(tmp_path, dead, clock) for _ in range(2)] == ["failed", "failed"]
    assert try_visit(tmp_path, launcher.factory, clock) == "ok"
    # the count began again: two more failures do not suspend, the third does
    assert [try_visit(tmp_path, dead, clock) for _ in range(4)] == [
        "failed",
        "failed",
        "failed",
        "suspended",
    ]


def test_a_success_after_the_cooldown_resumes_launching(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path, dead, clock)
    clock.now += 601
    assert try_visit(tmp_path, launcher.factory, clock) == "ok"
    assert [try_visit(tmp_path, launcher.factory, clock) for _ in range(3)] == ["ok"] * 3


def test_failures_that_are_not_the_browsers_do_not_count(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    """Memory pressure refuses before anything is launched: ten of them, then a healthy start."""
    clock = Clock()
    limits = BrowserLimits(min_free_mb=1024, slot_wait_seconds=0)
    low = {"available_memory": lambda: 10 * 1024 * 1024, "limits": limits}
    for _ in range(10):
        client = visit(tmp_path, launcher.factory, clock, **low)
        with pytest.raises(BrowserMemoryPressureError):
            client.get(URL)
        client.close()
    assert try_visit(tmp_path, launcher.factory, clock) == "ok"


def test_the_breaker_can_be_switched_off(tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    off = BrowserLimits(min_free_mb=0, slot_wait_seconds=0, start_failures=0)
    assert [try_visit(tmp_path, dead, clock, limits=off) for _ in range(10)] == ["failed"] * 10
    assert dead.starts == 10


def test_each_data_root_has_its_own_breaker(tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path / "a", dead, clock)
    assert try_visit(tmp_path / "a", dead, clock) == "suspended"
    assert try_visit(tmp_path / "b", dead, clock) == "failed"


def test_a_driver_killed_by_our_own_watchdog_is_not_reported_as_a_lost_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Diagnosis for the 2026-11-23 failures: the driver start is bounded by a watchdog that kills
    the driver when its allowance runs out, and the step then fails with Playwright's own
    ``Connection.init: Connection closed while reading from the driver`` -- which is also what a
    driver that died by itself says. The two must be told apart in the log."""
    import time
    from types import SimpleNamespace

    from mi.collectors import browser

    launcher = ProcessLauncher()
    try:
        driver = launcher.spawn_driver()
        manager = SimpleNamespace(
            _connection=SimpleNamespace(_transport=SimpleNamespace(_proc=driver))
        )
        monkeypatch.setattr(browser, "DEFAULT_TIMEOUT_SECONDS", 0.2)
        with (
            pytest.raises(BrowserUnavailableError, match="driver was killed") as info,
            browser._driver_watchdog(manager),
        ):
            time.sleep(0.6)  # a slow handshake...
            raise RuntimeError(DRIVER_DIED)  # ...that fails once the watchdog killed the driver
        assert "deadline exceeded after 0.2 s" in str(info.value)
        assert DRIVER_DIED in str(info.value)
        assert driver.wait(timeout=5) is not None
    finally:
        launcher.cleanup()


def test_a_driver_that_died_by_itself_keeps_its_own_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from mi.collectors import browser

    launcher = ProcessLauncher()
    try:
        driver = launcher.spawn_driver()
        manager = SimpleNamespace(
            _connection=SimpleNamespace(_transport=SimpleNamespace(_proc=driver))
        )
        with (
            pytest.raises(RuntimeError, match="Connection closed"),
            browser._driver_watchdog(manager, 30.0),
        ):
            raise RuntimeError(DRIVER_DIED)
    finally:
        launcher.cleanup()


def test_the_start_failure_of_a_watchdog_killed_driver_names_the_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through ``default_playwright`` (a real, stalled driver process): the message
    says the start failed and that our watchdog killed the driver."""
    import sys
    import time

    from mi.collectors.browser import check_chromium_executable

    script = tmp_path / "stalled_driver.py"
    script.write_text("import time\ntime.sleep(10)\n")
    monkeypatch.setattr(
        "playwright._impl._transport.compute_driver_executable",
        lambda: (sys.executable, str(script)),
    )
    monkeypatch.setattr("mi.collectors.browser.DEFAULT_TIMEOUT_SECONDS", 0.1)
    start = time.monotonic()
    with pytest.raises(
        BrowserUnavailableError,
        match=r"playwright failed to start: Playwright driver lifecycle deadline exceeded after "
        r"0\.1 s \(the driver was killed",
    ):
        check_chromium_executable(tmp_path)
    assert time.monotonic() - start < 2


# --- the state is shared by processes and survives them (round 1 review) -----------------------


def state_file(root: Path) -> Path:
    return root / "browser-tmp" / "launch-breaker.json"


def test_the_failures_are_kept_in_a_file_of_the_data_root(tmp_path: Path) -> None:
    import json

    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path, dead, clock)
    state = json.loads(state_file(tmp_path).read_text())
    assert state["failures"] == 3
    assert state["until"] == clock.now + DEFAULT_START_COOLDOWN_SECONDS


def test_a_fresh_breaker_object_reads_the_failures_of_another(tmp_path: Path) -> None:
    """What a restarted worker has: no memory of its own, the same data root."""
    from mi.collectors.browser_guard import LaunchBreaker

    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path, dead, clock)
    fresh = LaunchBreaker()
    with pytest.raises(BrowserLaunchSuspendedError):
        fresh.check(str(tmp_path), BrowserLimits(), clock.now)
    fresh.check(str(tmp_path), BrowserLimits(), clock.now + 601)  # cooldown over: one probe


def test_a_successful_start_clears_the_file_for_everyone(
    launcher: ProcessLauncher, tmp_path: Path
) -> None:
    import json

    dead, clock = DeadDriver(), Clock()
    for _ in range(2):
        try_visit(tmp_path, dead, clock)
    assert try_visit(tmp_path, launcher.factory, clock) == "ok"
    assert json.loads(state_file(tmp_path).read_text())["failures"] == 0


def test_a_probe_that_ends_without_a_verdict_gives_its_lease_back(tmp_path: Path) -> None:
    """After the cooldown one attempt probes; if it ends because memory is short it says nothing
    about the browser, and the next attempt can probe at once (not after the lease)."""
    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path, dead, clock)
    clock.now += 601
    low = {
        "available_memory": lambda: 10 * 1024 * 1024,
        "limits": BrowserLimits(min_free_mb=1024, slot_wait_seconds=0),
    }
    client = visit(tmp_path, dead, clock, **low)
    with pytest.raises(BrowserMemoryPressureError):
        client.get(URL)
    client.close()
    assert dead.starts == 3  # nothing was started
    assert try_visit(tmp_path, dead, clock) == "failed"  # the lease was free again
    assert dead.starts == 4
    assert try_visit(tmp_path, dead, clock) == "suspended"


def test_a_probe_that_never_reports_blocks_the_others_only_for_its_lease(tmp_path: Path) -> None:
    from mi.collectors.browser_guard import PROBE_LEASE_SECONDS, LaunchBreaker

    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path, dead, clock)
    clock.now += 601
    limits = BrowserLimits()
    breaker = LaunchBreaker()
    assert breaker.check(str(tmp_path), limits, clock.now) != ""  # takes the lease, then dies
    with pytest.raises(BrowserLaunchSuspendedError, match="another process"):
        LaunchBreaker().check(str(tmp_path), limits, clock.now + 5)
    LaunchBreaker().check(str(tmp_path), limits, clock.now + PROBE_LEASE_SECONDS + 1)


def test_failures_long_ago_are_not_in_a_row_with_the_next(tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    for _ in range(2):
        try_visit(tmp_path, dead, clock)
    clock.now += 2 * 3600
    assert [try_visit(tmp_path, dead, clock) for _ in range(3)] == ["failed", "failed", "failed"]
    assert try_visit(tmp_path, dead, clock) == "suspended"


def test_an_open_breaker_is_not_forgotten_when_nobody_visits_for_days(tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path, dead, clock)
    clock.now += 10 * 86400
    assert try_visit(tmp_path, dead, clock) == "failed"  # the probe
    assert try_visit(tmp_path, dead, clock) == "suspended"  # and it suspends again at once


def test_a_clock_set_back_does_not_stretch_the_cooldown(tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    for _ in range(3):
        try_visit(tmp_path, dead, clock)
    clock.now -= 86400
    assert try_visit(tmp_path, dead, clock) == "suspended"
    clock.now += 601
    assert try_visit(tmp_path, dead, clock) == "failed"


def test_a_damaged_state_file_is_not_a_reason_to_stop_collecting(tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    state_file(tmp_path).parent.mkdir(parents=True)
    state_file(tmp_path).write_text("{not json")
    outcomes = [try_visit(tmp_path, dead, clock) for _ in range(5)]
    assert outcomes == ["failed"] * 3 + ["suspended"] * 2  # it still bounds the starts
    assert '"failures": 3' in state_file(tmp_path).read_text()  # and the file is repaired


def test_a_symlinked_state_file_is_never_followed(tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    outside = tmp_path / "outside.json"
    outside.write_text('{"failures": 0, "last_failure": 0, "until": 0}')
    state_file(tmp_path).parent.mkdir(parents=True)
    state_file(tmp_path).symlink_to(outside)
    outcomes = [try_visit(tmp_path, dead, clock) for _ in range(5)]
    assert outcomes == ["failed"] * 3 + ["suspended"] * 2
    assert outside.read_text() == '{"failures": 0, "last_failure": 0, "until": 0}'


def test_without_a_usable_state_file_the_process_still_bounds_itself(tmp_path: Path) -> None:
    dead, clock = DeadDriver(), Clock()
    lock = tmp_path / "browser-tmp" / "launch-breaker.lock"
    lock.mkdir(parents=True)  # a directory where the lock file belongs: it cannot be opened
    outcomes = [try_visit(tmp_path, dead, clock) for _ in range(27)]
    assert outcomes == ["failed"] * 3 + ["suspended"] * 24
    assert dead.starts == 3


# --- a state that cannot be stored still bounds the process; the state never leaves its directory
# (round 2 review) --------------------------------------------------------------------------------


def old_state(root: Path) -> None:
    """A state file from long ago: nothing failed."""
    state_file(root).parent.mkdir(parents=True, exist_ok=True)
    state_file(root).write_text('{"failures": 0, "last_failure": 0, "until": 0, "probe": ""}')


def test_a_state_that_cannot_be_written_does_not_lower_the_processs_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock opens, but no state reaches the file (a full or failing volume): every failed
    start used to be counted from the file's stale state again, so the count never reached the
    limit and every visit started a driver. The file may not lower this process's own count."""
    import errno

    from mi.collectors.browser_guard import LaunchBreaker

    def full(_dir_fd: int, _name: str, _body: bytes) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    old_state(tmp_path)
    monkeypatch.setattr(LaunchBreaker, "_write", staticmethod(full))
    dead, clock = DeadDriver(), Clock()
    outcomes = [try_visit(tmp_path, dead, clock) for _ in range(27)]
    assert outcomes == ["failed"] * 3 + ["suspended"] * 24
    assert dead.starts == 3
    assert '"failures": 0' in state_file(tmp_path).read_text()  # nothing reached the file
    assert not list(state_file(tmp_path).parent.glob("*.new"))  # no staging file left behind
    # once the volume takes writes again, the next write carries this process's count: after the
    # cooldown its probe lease is stored, and another process sees the open breaker and the lease
    monkeypatch.undo()
    clock.now += DEFAULT_START_COOLDOWN_SECONDS + 1
    from mi.collectors.browser_guard import launch_breaker

    assert launch_breaker.check(str(tmp_path), BrowserLimits(), clock.now) != ""
    with pytest.raises(BrowserLaunchSuspendedError, match="another process"):
        LaunchBreaker().check(str(tmp_path), BrowserLimits(), clock.now + 1)
    assert '"failures": 3' in state_file(tmp_path).read_text()


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="BSD file flags (macOS: every MI host)")
def test_a_state_file_that_cannot_be_replaced_still_bounds_the_starts(tmp_path: Path) -> None:
    """The same with a real failure: the state file is immutable (``chflags uchg``), so the
    rename that replaces it fails (EPERM) while the lock and the run directories work."""
    import stat

    old_state(tmp_path)
    os.chflags(state_file(tmp_path), stat.UF_IMMUTABLE)
    try:
        dead, clock = DeadDriver(), Clock()
        outcomes = [try_visit(tmp_path, dead, clock) for _ in range(27)]
        assert outcomes == ["failed"] * 3 + ["suspended"] * 24
        assert dead.starts == 3
        assert '"failures": 0' in state_file(tmp_path).read_text()
    finally:
        os.chflags(state_file(tmp_path), 0)


def test_the_state_stays_in_the_directory_that_was_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 review: the breaker checked browser-tmp, then opened the state (and replaced it)
    by its path again; ``O_NOFOLLOW`` guards only the last component, so browser-tmp replaced
    by a symlink in between sent the write elsewhere, apart from the lock guarding it. Every
    operation now goes through the descriptor of the directory it opened: the state lands next
    to the lock, in the directory that was checked, whatever replaced it."""
    import fcntl

    from mi.collectors import browser_guard
    from mi.collectors.browser_guard import LaunchBreaker

    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    moved = tmp_path / "moved"
    real_flock = fcntl.flock
    swapped: list[bool] = []

    def flock_then_swap(fd: int, operation: int) -> None:
        real_flock(fd, operation)
        if not swapped:  # once the lock is held: browser-tmp is replaced by a link out of the root
            swapped.append(True)
            (root / "browser-tmp").rename(moved)
            (root / "browser-tmp").symlink_to(outside)

    monkeypatch.setattr(browser_guard.fcntl, "flock", flock_then_swap)
    LaunchBreaker().failed(str(root), BrowserLimits(), 1000.0)
    assert swapped
    assert list(outside.iterdir()) == []  # nothing was read or written there
    import json

    assert json.loads((moved / "launch-breaker.json").read_text())["failures"] == 1
    assert (moved / "launch-breaker.lock").exists()  # the state is next to its lock


# --- the native e-disclosure fetcher shares the breaker and starts at most once (round 2 review)


def native_fetcher(root: Path) -> Any:
    from mi.core.settings import Settings
    from mi.edisclosure.collector import PlaywrightEdisclosureFetcher

    return PlaywrightEdisclosureFetcher(
        settings=Settings(data_root=root, allow_any_data_root=True), headless=True, settle_ms=0
    )


def test_a_failed_native_start_counts_and_the_fetcher_never_starts_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scheduled native fetcher started Playwright outside the breaker, and a failed start
    was retried for the next page of the same run. Now the failure counts for every process of
    the data root and is final for the fetcher: it is raised as BrowserStartError (on which the
    collector ends the run, never taking it for one page's error) for that page and every later
    one."""
    import json

    import playwright.sync_api

    from mi.edisclosure.collector import BrowserStartError

    dead = DeadDriver()
    monkeypatch.setattr(playwright.sync_api, "sync_playwright", dead)
    fetcher = native_fetcher(tmp_path)
    try:
        with pytest.raises(BrowserStartError, match=r"playwright failed to start: .*Connection"):
            fetcher.fetch("https://e-disclosure.ru/")
        assert dead.starts == 1
        with pytest.raises(BrowserStartError, match="did not start"):
            fetcher.fetch("https://e-disclosure.ru/portal/company.aspx?id=3043")
        assert dead.starts == 1  # no second driver, profile or scratch directory
        assert leftovers(tmp_path) == []
    finally:
        fetcher.close()
    assert json.loads(state_file(tmp_path).read_text())["failures"] == 1


def test_native_edisclosure_and_browser_clients_share_one_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two failed BrowserClient starts and a failed native one are three in a row: the next
    launch of either kind is suspended, before any driver or scratch directory."""
    import time

    import playwright.sync_api

    from mi.edisclosure.collector import BrowserStartError

    dead, clock = DeadDriver(), Clock()
    clock.now = time.time()  # the native fetcher reads the wall clock
    monkeypatch.setattr(playwright.sync_api, "sync_playwright", dead)
    assert [try_visit(tmp_path, dead, clock) for _ in range(2)] == ["failed", "failed"]
    fetcher = native_fetcher(tmp_path)
    with pytest.raises(BrowserUnavailableError, match="failed to start"):
        fetcher.fetch("https://e-disclosure.ru/")
    fetcher.close()
    assert dead.starts == 3
    assert try_visit(tmp_path, dead, clock) == "suspended"
    suspended = native_fetcher(tmp_path)
    with pytest.raises(
        BrowserStartError, match=r"browser launching is suspended .*nothing was launched"
    ) as raised:
        suspended.fetch("https://e-disclosure.ru/")
    assert isinstance(raised.value.__cause__, BrowserLaunchSuspendedError)
    with pytest.raises(BrowserStartError):  # and it does not ask again for the next page
        suspended.fetch("https://e-disclosure.ru/portal/company.aspx?id=3043")
    suspended.close()
    assert dead.starts == 3
    assert leftovers(tmp_path) == []


def test_a_failed_native_chromium_launch_after_the_driver_started_counts_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver answered, Chromium's launch failed: said as such (BrowserClient's wording),
    counted, the run directory removed with the driver gone, and no second start."""
    import json

    import playwright.sync_api

    from mi.edisclosure.collector import BrowserStartError

    launcher = ProcessLauncher(profiles=True, fail_after_profile=True)
    monkeypatch.setattr(playwright.sync_api, "sync_playwright", launcher.factory)
    fetcher = native_fetcher(tmp_path)
    try:
        with pytest.raises(BrowserStartError, match="playwright chromium launch failed: "):
            fetcher.fetch("https://e-disclosure.ru/")
        with pytest.raises(BrowserStartError, match="did not start"):
            fetcher.fetch("https://e-disclosure.ru/portal/company.aspx?id=3043")
        assert len(launcher.drivers) == 1
        assert all(driver.poll() is not None for driver in launcher.drivers)
        assert leftovers(tmp_path) == []
    finally:
        fetcher.close()
        launcher.cleanup()
    assert json.loads(state_file(tmp_path).read_text())["failures"] == 1


@pytest.mark.parametrize(
    "message", [DRIVER_DIED, "Playwright driver lifecycle deadline exceeded after 30 s"]
)
def test_driver_start_pressure_does_not_trip_breaker(tmp_path, caplog, message):
    class FailingDriver(DeadDriver):
        def __enter__(self):
            self.starts += 1
            raise RuntimeError(message)

    driver = FailingDriver()
    readings = iter([200, 200, 10] * 4)
    limits = BrowserLimits(min_free_mb=100, slot_wait_seconds=0)
    for _ in range(4):
        client = visit(
            tmp_path,
            driver,
            Clock(),
            limits=limits,
            available_memory=lambda: next(readings) * 1024 * 1024,
        )
        with pytest.raises(BrowserMemoryPressureError):
            client.get(URL)
        client.close()
    assert driver.starts == 4
    assert "memory pressure" in caplog.text


def test_driver_deadline_environment(monkeypatch):
    from mi.collectors import browser

    monkeypatch.setenv("MI_BROWSER_DRIVER_DEADLINE_SECONDS", "75")
    assert browser._driver_seconds() == 75
