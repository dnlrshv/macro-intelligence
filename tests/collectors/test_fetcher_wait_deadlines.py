"""Q10a: no wait inside a fetch outlives the caller's deadline (a web visit's remaining budget).

The deadline already capped each request's own timeout. These tests pin the waits around the
requests: curl_cffi's retry backoff, ``Retry-After`` and per-host pacing, and Chromium's pacing
and startup (driver handshake, executable lookup, launch attempts and the pauses between them,
the browser context, and the startup waits of the browser lifecycle bounds: the global slot and
confirming a failed launch attempt gone). Fake clocks advance only by what the client actually
sleeps or spends, so the elapsed time is exactly the delay a visit would see. No network, no real
browser.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

import mi.collectors.browser as browser_mod
from mi.collectors import browser_guard
from mi.collectors.browser import BrowserClient, BrowserSettings
from mi.collectors.browser_guard import BrowserLimits, BrowserProcesses, ProcessRow
from mi.collectors.cffi import CffiClient
from mi.collectors.http import (
    deadline_spent,
    limit_to_deadline,
    pause_within_deadline,
    response_deadline,
)

from .fake_playwright import World

URL = "https://news.example.com/markets"


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


# -- the shared helper -------------------------------------------------------------------------


def test_pause_never_sleeps_past_the_response_deadline() -> None:
    clock = Clock()
    pause_within_deadline(3.0, clock.sleep)  # no deadline: the full wait
    assert clock.now == 3.0
    with response_deadline(clock.now + 0.1, clock):
        pause_within_deadline(0.04, clock.sleep)  # fits: slept in full
        with pytest.raises(httpx.ReadTimeout):
            pause_within_deadline(120.0, clock.sleep)  # cut at the deadline, then a timeout
    assert clock.slept == [3.0, 0.04, pytest.approx(0.06)]
    assert clock.now == pytest.approx(3.1)
    with response_deadline(clock.now, clock), pytest.raises(httpx.ReadTimeout):
        pause_within_deadline(1.0, clock.sleep)  # nothing left: no sleep at all
    assert clock.now == pytest.approx(3.1)


def test_under_a_millisecond_left_of_a_deadline_is_spent() -> None:
    """curl_cffi gives libcurl whole milliseconds (``int(seconds * 1000)``) and libcurl reads 0
    as no timeout at all: a remainder that truncates to 0 is spent, not handed on."""
    clock = Clock()
    with response_deadline(0.0005, clock):
        assert deadline_spent()
        with pytest.raises(httpx.TimeoutException):
            limit_to_deadline(30.0)
    with response_deadline(0.001, clock):
        assert not deadline_spent()
        assert int(limit_to_deadline(30.0) * 1000) == 1  # the least curl still bounds


# -- curl_cffi -----------------------------------------------------------------------------------


class Reply:
    def __init__(self, status: int, headers: dict[str, str] | None = None) -> None:
        self.status_code = status
        self.headers = httpx.Headers({"content-type": "text/plain", **(headers or {})})
        self.content = b"temporarily unavailable"
        self.encoding = "utf-8"


def cffi_client(clock: Clock, answer, *, delay: float = 0.0, retries: int = 3) -> CffiClient:
    """A CffiClient whose curl session ``answer(timeout)``s every request on ``clock``."""

    class Session:
        def __init__(self, **_kw: Any) -> None:
            self.requests: list[float] = []

        def get(self, url: str, *, timeout: float, **_kw: Any) -> Any:
            self.requests.append(timeout)
            return answer(timeout)

        def close(self) -> None: ...

    return CffiClient(
        delay_seconds=delay,
        retries=retries,
        session_factory=Session,
        sleep=clock.sleep,
        monotonic=clock,
    )


@pytest.fixture
def public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "mi.collectors.cffi.resolve_public_addresses", lambda _host, _port: ("8.8.8.8",)
    )


def test_cffi_retry_after_is_cut_at_the_visit_deadline(public_dns: None) -> None:
    clock = Clock()
    c = cffi_client(clock, lambda _timeout: Reply(503, {"Retry-After": "120"}))
    with response_deadline(0.05, clock), pytest.raises(httpx.HTTPError):
        c.get(URL)
    assert clock.now <= 0.05  # not the 120 s the server asked for
    assert c._session.requests == [0.05]  # one request; no retry starts after the deadline


def test_cffi_backoff_after_an_already_clamped_request_ends_at_the_deadline(
    public_dns: None,
) -> None:
    """The request's timeout was clamped to the 50 ms left; it used 40 ms of them before the
    503. The Retry-After wait gets the remaining 10 ms, not 120 s, and nothing follows it."""
    clock = Clock()

    def slow_503(timeout: float) -> Reply:
        clock.now += 0.04
        return Reply(503, {"Retry-After": "120"})

    c = cffi_client(clock, slow_503)
    with response_deadline(0.05, clock), pytest.raises(httpx.HTTPError):
        c.get(URL)
    assert c._session.requests == [0.05]
    assert clock.slept == [pytest.approx(0.01)]
    assert clock.now == pytest.approx(0.05)


def test_cffi_transport_retry_backoff_ends_at_the_deadline(public_dns: None) -> None:
    from curl_cffi.requests.exceptions import RequestException

    clock = Clock()

    def refused(timeout: float) -> Reply:
        clock.now += 0.03
        raise RequestException("Failed to perform, curl: (7) connection refused")

    c = cffi_client(clock, refused)
    with response_deadline(0.05, clock), pytest.raises(httpx.TransportError):
        c.get(URL)
    assert c._session.requests == [0.05]  # the 250 ms backoff would have outlived the budget
    assert clock.now == pytest.approx(0.05)


def test_cffi_host_pacing_ends_at_the_deadline(public_dns: None) -> None:
    clock = Clock()
    c = cffi_client(clock, lambda _timeout: Reply(200), delay=10.0)
    c.get(URL)  # unbudgeted: the first request to the host
    start = clock.now
    with response_deadline(start + 0.05, clock), pytest.raises(httpx.HTTPError):
        c.get(URL + "/next")  # the 10 s host delay cannot fit
    assert clock.now - start == pytest.approx(0.05)
    assert len(c._session.requests) == 1  # the second request was never sent


def test_cffi_never_hands_curl_a_timeout_it_reads_as_none(public_dns: None) -> None:
    """Half a millisecond left would reach libcurl as ``TIMEOUT_MS=0``, an unbounded transfer:
    the request does not start, and the fetch ends at once as a timeout."""
    clock = Clock()
    c = cffi_client(clock, lambda _timeout: Reply(200))
    with response_deadline(0.0005, clock), pytest.raises(httpx.TimeoutException):
        c.get(URL)
    assert all(int(timeout * 1000) >= 1 for timeout in c._session.requests)
    assert c._session.requests == [] and clock.now == 0.0  # nothing sent, no backoff slept


# -- Chromium ----------------------------------------------------------------------------------


def browser(world: World, root: Path, clock: Clock, **kw: Any) -> BrowserClient:
    settings = BrowserSettings(data_root=root, timeout_seconds=30, settle_ms=0, **kw)
    return BrowserClient(
        settings,
        playwright_factory=world.factory,
        sleep=clock.sleep,
        monotonic=clock,
        challenge_grace_seconds=0,
        hop_transport=world.hop_transport(),
    )


def spending_rpc(monkeypatch: pytest.MonkeyPatch, clock: Clock, method: str, cost: float) -> None:
    """``method`` takes ``cost`` seconds, or times out at its RPC limit when that is shorter."""
    real = browser_mod._browser_call

    def rpc(target: Any, name: str, seconds: float, *args: Any, **kwargs: Any) -> Any:
        if name == method:
            clock.now += min(seconds, cost)
            if seconds <= cost:
                raise TimeoutError("browser fetch deadline exceeded")
        return real(target, name, seconds, *args, **kwargs)

    monkeypatch.setattr(browser_mod, "_browser_call", rpc)


@pytest.mark.parametrize("method", ["launch", "new_context"])
def test_chromium_startup_ends_at_the_visit_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    clock = Clock()
    spending_rpc(monkeypatch, clock, method, cost=12.0)  # a cold start takes 12 s
    world = World()
    world.page(URL)
    with browser(world, tmp_path, clock, delay_seconds=0) as client:
        with response_deadline(0.05, clock), pytest.raises(httpx.TimeoutException):
            client.get(URL)
        assert clock.now <= 0.05
        assert world.navigations == []
        assert client._context is None and world.stopped == 1  # torn down, not leaked


def test_chromium_relaunch_pauses_end_at_the_visit_deadline(tmp_path: Path) -> None:
    clock = Clock()
    world = World(launch_failures=99)  # every launch fails at once; 2 s and 4 s pauses between
    with (
        browser(world, tmp_path, clock, delay_seconds=0) as client,
        response_deadline(0.5, clock),
        pytest.raises(httpx.TimeoutException),
    ):
        client.get(URL)
    assert clock.now == pytest.approx(0.5)
    assert len(world.launch_attempts) == 1  # no relaunch can start after the deadline


def test_chromium_launch_gets_only_the_remaining_time(tmp_path: Path) -> None:
    clock = Clock()
    world = World()
    world.page(URL)
    with browser(world, tmp_path, clock, delay_seconds=0) as client, response_deadline(2.5, clock):
        assert client.get(URL).status_code == 200
    assert world.launch_attempts[0]["timeout"] == 2500  # not the 30 s fetch timeout


def test_chromium_host_pacing_ends_at_the_visit_deadline(tmp_path: Path) -> None:
    clock = Clock()
    world = World()
    world.page(URL)
    world.page(URL + "/next")
    with browser(world, tmp_path, clock, delay_seconds=30) as client:
        client.get(URL)
        start = clock.now
        with response_deadline(start + 0.05, clock), pytest.raises(httpx.HTTPError):
            client.get(URL + "/next")  # the 30 s host delay cannot fit
    assert clock.now - start == pytest.approx(0.05)
    assert world.urls == [URL]


def test_chromium_executable_lookup_gets_only_the_remaining_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import playwright._impl._driver as driver

    seen: list[float] = []

    def run(*_args: Any, timeout: float, **_kw: Any) -> Any:
        seen.append(timeout)
        return subprocess.CompletedProcess([], 0, stdout="/opt/chromium-headless-shell\n")

    monkeypatch.setattr(driver, "compute_driver_executable", lambda: ("node", "/pw/cli.js"))
    monkeypatch.setattr(browser_mod.subprocess, "run", run)
    clock = Clock()
    with response_deadline(1.5, clock):
        browser_mod._headless_shell_executable()
    browser_mod._headless_shell_executable()
    assert seen == [1.5, browser_mod.DEFAULT_TIMEOUT_SECONDS]


def test_playwright_driver_handshake_is_killed_at_the_visit_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A driver whose handshake never answers is killed when the visit's time is up, not after
    the 30 s lifecycle allowance (real time: the watchdog is a real timer on a real process)."""
    import playwright.sync_api

    driver = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])

    class Transport:
        _proc = driver

    class Connection:
        _transport = Transport()

    class HangingManager:
        _connection = Connection()

        def __enter__(self) -> Any:
            driver.wait()  # "the handshake": it ends only when the driver process is killed
            raise RuntimeError("driver connection closed")

        def __exit__(self, *_exc: object) -> None: ...

    monkeypatch.setattr(playwright.sync_api, "sync_playwright", HangingManager)
    start = time.monotonic()
    try:
        with (
            response_deadline(start + 0.3, time.monotonic),
            pytest.raises(RuntimeError, match="driver connection closed"),
            browser_mod.default_playwright(),
        ):
            pass
        elapsed = time.monotonic() - start
    finally:
        with contextlib.suppress(ProcessLookupError):
            driver.kill()
        driver.wait()
    assert 0.3 <= elapsed < 10  # killed at the visit deadline, far before the 30 s allowance


# -- the browser lifecycle bounds' own startup waits (Q10b) --------------------------------------


@contextlib.contextmanager
def _slot_taken(root: Path) -> Iterator[None]:
    """Someone else holds the only global browser slot (here a second open file description of
    this process: ``flock`` locks it against the client's own)."""
    slots = root / "browser-tmp" / "slots"
    slots.mkdir(parents=True, exist_ok=True)
    fd = os.open(slots / "slot-0.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def test_chromium_slot_wait_ends_at_the_visit_deadline(tmp_path: Path) -> None:
    """Waiting for a global browser slot (``MI_BROWSER_SLOT_WAIT_SECONDS``, 120 s here) is a
    startup wait like the others: it ends at the visit's deadline, not after its own allowance,
    and nothing is launched."""
    clock = Clock()
    world = World()
    world.page(URL)
    limits = BrowserLimits(max_concurrent=1, min_free_mb=0, slot_wait_seconds=120)
    with (
        _slot_taken(tmp_path),
        browser(world, tmp_path, clock, delay_seconds=0, limits=limits) as client,
    ):
        with response_deadline(2.0, clock), pytest.raises(httpx.TimeoutException):
            client.get(URL)
        assert 2.0 <= clock.now <= 2.0 + browser_guard.SLOT_POLL_SECONDS  # not 120 s
        assert world.started == 0 and world.launch_attempts == []
        assert browser_guard.process_browser_owner() is None


DRIVER, CHROMIUM = 4_000_001, 4_000_002  # listed by the fake table only: never signalled


def test_a_failed_launch_attempts_kill_confirmation_ends_at_the_visit_deadline(
    tmp_path: Path,
) -> None:
    """A failed launch attempt's processes are killed and the launch is retried only once they
    are confirmed gone, waiting up to ``KILL_WAIT_SECONDS`` (5 s) for that. Inside a visit that
    confirmation is a startup wait too: it ends at the visit's deadline and no relaunch starts.
    (Teardown afterwards keeps its own bound, as every browser close does.)"""
    clock = Clock()
    gone_at = 3.0  # the failed attempt's Chromium exits 3 s after it was killed
    confirmations: list[tuple[float, bool]] = []

    def table() -> list[ProcessRow]:
        return [] if clock.now >= gone_at else [(CHROMIUM, DRIVER, CHROMIUM, "chromium")]

    class Tree(BrowserProcesses):
        def ensure_gone(self, **kw: Any) -> bool:
            gone = super().ensure_gone(**kw)
            confirmations.append((clock.now, gone))
            return gone

    def processes(_driver_pid: int | None, **kw: Any) -> BrowserProcesses:
        return Tree(
            DRIVER,
            table=table,
            kill=lambda *_a: None,
            killpg=lambda *_a: None,
            sleep=clock.sleep,
            monotonic=clock,
            **kw,
        )

    world = World(launch_failures=1)
    world.page(URL)
    client = BrowserClient(
        BrowserSettings(data_root=tmp_path, timeout_seconds=30, settle_ms=0, delay_seconds=0),
        playwright_factory=world.factory,
        sleep=clock.sleep,
        monotonic=clock,
        challenge_grace_seconds=0,
        hop_transport=world.hop_transport(),
        processes=processes,
    )
    with client:
        with response_deadline(0.5, clock), pytest.raises(httpx.TimeoutException):
            client.get(URL)
        at, gone = confirmations[0]  # before any relaunch: cut at the deadline, not after 5 s
        assert at == pytest.approx(0.5, abs=0.06) and gone is False
        assert len(world.launch_attempts) == 1  # never relaunched next to an unconfirmed one
        assert confirmations[-1] == (pytest.approx(gone_at, abs=0.06), True)  # teardown
        assert browser_guard.process_browser_owner() is None
