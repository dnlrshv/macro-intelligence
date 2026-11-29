"""A caller's run deadline (``BrowserSettings.run_deadline``) bounds every phase of a fetch.

A premium run's ``max_seconds`` must end the run, not only gate when its last fetch starts:
pacing, the slot wait, launch, page creation, navigation and a challenge's grace each used to
get their own full allowance after the run's time was up. A challenge the page has already shown
still stands when that time runs out: it is never reported as the deadline. Fake clock, fake
browser, offline.
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from mi.collectors import browser, browser_guard
from mi.collectors.browser import BrowserClient, BrowserRunDeadlineError, BrowserSettings
from mi.collectors.browser_guard import BrowserLimits, BrowserUnavailableError
from mi.collectors.challenge import BotChallengeError
from mi.collectors.http import HttpResponse, Validators, response_deadline

from .fake_browser_processes import ProcessLauncher, wait_until_dead
from .fake_playwright import MAIN_FRAME, FakeChromium, FakeContext, FakePage, World
from .test_browser import CLOUDFLARE, HEALTHY, URL

NO_FLOOR = BrowserLimits(min_free_mb=0, slot_wait_seconds=0)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def client(
    world: World,
    root: Path,
    clock: Clock,
    run_deadline: float | None,
    *,
    timeout: float = 30.0,
    delay: float = 0.0,
    limits: BrowserLimits = NO_FLOOR,
    grace: float = 0.0,
    documents: Any = None,
) -> BrowserClient:
    return BrowserClient(
        BrowserSettings(
            data_root=root,
            delay_seconds=delay,
            timeout_seconds=timeout,
            limits=limits,
            run_deadline=run_deadline,
        ),
        documents=documents,
        playwright_factory=world.factory,
        sleep=clock.sleep,
        monotonic=clock,
        challenge_grace_seconds=grace,
        hop_transport=world.hop_transport(),
    )


def _slow(monkeypatch: pytest.MonkeyPatch, clock: Clock, cls: type, name: str, s: float) -> None:
    original = getattr(cls, name)

    def slow(self: Any, *args: Any, **kwargs: Any) -> Any:
        clock.now += s
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, name, slow)


@pytest.fixture
def world() -> World:
    w = World()
    w.page(URL, HEALTHY)
    return w


def test_a_run_deadline_already_passed_starts_nothing(world: World, tmp_path: Path) -> None:
    clock = Clock()
    clock.now = 10.0
    with pytest.raises(BrowserRunDeadlineError, match="run deadline reached during start"):
        client(world, tmp_path, clock, run_deadline=10.0).get(URL)
    assert world.started == 0 and world.launch_attempts == []


def test_no_destination_check_starts_past_the_run_deadline(world: World, tmp_path: Path) -> None:
    """Round 3: ``get`` ran the caller's destination check (premium RSS: a blocking DNS lookup)
    before it looked at the run deadline, so a fetch asked for after the run's end still
    started one."""
    clock = Clock()
    clock.now = 2.0
    checked: list[str] = []
    with pytest.raises(BrowserRunDeadlineError, match="during start"):
        client(world, tmp_path, clock, run_deadline=1.0).get(URL, validate_url=checked.append)
    assert checked == []
    assert world.started == 0


def test_a_destination_check_that_runs_out_the_run_starts_nothing(
    world: World, tmp_path: Path
) -> None:
    clock = Clock()

    def slow_check(url: str) -> None:
        clock.now += 10.0  # e.g. a DNS lookup that hangs
        raise OSError("resolver timed out")

    with pytest.raises(BrowserRunDeadlineError, match="during destination check"):
        client(world, tmp_path, clock, run_deadline=5.0).get(URL, validate_url=slow_check)
    assert world.started == 0 and world.navigations == []


def test_no_hop_check_starts_once_the_navigation_is_past_the_run_deadline(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each document hop of the navigation is checked before Chromium sends it (from the
    DevTools pause): past the run deadline that check is not started either, and the hop is
    refused (answered, so the page is not left waiting on it)."""
    clock = Clock()
    checked: list[str] = []
    _slow(monkeypatch, clock, FakePage, "goto", 10.0)  # the navigation starts after the run's end
    late = client(world, tmp_path, clock, run_deadline=5.0)
    with pytest.raises(BrowserRunDeadlineError, match="during navigation"):
        late.get(URL, validate_url=checked.append)
    assert checked == [URL]  # only the check made before anything was contacted
    assert world.native_requests == []  # the refused hop was never sent
    late.close()


def test_teardown_past_the_run_deadline_gets_one_short_allowance(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3: once a run's time was up, ``close_browser`` still gave the context close and the
    browser close a full RPC allowance each (30 s + 30 s after a 1 s premium run) before the
    driver stop. The graceful steps now share one short allowance past the run deadline."""
    clock = Clock()
    allowances: list[float] = []
    call = browser._browser_call

    def record(target: Any, method: str, seconds: float, *args: Any, **kwargs: Any) -> Any:
        if method == "close":
            allowances.append(seconds)
        return call(target, method, seconds, *args, **kwargs)

    monkeypatch.setattr(browser, "_browser_call", record)
    finishing = client(world, tmp_path, clock, run_deadline=1.0)
    assert "monetary policy" in finishing.get(URL).text
    allowances.clear()  # the page's own close
    clock.now = 1.0  # the run's time is up
    finishing.close()
    assert len(allowances) == 2  # the context and the browser (nothing hung)
    assert all(0 < s <= browser.RUN_DEADLINE_CLEANUP_SECONDS for s in allowances), allowances
    assert world.browsers[0].closed


def test_a_close_that_does_not_answer_past_the_run_deadline_kills_the_browser(
    tmp_path: Path,
) -> None:
    """A wedged browser answers neither the context close nor the browser close: the first one
    to run out of the teardown allowance has the tree killed; no close gets a full allowance."""
    launcher = ProcessLauncher()
    launcher.world.page(URL, HEALTHY)
    try:
        wedged = BrowserClient(
            BrowserSettings(
                data_root=tmp_path,
                delay_seconds=0,
                timeout_seconds=10.0,
                limits=NO_FLOOR,
                run_deadline=time.monotonic() + 60.0,
            ),
            playwright_factory=launcher.factory,
            hop_transport=launcher.world.hop_transport(),
        )
        assert "monetary policy" in wedged.get(URL).text
        launcher.close_hangs = True
        wedged.settings.run_deadline = time.monotonic()  # the run's time is up
        started = time.monotonic()
        wedged.close()
        elapsed = time.monotonic() - started
        # One short allowance and the kill, not 10 s per close.
        assert elapsed < browser.RUN_DEADLINE_CLEANUP_SECONDS + 4.0, elapsed
        (group,) = launcher.chromium_groups
        assert wait_until_dead(group) == []
        assert browser_guard.process_browser_owner() is None
    finally:
        launcher.cleanup()


def test_pacing_never_sleeps_past_the_run_deadline(world: World, tmp_path: Path) -> None:
    clock = Clock()
    paced = client(world, tmp_path, clock, run_deadline=5.0, delay=10.0)
    assert "monetary policy" in paced.get(URL).text
    with pytest.raises(BrowserRunDeadlineError, match="during pacing"):
        paced.get(URL)  # the host's next request is due in 10 s, only 5 s are left
    assert clock.sleeps == [] and clock.now < 5.0
    assert world.urls == [URL]
    paced.close()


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


def test_the_slot_wait_ends_at_the_run_deadline(world: World, tmp_path: Path) -> None:
    holder = _hold_slot(tmp_path)
    try:
        clock = Clock()
        patient = client(
            world,
            tmp_path,
            clock,
            run_deadline=3.0,
            limits=BrowserLimits(max_concurrent=1, min_free_mb=0, slot_wait_seconds=120),
        )
        with pytest.raises(BrowserRunDeadlineError, match="during slot wait"):
            patient.get(URL)
        assert 3.0 <= clock.now <= 3.0 + browser_guard.SLOT_POLL_SECONDS
        assert world.started == 0 and world.launch_attempts == []
        assert browser_guard.process_browser_owner() is None
        patient.close()
    finally:
        holder.kill()
        holder.wait()


def test_a_slow_launch_is_cut_at_the_run_deadline(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    _slow(monkeypatch, clock, FakeChromium, "launch", 20.0)
    starved = client(world, tmp_path, clock, run_deadline=5.0)
    with pytest.raises(BrowserRunDeadlineError, match="during launch"):
        starved.get(URL)
    assert len(world.launch_attempts) == 1  # never retried
    assert world.launch_attempts[0]["timeout"] == 5000  # Playwright's own timeout is capped too
    assert world.navigations == []
    assert browser_guard.process_browser_owner() is None
    starved.close()


def test_page_creation_is_cut_at_the_run_deadline(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    _slow(monkeypatch, clock, FakeContext, "new_page", 12.0)
    with pytest.raises(BrowserRunDeadlineError, match="during page"):
        client(world, tmp_path, clock, run_deadline=5.0).get(URL)
    assert world.navigations == []


def test_navigation_is_bounded_by_the_run_deadline_not_its_own_budget(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer's case: a fetch started inside the budget used to get its full 30 s, so a
    1 s premium budget still stored a body read 10 s in."""
    clock = Clock()
    _slow(monkeypatch, clock, FakePage, "goto", 10.0)
    late = client(world, tmp_path, clock, run_deadline=1.0)
    with pytest.raises(BrowserRunDeadlineError, match="during navigation") as err:
        late.get(URL)
    assert world.navigations[0]["timeout"] == 1000
    assert URL not in str(err.value) and "news.example.com" not in str(err.value)
    # The timed-out navigation went through the wedged-browser teardown.
    assert world.browsers[0].closed and browser_guard.process_browser_owner() is None
    late.close()


@pytest.mark.parametrize(
    "checked", [False, True], ids=["no-destination-check", "destination-check"]
)
def test_a_challenge_grace_ends_at_the_run_deadline_and_the_challenge_stands(
    tmp_path: Path, checked: bool
) -> None:
    """Delta review of the Q10a rebase: a web visit's deadline, when tighter, is a premium
    section's run deadline, and a challenge still shown when that deadline ended its grace was
    raised as ``BrowserRunDeadlineError``: the collector took the publisher's refusal for a slow
    fetch, recorded the visit ``ok`` and went on with the section's other articles. The grace
    still ends at the run deadline; the challenge stands. The page it never returns gets no final
    destination check (none starts at the run's end), and its address stays redacted."""
    secret_url = URL + "?token=SYNTHETIC-URL-TOKEN"
    world = World()
    world.page(secret_url, CLOUDFLARE, status=200)
    clock = Clock()
    seen: list[str] = []
    fetcher = client(world, tmp_path, clock, run_deadline=4.0, grace=60.0)
    with pytest.raises(BotChallengeError) as err:
        fetcher.get(secret_url, validate_url=seen.append if checked else None)
    assert err.value.vendor == "cloudflare"
    assert "SYNTHETIC-URL-TOKEN" not in str(err.value)
    assert clock.now <= 4.0 + 0.01  # nothing waited past the run deadline
    assert world.urls == [secret_url]
    # the check before anything was contacted and the navigation's own hop, nothing after
    assert seen == ([secret_url, secret_url] if checked else [])
    assert world.browsers[0].contexts[0].pages[0].closed
    fetcher.close()


def test_a_run_deadline_that_passes_while_a_challenged_page_closes_leaves_the_challenge_standing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The grace ended within the run's time with the challenge still shown, but closing the
    page did not answer and its bounded close ran to the run deadline: the fetch, failed at the
    run deadline, was reported as that deadline. The challenge stands; the page that did not
    close still has the browser torn down as wedged."""
    world = World()
    world.page(URL, CLOUDFLARE, status=403)
    clock = Clock()

    def close(self: FakePage) -> None:
        clock.now += 2.0  # the bounded close's allowance runs out ...
        raise TimeoutError("browser fetch deadline exceeded")  # ... and it is cut

    monkeypatch.setattr(FakePage, "close", close)
    fetcher = client(world, tmp_path, clock, run_deadline=4.0, grace=2.0)
    with pytest.raises(BotChallengeError) as err:
        fetcher.get(URL)
    assert err.value.vendor == "cloudflare" and err.value.status_code == 403
    assert clock.now == 4.0  # the grace's 2 s, then the close's 2 s
    assert world.browsers[0].closed and fetcher._context is None  # wedged: torn down
    assert browser_guard.process_browser_owner() is None
    fetcher.close()


def _poll_cut_at(clock: Clock, at: float, how: str, *, reload: bool = False) -> Any:
    """``FakePage.content`` whose first challenge poll after a grace sleep is cut by the deadline
    at ``at`` (``cut``: the bounded read times out there; ``late``: it answers 10 s after it).
    With ``reload`` the challenge script reloads the page during that read, once the run's time
    is up (the request goes through the page's DevTools ``Fetch`` pause, as Chromium's would)."""
    original = FakePage.content

    def content(self: FakePage) -> str:
        if self._calls != 2:  # the page's read, the grace's first read, then this poll
            return original(self)
        clock.now = at
        if reload:
            with contextlib.suppress(RuntimeError):  # failed unsent: the page stays as it is
                self._fetch(self.url, "Document", MAIN_FRAME, "GET", [("accept", "text/html")])
        if how == "cut":
            self._calls += 1  # a read was issued ...
            raise TimeoutError("browser fetch deadline exceeded")  # ... and cut, as the RPC is
        clock.now += 10.0
        return original(self)

    return content


@pytest.mark.parametrize("how", ["cut", "late"])
@pytest.mark.parametrize("bound", ["run-deadline", "response-deadline"])
def test_a_challenge_poll_the_deadline_cuts_leaves_the_challenge_standing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, bound: str
) -> None:
    """A challenge already shown, whose next poll the deadline cut (the bounded DOM read timed
    out, or answered too late), ended the fetch as a timeout: a navigation failure, or past the
    run deadline that deadline. Either way a web visit rotated the URL like a slow fetch. The
    challenge stands, whichever deadline cut the poll (the run's, or a web visit's response
    deadline); the timed-out browser is still torn down as wedged, and nothing waits past it."""
    world = World()
    world.page(URL, CLOUDFLARE, status=403)
    clock = Clock()
    monkeypatch.setattr(FakePage, "content", _poll_cut_at(clock, 4.0, how))
    run_deadline = 4.0 if bound == "run-deadline" else None
    fetcher = client(world, tmp_path, clock, run_deadline=run_deadline, grace=60.0)
    with contextlib.ExitStack() as stack:
        if run_deadline is None:
            stack.enter_context(response_deadline(4.0, clock))
        with pytest.raises(BotChallengeError) as err:
            fetcher.get(URL)
    assert err.value.vendor == "cloudflare" and err.value.status_code == 403
    assert clock.sleeps == [2.0]  # one grace sleep, then the cut poll; no wait after it
    assert clock.now == (4.0 if how == "cut" else 14.0)
    assert world.urls == [URL]
    page = world.browsers[0].contexts[0].pages[0]
    assert page._calls == 3 and page.closed  # no read started after the cut one
    assert world.browsers[0].closed and fetcher._context is None  # wedged: torn down
    assert browser_guard.process_browser_owner() is None
    fetcher.close()


def test_a_challenge_reload_refused_at_the_run_deadline_leaves_the_challenge_standing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a destination check (premium RSS passes one), a navigation of the page is checked
    before Chromium sends it, and one past the run deadline is refused unsent. A challenge that
    reloaded itself as the run's time ran out left that refusal (the run deadline) as the
    fetch's error. Running out of time is no answer of the page: the challenge stands, and the
    reload was never sent."""
    world = World()
    world.page(URL, CLOUDFLARE, status=403)
    clock = Clock()
    monkeypatch.setattr(FakePage, "content", _poll_cut_at(clock, 4.0, "cut", reload=True))
    seen: list[str] = []
    fetcher = client(world, tmp_path, clock, run_deadline=4.0, grace=60.0)
    with pytest.raises(BotChallengeError) as err:
        fetcher.get(URL, validate_url=seen.append)
    assert err.value.vendor == "cloudflare"
    # the reload was paused and failed unsent, past the run deadline without a check
    assert [(p["url"], p["decision"]) for p in world.paused] == [(URL, "continue"), (URL, "fail")]
    assert world.native_requests == [URL]
    assert seen == [URL, URL]  # before anything was contacted, and the navigation's own hop
    assert clock.now == 4.0
    fetcher.close()


def test_a_challenge_that_clears_before_the_run_deadline_still_returns_the_page(
    tmp_path: Path,
) -> None:
    """Control: a challenge that clears within the time left still yields the page, whose final
    address is then checked like any page's."""
    world = World()
    world.page(URL, [CLOUDFLARE, CLOUDFLARE, HEALTHY], status=403)
    clock = Clock()
    seen: list[str] = []
    fetcher = client(world, tmp_path, clock, run_deadline=4.0, grace=60.0)
    response = fetcher.get(URL, validate_url=seen.append)
    assert response.status_code == 200 and "monetary policy" in response.text
    assert clock.now == 2.0  # cleared on the first poll
    assert seen == [URL, URL, URL]  # ... and the final address was checked
    fetcher.close()


def _first_grace_read_at(clock: Clock, at: float) -> Any:
    """``FakePage.content`` whose second read, the grace's first (right after the page's own read
    showed the challenge), is slow and answers at ``at``: the challenge may have cleared, in
    place or by reloading the page, while it ran. Every other read answers at once."""
    original = FakePage.content

    def content(self: FakePage) -> str:
        if self._calls == 1:
            clock.now = at
        return original(self)

    return content


def _challenged(world: World, form: str) -> None:
    """``URL`` shows a Cloudflare challenge, then the article from its second read on. ``reload``:
    the header-only challenge's script reloads the page during that read, the new main document
    without the challenge header; ``flagged``: the reload's new document still flags it;
    ``in-place``: no reload, the challenge's own refusal status stays the document's."""
    if form == "reload":
        world.page(
            URL, [CLOUDFLARE, HEALTHY], status=403, headers={"cf-mitigated": "challenge"},
            reloads={1: (200, {})},
        )  # fmt: skip
    elif form == "flagged":
        world.page(
            URL, [CLOUDFLARE, HEALTHY], status=403,
            reloads={1: (200, {"cf-mitigated": "challenge"})},
        )  # fmt: skip
    else:
        world.page(URL, [CLOUDFLARE, HEALTHY], status=403)


@pytest.mark.parametrize("form", ["in-place", "reload"])
@pytest.mark.parametrize("bound", ["run-deadline", "response-deadline"])
def test_a_page_the_first_grace_read_finds_cleared_is_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, bound: str
) -> None:
    """Delta review 2 of the Q10a rebase: the grace's first DOM read (right after the page's own
    read showed the challenge) was never judged. Slow, it answered the page cleared 4 s into a
    5 s deadline, too late for another poll after a sleep: the grace slept out the last second
    and raised the challenge, so a web visit blocked the source for the day. Every read that
    completes in time is judged at once, by the main document now shown (a reload's new status
    and headers; in place, without the challenge's refusal status). The page is returned, its
    final address checked, and nothing sleeps or reads after the read that found it cleared."""
    world = World()
    _challenged(world, form)
    clock = Clock()
    monkeypatch.setattr(FakePage, "content", _first_grace_read_at(clock, 4.0))
    run_deadline = 5.0 if bound == "run-deadline" else None
    fetcher = client(world, tmp_path, clock, run_deadline=run_deadline, grace=60.0)
    seen: list[str] = []
    with contextlib.ExitStack() as stack:
        if run_deadline is None:
            stack.enter_context(response_deadline(5.0, clock))
        response = fetcher.get(URL, validate_url=seen.append)
    assert response.status_code == 200 and "monetary policy" in response.text
    assert clock.now == 4.0 and clock.sleeps == []  # judged at once, no sleep after it
    page = world.browsers[0].contexts[0].pages[0]
    assert page._calls == 2 and page.closed  # no read after the one that found it cleared
    assert seen == [URL, URL, URL]  # ... and the page's final address was checked
    assert world.urls == [URL]
    fetcher.close()


@pytest.mark.parametrize("form", ["unchanged", "flagged", "late"])
def test_a_first_grace_read_without_a_timely_clearance_leaves_the_challenge_standing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """Control: the grace's first read that completes in time still showing the challenge (the
    page unchanged, or a reload whose new document still flags it), or that would show the page
    cleared only past the deadline (a late answer is rejected unjudged), leaves the challenge
    standing. The grace waits out only what is left of the deadline; no read starts at or after
    it."""
    world = World()
    if form == "unchanged":
        world.page(URL, CLOUDFLARE, status=403)
    else:
        _challenged(world, "flagged" if form == "flagged" else "in-place")
    clock = Clock()
    at = 6.0 if form == "late" else 4.0
    monkeypatch.setattr(FakePage, "content", _first_grace_read_at(clock, at))
    fetcher = client(world, tmp_path, clock, run_deadline=5.0, grace=60.0)
    with pytest.raises(BotChallengeError) as err:
        fetcher.get(URL)
    assert err.value.vendor == "cloudflare"
    page = world.browsers[0].contexts[0].pages[0]
    assert page._calls == 2 and page.closed  # the page's read and the grace's first only
    if form == "late":
        assert clock.now == 6.0 and clock.sleeps == []  # nothing waited after the late read
        assert world.browsers[0].closed and fetcher._context is None  # wedged: torn down
    else:
        assert clock.now == 5.0 and clock.sleeps == [1.0]  # what was left, then no read
    assert world.urls == [URL]
    fetcher.close()


class _SlowDocuments:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock

    def get(self, url: str, validators: Validators | None = None, **_kw: Any) -> HttpResponse:
        self.clock.now += 10.0
        return HttpResponse(url, url, 200, httpx.Headers({}), content=b"%PDF-1.4")

    def close(self) -> None:
        pass


def test_a_document_read_past_the_run_deadline_is_not_returned(
    world: World, tmp_path: Path
) -> None:
    clock = Clock()
    pdf = "https://news.example.com/report.pdf"
    docs = client(world, tmp_path, clock, run_deadline=5.0, documents=_SlowDocuments(clock))
    with pytest.raises(BrowserRunDeadlineError, match="during download"):
        docs.get(pdf)


def test_without_a_run_deadline_slow_phases_keep_their_own_budgets(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    _slow(monkeypatch, clock, FakeChromium, "launch", 20.0)
    _slow(monkeypatch, clock, FakePage, "goto", 20.0)
    with client(world, tmp_path, clock, run_deadline=None) as fine:
        assert "monetary policy" in fine.get(URL).text
    assert world.navigations[0]["timeout"] == 30000


def test_the_run_deadline_error_is_a_browser_unavailable_error() -> None:
    assert issubclass(BrowserRunDeadlineError, BrowserUnavailableError)
    assert browser_guard.BrowserRunDeadlineError is BrowserRunDeadlineError


def _gone(pid: int) -> bool:
    """``pid`` no longer runs (a zombie waiting to be reaped counts as gone)."""
    out = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()
    return not out or out.startswith("Z")


def _running(path: Path) -> list[str]:
    """Live (non-zombie) processes whose command line mentions ``path``."""
    out = subprocess.run(
        ["ps", "-A", "-ww", "-o", "stat=,command="], capture_output=True, text=True, check=True
    ).stdout
    return [line for line in out.splitlines() if str(path) in line and not line.startswith("Z")]


def test_the_production_driver_handshake_is_cut_at_the_run_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2: the run deadline capped Chromium's launch, but not Playwright's own driver start
    (``sync_playwright().__enter__``: spawning the Node driver and its handshake), which only a
    fixed 30 s watchdog bounded: a 10 s handshake ran to its end on a 1 s budget. This goes
    through the production startup path (no injected factory: ``default_playwright``, the
    installed ``sync_playwright`` and its pipe transport); only the Node driver executable is a
    stand-in (``PLAYWRIGHT_NODEJS_PATH``) that does not answer for 20 s."""
    import playwright.sync_api  # noqa: F401 (imported up front: only the startup is timed)

    pid_file = tmp_path / "driver.pid"
    driver = tmp_path / "node"
    driver.write_text(f'#!/bin/sh\necho $$ > "{pid_file}"\nexec sleep 20\n')
    driver.chmod(0o755)
    monkeypatch.setenv("PLAYWRIGHT_NODEJS_PATH", str(driver))
    slow = BrowserClient(
        BrowserSettings(
            data_root=tmp_path,
            delay_seconds=0,
            limits=NO_FLOOR,
            run_deadline=time.monotonic() + 3.0,
        )
    )
    started = time.monotonic()
    with pytest.raises(BrowserRunDeadlineError, match="during launch"):
        slow.get(URL)
    assert time.monotonic() - started < 8.0  # cut at the 3 s deadline, not after 20 s
    # No stand-in driver survives: killed while it waited for the handshake, or, on a host so
    # loaded that the run's time was up when it was spawned, before it ran a single line.
    if pid_file.exists():
        assert _gone(int(pid_file.read_text()))
    assert _running(driver) == []
    assert browser_guard.process_browser_owner() is None
    slow.close()


def test_the_driver_watchdog_kills_a_driver_spawned_after_its_allowance_ran_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The allowance can run out while the handshake is still spawning the driver: the watchdog
    used to find no process then, and the handshake ran on unbounded. It now kills the driver
    as soon as it exists."""
    launcher = ProcessLauncher()
    manager = SimpleNamespace()
    monkeypatch.setattr(browser, "DEFAULT_TIMEOUT_SECONDS", 0.05)
    try:
        started = time.monotonic()
        with (
            pytest.raises(BrowserUnavailableError, match="lifecycle deadline"),
            browser._driver_watchdog(manager),
        ):
            time.sleep(0.3)  # spawning the driver is slow (memory pressure)
            driver = launcher.spawn_driver()
            manager._connection = SimpleNamespace(_transport=SimpleNamespace(_proc=driver))
            driver.wait(timeout=10)  # the handshake: the stand-in driver never answers
        assert time.monotonic() - started < 5.0
    finally:
        launcher.cleanup()
