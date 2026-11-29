"""Late site navigations are retried without changing the requested URL (offline)."""

from pathlib import Path

import httpx
import pytest
from playwright.sync_api import Error, TimeoutError

from mi.collectors.browser import BrowserClient, BrowserSettings
from mi.collectors.challenge import BotChallengeError

from .fake_playwright import FakePage, World
from .test_browser import CLOUDFLARE, HEALTHY, URL, make

NAVIGATING = (
    "Page.content: Unable to retrieve content because the page is navigating "
    "and changing the content."
)


@pytest.mark.parametrize("authenticated", [False, True], ids=["collector", "session"])
@pytest.mark.parametrize("discover", [False, True], ids=["article", "discovery"])
def test_navigation_race_recovers_without_renavigating(
    tmp_path: Path, authenticated: bool, discover: bool
) -> None:
    world = World()
    world.page(URL, HEALTHY, final_url=URL + "?redirected=1", content_errors={0: Error(NAVIGATING)})
    state = {"cookies": [], "origins": []} if authenticated else None
    with make(world, tmp_path, storage_state=state, capture_xhr=discover) as client:
        response = client.get(URL, discover=discover)
    assert "monetary policy" in response.text
    assert response.requested_url == URL and response.final_url == URL + "?redirected=1"
    assert world.urls == [URL]
    assert world.load_waits and all(state == "load" for state, _ in world.load_waits)
    assert world.browsers[0].contexts[0].kwargs.get("storage_state") == state


def test_persistent_navigation_race_has_three_attempts_and_existing_failure(tmp_path: Path) -> None:
    world = World()
    world.page(URL, content_errors=dict.fromkeys(range(10), Error(NAVIGATING)))
    with make(world, tmp_path) as client, pytest.raises(httpx.TransportError) as err:
        client.get(URL)
    assert "browser navigation to" in str(err.value) and NAVIGATING in str(err.value)
    page = world.browsers[0].contexts[0].pages[0]
    assert page._calls == 3 and page.closed
    assert world.urls == [URL]
    assert world.settles[-2:] == [100, 100]


def test_settle_timeout_is_best_effort_and_still_reads_content(tmp_path: Path) -> None:
    world = World()
    world.page(URL, HEALTHY, settle_error=TimeoutError("load timed out"))
    with make(world, tmp_path) as client:
        assert "monetary policy" in client.get(URL).text
    assert len(world.load_waits) == 1
    assert 0 < world.load_waits[0][1] <= 1000
    assert world.browsers[0].contexts[0].pages[0]._calls == 1


def test_navigation_retry_does_not_hide_other_content_errors(tmp_path: Path) -> None:
    world = World()
    world.page(URL, content_errors={0: Error(NAVIGATING), 1: Error("Target closed")})
    with (
        make(world, tmp_path) as client,
        pytest.raises(httpx.TransportError, match="Target closed"),
    ):
        client.get(URL)
    assert world.browsers[0].contexts[0].pages[0]._calls == 2


@pytest.mark.parametrize("persistent", [False, True])
def test_challenge_poll_content_uses_bounded_navigation_retries(
    tmp_path: Path, persistent: bool
) -> None:
    world = World()
    errors = dict.fromkeys(range(1, 10) if persistent else [1], Error(NAVIGATING))
    world.page(URL, [CLOUDFLARE, CLOUDFLARE, HEALTHY], status=403, content_errors=errors)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with BrowserClient(
        BrowserSettings(data_root=tmp_path, delay_seconds=0),
        playwright_factory=world.factory,
        sleep=sleep,
        monotonic=lambda: now[0],
    ) as client:
        if persistent:
            with pytest.raises(httpx.TransportError, match="browser navigation to"):
                client.get(URL)
            assert world.browsers[0].contexts[0].pages[0]._calls == 4
        else:
            assert "monetary policy" in client.get(URL).text
    assert world.urls == [URL]


def test_navigation_retry_preserves_bot_challenge_error(tmp_path: Path) -> None:
    world = World()
    world.page(URL, CLOUDFLARE, status=403, content_errors={0: Error(NAVIGATING)})
    with make(world, tmp_path) as client, pytest.raises(BotChallengeError) as err:
        client.get(URL)
    assert err.value.vendor == "cloudflare" and err.value.status_code == 403
    assert world.urls == [URL]


def test_late_navigation_response_is_used_for_challenge_detection(tmp_path: Path) -> None:
    world = World()
    world.page(
        URL,
        "<html>Checking connection</html>",
        content_errors={0: Error(NAVIGATING)},
        reloads={1: (403, {"cf-mitigated": "challenge"})},
    )
    with make(world, tmp_path) as client, pytest.raises(BotChallengeError):
        client.get(URL)


def test_settle_and_retries_share_the_navigation_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    world.page(URL, content_errors=dict.fromkeys(range(10), Error(NAVIGATING)))
    now = [0.0]
    goto = FakePage.goto

    def slow_goto(self, *args, **kwargs):
        result = goto(self, *args, **kwargs)
        now[0] += 0.75
        return result

    def load(self, state, *, timeout):
        world.load_waits.append((state, timeout))
        now[0] += timeout / 1000
        raise TimeoutError("load timed out")

    def wait(self, ms):
        world.settles.append(ms)
        now[0] += ms / 1000

    monkeypatch.setattr(FakePage, "goto", slow_goto)
    monkeypatch.setattr(FakePage, "wait_for_load_state", load)
    monkeypatch.setattr(FakePage, "wait_for_timeout", wait)
    with (
        BrowserClient(
            BrowserSettings(data_root=tmp_path, delay_seconds=0, timeout_seconds=1),
            playwright_factory=world.factory,
            monotonic=lambda: now[0],
        ) as client,
        pytest.raises(httpx.TransportError, match="browser navigation to"),
    ):
        client.get(URL)
    assert now[0] <= 1
    assert world.load_waits == [("load", 250)]
    # The settle consumed the budget: even the first DOM read must not start.
    assert world.browsers[0].contexts[0].pages[0]._calls == 0
    assert world.urls == [URL]


def test_challenge_grace_is_clamped_to_remaining_fetch_budget(tmp_path: Path) -> None:
    world = World()
    world.page(URL, CLOUDFLARE, status=403)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with (
        BrowserClient(
            BrowserSettings(data_root=tmp_path, delay_seconds=0, timeout_seconds=1),
            playwright_factory=world.factory,
            sleep=sleep,
            monotonic=lambda: now[0],
        ) as client,
        pytest.raises(BotChallengeError),
    ):
        client.get(URL)
    assert now[0] <= 1
    assert world.urls == [URL]


def test_no_content_retry_starts_after_backoff_exhausts_fetch_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    world.page(URL, content_errors=dict.fromkeys(range(10), Error(NAVIGATING)))
    now = [0.0]

    def wait(self, ms):
        world.settles.append(ms)
        now[0] += ms / 1000

    monkeypatch.setattr(FakePage, "wait_for_timeout", wait)
    with (
        BrowserClient(
            BrowserSettings(data_root=tmp_path, delay_seconds=0, timeout_seconds=0.05, settle_ms=0),
            playwright_factory=world.factory,
            monotonic=lambda: now[0],
        ) as client,
        pytest.raises(httpx.TransportError, match="browser navigation to"),
    ):
        client.get(URL)
    assert world.settles == [50]
    assert now[0] == 0.05
    assert world.browsers[0].contexts[0].pages[0]._calls == 1
    assert world.urls == [URL]
