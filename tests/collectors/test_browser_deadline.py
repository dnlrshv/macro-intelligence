"""Real sync Playwright dispatcher, suspended RPCs; no Chromium, downloads or network."""

import asyncio
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import sync_playwright

from mi.collectors.browser import BrowserClient, BrowserSettings
from mi.collectors.challenge import BotChallengeError

from .fake_playwright import FakeContext, FakePage, World
from .test_browser import CLOUDFLARE, HEALTHY, URL


class SlowBody(httpx.SyncByteStream):
    """Every chunk beats the per-read timeout, but the whole body exceeds the budget."""

    def __init__(self) -> None:
        self.reads = 0
        self.closed = False

    def __iter__(self):
        for _ in range(35):
            time.sleep(0.01)
            self.reads += 1
            yield b"body"

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("mode", ["authenticated-document", "public-document", "pinned-html"])
def test_slow_http_body_cannot_extend_browser_fetch_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from mi.collectors.http import PoliteClient

    stream = SlowBody()
    url = URL if mode == "pinned-html" else URL + "/report.pdf"
    requests = []

    def handle(request):
        requests.append(str(request.url))
        return httpx.Response(200, stream=stream, headers={"set-cookie": "hop=synthetic; Path=/"})

    world = World()
    world.page(url, HEALTHY)
    transport = httpx.MockTransport(handle)
    documents = (
        PoliteClient(transport=transport, delay_seconds=0, timeout_seconds=0.05)
        if mode == "public-document"
        else None
    )
    with sync_playwright() as playwright:
        # Execute the synchronous pinned callback on the real dispatcher loop. Its deadline
        # timer cannot run while HTTPX consumes the body, so it cannot fix the slow stream.
        if mode == "pinned-html":
            original_goto = FakePage.goto
            monkeypatch.setattr(FakePage, "_sync", lambda self, coro: playwright._sync(coro))

            async def navigate(page, *args, **kwargs):
                return original_goto(page, *args, **kwargs)

            monkeypatch.setattr(
                FakePage, "goto", lambda self, *a, **kw: self._sync(navigate(self, *a, **kw))
            )
            monkeypatch.setattr(BrowserClient, "_pinned", lambda self, target: True)
        with BrowserClient(
            BrowserSettings(
                data_root=tmp_path,
                timeout_seconds=0.05,
                delay_seconds=0,
                settle_ms=0,
                user_agent="offline-test",
                headers={"X-Source": "synthetic"} if mode == "pinned-html" else {},
                source_url=url,
            ),
            documents=documents,
            hop_transport=transport,
            playwright_factory=world.factory,
        ) as client:
            start = time.monotonic()
            with pytest.raises(httpx.TransportError):
                client.get(url)
            assert time.monotonic() - start < 0.25
            assert 0 < stream.reads < 35
            assert stream.closed
            assert requests == [url]
            assert not client._hop_client.cookies
            assert not world.added_cookies
            if mode == "pinned-html":
                assert client._context is None
                assert world.browsers[0].closed
    assert world.urls == ([url] if mode == "pinned-html" else [])


def test_deadline_interrupts_a_blocked_body_read_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpcore
    from httpcore._backends.sync import SyncStream

    reader, writer = socket.socketpair()
    # Use the real HTTPX/HTTPCore body reader and network_stream extension. Only socket
    # creation is replaced; no DNS, TCP, browser or external network is involved.
    monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", lambda *a, **kw: SyncStream(reader))
    writer.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n")
    world = World()
    with BrowserClient(
        BrowserSettings(
            data_root=tmp_path, delay_seconds=0, timeout_seconds=0.2, user_agent="offline-test"
        ),
        playwright_factory=world.factory,
        hop_transport=httpx.HTTPTransport(),
    ) as client:
        # Safety release: a broken implementation fails promptly instead of hanging pytest.
        safety = threading.Timer(0.7, writer.close)
        pulse = threading.Timer(0.15, lambda: writer.sendall(b"first chunk"))
        safety.start()
        pulse.start()
        try:
            start = time.monotonic()
            with pytest.raises(httpx.TransportError) as error:
                client.get("http://news.example.com/report.pdf")
            assert time.monotonic() - start < 0.3
            assert "deadline exceeded" in str(error.value)
            assert reader.fileno() == -1
        finally:
            pulse.cancel()
            pulse.join()
            safety.cancel()
            safety.join()
            writer.close()
            reader.close()


@pytest.mark.parametrize("document", [False, True])
def test_page_creation_timeout_is_normalized_and_invalidates_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, document: bool
) -> None:
    world = World()
    with sync_playwright() as playwright:
        monkeypatch.setattr(FakeContext, "_sync", lambda self, coro: playwright._sync(coro))
        monkeypatch.setattr(FakeContext, "new_page", lambda self: self._sync(asyncio.sleep(0.8)))
        with BrowserClient(
            BrowserSettings(data_root=tmp_path, delay_seconds=0, timeout_seconds=0.05),
            playwright_factory=world.factory,
        ) as client:
            with pytest.raises(httpx.TransportError, match="deadline exceeded"):
                client.get(URL + "/report.pdf" if document else URL)
            assert client._context is None
            assert world.browsers[0].closed
        assert world.started == world.stopped == 1
        assert world.urls == []


def test_page_close_timeout_discards_browser_before_next_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    world.page(URL, HEALTHY)
    with sync_playwright() as playwright:
        monkeypatch.setattr(FakePage, "_sync", lambda self, coro: playwright._sync(coro))
        monkeypatch.setattr(FakePage, "close", lambda self: self._sync(asyncio.sleep(0.8)))
        with BrowserClient(
            BrowserSettings(data_root=tmp_path, delay_seconds=0, settle_ms=0, timeout_seconds=0.05),
            playwright_factory=world.factory,
        ) as client:
            for _ in range(2):
                assert client.get(URL).status_code == 200
                assert client._context is None
                assert world.browsers[-1].closed
                assert world.browsers[-1].contexts[0].closed
            assert len(world.browsers) == 2
            assert world.started == world.stopped == 2


@pytest.mark.parametrize("headed", [False, True], ids=["collector", "session-probe"])
@pytest.mark.parametrize("discover", [False, True])
@pytest.mark.parametrize("poll", [0, 1, 2], ids=["initial-dom", "poll-fetch", "poll-grace"])
def test_suspended_dom_rpc_is_interrupted_before_fetch_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headed: bool, discover: bool, poll: int
) -> None:
    owner = threading.get_ident()
    threads = []
    cancelled = []
    world = World()
    world.page(URL, CLOUDFLARE if poll else HEALTHY)
    original = FakePage.content
    monkeypatch.setattr("mi.collectors.browser.CHALLENGE_POLL_SECONDS", 0.005)

    # Use the installed library's sync dispatcher/greenlet on its owning thread. This also
    # detects accidentally running the DOM call on a timer/executor thread.
    with sync_playwright() as playwright:
        monkeypatch.setattr(FakePage, "_sync", lambda self, coro: playwright._sync(coro))

        async def suspended():
            threads.append(threading.get_ident())
            try:
                await asyncio.sleep(0.8)  # safety release: baseline fails instead of hanging tests
            except asyncio.CancelledError:
                cancelled.append(True)
                # A stuck driver's cancellation acknowledgement must not extend the deadline.
                await asyncio.sleep(0.8)
            return HEALTHY

        def content(self):
            # On a challenge, block an actual poll, after both initial reads.
            if not poll or self._calls >= 2:
                return self._sync(suspended())
            return original(self)

        monkeypatch.setattr(FakePage, "content", content)
        with BrowserClient(
            BrowserSettings(
                data_root=tmp_path,
                delay_seconds=0,
                settle_ms=0,
                timeout_seconds=1 if poll == 2 else 0.05,
                headed=headed,
                capture_xhr=discover,
                storage_state={"cookies": [], "origins": []} if headed else None,
            ),
            playwright_factory=world.factory,
            challenge_grace_seconds=0.05 if poll == 2 else 10,
        ) as client:
            start = time.monotonic()
            # The page's own read cut by the deadline fails the fetch as a timeout; a challenge
            # the page already showed stands when time cuts its poll (the fetch's deadline, or
            # the grace's end), as it does when its grace simply runs out.
            expected = (
                pytest.raises(BotChallengeError, match=r"bot challenge \(cloudflare\)")
                if poll
                else pytest.raises(httpx.TransportError, match="deadline exceeded")
            )
            with expected:
                client.get(URL, discover=discover)
            elapsed = time.monotonic() - start
            # Pump the loop to confirm cancellation reached the suspended operation.
            playwright._sync(asyncio.sleep(0))
            assert cancelled == [True]
            assert elapsed < 0.5
            assert threads == [owner]
            assert client._deadline is None
            assert client._context is None
            assert world.browsers[0].closed
        assert world.urls == [URL]
        assert world.browsers[0].contexts[0].pages[0].closed
        assert world.started == world.stopped == 1


def test_successful_but_late_dom_result_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    world.page(URL, HEALTHY)
    now = [0.0]
    original = FakePage.content

    def late(self):
        now[0] += 60
        return original(self)

    monkeypatch.setattr(FakePage, "content", late)
    with (
        BrowserClient(
            BrowserSettings(data_root=tmp_path, delay_seconds=0, settle_ms=0, timeout_seconds=1),
            playwright_factory=world.factory,
            monotonic=lambda: now[0],
        ) as client,
        pytest.raises(httpx.TransportError, match="deadline exceeded"),
    ):
        client.get(URL)


def test_exhausted_challenge_grace_starts_no_more_dom_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    world.page(URL, CLOUDFLARE)
    now = [0.0]
    original = FakePage.content
    reads = []

    def content(self):
        reads.append(now[0])
        return original(self)

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(FakePage, "content", content)
    with (
        BrowserClient(
            BrowserSettings(data_root=tmp_path, delay_seconds=0, settle_ms=0, timeout_seconds=10),
            playwright_factory=world.factory,
            monotonic=lambda: now[0],
            sleep=sleep,
            challenge_grace_seconds=1,
        ) as client,
        pytest.raises(BotChallengeError),
    ):
        client.get(URL)
    assert reads == [0, 0]
    assert now[0] == 1


def test_browser_deadline_works_on_non_main_owner_thread(tmp_path: Path) -> None:
    results = []

    def worker():
        from mi.collectors.browser import _browser_call

        try:
            with sync_playwright() as playwright:
                page = FakePage(World())
                page._sync = playwright._sync
                page.content = lambda: page._sync(asyncio.sleep(0.8))
                start = time.monotonic()
                with pytest.raises(TimeoutError, match="deadline exceeded"):
                    _browser_call(page, "content", 0.05)
                results.append(time.monotonic() - start)
                assert page._sync == playwright._sync  # instance override restored
        except BaseException as exc:
            results.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(10)
    assert not thread.is_alive()
    assert len(results) == 1 and isinstance(results[0], float), results
    assert results[0] < 0.5


@pytest.mark.parametrize("method", ["text", "evaluate", "cookies", "send", "close"])
def test_other_unbounded_sync_rpcs_use_the_same_deadline(method: str) -> None:
    from types import SimpleNamespace

    from mi.collectors.browser import _browser_call

    with sync_playwright() as playwright:
        target = SimpleNamespace(_sync=playwright._sync)
        setattr(target, method, lambda: target._sync(asyncio.sleep(0.8)))
        start = time.monotonic()
        with pytest.raises(TimeoutError, match="deadline exceeded"):
            _browser_call(target, method, 0.05)
        assert time.monotonic() - start < 0.5
        assert target._sync == playwright._sync


def test_driver_handshake_watchdog_interrupts_a_blocked_local_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from mi.collectors.browser import BrowserUnavailableError, check_chromium_executable

    # Replace only the driver executable: no browser is launched. This process never sends
    # the initialization reply. The watchdog must terminate it and release the sync waiter.
    script = tmp_path / "stalled_driver.py"
    script.write_text("import time\ntime.sleep(10)\n")
    monkeypatch.setattr(
        "playwright._impl._transport.compute_driver_executable",
        lambda: (sys.executable, str(script)),
    )
    monkeypatch.setattr("mi.collectors.browser.DEFAULT_TIMEOUT_SECONDS", 0.1)
    start = time.monotonic()
    with pytest.raises(BrowserUnavailableError, match="playwright failed to start"):
        check_chromium_executable(tmp_path)
    assert time.monotonic() - start < 2
