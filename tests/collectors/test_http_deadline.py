"""Real HTTPX/HTTPCore parsing with scripted sockets: no DNS, TCP or HTTP workers."""

import socket
import ssl
import threading
import time
from collections import deque
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import sync_playwright

from mi.collectors import http as http_mod
from mi.collectors.browser import BrowserClient, BrowserSettings
from mi.collectors.http import PoliteClient, ValidatedHTTPTransport, response_deadline
from mi.collectors.tls import DomainScopedTransport, TlsTrust

from .fake_playwright import FakeContext, FakePage, World
from .test_browser import HEALTHY

URL = "http://news.example.com/report.pdf"
OK = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nSet-Cookie: hop=synthetic\r\n\r\nok"


class ScriptedSocket:
    def __init__(self, now, reads=(), *, connect_delay=0, connect_error=False, write_delay=0):
        self.now = now
        self.reads = deque(reads)
        self.connect_delay = connect_delay
        self.connect_error = connect_error
        self.write_delay = write_delay
        self.timeout = None
        self.timeouts = []
        self.sent = []
        self.closed = False
        self.owners = []

    def settimeout(self, timeout):
        self.timeout = timeout
        self.timeouts.append(timeout)

    def advance(self, delay):
        self.owners.append(threading.get_ident())
        if self.timeout is not None and delay > self.timeout:
            self.now[0] += self.timeout
            raise TimeoutError("scripted socket timeout")
        self.now[0] += delay

    def connect(self, address):
        self.advance(self.connect_delay)
        if self.connect_error:
            raise OSError("scripted unreachable address")

    def setsockopt(self, *args):
        pass

    def recv(self, size):
        delay, data = self.reads.popleft()
        self.advance(delay)
        return data

    def send(self, data):
        self.advance(self.write_delay)
        count = 1 if self.write_delay else len(data)
        self.sent.append(bytes(data[:count]))
        return count

    def close(self):
        self.closed = True


def install_sockets(monkeypatch, now, sockets):
    pending = deque(sockets)
    monkeypatch.setattr(http_mod, "resolve_public_addresses", lambda *a: ("93.184.216.34",))
    monkeypatch.setattr(socket, "socket", lambda *a, **kw: pending.popleft())
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (host, port))],
    )
    monkeypatch.setattr("httpcore._backends.sync.is_socket_readable", lambda sock: False)


@pytest.mark.parametrize("mode", ["authenticated-document", "public-document", "pinned-html"])
@pytest.mark.parametrize("headers", ["informational", "fragmented"])
def test_headers_share_browser_deadline_on_owner_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog, mode: str, headers: str
) -> None:
    now = [0.0]
    chunks = (
        [b"HTTP/1.1 100 Continue\r\n\r\n"] * 35
        if headers == "informational"
        else [b"HTTP/1.1 200 OK\r\nX-Trickle: "] + [b"a"] * 35
    )
    final = OK if headers == "informational" else b"\r\nContent-Length: 2\r\n\r\nok"
    sock = ScriptedSocket(now, [(0.02, chunk) for chunk in chunks] + [(0, final)])
    world = World()
    world.page(URL, HEALTHY)
    owners = []
    original_cookies = FakeContext.cookies

    def cookies(self, *args, **kwargs):
        owners.append(threading.get_ident())
        return original_cookies(self, *args, **kwargs)

    monkeypatch.setattr(FakeContext, "cookies", cookies)
    with sync_playwright() as playwright:
        # Pinned HTTP runs synchronously inside the installed Playwright dispatcher.
        original_goto = FakePage.goto
        monkeypatch.setattr(FakePage, "_sync", lambda self, coro: playwright._sync(coro))

        async def navigate(page, *args, **kwargs):
            return original_goto(page, *args, **kwargs)

        monkeypatch.setattr(
            FakePage, "goto", lambda self, *a, **kw: self._sync(navigate(self, *a, **kw))
        )
        monkeypatch.setattr(BrowserClient, "_pinned", lambda self, url: True)
        install_sockets(monkeypatch, now, [sock])
        documents = PoliteClient(delay_seconds=0, retries=3) if mode == "public-document" else None
        url = URL.replace("report.pdf", "article") if mode == "pinned-html" else URL
        world.page(url, HEALTHY)
        with BrowserClient(
            BrowserSettings(
                data_root=tmp_path,
                timeout_seconds=0.1,
                delay_seconds=0,
                settle_ms=0,
                user_agent="offline-test",
                source_url=url,
                headers={"X-Source": "synthetic"} if mode == "pinned-html" else {},
            ),
            documents=documents,
            playwright_factory=world.factory,
            monotonic=lambda: now[0],
        ) as client:
            with pytest.raises(httpx.TransportError) as error:
                client.get(url)
            assert "deadline exceeded" in str(error.value) + caplog.text
            assert now[0] <= 0.100001
            assert sock.closed and sock.reads
            assert not world.added_cookies and not client._hop_client.cookies
    assert set(sock.owners + owners) == {threading.get_ident()}


@pytest.mark.parametrize("next_step", ["body", "redirect"])
def test_header_time_leaves_only_remainder_for_body_or_redirect(monkeypatch, next_step):
    now = [0.0]
    if next_step == "body":
        reads = [(0.07, OK[:-2]), (0.06, b"ok")]
    else:
        reads = [
            (0.07, b"HTTP/1.1 302 Found\r\nLocation: /next.pdf\r\nContent-Length: 0\r\n\r\n"),
            (0.02, b"HTTP/1.1 100 Continue\r\n\r\n"),
            (0.02, b"HTTP/1.1 100 Continue\r\n\r\n"),
            (0.02, OK),
        ]
    sock = ScriptedSocket(now, reads)
    install_sockets(monkeypatch, now, [sock])
    with (
        PoliteClient(delay_seconds=0, retries=3) as client,
        response_deadline(0.1, lambda: now[0]),
        pytest.raises(httpx.ReadTimeout),
    ):
        client.get(URL)
    assert now[0] == pytest.approx(0.1)
    assert sock.timeouts[-1] == pytest.approx(0.03 if next_step == "body" else 0.01)
    assert sock.closed
    assert len(b"".join(sock.sent).split(b"GET ")) - 1 == (2 if next_step == "redirect" else 1)


def test_pooled_stream_refreshes_request_deadline(monkeypatch):
    now = [0.0]
    sock = ScriptedSocket(
        now,
        [(0.02, OK), (0.15, OK)] + [(0.003, b"HTTP/1.1 100 Continue\r\n\r\n")] * 5 + [(0, OK)],
    )
    install_sockets(monkeypatch, now, [sock])
    with PoliteClient(delay_seconds=0, retries=0) as client:
        with response_deadline(0.1, lambda: now[0]):
            assert client.get(URL).content == b"ok"
        now[0] = 1.0  # the first deadline is long expired
        with response_deadline(1.3, lambda: now[0]):
            assert client.get(URL).content == b"ok"
        # A shorter third deadline must replace the second one too.
        with response_deadline(1.155, lambda: now[0]), pytest.raises(httpx.ReadTimeout):
            client.get(URL)
    assert now[0] == pytest.approx(1.155)
    assert sock.closed


def test_partial_request_writes_cannot_restart_budget(monkeypatch):
    now = [0.0]
    sock = ScriptedSocket(now, [(0, OK)], write_delay=0.03)
    install_sockets(monkeypatch, now, [sock])
    with (
        PoliteClient(delay_seconds=0, retries=3) as client,
        response_deadline(0.1, lambda: now[0]),
        pytest.raises(httpx.ReadTimeout),
    ):
        client.get(URL)
    assert now[0] == pytest.approx(0.1)
    assert len(sock.sent) == 3 and sock.reads
    assert sock.closed


def test_candidate_addresses_cannot_restart_connect_budget(monkeypatch):
    now = [0.0]
    first = ScriptedSocket(now, connect_delay=0.06, connect_error=True)
    second = ScriptedSocket(now, [(0, OK)], connect_delay=0.06)
    install_sockets(monkeypatch, now, [first, second])
    monkeypatch.setattr(
        http_mod, "resolve_public_addresses", lambda *a: ("93.184.216.34", "93.184.216.35")
    )
    with (
        PoliteClient(delay_seconds=0, retries=3) as client,
        response_deadline(0.1, lambda: now[0]),
        pytest.raises(httpx.ReadTimeout),
    ):
        client.get(URL)
    assert now[0] == pytest.approx(0.1)
    assert second.timeouts[0] == pytest.approx(0.04)
    assert first.closed and second.closed and not second.sent


@pytest.mark.parametrize("route", ["ordinary", "scoped", "default"])
def test_tls_handshake_and_headers_share_budget_and_original_hostname(monkeypatch, route):
    now = [0.0]
    sock = ScriptedSocket(now, [(0.06, OK)])
    install_sockets(monkeypatch, now, [sock])
    handshakes = []

    def wrap(context, raw, *, server_hostname):
        handshakes.append((context.check_hostname, context.verify_mode, server_hostname))
        raw.advance(0.07)
        return raw

    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", wrap)
    transport = None
    if route != "ordinary":
        trust = TlsTrust(
            ca_bundle="synthetic",
            domains=("news.example.com" if route == "scoped" else "other.example.com",),
            fingerprints_sha256=("00" * 32,),
            provenance="offline transport routing test",
        )
        transport = DomainScopedTransport(
            trust, scoped=ValidatedHTTPTransport(), default=ValidatedHTTPTransport()
        )
    with (
        PoliteClient(delay_seconds=0, retries=0, transport=transport) as client,
        response_deadline(0.1, lambda: now[0]),
        pytest.raises(httpx.ReadTimeout),
    ):
        client.get(URL.replace("http:", "https:"))
    assert now[0] == pytest.approx(0.1)
    assert handshakes == [(True, ssl.CERT_REQUIRED, "news.example.com")]
    assert sock.closed


def test_transport_retry_sleep_uses_remaining_budget(monkeypatch):
    now = [0.0]
    sockets = [ScriptedSocket(now, connect_delay=0.04, connect_error=True) for _ in range(4)]
    install_sockets(monkeypatch, now, sockets)

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(http_mod.time, "sleep", sleep)
    with (
        PoliteClient(delay_seconds=0, retries=0, transport=ValidatedHTTPTransport(retries=3)) as c,
        response_deadline(0.1, lambda: now[0]),
        pytest.raises(httpx.ReadTimeout),
    ):
        c.get(URL)
    assert now[0] == pytest.approx(0.1)
    assert all(sock.closed for sock in sockets[:2])
    assert all(not sock.timeouts for sock in sockets[2:])


def test_resolution_returning_after_deadline_never_opens_or_sends(monkeypatch):
    now = [0.0]
    sock = ScriptedSocket(now, [(0, OK)])
    install_sockets(monkeypatch, now, [sock])

    def resolve(*args):
        now[0] = 0.2
        return ("93.184.216.34",)

    monkeypatch.setattr(http_mod, "resolve_public_addresses", resolve)
    with (
        PoliteClient(delay_seconds=0, retries=3) as client,
        response_deadline(0.1, lambda: now[0]),
        pytest.raises(httpx.ReadTimeout),
    ):
        client.get(URL)
    # DNS itself cannot be interrupted, but its late result must never reach the wire.
    assert now[0] == 0.2
    assert not sock.sent and not sock.timeouts


def test_unix_connection_and_headers_share_budget(monkeypatch):
    now = [0.0]
    sock = ScriptedSocket(now, [(0.06, OK)], connect_delay=0.07)
    install_sockets(monkeypatch, now, [sock])
    with (
        PoliteClient(
            delay_seconds=0, retries=0, transport=ValidatedHTTPTransport(uds="/offline.sock")
        ) as client,
        response_deadline(0.1, lambda: now[0]),
        pytest.raises(httpx.ReadTimeout),
    ):
        client.get(URL)
    assert now[0] == pytest.approx(0.1)
    assert sock.closed


@pytest.mark.parametrize("uds", [None, "/offline.sock"])
def test_socket_creation_failures_keep_transport_error_contract(monkeypatch, uds):
    monkeypatch.setattr(http_mod, "resolve_public_addresses", lambda *a: ("93.184.216.34",))

    def unavailable(*args):
        raise OSError("scripted socket allocation failure")

    monkeypatch.setattr(socket, "socket", unavailable)
    with (
        PoliteClient(
            delay_seconds=0, retries=0, transport=ValidatedHTTPTransport(uds=uds)
        ) as client,
        pytest.raises(httpx.ConnectError, match="socket allocation failure"),
    ):
        client.get(URL)


@pytest.mark.parametrize("headers", ["informational", "fragmented"])
def test_socketpair_header_reads_are_interrupted_without_http_workers(monkeypatch, headers):
    reader, writer = socket.socketpair()
    stop = threading.Event()

    class ConnectedSocket:
        def __getattr__(self, name):
            return getattr(reader, name)

        def connect(self, address):
            pass

        def setsockopt(self, *args):
            pass

    def peer():
        try:
            if headers == "fragmented":
                writer.sendall(b"HTTP/1.1 200 OK\r\nX-Trickle: ")
            chunk = b"HTTP/1.1 100 Continue\r\n\r\n" if headers == "informational" else b"a"
            for _ in range(35):
                if stop.wait(0.02):
                    return
                writer.sendall(chunk)
            writer.sendall(OK if headers == "informational" else b"\r\nContent-Length: 0\r\n\r\n")
        except OSError:
            pass  # the client closed its failed exchange

    # This fixture peer is always joined; the HTTP exchange stays on the calling thread.
    sender = threading.Thread(target=peer)
    monkeypatch.setattr(http_mod, "resolve_public_addresses", lambda *a: ("93.184.216.34",))
    monkeypatch.setattr(socket, "socket", lambda *a, **kw: ConnectedSocket())
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (host, port))],
    )
    sender.start()
    try:
        with PoliteClient(delay_seconds=0, retries=3) as client:
            start = time.monotonic()
            with response_deadline(start + 0.1, time.monotonic), pytest.raises(httpx.ReadTimeout):
                client.get(URL)
            assert time.monotonic() - start < 0.25
            assert reader.fileno() == -1
    finally:
        stop.set()
        reader.close()
        writer.close()
        sender.join()
    assert not sender.is_alive()
