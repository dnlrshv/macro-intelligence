"""Polite HTTP client: per-host delay, retries, conditional GETs.

A conditional GET sends ``If-None-Match`` / ``If-Modified-Since`` from the validators the last
visit stored; a ``304`` comes back as ``HttpResponse(not_modified=True)`` with no body.

Redirects are followed hop by hop so that configured request headers are scoped per hop
(:mod:`mi.collectors.scope`): they reach the source origin only and never follow a redirect off
it.
"""

from __future__ import annotations

import contextlib
import ipaddress
import logging
import random
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Protocol
from urllib.parse import urlparse

import httpcore
import httpx
from httpcore._backends.sync import SyncStream
from httpcore._exceptions import map_exceptions

from mi.collectors.challenge import BotChallengeError, detect_bot_challenge
from mi.collectors.destinations import resolve_public_addresses
from mi.collectors.links import is_document_url
from mi.collectors.scope import HeaderScope, redirect_target

log = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "market-intelligence-collector/1.0"
DEFAULT_DELAY_SECONDS = 1.0
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_RETRIES = 3
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
ARCHIVE_ITEM_UNAVAILABLE_STATUSES = frozenset({400, 404, 410, 451})
MAX_RETRY_AFTER_SECONDS = 120.0
MAX_REDIRECTS = 20  # httpx's default


class SourceFetchStopped(RuntimeError):
    """A historical fetch must stop the source and record the reason."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


_RESPONSE_DEADLINE: ContextVar[tuple[float, Callable[[], float]] | None] = ContextVar(
    "http_response_deadline", default=None
)


@contextlib.contextmanager
def response_deadline(deadline: float, monotonic: Callable[[], float]) -> Iterator[None]:
    """Share a browser fetch's absolute budget with its delegated HTTP document client."""
    token = _RESPONSE_DEADLINE.set((deadline, monotonic))
    try:
        yield
    finally:
        _RESPONSE_DEADLINE.reset(token)


# Less than this left of a deadline counts as none: curl_cffi gives libcurl whole milliseconds
# (``int(seconds * 1000)``), and libcurl reads a 0 ms timeout as no timeout at all.
MIN_REMAINING_SECONDS = 0.001


def deadline_passed(deadline: float, monotonic: Callable[[], float]) -> bool:
    """True once less than ``MIN_REMAINING_SECONDS`` is left before ``deadline``."""
    return deadline - monotonic() < MIN_REMAINING_SECONDS


def deadline_spent() -> bool:
    """True when the caller's :func:`response_deadline` has passed (no retry may start)."""
    inherited = _RESPONSE_DEADLINE.get()
    return inherited is not None and deadline_passed(*inherited)


def deadline_left() -> float | None:
    """Seconds left of the caller's :func:`response_deadline` (``None``: there is none), for a
    wait that takes a maximum rather than a timeout (e.g. a browser slot wait). Unlike
    :func:`limit_to_deadline` it never raises: a spent deadline leaves ``0.0``."""
    inherited = _RESPONSE_DEADLINE.get()
    if inherited is None:
        return None
    deadline, monotonic = inherited
    return max(0.0, deadline - monotonic())


def limit_to_deadline(timeout: float) -> float:
    """``timeout`` capped to what is left of the caller's :func:`response_deadline` (a visit's
    remaining budget), so a fetch that does not go through :func:`send_with_deadline` still
    cannot outlive it. ``httpx.TimeoutException`` when nothing is left, or so little that a
    client would round it to no timeout at all (``MIN_REMAINING_SECONDS``)."""
    inherited = _RESPONSE_DEADLINE.get()
    if inherited is None:
        return timeout
    deadline, monotonic = inherited
    remaining = deadline - monotonic()
    if remaining < MIN_REMAINING_SECONDS:
        raise httpx.TimeoutException("HTTP response deadline exceeded")
    return min(timeout, remaining)


def pause_within_deadline(seconds: float, sleep: Callable[[float], None]) -> None:
    """Sleep ``seconds`` (a retry backoff, ``Retry-After``, per-host pacing, a relaunch delay),
    never past the caller's :func:`response_deadline`. A wait the deadline cuts short sleeps
    only the remainder and ends the fetch with ``httpx.ReadTimeout``: nothing can start after
    it, so the caller sees its deadline reached rather than an overrun."""
    inherited = _RESPONSE_DEADLINE.get()
    if inherited is None:
        if seconds > 0:
            sleep(seconds)
        return
    deadline, monotonic = inherited
    remaining = deadline - monotonic()
    if seconds < remaining:
        if seconds > 0:
            sleep(seconds)
        return
    if remaining > 0:
        sleep(remaining)
    raise httpx.ReadTimeout("HTTP response deadline exceeded")


def send_with_deadline(
    client: httpx.Client,
    request: httpx.Request,
    *,
    deadline: float | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> httpx.Response:
    """Send and read under one budget, even on a synchronous route callback.

    Production streams consult this context before each network operation, including
    final-header acquisition. Custom transports still get chunk/post-decode checks and,
    when they expose a socket, a body-read watchdog (joined before returning).
    Synchronous DNS and CPU work can only be checked after they return.
    """
    if deadline is None:
        inherited = _RESPONSE_DEADLINE.get()
        if inherited is None:
            return client.send(request)
        deadline, monotonic = inherited

    def check() -> float:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise httpx.ReadTimeout("HTTP response deadline exceeded", request=request)
        return remaining

    remaining = check()
    request.extensions["timeout"] = {
        key: min(value, remaining) if value is not None else remaining
        for key, value in request.extensions.get("timeout", {}).items()
    }
    response = None
    timer = None

    def stop_timer() -> None:
        if timer is not None:
            timer.cancel()
            timer.join()

    token = _RESPONSE_DEADLINE.set((deadline, monotonic))
    try:
        response = client.send(request, stream=True)
        remaining = check()
        network_stream = response.extensions.get("network_stream")
        sock = network_stream.get_extra_info("socket") if network_stream is not None else None
        if sock is not None and not isinstance(network_stream, _DeadlineStream):

            def interrupt() -> None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)

            timer = threading.Timer(remaining, interrupt)
            timer.daemon = True
            timer.start()
        stream = response.stream

        class DeadlineStream(httpx.SyncByteStream):
            def __iter__(self) -> Iterator[bytes]:
                check()
                for chunk in stream:
                    check()
                    yield chunk
                check()

            def close(self) -> None:
                # HTTPX closes a fully read stream before read() returns. Stop the timer
                # before releasing the connection, so it cannot hit a subsequent request.
                stop_timer()
                stream.close()

        response.stream = DeadlineStream()
        response.read()
        check()  # includes decoding and pre-buffered responses
        return response
    except Exception:
        check()  # normalize expired connect/write/read operations and socket shutdowns
        raise
    finally:
        stop_timer()
        try:
            if response is not None:
                response.close()
        finally:
            _RESPONSE_DEADLINE.reset(token)


def _network_timeout(timeout: float | None, error: type[httpcore.TimeoutException]) -> float | None:
    """Read the *current request's* budget, never a pooled socket's creation budget."""
    inherited = _RESPONSE_DEADLINE.get()
    if inherited is None:
        return timeout
    deadline, monotonic = inherited
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise error("HTTP response deadline exceeded")
    return remaining if timeout is None else min(timeout, remaining)


class _DeadlineStream(SyncStream):
    """Direct TCP/Unix stream; HTTP proxy/TLS-in-TLS connections are not used here.

    Reuse HTTPCore's socket metadata/read error mapping. Override its partial-send loop
    so each send gets a freshly computed remainder, and preserve this stream after TLS.
    """

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return super().read(max_bytes, _network_timeout(timeout, httpcore.ReadTimeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        with map_exceptions({socket.timeout: httpcore.WriteTimeout, OSError: httpcore.WriteError}):
            while buffer:
                self._sock.settimeout(_network_timeout(timeout, httpcore.WriteTimeout))
                count = self._sock.send(buffer)
                if count == 0:
                    raise httpcore.WriteError("socket closed during request write")
                buffer = buffer[count:]

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.NetworkStream:
        with map_exceptions(
            {socket.timeout: httpcore.ConnectTimeout, OSError: httpcore.ConnectError}
        ):
            try:
                self._sock.settimeout(_network_timeout(timeout, httpcore.ConnectTimeout))
                sock = ssl_context.wrap_socket(self._sock, server_hostname=server_hostname)
                stream = _DeadlineStream(sock)
                # A late handshake must close the upgraded socket, which now owns the fd.
                try:
                    _network_timeout(None, httpcore.ConnectTimeout)
                except BaseException:
                    stream.close()
                    raise
                return stream
            except BaseException:
                self.close()
                raise


class _PublicSyncBackend(httpcore.SyncBackend):
    """Pin public IPs and recompute the budget between candidate connection addresses."""

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: object = None,
    ) -> httpcore.NetworkStream:
        _network_timeout(timeout, httpcore.ConnectTimeout)
        try:
            addresses = resolve_public_addresses(host, port)
        except (ValueError, httpx.ConnectError) as exc:
            raise httpcore.ConnectError(str(exc)) from exc
        last_error: Exception | None = None
        for address in addresses:
            remaining = _network_timeout(timeout, httpcore.ConnectTimeout)
            family = (
                socket.AF_INET6 if ipaddress.ip_address(address).version == 6 else socket.AF_INET
            )
            with map_exceptions({OSError: httpcore.ConnectError}):
                sock = socket.socket(family, socket.SOCK_STREAM)
            try:
                with map_exceptions(
                    {socket.timeout: httpcore.ConnectTimeout, OSError: httpcore.ConnectError}
                ):
                    for option in socket_options or ():
                        sock.setsockopt(*option)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    if local_address is not None:
                        sock.bind((local_address, 0))
                    # Numeric addresses avoid socket.create_connection's hidden address loop.
                    sock.settimeout(_network_timeout(remaining, httpcore.ConnectTimeout))
                    sock.connect((address, port))
                    _network_timeout(None, httpcore.ConnectTimeout)
                return _DeadlineStream(sock)
            except BaseException as exc:
                sock.close()
                if not isinstance(exc, (httpcore.ConnectError, httpcore.ConnectTimeout)):
                    raise
                last_error = exc
        assert last_error is not None
        raise last_error

    def connect_unix_socket(
        self, path: str, timeout: float | None = None, socket_options: object = None
    ) -> httpcore.NetworkStream:
        _network_timeout(timeout, httpcore.ConnectTimeout)
        with map_exceptions({OSError: httpcore.ConnectError}):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with map_exceptions(
                {socket.timeout: httpcore.ConnectTimeout, OSError: httpcore.ConnectError}
            ):
                for option in socket_options or ():
                    sock.setsockopt(*option)
                sock.settimeout(_network_timeout(timeout, httpcore.ConnectTimeout))
                sock.connect(path)
                _network_timeout(None, httpcore.ConnectTimeout)
            return _DeadlineStream(sock)
        except BaseException:
            sock.close()
            raise

    def sleep(self, seconds: float) -> None:
        time.sleep(_network_timeout(seconds, httpcore.ConnectTimeout))
        _network_timeout(None, httpcore.ConnectTimeout)


class ValidatedHTTPTransport(httpx.HTTPTransport):
    """HTTP transport that validates and pins the address used for each new connection."""

    def __init__(
        self,
        *,
        verify: ssl.SSLContext | str | bool = True,
        limits: httpx.Limits | None = None,
        http1: bool = True,
        http2: bool = False,
        retries: int = 0,
        local_address: str | None = None,
        uds: str | None = None,
        socket_options: object = None,
    ) -> None:
        limits = limits or httpx.Limits()
        super().__init__(
            verify=verify,
            trust_env=False,
            limits=limits,
            http1=http1,
            http2=http2,
            retries=retries,
            local_address=local_address,
            uds=uds,
            socket_options=socket_options,
        )
        original_pool = self._pool
        self._pool = httpcore.ConnectionPool(
            ssl_context=original_pool._ssl_context,
            max_connections=limits.max_connections,
            max_keepalive_connections=limits.max_keepalive_connections,
            keepalive_expiry=limits.keepalive_expiry,
            http1=http1,
            http2=http2,
            retries=retries,
            local_address=local_address,
            uds=uds,
            socket_options=socket_options,
            network_backend=_PublicSyncBackend(),
        )
        original_pool.close()


@dataclass(frozen=True)
class Validators:
    """What a server told us about a representation, for the next conditional GET."""

    etag: str | None = None
    last_modified: str | None = None

    def __bool__(self) -> bool:
        return bool(self.etag or self.last_modified)

    def request_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.etag:
            headers["If-None-Match"] = self.etag
        if self.last_modified:
            headers["If-Modified-Since"] = self.last_modified
        return headers


@dataclass(frozen=True)
class HttpResponse:
    requested_url: str
    final_url: str
    status_code: int
    headers: Mapping[str, str] = field(default_factory=dict)
    content: bytes = b""
    encoding: str | None = None
    not_modified: bool = False
    # JSON/XHR response bodies a browser captured while rendering (``extract.discover_xhr``);
    # mined for links like the page itself.
    extra_link_bodies: tuple[str, ...] = ()

    @property
    def content_type(self) -> str:
        return self.headers.get("content-type", "").split(";", 1)[0].strip().lower()

    @property
    def text(self) -> str:
        return self.content.decode(self.encoding or "utf-8", errors="replace")

    @property
    def validators(self) -> Validators:
        return Validators(self.headers.get("etag"), self.headers.get("last-modified"))


class Fetcher(Protocol):
    """What the collector needs from a client: PoliteClient, CffiClient and BrowserClient.

    ``get`` raises ``httpx.HTTPError`` for transport failures, 4xx/5xx and bot challenges.
    ``discover`` marks the catalog page, where a browser also captures XHR bodies.
    """

    def get(
        self,
        url: str,
        validators: Validators | None = None,
        *,
        discover: bool = False,
        validate_url: Callable[[str], None] | None = None,
    ) -> HttpResponse: ...

    def close(self) -> None: ...


class PoliteClient:
    """Sync httpx wrapper that spaces consecutive requests to one host by ``delay_seconds``."""

    def __init__(
        self,
        *,
        user_agent: str | None = None,
        headers: Mapping[str, str] | None = None,
        delay_seconds: float = DEFAULT_DELAY_SECONDS,
        jitter_seconds: float = 0.0,
        host_delays: Mapping[str, float] | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        retries: int = DEFAULT_RETRIES,
        verify: bool = True,
        transport: httpx.BaseTransport | None = None,
        header_origin: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
        on_request: Callable[[str], None] | None = None,
        on_response: Callable[[httpx.Response], None] | None = None,
    ) -> None:
        if headers and not header_origin:
            raise ValueError("request headers are sent to one origin only: pass header_origin")
        # ``headers`` go only to ``header_origin`` (the source URL's origin), hop by hop
        self._scope = HeaderScope(headers, header_origin)
        safe_transport = (
            transport if transport is not None else ValidatedHTTPTransport(verify=verify)
        )
        self._client = httpx.Client(
            follow_redirects=False,  # followed in get(), so each hop is scoped
            headers={"User-Agent": user_agent or DEFAULT_USER_AGENT},
            timeout=httpx.Timeout(timeout_seconds),
            transport=safe_transport,
            # Proxies resolve destinations outside this process, bypassing URL validation.
            trust_env=False,
            verify=verify,
        )
        self.delay_seconds = max(0.0, delay_seconds)
        self.jitter_seconds = max(0.0, jitter_seconds)
        self._host_delays = {
            host.lower(): max(self.delay_seconds, delay)
            for host, delay in (host_delays or {}).items()
        }
        self._host_jitters: dict[str, float] = {}
        self._retries = retries
        self._sleep = sleep
        self._monotonic = monotonic
        self._rng = rng
        self._last_request: dict[str, float] = {}
        self._on_request = on_request
        self._on_response = on_response

    def ensure_host_policy(
        self, host: str, delay_seconds: float, jitter_seconds: float = 0.0
    ) -> None:
        """Ensure requests to ``host`` respect at least ``delay_seconds`` + ``jitter_seconds``."""
        norm = host.strip().lower()
        if not norm:
            return
        if delay_seconds > 0:
            self._host_delays[norm] = max(
                self._host_delays.get(norm, self.delay_seconds), delay_seconds
            )
        if jitter_seconds > 0:
            self._host_jitters[norm] = max(
                self._host_jitters.get(norm, self.jitter_seconds), jitter_seconds
            )

    def set_user_agent(self, user_agent: str | None) -> None:
        """Set the user agent for the next request on a sequentially shared client."""
        self._client.headers["User-Agent"] = user_agent or DEFAULT_USER_AGENT

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> PoliteClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def get(
        self,
        url: str,
        validators: Validators | None = None,
        *,
        discover: bool = False,
        validate_url: Callable[[str], None] | None = None,
    ) -> HttpResponse:
        """GET ``url`` (conditionally when ``validators`` is given). ``discover`` is ignored.

        Raises ``httpx.HTTPError`` for transport failures and 4xx/5xx after retries.
        """
        headers = validators.request_headers() if validators else {}
        attempt = 0
        while True:
            try:
                response = self._follow(url, headers, validate_url=validate_url)
            except httpx.TransportError:
                inherited = _RESPONSE_DEADLINE.get()
                if inherited is not None and inherited[1]() >= inherited[0]:
                    raise  # retry backoff must not extend a browser document's deadline
                if attempt >= self._retries:
                    raise
                self._pause(self._backoff(attempt, None))
                attempt += 1
                continue
            if response.status_code in RETRY_STATUS_CODES and attempt < self._retries:
                self._pause(self._backoff(attempt, response.headers.get("retry-after")))
                attempt += 1
                continue
            if response.status_code == 304:
                return HttpResponse(
                    requested_url=url,
                    final_url=str(response.url),
                    status_code=304,
                    headers=response.headers,
                    not_modified=True,
                )
            response.raise_for_status()
            return HttpResponse(
                requested_url=url,
                final_url=str(response.url),
                status_code=response.status_code,
                headers=response.headers,
                content=response.content,
                encoding=response.encoding,
            )

    def _follow(
        self,
        url: str,
        headers: Mapping[str, str],
        *,
        validate_url: Callable[[str], None] | None = None,
    ) -> httpx.Response:
        """GET ``url`` and follow its redirects; the configured headers are chosen per hop."""
        chain = self._scope.chain()
        hop = url
        for _ in range(MAX_REDIRECTS + 1):
            if validate_url is not None:
                validate_url(hop)
            self._wait_for_host(hop)
            request = self._client.build_request(
                "GET", hop, headers={**headers, **chain.headers_for(hop)}
            )
            if self._on_request is not None:
                self._on_request(hop)
            try:
                response = send_with_deadline(self._client, request)
            finally:
                # Preparation/observer overhead varies under load. Start the next delay
                # at completion, so it cannot shorten the interval between wire attempts.
                self._last_request[(urlparse(hop).hostname or "").lower()] = self._monotonic()
            if self._on_response is not None:
                try:
                    self._on_response(response)
                except BaseException:
                    response.close()
                    raise
            binary = is_document_url(hop, response.headers.get("content-type"))
            vendor = detect_bot_challenge(
                response.status_code, "" if binary else response.text, response.headers
            )
            if vendor:
                response.close()
                raise BotChallengeError(vendor, hop, response.status_code)
            target = redirect_target(hop, response.status_code, response.headers.get("location"))
            if target is None:
                return response
            response.close()
            hop = target
        raise httpx.TooManyRedirects(f"more than {MAX_REDIRECTS} redirects", request=request)

    def _wait_for_host(self, url: str) -> None:
        host = (urlparse(url).hostname or "").lower()
        delay = self._host_delays.get(host, self.delay_seconds)
        jitter = self._host_jitters.get(host, self.jitter_seconds)
        if (delay <= 0 and jitter <= 0) or not host:
            return
        previous = self._last_request.get(host)
        if previous is not None:
            sample = max(0.0, min(1.0, float(self._rng()))) if jitter > 0 else 0.0
            target = delay + (jitter * sample)
            wait = target - (self._monotonic() - previous)
            if wait > 0:
                self._pause(wait)
        self._last_request[host] = self._monotonic()

    def _pause(self, seconds: float) -> None:
        pause_within_deadline(seconds, self._sleep)

    @staticmethod
    def _backoff(attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), MAX_RETRY_AFTER_SECONDS)
            except ValueError:
                try:
                    when = parsedate_to_datetime(retry_after)
                    return min(max(when.timestamp() - time.time(), 0.0), MAX_RETRY_AFTER_SECONDS)
                except (TypeError, ValueError):
                    pass
        return 0.25 * (attempt + 1)
