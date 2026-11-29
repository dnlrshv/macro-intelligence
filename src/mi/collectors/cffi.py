"""``public_cffi``: a polite client that impersonates a browser's TLS/HTTP2 fingerprint.

Some CDNs (Akamai Bot Manager and similar) refuse plain httpx connections on the TLS fingerprint
alone. ``curl_cffi`` replays a real browser's handshake (``impersonate="chrome"``). The client
keeps :class:`mi.collectors.http.PoliteClient`'s contract: per-host delay, retries, conditional
GETs, and only ``httpx.HTTPError`` subclasses escape. A bot-challenge page served with a
success status is an error too, never a document.

Redirects are followed hop by hop here, not by curl, so that each hop is scoped on its own:

* configured request headers reach the source origin only (:mod:`mi.collectors.scope`);
* a ``tls_trust`` pin applies to HTTPS hops to its listed domains only. Those hops go through a
  second impersonating session whose CA file is the default public roots plus the pinned bundle
  (checked against its pins); every other hop uses the default roots. The CA file is created
  privately under ``<data_root>/tmp/tls/`` (curl_cffi cannot take an in-memory bundle) and
  deleted when the client closes. Both sessions share one cookie jar.
"""

from __future__ import annotations

import contextlib
import os
import random
import time
import uuid
from collections.abc import Callable, Mapping
from http.cookiejar import CookieJar
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import certifi
import httpx

from mi.collectors.challenge import BotChallengeError, detect_bot_challenge
from mi.collectors.destinations import resolve_public_addresses
from mi.collectors.http import (
    DEFAULT_DELAY_SECONDS,
    DEFAULT_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    RETRY_STATUS_CODES,
    HttpResponse,
    PoliteClient,
    Validators,
    deadline_spent,
    limit_to_deadline,
    pause_within_deadline,
)
from mi.collectors.redact import describe_error, redact_url
from mi.collectors.safepaths import UnsafePathError, open_dir_nofollow, private_dir
from mi.collectors.scope import HeaderScope, redirect_target
from mi.collectors.tls import TlsTrust, TlsTrustError, bundle_dir, verified_bundle

DEFAULT_IMPERSONATE = "chrome"
DEFAULT_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
}
MAX_REDIRECTS = 30  # curl_cffi's default
TLS_SCRATCH_DIRNAME = "tls"
_TEXT_TYPES = ("text/html", "application/xhtml+xml")


def _headers(raw: Any) -> httpx.Headers:
    items = raw.multi_items() if hasattr(raw, "multi_items") else list(dict(raw).items())
    return httpx.Headers(items)


class _PinnedCaFile:
    """The default public roots plus a pinned bundle, in a private file under the data root."""

    def __init__(self, trust: TlsTrust, data_root: Path) -> None:
        pem, _ = verified_bundle(trust, bundle_dir(data_root))  # exact pins, fail closed
        roots = Path(certifi.where()).read_text(encoding="utf-8")
        try:
            directory = private_dir(data_root, "tmp", TLS_SCRATCH_DIRNAME, mode=0o700)
        except UnsafePathError as exc:
            raise TlsTrustError(f"unsafe TLS scratch directory: {exc}") from exc
        name = f"cffi-{uuid.uuid4().hex}.pem"
        dir_fd = open_dir_nofollow(directory)
        try:
            fd = os.open(
                name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(roots.rstrip("\n") + "\n" + pem)
        finally:
            os.close(dir_fd)
        self.path = directory / name

    def remove(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self.path.unlink()


class CffiClient:
    def __init__(
        self,
        *,
        impersonate: str = DEFAULT_IMPERSONATE,
        user_agent: str | None = None,
        headers: Mapping[str, str] | None = None,
        header_origin: str | None = None,
        delay_seconds: float = DEFAULT_DELAY_SECONDS,
        jitter_seconds: float = 0.0,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        retries: int = DEFAULT_RETRIES,
        verify: bool = True,
        tls_trust: TlsTrust | None = None,
        data_root: Path | None = None,
        session_factory: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ) -> None:
        if headers and not header_origin:
            raise ValueError("request headers are sent to one origin only: pass header_origin")
        if tls_trust is not None and (not verify or data_root is None):
            raise ValueError("tls_trust needs verify=True and the data root holding its bundle")
        if session_factory is None:
            from curl_cffi.requests import Session

            session_factory = Session
        self._base_headers = dict(DEFAULT_HEADERS)
        if user_agent:
            self._base_headers["User-Agent"] = user_agent
        self._scope = HeaderScope(headers, header_origin)
        self.impersonate = impersonate
        self._secrets = self._scope.secrets
        self._trust = tls_trust
        jar = CookieJar()  # shared: a cookie must not depend on which trust a hop needed
        self._session = session_factory(
            impersonate=impersonate, verify=verify, cookies=jar, trust_env=False
        )
        self._pinned_session: Any = None
        self._ca_file: _PinnedCaFile | None = None
        if tls_trust is not None:
            assert data_root is not None
            try:
                self._ca_file = _PinnedCaFile(tls_trust, data_root)
                self._pinned_session = session_factory(
                    impersonate=impersonate,
                    verify=str(self._ca_file.path),
                    cookies=jar,
                    trust_env=False,
                )
            except BaseException:
                self.close()
                raise
        self._timeout = timeout_seconds
        self.delay_seconds = max(0.0, delay_seconds)
        self.jitter_seconds = max(0.0, jitter_seconds)
        self._host_delays: dict[str, float] = {}
        self._host_jitters: dict[str, float] = {}
        self._retries = retries
        self._sleep = sleep
        self._monotonic = monotonic
        self._rng = rng
        self._last_request: dict[str, float] = {}

    def close(self) -> None:
        try:
            self._session.close()
        finally:
            try:
                if self._pinned_session is not None:
                    self._pinned_session.close()
            finally:
                if self._ca_file is not None:
                    self._ca_file.remove()

    def __enter__(self) -> CffiClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def ensure_host_policy(
        self, host: str, delay_seconds: float, jitter_seconds: float = 0.0
    ) -> None:
        norm = host.strip().lower()
        if norm:
            self._host_delays[norm] = max(
                self._host_delays.get(norm, self.delay_seconds), delay_seconds
            )
            self._host_jitters[norm] = max(
                self._host_jitters.get(norm, self.jitter_seconds), jitter_seconds
            )

    def set_user_agent(self, user_agent: str | None) -> None:
        if user_agent:
            self._base_headers["User-Agent"] = user_agent
        else:
            # curl supplies the user agent for the selected browser fingerprint.
            self._base_headers.pop("User-Agent", None)

    def get(
        self,
        url: str,
        validators: Validators | None = None,
        *,
        discover: bool = False,
        validate_url: Callable[[str], None] | None = None,
    ) -> HttpResponse:
        """GET ``url`` with the impersonated fingerprint (``discover`` is ignored)."""
        from curl_cffi.requests.exceptions import RequestException

        headers = validators.request_headers() if validators else {}
        attempt = 0
        while True:
            try:
                response, final_url = self._follow(url, headers, validate_url=validate_url)
            except (RequestException, httpx.TransportError) as exc:
                if attempt >= self._retries or deadline_spent():
                    if isinstance(exc, httpx.TransportError):
                        raise
                    raise httpx.TransportError(describe_error(exc, self._secrets)) from None
                backoff = PoliteClient._backoff(attempt, None)
            else:
                status = response.status_code
                reply_headers = _headers(response.headers)
                if not (
                    status in RETRY_STATUS_CODES
                    and attempt < self._retries
                    and not deadline_spent()
                ):
                    break
                backoff = PoliteClient._backoff(attempt, reply_headers.get("retry-after"))
            # A backoff or Retry-After never outlives the caller's deadline (a visit's budget):
            # a wait it cuts short ends the fetch with a timeout instead of sleeping on.
            pause_within_deadline(backoff, self._sleep)
            attempt += 1
        # the final answer: not retryable, retries spent, or no time left to retry
        if status == 304:
            return HttpResponse(
                requested_url=url,
                final_url=final_url,
                status_code=304,
                headers=reply_headers,
                not_modified=True,
            )
        content: bytes = response.content
        self._reject_challenge(url, status, reply_headers, content)
        if status >= 400:
            request = httpx.Request("GET", url)
            raise httpx.HTTPStatusError(
                f"HTTP {status} for {redact_url(url)}",
                request=request,
                response=httpx.Response(status, headers=reply_headers, request=request),
            )
        return HttpResponse(
            requested_url=url,
            final_url=final_url,
            status_code=status,
            headers=reply_headers,
            content=content,
            encoding=response.encoding,
        )

    def _session_for(self, url: str) -> Any:
        """The pinned session for an HTTPS hop to a listed domain, the default one otherwise."""
        if self._pinned_session is not None and self._trust is not None:
            parts = urlparse(url)
            if parts.scheme.lower() == "https" and self._trust.covers_host(parts.hostname or ""):
                return self._pinned_session
        return self._session

    def _follow(
        self,
        url: str,
        validator_headers: Mapping[str, str],
        *,
        validate_url: Callable[[str], None] | None = None,
    ) -> tuple[Any, str]:
        """GET ``url`` and follow its redirects hop by hop; returns the last response and URL."""
        chain = self._scope.chain()
        hop = url
        for _ in range(MAX_REDIRECTS + 1):
            if validate_url is not None:
                validate_url(hop)
            self._wait_for_host(hop)
            session = self._session_for(hop)
            _pin_curl_destination(session, hop)
            response = session.get(
                hop,
                headers={**self._base_headers, **validator_headers, **chain.headers_for(hop)},
                # never outlive the visit budget the collector set around this fetch
                timeout=limit_to_deadline(self._timeout),
                allow_redirects=False,
            )
            location = _headers(response.headers).get("location")
            target = redirect_target(hop, response.status_code, location)
            if target is None:
                return response, hop
            hop = target
        raise httpx.TooManyRedirects(
            f"more than {MAX_REDIRECTS} redirects from {redact_url(url)}",
            request=httpx.Request("GET", url),
        )

    @staticmethod
    def _reject_challenge(url: str, status: int, headers: httpx.Headers, content: bytes) -> None:
        ctype = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ctype and ctype not in _TEXT_TYPES:
            return
        vendor = detect_bot_challenge(status, content.decode("utf-8", errors="replace"), headers)
        if vendor:
            raise BotChallengeError(vendor, url, status)

    def _wait_for_host(self, url: str) -> None:
        host = (urlparse(url).hostname or "").lower()
        delay = self._host_delays.get(host, self.delay_seconds)
        jitter = self._host_jitters.get(host, self.jitter_seconds)
        if (delay <= 0 and jitter <= 0) or not host:
            return
        previous = self._last_request.get(host)
        if previous is not None:
            sample = max(0.0, min(1.0, float(self._rng()))) if jitter > 0 else 0.0
            wait = delay + jitter * sample - (self._monotonic() - previous)
            if wait > 0:
                # host pacing, like a retry backoff, ends at the caller's deadline
                pause_within_deadline(wait, self._sleep)
        self._last_request[host] = self._monotonic()


def _pin_curl_destination(session: Any, url: str) -> None:
    """Pin curl's connection to the public address set checked for this redirect hop."""
    from curl_cffi import CurlOpt

    parts = urlparse(url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addresses = resolve_public_addresses(host, port)
    except ValueError as exc:
        raise httpx.ConnectError(str(exc), request=httpx.Request("GET", url)) from exc
    records = [
        f"{host}:{port}:[{address}]" if ":" in address else f"{host}:{port}:{address}"
        for address in addresses
    ]
    options = dict(getattr(session, "curl_options", None) or {})
    options[CurlOpt.RESOLVE] = records
    session.curl_options = options
