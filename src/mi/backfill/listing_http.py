"""Paced HTTP shared by historical listing and configured sitemap jobs."""

from __future__ import annotations

import re
import ssl
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from pathlib import Path
from typing import Any

import httpx

from mi.backfill.enumerators import ISS_HOST, ItemUnavailable
from mi.collectors.challenge import BotChallengeError
from mi.collectors.http import (
    HttpResponse,
    PoliteClient,
    SourceFetchStopped,
    ValidatedHTTPTransport,
    Validators,
    pause_within_deadline,
)
from mi.collectors.redact import redact_url
from mi.collectors.scope import REDIRECT_STATUSES
from mi.collectors.sources import SourceRef
from mi.collectors.tls import TlsTrust, build_ssl_context, bundle_dir
from mi.ops.window import WindowExpired, remaining_seconds

DEFAULT_HOST_INTERVAL = 3.0
_HOST_JITTER_MAX = 1.0
_CHECKPOINT_RESERVE = 30.0
_MAX_RETRY_AFTER = 15 * 60
_CAPTCHA_SUCCESS_MAX_BYTES = 20_000
_CAPTCHA = re.compile(
    r"""(?i)(?:<js-challenge-loader\b|"""
    r"""\bid\s*=\s*["']id_captcha_frame_div["']|"""
    r"""<form\b[^>]*\saction\s*=\s*["']?(?:https?://[^/\s"'<>]+)?/captcha(?=[/?#\s"'>]|$))"""
)


def host_interval(config: dict[str, Any]) -> float:
    interval = float(config.get("host_min_interval_seconds", DEFAULT_HOST_INTERVAL))
    if not isfinite(interval) or interval < 0:
        raise ValueError("backfill.host_min_interval_seconds must be finite and nonnegative")
    return interval


def _retry_after(value: str | None) -> float:
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                when = parsedate_to_datetime(value)
                return max(
                    0.0,
                    (
                        (when if when.tzinfo else when.replace(tzinfo=UTC)) - datetime.now(UTC)
                    ).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                pass
    return 0.0


def _tls_verify_failed(error: BaseException) -> bool:
    pending = [error]
    seen: set[int] = set()
    while pending:
        exc = pending.pop()
        if id(exc) in seen:
            continue
        seen.add(id(exc))
        if isinstance(exc, ssl.SSLCertVerificationError):
            return True
        pending.extend(cause for cause in (exc.__cause__, exc.__context__) if cause is not None)
    return False


class _ListingTransport(httpx.BaseTransport):
    def __init__(self, data_root: Path) -> None:
        self.root = bundle_dir(data_root)
        self.default = ValidatedHTTPTransport()
        self.pinned: dict[TlsTrust, ValidatedHTTPTransport] = {}
        self.trust: TlsTrust | None = None

    def configure(self, trust: TlsTrust | None) -> None:
        if trust is not None and trust not in self.pinned:
            self.pinned[trust] = ValidatedHTTPTransport(verify=build_ssl_context(trust, self.root))
        self.trust = trust

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if (
            self.trust
            and request.url.scheme == "https"
            and self.trust.covers_host(request.url.host)
        ):
            return self.pinned[self.trust].handle_request(request)
        return self.default.handle_request(request)

    def close(self) -> None:
        for transport in self.pinned.values():
            transport.close()
        self.default.close()


class ListingHttp:
    """A sequentially shared client. Retries are owned by the walk, including 429 waits."""

    def __init__(self, data_root: Path, *, sleep: Callable[[float], None] = time.sleep) -> None:
        self.transport = _ListingTransport(data_root)
        self.client = PoliteClient(
            delay_seconds=0.0,
            jitter_seconds=_HOST_JITTER_MAX,
            retries=0,
            transport=self.transport,
            on_response=self._check_captcha,
        )
        self._sleep = sleep
        self._progress: Callable[[], None] = lambda: None
        self._interval = DEFAULT_HOST_INTERVAL
        self._fatal_404 = False
        self._iss = False
        self.requests = 0

    def configure(self, source: SourceRef, progress: Callable[[], None]) -> None:
        backfill = source.config.get("backfill")
        config = backfill if isinstance(backfill, dict) else {}
        self._interval = host_interval(config)
        self._fatal_404 = config.get("enumerator") == "interfax_day"
        self._iss = config.get("enumerator") == "iss_sitenews"
        if self._iss and not (source.config.get("tls_trust") or {}).get("fingerprints_sha256"):
            raise ValueError("configure the pinned ISS tls_trust fingerprint before running")
        crawl = source.crawl_config()
        if self._iss and (crawl.tls_trust is None or crawl.tls_trust.domains != (ISS_HOST,)):
            raise ValueError(f"ISS tls_trust must be scoped to {ISS_HOST}")
        if not crawl.verify_tls:
            raise ValueError("historical HTTP requires TLS verification")
        self.transport.configure(crawl.tls_trust)
        self.client.set_user_agent(crawl.user_agent)
        self._progress = progress
        self.requests = 0

    def close(self) -> None:
        self.client.close()

    def _before_hop(self, url: str, *, discover: bool) -> None:
        target = httpx.URL(url)
        if self._iss and (
            target.scheme != "https" or target.host != ISS_HOST or target.port not in (None, 443)
        ):
            if discover:
                raise SourceFetchStopped(
                    "iss_redirect", "ISS catalog requests must stay on its pinned HTTPS origin"
                )
            raise ItemUnavailable("iss_redirect", None, url)
        self._progress()
        self.client.ensure_host_policy(target.host, self._interval, _HOST_JITTER_MAX)
        self.requests += 1

    @staticmethod
    def _check_captcha(response: httpx.Response) -> None:
        if (
            not response.is_success or len(response.content) < _CAPTCHA_SUCCESS_MAX_BYTES
        ) and _CAPTCHA.search(response.text):
            raise SourceFetchStopped("captcha", redact_url(str(response.url)))

    def get(
        self,
        url: str,
        validators: Validators | None = None,
        *,
        discover: bool = False,
        validate_url: Callable[[str], None] | None = None,
    ) -> HttpResponse:
        def before_hop(hop: str) -> None:
            if validate_url is not None:
                validate_url(hop)
            self._before_hop(hop, discover=discover)

        for delay in (60, 120, None):
            try:
                return self.client.get(url, validators, validate_url=before_hop)
            except BotChallengeError as exc:
                raise SourceFetchStopped("bot_challenge", str(exc)) from exc
            except (
                httpx.TransportError,
                httpx.HTTPStatusError,
                ssl.SSLCertVerificationError,
            ) as exc:
                if _tls_verify_failed(exc):
                    raise SourceFetchStopped("tls_verify", redact_url(url)) from exc
                asked = 0.0
                reason = "http_failures"
                if isinstance(exc, httpx.HTTPStatusError):
                    failed = exc.response
                    status = failed.status_code
                    if self._iss and discover and status in REDIRECT_STATUSES:
                        raise SourceFetchStopped(
                            "iss_redirect", f"unusable ISS catalog redirect at {redact_url(url)}"
                        ) from exc
                    if status == 403 or (status == 404 and discover and self._fatal_404):
                        raise SourceFetchStopped(
                            f"http_{status}", redact_url(str(failed.url))
                        ) from exc
                    if status != 429 and not 500 <= status < 600:
                        raise
                    if status in {429, 503}:
                        asked = _retry_after(failed.headers.get("Retry-After"))
                    if status == 429:
                        reason = "rate_limited"
                    if asked > _MAX_RETRY_AFTER:
                        raise SourceFetchStopped(
                            reason, f"Retry-After {asked:.0f} s at {redact_url(url)}"
                        ) from exc
                if delay is None:
                    raise SourceFetchStopped(
                        reason, f"three attempts at {redact_url(url)}"
                    ) from exc
                wait = max(asked, delay)
                remaining = remaining_seconds()
                if (
                    remaining is not None
                    and wait + self._interval + _HOST_JITTER_MAX + _CHECKPOINT_RESERVE >= remaining
                ):
                    raise WindowExpired() from exc
                pause_within_deadline(wait, self._sleep)
        raise AssertionError("retry loop exhausted")
