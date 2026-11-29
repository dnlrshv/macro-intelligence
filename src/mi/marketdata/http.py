"""Rate limiting + retry/backoff around httpx."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Self

import httpx

USER_AGENT = "market-intelligence/0.1 (personal research)"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


class MarketDataError(RuntimeError):
    """A provider request failed or returned something unparseable."""


class RateLimiter:
    """Enforces a minimum interval between calls (per provider instance)."""

    def __init__(
        self,
        min_interval: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._next_at: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._next_at is not None and now < self._next_at:
            self._sleep(self._next_at - now)
            now = self._next_at
        self._next_at = now + self.min_interval


class HttpFetcher:
    """GET with rate limiting, exponential backoff and Retry-After handling.

    Retries transport errors and 429/5xx; other 4xx fail immediately. Raises
    `MarketDataError` once `max_retries` retries are exhausted.
    """

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        min_interval: float = 0.0,
        limiter: RateLimiter | None = None,
        max_retries: int = 5,
        backoff_base: float = 1.0,
        backoff_max: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._owns_client = client is None
        self.client = client or httpx.Client(
            timeout=30.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True
        )
        self.limiter = limiter or RateLimiter(min_interval, sleep=sleep)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self._sleep = sleep

    def close(self) -> None:
        """Release the connection pool (only if this fetcher created the client)."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _delay(self, attempt: int, resp: httpx.Response | None) -> float:
        if resp is not None:
            retry_after = resp.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return min(self.backoff_max, max(0.0, float(retry_after)))
                except ValueError:
                    pass
        return min(self.backoff_max, self.backoff_base * 2**attempt)

    def get(
        self,
        url: str,
        params: dict[str, str | int] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        last: str = ""
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            resp: httpx.Response | None = None
            try:
                resp = self.client.get(url, params=params, headers=headers)
            except httpx.TransportError as exc:
                last = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code not in RETRY_STATUSES:
                    if resp.is_success:
                        return resp
                    raise MarketDataError(f"GET {url} -> HTTP {resp.status_code}")
                last = f"HTTP {resp.status_code}"
            if attempt < self.max_retries:
                self._sleep(self._delay(attempt, resp))
        raise MarketDataError(f"GET {url} failed after {self.max_retries + 1} attempts: {last}")

    def get_json(
        self,
        url: str,
        params: dict[str, str | int] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        """`get` + JSON decode; a 200 that is not JSON (captive portal, WAF page) raises
        `MarketDataError` rather than a raw `JSONDecodeError`."""
        resp = self.get(url, params=params, headers=headers)
        try:
            return resp.json()
        except ValueError as exc:  # json.JSONDecodeError and UnicodeDecodeError
            raise MarketDataError(f"GET {url}: response is not JSON ({exc})") from exc
