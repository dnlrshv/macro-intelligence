"""Adapter base classes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Self

import pandas as pd

from mi.marketdata.cache import ParquetCache
from mi.marketdata.frames import utc
from mi.marketdata.http import HttpFetcher


class _DefaultCache:
    """Sentinel type: 'use the standard ParquetCache' (None means 'no cache')."""


_DEFAULT_CACHE = _DefaultCache()


class Adapter:
    """Shared plumbing: HTTP fetcher, parquet cache, injectable clock.

    Responses are cached by default (`ParquetCache()` under `MI_DATA_ROOT/cache/marketdata`,
    TTL = the adapter's `cache_ttl`); pass `cache=None` to disable caching. Usable as a
    context manager to release the HTTP connection pool.
    """

    source = ""
    min_interval = 0.0
    cache_ttl: float | None = None

    def __init__(
        self,
        fetcher: HttpFetcher | None = None,
        cache: ParquetCache | _DefaultCache | None = _DEFAULT_CACHE,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.fetcher = fetcher or HttpFetcher(min_interval=self.min_interval)
        self.cache: ParquetCache | None = (
            ParquetCache() if isinstance(cache, _DefaultCache) else cache
        )
        self._clock = clock or (lambda: datetime.now(UTC))

    def close(self) -> None:
        self.fetcher.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _now(self) -> pd.Timestamp:
        return utc(self._clock())

    def _cached(self, key: str, fetch: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        if self.cache is None:
            return fetch()
        return self.cache.get_or_fetch(f"{self.source}:{key}", fetch, self.cache_ttl)


class EodAdapter(Adapter, ABC):
    """Anything that yields tidy EOD OHLC frames (see `frames.EOD_COLUMNS`)."""

    @abstractmethod
    def eod(self, symbol: str, start: date | str | None = None, end: date | str | None = None): ...
