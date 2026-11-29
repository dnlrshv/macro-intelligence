"""FRED / ALFRED. Latest observations are known at retrieval time; ALFRED history
uses vintage dates, so the first print is the earliest vintage row."""

from __future__ import annotations

import os
import re
from datetime import date

import pandas as pd

from mi.marketdata.base import Adapter
from mi.marketdata.bitemporal import first_print
from mi.marketdata.frames import macro_frame
from mi.marketdata.http import HttpFetcher, MarketDataError

OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
PAGE_LIMIT = 100_000
ALFRED_ALL = {"realtime_start": "1776-07-04", "realtime_end": "9999-12-31"}
# FRED output_type 2 = "observations by vintage date, all observations": one row per
# observation date, one `<SERIES>_<YYYYMMDD>` column per vintage date. (output_type 1 is
# "by real-time period" and does not give a reliable per-vintage history.)
VINTAGE_OUTPUT_TYPE = 2


class FredAdapter(Adapter):
    """Shared adapter constructor; `api_key` is keyword-only, defaulting to FRED_API_KEY."""

    source = "fred"
    min_interval = 0.5  # FRED allows 120 req/min
    cache_ttl = 24 * 3600.0

    def __init__(
        self, fetcher: HttpFetcher | None = None, *args, api_key: str | None = None, **kwargs
    ) -> None:
        super().__init__(fetcher, *args, **kwargs)
        self.api_key = api_key or os.environ.get("FRED_API_KEY")

    def _pages(self, series_id: str, extra: dict[str, str | int]) -> list[dict]:
        if not self.api_key:
            raise MarketDataError("FRED_API_KEY is not set")
        rows: list[dict] = []
        offset = 0
        while True:
            params = {
                "series_id": series_id,
                "api_key": self.api_key,
                "file_type": "json",
                "limit": PAGE_LIMIT,
                "offset": offset,
                **extra,
            }
            body = self.fetcher.get_json(OBSERVATIONS_URL, params=params)
            if "observations" not in body:
                raise MarketDataError(f"FRED {series_id}: unexpected response {str(body)[:200]}")
            rows.extend(body["observations"])
            offset += len(body["observations"])
            if not body["observations"] or offset >= int(body.get("count", offset)):
                return rows

    @staticmethod
    def _frame(series_id: str, obs: list[dict], known_at: pd.Timestamp) -> pd.DataFrame:
        return macro_frame(
            {
                "series_id": series_id,
                "as_of": o["date"],
                "value": o["value"],
                "known_at": known_at,
                "source": "fred",
            }
            for o in obs
            if o["value"] != "."
        )

    @staticmethod
    def _vintage_frame(series_id: str, obs: list[dict]) -> pd.DataFrame:
        """Unpack output_type=2 rows into (as_of, known_at=vintage date, value). Vintages
        repeat unchanged values, so only the vintages where a value first appeared or was
        revised are kept; "." (not yet published) vintages are dropped."""
        column = re.compile(rf"^{re.escape(series_id)}_(\d{{4}})(\d{{2}})(\d{{2}})$", re.IGNORECASE)
        cells: list[tuple[str, str, str]] = []
        for o in obs:
            for key, value in o.items():
                m = column.match(key)
                if m and value != ".":
                    cells.append((o["date"], "-".join(m.groups()), value))
        if obs and not any(column.match(k) for o in obs for k in o):
            raise MarketDataError(f"FRED {series_id}: response has no vintage columns")
        cells.sort(key=lambda c: (c[0], c[1]))
        changes: list[tuple[str, str, str]] = []
        for cell in cells:
            if changes and changes[-1][0] == cell[0] and float(changes[-1][2]) == float(cell[2]):
                continue
            changes.append(cell)
        return macro_frame(
            {
                "series_id": series_id,
                "as_of": as_of,
                "value": value,
                "known_at": known_at,
                "source": "fred",
            }
            for as_of, known_at, value in changes
        )

    def observations(
        self, series_id: str, start: date | str | None = None, end: date | str | None = None
    ) -> pd.DataFrame:
        """Current (latest-vintage) values; known_at is our retrieval time.

        The default realtime_start is today's date, not a publication timestamp.
        """
        extra: dict[str, str | int] = {}
        if start:
            extra["observation_start"] = str(start)
        if end:
            extra["observation_end"] = str(end)
        return self._cached(
            # Do not reuse entries stamped with realtime_start by older versions.
            f"obs:retrieved-v1:{series_id}:{start}:{end}",
            lambda: self._frame(series_id, self._pages(series_id, extra), self._now()),
        )

    def vintages(
        self, series_id: str, start: date | str | None = None, end: date | str | None = None
    ) -> pd.DataFrame:
        """ALFRED: every (observation, vintage) pair; known_at = vintage realtime_start."""
        extra: dict[str, str | int] = {**ALFRED_ALL, "output_type": VINTAGE_OUTPUT_TYPE}
        if start:
            extra["observation_start"] = str(start)
        if end:
            extra["observation_end"] = str(end)
        return self._cached(
            f"vintages:o{VINTAGE_OUTPUT_TYPE}:{series_id}:{start}:{end}",
            lambda: self._vintage_frame(series_id, self._pages(series_id, extra)),
        )

    def first_print(
        self, series_id: str, start: date | str | None = None, end: date | str | None = None
    ) -> pd.DataFrame:
        return first_print(self.vintages(series_id, start, end))
