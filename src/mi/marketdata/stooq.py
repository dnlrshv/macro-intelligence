"""Stooq daily CSV (EOD OHLC). Stooq does not publish adjusted closes or dividends:
`adj_close` and `dividend` are NaN (unknown), so use Yahoo for total-return series."""

from __future__ import annotations

import io
from datetime import date

import pandas as pd

from mi.marketdata.base import EodAdapter
from mi.marketdata.frames import eod_frame
from mi.marketdata.futures import roll_note
from mi.marketdata.http import MarketDataError

CSV_URL = "https://stooq.com/q/d/l/"


def parse_csv(text: str, symbol: str, known_at: pd.Timestamp) -> pd.DataFrame:
    if not text.lstrip("﻿").startswith("Date,"):
        # "No data", an apikey/captcha page or a JS bot challenge instead of CSV
        raise MarketDataError(f"Stooq {symbol}: response is not CSV: {text[:80]!r}")
    raw = pd.read_csv(io.StringIO(text.lstrip("﻿")))
    df = eod_frame(
        {
            "symbol": symbol,
            "as_of": r.Date,
            "open": r.Open,
            "high": r.High,
            "low": r.Low,
            "close": r.Close,
            "adj_close": float("nan"),
            "volume": getattr(r, "Volume", float("nan")),
            "dividend": float("nan"),
            "known_at": known_at,
            "source": "stooq",
        }
        for r in raw.itertuples()
    )
    note = roll_note(symbol)
    if note:
        df.attrs["roll_note"] = note
    return df


class StooqAdapter(EodAdapter):
    """Symbols: `spy.us`, `^spx`, `eurusd`, `cl.f` (continuous futures)."""

    source = "stooq"
    min_interval = 2.0
    cache_ttl = 12 * 3600.0

    def eod(self, symbol: str, start: date | str | None = None, end: date | str | None = None):
        def fetch() -> pd.DataFrame:
            params: dict[str, str | int] = {"s": symbol.lower(), "i": "d"}
            if start:
                params["d1"] = pd.Timestamp(start).strftime("%Y%m%d")
            if end:
                params["d2"] = pd.Timestamp(end).strftime("%Y%m%d")
            return parse_csv(self.fetcher.get(CSV_URL, params=params).text, symbol, self._now())

        df = self._cached(f"eod:{symbol}:{start}:{end}", fetch)
        note = roll_note(symbol)
        if note:
            df.attrs["roll_note"] = note
        return df
