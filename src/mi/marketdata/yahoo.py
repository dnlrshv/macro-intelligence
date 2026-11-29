"""Yahoo chart API (httpx, no yfinance) for EOD OHLC + adjusted close + dividends."""

from __future__ import annotations

from datetime import date
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd

from mi.marketdata.base import EodAdapter
from mi.marketdata.frames import eod_frame, utc
from mi.marketdata.futures import roll_note
from mi.marketdata.http import MarketDataError
from mi.marketdata.total_return import total_return_index

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"


def _epoch(d: date | str | None, default: date) -> int:
    day = default if d is None else pd.Timestamp(d).date()
    return int(pd.Timestamp(day, tz="UTC").timestamp())


def _local_date(ts: float, meta: dict) -> pd.Timestamp:
    """Exchange calendar date, using Yahoo's fixed offset if its zone is unavailable."""
    try:
        tz = ZoneInfo(meta["exchangeTimezoneName"])
    except (KeyError, ValueError, OSError):
        tz = None
    offset = pd.Timedelta(seconds=meta.get("gmtoffset", 0))

    t = pd.Timestamp(ts, unit="s", tz="UTC")
    t = t.tz_convert(tz) if tz else t + offset
    return pd.Timestamp(t.date())


def parse_chart(payload: dict, symbol: str, known_at: pd.Timestamp) -> pd.DataFrame:
    chart = payload.get("chart") or {}
    if chart.get("error") or not chart.get("result"):
        raise MarketDataError(f"Yahoo {symbol}: {chart.get('error') or 'empty result'}")
    res = chart["result"][0]
    meta = res.get("meta", {})
    now = utc(known_at)
    today = _local_date(now.timestamp(), meta)
    regular = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    session_end = regular.get("end")
    session_day = (
        _local_date(regular.get("start", session_end - 1), meta)
        if session_end is not None
        else None
    )
    stamps = res.get("timestamp") or []
    quote = (res.get("indicators", {}).get("quote") or [{}])[0]
    adj = ((res.get("indicators", {}).get("adjclose") or [{}])[0]).get("adjclose")
    divs: dict[pd.Timestamp, float] = {}
    for d in (res.get("events", {}).get("dividends") or {}).values():
        # ordinary + special dividends can share an ex-date: cash distributions add up
        day = _local_date(d["date"], meta)
        divs[day] = divs.get(day, 0.0) + d["amount"]
    absent = [None] * len(stamps)  # non-equity instruments may omit whole quote arrays

    def col(name: str) -> list:
        return quote.get(name) or absent

    opens, highs, lows, closes, volumes = (
        col(c) for c in ("open", "high", "low", "close", "volume")
    )
    rows = []
    refresh_required = False
    for i, ts in enumerate(stamps):
        day = _local_date(ts, meta)
        # Daily quotes include a live, provisional bar. Only accept the session once
        # its exchange-provided regular end has passed. With no matching schedule,
        # conservatively wait until the exchange-local day is over.
        if (
            day > today
            or (day == session_day and now.timestamp() < session_end)
            or (day == today and day != session_day)
        ):
            refresh_required = True
            continue
        close = closes[i]
        if close is None:  # completed holiday / halted rows come back as nulls
            continue
        adjusted = adj[i] if adj is not None and i < len(adj) else None
        rows.append(
            {
                "symbol": symbol,
                "as_of": day,
                "open": opens[i],
                "high": highs[i],
                "low": lows[i],
                "close": close,
                # futures/indices have no adjclose block: nothing to adjust
                "adj_close": adjusted if adjusted is not None else close,
                "volume": volumes[i],
                "dividend": divs.get(day, 0.0),
                "known_at": known_at,
                "source": "yahoo",
            }
        )
    df = eod_frame(rows)
    if refresh_required:
        df.attrs["refresh_required"] = True
    note = roll_note(symbol)
    if note:
        df.attrs["roll_note"] = note
    return df


class YahooAdapter(EodAdapter):
    """Indices (`^GSPC`), ETFs (`SPY`), FX (`EURUSD=X`), continuous futures (`CL=F`), stocks.

    `close` is split-adjusted only; `adj_close` is Yahoo's split+dividend-adjusted close (a
    total-return proxy); `dividend` is the cash dividend on its ex-date (0.0 otherwise).
    """

    source = "yahoo"
    min_interval = 1.0
    cache_ttl = 12 * 3600.0

    def eod(self, symbol: str, start: date | str | None = None, end: date | str | None = None):
        def fetch() -> pd.DataFrame:
            params: dict[str, str | int] = {
                "period1": _epoch(start, date(1970, 1, 1)),
                "period2": _epoch(end, self._now().date()) + 86400,
                "interval": "1d",
                "events": "div,splits",
            }
            payload = self.fetcher.get_json(
                CHART_URL.format(symbol=quote(symbol, safe="")), params=params
            )
            now = self._now()
            df = parse_chart(payload, symbol, now)
            # UTC request boundaries can include an extra exchange-local session,
            # particularly east of UTC. Enforce inclusive calendar bounds before caching.
            if start is not None:
                df = df.loc[df["as_of"] >= pd.Timestamp(pd.Timestamp(start).date())]
            if end is not None:
                df = df.loc[df["as_of"] <= pd.Timestamp(pd.Timestamp(end).date())]
            df = df.reset_index(drop=True)
            meta = payload["chart"]["result"][0].get("meta", {})
            regular = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
            session_end = regular.get("end")
            today = _local_date(now.timestamp(), meta)
            session_day = (
                _local_date(regular.get("start", session_end - 1), meta)
                if session_end is not None
                else None
            )
            if (
                session_end is not None
                and now.timestamp() < session_end
                and params["period1"] < session_end
                and params["period2"] > regular.get("start", session_end - 86400)
            ):
                # The server may omit today's bar entirely (or send a null close).
                # Such a response still needs refreshing once the session finishes.
                df.attrs["refresh_required"] = True
            if session_day != today and (
                params["period1"] <= today.tz_localize("UTC").timestamp() < params["period2"]
            ):
                # Without today's schedule, even an absent/null bar is uncertain.
                # Requests through today remain uncached until the local day ends.
                df.attrs["refresh_required"] = True
            return df

        # Older caches may contain provisional bars or dates outside the requested range.
        key = f"{self.source}:eod:completed-v3:{symbol}:{start}:{end}"
        df = self.cache.get(key, self.cache_ttl) if self.cache is not None else None
        if df is None:
            df = fetch()
            # A prefix fetched before close must not hide the final bar for 12 hours.
            if self.cache is not None and not df.attrs.get("refresh_required", False):
                self.cache.put(key, df)
        note = roll_note(symbol)
        if note:
            df.attrs["roll_note"] = note  # parquet round-trips may drop attrs
        return df

    def dividends(
        self, symbol: str, start: date | str | None = None, end: date | str | None = None
    ) -> pd.DataFrame:
        df = self.eod(symbol, start, end)
        return df.loc[df["dividend"] > 0, ["symbol", "as_of", "dividend", "known_at", "source"]]

    def total_return(
        self, symbol: str, start: date | str | None = None, end: date | str | None = None
    ) -> pd.Series:
        """Total-return index (base 100) computed from close + dividends."""
        df = self.eod(symbol, start, end).set_index("as_of")
        return total_return_index(df["close"], df["dividend"])


__all__ = ["YahooAdapter", "parse_chart"]
