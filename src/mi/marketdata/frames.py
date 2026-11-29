"""Tidy, bitemporal frame shapes shared by all adapters.

Every row carries:
  as_of     the observation date/period start the value refers to (valid time, naive date)
  known_at  when the value was known/retrieved (UTC). For ALFRED this is the vintage's
            realtime_start; for every other provider it is our retrieval time, so only
            data recorded prospectively is hindsight-free (non-US revisions leak otherwise).
  source    provider tag (`fred`, `yahoo`, `ecb`, ...)
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from mi.marketdata.http import MarketDataError

MACRO_COLUMNS = ["series_id", "as_of", "value", "known_at", "source"]
EOD_COLUMNS = [
    "symbol",
    "as_of",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividend",
    "known_at",
    "source",
]
_FLOAT_EOD = ["open", "high", "low", "close", "adj_close", "volume", "dividend"]


def utc(ts: datetime | pd.Timestamp | str) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize(UTC) if t.tzinfo is None else t.tz_convert(UTC)


def macro_frame(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Build a macro frame; provider parsers must handle their own missing-value markers."""
    df = pd.DataFrame(list(rows), columns=MACRO_COLUMNS)
    df["as_of"] = pd.to_datetime(df["as_of"]).astype("datetime64[ns]")
    try:
        df["value"] = pd.to_numeric(df["value"], errors="raise").astype("float64")
    except (TypeError, ValueError) as exc:
        raise MarketDataError(f"invalid macro value: {exc}") from exc
    df["known_at"] = pd.to_datetime(df["known_at"], utc=True).astype("datetime64[ns, UTC]")
    return df.sort_values(["series_id", "as_of", "known_at"], kind="stable").reset_index(drop=True)


def eod_frame(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Build an EOD frame, preserving missing numbers but rejecting malformed values."""
    df = pd.DataFrame(list(rows), columns=EOD_COLUMNS)
    df["as_of"] = pd.to_datetime(df["as_of"]).astype("datetime64[ns]")
    for c in _FLOAT_EOD:
        try:
            df[c] = pd.to_numeric(df[c], errors="raise").astype("float64")
        except (TypeError, ValueError) as exc:
            raise MarketDataError(f"invalid EOD {c}: {exc}") from exc
    df["known_at"] = pd.to_datetime(df["known_at"], utc=True).astype("datetime64[ns, UTC]")
    return df.sort_values(["symbol", "as_of"], kind="stable").reset_index(drop=True)
