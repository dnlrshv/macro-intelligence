"""SDMX time-period parsing and SDMX-CSV parsing shared by ECB / OECD."""

from __future__ import annotations

import io
import re

import pandas as pd

from mi.marketdata.frames import macro_frame
from mi.marketdata.http import MarketDataError

_RE = {
    "year": re.compile(r"^(\d{4})(?:-A|-A1|-Annual)?$"),
    "month": re.compile(r"^(\d{4})-M?(\d{2})$"),
    "day": re.compile(r"^(\d{4})-(\d{2})-(\d{2})$"),
    "quarter": re.compile(r"^(\d{4})-Q([1-4])$"),
    "half": re.compile(r"^(\d{4})-S([12])$"),
    "week": re.compile(r"^(\d{4})-W(\d{2})$"),
}


def parse_period(text: str) -> pd.Timestamp:
    """Start date of an SDMX period: 2024, 2024-A, 2024-M03, 2024-Q2, 2024-S1, 2024-W05, 2024-03-15."""
    s = text.strip()
    if m := _RE["day"].match(s):
        return pd.Timestamp(s)
    if m := _RE["month"].match(s):
        return pd.Timestamp(int(m[1]), int(m[2]), 1)
    if m := _RE["year"].match(s):
        return pd.Timestamp(int(m[1]), 1, 1)
    if m := _RE["quarter"].match(s):
        return pd.Timestamp(int(m[1]), 3 * (int(m[2]) - 1) + 1, 1)
    if m := _RE["half"].match(s):
        return pd.Timestamp(int(m[1]), 6 * (int(m[2]) - 1) + 1, 1)
    if m := _RE["week"].match(s):
        return pd.Timestamp.fromisocalendar(int(m[1]), int(m[2]), 1)
    raise MarketDataError(f"unrecognised SDMX period {text!r}")


def parse_sdmx_csv(
    text: str,
    *,
    source: str,
    known_at: pd.Timestamp,
    series_prefix: str = "",
) -> pd.DataFrame:
    """SDMX-CSV -> macro frame. series_id is the `KEY` column when present (ECB), else the
    dimension columns (those before TIME_PERIOD, after the leading DATAFLOW) joined by '.',
    prefixed with `series_prefix` (OECD)."""
    if not text.strip():  # empty body (HTTP 204 / no observations): read_csv raises EmptyDataError
        return macro_frame([])
    raw = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    if "TIME_PERIOD" not in raw.columns or "OBS_VALUE" not in raw.columns:
        raise MarketDataError("SDMX-CSV lacks TIME_PERIOD/OBS_VALUE columns")
    if raw.empty:
        return macro_frame([])
    if "KEY" in raw.columns:
        sid = raw["KEY"]
    else:
        cols = list(raw.columns)
        dims = [c for c in cols[: cols.index("TIME_PERIOD")] if c != "DATAFLOW"]
        sid = raw[dims].agg(".".join, axis=1)
        if series_prefix:
            sid = series_prefix + "/" + sid
    values = raw["OBS_VALUE"].str.strip()
    # SDMX-CSV: empty fields are absent; NaN / #N/A are intentionally missing.
    # https://github.com/sdmx-twg/sdmx-csv/blob/master/data-message/docs/sdmx-csv-field-guide.md
    # All other values go through macro_frame's strict numeric validation.
    keep = ~values.isin(["", "NaN", "#N/A"])
    return macro_frame(
        {
            "series_id": s,
            "as_of": parse_period(p),
            "value": v,
            "known_at": known_at,
            "source": source,
        }
        for s, p, v in zip(sid[keep], raw["TIME_PERIOD"][keep], values[keep], strict=True)
    )
