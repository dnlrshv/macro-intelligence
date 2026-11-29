"""Total-return helper from price + dividends."""

from __future__ import annotations

import pandas as pd


def total_return_index(
    close: pd.Series, dividends: pd.Series | None = None, base: float = 100.0
) -> pd.Series:
    """Total-return index with dividends reinvested at the ex-date close:

        TR_t = TR_{t-1} * (close_t + div_t) / close_{t-1},   TR_0 = base

    `close` is indexed by date (sorted ascending); `dividends` by ex-date (missing/NaN = 0;
    several dividends on one ex-date are summed).
    Dividends dated outside `close.index` are ignored. Use unadjusted closes: adjusted closes
    already embed the dividends.
    """
    if close.empty:
        return close.astype("float64")
    if not close.index.is_monotonic_increasing or close.index.has_duplicates:
        raise ValueError("close must have a strictly increasing index")
    if (close <= 0).any() or close.isna().any():
        raise ValueError("close must be positive and non-null")
    if dividends is None:
        div = pd.Series(0.0, index=close.index)
    else:
        if isinstance(close.index, pd.DatetimeIndex):
            dates = pd.to_datetime(dividends.index)
            # Ex-dates are calendar labels, including when both indexes are aware.
            # Remove the dividend timezone without shifting its wall-clock date,
            # then interpret that label in the close index's timezone.
            dates = dates.tz_localize(None)
            if close.index.tz is not None:
                dates = dates.tz_localize(close.index.tz)
            dividends = dividends.set_axis(dates)
        div = dividends.groupby(level=0).sum().reindex(close.index).fillna(0.0)
    growth = (close + div) / close.shift(1)
    growth.iloc[0] = 1.0
    return base * growth.cumprod()
