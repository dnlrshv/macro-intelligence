"""Point-in-time views over bitemporal macro frames (vintages -> first print / as-known-at)."""

from __future__ import annotations

import pandas as pd

from mi.marketdata.frames import utc


def first_print(df: pd.DataFrame) -> pd.DataFrame:
    """Earliest-known value per (series_id, as_of): the first print. Macro forecast
    errors are measured against this, never against later revisions. Missing (NaN) values are
    placeholders, not prints, so they are skipped."""
    ordered = df[df["value"].notna()].sort_values(["series_id", "as_of", "known_at"], kind="stable")
    return ordered.drop_duplicates(["series_id", "as_of"], keep="first").reset_index(drop=True)


def as_known_at(df: pd.DataFrame, when: pd.Timestamp | str) -> pd.DataFrame:
    """Latest non-null print per (series_id, as_of) known at `when` (inclusive)."""
    cutoff = utc(when)
    known = df[df["value"].notna() & (df["known_at"] <= cutoff)].sort_values(
        ["series_id", "as_of", "known_at"], kind="stable"
    )
    return known.drop_duplicates(["series_id", "as_of"], keep="last").reset_index(drop=True)
