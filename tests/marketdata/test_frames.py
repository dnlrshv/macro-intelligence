import pandas as pd
import pytest

from mi.marketdata import MarketDataError
from mi.marketdata.frames import EOD_COLUMNS, eod_frame

NUMERIC_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume", "dividend"]


def eod_row():
    return {
        "symbol": "TEST",
        "as_of": "2025-01-02",
        **dict.fromkeys(NUMERIC_COLUMNS, "1.25"),
        "known_at": "2026-10-28T12:00:00Z",
        "source": "test",
    }


@pytest.mark.parametrize("column", NUMERIC_COLUMNS)
def test_eod_frame_rejects_malformed_numbers(column):
    row = eod_row()
    row[column] = "not-a-number"
    with pytest.raises(MarketDataError, match=f"invalid EOD {column}"):
        eod_frame([eod_row(), row])


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_eod_frame_preserves_missing_values_and_numeric_strings(missing):
    row = eod_row()
    row.update(dict.fromkeys(NUMERIC_COLUMNS, missing))
    df = eod_frame([eod_row(), row])
    assert (df.loc[0, NUMERIC_COLUMNS] == 1.25).all()
    assert df.loc[1, NUMERIC_COLUMNS].isna().all()
    assert (df[NUMERIC_COLUMNS].dtypes == "float64").all()


def test_empty_eod_frame_keeps_schema():
    df = eod_frame([])
    assert df.empty
    assert list(df.columns) == EOD_COLUMNS
    assert (df[NUMERIC_COLUMNS].dtypes == "float64").all()
