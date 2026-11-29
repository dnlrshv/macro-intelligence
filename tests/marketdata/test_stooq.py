import httpx
import pandas as pd
import pytest
from conftest import fixture_text

from mi.marketdata import MarketDataError, StooqAdapter
from mi.marketdata.frames import EOD_COLUMNS
from mi.marketdata.futures import ROLL_NOTE


def test_parse_csv(net, clock):
    n = net(lambda r: httpx.Response(200, text=fixture_text("stooq_spy_us.csv")))
    df = StooqAdapter(n.fetcher, clock=clock).eod("SPY.US", "2025-01-02", "2025-01-06")
    assert list(df.columns) == EOD_COLUMNS and len(df) == 3
    assert set(df["source"]) == {"stooq"}
    assert df["close"].tolist() == [584.64, 591.95, 595.36]
    assert df["adj_close"].isna().all() and df["dividend"].isna().all()
    assert df["as_of"].iloc[0] == pd.Timestamp("2025-01-02")
    p = n.requests[0].url.params
    assert p["s"] == "spy.us" and p["d1"] == "20250102" and p["d2"] == "20250106"


@pytest.mark.parametrize("column", ["open", "high", "low", "close", "volume"])
def test_malformed_numbers_are_rejected_and_not_cached(net, clock, data_root, column):
    header = "Date,Open,High,Low,Close,Volume\n"
    values = {"open": "1", "high": "2", "low": "0.5", "close": "1.5", "volume": "100"}
    values[column] = "not-a-number"
    valid_body = header + "2025-01-02,1,2,0.5,1.5,100\n"
    body = valid_body + "2025-01-03," + ",".join(values.values()) + "\n"
    n = net(lambda req: httpx.Response(200, text=body))
    a = StooqAdapter(n.fetcher, clock=clock)
    for _ in range(2):
        with pytest.raises(MarketDataError, match=f"invalid EOD {column}"):
            a.eod("spy.us")
    assert len(n.requests) == 2
    assert not list((data_root / "cache" / "marketdata").glob("*.parquet"))

    body = valid_body
    recovered = a.eod("spy.us")
    cached = a.eod("spy.us")
    pd.testing.assert_frame_equal(recovered, cached)
    assert len(n.requests) == 3


def test_missing_csv_numbers_remain_missing(net, clock):
    body = "Date,Open,High,Low,Close,Volume\n2025-01-02,,2,0.5,1.5,\n"
    n = net(lambda req: httpx.Response(200, text=body))
    df = StooqAdapter(n.fetcher, clock=clock).eod("spy.us")
    assert df["close"].tolist() == [1.5]
    assert df[["open", "volume", "adj_close", "dividend"]].isna().all().all()


@pytest.mark.parametrize(
    "body", ["No data", "<!DOCTYPE html><html>This site requires JavaScript</html>", ""]
)
def test_non_csv_response_raises(net, clock, body):
    n = net(lambda r: httpx.Response(200, text=body))
    with pytest.raises(MarketDataError, match="not CSV"):
        StooqAdapter(n.fetcher, clock=clock).eod("spy.us")


def test_futures_roll_note(net, clock):
    n = net(lambda r: httpx.Response(200, text=fixture_text("stooq_spy_us.csv")))
    assert StooqAdapter(n.fetcher, clock=clock).eod("cl.f").attrs["roll_note"] == ROLL_NOTE
