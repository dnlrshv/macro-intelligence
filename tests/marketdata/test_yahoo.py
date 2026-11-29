from datetime import date

import httpx
import pandas as pd
import pytest
from conftest import fixture_json

from mi.marketdata import MarketDataError, ParquetCache, YahooAdapter
from mi.marketdata.frames import EOD_COLUMNS
from mi.marketdata.futures import ROLL_NOTE
from mi.marketdata.yahoo import parse_chart


def adapter(net, clock, name="yahoo_spy.json", cache=None):
    n = net(lambda req: httpx.Response(200, json=fixture_json(name)))
    return YahooAdapter(n.fetcher, cache, clock=clock), n


def test_eod_frame_shape_and_values(net, clock):
    a, n = adapter(net, clock)
    df = a.eod("SPY", "2025-03-03", "2025-03-27")
    assert list(df.columns) == EOD_COLUMNS
    assert len(df) == 18 and df["as_of"].is_monotonic_increasing
    assert set(df["source"]) == {"yahoo"} and set(df["symbol"]) == {"SPY"}
    assert (df["known_at"] == pd.Timestamp("2026-10-28T12:00:00Z")).all()
    assert (df["high"] >= df["low"]).all() and df["adj_close"].notna().all()
    # trading-day dates are exchange-local (America/New_York), not shifted by UTC
    assert df["as_of"].dt.day_of_week.max() <= 4
    p = n.requests[0].url.params
    assert p["interval"] == "1d" and "div" in p["events"]
    assert p["period1"] == str(int(pd.Timestamp("2025-03-03", tz="UTC").timestamp()))
    assert p["period2"] == str(int(pd.Timestamp("2025-03-28", tz="UTC").timestamp()))


@pytest.mark.parametrize("legacy_cache", [False, True])
@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2025-01-02", "2025-01-02", ["2025-01-02"]),
        (date(2025, 1, 2), date(2025, 1, 3), ["2025-01-02", "2025-01-03"]),
        ("2025-01-02", None, ["2025-01-02", "2025-01-03"]),
        (None, "2025-01-02", ["2024-12-31", "2025-01-02"]),
        ("2025-01-01", "2025-01-01", []),
    ],
)
def test_eod_filters_exchange_local_dates_before_caching(
    net, clock, start, end, expected, legacy_cache
):
    # Sydney's Jan 3 opening bar falls on Jan 2 in UTC, before period2 for Jan 2.
    # Deliberately return extra rows on both sides, as Yahoo can do.
    stamps = [
        int(pd.Timestamp(f"{day} 10:00", tz="Australia/Sydney").timestamp())
        for day in ["2024-12-31", "2025-01-02", "2025-01-03"]
    ]
    today = pd.Timestamp(clock()).tz_convert("Australia/Sydney").normalize()
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "exchangeTimezoneName": "Australia/Sydney",
                        # A completed current session makes open-ended requests cacheable.
                        "currentTradingPeriod": {
                            "regular": {
                                "start": int((today + pd.Timedelta(hours=10)).timestamp()),
                                "end": int((today + pd.Timedelta(hours=16)).timestamp()),
                            }
                        },
                    },
                    "timestamp": stamps,
                    "indicators": {"quote": [{"close": [99.0, 100.0, 110.0]}]},
                }
            ],
            "error": None,
        }
    }
    n = net(lambda req: httpx.Response(200, json=payload))
    cache = ParquetCache()
    old_path = cache.path_for(f"yahoo:eod:completed-v2:BHP.AX:{start}:{end}")
    if legacy_cache:
        cache.put(
            f"yahoo:eod:completed-v2:BHP.AX:{start}:{end}",
            parse_chart(payload, "BHP.AX", pd.Timestamp(clock())),
        )
    a = YahooAdapter(n.fetcher, cache, clock=clock)

    result = a.eod("BHP.AX", start, end)

    assert result["as_of"].tolist() == [pd.Timestamp(day) for day in expected]
    assert len(n.requests) == 1  # old, unbounded cache entries must be bypassed
    cached = a.eod("BHP.AX", start, end)
    pd.testing.assert_frame_equal(result, cached)
    assert len(n.requests) == 1
    stored = [p for p in cache.root.glob("*.parquet") if p != old_path]
    assert len(stored) == 1
    pd.testing.assert_frame_equal(pd.read_parquet(stored[0]), result)


def test_dividends_and_adjusted_close(net, clock):
    a, _ = adapter(net, clock)
    div = a.dividends("SPY")
    assert len(div) == 1
    assert div.iloc[0]["as_of"] == pd.Timestamp("2025-03-21")
    assert div.iloc[0]["dividend"] == pytest.approx(1.696)
    df = a.eod("SPY").set_index("as_of")
    ratio = df["adj_close"] / df["close"]
    ex = pd.Timestamp("2025-03-21")
    # the adjustment factor steps up across the ex-date by ~ div / previous close
    step = ratio[ex] / ratio[ratio.index < ex].iloc[-1]
    prev_close = df["close"][df.index < ex].iloc[-1]
    assert step == pytest.approx(1 + 1.696 / prev_close, rel=2e-3)
    assert (ratio[ratio.index < ex] < ratio[ex]).all()


def test_total_return_matches_yahoo_adjusted_close(net, clock):
    a, _ = adapter(net, clock)
    tr = a.total_return("SPY")
    df = a.eod("SPY").set_index("as_of")
    adj_growth = df["adj_close"] / df["adj_close"].iloc[0]
    assert (tr / 100.0).to_numpy() == pytest.approx(adj_growth.to_numpy(), rel=2e-3)
    assert tr.iloc[-1] > 100.0 * df["close"].iloc[-1] / df["close"].iloc[0]  # dividend adds return


def test_continuous_future_carries_roll_note(net, clock):
    a, _ = adapter(net, clock, "yahoo_clf.json")
    df = a.eod("CL=F")
    assert df.attrs["roll_note"] == ROLL_NOTE
    assert (df["dividend"] == 0).all()
    assert "roll_note" not in adapter(net, clock)[0].eod("SPY").attrs


def test_error_payload_raises(net, clock):
    n = net(
        lambda r: httpx.Response(
            200,
            json={"chart": {"result": None, "error": {"code": "Not Found", "description": "x"}}},
        )
    )
    with pytest.raises(MarketDataError, match="Not Found"):
        YahooAdapter(n.fetcher, clock=clock).eod("ZZZZ")


def test_null_bars_are_dropped(net, clock):
    payload = fixture_json("yahoo_spy.json")
    r = payload["chart"]["result"][0]
    r["indicators"]["quote"][0]["close"][3] = None
    n = net(lambda req: httpx.Response(200, json=payload))
    df = YahooAdapter(n.fetcher, clock=clock).eod("SPY")
    assert len(df) == 17


@pytest.mark.parametrize("column", ["open", "high", "low", "close", "adj_close", "volume"])
def test_malformed_numbers_are_rejected_and_not_cached(net, clock, data_root, column):
    payload = fixture_json("yahoo_spy.json")
    indicators = payload["chart"]["result"][0]["indicators"]
    values = (
        indicators["adjclose"][0]["adjclose"]
        if column == "adj_close"
        else indicators["quote"][0][column]
    )
    original = values[3]
    values[3] = "not-a-number"
    n = net(lambda req: httpx.Response(200, json=payload))
    a = YahooAdapter(n.fetcher, clock=clock)
    for _ in range(2):
        with pytest.raises(MarketDataError, match=f"invalid EOD {column}"):
            a.eod("SPY", "2025-03-03", "2025-03-27")
    assert len(n.requests) == 2
    assert not list((data_root / "cache" / "marketdata").glob("*.parquet"))

    values[3] = original
    recovered = a.eod("SPY", "2025-03-03", "2025-03-27")
    cached = a.eod("SPY", "2025-03-03", "2025-03-27")
    pd.testing.assert_frame_equal(recovered, cached)
    assert len(n.requests) == 3


def test_cache_roundtrip_keeps_roll_note(net, clock, data_root):
    a, n = adapter(net, clock, "yahoo_clf.json", cache=ParquetCache())
    a.eod("CL=F", "2025-03-03", "2025-03-27")
    cached = a.eod("CL=F", "2025-03-03", "2025-03-27")
    assert len(n.requests) == 1
    assert cached.attrs["roll_note"] == ROLL_NOTE


def test_dividends_on_same_ex_date_are_summed(net, clock):
    payload = fixture_json("yahoo_spy.json")
    res = payload["chart"]["result"][0]
    ev = next(iter(res["events"]["dividends"].values()))
    res["events"]["dividends"]["special"] = {"date": ev["date"], "amount": 0.5}
    n = net(lambda req: httpx.Response(200, json=payload))
    div = YahooAdapter(n.fetcher, None, clock=clock).dividends("SPY")
    assert len(div) == 1
    assert div["dividend"].iloc[0] == pytest.approx(ev["amount"] + 0.5)


def test_non_json_200_raises_market_data_error(net, clock):
    n = net(lambda req: httpx.Response(200, text="<html>captive portal</html>"))
    with pytest.raises(MarketDataError, match="not JSON"):
        YahooAdapter(n.fetcher, None, clock=clock).eod("SPY")


def test_parse_chart_missing_quote_arrays_default_to_nan():
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"exchangeTimezoneName": "UTC"},
                    "timestamp": [1740960000, 1741046400],
                    "indicators": {"quote": [{"close": [1.0, 2.0]}]},
                }
            ],
            "error": None,
        }
    }
    df = parse_chart(payload, "XYZ=F", pd.Timestamp("2026-10-28T12:00:00Z"))
    assert list(df["close"]) == [1.0, 2.0]
    assert df[["open", "high", "low", "volume"]].isna().all().all()
