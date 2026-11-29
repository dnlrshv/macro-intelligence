import httpx
import pandas as pd
import pytest
from conftest import NOW, fixture_json

from mi.marketdata import FredAdapter, MarketDataError, ParquetCache, as_known_at, first_print
from mi.marketdata.frames import MACRO_COLUMNS, macro_frame


def adapter(net, clock, cache=None, payload=None):
    body = payload or fixture_json("fred_gdpc1_vintages.json")
    n = net(lambda req: httpx.Response(200, json=body))
    return FredAdapter(n.fetcher, cache, api_key="KEY", clock=clock), n


def test_vintages_are_bitemporal_and_tidy(net, clock):
    a, n = adapter(net, clock)
    df = a.vintages("GDPC1")
    assert list(df.columns) == MACRO_COLUMNS
    assert len(df) == 6  # "." (not yet published) cells and unchanged repeats are dropped
    assert set(df["source"]) == {"fred"}
    assert str(df["known_at"].dtype) == "datetime64[ns, UTC]"
    q1 = df[df["as_of"] == "2024-01-01"]
    assert list(q1["value"]) == [22.1, 22.2, 22.4]
    assert list(q1["known_at"]) == list(
        pd.to_datetime(["2024-04-25", "2024-05-30", "2024-06-27"], utc=True)
    )
    q = n.requests[0].url.params
    assert q["realtime_start"] == "1776-07-04" and q["realtime_end"] == "9999-12-31"
    assert q["output_type"] == "2" and q["series_id"] == "GDPC1" and q["api_key"] == "KEY"


def test_vintages_request_output_type_2_and_parse_vintage_columns(net, clock):
    """Regression: output_type=1 is "by real-time period"; history needs type 2, whose rows
    carry one `<SERIES>_<YYYYMMDD>` column per vintage (realtime_* are not the vintage)."""
    body = {
        "count": 1,
        "observations": [
            {
                "realtime_start": "1776-07-04",
                "realtime_end": "9999-12-31",
                "date": "2024-01-01",
                "GDPC1_20240425": "22.1",
                "GDPC1_20240530": "22.1",
                "GDPC1_20240627": "22.4",
            }
        ],
    }
    a, n = adapter(net, clock, payload=body)
    df = a.vintages("GDPC1")
    assert n.requests[0].url.params["output_type"] == "2"
    assert list(df["value"]) == [22.1, 22.4]  # unchanged repeat on 2024-05-30 collapsed
    assert list(df["known_at"]) == list(pd.to_datetime(["2024-04-25", "2024-06-27"], utc=True))
    assert a.first_print("GDPC1").iloc[0]["known_at"] == pd.Timestamp("2024-04-25", tz="UTC")


def test_vintages_reject_non_vintage_response(net, clock):
    body = {
        "count": 1,
        "observations": [
            {
                "realtime_start": "2024-04-25",
                "realtime_end": "9999-12-31",
                "date": "2024-01-01",
                "value": "22.1",
            }
        ],
    }
    a, _ = adapter(net, clock, payload=body)
    with pytest.raises(MarketDataError, match="vintage"):
        a.vintages("GDPC1")


def test_first_print_is_earliest_vintage(net, clock):
    a, _ = adapter(net, clock)
    fp = a.first_print("GDPC1")
    assert list(fp["as_of"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-04-01", "2024-07-01"]
    assert list(fp["value"]) == [22.1, 22.5, 22.9]  # not the revised 22.4 / 22.6
    # Q3 first print is 22.9 (the "." row is not a print)
    assert fp.iloc[2]["known_at"] == pd.Timestamp("2024-11-28", tz="UTC")


def test_as_known_at_gives_point_in_time_view(net, clock):
    a, _ = adapter(net, clock)
    v = a.vintages("GDPC1")
    snap = as_known_at(v, "2024-08-01")
    assert list(snap["value"]) == [22.4, 22.5]  # Q2 revised later, Q3 unknown yet
    assert as_known_at(v, "2024-01-01").empty
    assert list(first_print(v)["value"]) == [22.1, 22.5, 22.9]


def test_observations_latest(net, clock):
    body = {
        "count": 2,
        "observations": [
            {"realtime_start": "2026-10-28", "realtime_end": "2026-10-28", "date": d, "value": v}
            for d, v in [("2024-01-01", "22.4"), ("2024-04-01", ".")]
        ],
    }
    a, n = adapter(net, clock, payload=body)
    df = a.observations("GDPC1", "2024-01-01", "2024-12-31")
    assert list(df["value"]) == [22.4]
    q = n.requests[0].url.params
    assert q["observation_start"] == "2024-01-01" and "realtime_start" not in q


def test_latest_observations_are_known_only_after_retrieval_and_keep_cached_timestamp(net):
    now = pd.Timestamp("2024-04-25T01:00:00Z")
    retrieved_at = pd.Timestamp("2024-04-25T14:00:00Z")

    def handler(req):
        nonlocal now
        now = retrieved_at  # request completes after the initial cutoff
        return httpx.Response(
            200,
            json={
                "count": 1,
                "observations": [
                    {
                        "realtime_start": "2024-04-25",
                        "realtime_end": "2024-04-25",
                        "date": "2024-01-01",
                        "value": "22.1",
                    }
                ],
            },
        )

    n = net(handler)
    a = FredAdapter(n.fetcher, api_key="KEY", clock=lambda: now.to_pydatetime())
    df = a.observations("GDPC1")
    assert df["known_at"].tolist() == [retrieved_at]
    assert as_known_at(df, "2024-04-25T01:00:00Z").empty
    assert as_known_at(df, retrieved_at - pd.Timedelta(nanoseconds=1)).empty
    assert as_known_at(df, retrieved_at)["value"].tolist() == [22.1]
    now = retrieved_at + pd.Timedelta(hours=1)
    pd.testing.assert_frame_equal(a.observations("GDPC1"), df)
    assert len(n.requests) == 1


def test_latest_observations_do_not_reuse_cache_with_midnight_known_at(net, clock):
    cache = ParquetCache()
    cache.put(
        "fred:obs:GDPC1:None:None",
        macro_frame(
            [
                {
                    "series_id": "GDPC1",
                    "as_of": "2024-01-01",
                    "value": "22.1",
                    "known_at": "2024-04-25",
                    "source": "fred",
                }
            ]
        ),
    )
    a, n = adapter(
        net,
        clock,
        cache=cache,
        payload={
            "count": 1,
            "observations": [
                {"date": "2024-01-01", "realtime_start": "2024-04-25", "value": "22.4"}
            ],
        },
    )
    df = a.observations("GDPC1")
    assert len(n.requests) == 1
    assert df["value"].tolist() == [22.4]
    assert df["known_at"].tolist() == [NOW]


def test_pagination(net, clock):
    obs = fixture_json("fred_gdpc1_vintages.json")["observations"]
    pages = {0: obs[:2], 2: obs[2:]}

    def handler(req):
        off = int(req.url.params["offset"])
        return httpx.Response(200, json={"count": len(obs), "observations": pages[off]})

    n = net(handler)
    df = FredAdapter(n.fetcher, api_key="K", clock=clock).vintages("GDPC1")
    assert len(n.requests) == 2 and len(df) == 6


def test_missing_api_key(net, clock, monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    a = FredAdapter(net(lambda r: httpx.Response(200)).fetcher, clock=clock)
    with pytest.raises(MarketDataError, match="FRED_API_KEY"):
        a.vintages("GDPC1")


def test_bad_response(net, clock):
    a, _ = adapter(net, clock, payload={"error_code": 400, "error_message": "bad"})
    with pytest.raises(MarketDataError):
        a.vintages("NOPE")


def test_cache_serves_second_call_without_network(net, clock, data_root):
    a, n = adapter(net, clock, cache=ParquetCache())
    first = a.vintages("GDPC1")
    second = a.vintages("GDPC1")
    assert len(n.requests) == 1
    pd.testing.assert_frame_equal(first, second)
    assert list((data_root / "cache" / "marketdata").glob("*.parquet"))
    assert NOW  # clock fixed


def test_non_json_200_raises_market_data_error(net, clock):
    n = net(lambda req: httpx.Response(200, text="<html>firewall</html>"))
    with pytest.raises(MarketDataError, match="not JSON"):
        FredAdapter(n.fetcher, None, api_key="KEY", clock=clock).vintages("GDPC1")


def test_first_print_skips_nan_placeholders():
    df = pd.DataFrame(
        {
            "series_id": ["A", "A", "A"],
            "as_of": pd.to_datetime(["2024-01-01"] * 3),
            "value": [float("nan"), 1.0, 2.0],
            "known_at": pd.to_datetime(["2024-02-01", "2024-03-01", "2024-04-01"], utc=True),
            "source": ["t"] * 3,
        }
    )
    fp = first_print(df)
    assert list(fp["value"]) == [1.0]
