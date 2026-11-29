"""Regressions for the confirmed candidate-6d48687 escalation findings."""

import os
import shutil

import httpx
import pandas as pd
import pytest
from conftest import NOW, fixture_json, fixture_text

from mi.marketdata import (
    EcbAdapter,
    FredAdapter,
    ImfAdapter,
    MarketDataError,
    OecdAdapter,
    ParquetCache,
    SnbAdapter,
    YahooAdapter,
    as_known_at,
    total_return_index,
)
from mi.marketdata.config import cache_root
from mi.marketdata.frames import MACRO_COLUMNS, macro_frame
from mi.marketdata.imf import parse_sdmx_xml
from mi.marketdata.periods import parse_period, parse_sdmx_csv
from mi.marketdata.yahoo import parse_chart


@pytest.mark.parametrize(
    ("close_tz", "dividend_index"),
    [
        (None, ["2024-01-03T00:00:00Z"]),
        (None, pd.DatetimeIndex(["2024-01-03"], tz="UTC")),
        (None, pd.DatetimeIndex(["2024-01-03"], tz="America/New_York")),
        ("UTC", pd.DatetimeIndex(["2024-01-03"])),
        ("America/New_York", ["2024-01-03"]),
    ],
)
def test_total_return_aligns_timezone_awareness(close_tz, dividend_index):
    close = pd.Series([100.0, 98.0], index=pd.date_range("2024-01-02", periods=2, tz=close_tz))
    dividends = pd.Series([2.0], index=dividend_index)
    original = dividends.copy()
    result = total_return_index(close, dividends)
    assert result.tolist() == [100.0, 100.0]
    pd.testing.assert_index_equal(result.index, close.index)
    pd.testing.assert_series_equal(dividends, original)


@pytest.mark.parametrize("adjusted", [[], [90.0], [None]])
def test_yahoo_adjusted_close_falls_back_for_incomplete_arrays(adjusted):
    payload = fixture_json("yahoo_spy.json")
    res = payload["chart"]["result"][0]
    res["indicators"]["adjclose"][0]["adjclose"] = adjusted
    result = parse_chart(payload, "SPY", NOW)
    expected = res["indicators"]["quote"][0]["close"].copy()
    if adjusted and adjusted[0] is not None:
        expected[0] = adjusted[0]
    assert result["adj_close"].tolist() == expected


@pytest.mark.parametrize("provider", ["yahoo", "snb", "imf-datamapper", "imf-sdmx"])
def test_provider_path_arguments_are_quoted(net, clock, provider):
    name = "a/b c?x=1#z%Q"
    encoded = "a%2Fb%20c%3Fx%3D1%23z%25Q"
    if provider == "yahoo":
        n = net(lambda r: httpx.Response(200, json=fixture_json("yahoo_spy.json")))
        YahooAdapter(n.fetcher, None, clock=clock).eod(name)
        expected = f"/v8/finance/chart/{encoded}"
    elif provider == "snb":
        n = net(lambda r: httpx.Response(200, text=fixture_text("snb_devkum.csv")))
        SnbAdapter(n.fetcher, None, clock=clock).cube(name)
        expected = f"/api/cube/{encoded}/data/csv/en"
    elif provider == "imf-datamapper":
        n = net(lambda r: httpx.Response(200, json={"values": {name: {"USA": {"2024": 2}}}}))
        ImfAdapter(n.fetcher, None, clock=clock).datamapper(name)
        expected = f"/external/datamapper/api/v1/{encoded}"
    else:
        body = '<m:StructureSpecificData xmlns:m="http://www.sdmx.org/resources/sdmxml/schemas/'
        body += 'v2_1/message"><m:DataSet/></m:StructureSpecificData>'
        n = net(lambda r: httpx.Response(200, text=body))
        ImfAdapter(n.fetcher, None, clock=clock).series(name, name)
        expected = f"/external/sdmx/2.1/data/{encoded}/{encoded}"
    assert n.requests[0].url.raw_path.split(b"?")[0] == expected.encode()
    assert "x" not in n.requests[0].url.params


def test_as_known_at_ignores_later_nan_placeholders():
    df = macro_frame(
        {
            "series_id": sid,
            "as_of": "2024-01-01",
            "value": value,
            "known_at": known,
            "source": "test",
        }
        for sid, value, known in [
            ("A", 1.0, "2024-02-01"),
            ("A", float("nan"), "2024-03-01"),
            ("A", 2.0, "2024-04-01"),
            ("B", float("nan"), "2024-02-01"),
        ]
    )
    assert as_known_at(df, "2024-01-31").empty
    result = as_known_at(df, "2024-03-01")
    assert result["series_id"].tolist() == ["A"]
    assert result["value"].tolist() == [1.0]
    assert result["known_at"].tolist() == [pd.Timestamp("2024-02-01", tz="UTC")]
    assert as_known_at(df, "2024-04-01")["value"].tolist() == [2.0]


@pytest.mark.parametrize("component", ["cache", "marketdata"])
def test_preexisting_cache_symlink_cannot_establish_outside_boundary(
    data_root, tmp_path, component
):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = data_root / "cache"
    if component == "marketdata":
        link = link / "marketdata"
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        ParquetCache()
    assert list(outside.iterdir()) == []


def _session_payload():
    res = fixture_json("yahoo_spy.json")["chart"]["result"][0]
    start = int(pd.Timestamp("2024-01-03T14:30:00Z").timestamp())
    end = int(pd.Timestamp("2024-01-03T21:00:00Z").timestamp())
    res["meta"]["currentTradingPeriod"] = {"regular": {"start": start, "end": end}}
    res["timestamp"] = [start - 86400, start]
    res["indicators"] = {"quote": [{"close": [100.0, 98.0]}]}
    res["events"] = {"dividends": {str(start): {"date": start, "amount": 2.0}}}
    return {"chart": {"result": [res], "error": None}}


@pytest.mark.parametrize("before", ["2024-01-03T16:00:00Z", "2024-01-03T20:59:59Z"])
@pytest.mark.parametrize("bar_state", ["provisional", "null", "absent"])
def test_yahoo_excludes_unfinished_session_and_refetches_at_close(net, before, bar_state):
    now = [pd.Timestamp(before)]
    payload = _session_payload()
    res = payload["chart"]["result"][0]
    if bar_state == "null":
        res["indicators"]["quote"][0]["close"][1] = None
    elif bar_state == "absent":
        res["timestamp"].pop()
        res["indicators"]["quote"][0]["close"].pop()
    n = net(lambda r: httpx.Response(200, json=payload))
    cache = ParquetCache(clock=lambda: now[0].timestamp())
    adapter = YahooAdapter(n.fetcher, cache, clock=lambda: now[0].to_pydatetime())
    result = adapter.eod("SPY")
    assert result["as_of"].tolist() == [pd.Timestamp("2024-01-02")]
    assert result["close"].tolist() == [100.0]
    # At completion, the final bar must be fetched even though 12 hours have not passed.
    now[0] = pd.Timestamp("2024-01-03T21:00:00Z")
    payload["chart"]["result"] = _session_payload()["chart"]["result"]
    payload["chart"]["result"][0]["indicators"]["quote"][0]["close"][1] = 99.0
    result = adapter.eod("SPY")
    assert len(n.requests) == 2
    assert result["close"].tolist() == [100.0, 99.0]
    assert adapter.total_return("SPY").tolist() == pytest.approx([100.0, 101.0])
    pd.testing.assert_frame_equal(adapter.eod("SPY"), result)
    assert len(n.requests) == 2  # completed sessions can be cached


def test_yahoo_today_without_session_metadata_is_not_assumed_complete():
    payload = _session_payload()
    del payload["chart"]["result"][0]["meta"]["currentTradingPeriod"]
    result = parse_chart(payload, "SPY", pd.Timestamp("2024-01-03T22:00:00Z"))
    assert result["as_of"].tolist() == [pd.Timestamp("2024-01-02")]
    completed = parse_chart(payload, "SPY", pd.Timestamp("2024-01-04T05:00:00Z"))
    assert completed["close"].tolist() == [100.0, 98.0]


@pytest.mark.parametrize("bar_state", ["null", "absent"])
@pytest.mark.parametrize("before", ["2024-01-03T18:00:00Z", "2024-01-04T02:00:00Z"])
def test_yahoo_without_session_metadata_refetches_incomplete_response(net, bar_state, before):
    now = [pd.Timestamp(before)]
    payload = _session_payload()
    res = payload["chart"]["result"][0]
    del res["meta"]["currentTradingPeriod"]
    if bar_state == "null":
        res["indicators"]["quote"][0]["close"][1] = None
    else:
        res["timestamp"].pop()
        res["indicators"]["quote"][0]["close"].pop()
    n = net(lambda r: httpx.Response(200, json=payload))
    cache = ParquetCache(clock=lambda: now[0].timestamp())
    adapter = YahooAdapter(n.fetcher, cache, clock=lambda: now[0].to_pydatetime())
    # Keep the request key fixed: the second fetch is still within the cache's 12h TTL.
    first = adapter.eod("SPY", "2024-01-02", "2024-01-03")
    assert first["close"].tolist() == [100.0]
    now[0] = pd.Timestamp("2024-01-04T05:00:00Z")
    completed = _session_payload()["chart"]["result"][0]
    del completed["meta"]["currentTradingPeriod"]
    payload["chart"]["result"] = [completed]
    expected = parse_chart(payload, "SPY", now[0])

    result = adapter.eod("SPY", "2024-01-02", "2024-01-03")

    assert len(n.requests) == 2
    assert result["close"].tolist() == [100.0, 98.0]
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(adapter.eod("SPY", "2024-01-02", "2024-01-03"), result)
    assert len(n.requests) == 2


def test_yahoo_null_current_day_without_metadata_marks_parser_for_refresh():
    payload = _session_payload()
    res = payload["chart"]["result"][0]
    del res["meta"]["currentTradingPeriod"]
    res["indicators"]["quote"][0]["close"][1] = None
    result = parse_chart(payload, "SPY", pd.Timestamp("2024-01-03T18:00:00Z"))
    assert result["close"].tolist() == [100.0]
    assert result.attrs.get("refresh_required") is True


def test_yahoo_without_session_metadata_caches_historical_request(net):
    now = pd.Timestamp("2024-01-03T18:00:00Z")
    payload = _session_payload()
    res = payload["chart"]["result"][0]
    del res["meta"]["currentTradingPeriod"]
    res["timestamp"].pop()
    res["indicators"]["quote"][0]["close"].pop()
    n = net(lambda r: httpx.Response(200, json=payload))
    cache = ParquetCache(clock=lambda: now.timestamp())
    adapter = YahooAdapter(n.fetcher, cache, clock=lambda: now.to_pydatetime())
    result = adapter.eod("SPY", "2024-01-02", "2024-01-02")
    assert result["close"].tolist() == [100.0]
    pd.testing.assert_frame_equal(adapter.eod("SPY", "2024-01-02", "2024-01-02"), result)
    assert len(n.requests) == 1


def test_yahoo_does_not_reuse_incomplete_cache_from_previous_version(net):
    now = pd.Timestamp("2024-01-04T05:00:00Z")
    payload = _session_payload()
    del payload["chart"]["result"][0]["meta"]["currentTradingPeriod"]
    cache = ParquetCache(clock=lambda: now.timestamp())
    incomplete = parse_chart(payload, "SPY", pd.Timestamp("2024-01-03T18:00:00Z"))
    cache.put("yahoo:eod:completed-v1:SPY:2024-01-02:2024-01-03", incomplete)
    n = net(lambda r: httpx.Response(200, json=payload))
    adapter = YahooAdapter(n.fetcher, cache, clock=lambda: now.to_pydatetime())
    result = adapter.eod("SPY", "2024-01-02", "2024-01-03")
    assert result["close"].tolist() == [100.0, 98.0]
    assert len(n.requests) == 1


@pytest.mark.parametrize("adapter_type", [EcbAdapter, OecdAdapter])
def test_sdmx_csv_error_body_is_rejected_and_not_cached(net, clock, adapter_type):
    n = net(lambda r: httpx.Response(200, text="<html>Service unavailable</html>"))
    adapter = adapter_type(n.fetcher, clock=clock)
    for _ in range(2):
        with pytest.raises(MarketDataError, match="TIME_PERIOD/OBS_VALUE"):
            if isinstance(adapter, EcbAdapter):
                adapter.series("EXR", "D.USD.EUR.SP00.A")
            else:
                adapter.dataset("flow", "key")
    assert len(n.requests) == 2
    assert not list(cache_root().glob("*.parquet"))


def test_sdmx_csv_valid_header_only_response_is_empty():
    result = parse_sdmx_csv("KEY,TIME_PERIOD,OBS_VALUE\n", source="ecb", known_at=NOW)
    assert result.empty
    assert list(result.columns) == MACRO_COLUMNS


@pytest.mark.parametrize(
    "body",
    [
        "<Error><Message>Service unavailable</Message></Error>",
        '<m:Error xmlns:m="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message">'
        "<m:ErrorMessage><Text>Service unavailable</Text></m:ErrorMessage></m:Error>",
        '<message:StructureSpecificData xmlns:message="http://www.sdmx.org/resources/'
        'sdmxml/schemas/v2_1/message"><message:DataSet/><footer:Footer '
        'xmlns:footer="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message/footer">'
        '<footer:Message severity="Error"><footer:Text>Service unavailable</footer:Text>'
        "</footer:Message></footer:Footer></message:StructureSpecificData>",
        "<html><body>Service unavailable</body></html>",
    ],
)
def test_imf_xml_error_body_is_rejected_and_not_cached(net, clock, body):
    n = net(lambda r: httpx.Response(200, text=body))
    adapter = ImfAdapter(n.fetcher, clock=clock)
    for _ in range(2):
        with pytest.raises(MarketDataError, match="Service unavailable"):
            adapter.series("IMF.STA,CPI", "USA.CPI.CP01.IX.M")
    assert len(n.requests) == 2
    assert not list(cache_root().glob("*.parquet"))


def test_imf_valid_empty_sdmx_dataset_is_accepted():
    body = '<m:StructureSpecificData xmlns:m="http://www.sdmx.org/resources/sdmxml/schemas/'
    body += 'v2_1/message"><m:Header/><m:DataSet/></m:StructureSpecificData>'
    result = parse_sdmx_xml(body, "flow", "USA.M", NOW)
    assert result.empty
    assert list(result.columns) == MACRO_COLUMNS


def test_imf_multivalue_key_rejects_ambiguous_attribute_order():
    text = fixture_text("imf_cpi_usa.xml").replace(' SCALE="0"', "")
    text = text.replace(' FREQUENCY="M"', ' SCALE="0" FREQUENCY="M"')
    with pytest.raises(MarketDataError, match="dimensions="):
        parse_sdmx_xml(text, "flow", "USA.CPI.CP01.IX.M+Q", NOW)
    dimensions = ["COUNTRY", "INDEX_TYPE", "COICOP_1999", "TYPE_OF_TRANSFORMATION", "FREQUENCY"]
    result = parse_sdmx_xml(text, "flow", "USA.CPI.CP01.IX.M+Q", NOW, dimensions)
    assert result["series_id"].unique().tolist() == ["flow/USA.CPI.CP01.IX.M"]


def test_fred_accepts_positional_fetcher_like_other_adapters(net, clock, monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "ENV_KEY")
    n = net(lambda r: httpx.Response(200, json=fixture_json("fred_gdpc1_vintages.json")))
    adapter = FredAdapter(n.fetcher, clock=clock)
    assert adapter.fetcher is n.fetcher
    assert adapter.api_key == "ENV_KEY"
    assert not adapter.vintages("GDPC1").empty
    assert n.requests[0].url.params["api_key"] == "ENV_KEY"


def test_sdmx_annual_period_with_a_suffix():
    assert parse_period("2024-A") == pd.Timestamp("2024-01-01")


def test_purge_expired_removes_only_expired_entries_recursively():
    now = [1_000_000.0]
    cache = ParquetCache(ttl=60, clock=lambda: now[0])
    expired = cache.put("expired", pd.DataFrame({"value": [1]}))
    nested = ParquetCache(cache.root / "nested", clock=lambda: now[0])
    nested_expired = nested.put("expired", pd.DataFrame({"value": [2]}))
    unrelated = cache.root / "notes.txt"
    unrelated.write_text("keep")
    temporary = cache.root / ".pending.tmp"
    temporary.write_text("keep")
    now[0] += 60
    assert cache.purge_expired() == 0  # same inclusive TTL boundary as get()
    fresh = cache.put("fresh", pd.DataFrame({"value": [3]}))
    now[0] += 1
    assert cache.purge_expired() == 2
    assert not expired.exists() and not nested_expired.exists()
    assert fresh.exists() and unrelated.exists() and temporary.exists()
    assert cache.purge_expired() == 0
    assert cache.purge_expired(ttl=0) == 1


def test_purge_expired_missing_root_does_not_create_it():
    cache = ParquetCache()
    assert cache.purge_expired() == 0
    assert not cache.root.exists()


def test_purge_expired_does_not_follow_file_or_directory_symlinks(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    planted = outside / "entry.parquet"
    planted.write_bytes(b"outside")
    os.utime(planted, (1, 1))
    cache = ParquetCache(ttl=60, clock=lambda: 1000)
    cache.root.mkdir(parents=True)
    (cache.root / "file.parquet").symlink_to(planted)
    (cache.root / "directory").symlink_to(outside, target_is_directory=True)
    expired = cache.put("expired", pd.DataFrame({"value": [1]}))
    os.utime(expired, (1, 1))
    assert cache.purge_expired() == 1
    assert planted.read_bytes() == b"outside"
    assert (cache.root / "file.parquet").is_symlink()
    assert (cache.root / "directory").is_symlink()


@pytest.mark.parametrize("redirect", ["reassign", "swap"])
def test_purge_expired_rejects_root_redirect_after_construction(tmp_path, redirect):
    cache = ParquetCache(ttl=60, clock=lambda: 1000)
    cache.root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    planted = outside / "entry.parquet"
    planted.write_bytes(b"outside")
    os.utime(planted, (1, 1))
    if redirect == "swap":
        shutil.rmtree(cache.root)
        cache.root.symlink_to(outside, target_is_directory=True)
    else:
        cache.root = outside
    with pytest.raises(ValueError, match="outside"):
        cache.purge_expired()
    assert planted.read_bytes() == b"outside"
