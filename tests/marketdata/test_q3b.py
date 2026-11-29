from __future__ import annotations

from datetime import UTC, date, datetime

import httpx
import pandas as pd
import pytest

from mi.marketdata.cli import marketdata_app
from mi.marketdata.http import HttpFetcher, MarketDataError, RateLimiter
from mi.marketdata.q3b import (
    CBR_DAILY,
    CbrAdapter,
    MoexIssAdapter,
    PricePoint,
    calendar_manifest,
    new_vintage,
    parse_cbr_xml,
    parse_export_rows,
    parse_moex_iss_daily,
    parse_moex_iss_ofz_yields,
    read_export,
)

NOW = datetime(2026, 11, 14, 12, tzinfo=UTC)
CBR_XML = b"""<?xml version="1.0" encoding="windows-1251"?>
<ValCurs Date="14.11.2026" name="Foreign Currency Market">
  <Valute ID="R01235"><NumCode>840</NumCode><CharCode>USD</CharCode><Nominal>1</Nominal><Name>US Dollar</Name><Value>80,1234</Value></Valute>
  <Valute ID="R01375"><NumCode>156</NumCode><CharCode>CNY</CharCode><Nominal>10</Nominal><Name>Chinese Yuan</Name><Value>110,5000</Value></Valute>
</ValCurs>"""


def test_export_import_preserves_times_and_requires_adjusted_main_open_provenance():
    supplied_known = "2026-11-13T15:00:00+03:00"
    supplied_publication = "2026-11-13T14:30:00+03:00"
    rows = [
        {
            "symbol": "SBER",
            "date": "2026-11-13",
            "open": 250,
            "high": 255,
            "low": 249,
            "close": 254,
            "volume": 12_000,
            "adjusted_open": 251,
            "adjustment_factor": 1.004,
            "basis": "main_open",
            "session": "main",
            "known_at": supplied_known,
            "published_at": supplied_publication,
            "adjustment_vendor": "official-actions-vendor",
            "adjustment_method": "split-and-cash-dividend-adjusted",
            "cash_dividends_adjusted": True,
            "corporate_action_coverage": "splits_and_cash_dividends",
            "adjustment_limitations": "cash dividends reinvested at ex-date",
        },
        {"symbol": "IMOEX", "field": "close", "as_of": "2026-11-13", "value": 2800},
    ]
    points, manifest = parse_export_rows(rows, imported_at=NOW)
    adjusted = next(point for point in points if point.field == "adjusted_open")
    assert adjusted.known_at == datetime(2026, 11, 13, 12, tzinfo=UTC)
    assert adjusted.published_at == datetime(2026, 11, 13, 11, 30, tzinfo=UTC)
    assert adjusted.adjustment_factor == 1.004
    assert adjusted.basis == "main_open" and adjusted.session == "main"
    assert adjusted.as_of == datetime(2026, 11, 13, 7, tzinfo=UTC)
    assert adjusted.adjustment_vendor == "official-actions-vendor"
    assert adjusted.cash_dividends_adjusted is True
    assert adjusted.corporate_action_coverage == "splits_and_cash_dividends"
    assert adjusted.adjustment_limitations == "cash dividends reinvested at ex-date"
    assert next(point for point in points if point.field == "open").basis == "daily_aggregate"
    assert next(point for point in points if point.field == "open").session == "daily_aggregate"
    assert manifest["adjustment_provenance"] == [
        {
            "vendor": "official-actions-vendor",
            "method": "split-and-cash-dividend-adjusted",
            "cash_dividends_adjusted": True,
            "corporate_action_coverage": "splits_and_cash_dividends",
            "adjustment_limitations": "cash dividends reinvested at ex-date",
        }
    ]
    assert manifest["adjusted_open_factor_count"] == 1
    assert manifest["adjusted_open_factor_range"] == [1.004, 1.004]
    assert len(manifest["adjusted_open_factor_sha256"]) == 64
    assert "prices rows" in manifest["adjusted_open_factor_storage"]
    assert next(point for point in points if point.symbol == "IMOEX").known_at == NOW
    assert manifest["known_at_rule"] == "supplied known_at, otherwise import time"
    assert manifest["published_at_rule"].endswith("otherwise unknown")
    with pytest.raises(ValueError, match="adjusted equity opens require"):
        parse_export_rows(
            [{"symbol": "SBER", "field": "adjusted_open", "date": "2026-11-13", "value": 10}],
            imported_at=NOW,
        )
    with pytest.raises(ValueError, match="vendor and method provenance"):
        PricePoint(
            "SBER",
            "adjusted_open",
            datetime(2026, 11, 13, 7, tzinfo=UTC),
            10,
            NOW,
            basis="main_open",
            session="main",
            adjustment_factor=1.0,
        )
    with pytest.raises(ValueError, match="split and cash-dividend corporate-action coverage"):
        parse_export_rows(
            [
                {
                    "symbol": "SBER",
                    "field": "adjusted_open",
                    "date": "2026-11-13",
                    "value": 10,
                    "adjustment_factor": 1.0,
                    "basis": "main_open",
                    "session": "main",
                    "adjustment_vendor": "vendor",
                    "adjustment_method": "split-only",
                    "cash_dividends_adjusted": False,
                    "corporate_action_coverage": "splits_only",
                    "adjustment_limitations": "cash dividends excluded",
                }
            ],
            imported_at=NOW,
        )
    with pytest.raises(ValueError, match="raw open"):
        parse_export_rows(
            [
                {
                    "symbol": "SBER",
                    "field": "open",
                    "date": "2026-11-13",
                    "value": 10,
                    "basis": "main_open",
                    "session": "main",
                    "asset_type": "equity",
                }
            ],
            imported_at=NOW,
        )
    with pytest.raises(ValueError, match="only for open-level"):
        PricePoint(
            "IMOEX",
            "close",
            datetime(2026, 11, 13, 7, tzinfo=UTC),
            10,
            NOW,
            basis="main_open",
            session="main",
            asset_type="index",
        )
    with pytest.raises(ValueError, match="positive adjustment factor"):
        PricePoint(
            "SBER",
            "adjusted_open",
            datetime(2026, 11, 13, 7, tzinfo=UTC),
            10,
            NOW,
            basis="main_open",
            session="main",
            adjustment_factor=float("nan"),
            adjustment_vendor="vendor",
            adjustment_method="method",
        )


def test_export_rejects_naive_times_unsupported_yield_units_and_nonfinite_values():
    with pytest.raises(ValueError, match="timezone"):
        parse_export_rows(
            [
                {
                    "symbol": "SBER",
                    "field": "open",
                    "date": "2026-11-13",
                    "value": 10,
                    "known_at": "2026-11-13T10:00:00",
                }
            ],
            imported_at=NOW,
        )
    with pytest.raises(ValueError, match="explicit"):
        parse_export_rows(
            [{"symbol": "OFZ", "field": "yield", "date": "2026-11-13", "value": -0.1}],
            imported_at=NOW,
        )
    with pytest.raises(ValueError, match="finite"):
        PricePoint("SBER", "close", NOW, float("nan"), NOW)
    pd_na_row = {
        "symbol": "IMOEX",
        "field": "close",
        "date": "2026-11-13",
        "value": 2800,
        "known_at": pd.NA,
    }
    assert parse_export_rows([pd_na_row], imported_at=NOW)[0][0].known_at == NOW
    with pytest.raises(ValueError, match="no numeric value"):
        parse_export_rows(
            [{"symbol": "IMOEX", "field": "close", "date": "2026-11-13", "value": pd.NA}],
            imported_at=NOW,
        )
    duplicate = {"symbol": "IMOEX", "field": "close", "date": "2026-11-13", "value": 2800}
    with pytest.raises(ValueError, match="duplicate price point revision"):
        parse_export_rows([duplicate, duplicate], imported_at=NOW)


@pytest.mark.parametrize("symlinked_root", [False, True])
def test_csv_and_parquet_reader_is_confined_to_guarded_data_root(
    tmp_path, monkeypatch, symlinked_root
):
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    root = tmp_path / "guarded"
    root.mkdir()
    if symlinked_root:
        alias = tmp_path / "volume-alias"
        alias.symlink_to(root, target_is_directory=True)
        root = alias
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    csv_path = root / "prices.csv"
    csv_path.write_text("symbol,field,date,value\nIMOEX,close,2026-11-13,2800\n", encoding="utf-8")
    points, _ = read_export(csv_path, imported_at=NOW)
    assert len(points) == 1 and points[0].known_at == NOW
    assert read_export(csv_path.resolve(strict=True), imported_at=NOW)[0] == points
    parquet_path = root / "prices.parquet"
    pd.DataFrame(
        [{"symbol": "IMOEX", "field": "close", "date": "2026-11-13", "value": 2800}]
    ).to_parquet(parquet_path)
    assert read_export(parquet_path, imported_at=NOW)[0][0].value == 2800
    external = tmp_path / "external.csv"
    external.write_text(csv_path.read_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="inside guarded MI_DATA_ROOT"):
        read_export(external, imported_at=NOW)
    for name, destination in (("in-root-link.csv", csv_path), ("outside-link.csv", external)):
        link = root / name
        link.symlink_to(destination)
        with pytest.raises(ValueError, match="must not be a symlink"):
            read_export(link, imported_at=NOW)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "prices.csv").write_text(csv_path.read_text(), encoding="utf-8")
    escaped_dir = root / "escaped"
    escaped_dir.symlink_to(outside_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="inside guarded MI_DATA_ROOT"):
        read_export(escaped_dir / "prices.csv", imported_at=NOW)


def test_moex_daily_candles_remain_aggregate_and_are_not_main_opens():
    payload = {
        "candles": {
            "columns": ["begin", "open", "high", "low", "close", "volume"],
            "data": [["2026-11-13 00:00:00", 250, 255, 249, 254, 12000]],
        }
    }
    points, manifest = parse_moex_iss_daily(payload, symbol="SBER", retrieved_at=NOW)
    assert {point.field for point in points} == {"open", "high", "low", "close", "volume"}
    assert all(point.basis == "daily_aggregate" for point in points)
    assert manifest["main_open_certified"] is False
    assert "corporate_action_basis_unavailable" in manifest["adjusted_open"]
    with pytest.raises(MarketDataError, match="missing candles"):
        parse_moex_iss_daily({}, symbol="SBER", retrieved_at=NOW)


@pytest.mark.parametrize("date_column", ["date", "as_of"])
@pytest.mark.parametrize("wide", [False, True])
def test_parquet_datetime64_daily_dates_match_iss_clock(tmp_path, monkeypatch, date_column, wide):
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    row = {"symbol": "SBER", date_column: pd.Timestamp("2026-11-13")}
    if wide:
        row["close"] = 254
    else:
        row.update(field="close", value=254, basis="daily_aggregate", session="daily_aggregate")
    path = tmp_path / "prices_all.parquet"
    frame = pd.DataFrame([row])
    frame[date_column] = frame[date_column].astype("datetime64[ns]")
    assert str(frame[date_column].dtype) == "datetime64[ns]"
    frame.to_parquet(path)
    imported, manifest = read_export(path, imported_at=NOW)
    iss, iss_manifest = parse_moex_iss_daily(
        {"candles": {"columns": ["begin", "close"], "data": [["2026-11-13", 254]]}},
        symbol="SBER",
        retrieved_at=NOW,
    )
    assert imported[0].as_of == iss[0].as_of == datetime(2026, 11, 12, 21, tzinfo=UTC)
    assert manifest["daily_bar_clock"] == iss_manifest["daily_bar_clock"]
    row[date_column] = "2026-11-13"
    assert parse_export_rows([row], imported_at=NOW)[0][0].as_of == imported[0].as_of


def test_cbr_fixings_keep_explicit_effective_interval_and_unknown_publication():
    valid_until = datetime(2026, 11, 16, tzinfo=UTC)
    points, manifest = parse_cbr_xml(CBR_XML, retrieved_at=NOW, valid_until=valid_until)
    assert {point.symbol for point in points} == {"USD/RUB", "CNY/RUB"}
    cny = next(point for point in points if point.symbol == "CNY/RUB")
    assert cny.value == pytest.approx(11.05)
    assert cny.as_of == datetime(2026, 11, 13, 21, tzinfo=UTC)  # effective date in Europe/Moscow
    assert cny.valid_until == valid_until
    assert cny.published_at is None
    assert cny.basis == "reference_fixing" and cny.session == "reference_fx"
    assert "never used as publication time" in manifest["published_at"]
    published = datetime(2026, 11, 14, 8, tzinfo=UTC)
    with_publication, _ = parse_cbr_xml(
        CBR_XML, retrieved_at=NOW, valid_until=valid_until, published_at=published
    )
    assert all(point.published_at == published for point in with_publication)
    with pytest.raises(ValueError, match="valid_until"):
        parse_cbr_xml(CBR_XML, retrieved_at=NOW, valid_until=datetime(2026, 11, 13, tzinfo=UTC))
    with pytest.raises(ValueError, match="explicit valid_until"):
        parse_cbr_xml(CBR_XML, retrieved_at=NOW)
    with pytest.raises(MarketDataError, match="nominal and value must be finite"):
        parse_cbr_xml(
            CBR_XML.replace(b"<Nominal>10</Nominal>", b"<Nominal>0</Nominal>"),
            retrieved_at=NOW,
            valid_until=valid_until,
        )


def test_ofz_yields_have_explicit_percentage_point_units_and_keep_negative_values():
    payload = {
        "history": {
            "columns": ["TRADEDATE", "BOARDID", "YIELDATWAP"],
            "data": [["2026-11-13", "TQOB", -0.25]],
        }
    }
    points, manifest = parse_moex_iss_ofz_yields(payload, symbol="SU26238RMFS4", retrieved_at=NOW)
    assert points[0].field == "yield" and points[0].value == -0.25
    assert points[0].unit == manifest["unit"] == "percentage_points"
    assert points[0].basis == manifest["basis"] == "daily_yield_at_wap"


@pytest.fixture
def multiboard_ofz_history():
    return {
        "history": {
            "columns": ["TRADEDATE", "BOARDID", "YIELDATWAP", "YIELDCLOSE"],
            "data": [
                ["2026-11-11", "TQOB", 14.1, 14.2],
                ["2026-11-11", "PACT", 30.0, 31.0],
                ["2026-11-11", "PSOB", 32.0, 33.0],
                ["2026-11-12", "PACT", 34.0, 35.0],
                ["2026-11-13", "TQOB", None, 14.3],
            ],
        }
    }


def test_ofz_filters_boards_and_never_falls_back_between_yield_bases(multiboard_ofz_history):
    points, manifest = parse_moex_iss_ofz_yields(
        multiboard_ofz_history, symbol="SU26238RMFS4", retrieved_at=NOW
    )
    assert [point.value for point in points] == [14.1]
    assert manifest["board"] == "TQOB"
    assert manifest["source_field"] == "YIELDATWAP"
    closing, closing_manifest = parse_moex_iss_ofz_yields(
        multiboard_ofz_history,
        symbol="SU26238RMFS4",
        retrieved_at=NOW,
        yield_column="YIELDCLOSE",
    )
    assert [point.value for point in closing] == [14.2, 14.3]
    assert closing_manifest["source_field"] == "YIELDCLOSE"
    assert all(
        point.basis == closing_manifest["basis"] == "daily_yield_at_close" for point in closing
    )
    offbook, offbook_manifest = parse_moex_iss_ofz_yields(
        multiboard_ofz_history, symbol="SU26238RMFS4", retrieved_at=NOW, board="PACT"
    )
    assert [point.value for point in offbook] == [30.0, 34.0]
    assert offbook_manifest["board"] == "PACT"


@pytest.mark.parametrize("column", ["BOARDID", "YIELDATWAP"])
def test_ofz_requires_board_and_selected_yield_column(column):
    columns = [name for name in ["TRADEDATE", "BOARDID", "YIELDATWAP"] if name != column]
    with pytest.raises(MarketDataError, match=column):
        parse_moex_iss_ofz_yields(
            {"history": {"columns": columns, "data": []}},
            symbol="SU26238RMFS4",
            retrieved_at=NOW,
        )


def test_calendar_manifest_certifies_only_q3a_main_opens_and_records_unsupported_history():
    current_open = PricePoint(
        "SBER",
        "adjusted_open",
        datetime(2026, 1, 5, 7, tzinfo=UTC),
        250,
        NOW,
        basis="main_open",
        session="main",
        adjustment_factor=1.0,
        adjustment_vendor="official-actions-vendor",
        adjustment_method="split-dividend-v1",
        cash_dividends_adjusted=True,
        corporate_action_coverage="splits_and_cash_dividends",
    )
    old_open = PricePoint(
        "SBER",
        "adjusted_open",
        datetime(2025, 1, 6, 7, tzinfo=UTC),
        240,
        NOW,
        basis="main_open",
        session="main",
        adjustment_factor=1.0,
        adjustment_vendor="official-actions-vendor",
        adjustment_method="split-dividend-v1",
        cash_dividends_adjusted=True,
        corporate_action_coverage="splits_and_cash_dividends",
    )
    manifest = calendar_manifest([current_open, old_open])
    assert manifest["calendar_version"] == "moex-main/2026.1"
    assert "no OFZ bond-session calendar" in manifest["calendar_scope"]
    assert manifest["certified_main_open_points_within_calendar"] == 1
    assert manifest["unsupported_history_dates"] == ["2025-01-06"]
    closed_day = PricePoint(
        "SBER",
        "adjusted_open",
        datetime(2026, 1, 7, 7, tzinfo=UTC),
        250,
        NOW,
        basis="main_open",
        session="main",
        adjustment_factor=1.0,
        adjustment_vendor="official-actions-vendor",
        adjustment_method="split-dividend-v1",
        cash_dividends_adjusted=True,
        corporate_action_coverage="splits_and_cash_dividends",
    )
    with pytest.raises(ValueError, match="do not match Q3a MOEX sessions"):
        calendar_manifest([closed_day])


def test_wide_export_can_certify_index_main_open_only_with_field_specific_basis():
    points, _ = parse_export_rows(
        [
            {
                "symbol": "IMOEX",
                "date": "2026-01-05",
                "open": 2800,
                "close": 2810,
                "asset_type": "index",
                "open_basis": "main_open",
                "open_session": "main",
            }
        ],
        imported_at=NOW,
    )
    opening = next(point for point in points if point.field == "open")
    assert opening.as_of == datetime(2026, 1, 5, 7, tzinfo=UTC)
    assert opening.basis == "main_open" and opening.session == "main"
    assert next(point for point in points if point.field == "close").basis == "daily_aggregate"


def test_http_adapters_use_mocked_transport_and_cbr_pacing():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "www.cbr.ru":
            return httpx.Response(
                200, content=CBR_XML, headers={"Last-Modified": "Sat, 14 Nov 2026 08:00:00 GMT"}
            )
        return httpx.Response(
            200,
            json={"candles": {"columns": ["begin", "open"], "data": [["2026-11-13", 250]]}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    fetcher = HttpFetcher(client, sleep=lambda _: None)
    adapter = MoexIssAdapter(fetcher, cache=None, clock=lambda: NOW)
    points, _ = adapter.daily_bars("SBER", start="2026-11-13", end="2026-11-13")
    assert points[0].value == 250
    assert "candles.json" in str(seen[0].url)
    adapter.close()

    sleeps = []
    cbr_seen = []
    clock_values = iter([0.0, 0.0])
    limiter = RateLimiter(1, clock=lambda: next(clock_values), sleep=sleeps.append)

    def cbr_handler(request: httpx.Request) -> httpx.Response:
        cbr_seen.append(request)
        return httpx.Response(
            200, content=CBR_XML, headers={"Last-Modified": "Sat, 14 Nov 2026 08:00:00 GMT"}
        )

    cbr_client = httpx.Client(transport=httpx.MockTransport(cbr_handler))
    cbr = CbrAdapter(
        HttpFetcher(cbr_client, limiter=limiter, sleep=lambda _: None),
        cache=None,
        clock=lambda: NOW,
    )
    cbr_points, _ = cbr.daily_fixings(
        date(2026, 11, 14), valid_until=datetime(2026, 11, 16, tzinfo=UTC)
    )
    assert all(point.published_at == datetime(2026, 11, 14, 8, tzinfo=UTC) for point in cbr_points)
    cbr.daily_fixings(date(2026, 11, 14), valid_until=datetime(2026, 11, 16, tzinfo=UTC))
    assert sleeps == [1]
    assert str(seen[0].url).startswith("https://iss.moex.com/iss/")
    assert str(cbr_seen[0].url).startswith(CBR_DAILY)
    assert cbr_seen[0].url.params["date_req"] == "14/11/2026"
    cbr.close()


def test_ofz_adapter_fetches_history_through_mocked_http():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert "/history/engines/stock/markets/bonds/boards/TQOB/securities/" in request.url.path
        return httpx.Response(
            200,
            json={
                "history": {
                    "columns": ["TRADEDATE", "BOARDID", "YIELDATWAP"],
                    "data": [["2026-11-13", "TQOB", 14.2]],
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = MoexIssAdapter(
        HttpFetcher(client, sleep=lambda _: None), cache=None, clock=lambda: NOW
    )
    points, _ = adapter.ofz_yields("SU26238RMFS4", start="2026-11-13", end="2026-11-13")
    assert points[0].unit == "percentage_points"
    assert "/history/engines/stock/markets/bonds/boards/TQOB/securities/SU26238RMFS4.json" in str(
        requests[0].url
    )
    adapter.close()


def test_moex_adapter_walks_all_cursor_pages_with_shared_http_fetcher():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.params.get("start") == "1":
            return httpx.Response(
                200,
                json={"candles": {"columns": ["begin", "open"], "data": [["2026-11-14", 251]]}},
            )
        return httpx.Response(
            200,
            json={
                "candles": {"columns": ["begin", "open"], "data": [["2026-11-13", 250]]},
                "candles.cursor": {
                    "columns": ["INDEX", "TOTAL", "PAGESIZE"],
                    "data": [[0, 2, 1]],
                },
            },
        )

    adapter = MoexIssAdapter(
        HttpFetcher(httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None),
        cache=None,
        clock=lambda: NOW,
    )
    points, _ = adapter.daily_bars("SBER")
    assert [point.value for point in points] == [250, 251]
    assert len(requests) == 2 and requests[1].url.params["start"] == "1"
    adapter.close()


def test_moex_adapter_walks_cursorless_offset_candle_pages():
    requests = []
    first_page = [[f"2025-01-{i % 28 + 1:02d}", float(i)] for i in range(500)]
    second_page = [[f"2026-01-{i % 28 + 1:02d}", float(i + 500)] for i in range(366)]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        rows = second_page if request.url.params.get("start") == "500" else first_page
        return httpx.Response(
            200,
            json={"candles": {"columns": ["begin", "open"], "data": rows}},
        )

    adapter = MoexIssAdapter(
        HttpFetcher(httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None),
        cache=None,
        clock=lambda: NOW,
    )
    points, _ = adapter.daily_bars("SBER", start="2024-01-01", end="2026-11-13")
    assert len(points) == 866
    assert len(requests) == 2 and requests[1].url.params["start"] == "500"
    adapter.close()


def test_moex_adapter_reuses_guarded_parquet_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr("mi.marketdata.q3b.check_data_root", lambda: tmp_path / "data")
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"candles": {"columns": ["begin", "open"], "data": [["2026-11-13", 250]]}},
        )

    adapter = MoexIssAdapter(
        HttpFetcher(httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None),
        clock=lambda: NOW,
    )
    first, _ = adapter.daily_bars("SBER")
    second, _ = adapter.daily_bars("SBER")
    assert first == second and len(requests) == 1
    cache_root = tmp_path / "data" / "cache" / "marketdata"
    assert list(cache_root.glob("*.parquet"))
    adapter.close()


def test_daily_market_metadata_and_cache_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr("mi.marketdata.q3b.check_data_root", lambda: tmp_path)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200, json={"candles": {"columns": ["begin", "close"], "data": [["2026-11-13", 2800]]}}
        )

    with MoexIssAdapter(
        HttpFetcher(httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None),
        clock=lambda: NOW,
    ) as adapter:
        keys = []
        cached = adapter._cached

        def capture_key(key, fetch):
            keys.append(key)
            return cached(key, fetch)

        monkeypatch.setattr(adapter, "_cached", capture_key)
        equity, equity_manifest = adapter.daily_bars("IMOEX", market="shares", index=False)
        index, manifest = adapter.daily_bars("IMOEX", market="index")
        assert index == adapter.daily_bars("IMOEX", market="index", index=True)[0]
        assert equity[0].asset_type == equity_manifest["instrument_kind"] == "equity"
        assert equity[0].currency == "RUB"
        assert index[0].asset_type == manifest["instrument_kind"] == "index"
        assert index[0].currency is None
        assert keys[0] != keys[1] == keys[2]
        assert "index=False" in keys[0] and "index=True" in keys[1]
        assert len(requests) == 2
        for market, flag in [("shares", True), ("index", False)]:
            with pytest.raises(ValueError, match="conflicts"):
                adapter.daily_bars("IMOEX", market=market, index=flag)
        with pytest.raises(ValueError, match="shares or index"):
            adapter.daily_bars("SU26238RMFS4", market="bonds")
        assert len(requests) == 2


def test_ofz_cache_separates_boards_and_yield_columns(
    tmp_path, monkeypatch, multiboard_ofz_history
):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr("mi.marketdata.q3b.check_data_root", lambda: tmp_path)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=multiboard_ofz_history)

    with MoexIssAdapter(
        HttpFetcher(httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None),
        clock=lambda: NOW,
    ) as adapter:
        wap, _ = adapter.ofz_yields("SU26238RMFS4")
        close, _ = adapter.ofz_yields("SU26238RMFS4", yield_column="YIELDCLOSE")
        pact, _ = adapter.ofz_yields("SU26238RMFS4", board="PACT")
        assert [point.value for point in wap] == [14.1]
        assert [point.value for point in close] == [14.2, 14.3]
        assert [point.value for point in pact] == [30.0, 34.0]
        assert adapter.ofz_yields("SU26238RMFS4")[0] == wap
        assert len(requests) == 3
        assert "/boards/PACT/" in requests[2].url.path


def test_moex_cli_rejects_bonds_before_fetch_or_store(monkeypatch):
    from typer.testing import CliRunner

    def unexpected(*args, **kwargs):
        pytest.fail("bonds must be rejected before data-root checks, HTTP or storage")

    monkeypatch.setattr("mi.core.guard.check_data_root", unexpected)
    monkeypatch.setattr("mi.marketdata.cli._store", unexpected)
    result = CliRunner().invoke(marketdata_app, ["moex", "SU26238RMFS4", "--market", "bonds"])
    assert result.exit_code == 2
    assert "shares or index" in result.output


@pytest.mark.parametrize("adapter_kind", ["moex", "cbr"])
def test_q3b_default_cache_checks_data_root_before_fetch_or_cache_io(
    adapter_kind, tmp_path, monkeypatch
):
    from mi.core.guard import DataRootError

    root = tmp_path / "rejected-root"
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setattr(
        "mi.marketdata.q3b.check_data_root",
        lambda: (_ for _ in ()).throw(DataRootError("guard rejected root")),
    )
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if adapter_kind == "moex":
            return httpx.Response(
                200,
                json={"candles": {"columns": ["begin", "open"], "data": [["2026-11-13", 250]]}},
            )
        return httpx.Response(200, content=CBR_XML)

    fetcher = HttpFetcher(
        httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None
    )
    adapter = MoexIssAdapter(fetcher) if adapter_kind == "moex" else CbrAdapter(fetcher)
    try:
        with pytest.raises(DataRootError, match="guard rejected root"):
            if adapter_kind == "moex":
                adapter.daily_bars("SBER")
            else:
                adapter.daily_fixings(
                    date(2026, 11, 14), valid_until=datetime(2026, 11, 16, tzinfo=UTC)
                )
        assert requests == []
        assert not root.exists()
    finally:
        adapter.close()


def test_cbr_history_fetches_only_explicit_fixing_dates_and_requires_interval_map():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=CBR_XML)

    adapter = CbrAdapter(
        HttpFetcher(httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None),
        cache=None,
        clock=lambda: NOW,
    )
    points, manifest = adapter.history(
        date(2026, 11, 13),
        date(2026, 11, 16),
        effective_intervals={date(2026, 11, 14): datetime(2026, 11, 16, tzinfo=UTC)},
    )
    assert len(points) == 2 and len(requests) == 1
    assert points[0].valid_until == datetime(2026, 11, 16, tzinfo=UTC)
    assert manifest["interval_source"].startswith("caller-provided")
    adapter.close()


def test_price_vintage_identity_is_not_just_cutoff():
    one = new_vintage("moex_iss", NOW, {"adjustment_manifest": "a"})
    two = new_vintage("moex_iss", NOW, {"adjustment_manifest": "a"})
    assert one.id != two.id and one.cutoff == two.cutoff


def test_marketdata_cli_exposes_all_sources_and_requires_timezone_for_cbr_interval():
    from typer.testing import CliRunner

    runner = CliRunner()
    help_result = runner.invoke(marketdata_app, ["--help"])
    assert help_result.exit_code == 0
    assert all(
        name in help_result.output for name in ("import-prices", "moex", "ofz", "cbr-fixing")
    )
    invalid = runner.invoke(
        marketdata_app,
        ["cbr-fixing", "2026-11-13", "--valid-until", "2026-11-16T00:00:00"],
    )
    assert invalid.exit_code != 0 and "timezone" in invalid.output


def test_store_emits_backfill_range_after_session_commit(tmp_path, monkeypatch, capsys):
    import json
    from datetime import date

    from sqlalchemy import Date, Integer, create_engine
    from sqlalchemy.orm import DeclarativeBase, mapped_column

    class Base(DeclarativeBase):
        pass

    class Checkpoint(Base):
        __tablename__ = "checkpoint_for_cli_regression"
        id = mapped_column(Integer, primary_key=True)
        date_from = mapped_column(Date)
        date_to = mapped_column(Date)

    engine = create_engine(f"sqlite:///{tmp_path / 'cli-regression.sqlite'}")
    Base.metadata.create_all(engine)

    def add_checkpoint(session, **_kwargs):
        checkpoint = Checkpoint(date_from=date(2026, 11, 13), date_to=date(2026, 11, 14))
        session.add(checkpoint)
        return checkpoint

    monkeypatch.setattr("mi.core.guard.check_data_root", lambda *_args, **_kwargs: tmp_path)
    settings = type("SettingsStub", (), {"require_pg_dsn": lambda self: "unused"})()
    monkeypatch.setattr("mi.core.settings.get_settings", lambda: settings)
    monkeypatch.setattr("mi.db.engine.make_engine", lambda _dsn: engine)
    monkeypatch.setattr("mi.marketdata.q3b.new_vintage", new_vintage)
    monkeypatch.setattr("mi.marketdata.q3b.persist_prices", lambda *_args, **_kwargs: 1)
    monkeypatch.setattr("mi.marketdata.q3b.record_backfill_range", add_checkpoint)

    from mi.marketdata.cli import _store

    point = PricePoint("SBER", "close", NOW, 250.0, NOW)
    assert _store([point], "moex_iss", {}) == 1
    response = json.loads(capsys.readouterr().out)
    assert response["backfill_range"] == ["2026-11-13", "2026-11-14"]
    engine.dispose()
