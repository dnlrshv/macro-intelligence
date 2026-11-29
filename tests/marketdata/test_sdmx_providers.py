from functools import partial

import httpx
import pandas as pd
import pytest
from conftest import NOW, fixture_json, fixture_text

from mi.marketdata import EcbAdapter, ImfAdapter, MarketDataError, OecdAdapter, SnbAdapter
from mi.marketdata.frames import MACRO_COLUMNS, macro_frame
from mi.marketdata.periods import parse_period


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024", "2024-01-01"),
        ("2024-03", "2024-03-01"),
        ("2024-M03", "2024-03-01"),
        ("2024-Q2", "2024-04-01"),
        ("2024-S2", "2024-07-01"),
        ("2024-W05", "2024-01-29"),
        ("2024-03-15", "2024-03-15"),
    ],
)
def test_parse_period(text, expected):
    assert parse_period(text) == pd.Timestamp(expected)


def test_parse_period_rejects_garbage():
    with pytest.raises(MarketDataError):
        parse_period("March 2024")


def check_macro(df, source):
    assert list(df.columns) == MACRO_COLUMNS and len(df) > 0
    assert set(df["source"]) == {source}
    assert (df["known_at"] == NOW).all()  # retrieval time, not publication time
    assert df["value"].notna().all()


def test_ecb(net, clock):
    n = net(lambda r: httpx.Response(200, text=fixture_text("ecb_exr_usd.csv")))
    df = EcbAdapter(n.fetcher, clock=clock).series(
        "EXR", "D.USD.EUR.SP00.A", "2025-01-02", "2025-01-08"
    )
    check_macro(df, "ecb")
    assert set(df["series_id"]) == {"EXR.D.USD.EUR.SP00.A"}
    assert df["value"].iloc[0] == pytest.approx(1.0321)
    assert df["as_of"].iloc[0] == pd.Timestamp("2025-01-02")
    req = n.requests[0]
    assert req.url.path.endswith("/EXR/D.USD.EUR.SP00.A")
    assert req.url.params["startPeriod"] == "2025-01-02" and req.url.params["format"] == "csvdata"


def test_oecd(net, clock):
    n = net(lambda r: httpx.Response(200, text=fixture_text("oecd_cli_usa.csv")))
    flow = "OECD.SDD.STES,DSD_STES@DF_CLI"
    df = OecdAdapter(n.fetcher, clock=clock).dataset(
        flow, "USA.M.LI...AA...H", "2024-01", "2024-03"
    )
    check_macro(df, "oecd")
    assert len(df) == 3 and df["as_of"].is_monotonic_increasing
    assert set(df["series_id"]) == {f"{flow}/USA.M.LI.IX._Z.AA.IX._Z.H"}
    assert df["value"].tolist() == pytest.approx([99.09195, 99.19873, 99.28094])
    assert n.requests[0].url.params["format"] == "csvfile"


def test_snb(net, clock):
    n = net(lambda r: httpx.Response(200, text=fixture_text("snb_devkum.csv")))
    df = SnbAdapter(n.fetcher, clock=clock).cube("devkum", "2025-01", "2025-02")
    check_macro(df, "snb")
    assert set(df["series_id"]) == {"devkum/M0/EUR1", "devkum/M0/USD1"}
    eur = df[df["series_id"] == "devkum/M0/EUR1"]
    assert eur["value"].tolist() == [0.94162, 0.94114]
    assert eur["as_of"].tolist() == [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01")]
    assert n.requests[0].url.params["fromDate"] == "2025-01"


def test_snb_without_header_raises(net, clock):
    n = net(lambda r: httpx.Response(200, text="<html>oops</html>"))
    with pytest.raises(MarketDataError):
        SnbAdapter(n.fetcher, clock=clock).cube("devkum")


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ('"2025-03";"M0";"EUR1"', "malformed row"),
        ('"2025-03";"M0";"EUR1";"0.93";"0.1"', "malformed row"),
        ("2025-03,M0,EUR1,0.93", "malformed row"),
        ('"March 2025";"M0";"EUR1";', "period"),  # bad period on a row without a value
    ],
    ids=["too-few-fields", "too-many-fields", "wrong-delimiter", "bad-period-no-value"],
)
@pytest.mark.parametrize("valid_rows", [True, False], ids=["partial", "empty"])
def test_snb_malformed_row_raises_instead_of_being_dropped(net, clock, row, match, valid_rows):
    body = fixture_text("snb_devkum.csv") if valid_rows else '"Date";"D0";"D1";"Value"\n'
    n = net(lambda r: httpx.Response(200, text=f"{body}{row}\n"))
    with pytest.raises(MarketDataError, match=match):
        SnbAdapter(n.fetcher, clock=clock).cube("devkum")


def test_snb_skips_blank_lines_and_missing_values(net, clock):
    # live SNB writes a missing observation as an empty last field: "1998-11";"M0";"EUR1";
    text = fixture_text("snb_devkum.csv") + '"2025-03";"M0";"EUR1";\n\n  \n'
    n = net(lambda r: httpx.Response(200, text=text))
    df = SnbAdapter(n.fetcher, clock=clock).cube("devkum")
    check_macro(df, "snb")
    assert len(df) == 4


@pytest.mark.parametrize("provider", ["ecb", "oecd", "snb"])
@pytest.mark.parametrize("value", ["not-a-number", "N/A", "nan"])
@pytest.mark.parametrize("valid_rows", [True, False], ids=["partial", "all-corrupt"])
def test_malformed_macro_value_raises_and_is_not_cached(
    net, clock, data_root, provider, value, valid_rows
):
    if provider == "snb":
        body = '"Date";"D0";"D1";"Value"\n'
        if valid_rows:
            body += '"2025-01";"M0";"EUR1";"0.94"\n'
        body += f'"2025-02";"M0";"EUR1";"{value}"\n'
    else:
        body = "KEY,TIME_PERIOD,OBS_VALUE\n"
        if valid_rows:
            body += "key,2025-01,0.94\n"
        body += f"key,2025-02,{value}\n"
    n = net(lambda r: httpx.Response(200, text=body))
    if provider == "ecb":
        a = EcbAdapter(n.fetcher, clock=clock)
        fetch = partial(a.series, "EXR", "key")
    elif provider == "oecd":
        a = OecdAdapter(n.fetcher, clock=clock)
        fetch = partial(a.dataset, "flow", "key")
    else:
        a = SnbAdapter(n.fetcher, clock=clock)
        fetch = partial(a.cube, "devkum")
    for _ in range(2):
        with pytest.raises(MarketDataError, match="invalid macro value"):
            fetch()
    assert len(n.requests) == 2
    assert not list((data_root / "cache" / "marketdata").glob("*.parquet"))


@pytest.mark.parametrize("source", ["ecb", "oecd"])
@pytest.mark.parametrize("missing", ["", "NaN", "#N/A"])
def test_sdmx_csv_skips_explicit_missing_values(source, missing):
    from mi.marketdata.periods import parse_sdmx_csv

    body = f"KEY,TIME_PERIOD,OBS_VALUE\nkey,2025-01,0.94\nkey,2025-02,{missing}\n"
    df = parse_sdmx_csv(body, source=source, known_at=NOW)
    check_macro(df, source)
    assert df["value"].tolist() == [0.94]
    assert df["as_of"].tolist() == [pd.Timestamp("2025-01-01")]


def test_macro_frame_rejects_numeric_corruption():
    with pytest.raises(MarketDataError, match="invalid macro value"):
        macro_frame(
            [
                {
                    "series_id": "test",
                    "as_of": "2025-01",
                    "value": "not-a-number",
                    "known_at": NOW,
                    "source": "test",
                }
            ]
        )


def test_imf_sdmx(net, clock):
    n = net(lambda r: httpx.Response(200, text=fixture_text("imf_cpi_usa.xml")))
    df = ImfAdapter(n.fetcher, clock=clock).series(
        "IMF.STA,CPI", "USA.CPI.CP01.IX.M", "2024-01", "2024-03"
    )
    check_macro(df, "imf")
    assert set(df["series_id"]) == {"IMF.STA,CPI/USA.CPI.CP01.IX.M"}
    assert df["as_of"].tolist() == list(pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]))
    assert df["value"].iloc[0] == pytest.approx(141.3164521681257)


def _reordered_imf_xml() -> str:
    # attribute order is not significant in XML: non-dimension attributes may come first
    text = fixture_text("imf_cpi_usa.xml")
    moved = text.replace(' ACCESS_SHARING_LEVEL="PUBLIC_OPEN" SECURITY', " SECURITY", 1)
    assert moved != text
    return moved.replace(
        '<Series COUNTRY="USA"', '<Series ACCESS_SHARING_LEVEL="PUBLIC_OPEN" COUNTRY="USA"', 1
    )


def test_imf_sdmx_selects_dimensions_by_name(net, clock):
    n = net(lambda r: httpx.Response(200, text=_reordered_imf_xml()))
    dims = ["COUNTRY", "INDEX_TYPE", "COICOP_1999", "TYPE_OF_TRANSFORMATION", "FREQUENCY"]
    df = ImfAdapter(n.fetcher, clock=clock).series(
        "IMF.STA,CPI", "USA.CPI.CP01.IX.M", dimensions=dims
    )
    assert set(df["series_id"]) == {"IMF.STA,CPI/USA.CPI.CP01.IX.M"}


def test_imf_sdmx_reordered_attributes_without_names_raise_not_corrupt(net, clock):
    n = net(lambda r: httpx.Response(200, text=_reordered_imf_xml()))
    with pytest.raises(MarketDataError, match="dimensions="):
        ImfAdapter(n.fetcher, clock=clock).series("IMF.STA,CPI", "USA.CPI.CP01.IX.M")


def test_imf_datamapper_non_json_raises_market_data_error(net, clock):
    n = net(lambda r: httpx.Response(200, text="<html>x</html>"))
    with pytest.raises(MarketDataError, match="not JSON"):
        ImfAdapter(n.fetcher, clock=clock).datamapper("NGDP_RPCH")


def test_imf_invalid_xml(net, clock):
    n = net(lambda r: httpx.Response(200, text="{not xml"))
    with pytest.raises(MarketDataError):
        ImfAdapter(n.fetcher, clock=clock).series("IMF.STA,CPI", "USA.CPI.CP01.IX.M")


def test_imf_datamapper(net, clock):
    n = net(lambda r: httpx.Response(200, json=fixture_json("imf_datamapper_ngdp.json")))
    a = ImfAdapter(n.fetcher, clock=clock)
    df = a.datamapper("NGDP_RPCH", ["USA"])
    check_macro(df, "imf")
    assert set(df["series_id"]) == {"NGDP_RPCH/USA"}
    assert df["value"].tolist() == [2.9, 3.0, 2.3]
    assert len(a.datamapper("NGDP_RPCH")) == 6


@pytest.mark.parametrize("body", ["", "  \n"])
def test_parse_sdmx_csv_empty_body_returns_empty_macro_frame(body):
    from mi.marketdata.periods import parse_sdmx_csv

    df = parse_sdmx_csv(body, source="ecb", known_at=NOW)
    assert df.empty and list(df.columns) == MACRO_COLUMNS
