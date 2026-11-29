from __future__ import annotations

import csv
import json
from pathlib import Path

import httpx
import pytest

from mi.registry.moex import (
    ISS_BASE,
    ISS_REFERENCE_ENDPOINTS,
    fetch_moex_reference,
    merge_reference_rows,
    read_csv,
    write_csv,
)


def test_iss_builder_uses_documented_reference_endpoints_and_paginates_offline(
    tmp_path, monkeypatch
) -> None:
    calls: list[str] = []

    def fixture_get(url: str):
        calls.append(url)
        if url.endswith("start=100"):
            return {
                "securities": {
                    "columns": ["SECID", "SHORTNAME", "NAME", "ISIN", "TYPE"],
                    "data": [["S100", "Short 100", "Security 100", "", "common_share"]],
                },
                "marketdata": {"columns": ["SECID", "BOARDID"], "data": []},
            }
        if url.endswith("start=0"):
            return {
                "securities": {
                    "columns": ["SECID", "SHORTNAME", "NAME", "ISIN", "TYPE"],
                    "data": [
                        [f"S{i:03}", f"Short {i}", f"Security {i}", "", "common_share"]
                        for i in range(100)
                    ],
                },
                "marketdata": {"columns": ["SECID", "BOARDID"], "data": []},
            }
        return {
            "securities": {
                "columns": ["SECID", "SHORTNAME", "NAME", "ISIN", "TYPE"],
                "data": [],
            },
            "marketdata": {"columns": ["SECID", "BOARDID"], "data": []},
        }

    rows = fetch_moex_reference(get_json=fixture_get)
    assert len(rows) == 101
    assert rows[0]["symbol"] == "S000"
    assert len(calls) == 2
    assert all(call.startswith(ISS_BASE) for call in calls)
    assert all(any(endpoint in call for endpoint in ISS_REFERENCE_ENDPOINTS) for call in calls)
    assert all("?iss.meta=off&iss.only=securities&limit=100&start=" in call for call in calls)

    monkeypatch.setattr("mi.registry.moex.check_data_root", lambda: tmp_path.resolve())
    path = write_csv(rows, tmp_path / "registry.csv")
    loaded = read_csv(path)
    assert loaded == rows
    with path.open(encoding="utf-8", newline="") as stream:
        assert next(csv.reader(stream))[0:2] == ["target_id", "symbol"]


def test_write_csv_rejects_destination_outside_guarded_data_root(tmp_path, monkeypatch) -> None:
    from mi.core.guard import DataRootError

    data_root = tmp_path / "guarded"
    data_root.mkdir()
    destination = tmp_path / "outside.csv"
    monkeypatch.setattr("mi.registry.moex.check_data_root", lambda: data_root.resolve())

    with pytest.raises(DataRootError, match="inside MI_DATA_ROOT"):
        write_csv([], destination)
    assert not destination.exists()


def test_builder_does_not_make_network_calls_when_fixture_provider_is_injected() -> None:
    calls = []

    def fixture_get(url: str):
        calls.append(url)
        return {
            "securities": {
                "columns": ["SECID", "SHORTNAME", "NAME"],
                "data": [["SBER", "Sberbank", "Sberbank ordinary"]],
            },
            "marketdata": {"columns": ["SECID", "BOARDID"], "data": []},
        }

    result = fetch_moex_reference(get_json=fixture_get)
    assert len(result) == 1 and result[0]["symbol"] == "SBER"
    assert len(calls) == 1


def test_builder_retries_transient_iss_errors_with_bounded_backoff() -> None:
    calls = []
    delays = []

    def fixture_get(url: str):
        calls.append(url)
        if len(calls) < 3:
            raise httpx.ReadTimeout("temporary ISS timeout")
        return {
            "securities": {
                "columns": ["SECID", "SHORTNAME", "NAME", "SECTYPE"],
                "data": [["SBER", "Сбербанк", "Сбербанк ао", "1"]],
            }
        }

    rows = fetch_moex_reference(get_json=fixture_get, sleep=delays.append)
    assert len(rows) == 1 and rows[0]["type"] == "common_share"
    assert len(calls) == 3
    assert delays == [0.5, 1.0]


def test_builder_excludes_funds_from_market_shares_reference() -> None:
    rows = fetch_moex_reference(
        get_json=lambda _: {
            "securities": {
                "columns": ["SECID", "SHORTNAME", "SECNAME", "SECTYPE", "BOARDID", "STATUS"],
                "data": [
                    ["SBER", "Сбербанк", "Сбербанк ао", "1", "TQBR", "A"],
                    ["AKGD", "БПИФ золото", "Фонд золота", "J", "TQTF", "A"],
                ],
            }
        }
    )
    assert [row["symbol"] for row in rows] == ["SBER"]
    assert rows[0]["primary_board"] == ""


def test_builder_rejects_iss_success_payload_without_securities_block() -> None:
    calls = []

    def malformed(_: str):
        calls.append(1)
        return {"error": "bad reference response"}

    with pytest.raises(ValueError, match="missing the 'securities' block"):
        fetch_moex_reference(get_json=malformed, sleep=lambda _: None)
    assert len(calls) == 1


def test_builder_rejects_non_object_iss_response() -> None:
    with pytest.raises(ValueError, match="must be a JSON object"):
        fetch_moex_reference(get_json=lambda _: [], sleep=lambda _: None)


def test_historical_source_fixture_covers_securities_missing_from_current_snapshot() -> None:
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/moex_historical_securities.json").read_text(
            encoding="utf-8"
        )
    )
    assert {row["symbol"] for row in fixture} == {"DSKY", "HHRU", "QIWI"}
    assert {row["symbol"]: row["target_id"] for row in fixture} == {
        "DSKY": "EQ.MOEX.DSKY",
        "HHRU": "EQ.MOEX.HEAD",
        "QIWI": "EQ.MOEX.QIWI",
    }
    assert all(row["sources"] for row in fixture)


def test_builder_paginates_raw_rows_before_applying_equity_filter() -> None:
    calls = []

    def fixture_get(url: str):
        calls.append(url)
        if url.endswith("start=0"):
            data = [[f"F{i:03}", f"Fund {i}", "Fund", "J"] for i in range(100)]
        else:
            data = [["SBER", "Сбербанк", "Сбербанк ао", "1"]]
        return {
            "securities": {
                "columns": ["SECID", "SHORTNAME", "SECNAME", "SECTYPE"],
                "data": data,
            }
        }

    rows = fetch_moex_reference(get_json=fixture_get)
    assert [row["symbol"] for row in rows] == ["SBER"]
    assert len(calls) == 2


def test_refresh_merge_preserves_curated_historical_bindings_and_aliases() -> None:
    current = {
        "target_id": "EQ.MOEX.YDEX",
        "symbol": "YDEX",
        "name": "Yandex",
        "shortname": "Yandex",
        "isin": "RU000A107T19",
        "type": "common_share",
        "primary_board": "TQBR",
        "status": "active",
        "valid_from": "",
        "valid_to": "",
        "aliases": "Яндекс",
    }
    historical = dict(
        current,
        symbol="YNDX",
        target_id="EQ.MOEX.YDEX",
        valid_from="2014-06-04",
        valid_to="2024-07-09",
        aliases="Яндекс;Yandex NV",
        status="renamed",
    )
    merged = merge_reference_rows([current], [current, historical])
    assert len(merged) == 2
    old = next(row for row in merged if row["symbol"] == "YNDX")
    assert old["valid_to"] == "2024-07-09"
    assert old["status"] == "renamed"
    assert "Yandex NV" in old["aliases"]
