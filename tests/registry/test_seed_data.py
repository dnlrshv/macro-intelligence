"""Tracked YAML coverage for the P2 registry scope."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

SEEDS = Path(__file__).parents[2] / "registry"


def read(name: str) -> list[dict]:
    return yaml.safe_load((SEEDS / name).read_text(encoding="utf-8"))


def test_people_and_institutions_seed_anchor_voices_and_affiliation_history() -> None:
    people = {row["slug"]: row for row in read("people.yaml")}
    institutions = {row["slug"]: row for row in read("institutions.yaml")}
    assert len(people) >= 30
    assert len(institutions) >= 30
    assert (
        "jim-reid" in people
        and people["jim-reid"]["affiliations"][0]["institution"] == "deutsche-bank"
    )
    assert "crimson-team" in people
    assert any(
        "CIO" in row["name"] or "Strategist" in row["affiliations"][0]["role"]
        for row in people.values()
    )
    jeff_affiliations = people["jeff-currie"]["affiliations"]
    assert [row["institution"] for row in jeff_affiliations] == ["goldman-sachs", "carlyle-group"]
    assert (
        "federal-reserve" in institutions
        and institutions["federal-reserve"]["kind"] == "central_bank"
    )
    assert "blackrock" in institutions and institutions["blackrock"]["kind"] == "asset_manager"
    assert "imf" in institutions and "oecd" in institutions


def test_target_seed_scope_has_required_measurement_metadata_and_major_classes() -> None:
    targets = read("targets.yaml")
    assert 150 <= len(targets) <= 260
    assert all(
        row.get("sign_convention") and row.get("unit") and row.get("reference_period")
        for row in targets
    )
    target_ids = {row["id"] for row in targets}
    assert {"US.POLICY_RATE", "US.CPI.YOY", "US.GDP.QOQ", "US.UNEMPLOYMENT"} <= target_ids
    assert {"US.GOVT_YIELD.2Y", "US.GOVT_YIELD.10Y", "FX.USDRUB", "FX.EURCHF"} <= target_ids
    assert {"CMDTY.BRENT", "CMDTY.WTI", "CMDTY.GOLD", "CMDTY.COPPER", "CMDTY.NATGAS"} <= target_ids
    assert any(row["kind"] == "sector" for row in targets)
    assert len({row["region"] for row in targets if row["kind"] == "macro"}) >= 25


def test_series_bindings_cover_existing_provider_families_and_total_return_proxies() -> None:
    bindings = read("series_bindings.yaml")
    vendors = {row["vendor"] for row in bindings}
    assert {"fred", "yahoo", "stooq", "ecb", "snb"} <= vendors
    sector_rows = [row for row in bindings if row["target_id"].startswith("SECTOR.GICS.")]
    assert len(sector_rows) == 11
    assert all(row["calc"] == "total_return" for row in sector_rows)
    assert any(row["vendor"] == "yahoo" and row["calc"] == "total_return" for row in bindings)
    by_target = {row["target_id"]: row for row in bindings if row["vendor"] == "yahoo"}
    assert by_target["INDEX.SPX"]["symbol"] == "SPY"
    assert by_target["CMDTY.GOLD"]["symbol"] == "GLD"
    assert "total-return proxy" in by_target["CMDTY.GOLD"]["notes"]


def test_ru_registry_seed_has_dated_renames_classes_market_benchmarks_and_aliases() -> None:
    from mi.registry.moex import read_csv

    rows = read_csv(SEEDS / "moex_securities.csv")
    by_symbol = {row["symbol"]: row for row in rows}
    assert by_symbol["ALRS"]["target_id"] == "EQ.MOEX.ALRS"
    assert {"SBER", "SBERP", "YNDX", "YDEX", "TCSG", "T", "POLY"} <= set(by_symbol)
    assert by_symbol["YNDX"]["target_id"] == by_symbol["YDEX"]["target_id"]
    assert by_symbol["YNDX"]["valid_to"] == "2024-07-09"
    assert by_symbol["YDEX"]["valid_from"] == "2024-07-24"
    assert by_symbol["TCSG"]["target_id"] == by_symbol["T"]["target_id"]
    assert by_symbol["TCSG"]["valid_to"] == "2024-11-27"
    assert by_symbol["T"]["valid_from"] == "2024-11-28"
    assert "SOLID" not in by_symbol
    assert by_symbol["POLY"]["valid_to"] == "2024-09-25"
    assert by_symbol["POLY"]["isin"] == "JE00B6T5S470"
    assert by_symbol["POLY"]["status"] == "delisted"
    targets = {row["id"]: row for row in read("targets.yaml")}
    assert {"INDEX.IMOEX", "INDEX.MCFTR", "FX.CNYRUB", "RU.GOVT_YIELD.10Y"} <= set(targets)
    assert targets["EQ.MOEX.SBER.ISSUER"]["meta"]["issuer_vs_security"] == "issuer"


def test_historical_moex_fixture_securities_are_kept_in_the_reference_seed() -> None:
    from mi.registry.moex import read_csv

    fixture = json.loads(
        (Path(__file__).parent / "fixtures/moex_historical_securities.json").read_text()
    )
    by_symbol = {row["symbol"]: row for row in read_csv(SEEDS / "moex_securities.csv")}
    for historical in fixture:
        row = by_symbol[historical["symbol"]]
        assert row["target_id"] == historical["target_id"]
        assert row["isin"] == historical["isin"]
        assert row["valid_from"] == historical["valid_from"]
        assert row["valid_to"] == historical["valid_to"]
        assert row["status"] == historical["status"]


def test_registry_coverage_reports_include_delisted_and_renamed_reference_rows() -> None:
    from mi.registry.moex import coverage_report, read_csv

    report = coverage_report()
    rows = read_csv()
    assert report["securities"] == len(rows)
    assert report["open_bindings"] == sum(not row["valid_to"] for row in rows)
    assert report["dated_or_delisted"] >= 5
    assert all(item["present"] for item in report["required_symbols"].values())
    assert report["required_symbols"]["YNDX"]["status"] == "renamed"
    assert report["required_symbols"]["YNDX"]["valid_to"] == "2024-07-09"
    assert report["required_symbols"]["TCSG"]["status"] == "renamed"
    assert report["required_symbols"]["POLY"]["status"] == "delisted"
