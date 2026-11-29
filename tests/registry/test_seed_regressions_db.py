"""Regressions for reviewed MOEX history, share classes and seed sync."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.annotation.store import _resolve_target_candidate
from mi.db.models import SeriesBinding, Target
from mi.edisclosure import resolve_disclosure_entity
from mi.registry.loader import DEFAULT_REGISTRY_DIR, load_registry
from mi.registry.matching import resolve_target_name
from mi.registry.moex import merge_reference_rows, read_csv, write_csv


@pytest.fixture(scope="module")
def seeded_registry(engine):
    load_registry(engine)
    return engine


def test_seed_isins_have_valid_iso6166_check_digits() -> None:
    for row in read_csv():
        isin = row["isin"]
        if not isin:
            continue
        assert len(isin) == 12, row["symbol"]
        digits = "".join(str(int(char, 36)) for char in isin)
        total = 0
        for index, digit in enumerate(reversed(digits)):
            value = int(digit) * (2 if index % 2 else 1)
            total += value // 10 + value % 10
        assert total % 10 == 0, (row["symbol"], isin)
    by_symbol = {row["symbol"]: row for row in read_csv()}
    assert by_symbol["FIVE"]["isin"] == "US98387E2054"
    assert by_symbol["FIVE"]["type"] == "depositary_receipt"
    assert by_symbol["POLY"]["isin"] == "JE00B6T5S470"


def test_reviewed_seed_corrections_match_sources_and_have_normalized_statuses() -> None:
    expected = json.loads(
        (Path(__file__).parent / "fixtures/moex_reviewed_corrections.json").read_text()
    )
    # Read raw CSV so runtime normalization cannot hide unnormalized source data.
    with (DEFAULT_REGISTRY_DIR / "moex_securities.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["status"] for row in rows} <= {"active", "not_traded", "renamed", "delisted"}
    by_window = {(row["symbol"], row["valid_from"]): row for row in rows}
    for correction in expected:
        assert correction["sources"]
        for field, value in correction.items():
            if field != "sources":
                assert by_window[(correction["symbol"], correction["valid_from"])][field] == value


@pytest.mark.db
@pytest.mark.parametrize(
    ("symbol", "on", "target_id"),
    [
        ("FIVE", date(2018, 1, 31), None),
        ("FIVE", date(2018, 2, 1), "EQ.MOEX.X5"),
        ("FIVE", date(2024, 4, 4), "EQ.MOEX.X5"),
        ("FIVE", date(2024, 4, 5), None),
        ("FIVE", date(2025, 6, 1), None),
        ("FIVE", None, None),
        ("X5", date(2023, 5, 1), None),
        ("X5", date(2025, 1, 8), None),
        ("X5", date(2025, 1, 9), "EQ.MOEX.X5"),
        ("HHRU", date(2020, 9, 24), None),
        ("HHRU", date(2020, 9, 25), "EQ.MOEX.HEAD"),
        ("HHRU", date(2024, 8, 9), "EQ.MOEX.HEAD"),
        ("HHRU", date(2024, 8, 10), None),
        ("HEAD", date(2023, 5, 1), None),
        ("HEAD", date(2024, 9, 25), None),
        ("HEAD", date(2024, 9, 26), "EQ.MOEX.HEAD"),
    ],
)
def test_corrected_historical_symbols_use_one_canonical_target(
    seeded_registry, symbol, on, target_id
):
    with Session(seeded_registry) as session:
        resolved = resolve_target_name(session, symbol, as_of=on)
        assert (resolved.id if resolved else None) == target_id
        assert _resolve_target_candidate(session, symbol, as_of=on) == target_id
        disclosure = resolve_disclosure_entity(session, ticker=symbol, as_of_date=on)
        assert disclosure.resolution_status == ("matched" if target_id else "unmapped")
        assert disclosure.target_id == target_id


@pytest.mark.db
@pytest.mark.parametrize(
    ("name", "on", "target_id"),
    [
        (name, on, target_id)
        for names, dates, target_id in [
            (["Х5"], [date(2025, 6, 1)], "EQ.MOEX.X5"),
            (
                ["Пятёрочка", "Pyaterochka", "X5 Group"],
                [date(2023, 5, 1), date(2025, 6, 1), None],
                "EQ.MOEX.X5",
            ),
            (
                ["Хэдхантер", "HeadHunter"],
                [date(2023, 5, 1), date(2025, 6, 1), None],
                "EQ.MOEX.HEAD",
            ),
        ]
        for name in names
        for on in dates
    ],
)
def test_renamed_company_aliases_have_no_split_target_collisions(
    seeded_registry, name, on, target_id
):
    with Session(seeded_registry) as session:
        assert resolve_target_name(session, name, as_of=on).id == target_id
        assert _resolve_target_candidate(session, name, as_of=on) == target_id


@pytest.mark.db
@pytest.mark.parametrize(
    ("symbol", "names"),
    [
        ("SBER", ["Сбербанк", "Сбербанка", "Sberbank"]),
        ("BANE", ["Башнефть", "Bashneft"]),
        ("MTLR", ["Мечел", "Mechel"]),
        ("SNGS", ["Сургутнефтегаз", "Surgutneftegas"]),
        ("TATN", ["Татнефть", "Tatneft"]),
        ("SVET", ["Светофор"]),
        ("CNTL", ["Телеграф"]),
        ("KAZT", ["Куйбазот"]),
    ],
)
def test_bare_dual_class_company_names_never_guess_common_shares(seeded_registry, symbol, names):
    with Session(seeded_registry) as session:
        for name in names:
            assert resolve_target_name(session, name, kind="security") is None
            assert (
                resolve_target_name(session, name, kind="issuer").id == f"EQ.MOEX.{symbol}.ISSUER"
            )
            assert resolve_target_name(session, name).id == f"EQ.MOEX.{symbol}.ISSUER"
        assert resolve_target_name(session, symbol, kind="security").id == f"EQ.MOEX.{symbol}"
        assert (
            resolve_target_name(session, symbol + "P", kind="security").id == f"EQ.MOEX.{symbol}P"
        )


@pytest.mark.db
def test_all_historical_row_names_and_shortnames_are_registered(seeded_registry):
    with Session(seeded_registry) as session:
        for target_id, names, on in [
            ("EQ.MOEX.YDEX", ["Yandex NV", "Yandex"], date(2023, 5, 1)),
            ("EQ.MOEX.T", ["TCS Group"], date(2023, 5, 1)),
            ("EQ.MOEX.POLY", ["Solidcore Resources", "Solidcore"], date(2024, 9, 20)),
        ]:
            target = session.get(Target, target_id)
            assert target.meta["isin"] != "RU000A0Y9JY7"
            rows = [row for row in read_csv() if row["target_id"] == target_id]
            for row in rows:
                assert row["name"] == target.name or row["name"] in target.meta["aliases"]
                assert row["shortname"] in target.meta["aliases"]
            for name in names:
                assert resolve_target_name(session, name, as_of=on).id == target_id


@pytest.mark.db
@pytest.mark.parametrize("alias", ["USDRUB", "доллар рубль", "доллар к рублю"])
def test_usdrub_aliases_resolve_in_registry_and_annotation(seeded_registry, alias):
    with Session(seeded_registry) as session:
        assert resolve_target_name(session, alias).id == "FX.USDRUB"
        assert _resolve_target_candidate(session, alias) == "FX.USDRUB"


@pytest.mark.db
def test_sync_repairs_previously_loaded_split_targets_and_open_binding_windows(engine, tmp_path):
    # Keep the old records and IDs to represent a database already synced before correction.
    snapshot = tmp_path / "registry"
    shutil.copytree(DEFAULT_REGISTRY_DIR, snapshot)
    rows = read_csv()
    for row in rows:
        if row["symbol"] == "FIVE":
            row.update(target_id="EQ.MOEX.FIVE", valid_from="", valid_to="", status="active")
        elif row["symbol"] == "HHRU":
            row["target_id"] = "EQ.MOEX.HHRU"
        elif row["symbol"] in {"X5", "HEAD"}:
            row["valid_from"] = ""
    with (snapshot / "moex_securities.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    load_registry(engine, snapshot)
    load_registry(engine)
    load_registry(engine)
    with Session(engine) as session:
        for symbol, target_id, on in [
            ("FIVE", "EQ.MOEX.X5", date(2023, 5, 1)),
            ("HHRU", "EQ.MOEX.HEAD", date(2023, 5, 1)),
        ]:
            bindings = session.scalars(
                select(SeriesBinding).where(
                    SeriesBinding.vendor == "moex", SeriesBinding.symbol == symbol
                )
            ).all()
            assert len(bindings) == 1
            assert bindings[0].target_id == target_id
            assert resolve_target_name(session, symbol, as_of=on).id == target_id
        for symbol in ["X5", "HEAD"]:
            bindings = session.scalars(
                select(SeriesBinding).where(
                    SeriesBinding.vendor == "moex", SeriesBinding.symbol == symbol
                )
            ).all()
            assert len(bindings) == 1
            assert bindings[0].valid_from is not None
            assert resolve_target_name(session, symbol, as_of=date(2023, 5, 1)) is None
        assert resolve_target_name(session, "Пятёрочка").id == "EQ.MOEX.X5"
        assert resolve_target_name(session, "HeadHunter").id == "EQ.MOEX.HEAD"
        assert session.get(Target, "EQ.MOEX.FIVE").meta["superseded_by"] == "EQ.MOEX.X5"
        assert session.get(Target, "EQ.MOEX.HHRU").meta["superseded_by"] == "EQ.MOEX.HEAD"


@pytest.mark.db
@pytest.mark.parametrize(
    ("name", "target_id"),
    [
        ("КурганГКао", "EQ.MOEX.KGKC"),
        ("КурганГКап", "EQ.MOEX.KGKCP"),
        ("Ижсталь2ао", "EQ.MOEX.IGST"),
        ("Слав-ЯНОСп", "EQ.MOEX.JNOSP"),
        ("Sberbank ordinary", "EQ.MOEX.SBER"),
        ("Sberbank preferred", "EQ.MOEX.SBERP"),
    ],
)
def test_compact_share_class_shortnames_keep_security_identity(seeded_registry, name, target_id):
    with Session(seeded_registry) as session:
        assert resolve_target_name(session, name, kind="security").id == target_id
        assert _resolve_target_candidate(session, name) == target_id


@pytest.mark.db
def test_primary_metadata_uses_current_or_latest_window_independent_of_row_order(
    engine, monkeypatch
):
    rows = read_csv()
    expected = {
        "EQ.MOEX.HEAD": ("МКПАО Хэдхантер", "HEAD", "RU000A107662"),
        "EQ.MOEX.X5": ("Корпоративный центр ИКС 5", "X5", "RU000A108X38"),
        "EQ.MOEX.POLY": ("Solidcore Resources", "POLY", "JE00B6T5S470"),
    }
    for ordering in [rows, list(reversed(rows))]:
        monkeypatch.setattr("mi.registry.loader.read_csv", lambda path, ordering=ordering: ordering)
        load_registry(engine)
        with Session(engine) as session:
            for target_id, values in expected.items():
                target = session.get(Target, target_id)
                assert (target.name, target.meta["moex_symbol"], target.meta["isin"]) == values
                for row in [row for row in rows if row["target_id"] == target_id]:
                    assert row["name"] in target.meta["aliases"]
                    assert row["shortname"] in target.meta["aliases"]
            assert (
                _resolve_target_candidate(session, "Solidcore Resources", as_of=date(2025, 6, 1))
                is None
            )
            assert (
                _resolve_target_candidate(session, "Solidcore Resources", as_of=date(2024, 9, 20))
                == "EQ.MOEX.POLY"
            )


@pytest.mark.db
def test_refresh_and_sync_keep_previous_full_names_and_shortnames(engine, tmp_path, monkeypatch):
    snapshot = tmp_path / "registry"
    shutil.copytree(DEFAULT_REGISTRY_DIR, snapshot)
    load_registry(engine, snapshot)
    rows = read_csv(snapshot / "moex_securities.csv")
    old = next(row for row in rows if row["symbol"] == "HEAD")
    fetched = {
        **old,
        "name": "Updated recruiting company",
        "shortname": "Updated label",
        "aliases": "Updated alias",
    }
    merged = merge_reference_rows([fetched], rows)
    monkeypatch.setattr("mi.registry.moex.check_data_root", lambda: snapshot.resolve())
    write_csv(merged, snapshot / "moex_securities.csv")
    load_registry(engine, snapshot)
    load_registry(engine, snapshot)
    with Session(engine) as session:
        target = session.get(Target, "EQ.MOEX.HEAD")
        assert target.name == fetched["name"]
        for name in [old["name"], old["shortname"], fetched["shortname"]]:
            assert name in target.meta["aliases"]
            assert resolve_target_name(session, name).id == target.id
            assert _resolve_target_candidate(session, name) == target.id
