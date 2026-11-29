"""Source-backed regressions from the final Q2b escalation review."""

from __future__ import annotations

import csv
import shutil
from datetime import date

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.annotation.store import _resolve_target_candidate
from mi.db.models import SeriesBinding, Target
from mi.registry.loader import DEFAULT_REGISTRY_DIR, load_registry
from mi.registry.matching import resolve_target_name
from mi.registry.moex import CSV_FIELDS, read_csv


def test_poly_identity_matches_moex_september_notice():
    # https://www.moex.com/n72454: Solidcore still trades as POLY, through Sep 25 (T0/Z0).
    rows = read_csv()
    poly = next(row for row in rows if row["symbol"] == "POLY")
    assert (poly["isin"], poly["valid_to"]) == ("JE00B6T5S470", "2024-09-25")
    assert not any(row["symbol"] == "SOLID" for row in rows)
    assert "Solidcore Resources" in [poly["name"], *poly["aliases"].split(";")]


def test_tcsg_has_source_backed_gdr_and_ordinary_share_windows():
    # n67851 changes ISIN/type Feb 27; n67373 closes trading Feb 20; n68303 reopens Mar 18.
    rows = [row for row in read_csv() if row["symbol"] == "TCSG"]
    assert [(row["isin"], row["type"], row["valid_from"], row["valid_to"]) for row in rows] == [
        ("US87238U2033", "depositary_receipt", "2019-10-28", "2024-02-19"),
        ("RU000A107UL4", "common_share", "2024-03-18", "2024-11-27"),
    ]
    assert {row["target_id"] for row in rows} == {"EQ.MOEX.T"}


@pytest.mark.db
@pytest.mark.parametrize(
    ("name", "on", "expected"),
    [
        ("POLY", "2024-09-20", "EQ.MOEX.POLY"),
        ("POLY", "2024-09-25", "EQ.MOEX.POLY"),
        ("POLY", "2024-09-26", None),
        ("SOLID", "2024-10-01", None),
        ("YNDX", "2024-07-09", "EQ.MOEX.YDEX"),
        ("YNDX", "2024-07-10", None),
        ("YNDX", "2024-07-12", None),
        ("YDEX", "2024-07-20", None),
        ("YDEX", "2024-07-23", None),
        ("YDEX", "2024-07-24", "EQ.MOEX.YDEX"),
        ("Яндекс", "2024-07-20", None),
        ("МКПАО ЯНДЕКС", "2024-07-20", None),
        ("TCSG", "2024-02-19", "EQ.MOEX.T"),
        ("TCSG", "2024-02-20", None),
        ("TCSG", "2024-02-27", None),
        ("TCSG", "2024-03-17", None),
        ("TCSG", "2024-03-18", "EQ.MOEX.T"),
    ],
)
def test_reviewed_windows_in_registry_and_annotation(engine, name, on, expected):
    load_registry(engine)
    with Session(engine) as session:
        resolved = resolve_target_name(session, name, as_of=date.fromisoformat(on))
        assert (resolved.id if resolved else None) == expected
        assert _resolve_target_candidate(session, name, as_of=date.fromisoformat(on)) == expected


@pytest.mark.db
def test_sync_removes_fabricated_symbol_and_repairs_old_windows(engine, tmp_path):
    snapshot = tmp_path / "registry"
    shutil.copytree(DEFAULT_REGISTRY_DIR, snapshot)
    rows = read_csv()
    # Simulate the pre-review snapshot, including one continuous TCSG binding.
    rows = [row for row in rows if row["symbol"] not in {"SOLID", "TCSG"}]
    for row in rows:
        if row["symbol"] == "POLY":
            row["valid_to"] = "2024-09-16"
        elif row["symbol"] == "YNDX":
            row["valid_to"] = "2024-07-15"
        elif row["symbol"] == "YDEX":
            row["valid_from"] = "2024-07-16"
    base = next(row for row in rows if row["symbol"] == "POLY")
    rows.extend(
        [
            {
                **base,
                "symbol": "SOLID",
                "isin": "KYG826001003",
                "valid_from": "2024-09-17",
                "valid_to": "2024-10-15",
            },
            {
                **base,
                "target_id": "EQ.MOEX.T",
                "symbol": "TCSG",
                "isin": "KYG8701T1388",
                "valid_from": "2019-10-28",
                "valid_to": "2024-11-27",
            },
        ]
    )
    with (snapshot / "moex_securities.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    load_registry(engine, snapshot)
    # A manual vendor binding must survive reconciliation of CSV-owned rows.
    with Session(engine) as session, session.begin():
        session.add(
            SeriesBinding(
                target_id="EQ.MOEX.POLY",
                vendor="moex",
                symbol="MANUAL",
                calc="close",
                notes="manual binding",
                valid_to=date(2020, 1, 1),
            )
        )
    for _ in range(2):
        load_registry(engine)
        with Session(engine) as session:
            assert (
                session.scalar(select(SeriesBinding).where(SeriesBinding.symbol == "SOLID")) is None
            )
            assert (
                session.scalar(select(SeriesBinding).where(SeriesBinding.symbol == "MANUAL"))
                is not None
            )
            windows = session.scalars(
                select(SeriesBinding)
                .where(SeriesBinding.vendor == "moex", SeriesBinding.symbol == "TCSG")
                .order_by(SeriesBinding.valid_from)
            ).all()
            assert [(row.valid_from, row.valid_to) for row in windows] == [
                (date(2019, 10, 28), date(2024, 2, 19)),
                (date(2024, 3, 18), date(2024, 11, 27)),
            ]
            poly = session.get(Target, "EQ.MOEX.POLY")
            assert poly.meta["isin"] == "JE00B6T5S470"
            assert poly.meta["moex_symbol"] == "POLY"
            tcsg_history = [
                row
                for row in session.get(Target, "EQ.MOEX.T").meta["moex_history"]
                if row["symbol"] == "TCSG"
            ]
            assert {(row["isin"], row["type"]) for row in tcsg_history} == {
                ("US87238U2033", "depositary_receipt"),
                ("RU000A107UL4", "common_share"),
            }
            assert resolve_target_name(session, "YNDX", as_of=date(2024, 7, 12)) is None
            assert _resolve_target_candidate(session, "YDEX", as_of=date(2024, 7, 20)) is None


def test_refresh_and_csv_roundtrip_preserve_both_tcsg_instruments(tmp_path, monkeypatch):
    from mi.registry.moex import merge_reference_rows, write_csv

    historical = [row for row in read_csv() if row["symbol"] == "TCSG"]
    assert len(historical) == 2
    live = {**historical[-1], "valid_from": "", "valid_to": "", "name": "Updated TCS label"}
    merged = merge_reference_rows([live], reversed(historical))
    monkeypatch.setattr("mi.registry.moex.check_data_root", lambda: tmp_path.resolve())
    path = write_csv(reversed(merged), tmp_path / "instruments.csv")
    reread = read_csv(path)
    assert [(row["isin"], row["type"], row["valid_from"], row["valid_to"]) for row in reread] == [
        (row["isin"], row["type"], row["valid_from"], row["valid_to"]) for row in historical
    ]
    assert reread[0] == historical[0]
    assert reread[1]["name"] == "Updated TCS label"
    assert historical[1]["name"] in reread[1]["aliases"].split(";")


@pytest.mark.parametrize("kind", ["duplicate", "overlap", "reversed"])
def test_csv_rejects_invalid_windows(tmp_path, kind):
    base = next(row for row in read_csv() if row["symbol"] == "TCSG")
    rows = [base, dict(base)]
    if kind == "overlap":
        rows[1].update(valid_from="2024-02-19", valid_to="2024-11-27")
    elif kind == "reversed":
        rows = [{**base, "valid_from": "2024-03-18", "valid_to": "2024-02-19"}]
    path = tmp_path / "invalid.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="MOEX validity window"):
        read_csv(path)
