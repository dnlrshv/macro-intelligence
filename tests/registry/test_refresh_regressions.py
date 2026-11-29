from __future__ import annotations

import csv

from typer.testing import CliRunner

from mi.cli import app
from mi.registry import moex


def _row(symbol: str, *, status: str = "active", **changes: str) -> dict[str, str]:
    row = {
        "target_id": f"EQ.MOEX.{symbol}",
        "symbol": symbol,
        "name": f"{symbol} full name",
        "shortname": symbol,
        "isin": "",
        "type": "common_share",
        "primary_board": "TQBR",
        "status": status,
        "valid_from": "",
        "valid_to": "",
        "aliases": symbol,
    }
    row.update(changes)
    return row


def test_fresh_refresh_output_retains_tracked_historical_rows_and_aliases(
    tmp_path, monkeypatch
) -> None:
    tracked = tmp_path / "moex_securities.csv"
    data_root = tmp_path / "data"
    data_root.mkdir()
    destination = data_root / "new.csv"
    monkeypatch.setattr(moex, "DEFAULT_CSV", tracked)
    monkeypatch.setattr(moex, "check_data_root", lambda: data_root.resolve())
    moex.write_csv(
        [
            _row("YDEX", aliases="Яндекс;curated alias"),
            _row(
                "YNDX",
                status="renamed",
                target_id="EQ.MOEX.YDEX",
                valid_from="2014-06-04",
                valid_to="2024-07-09",
                aliases="Yandex NV",
            ),
        ],
        tracked,
    )
    monkeypatch.setattr(
        moex,
        "fetch_moex_reference",
        lambda: [_row("YDEX", aliases="live alias")],
    )

    result = CliRunner().invoke(app, ["registry", "refresh-moex", "--output", str(destination)])

    assert result.exit_code == 0, result.output
    assert not destination.samefile(tracked)
    rows = {row["symbol"]: row for row in moex.read_csv(destination)}
    assert set(rows) == {"YDEX", "YNDX"}
    assert rows["YDEX"]["aliases"] == "Яндекс;curated alias;live alias"
    assert rows["YNDX"]["target_id"] == "EQ.MOEX.YDEX"
    assert rows["YNDX"]["status"] == "renamed"
    assert rows["YNDX"]["valid_to"] == "2024-07-09"


def test_refresh_uses_new_live_status_but_preserves_curated_closures() -> None:
    old = _row("LIVE", status="A", aliases="curated")
    fetched = _row("LIVE", status="N", aliases="live")
    descriptive_old = _row("DESCRIPTIVE", status="active")
    descriptive_fetched = _row("DESCRIPTIVE", status="not_traded")
    renamed = _row("YNDX", status="renamed", valid_from="2014-06-04", valid_to="2024-07-09")
    delisted = _row("POLY", status="delisted", valid_to="2024-02-22")

    rows = {
        row["symbol"]: row
        for row in moex.merge_reference_rows(
            [fetched, descriptive_fetched, _row("YNDX", status="A"), _row("POLY", status="A")],
            [old, descriptive_old, renamed, delisted],
        )
    }

    assert rows["LIVE"]["status"] == "not_traded"
    assert rows["LIVE"]["aliases"] == "curated;live"
    assert rows["DESCRIPTIVE"]["status"] == "not_traded"
    assert rows["YNDX"]["status"] == "renamed"
    assert rows["YNDX"]["valid_from"] == "2014-06-04"
    assert rows["YNDX"]["valid_to"] == "2024-07-09"
    assert rows["POLY"]["status"] == "delisted"
    assert rows["POLY"]["valid_to"] == "2024-02-22"


def test_csv_read_and_write_normalize_legacy_status_codes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(moex, "check_data_root", lambda: tmp_path.resolve())
    path = tmp_path / "legacy.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=moex.CSV_FIELDS)
        writer.writeheader()
        writer.writerows(
            [_row("ACTIVE", status="A"), _row("QUIET", status="N"), _row("OLD", status="renamed")]
        )

    rows = moex.read_csv(path)
    assert {row["symbol"]: row["status"] for row in rows} == {
        "ACTIVE": "active",
        "QUIET": "not_traded",
        "OLD": "renamed",
    }

    output = moex.write_csv(
        [_row("ACTIVE", status="A"), _row("QUIET", status="N")], tmp_path / "new.csv"
    )
    with output.open(encoding="utf-8", newline="") as stream:
        written = {row["symbol"]: row["status"] for row in csv.DictReader(stream)}
    assert written == {"ACTIVE": "active", "QUIET": "not_traded"}
