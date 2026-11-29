"""Operational commands and the offline count/PIT cutover gate."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import Settings
from mi.tb_feed import snapshot
from mi.tb_feed.parity import parity_report
from tests.db.test_tb_feed_offline import _export
from tests.db.test_tb_feed_offline import offline as offline

REFERENCE_SCHEMA = pa.schema(
    [
        ("kind", pa.string()),
        ("key", pa.string()),
        ("day", pa.date32()),
        ("available_at", pa.timestamp("us", tz="UTC")),
    ]
)
runner = CliRunner()


def test_export_cli_emits_watermark_and_offline_verify_enforces_requested_day(
    offline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.core import settings
    from mi.db import engine

    configured = Settings(
        data_root=tmp_path, allow_any_data_root=True, pg_dsn="postgresql://unused"
    )
    monkeypatch.setattr(settings, "get_settings", lambda: configured)
    bound = Mock()
    monkeypatch.setattr(engine, "make_engine", lambda dsn: bound)
    result = runner.invoke(app, ["tb-feed", "export", "--as-of", "2026-01-02T00:00:00+00:00"])
    assert result.exit_code == 0, result.output
    output = json.loads(result.output)
    assert output["watermark"] == snapshot.verify_snapshot(Path(output["directory"]))["watermark"]
    bound.dispose.assert_called_once()
    # Verification and parity must work even when no MI settings/DB are available.
    monkeypatch.setattr(
        settings, "get_settings", Mock(side_effect=AssertionError("DB unavailable"))
    )
    good = runner.invoke(app, ["tb-feed", "verify", output["directory"], "--day", "2026-01-02"])
    assert good.exit_code == 0, good.output
    wrong_day = runner.invoke(
        app, ["tb-feed", "verify", output["directory"], "--day", "2026-01-03"]
    )
    assert wrong_day.exit_code == 2 and "different day" in wrong_day.output
    missing = runner.invoke(app, ["tb-feed", "verify", str(tmp_path / "missing")])
    assert missing.exit_code == 2 and "unavailable" in missing.output


def test_export_cli_disposes_engine_and_reports_failure(
    offline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.core import settings
    from mi.db import engine

    configured = Settings(
        data_root=tmp_path, allow_any_data_root=True, pg_dsn="postgresql://unused"
    )
    monkeypatch.setattr(settings, "get_settings", lambda: configured)
    bound = Mock()
    monkeypatch.setattr(engine, "make_engine", lambda dsn: bound)
    monkeypatch.setattr(
        snapshot, "_collect", Mock(side_effect=RuntimeError("database unavailable"))
    )
    result = runner.invoke(app, ["tb-feed", "export"])
    assert result.exit_code == 2 and "database unavailable" in result.output
    bound.dispose.assert_called_once()
    assert not list(tmp_path.rglob("manifest.json"))
    malformed = runner.invoke(app, ["tb-feed", "export", "--as-of", "invalid"])
    assert malformed.exit_code == 2 and "feed export failed" in malformed.output


def _reference(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "legacy.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=REFERENCE_SCHEMA), path)
    return path


@pytest.mark.parametrize(
    "case", ["pass", "later", "count", "missing_extra", "duplicate", "undated", "no_overlap"]
)
def test_count_and_pit_parity_gate_for_news_and_per_ticker_disclosures(
    offline, tmp_path: Path, case: str
) -> None:
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    news = {
        "published_at": stamp.isoformat(),
        "doc_type": "news",
        "meta": {"external_id": "legacy-news"},
    }
    filing = {
        "published_at": stamp.isoformat(),
        "doc_type": "disclosure",
        "meta": {"legacy_article_ids_by_ticker": {"SBER": "legacy-sber", "SBERP": "legacy-sberp"}},
    }
    offline["documents"] = [
        snapshot._record("doc", "doc", 1, stamp, news),
        snapshot._record("filing", "filing", 1, stamp, filing),
    ]
    refs = [
        {"kind": kind, "key": key, "day": stamp.date(), "available_at": stamp}
        for kind, key in [
            ("news", "legacy-news"),
            ("disclosure", "legacy-sber"),
            ("disclosure", "legacy-sberp"),
        ]
    ]
    if case == "later":
        offline["documents"][0]["available_at"] += timedelta(microseconds=1)
    elif case == "count":
        refs.append({**refs[0], "key": "missing"})
    elif case == "missing_extra":
        refs[0]["key"] = "wrong-key"
    elif case == "duplicate":
        refs.append(refs[0])
    elif case == "undated":
        del news["published_at"]
        offline["documents"][0]["payload"] = json.dumps(news)
    elif case == "no_overlap":
        refs = []
    out = _export(tmp_path)
    ref = _reference(tmp_path, refs)
    report = parity_report(out, ref, start=stamp.date(), end=stamp.date())
    assert report["passed"] is (case == "pass")
    if case == "pass":
        assert [
            (cell["kind"], cell["mi_count"], cell["legacy_count"]) for cell in report["cells"]
        ] == [("disclosure", 2, 2), ("news", 1, 1)]
    if case == "later":
        assert report["cells"][1]["later_available"] == ["legacy-news"]
    command = runner.invoke(
        app,
        ["tb-feed", "parity", str(out), str(ref), "--start", "2026-01-01", "--end", "2026-01-01"],
    )
    assert command.exit_code == (0 if case == "pass" else 1), command.output
    assert json.loads(command.output) == report


def test_parity_rejects_unverifiable_reference_and_invalid_range(offline, tmp_path: Path) -> None:
    out = _export(tmp_path)
    ref = tmp_path / "unverifiable.parquet"
    pq.write_table(pa.table({"unknown": [1]}), ref)
    with pytest.raises(ValueError, match="reference columns"):
        parity_report(out, ref, start=date(2026, 1, 1), end=date(2026, 1, 1))
    result = runner.invoke(
        app,
        ["tb-feed", "parity", str(out), str(ref), "--start", "2026-01-02", "--end", "2026-01-01"],
    )
    assert result.exit_code == 2 and "end precedes start" in result.output


def test_contract_and_runbook_keep_offline_fail_soft_delivery_explicit() -> None:
    root = Path(__file__).resolve().parents[2]
    contract = (root / "docs" / "tb-feed.md").read_text()
    runbook = (root / "docs" / "ops.md").read_text()
    for decision in (
        "01:00",
        "empty",
        "alert",
        "never fails",
        "watermark",
        "news_unified",
        "disclosures",
        "available_at",
        "schema_version",
        "MI_DATA_ROOT",
    ):
        assert decision in contract
    assert "tb-feed export" in runbook and "tb-feed verify" in runbook
    assert "tb-feed.md" in runbook
