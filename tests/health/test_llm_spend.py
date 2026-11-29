"""Q9b: ``mi health`` reports paid-API spend vs budget per account and seat (fail-soft)."""

from __future__ import annotations

import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from sqlalchemy import Connection, Engine, event, text

from mi.annotation.panel import write_panel_config
from mi.health import AlertThresholds, collect_health, evaluate_alerts, render_table
from mi.health.alerts import COLLECT_IDLE_STAGE
from mi.llm.pricing import PriceTable
from mi.llm.spend import SpendGuard
from mi.llm.usage import TokenUsage
from tests.health.conftest import NOW, Seed


@pytest.fixture
def budgets_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    root = tmp_path / "data"
    (root / "etc").mkdir(parents=True)
    # OpenAI's only budget account (mi.llm.billing); each test's ledger rows are rolled back.
    account = "openai"
    (root / "etc" / "llm_budgets.yaml").write_text(
        yaml.safe_dump({"version": 1, "monthly_usd": {account: 30, "dormant": 0}})
    )
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    return root, account


def test_health_llm_spend_section_with_empty_ledger(
    conn: Connection, budgets_root: tuple[Path, str]
) -> None:
    _, account = budgets_root
    report = collect_health(conn, now=NOW)
    spend = report.llm_spend
    assert spend is not None and "error" not in spend
    assert spend["month"] == "2026-10"
    by_account = {a["account"]: a for a in spend["accounts"]}
    assert Decimal(by_account[account]["budget_usd"]) == 30
    assert Decimal(by_account[account]["spent_usd"]) == 0
    assert by_account["dormant"]["blocked"] is False
    data = json.loads(report.to_json())
    assert data["schema_version"] == 1  # additive section
    assert data["llm_spend"]["accounts"]
    table = render_table(report)
    assert "LLM spend 2026-10" in table
    assert any(line.startswith(account) and "ok" in line for line in table.splitlines())
    assert any(line.startswith("dormant") and "disabled" in line for line in table.splitlines())


def test_health_llm_spend_section_reports_spend_and_blocks_read_only(
    conn: Connection, budgets_root: tuple[Path, str]
) -> None:
    _, account = budgets_root
    write_panel_config(
        {"seats": {"tier1-gpt-6.2-sol": {"weekly_usd_cap": 5.0, "account": account}}}
    )
    # SpendGuard writes through the test transaction (rolled back afterwards).
    prices = PriceTable.from_mapping(
        {
            "effective_date": "2026-10-01",
            "providers": {
                account: {
                    "gpt-6.2-sol": {"input": 2, "cache_read": 0.1, "cache_write": 2, "output": 10}
                }
            },
        }
    )
    guard = SpendGuard(conn, prices=prices, now=lambda: NOW)  # type: ignore[arg-type]
    reservation = guard.reserve(
        account=account,
        provider="openai",
        model="gpt-6.2-sol",
        estimate=TokenUsage(input=10, output=10),
        seat="tier1-gpt-6.2-sol",
    )
    guard.settle(reservation, TokenUsage(input=1_000_000, output=100_000))  # $2 + $1
    guard.block(account, "insufficient_quota")

    statements: list[str] = []

    def spy(conn_, cursor, statement, parameters, context, executemany):  # type: ignore[no-untyped-def]
        statements.append(statement)

    engine: Engine = conn.engine
    event.listen(engine, "before_cursor_execute", spy)
    try:
        report = collect_health(conn, now=NOW)
    finally:
        event.remove(engine, "before_cursor_execute", spy)
    assert all(s.lstrip().upper().startswith(("SELECT", "WITH")) for s in statements)
    spend = report.llm_spend
    assert spend is not None
    (acct,) = [a for a in spend["accounts"] if a["account"] == account]
    assert Decimal(acct["settled_usd"]) == 3 and Decimal(acct["remaining_usd"]) == 27
    assert acct["blocked"] is True
    (seat,) = [s for s in spend["seats"] if s["seat"] == "tier1-gpt-6.2-sol"]
    assert Decimal(seat["month_usd"]) == 3
    # The owner's panel caps this seat at $5/week: health shows the cap and what is left.
    assert seat["weekly_usd_cap"] == "5.0" and Decimal(seat["weekly_usd_remaining"]) == 2
    # Configured API seats without spend are listed with their caps too.
    (idle,) = [s for s in spend["seats"] if s["seat"] == "tier1-claude-sonnet-5-5"]
    assert idle["weekly_usd_cap"] == "25.0" and Decimal(idle["weekly_usd_remaining"]) == 25
    table = render_table(report)
    assert any(line.startswith(account) and "BLOCKED" in line for line in table.splitlines())
    (line,) = [line for line in table.splitlines() if line.startswith("tier1-gpt-6.2-sol")]
    assert line.split()[1:4] == ["3.0000", "5.00", "2.0000"]
    assert "weekly cap" in table and "remaining" in table


def test_health_llm_spend_is_fail_soft_without_a_data_root(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MI_DATA_ROOT", raising=False)
    report = collect_health(conn, now=NOW)
    spend = report.llm_spend
    assert spend is not None and "error" not in spend
    assert {a["account"] for a in spend["accounts"]} >= {"openai"}  # packaged budgets
    assert any("packaged" in note for note in spend["notes"])
    assert "LLM spend" in render_table(report)


@pytest.mark.db
def test_an_unreadable_ledger_leaves_collection_activity_and_its_alert_intact(
    conn: Connection,
    seed: Seed,
    budgets_root: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One report with Q10c's collection activity: the ledger error the spend section absorbs
    aborts the report's transaction, so that section runs after every other query, and the
    missed-night alert (what ``mi health-watch`` sends) survives an unreadable ledger."""
    for kind in ("WEB", "RSS", "TELEGRAM", "IMAP", "DISCLOSURES"):
        monkeypatch.delenv(f"MI_COLLECT_ENABLE_{kind}", raising=False)  # web only (the default)
    seed.source(url="https://example.test/feed", created_at=NOW - timedelta(days=3))
    # Unreadable as before migration 0019 is applied; the test transaction rolls this back.
    conn.execute(text("ALTER TABLE llm_cost_ledger RENAME TO llm_cost_ledger_unreadable"))
    report = collect_health(conn, now=NOW)
    assert report.llm_spend is not None and "llm_cost_ledger" in report.llm_spend["error"]
    activity = report.collection
    assert activity is not None and activity.sources_expected == 1 and activity.idle
    (alert,) = evaluate_alerts(report, AlertThresholds()).alerts
    assert alert.stage == COLLECT_IDLE_STAGE
    data = json.loads(report.to_json())
    assert data["collection_activity"]["idle"] is True and "error" in data["llm_spend"]
    table = render_table(report)
    assert "Collection activity" in table and "IDLE" in table
    assert "LLM spend" in table and "(unavailable: " in table
