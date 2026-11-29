"""Import of the trading-bot registry and source tiers into the ``sources`` table."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from mi.collectors.registry import (
    build_rows,
    extract_comments,
    import_registry,
    split_inline_comment,
)
from mi.db.models import LicenseClass, Source

DATA = Path(__file__).parent / "data"
REGISTRY = DATA / "registry_sample.yaml"
TIERS = DATA / "tiers_sample.yaml"


@pytest.fixture(scope="module")
def rows() -> dict[str, dict]:
    built, _ = build_rows(REGISTRY.read_text(), TIERS.read_text())
    return {r["slug"]: r for r in built}


def test_split_inline_comment_respects_quotes() -> None:
    assert split_inline_comment("enabled: true   # re-enabled after #5150") == (
        "enabled: true",
        "re-enabled after #5150",
    )
    assert split_inline_comment("link_allow: ['a[?#].*']   # note") == (
        "link_allow: ['a[?#].*']",
        "note",
    )
    assert split_inline_comment('x: "has # inside"') == ('x: "has # inside"', None)
    assert split_inline_comment("url: https://e.com/a#frag") == ("url: https://e.com/a#frag", None)
    assert split_inline_comment("plain: value") == ("plain: value", None)


def test_issue_references_and_comments_are_preserved_in_notes(rows: dict[str, dict]) -> None:
    cbr = rows["cbr_analytics"]["notes"]
    assert "#2196" in cbr and "2-hop structure" in cbr
    assert "section: Russian official / macro" in cbr
    aton = rows["aton"]["notes"]
    assert "#3113" in aton and "/expertise/" in aton
    assert "capture_articles stores each page" in rows["nra_ratings"]["notes"]
    wsj = rows["wsj_markets"]["notes"]
    assert "#2327" in wsj and "playwright chromium launch failed" in wsj
    assert rows["ncr_ratings"]["notes"]  # comment lines before the block's keys


def test_inline_comments_are_kept_and_quoted_hashes_are_not_comments(rows: dict[str, dict]) -> None:
    inline = rows["inline_comment_src"]
    assert "enabled: re-enabled after #5150 was fixed" in inline["notes"]
    assert "link_allow: keeps the '#' inside the quotes" in inline["notes"]
    assert inline["config"]["extract"]["link_allow"] == [
        r"https?://example\.org/research/[^?#]*(?:#frag)?"
    ]
    assert "#4242" in rows["example_newsletters"]["notes"]


def test_every_issue_reference_in_a_comment_survives(rows: dict[str, dict]) -> None:
    raw = REGISTRY.read_text()
    block_comment_refs = set()
    for slug, lines in extract_comments(raw).items():
        for line in lines:
            block_comment_refs |= set(re.findall(r"#\d{2,6}\b", line))
        assert set(rows[slug]["config"]["legacy"]["issue_refs"]) == set(
            re.findall(r"#\d{2,6}\b", " ".join(lines))
        )
    assert {"#2196", "#3113", "#2327", "#5150", "#4242"} <= block_comment_refs
    # no source loses a reference that appears in a comment inside its own block
    for slug in rows:
        notes = rows[slug]["notes"] or ""
        for ref in rows[slug]["config"].get("legacy", {}).get("issue_refs", []):
            assert ref in notes


def test_notes_are_empty_for_sources_without_comments(rows: dict[str, dict]) -> None:
    assert (
        rows["tg_macro_channel"]["notes"] is None or "section:" in rows["tg_macro_channel"]["notes"]
    )


def test_region_asset_and_type_tags(rows: dict[str, dict]) -> None:
    cbr = rows["cbr_analytics"]
    assert cbr["region_tags"] == ["russia", "RU"]
    assert cbr["asset_tags"] == []
    assert {"macro", "central_bank"} <= set(cbr["type_tags"])
    uk = rows["inline_comment_src"]
    assert uk["region_tags"] == ["uk", "GB"]
    assert uk["asset_tags"] == ["gold", "equities"]  # 'equity' normalised
    assert uk["type_tags"] == ["think_tank"]
    news = rows["example_newsletters"]
    assert news["asset_tags"] == ["fixed_income"]  # 'fixed-income' and 'bonds' collapse
    wsj = rows["wsj_markets"]
    assert {"us", "US"} <= set(wsj["region_tags"]) and "markets" in wsj["type_tags"]
    assert "paywall" in wsj["type_tags"]


def test_core_columns_come_from_the_registry_entry(rows: dict[str, dict]) -> None:
    cbr = rows["cbr_analytics"]
    assert cbr["name"] == "Bank of Russia analytics and reports"
    assert cbr["url"] == "https://www.cbr.ru/analytics/"
    assert cbr["source_type"] == "web" and cbr["enabled"] is True
    cfg = cbr["config"]
    assert cfg["access_mode"] == "public_http" and cfg["language"] == "en"
    assert cfg["user_agent"] == "trading-bot-research-archive/1.0"  # from the file's defaults
    assert cfg["extract"]["link_allow"][0].startswith("https?://(?:www\\.)?cbr\\.ru/analytics")
    assert rows["nra_ratings"]["config"]["extract"]["capture_articles"] is True
    assert rows["tg_macro_channel"]["enabled"] is False  # defaults.enabled: false
    assert rows["tg_macro_channel"]["source_type"] == "telegram"


def test_legacy_caps_are_recorded_but_not_applied(rows: dict[str, dict]) -> None:
    cfg = rows["cbr_analytics"]["config"]
    assert cfg["legacy"]["max_documents_per_run"] == 50
    assert "max_documents_per_run" not in cfg and "refresh_interval_hours" not in cfg


def test_license_class_follows_access_mode_and_paywall(rows: dict[str, dict]) -> None:
    assert rows["cbr_analytics"]["license_class"] is LicenseClass.PUBLIC
    assert rows["wsj_markets"]["license_class"] is LicenseClass.PREMIUM
    assert rows["example_newsletters"]["license_class"] is LicenseClass.PRIVATE
    assert rows["tg_macro_channel"]["license_class"] is LicenseClass.PUBLIC


def test_tiers_are_applied_to_matching_sources_and_stubbed_otherwise(rows: dict[str, dict]) -> None:
    assert rows["wsj_markets"]["tier"] == 5
    assert rows["wsj_markets"]["config"]["tier"] == {"name": "tier_global", "weight": 0.15}
    assert rows["cbr_analytics"]["tier"] == 3  # not listed: default tier
    assert rows["cbr_analytics"]["config"]["tier"] == {"name": None, "weight": 0.5}
    stub = rows["tier-marketwatch"]
    assert stub["tier"] == 5 and stub["enabled"] is False and stub["url"] is None
    assert stub["config"]["stub"] is True and "source_tiers.yaml" in stub["notes"]
    assert rows["tier-interfax-general"]["tier"] == 1
    assert "tier-wsj-markets" not in rows  # matched, so no duplicate stub


def test_rows_satisfy_the_schema_constraints(rows: dict[str, dict]) -> None:
    assert all(1 <= r["tier"] <= 5 for r in rows.values())
    assert len(rows) == len({r["slug"] for r in rows.values()})


def test_slug_set_matches_the_yaml(rows: dict[str, dict]) -> None:
    ids = [s["source_id"] for s in yaml.safe_load(REGISTRY.read_text())["sources"]]
    assert set(ids) <= set(rows) and len(rows) == len(ids) + 2


@pytest.mark.db
def test_import_writes_sources_and_is_idempotent(engine: Engine) -> None:
    first = import_registry(engine, REGISTRY, TIERS)
    assert first.created == 10 and first.updated == 0
    assert first.tier_matched == 1 and first.tier_stubs == 2
    with Session(engine) as s:
        row = s.scalars(select(Source).where(Source.slug == "aton")).one()
        assert "#3113" in row.notes and row.region_tags == ["russia", "RU"]
        assert row.config["extract"]["link_allow"] and row.enabled and row.tier == 3
        assert row.license_class is LicenseClass.PUBLIC
        wsj = s.scalars(select(Source).where(Source.slug == "wsj_markets")).one()
        assert wsj.license_class is LicenseClass.PREMIUM and wsj.tier == 5 and not wsj.enabled
        s.scalars(select(Source).where(Source.slug == "aton")).one().my_pick = True
        s.commit()

    second = import_registry(engine, REGISTRY, TIERS)
    assert second.created == 0 and second.updated == 10
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(Source)) == 10
        assert s.scalars(select(Source).where(Source.slug == "aton")).one().my_pick is True


@pytest.mark.db
def test_import_without_tiers_file(engine: Engine) -> None:
    result = import_registry(engine, REGISTRY, None)
    assert result.created == 8 and result.tier_stubs == 0
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT count(*) FROM sources WHERE tier <> 3")) == 0


@pytest.mark.db
def test_legacy_reimport_preserves_reviewed_recovery_route_disable_and_history(
    engine: Engine, tmp_path: Path
):
    from unittest.mock import patch

    from mi.collectors import recovery
    from mi.collectors.recovery import apply_recovery

    registry = tmp_path / "reimport.yaml"
    registry.write_text(
        "sources:\n  - source_id: recovered\n    display_name: Recovered\n    enabled: true\n    base_url: https://old.example/catalog\n    source_type: web\n    access_mode: public_browser\n"
    )
    import_registry(engine, registry)
    with Session(engine) as s:
        original_id = s.scalar(select(Source.id).where(Source.slug == "recovered"))
    entry = {
        "name": "Recovered",
        "probe_url": "https://old.example/catalog",
        "classification": "bot_wall",
        "status": "disabled",
        "reason": "challenge stop",
        "checked_at": "2026-11-15",
        "recheck_on": "2026-12-15",
    }
    with patch.object(recovery, "recovery_catalogue", return_value={"recovered": entry}):
        apply_recovery(engine)
    import_registry(engine, registry)
    import_registry(engine, registry)
    with Session(engine) as s:
        row = s.get(Source, original_id)
        assert row.slug == "recovered" and row.enabled is False
        assert row.config["source_recovery"]["reason"] == "challenge stop"
        assert len(row.config["recovery_history"]) == 1
        assert row.notes.count("recheck 2026-12-15") == 1


def test_registry_preserves_budget_needed_by_bounded_selectors_and_pagination() -> None:
    from mi.collectors.sources import CrawlConfig

    raw = """sources:
  - source_id: bounded
    enabled: true
    base_url: https://research.example/catalog
    access_mode: public_http
    crawl_budget_seconds: 120
    extract:
      max_catalog_pages: 20
      catalog_link_selector: main a.report
      pagination_selector: a[rel=next]
"""
    rows, _ = build_rows(raw)
    cfg = rows[0]["config"]
    assert cfg["crawl_budget_seconds"] == 120
    parsed = CrawlConfig.from_config(cfg, rows[0]["url"])
    assert parsed.crawl_budget_seconds == 120 and parsed.max_catalog_pages == 20
    assert (
        parsed.catalog_link_selector == "main a.report"
        and parsed.pagination_selector == "a[rel=next]"
    )
