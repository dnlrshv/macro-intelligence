"""Source rows: country, language, tags and tier from the trading-bot config."""

from __future__ import annotations

from pathlib import Path

from mi.importers.legacy.registry import (
    LegacyConfig,
    infer_source,
    load_config,
    split_tags,
)
from tests.importers import legacy_fixture as lf


def test_yaml_gives_country_language_tags_and_tier(fx: lf.Fixture) -> None:
    config = load_config(fx.config_dir)
    info = infer_source("cbr_analytics", config)
    assert info.slug == "cbr_analytics"
    assert info.name == "Bank of Russia analytics and reports"
    assert info.url == "https://www.cbr.ru/analytics/"
    assert info.source_type == "web"
    assert info.tier == 1  # research_processing.yaml source_tiers
    assert info.region_tags == ["ru", "russia"]  # country first, then region tags
    assert info.type_tags == ["macro", "central_bank"]
    assert info.config["country"] == "RU"
    assert info.config["language"] == "en"
    assert info.config["in_registry"] is True


def test_asset_tags_and_paywall_license(fx: lf.Fixture) -> None:
    info = infer_source("aton", load_config(fx.config_dir))
    assert info.tier == 2
    assert info.asset_tags == ["equity"]
    assert info.type_tags == ["broker", "paywall"]
    assert info.license_class == "premium"
    assert info.config["language"] == "ru"


def test_invalid_tier_in_yaml_is_ignored_with_a_warning(fx: lf.Fixture) -> None:
    config = load_config(fx.config_dir)
    assert "broken_entry" not in config.tiers
    assert any("broken_entry" in w for w in config.warnings)


def test_unlisted_source_is_inferred_from_the_clone() -> None:
    config = LegacyConfig()
    info = infer_source(
        "tg_something",
        config,
        clone_row={"display_name": "Some channel", "country": "RU", "tags_json": '["telegram"]'},
        observed_tiers=[3, 2],
        observed_languages=["ru", "ru", "en"],
    )
    assert info.source_type == "telegram"  # from the tg_ prefix
    assert info.name == "Some channel"
    assert info.tier == 2  # best tier seen on its processed documents
    assert info.config["language"] == "ru"  # most common document language
    assert info.region_tags == ["ru"]
    assert info.type_tags == ["telegram"]
    assert info.config["in_registry"] is False
    assert info.config["tier_origin"] == "clone"


def test_tier_defaults_to_three_and_stays_in_range() -> None:
    info = infer_source("mystery", LegacyConfig(), observed_tiers=[0, 9])
    assert info.tier == 3
    assert info.name == "mystery"


def test_processing_yaml_wins_over_clone_tier() -> None:
    config = LegacyConfig(tiers={"x": 1})
    assert infer_source("x", config, observed_tiers=[3]).tier == 1


def test_missing_config_files_warn(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    assert config.sources == {} and config.tiers == {}
    assert len(config.warnings) == 2
    assert load_config(None).warnings


def test_split_tags_dedupes_and_lowercases() -> None:
    assert split_tags(["Macro", "macro", "russia", "oil", " "]) == (
        ["russia"],
        ["oil"],
        ["macro"],
    )
