"""Source rows for the legacy archive: country, language, tags and tier.

Facts come from three places, most authoritative first:

1. trading-bot ``config/research_document_sources.yaml`` (country, language, tags, ...) and
   ``config/research_processing.yaml`` ``source_tiers``;
2. the serving clone's own ``research_sources`` table and ``research_doc_documents`` rows;
3. the ``source_id`` itself (``tg_*`` is a Telegram channel).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SOURCES_YAML = "research_document_sources.yaml"
PROCESSING_YAML = "research_processing.yaml"
DEFAULT_TIER = 3  # the schema default for sources.tier
TIER_RANGE = range(1, 6)

# yaml tags are one flat list; split them into the schema's three tag arrays.
_REGION_TAGS = frozenset(
    [
        "global",
        "russia",
        "ukraine",
        "europe",
        "eu",
        "china",
        "us",
        "uk",
        "japan",
        "asia",
        "cis",
        "india",
        "korea",
        "australia",
        "brazil",
        "middle_east",
        "eastern_europe",
        "central_asia",
        "italy",
        "hk",
        "asia_pacific",
        "indo_pacific",
        "eurasia",
        "emerging_markets",
        "em",
        "transatlantic",
        "uk_eu",
        "us_economy",
    ]
)
_ASSET_TAGS = frozenset(
    [
        "equities",
        "equity",
        "fixed_income",
        "fixed-income",
        "credit",
        "commodities",
        "oil",
        "gas",
        "gold",
        "energy",
        "bonds",
        "crypto",
        "metals",
        "coal",
        "lng",
        "uranium",
        "private_credit",
        "private_assets",
        "real_assets",
        "real_estate",
        "multi_asset",
        "etf",
        "funds",
        "clo",
        "municipal",
        "renewables",
        "ruble",
    ]
)


@dataclass(frozen=True)
class SourceInfo:
    """Everything needed to create one ``sources`` row."""

    slug: str
    name: str
    url: str | None = None
    source_type: str = "web"
    license_class: str = "unknown"
    region_tags: list[str] = field(default_factory=list)
    asset_tags: list[str] = field(default_factory=list)
    type_tags: list[str] = field(default_factory=list)
    tier: int = DEFAULT_TIER
    enabled: bool = True
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LegacyConfig:
    """Parsed trading-bot configuration (empty when the files are not available)."""

    sources: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    tiers: Mapping[str, int] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def load_config(config_dir: Path | None) -> LegacyConfig:
    """Read the two trading-bot yaml files; a missing file is a warning, not an error."""
    warnings: list[str] = []
    sources: dict[str, Mapping[str, Any]] = {}
    tiers: dict[str, int] = {}
    if config_dir is None:
        return LegacyConfig(warnings=("no config dir given; sources are inferred from the clone",))

    sources_path = config_dir / SOURCES_YAML
    if sources_path.is_file():
        data = yaml.safe_load(sources_path.read_text(encoding="utf-8")) or {}
        defaults = data.get("defaults") or {}
        for entry in data.get("sources") or []:
            if isinstance(entry, dict) and entry.get("source_id"):
                sources[str(entry["source_id"])] = {**defaults, **entry}
    else:
        warnings.append(f"{sources_path} not found")

    processing_path = config_dir / PROCESSING_YAML
    if processing_path.is_file():
        data = yaml.safe_load(processing_path.read_text(encoding="utf-8")) or {}
        for source_id, tier in (data.get("source_tiers") or {}).items():
            if isinstance(tier, int) and not isinstance(tier, bool) and tier in TIER_RANGE:
                tiers[str(source_id)] = tier
            else:
                warnings.append(f"ignoring invalid source_tiers entry {source_id}: {tier!r}")
    else:
        warnings.append(f"{processing_path} not found")
    return LegacyConfig(sources, tiers, tuple(warnings))


def split_tags(tags: Iterable[str]) -> tuple[list[str], list[str], list[str]]:
    """Split flat yaml tags into (region, asset, type) lists, keeping order, no duplicates."""
    region: list[str] = []
    asset: list[str] = []
    other: list[str] = []
    for raw in tags:
        tag = str(raw).strip().lower()
        if not tag:
            continue
        bucket = region if tag in _REGION_TAGS else asset if tag in _ASSET_TAGS else other
        if tag not in bucket:
            bucket.append(tag)
    return region, asset, other


def _license_class(access_mode: str | None, tags: Iterable[str]) -> str:
    if access_mode == "authenticated_manual" or "paywall" in tags:
        return "premium"
    if access_mode and access_mode.startswith("public_"):
        return "public"
    return "unknown"


def _json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except ValueError:
            return []
        return [str(item) for item in parsed] if isinstance(parsed, list) else []
    return []


def infer_source(
    source_id: str,
    config: LegacyConfig,
    clone_row: Mapping[str, Any] | None = None,
    observed_tiers: Iterable[int] = (),
    observed_languages: Iterable[str] = (),
) -> SourceInfo:
    """Build the ``sources`` row for ``source_id``.

    ``clone_row`` is the source's ``research_sources`` row in the serving clone;
    ``observed_tiers`` / ``observed_languages`` are the values on its processed documents.
    """
    entry: Mapping[str, Any] = config.sources.get(source_id) or {}
    clone: Mapping[str, Any] = clone_row or {}

    def pick(key: str) -> Any:
        value = entry.get(key)
        return value if value not in (None, "") else clone.get(key)

    tags = entry.get("tags")
    tags = list(tags) if isinstance(tags, list) else _json_list(clone.get("tags_json"))
    source_type = pick("source_type") or ("telegram" if source_id.startswith("tg_") else "web")
    country = pick("country")
    language = pick("language") or _most_common(observed_languages)
    access_mode = pick("access_mode")

    if source_id in config.tiers:
        tier = config.tiers[source_id]
        tier_origin = "research_processing.yaml"
    else:
        observed = [t for t in observed_tiers if t in TIER_RANGE]
        tier = min(observed) if observed else DEFAULT_TIER
        tier_origin = "clone" if observed else "default"

    region, asset, other = split_tags(tags)
    if country and str(country).lower() not in region:
        region.insert(0, str(country).lower())

    name = pick("display_name") or pick("provider") or source_id
    settings = {
        "legacy_source_id": source_id,
        "provider": pick("provider"),
        "country": country,
        "language": language,
        "access_mode": access_mode,
        "tier_origin": tier_origin,
        "in_registry": source_id in config.sources,
    }
    return SourceInfo(
        slug=source_id,
        name=str(name),
        url=pick("base_url"),
        source_type=str(source_type),
        license_class=_license_class(access_mode, tags),
        region_tags=region,
        asset_tags=asset,
        type_tags=other,
        tier=tier,
        enabled=bool(entry.get("enabled", clone.get("enabled", True))),
        config={k: v for k, v in settings.items() if v is not None},
    )


def _most_common(values: Iterable[str]) -> str | None:
    counts = Counter(v for v in values if v)
    return counts.most_common(1)[0][0] if counts else None
