"""Canonical RSS source catalogue and source-registry resolver.

Shared by ``mi import news-unified`` (historical/incremental parquet import) and the native
``rss`` collector so source slugs, feed URLs, tiers, tags, license classes, and publisher
timezones match trading-bot's ``config/feeds_ru.yaml`` and ``config/source_tiers.yaml``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.db.models import LicenseClass, Source


def slugify_rss_source(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "rss_source"


@dataclass(frozen=True)
class RssSourceSpec:
    slug: str
    name: str
    url: str | None
    language: str
    tier: int
    region_tags: tuple[str, ...]
    asset_tags: tuple[str, ...] = ()
    type_tags: tuple[str, ...] = ("news", "rss")
    license_class: LicenseClass = LicenseClass.PUBLIC
    timezone: str | None = None
    source_type: str = "rss"
    user_agent: str | None = None
    registry_aliases: tuple[str, ...] = ()


# Exact 14 Russian RSS feeds from trading-bot config/feeds_ru.yaml + tiers from source_tiers.yaml.
RUSSIAN_RSS_FEEDS: tuple[RssSourceSpec, ...] = (
    RssSourceSpec(
        slug="1prime_news",
        name="1Prime News",
        url="https://1prime.ru/export/rss2/index.xml",
        language="ru",
        tier=1,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "wire"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="interfax_general",
        name="Interfax General",
        url="https://www.interfax.ru/rss.asp",
        language="ru",
        tier=1,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "wire"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="kommersant_main",
        name="Kommersant Main",
        url="https://www.kommersant.ru/RSS/main.xml",
        language="ru",
        tier=2,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "business"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="kommersant_money",
        name="Kommersant Money",
        url="https://www.kommersant.ru/RSS/money.xml",
        language="ru",
        tier=2,
        region_tags=("russia", "RU"),
        asset_tags=("fixed_income", "equities", "fx"),
        type_tags=("news", "rss", "business", "finance"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="vedomosti_news",
        name="Vedomosti News",
        url="https://www.vedomosti.ru/rss/news",
        language="ru",
        tier=2,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "business"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="finam_analytics",
        name="Finam Analytics",
        url="https://www.finam.ru/analysis/conews/rsspoint/",
        language="ru",
        tier=2,
        region_tags=("russia", "RU"),
        asset_tags=("equities",),
        type_tags=("news", "rss", "equity_research"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="ria_news_archive",
        name="RIA News Archive",
        url="https://ria.ru/export/rss2/archive/index.xml",
        language="ru",
        tier=3,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "wire"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="tass_all_news",
        name="TASS All News",
        url="https://tass.ru/rss/v2.xml",
        language="ru",
        tier=3,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "wire"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="tass_english",
        name="TASS English",
        url="https://tass.com/rss/v2.xml",
        language="en",
        tier=3,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "wire"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="lenta_news",
        name="Lenta News",
        url="https://lenta.ru/rss/news",
        language="ru",
        tier=3,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="moscow_times",
        name="Moscow Times",
        url="https://www.themoscowtimes.com/rss/news",
        language="en",
        tier=3,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="rt_russian",
        name="RT Russian",
        url="https://russiatoday.ru/rss",
        language="ru",
        tier=4,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "state_media"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="rt_english",
        name="RT English",
        url="https://rt-english.com/rss/news/",
        language="en",
        tier=4,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "state_media"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
    RssSourceSpec(
        slug="sputnik_archive",
        name="Sputnik Archive",
        url="https://sputniknews.com/export/rss2/archive/index.xml",
        language="en",
        tier=4,
        region_tags=("russia", "RU"),
        type_tags=("news", "rss", "state_media"),
        license_class=LicenseClass.PUBLIC,
        timezone="Europe/Moscow",
    ),
)

# Global feeds present in trading-bot news_unified / feeds_ru.yaml / source_tiers.yaml.
GLOBAL_NEWS_UNIFIED_FEEDS: tuple[RssSourceSpec, ...] = (
    RssSourceSpec(
        slug="wsj_world",
        name="WSJ World",
        url="https://feeds.content.dowjones.io/public/rss/RSSWorldNews",
        language="en",
        tier=5,
        region_tags=("global", "us"),
        type_tags=("news", "rss"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="wsj_us_business",
        name="WSJ US Business",
        url="https://feeds.content.dowjones.io/public/rss/WSJcomUSBusiness",
        language="en",
        tier=5,
        region_tags=("us", "US", "global"),
        type_tags=("news", "rss", "business"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="wsj_tech",
        name="WSJ Tech",
        url="https://feeds.content.dowjones.io/public/rss/RSSWSJD",
        language="en",
        tier=5,
        region_tags=("us", "US", "global"),
        type_tags=("news", "rss", "technology"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="wsj_us_news",
        name="WSJ US News",
        url="https://feeds.content.dowjones.io/public/rss/RSSUSnews",
        language="en",
        tier=5,
        region_tags=("us", "US"),
        type_tags=("news", "rss"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="wsj_social_politics",
        name="WSJ Social Politics",
        url="https://feeds.content.dowjones.io/public/rss/socialpoliticsfeed",
        language="en",
        tier=5,
        region_tags=("us", "US", "global"),
        type_tags=("news", "rss", "politics"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="wsj_social_economy",
        name="WSJ Social Economy",
        url="https://feeds.content.dowjones.io/public/rss/socialeconomyfeed",
        language="en",
        tier=5,
        region_tags=("us", "US", "global"),
        type_tags=("news", "rss", "macro"),
        license_class=LicenseClass.PREMIUM,
        registry_aliases=("wsj_economy",),
    ),
    RssSourceSpec(
        slug="wsj_markets",
        name="WSJ Markets",
        url="https://feeds.content.dowjones.io/public/rss/RSSMarketsMain",
        language="en",
        tier=5,
        region_tags=("us", "US", "global"),
        asset_tags=("equities", "fixed_income"),
        type_tags=("news", "rss", "markets"),
        license_class=LicenseClass.PREMIUM,
        registry_aliases=("wsj_markets",),
    ),
    RssSourceSpec(
        slug="google_bloomberg_search",
        name="Google Bloomberg Search",
        url="https://news.google.com/rss/search?q=when:24h+allinurl:bloomberg.com&hl=en-US&gl=US&ceid=US:en",
        language="en",
        tier=5,
        region_tags=("global", "us"),
        type_tags=("news", "rss"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="bloomberg_markets",
        name="Bloomberg Markets",
        url="https://www.bloomberg.com/feeds/markets/news.rss",
        language="en",
        tier=5,
        region_tags=("global", "us"),
        asset_tags=("equities", "fixed_income", "fx", "commodities"),
        type_tags=("news", "rss", "markets"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="bloomberg_politics",
        name="Bloomberg Politics",
        url="https://www.bloomberg.com/feeds/politics/news.rss",
        language="en",
        tier=5,
        region_tags=("global", "us"),
        type_tags=("news", "rss", "politics"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="bloomberg_economics",
        name="Bloomberg Economics",
        url="https://www.bloomberg.com/feeds/economics/news.rss",
        language="en",
        tier=5,
        region_tags=("global", "us"),
        type_tags=("news", "rss", "macro"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="ft_world",
        name="FT World",
        url="https://www.ft.com/world?format=rss",
        language="en",
        tier=5,
        region_tags=("global", "uk", "europe"),
        type_tags=("news", "rss"),
        license_class=LicenseClass.PREMIUM,
    ),
    RssSourceSpec(
        slug="ft_companies",
        name="FT Companies",
        url="https://www.ft.com/companies?format=rss",
        language="en",
        tier=5,
        region_tags=("global", "uk", "europe"),
        asset_tags=("equities",),
        type_tags=("news", "rss", "business"),
        license_class=LicenseClass.PREMIUM,
        registry_aliases=("ft_companies",),
    ),
    RssSourceSpec(
        slug="ft_markets",
        name="FT Markets",
        url="https://www.ft.com/markets?format=rss",
        language="en",
        tier=5,
        region_tags=("global", "uk", "europe"),
        asset_tags=("equities", "fixed_income", "fx"),
        type_tags=("news", "rss", "markets"),
        license_class=LicenseClass.PREMIUM,
        registry_aliases=("ft_markets",),
    ),
    RssSourceSpec(
        slug="marketwatch",
        name="MarketWatch",
        url="https://www.marketwatch.com/rss/topstories",
        language="en",
        tier=5,
        region_tags=("us", "US", "global"),
        asset_tags=("equities",),
        type_tags=("news", "rss", "markets"),
        license_class=LicenseClass.PUBLIC,
    ),
    RssSourceSpec(
        slug="sec_8k_filings",
        name="SEC 8-K Filings",
        url="https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&owner=exclude&count=100&output=atom",
        language="en",
        tier=5,
        region_tags=("us", "US"),
        asset_tags=("equities",),
        type_tags=("regulatory", "rss", "filings"),
        license_class=LicenseClass.PUBLIC,
        user_agent="MarketIntelligence Research research@example.com",
        registry_aliases=("sec_edgar_latest",),
    ),
    RssSourceSpec(
        slug="barrons",
        name="Barron's",
        url=None,
        language="en",
        tier=5,
        region_tags=("us", "US", "global"),
        asset_tags=("equities",),
        type_tags=("news", "markets"),
        license_class=LicenseClass.PREMIUM,
        source_type="web",
        registry_aliases=("barrons_magazine", "barrons_market_data", "barrons_lists_rankings"),
    ),
    RssSourceSpec(
        slug="investors_business_daily",
        name="Investor's Business Daily",
        url=None,
        language="en",
        tier=5,
        region_tags=("us", "US"),
        asset_tags=("equities",),
        type_tags=("news", "markets"),
        license_class=LicenseClass.PREMIUM,
    ),
)

ALL_KNOWN_RSS_SPECS: tuple[RssSourceSpec, ...] = RUSSIAN_RSS_FEEDS + GLOBAL_NEWS_UNIFIED_FEEDS

SPECS_BY_SLUG: dict[str, RssSourceSpec] = {s.slug: s for s in ALL_KNOWN_RSS_SPECS}
SPECS_BY_NAME_LOWER: dict[str, RssSourceSpec] = {s.name.lower(): s for s in ALL_KNOWN_RSS_SPECS}


def spec_for_source_name(source_name: str) -> RssSourceSpec:
    """Return known :class:`RssSourceSpec` for ``source_name``, or synthesize a default RSS spec."""
    cleaned = source_name.strip()
    known = SPECS_BY_NAME_LOWER.get(cleaned.lower()) or SPECS_BY_SLUG.get(cleaned.lower())
    if known is not None:
        return known
    return RssSourceSpec(
        slug=f"rss_{slugify_rss_source(cleaned)}",
        name=cleaned,
        url=None,
        language="en",
        tier=3,
        region_tags=("global",),
        type_tags=("news", "rss"),
        license_class=LicenseClass.UNKNOWN,
    )


def _is_tier_stub(row: Source) -> bool:
    cfg = row.config or {}
    return bool(cfg.get("stub") is True and row.url is None)


def _spec_config(spec: RssSourceSpec) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "language": spec.language,
        "news_unified_source": spec.name,
    }
    if spec.timezone:
        cfg["timezone"] = spec.timezone
    if spec.url:
        cfg["feed_url"] = spec.url
    if spec.user_agent:
        cfg["user_agent"] = spec.user_agent
    return cfg


def resolve_or_create_rss_source(
    session: Session,
    source_name: str,
    *,
    enabled_on_create: bool = False,
) -> tuple[Source, bool]:
    """Map ``source_name`` to an existing registry ``Source`` (promoting ``tier-*`` stubs in place)
    or create a missing ``rss`` ``Source`` row with tier/tags.

    Returns ``(source_row, created)``.
    """
    spec = spec_for_source_name(source_name)

    # 1. Exact slug match or explicit registry alias slug match
    candidate_slugs = [spec.slug, *spec.registry_aliases]
    for cand_slug in candidate_slugs:
        existing = session.scalar(select(Source).where(Source.slug == cand_slug))
        if existing is not None:
            if _is_tier_stub(existing):
                _promote_stub(session, existing, spec)
            return existing, False

    # 2. Case-insensitive name match (catches both non-stub registry rows and tier-* stubs)
    by_name = session.scalar(
        select(Source).where(func.lower(Source.name) == source_name.strip().lower())
    )
    if by_name is not None:
        if _is_tier_stub(by_name):
            _promote_stub(session, by_name, spec)
        return by_name, False

    # 3. Match by config['news_unified_source']
    by_cfg = session.scalar(
        select(Source).where(Source.config["news_unified_source"].astext == source_name.strip())
    )
    if by_cfg is not None:
        return by_cfg, False

    # 4. Create missing RSS source row
    slug = _available_slug(session, spec.slug)
    row = Source(
        slug=slug,
        name=spec.name,
        url=spec.url,
        source_type=spec.source_type,
        license_class=spec.license_class,
        region_tags=list(spec.region_tags),
        asset_tags=list(spec.asset_tags),
        type_tags=list(spec.type_tags),
        tier=spec.tier,
        enabled=enabled_on_create,
        config=_spec_config(spec),
    )
    session.add(row)
    session.flush()
    return row, True


def _available_slug(session: Session, base_slug: str) -> str:
    if session.scalar(select(Source.id).where(Source.slug == base_slug)) is None:
        return base_slug
    idx = 2
    while True:
        cand = f"{base_slug}_{idx}"
        if session.scalar(select(Source.id).where(Source.slug == cand)) is None:
            return cand
        idx += 1


def _promote_stub(session: Session, row: Source, spec: RssSourceSpec) -> None:
    """Promote a ``mi collect import-sources`` tier-only stub row into a typed RSS source."""
    if (
        row.slug.startswith("tier-")
        and session.scalar(select(Source.id).where(Source.slug == spec.slug, Source.id != row.id))
        is None
    ):
        row.slug = spec.slug
    row.source_type = spec.source_type
    if row.url is None and spec.url is not None:
        row.url = spec.url
    if row.license_class is LicenseClass.UNKNOWN and spec.license_class is not LicenseClass.UNKNOWN:
        row.license_class = spec.license_class
    if not row.region_tags and spec.region_tags:
        row.region_tags = list(spec.region_tags)
    if not row.asset_tags and spec.asset_tags:
        row.asset_tags = list(spec.asset_tags)
    if not row.type_tags and spec.type_tags:
        row.type_tags = list(spec.type_tags)
    old_cfg = {k: v for k, v in (row.config or {}).items() if k != "stub"}
    row.config = {**_spec_config(spec), **old_cfg}
    session.flush()
