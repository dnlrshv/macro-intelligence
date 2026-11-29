"""Focused tests for the native RSS/Atom collector, polite polling, full-text rules, and scheduler dispatch.

All HTTP traffic stays on local 127.0.0.1 ``Site`` fixtures or ``httpx.MockTransport`` — zero network calls.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import httpx
import pytest
import yaml
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors.http import PoliteClient
from mi.collectors.rss_sources import RUSSIAN_RSS_FEEDS
from mi.collectors.scheduler import collect_now, schedule_day, work
from mi.core.settings import Settings, get_settings
from mi.db.models import (
    Chunk,
    Document,
    FetchState,
    Job,
    LicenseClass,
    PublishedAtConfidence,
    Source,
    SourceCoverage,
)
from mi.retrieval import SearchFilters, search

from .conftest import Site, add_source, make_pdf

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_PATH = REPO_ROOT / "config" / "rss-feeds.example.yaml"
GLOBAL_FEED_SLUGS = (
    "wsj_world",
    "wsj_us_business",
    "wsj_tech",
    "wsj_us_news",
    "wsj_social_politics",
    "wsj_social_economy",
    "wsj_markets_rss",
    "google_bloomberg_search",
    "bloomberg_markets",
    "bloomberg_politics",
    "bloomberg_economics",
    "ft_world",
    "ft_companies_rss",
    "ft_markets_rss",
    "marketwatch",
    "sec_8k_filings",
)


def _rss2_xml(*items: tuple[str, str, str, str, str]) -> str:
    """Build RSS 2.0 XML from ``(guid, title, link, summary, pub_date)`` tuples."""
    rendered = []
    for guid, title, link, summary, pub_date in items:
        pub_tag = f"<pubDate>{pub_date}</pubDate>" if pub_date else ""
        rendered.append(
            f"<item><guid>{guid}</guid><title>{title}</title>"
            f"<link>{link}</link><description>{summary}</description>{pub_tag}</item>"
        )
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">'
        "<channel><title>Test Feed</title>" + "".join(rendered) + "</channel></rss>"
    )


def _atom_xml(*entries: tuple[str, str, str, str, str]) -> str:
    """Build Atom 1.0 XML from ``(entry_id, title, link, summary, published)`` tuples."""
    rendered = []
    for entry_id, title, link, summary, published in entries:
        rendered.append(
            f"<entry><id>{entry_id}</id><title>{title}</title>"
            f'<link rel="alternate" href="{link}"/>'
            f"<summary>{summary}</summary><published>{published}</published>"
            f"<author><name>Macro Desk</name></author></entry>"
        )
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom"><title>Atom Macro</title>'
        + "".join(rendered)
        + "</feed>"
    )


def _rdf_xml(item_id: str, title: str, link: str, desc: str, dc_date: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns="http://purl.org/rss/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<channel><title>RDF Feed</title></channel>"
        f'<item rdf:about="{item_id}"><title>{title}</title><link>{link}</link>'
        f"<description>{desc}</description><dc:date>{dc_date}</dc:date></item>"
        "</rdf:RDF>"
    )


def test_feed_parser_isolates_invalid_links_and_rejects_unsafe_schemes() -> None:
    from mi.collectors.rss import parse_feed_xml

    xml = (
        "<rss version='2.0'><channel>"
        "<item><guid>javascript</guid><title>Unsafe</title>"
        "<link>javascript:alert(1)</link><description>body</description></item>"
        "<item><guid>malformed</guid><title>Malformed</title>"
        "<link>http://[::1/bad</link><description>body</description></item>"
        "<item><guid>good</guid><title>Good</title><link>/story</link>"
        "<description>body</description></item>"
        "</channel></rss>"
    )
    items = parse_feed_xml(xml.encode(), feed_url="https://news.example/feed.xml")
    assert [item.link for item in items] == [None, None, "https://news.example/story"]


@pytest.mark.db
def test_shipped_rss_template_matches_trading_bot_russian_feeds_and_syncs_sources(
    engine: Engine,
) -> None:
    from mi.collectors.rss import load_rss_config, sync_rss_sources

    assert TEMPLATE_PATH.is_file(), f"missing shipped template {TEMPLATE_PATH}"
    cfg = load_rss_config(TEMPLATE_PATH)

    expected_by_slug = {spec.slug: spec for spec in RUSSIAN_RSS_FEEDS}
    assert set(cfg.feeds) == set(expected_by_slug) | set(GLOBAL_FEED_SLUGS)
    for slug, expected in expected_by_slug.items():
        feed = cfg.feeds[slug]
        assert feed.url == expected.url
        assert feed.name == expected.name
        assert feed.tier == expected.tier
        assert feed.language == expected.language
        assert feed.timezone == "Europe/Moscow"
        assert "russia" in feed.region_tags

    # Pre-seed a tier-stub and a my_pick row to ensure sync promotes stubs and keeps my_pick
    with Session(engine) as s, s.begin():
        s.add(
            Source(
                slug="tier-interfax-general",
                name="Interfax General",
                url=None,
                source_type="news",
                tier=1,
                my_pick=True,
                enabled=False,
                config={"stub": True},
            )
        )

    sync_res = sync_rss_sources(engine, cfg)
    assert len(sync_res.slugs) == 30
    assert sync_res.created == 29 and sync_res.updated == 1

    with Session(engine) as s:
        rows = {r.slug: r for r in s.scalars(select(Source))}
        assert len(rows) == 30
        ifx = rows["interfax_general"]
        assert ifx.source_type == "rss"
        assert ifx.url == "https://www.interfax.ru/rss.asp"
        assert ifx.tier == 1
        assert ifx.my_pick is True
        assert ifx.enabled is True
        assert "rss" in ifx.type_tags


@pytest.mark.db
def test_owner_config_file_overrides_urls_and_rejects_malformed_yaml(
    engine: Engine, site: Site, settings: Settings, tmp_path: Path
) -> None:
    from mi.collectors.rss import RssConfigError, load_rss_config, sync_rss_sources

    site.add(
        "/override.xml",
        _rss2_xml(
            (
                "ov-1",
                "Owner Override Feed Item",
                site.url("/items/1"),
                "Custom feed body from owner config.",
                "Wed, 11 Nov 2026 10:00:00 +0300",
            )
        ),
        content_type="application/rss+xml; charset=utf-8",
    )

    owner_cfg_path = settings.data_root / "etc" / "rss-feeds.yaml"
    owner_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    owner_cfg_path.write_text(
        yaml.safe_dump(
            {
                "defaults": {
                    "min_host_interval_seconds": 0.0,
                    "jitter_seconds": 0.0,
                    "fetch_full_text": False,
                },
                "feeds": [
                    {
                        "slug": "tass_all_news",
                        "name": "TASS All News",
                        "url": "https://tass.ru/rss/v2.xml",
                        "language": "ru",
                        "tier": 3,
                        "region_tags": ["russia", "RU"],
                        "timezone": "Europe/Moscow",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sync_rss_sources(engine, load_rss_config(owner_cfg_path))

    # Owner edits the YAML URL on disk without re-running sync -> RssCollector picks up override!
    owner_cfg_path.write_text(
        yaml.safe_dump(
            {
                "defaults": {
                    "min_host_interval_seconds": 0.0,
                    "jitter_seconds": 0.0,
                    "fetch_full_text": False,
                },
                "feeds": [
                    {
                        "slug": "tass_all_news",
                        "name": "TASS All News",
                        "url": site.url("/override.xml"),
                        "language": "ru",
                        "tier": 3,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    results = collect_now(engine, ["tass_all_news"], settings=settings)
    assert len(results) == 1 and results[0].status == "ok" and results[0].stats.documents_new == 1
    assert site.paths() == ["/override.xml"]

    # Reject malformed owner configs cleanly
    bad_scheme = tmp_path / "bad_scheme.yaml"
    bad_scheme.write_text(
        "feeds:\n  - slug: bad\n    name: Bad\n    url: file:///etc/passwd\n", encoding="utf-8"
    )
    with pytest.raises(RssConfigError, match="http"):
        load_rss_config(bad_scheme)

    bad_keys = tmp_path / "bad_keys.yaml"
    bad_keys.write_text(
        "feeds:\n  - slug: bad\n    name: Bad\n    url: https://example.com/rss\n    bogus_key: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(RssConfigError, match="bogus_key"):
        load_rss_config(bad_keys)


@pytest.mark.db
def test_rss_collector_parses_rss2_atom_rdf_encodings_and_populates_blobs_chunks_clusters(
    engine: Engine, site: Site, settings: Settings
) -> None:
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    shared_story = (
        "Минфин России и Банк России согласовали параметры бюджетного правила и объем "
        "операций с юанем и золотом на внутреннем валютном рынке в ноябре."
    )

    # 1) RSS 2.0 encoded in windows-1251 (like www.interfax.ru/rss.asp) + naive MSK timestamp
    cp1251_rss = (
        '<?xml version="1.0" encoding="windows-1251"?>'
        '<rss version="2.0"><channel><title>Интерфакс</title>'
        "<item><guid>ifx-501</guid>"
        "<title>Интерфакс: Минфин и ЦБ согласовали операции на валютном рынке в ноябре</title>"
        f"<link>{site.url('/ifx/501')}</link>"
        f"<description>{shared_story}</description>"
        "<pubDate>2026-11-12 11:30:00</pubDate>"
        "</item>"
        "<item><guid>ifx-bad-date</guid>"
        "<title>Сообщение без корректной даты публикации</title>"
        f"<link>{site.url('/ifx/502')}</link>"
        "<description>Краткий текст сообщения.</description>"
        "<pubDate>2099-01-01T00:00:00Z</pubDate>"
        "</item>"
        "</channel></rss>"
    ).encode("windows-1251")
    site.add("/interfax.xml", cp1251_rss, content_type="application/rss+xml; charset=windows-1251")

    # 2) Atom 1.0 feed reposting the same Russian macro story -> shares story_cluster_id!
    site.add(
        "/ria_atom.xml",
        _atom_xml(
            (
                "urn:ria:501",
                "Минфин и ЦБ согласовали операции на валютном рынке в ноябре — РИА Новости",
                site.url("/ria/501"),
                shared_story,
                "2026-11-12T08:35:00Z",
            )
        ),
        content_type="application/atom+xml; charset=utf-8",
    )

    # 3) RSS 1.0 / RDF feed
    site.add(
        "/rdf.xml",
        _rdf_xml(
            site.url("/rdf/1"),
            "ECB Monthly Liquidity Bulletin",
            site.url("/rdf/1"),
            "Eurosystem excess liquidity declined moderately.",
            "2026-11-12T09:00:00Z",
        ),
        content_type="application/rdf+xml; charset=utf-8",
    )

    add_source(
        engine,
        "interfax_general",
        site.url("/interfax.xml"),
        source_type="rss",
        config={"language": "ru", "timezone": "Europe/Moscow", "request_delay_seconds": 0},
    )
    add_source(
        engine,
        "ria_news_archive",
        site.url("/ria_atom.xml"),
        source_type="rss",
        config={"language": "ru", "timezone": "Europe/Moscow", "request_delay_seconds": 0},
    )
    add_source(
        engine,
        "ecb_rdf",
        site.url("/rdf.xml"),
        source_type="rss",
        config={"language": "en", "request_delay_seconds": 0},
    )

    results = collect_now(engine, None, settings=settings, now=lambda: now)
    assert [r.status for r in results] == ["ok", "ok", "ok"]
    assert sum(r.stats.documents_new for r in results) == 4

    with Session(engine) as s:
        by_ext = {d.meta["external_id"]: d for d in s.scalars(select(Document))}
        assert set(by_ext) == {"ifx-501", "ifx-bad-date", "urn:ria:501", site.url("/rdf/1")}

        # Naive timestamp 11:30 on Russian feed -> 08:30 UTC with Europe/Moscow provenance
        d_ifx = by_ext["ifx-501"]
        assert d_ifx.published_at == datetime(2026, 11, 12, 8, 30, tzinfo=UTC)
        assert d_ifx.published_at_tz == "Europe/Moscow"
        assert d_ifx.published_at_confidence is PublishedAtConfidence.HIGH
        assert d_ifx.available_at == now

        # Out-of-bounds date -> UNKNOWN
        d_bad = by_ext["ifx-bad-date"]
        assert d_bad.published_at is None
        assert d_bad.published_at_confidence is PublishedAtConfidence.UNKNOWN

        # Cross-feed repost clustered together
        d_ria = by_ext["urn:ria:501"]
        assert d_ifx.story_cluster_id is not None
        assert d_ifx.story_cluster_id == d_ria.story_cluster_id
        assert d_ria.authors == ["Macro Desk"]

        # Chunks created for every document and blobs live under guarded data root
        for doc in by_ext.values():
            assert doc.blob_sha is not None
            blob_path = settings.data_root / "blobs" / doc.blob_sha[:2] / doc.blob_sha
            assert blob_path.is_file()
            assert (
                s.scalar(select(func.count()).select_from(Chunk).where(Chunk.document_id == doc.id))
                >= 1
            )

    # Search finds the Cyrillic CP1251 document
    hits = search(engine, "бюджетного правила юанем", filters=SearchFilters(as_of=now))
    assert len(hits) >= 2

    # Updating an item's summary in the feed creates a content revision (content_version=2)
    later = datetime(2026, 11, 12, 13, 0, tzinfo=UTC)
    site.add(
        "/rdf.xml",
        _rdf_xml(
            site.url("/rdf/1"),
            "ECB Monthly Liquidity Bulletin (Revised)",
            site.url("/rdf/1"),
            "Eurosystem excess liquidity declined by EUR 42bn after TLTRO repayments.",
            "2026-11-12T09:00:00Z",
        ),
        content_type="application/rdf+xml; charset=utf-8",
    )
    [upd_res] = collect_now(engine, ["ecb_rdf"], settings=settings, now=lambda: later)
    assert upd_res.stats.documents_updated == 1
    with Session(engine) as s:
        doc_rdf = s.scalar(select(Document).where(Document.url == site.url("/rdf/1")))
        assert doc_rdf is not None
        assert doc_rdf.content_version == 2
        assert doc_rdf.edited_at == later
        assert len(doc_rdf.meta.get("revisions", [])) == 1


@pytest.mark.db
def test_rss_collector_rejects_non_feed_html_challenge_without_caching_validators(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.add(
        "/rss.xml",
        "<html><head><title>Just a moment...</title></head><body>Checking your browser</body></html>",
        content_type="text/html",
        etag='"bad-etag"',
    )
    ref = add_source(
        engine,
        "challenged_rss",
        site.url("/rss.xml"),
        source_type="rss",
        config={"request_delay_seconds": 0},
    )
    [res] = collect_now(engine, ["challenged_rss"], settings=settings)
    assert res.status == "error"
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(Document)) == 0
        assert (
            s.scalar(
                select(func.count()).select_from(FetchState).where(FetchState.source_id == ref.id)
            )
            == 0
        )


@pytest.mark.db
def test_polite_polling_enforces_per_host_min_interval_and_jitter_across_same_host_feeds(
    engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_a = Site(host="127.0.0.1")
    host_b = Site(host="localhost")
    try:
        host_a.add(
            "/main.xml",
            _rss2_xml(
                ("k1", "Kommersant 1", host_a.url("/doc/1"), "Body 1", "2026-11-12T08:00:00Z")
            ),
            content_type="application/rss+xml",
        )
        host_a.add(
            "/money.xml",
            _rss2_xml(
                ("k2", "Kommersant 2", host_a.url("/doc/2"), "Body 2", "2026-11-12T08:05:00Z")
            ),
            content_type="application/rss+xml",
        )
        host_b.add(
            "/tass.xml",
            _rss2_xml(("t1", "TASS 1", host_b.url("/doc/3"), "Body 3", "2026-11-12T08:10:00Z")),
            content_type="application/rss+xml",
        )

        add_source(
            engine,
            "kommersant_main",
            host_a.url("/main.xml"),
            source_type="rss",
            config={
                "min_host_interval_seconds": 2.0,
                "jitter_seconds": 1.0,
                "user_agent": "rss-test",
            },
        )
        add_source(
            engine,
            "kommersant_money",
            host_a.url("/money.xml"),
            source_type="rss",
            config={
                "min_host_interval_seconds": 2.0,
                "jitter_seconds": 1.0,
                "user_agent": "rss-test",
            },
        )
        add_source(
            engine,
            "tass_all_news",
            host_b.url("/tass.xml"),
            source_type="rss",
            config={"min_host_interval_seconds": 2.0, "jitter_seconds": 1.0},
        )

        mono = [100.0]
        slept: list[float] = []
        rng_vals = iter([0.5, 0.25, 0.75])

        def fake_sleep(sec: float) -> None:
            slept.append(sec)
            mono[0] += sec

        made_clients: list[PoliteClient] = []

        def make_shared_client(*, delay_seconds: float = 0.0) -> PoliteClient:
            client = PoliteClient(
                delay_seconds=delay_seconds,
                jitter_seconds=0,
                sleep=fake_sleep,
                monotonic=lambda: mono[0],
                rng=lambda: next(rng_vals, 0.5),
            )
            made_clients.append(client)
            return client

        import mi.collectors.scheduler as scheduler_module

        monkeypatch.setattr(scheduler_module, "PoliteClient", make_shared_client)
        results = collect_now(
            engine,
            ["kommersant_main", "kommersant_money", "tass_all_news"],
            settings=settings,
        )

        assert [r.status for r in results] == ["ok", "ok", "ok"]
        # First request to host_a (127.0.0.1): 0 sleep.
        # Second request to host_a (127.0.0.1): sleeps min_interval (2.0) + jitter (0.5 * 1.0) = 2.5s!
        # First request to host_b (localhost): independent host clock -> 0 sleep!
        assert len(slept) == 1
        assert slept[0] == pytest.approx(2.5)
        assert len(made_clients) == 1
    finally:
        host_a.close()
        host_b.close()


@pytest.mark.db
def test_polite_polling_etag_and_last_modified_conditional_get_304(
    engine: Engine, site: Site, settings: Settings
) -> None:
    lm = "Wed, 11 Nov 2026 10:00:00 GMT"
    site.add(
        "/feed.xml",
        _rss2_xml(
            ("g1", "Headline 1", site.url("/a/1"), "Summary 1", "2026-11-11T09:00:00Z"),
            ("g2", "Headline 2", site.url("/a/2"), "Summary 2", "2026-11-11T09:30:00Z"),
        ),
        content_type="application/rss+xml",
        etag='"feed-v1"',
        last_modified=lm,
    )
    ref = add_source(
        engine,
        "ria_news_archive",
        site.url("/feed.xml"),
        source_type="rss",
        config={"request_delay_seconds": 0},
    )

    # Poll 1: unconditional GET -> 200, 2 new docs
    [r1] = collect_now(engine, ["ria_news_archive"], settings=settings)
    assert r1.status == "ok" and r1.stats.documents_new == 2 and r1.stats.not_modified == 0

    # Poll 2: conditional GET sends If-None-Match & If-Modified-Since -> 304 Not Modified
    [r2] = collect_now(engine, ["ria_news_archive"], settings=settings)
    assert r2.status == "ok"
    assert (
        r2.stats.not_modified == 1 and r2.stats.pages_fetched == 0 and r2.stats.documents_new == 0
    )
    second_hit = site.hits("/feed.xml")[1]
    assert second_hit.status == 304
    assert second_hit.headers.get("if-none-match") == '"feed-v1"'
    assert second_hit.headers.get("if-modified-since") == lm

    with Session(engine) as s:
        cov = s.get(SourceCoverage, ref.id)
        assert cov is not None and cov.last_status == "ok" and cov.last_not_modified == 1

    # Poll 3: feed updates to v2 with a 3rd item -> 200, 1 new, 2 unchanged
    site.add(
        "/feed.xml",
        _rss2_xml(
            ("g1", "Headline 1", site.url("/a/1"), "Summary 1", "2026-11-11T09:00:00Z"),
            ("g2", "Headline 2", site.url("/a/2"), "Summary 2", "2026-11-11T09:30:00Z"),
            ("g3", "Headline 3", site.url("/a/3"), "Summary 3", "2026-11-11T10:15:00Z"),
        ),
        content_type="application/rss+xml",
        etag='"feed-v2"',
        last_modified="Wed, 11 Nov 2026 10:15:00 GMT",
    )
    [r3] = collect_now(engine, ["ria_news_archive"], settings=settings)
    assert r3.status == "ok" and r3.stats.documents_new == 1 and r3.stats.documents_unchanged == 2


@pytest.mark.db
def test_optional_full_text_fetch_when_allowed_and_fallback_when_disallowed_or_junk(
    engine: Engine, site: Site, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This integration test intentionally uses the local Site fixture for article fetches.
    import mi.collectors.rss as rss_module

    validate_destination = rss_module._validate_article_destination

    def validate_test_site_or_public_url(url: str) -> None:
        if urlparse(url).netloc == urlparse(site.base).netloc:
            return
        validate_destination(url)

    monkeypatch.setattr(
        rss_module, "_validate_article_destination", validate_test_site_or_public_url
    )
    site.add(
        "/articles/good",
        (
            "<html><head><title>Full Report</title></head><body><article>"
            "<p>Detailed central bank liquidity projection covering repo auctions, "
            "autonomous factors, and reserve averaging across the fourth quarter.</p>"
            "<p>Analysts expect overnight money-market spreads to remain compressed.</p>"
            "</article></body></html>"
        ),
        content_type="text/html; charset=utf-8",
    )
    site.add(
        "/articles/junk",
        (
            "<html><head><title>Subscribe</title></head><body>"
            "<p>Please enable JavaScript and subscribe to continue reading this article.</p>"
            "</body></html>"
        ),
        content_type="text/html; charset=utf-8",
    )
    site.add(
        "/denied/secret",
        "<html><body><p>Should never be requested.</p></body></html>",
        content_type="text/html; charset=utf-8",
    )
    site.add("/articles/file.pdf", make_pdf("Not article HTML"), content_type="application/pdf")

    feed_xml = _rss2_xml(
        (
            "ft-good",
            "Liquidity Projection",
            site.url("/articles/good"),
            "Short RSS teaser.",
            "2026-11-12T08:00:00Z",
        ),
        (
            "ft-junk",
            "Paywall Stub Item",
            site.url("/articles/junk"),
            "Fallback RSS summary kept.",
            "2026-11-12T08:05:00Z",
        ),
        (
            "ft-deny",
            "Denied Path Item",
            site.url("/denied/secret"),
            "Summary for denied URL.",
            "2026-11-12T08:10:00Z",
        ),
        (
            "ft-gnews",
            "Google Redirect Item",
            "https://news.google.com/rss/articles/CBMi12345",
            "Summary for Google News wrapper.",
            "2026-11-12T08:15:00Z",
        ),
        (
            "ft-pdf",
            "PDF Item",
            site.url("/articles/file.pdf"),
            "PDF link summary is retained.",
            "2026-11-12T08:20:00Z",
        ),
    )
    site.add("/public_rss.xml", feed_xml, content_type="application/rss+xml")
    site.add("/premium_rss.xml", feed_xml, content_type="application/rss+xml")

    # 1) Public source with fetch_full_text=True and link_deny on /denied/
    add_source(
        engine,
        "public_wire",
        site.url("/public_rss.xml"),
        source_type="rss",
        license_class=LicenseClass.PUBLIC,
        config={
            "request_delay_seconds": 0,
            "jitter_seconds": 0,
            "fetch_full_text": True,
            "extract": {"link_deny": [r".*/denied/.*"]},
        },
    )
    # 2) Premium source even with fetch_full_text=True -> full-text scraping disallowed!
    add_source(
        engine,
        "premium_wire",
        site.url("/premium_rss.xml"),
        source_type="rss",
        license_class=LicenseClass.PREMIUM,
        config={
            "request_delay_seconds": 0,
            "jitter_seconds": 0,
            "fetch_full_text": True,
        },
    )

    results = collect_now(engine, ["public_wire", "premium_wire"], settings=settings)
    assert [r.status for r in results] == ["ok", "ok"]

    # Denied URL and Google News redirect were NEVER requested; premium_wire NEVER fetched articles!
    assert "/denied/secret" not in site.paths()
    assert len(site.hits("/articles/good")) == 1
    assert len(site.hits("/articles/junk")) == 1

    with Session(engine) as s:
        pub_src = s.scalar(select(Source).where(Source.slug == "public_wire"))
        prem_src = s.scalar(select(Source).where(Source.slug == "premium_wire"))
        assert pub_src is not None and prem_src is not None

        pub_docs = {
            d.meta["external_id"]: d
            for d in s.scalars(select(Document).where(Document.source_id == pub_src.id))
        }
        assert pub_docs["ft-good"].meta["full_text_fetched"] is True
        assert "autonomous factors, and reserve averaging" in (pub_docs["ft-good"].clean_text or "")

        # Junk stub fell back cleanly to RSS summary
        assert pub_docs["ft-junk"].meta["full_text_fetched"] is False
        assert "Fallback RSS summary kept." in (pub_docs["ft-junk"].clean_text or "")

        # Denied & Google News kept RSS summary without fetching
        assert pub_docs["ft-deny"].meta["full_text_fetched"] is False
        assert pub_docs["ft-gnews"].meta["full_text_fetched"] is False
        assert pub_docs["ft-pdf"].meta["full_text_fetched"] is False
        assert "PDF link summary is retained." in (pub_docs["ft-pdf"].clean_text or "")

        prem_docs = {
            d.meta["external_id"]: d
            for d in s.scalars(select(Document).where(Document.source_id == prem_src.id))
        }
        assert prem_docs["ft-good"].meta["full_text_fetched"] is False
        assert "Short RSS teaser." in (prem_docs["ft-good"].clean_text or "")

    # Re-polling public_wire when feed XML is re-served (no ETag) does NOT re-fetch /articles/good!
    [again] = collect_now(engine, ["public_wire"], settings=settings)
    assert again.status == "ok" and again.stats.documents_unchanged == 5
    assert len(site.hits("/articles/good")) == 1


@pytest.mark.db
def test_full_text_document_survives_later_summary_only_fetch_failure(
    engine: Engine, site: Site, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.collectors.rss as rss_module

    validate_destination = rss_module._validate_article_destination

    def validate_test_site_or_public_url(url: str) -> None:
        if urlparse(url).netloc == urlparse(site.base).netloc:
            return
        validate_destination(url)

    monkeypatch.setattr(
        rss_module, "_validate_article_destination", validate_test_site_or_public_url
    )
    article = (
        "<html><body><article><p>Full archived article body with detailed analysis of "
        "central bank liquidity, reserve balances, repo operations and market funding "
        "conditions through the coming quarter.</p></article></body></html>"
    )
    site.add("/article", article, content_type="text/html; charset=utf-8")
    site.add(
        "/feed.xml",
        _rss2_xml(("stable-guid", "Liquidity outlook", site.url("/article"), "Short teaser", "")),
        content_type="application/rss+xml",
    )
    add_source(
        engine,
        "full_text_retry_wire",
        site.url("/feed.xml"),
        source_type="rss",
        license_class=LicenseClass.PUBLIC,
        config={"request_delay_seconds": 0, "fetch_full_text": True},
    )
    first_at = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    [first] = collect_now(engine, ["full_text_retry_wire"], settings=settings, now=lambda: first_at)
    assert first.stats.documents_new == 1

    with Session(engine) as s:
        original = s.scalar(
            select(Document).where(Document.meta["external_id"].astext == "stable-guid")
        )
        assert original is not None
        original_text = original.clean_text
        original_available_at = original.available_at
        original_edited_at = original.edited_at
        original_version = original.content_version
        assert "Full archived article body" in (original_text or "")

    site.add("/article", "temporarily unavailable", status=503, content_type="text/html")
    site.add(
        "/feed.xml",
        _rss2_xml(
            ("stable-guid", "Liquidity outlook", site.url("/article"), "Changed short teaser", "")
        ),
        content_type="application/rss+xml",
    )
    second_at = datetime(2026, 11, 13, 12, 0, tzinfo=UTC)
    [second] = collect_now(
        engine, ["full_text_retry_wire"], settings=settings, now=lambda: second_at
    )
    assert second.stats.errors
    failed_fetch_count = len(site.hits("/article"))
    [third] = collect_now(
        engine,
        ["full_text_retry_wire"],
        settings=settings,
        now=lambda: datetime(2026, 11, 14, 12, 0, tzinfo=UTC),
    )
    assert third.stats.errors and len(site.hits("/article")) > failed_fetch_count

    with Session(engine) as s:
        documents = list(
            s.scalars(select(Document).where(Document.source_id == original.source_id))
        )
        assert len(documents) == 1
        current = documents[0]
        assert current.clean_text == original_text
        assert current.content_version == original_version
        assert current.available_at == original_available_at
        assert current.edited_at == original_edited_at
        assert current.meta["full_text_fetched"] is True


@pytest.mark.db
def test_full_text_bot_challenge_is_reported_and_stops_article_requests(
    engine: Engine, site: Site, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.collectors.rss as rss_module

    validate_destination = rss_module._validate_article_destination

    def validate_test_site_or_public_url(url: str) -> None:
        if urlparse(url).netloc == urlparse(site.base).netloc:
            return
        validate_destination(url)

    monkeypatch.setattr(
        rss_module, "_validate_article_destination", validate_test_site_or_public_url
    )
    challenge = (
        "<html><head><title>Secure access</title></head><body>captcha-delivery.com "
        + "Please complete verification before accessing this resource. " * 20
        + "</body></html>"
    )
    site.add("/challenge", challenge, content_type="text/html")
    site.add(
        "/second",
        "<html><body><article><p>Second valid article with sufficient words for an extracted body "
        "that must not be requested after a bot challenge.</p></article></body></html>",
        content_type="text/html",
    )
    site.add(
        "/feed.xml",
        _rss2_xml(
            ("challenge-first", "Challenge article", site.url("/challenge"), "teaser one", ""),
            ("must-not-fetch", "Second article", site.url("/second"), "teaser two", ""),
        ),
        content_type="application/rss+xml",
    )
    add_source(
        engine,
        "challenge_wire",
        site.url("/feed.xml"),
        source_type="rss",
        license_class=LicenseClass.PUBLIC,
        config={"request_delay_seconds": 0, "fetch_full_text": True},
    )

    [result] = collect_now(engine, ["challenge_wire"], settings=settings)
    assert result.status == "error"
    assert result.error and "bot challenge" in result.error
    assert result.stats.errors
    assert len(site.hits("/challenge")) == 1
    assert site.hits("/second") == []


@pytest.mark.db
def test_missing_rss_blob_forces_feed_refetch_and_restores_document_blob(
    engine: Engine, site: Site, settings: Settings
) -> None:
    from mi.collectors.blobs import BlobStore

    site.add(
        "/feed.xml",
        _rss2_xml(
            ("missing-blob", "Archived headline", site.url("/article"), "Archived summary", "")
        ),
        content_type="application/rss+xml",
        etag='"feed-v1"',
    )
    add_source(
        engine,
        "missing_blob_wire",
        site.url("/feed.xml"),
        source_type="rss",
        config={"request_delay_seconds": 0},
    )
    [first] = collect_now(engine, ["missing_blob_wire"], settings=settings)
    assert first.stats.documents_new == 1
    with Session(engine) as s:
        doc = s.scalar(
            select(Document).where(Document.meta["external_id"].astext == "missing-blob")
        )
        assert doc is not None
        blob_sha = doc.blob_sha
        version = doc.content_version

    blob_path = BlobStore(settings).path_for(blob_sha)
    blob_path.unlink()
    [second] = collect_now(engine, ["missing_blob_wire"], settings=settings)
    assert second.stats.not_modified == 1
    assert second.stats.errors
    [third] = collect_now(engine, ["missing_blob_wire"], settings=settings)
    assert third.stats.documents_unchanged == 1

    with Session(engine) as s:
        doc = s.scalar(
            select(Document).where(Document.meta["external_id"].astext == "missing-blob")
        )
        assert doc is not None
        assert BlobStore(settings).path_for(doc.blob_sha).is_file()
        assert doc.content_version == version


@pytest.mark.db
def test_news_unified_overlap_matches_canonical_url_without_creating_revision(
    engine: Engine, site: Site, settings: Settings, tmp_path: Path
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from mi.importers.news_unified import import_news_unified

    article_url = site.url("/overlap/article")
    published_at = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)
    parquet_dir = tmp_path / "news_unified"
    parquet_dir.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": hashlib.sha256(article_url.encode()).hexdigest(),
                    "source": "Overlap Wire",
                    "title": "Overlap headline",
                    "summary": "Short summary",
                    "article_body": "",
                    "url": article_url,
                    "published": published_at,
                    "published_ts_utc": published_at,
                    "raw_text": "Overlap headline\n\nShort summary",
                    "published_date": published_at.date(),
                }
            ]
        ),
        parquet_dir / "2026-11-10.parquet",
    )
    imported = import_news_unified(engine, settings, parquet_dir, now=published_at)
    assert imported.new == 1

    site.add(
        "/feed.xml",
        _rss2_xml(
            (
                "feed-guid-differs-from-legacy-hash",
                "Overlap headline",
                article_url + "?utm_source=feed",
                "Short summary",
                "2026-11-10T09:00:00Z",
            )
        ),
        content_type="application/rss+xml",
    )
    with Session(engine) as s, s.begin():
        source = s.scalar(select(Source).where(Source.name == "Overlap Wire"))
        assert source is not None
        source.enabled = True
        source.url = site.url("/feed.xml")
        source.source_type = "rss"
        source.config = {**source.config, "request_delay_seconds": 0}

    before_at = datetime(2026, 11, 14, 12, 0, tzinfo=UTC)
    with Session(engine) as s:
        existing = s.scalar(select(Document).where(Document.url == article_url))
        assert existing is not None
        before = (existing.id, existing.content_version, existing.available_at, existing.edited_at)
        assert existing.clean_text == "Overlap headline\n\nShort summary"

    [result] = collect_now(engine, ["rss_overlap_wire"], settings=settings, now=lambda: before_at)
    assert result.status == "ok"
    with Session(engine) as s:
        docs = list(s.scalars(select(Document).where(Document.source_id == existing.source_id)))
        assert len(docs) == 1
        current = docs[0]
        assert (
            current.id,
            current.content_version,
            current.available_at,
            current.edited_at,
        ) == before


def test_article_fetch_rejects_private_urls_and_validates_each_redirect_hop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mi.collectors.http import PoliteClient
    from mi.collectors.rss import _validate_article_destination

    initial_requests: list[str] = []
    private_url = "http://127.0.0.1:12345/admin"
    client = PoliteClient(
        delay_seconds=0,
        transport=httpx.MockTransport(
            lambda request: (
                initial_requests.append(str(request.url))
                or httpx.Response(200, request=request, content=b"unexpected")
            )
        ),
    )
    try:
        with pytest.raises(ValueError, match="publicly routable"):
            client.get(private_url, validate_url=_validate_article_destination)
        assert initial_requests == []
    finally:
        client.close()

    requests: list[str] = []
    import mi.collectors.destinations as destinations_module

    getaddrinfo = destinations_module.socket.getaddrinfo

    def resolve_article_host(host: str, *args: object, **kwargs: object) -> list[tuple]:
        if host == "article.example":
            return [(2, 1, 6, "", ("93.184.216.34", 0))]
        return getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(destinations_module.socket, "getaddrinfo", resolve_article_host)
    public_article = "https://article.example/story"

    def redirect_to_private(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(302, headers={"location": private_url}, request=request)

    client = PoliteClient(delay_seconds=0, transport=httpx.MockTransport(redirect_to_private))
    try:
        with pytest.raises(ValueError, match="publicly routable"):
            client.get(public_article, validate_url=_validate_article_destination)
        assert requests == [public_article]
    finally:
        client.close()


def test_rss_full_text_redirects_obey_url_filter_and_reject_non_article_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from mi.collectors.http import PoliteClient
    from mi.collectors.rss import RssCollector, _full_text_allowed
    from mi.collectors.sources import SourceRef
    from mi.collectors.urls import UrlFilter

    ref = SourceRef(
        id=uuid4(),
        slug="rss-unit",
        name="RSS Unit",
        url="https://allowed.example/feed.xml",
        license_class=LicenseClass.PUBLIC,
        config={},
        source_type="rss",
    )
    allowed = UrlFilter((r"https://allowed\.example/.*",), ())
    assert _full_text_allowed(
        ref,
        "https://allowed.example/story.pdf",
        fetch_full_text=True,
        url_filter=UrlFilter(),
    ) == (False, "not_fetchable_page")
    assert _full_text_allowed(
        ref,
        "https://outside.example/story",
        fetch_full_text=True,
        url_filter=allowed,
    ) == (False, "url_filtered")

    calls: list[str] = []
    initial = "https://allowed.example/story"

    def redirect(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(
            302,
            headers={"location": "https://outside.example/story"},
            request=request,
        )

    client = PoliteClient(delay_seconds=0, transport=httpx.MockTransport(redirect))
    monkeypatch.setattr("mi.collectors.rss._validate_article_destination", lambda _url: None)
    collector = object.__new__(RssCollector)
    collector._client = client
    collector._url_filter = allowed
    rt = SimpleNamespace(min_host_interval_seconds=1.0, jitter_seconds=0.5)
    try:
        with pytest.raises(ValueError, match="outside the feed URL policy"):
            client.get(initial, validate_url=lambda url: collector._validate_article_hop(url, rt))
        assert calls == [initial]
    finally:
        client.close()


@pytest.mark.db
def test_scheduler_generalizes_collect_web_and_collect_rss_end_to_end(
    engine: Engine, site: Site, settings: Settings
) -> None:
    day = date(2026, 11, 12)
    site.page("/cat/", "/files/report.pdf")
    site.add("/files/report.pdf", make_pdf("Web Scheduled Report"), content_type="application/pdf")
    site.add(
        "/rss.xml",
        _rss2_xml(
            (
                "s-1",
                "Scheduled RSS Item",
                site.url("/n/1"),
                "RSS scheduled text.",
                "2026-11-12T07:00:00Z",
            )
        ),
        content_type="application/rss+xml",
    )

    web_ref = add_source(
        engine, "web_src", site.url("/cat/"), source_type="web", config={"request_delay_seconds": 0}
    )
    rss_ref = add_source(
        engine,
        "rss_src",
        site.url("/rss.xml"),
        source_type="rss",
        config={"request_delay_seconds": 0},
    )
    add_source(engine, "rss_off", site.url("/rss.xml"), source_type="rss", enabled=False)

    sched = schedule_day(engine, day, enabled_kinds=["web", "rss"])
    assert sorted(sched.enqueued) == ["rss_src", "web_src"]
    assert sched.unsupported == []

    # Idempotent per day across both collector kinds
    sched_again = schedule_day(engine, day, enabled_kinds=["web", "rss"])
    assert sched_again.enqueued == []
    assert sorted(sched_again.already_queued) == ["rss_src", "web_src"]

    with Session(engine) as s:
        queued_jobs = {j.payload["slug"]: j for j in s.scalars(select(Job))}
        assert queued_jobs["web_src"].kind == "collect.web"
        assert queued_jobs["web_src"].idempotency_key == "collect.web:web_src:2026-11-12"
        assert queued_jobs["rss_src"].kind == "collect.rss"
        assert queued_jobs["rss_src"].idempotency_key == "collect.rss:rss_src:2026-11-12"

    ran = work(engine, settings=settings, enabled_kinds=["web", "rss"])
    assert len(ran.results) == 2 and all(r.status == "ok" for r in ran.results)

    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(Document)) == 2
        web_cov = s.get(SourceCoverage, web_ref.id)
        rss_cov = s.get(SourceCoverage, rss_ref.id)
        assert (
            web_cov is not None and web_cov.last_status == "ok" and web_cov.last_documents_new == 1
        )
        assert (
            rss_cov is not None and rss_cov.last_status == "ok" and rss_cov.last_documents_new == 1
        )
        rss_event = s.scalar(
            text(
                "SELECT payload FROM events WHERE kind = 'collect.rss.visited' AND entity_id = :i"
            ),
            {"i": str(rss_ref.id)},
        )
        assert rss_event is not None and rss_event["slug"] == "rss_src"

    # Bad config on an RSS source blocks the collect.rss job rather than retrying blindly
    add_source(
        engine,
        "rss_bad_cfg",
        site.url("/rss.xml"),
        source_type="rss",
        config={"tls_trust": {"bad": 1}},
    )
    schedule_day(engine, date(2026, 11, 13), enabled_kinds=["web", "rss"])
    work(engine, settings=settings, enabled_kinds=["web", "rss"])
    with Session(engine) as s:
        bad_job = s.scalar(
            select(Job).where(
                Job.kind == "collect.rss",
                Job.idempotency_key == "collect.rss:rss_bad_cfg:2026-11-13",
            )
        )
        assert bad_job is not None and bad_job.state.value == "blocked"


@pytest.mark.db
def test_collect_rss_and_sync_rss_cli_commands_and_data_root_guard(
    engine: Engine,
    site: Site,
    scratch_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    site.add(
        "/cli_feed.xml",
        _rss2_xml(
            ("cli-rss-1", "CLI RSS Item", site.url("/c/1"), "CLI summary.", "2026-11-12T06:00:00Z")
        ),
        content_type="application/rss+xml",
    )
    feeds_file = tmp_path / "owner_feeds.yaml"
    feeds_file.write_text(
        yaml.safe_dump(
            {
                "defaults": {"min_host_interval_seconds": 0.0, "jitter_seconds": 0.0},
                "feeds": [
                    {
                        "slug": "lenta_news",
                        "name": "Lenta News",
                        "url": site.url("/cli_feed.xml"),
                        "language": "ru",
                        "tier": 3,
                        "region_tags": ["russia", "RU"],
                        "timezone": "Europe/Moscow",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    try:
        monkeypatch.setenv("MI_PG_DSN", scratch_dsn)

        # 1) Unsafe data root refused before any HTTP request
        unsafe = tmp_path / "unmounted"
        monkeypatch.setenv("MI_DATA_ROOT", str(unsafe))
        monkeypatch.delenv("MI_ALLOW_ANY_DATA_ROOT", raising=False)
        get_settings.cache_clear()

        sync_out = runner.invoke(app, ["collect", "sync-rss", str(feeds_file)])
        assert sync_out.exit_code == 0, sync_out.output

        refused = runner.invoke(app, ["collect", "rss", "--source", "lenta_news"])
        assert refused.exit_code == 2 and "data root refused" in refused.output
        assert site.requests == []

        # 2) Valid data root runs `mi collect rss --feeds ...` end-to-end
        safe = tmp_path / "safe_data"
        monkeypatch.setenv("MI_DATA_ROOT", str(safe))
        monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
        get_settings.cache_clear()

        ok = runner.invoke(app, ["collect", "rss", "--feeds", str(feeds_file)])
        assert ok.exit_code == 0, ok.output
        assert "lenta_news: ok new=1" in ok.output

        with Session(engine) as s:
            assert s.scalar(select(func.count()).select_from(Document)) == 1
    finally:
        get_settings.cache_clear()


@pytest.mark.db
def test_news_unified_rss_cutover_preserves_body_identity_and_timestamps(
    engine: Engine, site: Site, settings: Settings, tmp_path: Path
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from mi.importers.news_unified import import_news_unified

    link = "https://tass.ru/ekonomika/1000?utm_source=rss"
    full_body = "Imported article body with detailed market and policy reporting. " * 12
    published = datetime(2026, 11, 10, 6, 0, tzinfo=UTC)
    imported_at = datetime(2026, 11, 10, 6, 35, tzinfo=UTC)
    polled_at = datetime(2026, 11, 12, 14, 0, tzinfo=UTC)
    feed_url = site.url("/tass.xml")
    site.add(
        "/tass.xml",
        _rss2_xml(("tass-feed-guid", "TASS market report", link, "Short RSS teaser.", "")),
        content_type="application/rss+xml",
    )
    add_source(
        engine,
        "tass_all_news",
        feed_url,
        source_type="rss",
        config={"feed_url": feed_url, "request_delay_seconds": 0},
    )

    archive_dir = tmp_path / "news_unified_cutover"
    archive_dir.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": hashlib.sha256(link.encode()).hexdigest(),
                    "source": "TASS All News",
                    "title": "TASS market report",
                    "summary": "Short RSS teaser.",
                    "article_body": full_body,
                    "url": link,
                    "published": published,
                    "published_ts_utc": published,
                    "raw_text": full_body,
                    "published_date": date(2026, 11, 10),
                }
            ]
        ),
        archive_dir / "batch.parquet",
    )

    first_import = import_news_unified(engine, settings, archive_dir, now=imported_at)
    assert first_import.new == 1
    with Session(engine) as session:
        original = session.scalar(select(Document))
        assert original is not None
        original_id = original.id
        original_text = original.clean_text
        original_version = original.content_version
        original_available_at = original.available_at
        original_edited_at = original.edited_at
        assert full_body.split()[0] in (original_text or "")

    [poll] = collect_now(engine, ["tass_all_news"], settings=settings, now=lambda: polled_at)
    assert poll.stats.documents_unchanged == 1
    second_import = import_news_unified(engine, settings, archive_dir, rescan=True, now=polled_at)
    assert second_import.unchanged == 1 and second_import.updated == 0

    with Session(engine) as session:
        docs = list(session.scalars(select(Document)))
        assert len(docs) == 1
        current = docs[0]
        assert current.id == original_id
        assert current.clean_text == original_text
        assert current.content_version == original_version
        assert current.available_at == original_available_at
        assert current.edited_at == original_edited_at


@pytest.mark.db
def test_rss_feed_destination_validation_rejects_loopback_before_fetch(
    engine: Engine, settings: Settings
) -> None:
    from mi.collectors.rss import _validate_article_destination

    with pytest.raises(ValueError, match="publicly routable"):
        _validate_article_destination("http://127.0.0.2:8710/internal")

    add_source(
        engine,
        "private_feed_destination",
        "http://127.0.0.2:8710/feed.xml",
        source_type="rss",
        config={"feed_url": "http://127.0.0.2:8710/feed.xml", "request_delay_seconds": 0},
    )
    [result] = collect_now(engine, ["private_feed_destination"], settings=settings)
    assert result.status == "error"
    assert "publicly routable" in (result.error or "")


@pytest.mark.db
def test_rss_full_text_fetcher_protocol_accepts_destination_validator(
    engine: Engine, site: Site, settings: Settings
) -> None:
    from mi.collectors.blobs import BlobStore
    from mi.collectors.http import HttpResponse
    from mi.collectors.rss import RssCollector

    feed_url = site.url("/custom-fetcher.xml")
    article_url = site.url("/custom-fetcher-article")
    site.add(
        "/custom-fetcher.xml",
        _rss2_xml(("custom-1", "Custom fetcher story", article_url, "Short summary", "")),
        content_type="application/rss+xml",
    )
    article_body = (
        "A custom Fetcher-compatible client successfully retrieves this full article. " * 4
    )
    site.add(
        "/custom-fetcher-article", f"<html><body><article>{article_body}</article></body></html>"
    )
    source = add_source(
        engine,
        "custom_fetcher_wire",
        feed_url,
        source_type="rss",
        config={"feed_url": feed_url, "fetch_full_text": True, "request_delay_seconds": 0},
    )

    class Client:
        def __init__(self):
            self.validated = []

        def get(self, url, validators=None, *, discover=False, validate_url=None):
            assert validate_url is not None
            validate_url(url)
            self.validated.append(url)
            is_feed = url == feed_url
            content = (
                _rss2_xml(("custom-1", "Custom fetcher story", article_url, "Short summary", ""))
                if is_feed
                else f"<html><body><article>{article_body}</article></body></html>"
            ).encode()
            return HttpResponse(
                requested_url=url,
                final_url=url,
                status_code=200,
                headers={"content-type": "application/rss+xml" if is_feed else "text/html"},
                content=content,
            )

        def close(self):
            pass

    client = Client()
    result = RssCollector(engine, source, BlobStore(settings), client=client).run()
    assert result.status == "ok" and result.stats.documents_new == 1
    assert client.validated == [feed_url, article_url]
    with Session(engine) as session:
        document = session.scalar(select(Document))
        assert document is not None and document.meta["full_text_fetched"] is True
        assert "custom Fetcher-compatible client" in (document.clean_text or "")


def test_rfc6052_nat64_embedding_private_ipv4_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    from mi.collectors.rss import _validate_article_destination

    address = "64:ff9b::7f00:0001"
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, 80, 0, 0))
        ],
    )
    with pytest.raises(ValueError, match="NAT64"):
        _validate_article_destination("https://public.example/article")


@pytest.mark.db
def test_sync_rss_preserves_authenticated_manual_slug_collision_and_registry_stub(
    engine: Engine, tmp_path: Path
) -> None:
    from mi.collectors.registry import import_registry
    from mi.collectors.rss import load_rss_config, sync_rss_sources

    with Session(engine) as session, session.begin():
        session.add(
            Source(
                slug="ft_markets",
                name="Financial Times Markets",
                url="https://www.ft.com/markets",
                source_type="web",
                tier=1,
                enabled=True,
                config={"access_mode": "authenticated_manual", "request_delay_seconds": 1},
            )
        )
        session.add(
            Source(
                slug="tier-foo-wire",
                name="Foo Wire",
                url=None,
                source_type="news",
                tier=1,
                enabled=False,
                config={"stub": True},
            )
        )

    feeds = tmp_path / "feeds.yaml"
    feeds.write_text(
        yaml.safe_dump(
            {
                "feeds": [
                    {
                        "slug": "ft_markets",
                        "name": "Financial Times Markets",
                        "url": "https://feeds.example/ft.xml",
                    },
                    {
                        "slug": "foo_wire",
                        "name": "Foo Wire",
                        "url": "https://feeds.example/foo.xml",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    sync_result = sync_rss_sources(engine, load_rss_config(feeds))
    assert sync_result.protected == 1

    registry = tmp_path / "registry.yaml"
    tiers = tmp_path / "tiers.yaml"
    registry.write_text("sources: []\n", encoding="utf-8")
    tiers.write_text(
        "tiers:\n  - name: tier_1_wire\n    weight: 1.6\n    sources: [Foo Wire]\n",
        encoding="utf-8",
    )
    imported = import_registry(engine, registry, tiers)
    assert imported.tier_matched == 1 and imported.created == 0

    with Session(engine) as session:
        manual = session.scalar(select(Source).where(Source.slug == "ft_markets"))
        assert manual is not None
        assert manual.source_type == "web"
        assert manual.url == "https://www.ft.com/markets"
        assert manual.config["access_mode"] == "authenticated_manual"
        sources_named_foo = list(session.scalars(select(Source).where(Source.name == "Foo Wire")))
        assert len(sources_named_foo) == 1 and sources_named_foo[0].slug == "foo_wire"


def test_shipped_template_has_moved_rt_urls_and_the_sixteen_global_feeds() -> None:
    from mi.collectors.rss import load_rss_config

    cfg = load_rss_config(TEMPLATE_PATH)
    assert cfg.feeds["rt_russian"].url == "https://russiatoday.ru/rss"
    assert cfg.feeds["rt_english"].url == "https://rt-english.com/rss/news/"
    globals_ = [cfg.feeds[slug] for slug in GLOBAL_FEED_SLUGS]
    assert len(globals_) == 16 and all(f.tier == 5 and f.language == "en" for f in globals_)
    assert cfg.feeds["wsj_markets_rss"].license_class.value == "premium"
    assert cfg.feeds["marketwatch"].license_class.value == "public"
    assert cfg.feeds["sec_8k_filings"].min_host_interval_seconds == 10.0
    assert "type=8-K" in cfg.feeds["sec_8k_filings"].url
    # the existing web sources keep their plain slugs: the feeds use the _rss suffix
    assert {"wsj_markets", "ft_companies", "ft_markets"}.isdisjoint(cfg.feeds)


@pytest.mark.db
@pytest.mark.parametrize(
    ("config", "source_type"),
    [
        ({"access_mode": "authenticated_manual"}, "web"),  # protected before this change
        ({"access_mode": "public_http"}, "web"),
        ({"access_mode": "public_browser", "crawl_budget_seconds": 60}, "web"),
        ({}, "pdf"),
        ({"stub": True, "access_mode": "public_http"}, "web"),  # a stub flag is no exception
        ({"stub": True}, "pdf"),
    ],
)
def test_sync_rss_never_rewrites_a_web_source_on_slug_collision(
    engine: Engine, tmp_path: Path, config: dict, source_type: str
) -> None:
    from mi.collectors.rss import load_rss_config, sync_rss_sources

    original_url = "https://www.example.com/markets"
    with Session(engine) as session, session.begin():
        session.add(
            Source(
                slug="ft_markets",
                name="Financial Times Markets",
                url=original_url,
                source_type=source_type,
                tier=2,
                enabled=True,
                config=dict(config),
            )
        )
    feeds = tmp_path / "feeds.yaml"
    feeds.write_text(
        yaml.safe_dump(
            {
                "feeds": [
                    {
                        "slug": "ft_markets",
                        "name": "FT Markets feed",
                        "url": "https://feeds.example/ft.xml",
                        "tier": 5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result = sync_rss_sources(engine, load_rss_config(feeds))
    assert result.protected == 1 and result.created == 0 and result.updated == 0
    with Session(engine) as session:
        row = session.scalar(select(Source).where(Source.slug == "ft_markets"))
        assert (row.source_type, row.url, row.tier, row.name) == (
            source_type,
            original_url,
            2,
            "Financial Times Markets",
        )
        assert row.config == config


@pytest.mark.db
def test_sync_rss_does_not_promote_a_web_stub_found_by_name(engine: Engine, tmp_path: Path) -> None:
    from mi.collectors.rss import load_rss_config, sync_rss_sources

    with Session(engine) as session, session.begin():
        session.add(
            Source(
                slug="tier-foo-wire",
                name="Foo Wire",
                url="https://www.example.com/foo",
                source_type="web",
                tier=1,
                enabled=True,
                config={"stub": True},
            )
        )
    feeds = tmp_path / "feeds.yaml"
    feeds.write_text(
        yaml.safe_dump(
            {
                "feeds": [
                    {"slug": "foo_wire", "name": "Foo Wire", "url": "https://feeds.example/f.xml"}
                ]
            }
        ),
        encoding="utf-8",
    )
    result = sync_rss_sources(engine, load_rss_config(feeds))
    assert result.protected == 1 and result.created == 0 and result.updated == 0
    with Session(engine) as session:
        [row] = list(session.scalars(select(Source)))
        assert (row.slug, row.source_type, row.url) == (
            "tier-foo-wire",
            "web",
            "https://www.example.com/foo",
        )
