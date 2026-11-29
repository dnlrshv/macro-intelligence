"""Audit recorded destinations, then run the configured collector with synthetic leaf bodies.

Discovery URLs/text are frozen evidence. Leaf bodies and negative controls are synthetic:
these tests prove collector traversal/storage and scope, never live publisher body access.
"""

from __future__ import annotations

import copy
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit
from xml.sax.saxutils import escape

import pytest
from bs4 import BeautifulSoup
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.links import extract_links, is_document_url
from mi.collectors.recovery import apply_recovery, recovery_catalogue
from mi.collectors.scheduler import schedule_day
from mi.collectors.urls import UrlFilter, canonical_url
from mi.collectors.web import WebCollector
from mi.db.models import Document, Event, Source

from .conftest import add_source, make_pdf
from .test_recovery_crawl import FixtureClient

DATA = Path(__file__).parents[1] / "fixtures" / "source_recovery"
AUDIT = json.loads((DATA / "web-publication-audit.json").read_text())
CATALOGUE = recovery_catalogue()
VERIFIED = [slug for slug, review in AUDIT.items() if review["decision"] == "recovered"]
QUARANTINED = [slug for slug, review in AUDIT.items() if review["decision"] == "needs-owner"]


def recorded_navigation_links(body, fixture_url, content_type="text/html"):
    """Infer negative controls from recorded labels/path relationships, never the audit.

    A linked parent of another destination is a discovery branch in these minimized
    fixtures. An explicitly labelled 'All articles' index also identifies its immediate
    children as series controls; individual issues live below those series paths.
    """
    links = extract_links(body, fixture_url, content_type=content_type)
    urls = {canonical_url(link.url) for link in links}
    indexes = {
        canonical_url(link.url) for link in links if (link.text or "").casefold() == "all articles"
    }
    navigation = {
        url for url in urls if any(other.startswith(url.rstrip("/") + "/") for other in urls)
    } | indexes
    for index in indexes:
        navigation.update(
            url for url in urls if url.startswith(index + "/") and "/" not in url[len(index) + 1 :]
        )
    return navigation


@pytest.mark.parametrize("slug", VERIFIED)
def test_recorded_navigation_structure_is_never_publication_evidence(slug):
    review = AUDIT[slug]
    body = (DATA / "recorded" / review["fixture"]).read_text()
    navigation = recorded_navigation_links(
        body, review["fixture_url"], review["fixture_content_type"]
    )
    assert not navigation & {canonical_url(url) for url in review["publications"]}, slug
    extract = CATALOGUE[slug]["config"]["extract"]
    filt = UrlFilter(extract.get("link_allow", ()), extract.get("link_deny", ()))
    assert not {url for url in navigation if filt.allowed(url)}, slug


def test_offline_audit_covers_every_previously_recovered_web_route():
    assert len(AUDIT) == 98
    assert set(VERIFIED) | set(QUARANTINED) == set(AUDIT)
    assert {
        slug
        for slug, entry in CATALOGUE.items()
        if entry["status"] == "recovered" and entry["source_type"] == "web"
    } == set(VERIFIED)
    for slug, review in AUDIT.items():
        body = (DATA / "recorded" / review["fixture"]).read_text()
        links = extract_links(
            body, review["fixture_url"], content_type=review["fixture_content_type"]
        )
        publications = set(review["publications"])
        excluded = {link["url"] for link in review["excluded"]}
        assert publications.isdisjoint(excluded), slug
        assert {link.url for link in links} == publications | excluded, slug
        assert review["reason"] and all(link["reason"] for link in review["excluded"])
        assert bool(publications) is (review["decision"] == "recovered"), slug


@pytest.mark.parametrize("slug", QUARANTINED)
def test_navigation_only_routes_are_quarantined_with_original_evidence(slug):
    entry, review = CATALOGUE[slug], AUDIT[slug]
    assert entry["status"] == "needs-owner", slug
    assert entry["reason"] == review["reason"] + (
        " Collection quarantined after offline publication review; owner verification required."
    )
    assert entry["recheck_on"] == "2026-12-15"
    assert entry["fixture"] == review["fixture"]
    assert not review["publications"]
    # Retain the original asserted category/hub links as historical evidence.
    assert set(entry["expected_links"]) <= {item["url"] for item in review["excluded"]}


@pytest.mark.db
@pytest.mark.parametrize("slug", QUARANTINED)
def test_navigation_only_decision_disables_existing_route_before_scheduling(engine, slug):
    entry = CATALOGUE[slug]
    ref = add_source(engine, slug, entry["url"], config=entry["config"])
    prior = {
        key: entry[key]
        for key in ("classification", "status", "reason", "recheck_on", "checked_at")
    }
    prior.update(status="recovered", reason="Initial category link discovery decision")
    with Session(engine) as session, session.begin():
        row = session.get(Source, ref.id)
        row.config = {**row.config, "source_recovery": prior}
    apply_recovery(engine, [slug])
    apply_recovery(engine, [slug])
    scheduled = schedule_day(engine, date(2026, 11, 15), enabled_kinds=["web"])
    assert not scheduled.enqueued and not scheduled.unsupported, slug
    with Session(engine) as session:
        row = session.get(Source, ref.id)
        assert row.enabled is False
        assert row.config["source_recovery"]["reason"] == entry["reason"]
        assert row.config["source_recovery"]["recheck_on"] == "2026-12-15"
        assert len(row.config["recovery_history"]) == 1
        assert row.config["recovery_history"][0]["enabled"] is True
        assert row.config["recovery_history"][0]["config"]["source_recovery"] == prior
        events = list(
            session.scalars(
                select(Event).where(
                    Event.kind == "collector.source_recovery", Event.entity_id == str(ref.id)
                )
            )
        )
        assert len(events) == 1


def collect_recorded_route(engine, settings, slug, config):
    entry, review = CATALOGUE[slug], AUDIT[slug]
    body = (DATA / "recorded" / review["fixture"]).read_text()
    fixture_url = review["fixture_url"]
    navigation_urls = recorded_navigation_links(body, fixture_url, review["fixture_content_type"])
    assert not navigation_urls & {canonical_url(url) for url in review["publications"]}, (
        slug,
        "recorded navigation must never receive a synthetic publication body",
    )
    # This negative control is deliberately synthetic and inside <main> so removing
    # publication filters cannot be hidden by the advisory division's main selector.
    parts = fixture_url.split("/", 3)
    outside = "/".join(parts[:3]) + "/q8b-synthetic-navigation"
    if "<urlset" in body:
        body = body.replace("</urlset>", f"<url><loc>{escape(outside)}</loc></url></urlset>")
    else:
        body = body.replace(
            "</body>", f'<main><a href="{outside}">Navigation control</a></main></body>'
        )
    routes = {fixture_url: (body, review["fixture_content_type"])}
    # Two recorded child sitemaps have a separately configured sitemap index. The
    # wrapper is synthetic; the recorded child and production sitemap scope are real.
    if entry["url"] != fixture_url:
        assert slug in {"goldman_sachs_public", "isw_research"}, (
            slug,
            "configured starting route lacks its recorded discovery fixture",
        )
        routes[entry["url"]] = (
            f"<sitemapindex><sitemap><loc>{escape(fixture_url)}</loc></sitemap></sitemapindex>",
            "application/xml",
        )
    for index, url in enumerate(review["publications"]):
        if is_document_url(url):
            routes[url] = (make_pdf(f"Synthetic publication {slug} {index}"), "application/pdf")
        else:
            routes[url] = (
                f"<html><title>Synthetic publication {index}</title><article><p>"
                f"Synthetic research body for collector storage verification: {slug} {index}. "
                "This text is a test control, not recorded publisher content.</p></article></html>",
                "text/html",
            )
    navigation = (
        '<html><title>Synthetic navigation</title><a href="/q8b-unverified-report.pdf">'
        "Report linked by a category, never verified in the recorded evidence</a></html>"
    )
    for item in review["excluded"]:
        routes[item["url"]] = (navigation, "text/html")
    routes[outside] = (navigation, "text/html")
    for url in [outside] + [item["url"] for item in review["excluded"]]:
        parsed = urlsplit(url)
        report = f"{parsed.scheme}://{parsed.netloc}/q8b-unverified-report.pdf"
        routes[report] = (make_pdf(f"Synthetic unverified report {slug}"), "application/pdf")
    ref = add_source(engine, slug, entry["url"], config=config)
    client = FixtureClient(routes)
    result = WebCollector(engine, ref, BlobStore(settings), client=client).run()
    with Session(engine) as session:
        stored = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
        urls = {canonical_url(doc.url) for doc in stored}
        texts = [doc.clean_text for doc in stored]
    assert result.status == "ok", (slug, result.error)
    assert urls == {canonical_url(url) for url in review["publications"]}, (
        slug,
        "collector must store exactly the reviewed publications, never a navigation page",
        urls,
    )
    assert {canonical_url(url) for url in review["publications"]} <= {
        canonical_url(url) for url in client.seen
    }
    assert not {canonical_url(item["url"]) for item in review["excluded"]} & urls
    assert all(text and "Synthetic" in text for text in texts)
    assert result.stats.documents_seen == len(review["publications"])


@pytest.mark.db
@pytest.mark.parametrize("slug", VERIFIED)
def test_recorded_web_route_collects_publications_and_excludes_navigation(engine, settings, slug):
    collect_recorded_route(engine, settings, slug, CATALOGUE[slug]["config"])


def collect_ruffer_recorded_navigation(engine, settings, config, *, start_at_index=False):
    """Independent of AUDIT/publication approvals, including the mocked response bodies.

    Navigation responses reuse the actual recorded anchors plus a reachable synthetic
    PDF. They never get an article body just because a manifest calls them publications.
    Only the dated 'Read the article' destination gets a synthetic substantive body.
    The index-start case exercises discovery of that article from a navigation root.
    Reusing discovery at these mocked destinations does not claim live body evidence.
    """
    entry = CATALOGUE["ruffer_thinking"]
    body = (DATA / "recorded" / "ruffer_thinking.html").read_text()
    navigation = recorded_navigation_links(body, entry["fixture_url"])
    links = extract_links(body, entry["fixture_url"])
    indexes = {link.url for link in links if (link.text or "").casefold() == "all articles"}
    assert len(indexes) == 1
    index = indexes.pop()
    assert len(navigation) == 7
    assert {link.text for link in links if canonical_url(link.url) in navigation} == {
        "All articles",
        "The Ruffer Review",
        "Investment Review",
        "The Green Line",
        "Responsible investment",
        "Ruffer Radio",
        "Market views",
    }
    dated = {
        link.url
        for link in links
        if re.fullmatch(r"/en/thinking/articles/[^/]+/20\d{2}-\d{2}-[^/]+", urlsplit(link.url).path)
    }
    assert len(dated) == 1
    article = dated.pop()
    read = BeautifulSoup(body, "html.parser").find("a", string="Read the article")
    assert read is not None
    assert extract_links(str(read), entry["fixture_url"])[0].url == article
    assert {canonical_url(link.url) for link in links} == navigation | {article}
    # Within the narrowed dated scope: if a navigation control were followed as a
    # terminal article, this report would be silently lost despite an 'ok' result.
    report = article + "-navigation-control.pdf"
    navigation_body = body.replace(
        "</body>", f'<a href="{report}">Synthetic reachable report</a></body>'
    )
    labels = {canonical_url(link.url): link.text for link in links}
    routes = {
        url: (
            navigation_body.replace("<body>", f"<body><h1>{escape(labels[url])}</h1>"),
            "text/html",
        )
        for url in navigation
    }
    routes[entry["url"]] = (body, "text/html")
    routes[article] = (
        "<html><title>Synthetic dated Green Line issue</title><article><p>"
        "Synthetic substantive research text for the recorded November 2026 issue."
        "</p></article></html>",
        "text/html",
    )
    routes[report] = (make_pdf("Synthetic report reachable behind navigation"), "application/pdf")
    start = index if start_at_index else entry["url"]
    ref = add_source(engine, "ruffer_thinking", start, config=config)
    client = FixtureClient(routes)
    result = WebCollector(engine, ref, BlobStore(settings), client=client).run()
    with Session(engine) as session:
        stored = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
    urls = {canonical_url(doc.url) for doc in stored}
    expected = {article, report} if start_at_index else {article}
    assert result.status == "ok", result.error
    assert not urls & navigation, ("Ruffer collector stored recorded navigation", urls & navigation)
    assert urls == expected, ("Ruffer collector must store only substantive items", urls)
    assert result.stats.documents_seen == len(expected)
    article_doc = next(doc for doc in stored if canonical_url(doc.url) == article)
    assert article_doc.clean_text and "Synthetic substantive research" in article_doc.clean_text
    assert {canonical_url(url) for url in client.seen} == {start} | expected, (
        "Ruffer collector must fetch only the starting catalogue and substantive items",
        client.seen,
    )
    assert (report in client.seen) is start_at_index


@pytest.mark.db
@pytest.mark.parametrize("start_at_index", [False, True], ids=["thinking", "all-articles"])
def test_ruffer_stores_dated_article_without_capturing_recorded_navigation(
    engine, settings, start_at_index
):
    collect_ruffer_recorded_navigation(
        engine, settings, CATALOGUE["ruffer_thinking"]["config"], start_at_index=start_at_index
    )


@pytest.mark.db
@pytest.mark.parametrize("setting", ["scope", "capture_articles"])
def test_ruffer_navigation_regression_rejects_missing_essential_configuration(
    engine, settings, setting
):
    config = copy.deepcopy(CATALOGUE["ruffer_thinking"]["config"])
    if setting == "capture_articles":
        config["extract"].pop(setting)
    else:
        config["extract"].pop("link_allow")
        config["extract"].pop("link_deny")
    with pytest.raises(AssertionError, match="Ruffer collector"):
        collect_ruffer_recorded_navigation(engine, settings, config)


def test_ruffer_corrects_discovery_expectations_and_retains_original_hub_evidence():
    entry = CATALOGUE["ruffer_thinking"]
    body = (DATA / "recorded" / "ruffer_thinking.html").read_text()
    links = extract_links(body, entry["fixture_url"])
    navigation = recorded_navigation_links(body, entry["fixture_url"])
    assert set(entry["expected_links"]) == {link.url for link in links} - navigation
    assert set(entry["historical_expected_links"]) == {
        link.url
        for link in links
        if link.text in {"The Ruffer Review", "Investment Review", "The Green Line"}
    }
    assert set(entry["historical_expected_links"]) <= navigation


@pytest.mark.db
def test_ruffer_reapply_replaces_terminal_series_scope_without_losing_history(engine):
    entry = CATALOGUE["ruffer_thinking"]
    body = (DATA / "recorded" / "ruffer_thinking.html").read_text()
    navigation = recorded_navigation_links(body, entry["fixture_url"])
    old_config = copy.deepcopy(entry["config"])
    old_config["extract"]["link_allow"] = [
        r"https://(?:www\.)?ruffer\.co\.uk/en/thinking/[^?#]+",
        r"https://(?:www\.)?ruffer\.co\.uk/[^?#]*\.(?:pdf|docx|zip)(?:\?[^#]*)?",
    ]
    prior = {
        key: entry[key]
        for key in ("classification", "status", "reason", "recheck_on", "checked_at")
    }
    prior["reason"] = (
        "Verified same-publisher section/PDF discovery; existing collector with resumable 120s budget."
    )
    old_config["source_recovery"] = prior
    ref = add_source(engine, "ruffer_thinking", entry["url"], config=old_config)
    with Session(engine) as session, session.begin():
        session.get(Source, ref.id).notes = "Original Ruffer source history"
    apply_recovery(engine, ["ruffer_thinking"])
    apply_recovery(engine, ["ruffer_thinking"])
    with Session(engine) as session:
        row = session.get(Source, ref.id)
        extract = row.config["extract"]
        filt = UrlFilter(extract["link_allow"], extract["link_deny"])
        assert not {url for url in navigation if filt.allowed(url)}
        assert row.enabled is True and row.url == entry["url"]
        assert extract == entry["config"]["extract"]
        assert row.config["source_recovery"]["reason"] == entry["reason"] != prior["reason"]
        assert row.notes.startswith("Original Ruffer source history")
        assert len(row.config["recovery_history"]) == 1
        assert row.config["recovery_history"][0]["config"] == old_config
        events = list(
            session.scalars(
                select(Event).where(
                    Event.kind == "collector.source_recovery", Event.entity_id == str(ref.id)
                )
            )
        )
        assert len(events) == 1


MUTATIONS = [
    (slug, setting)
    for slug in VERIFIED
    for setting in ("scope", "capture_articles")
    if setting == "scope" or CATALOGUE[slug]["config"]["extract"].get("capture_articles")
]


@pytest.mark.db
@pytest.mark.parametrize("slug,setting", MUTATIONS, ids=[f"{s}-{k}" for s, k in MUTATIONS])
def test_publication_regression_rejects_missing_essential_configuration(
    engine, settings, slug, setting
):
    config = copy.deepcopy(CATALOGUE[slug]["config"])
    if setting == "capture_articles":
        config["extract"].pop(setting)
    else:
        for key in ("link_allow", "link_deny", "catalog_link_selector", "sitemap_allow"):
            config["extract"].pop(key, None)
    # Run the same behavioral assertions against a broken configuration. This guards
    # the regression itself against reverting to a link-presence-only check.
    with pytest.raises(AssertionError):
        collect_recorded_route(engine, settings, slug, config)
