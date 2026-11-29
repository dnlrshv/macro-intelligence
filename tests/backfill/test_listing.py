from __future__ import annotations

import gzip
import json
import ssl
import uuid
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest
from bs4 import BeautifulSoup
from sqlalchemy import select, update
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.backfill import archive, listing_http
from mi.backfill.cli import backfill_app
from mi.backfill.enumerators import (
    InterfaxDay,
    InvalidListing,
    IssSiteNews,
    parse_iss_detail,
    parse_iss_page,
)
from mi.backfill.listing import DAY_MANIFEST, ListingConfig, reconcile_publication
from mi.backfill.listing_sources import ensure_listing_sources
from mi.collectors import http as collector_http
from mi.collectors import web
from mi.collectors.blobs import BlobStore
from mi.collectors.http import HttpResponse, PoliteClient, SourceFetchStopped
from mi.collectors.links import extract_links
from mi.collectors.parse import ParsedDocument, _parse_date, parse_html
from mi.collectors.scheduler import collect_now, schedule_day
from mi.collectors.sources import SourceConfigError, SourceRef, load_sources
from mi.core.ids import sha256_bytes
from mi.db import queue
from mi.db.models import BackfillRange, Chunk, Document, Job, JobState, LicenseClass, Source
from mi.ops.window import WindowExpired, override_window

FIXTURES = Path(__file__).parents[1] / "fixtures" / "news_archives"
INTERFAX = "arch_interfax_business"
ISS = "arch_moex_iss_sitenews"
PRIME = "arch_prime_articles"
BUSY_DAY = date(2025, 11, 17)
RUN_AT = datetime(2026, 11, 28, 2, tzinfo=UTC)
SCHEDULED_AT = datetime(2026, 11, 14, 2, tzinfo=UTC)
ARTICLE_PATH = "/business/1058460"
BUSY_PATH = "/business/news/2025/11/17/"
ISS_LIST = "/iss/sitenews.json"


def sample(site: str, name: str) -> bytes:
    path = FIXTURES / site / f"{name}.gz"
    if not path.exists():
        # Recorded publisher pages are not redistributed in the public export.
        pytest.skip(f"publisher fixture not distributed: {site}/{name}")
    return gzip.decompress(path.read_bytes())


def response(url: str, body: bytes, mime: str = "text/html") -> HttpResponse:
    return HttpResponse(url, url, 200, {"content-type": mime}, body)


class FixtureClient:
    def __init__(self, pages: dict[str, bytes], mime: str = "text/html") -> None:
        self.pages, self.mime = pages, mime
        self.calls: list[str] = []

    def get(self, url: str, *, discover: bool = False) -> HttpResponse:
        self.calls.append(url)
        return response(url, self.pages[url], self.mime)

    def close(self) -> None:
        pass


def ref(slug: str, url: str) -> SourceRef:
    return SourceRef(
        uuid.uuid4(), slug, slug, url, LicenseClass.PUBLIC, {"timezone": "Europe/Moscow"}
    )


def test_interfax_busy_day_and_pagination():
    root = "https://www.interfax.ru"
    source = ref(INTERFAX, f"{root}/business/")
    client = FixtureClient({root + BUSY_PATH: sample("interfax", "biz_20251117.html")})
    entries = list(InterfaxDay(source, {}).days(BUSY_DAY, client))
    ids = {entry.item.external_id for entry in entries}
    assert len(ids) == len(entries) == 64
    article = next(entry.item for entry in entries if entry.item.external_id == "1058460")
    assert article.url == root + ARTICLE_PATH
    assert article.published_at == datetime(2025, 11, 17, 16, 52, tzinfo=UTC)
    assert article.published_at_tz == "Europe/Moscow"
    assert article.precision == "minute"

    page_one = f"{root}/news/2015/03/16/"
    first = sample("interfax", "all_news_2015_03_16.html")
    fourth = sample("interfax", "all_news_2015_03_16_p4.html")
    client = FixtureClient(
        {
            page_one: first,
            page_one + "page_2": first,  # duplicate IDs and repeated pagination
            page_one + "page_3": b'<div class="an"></div>',
            page_one + "page_4": fourth,
        }
    )
    paged = list(InterfaxDay(source, {"section": ""}).days(date(2015, 3, 16), client))
    assert client.calls == list(client.pages)
    assert len({entry.item.external_id for entry in paged}) == len(paged)
    assert any(entry.listing.final_url.endswith("page_4") for entry in paged)


@pytest.mark.parametrize(
    ("total", "malformed", "stops"),
    [(3, 2, False), (3, 3, True), (4, 1, False), (4, 2, False), (5, 3, True)],
)
def test_interfax_malformed_row_limit_applies_to_each_page(total, malformed, stops):
    root = "https://www.interfax.ru"
    url = root + BUSY_PATH
    rows = []
    for index in range(total):
        data_id = "" if index < malformed else f' data-id="{index}"'
        rows.append(
            f'<div{data_id}><span>19:52</span><a href="/business/{index}"><h3>News</h3></a></div>'
        )
    client = FixtureClient(
        {
            url: f'<div class="an"></div><div class="pages"><a href="{BUSY_PATH}page_2">2</a></div>'.encode(),
            url + "page_2": f'<div class="an">{"".join(rows)}</div>'.encode(),
        }
    )
    listing = InterfaxDay(ref(INTERFAX, root), {})
    if stops:
        with pytest.raises(InvalidListing, match=f"{malformed}/{total} malformed rows"):
            list(listing.days(BUSY_DAY, client))
    else:
        entries = list(listing.days(BUSY_DAY, client))
        assert len(entries) == total
        assert sum(entry.error is not None for entry in entries) == malformed
    assert client.calls == [url, url + "page_2"]


def test_prime_sitemap_and_compact_iso_publication():
    url = "https://1prime.ru/sitemap_article.xml?date_start=20150301&date_end=20150331"
    site = sample("prime", "sm_art_201503.xml").decode()
    links = extract_links(site, url, content_type="application/xml")
    assert len(links) == 4433
    assert sum("/20150316/" in link.url for link in links) == 190

    article_url = "https://1prime.ru/20251117/rubl-864622974.html"
    with override_window():
        parsed = parse_html(
            sample("prime", "art_rubl.html"),
            url=article_url,
            now=RUN_AT,
            body_selector=".article__body",
            capture_article_metadata=True,
        )
    assert parsed.published_at_raw == "20251117T1927+0300"
    timestamp = _parse_date(parsed.published_at_raw)
    assert timestamp is not None
    assert timestamp.value == parsed.published_at == datetime(2025, 11, 17, 16, 27, tzinfo=UTC)
    assert timestamp.tz_provenance == parsed.published_at_tz == "+03:00"
    assert timestamp.date_only is parsed.published_at_date_only is False
    assert parsed.parser == "article-selector" and parsed.text and "Рубль" in parsed.text
    assert {"Рынок", "Экономика"} <= set(parsed.tags)


def test_reconcile_listing_and_article_times():
    root = "https://www.interfax.ru"
    client = FixtureClient({root + BUSY_PATH: sample("interfax", "biz_20251117.html")})
    listing = InterfaxDay(ref(INTERFAX, root), {})
    item = next(
        entry.item
        for entry in listing.days(BUSY_DAY, client)
        if entry.item.external_id == "1058460"
    )
    with override_window():
        article = parse_html(
            sample("interfax", "art_1058460.html"),
            url=item.url,
            now=RUN_AT,
            body_selector=listing.body_selector,
            capture_article_metadata=True,
            publication_metadata_only=True,
        )
    assert article.published_at is not None
    assert article.edited_at is not None and article.edited_at < article.published_at
    assert article.tags and article.text and article.parser == "article-selector"
    rounded = replace(article, published_at=article.published_at + timedelta(minutes=5))
    reconciled = reconcile_publication(item, rounded, now=RUN_AT)
    assert reconciled.time == item.published_at
    assert reconciled.confidence == "high"
    assert reconciled.listing_disagreement is None
    assert reconciled.edited is None

    later = replace(rounded, published_at=rounded.published_at + timedelta(seconds=1))
    later = replace(later, edited_at=later.published_at + timedelta(hours=1))
    reconciled = reconcile_publication(item, later, now=RUN_AT)
    assert reconciled.time == later.published_at
    assert reconciled.listing_disagreement == item.published_at
    assert reconciled.edited == later.edited_at
    assert reconcile_publication(replace(item, precision="date"), article, now=RUN_AT).time == (
        article.published_at
    )
    assert (
        reconcile_publication(
            replace(item, precision="date"), ParsedDocument(text=None), now=RUN_AT
        ).time
        is None
    )
    assert ListingConfig.from_config({"enumerator": "interfax_day"}).store_locked_body is True


def test_iss_page_detail_and_offset_seek():
    base = "https://iss.moex.com/iss/sitenews"
    r = response(base + ".json", sample("iss", "sn_0.json"), "application/json")
    page = parse_iss_page(r)
    assert (page.index, page.total, page.size, len(page.entries)) == (0, 64710, 50, 50)
    item = next(entry.item for entry in page.entries if entry.item.external_id == "106460")
    assert item.published_at == datetime(2026, 11, 27, 16, 3, 27, tzinfo=UTC)
    assert item.published_at_tz == "Europe/Moscow"
    assert item.precision == "second"
    detail = parse_iss_detail(
        response(item.url, sample("iss", "one_106460.json"), "application/json"), item.external_id
    )
    assert detail.published_at == item.published_at
    assert detail.text and "риск-параметры" in detail.text and "<table" not in detail.text

    pages = {}
    for index, name in enumerate(("sn_0.json", "sn_58000.json", "sn_end.json")):
        data = json.loads(sample("iss", name))
        data["sitenews.cursor"]["data"] = [[index * 50, 110, 50]]
        pages[f"{base}.json?start={index * 50}&iss.meta=off"] = json.dumps(data).encode()
    client = FixtureClient(pages, mime="application/json")
    first, last = date(2015, 4, 9), date(2015, 4, 10)
    batches = dict(IssSiteNews(ref(ISS, base), {}).day_batches(first, last, client))
    assert list(batches) == [first, last]
    assert all(batches.values())
    assert len(client.calls) == 3
    assert [int(parse_qs(httpx.URL(url).query.decode())["start"][0]) for url in client.calls] == [
        0,
        50,
        100,
    ]


class OfflineTransport(httpx.MockTransport):
    def configure(self, trust) -> None:
        self.trust = trust


def offline(monkeypatch, handler):
    monkeypatch.setattr(listing_http, "_ListingTransport", lambda _: OfflineTransport(handler))
    monkeypatch.setattr(
        listing_http, "PoliteClient", lambda **kwargs: PoliteClient(**kwargs, sleep=lambda _: None)
    )


def test_http_retries_and_capped_retry_after(monkeypatch, tmp_path):
    sleeps = []
    replies = iter([(503, {}), (429, {"Retry-After": "90"}), (200, {})])

    def handler(request):
        status, headers = next(replies)
        return httpx.Response(status, headers=headers, text="fixture")

    offline(monkeypatch, handler)
    http = listing_http.ListingHttp(tmp_path, sleep=sleeps.append)
    try:
        assert http.get("https://example.test/").status_code == 200
        assert sleeps == [60, 120]
        assert http.requests == 3
    finally:
        http.close()

    offline(monkeypatch, lambda request: httpx.Response(429, headers={"Retry-After": "901"}))
    http = listing_http.ListingHttp(tmp_path, sleep=sleeps.append)
    try:
        with pytest.raises(SourceFetchStopped, match="rate_limited: Retry-After 901 s"):
            http.get("https://example.test/")
        assert http.requests == 1
        assert sleeps == [60, 120]
    finally:
        http.close()


def test_tls_verification_stops_without_retry(monkeypatch, tmp_path):
    def handler(request):
        try:
            try:
                raise ssl.SSLCertVerificationError("certificate verification failed")
            except ssl.SSLCertVerificationError as exc:
                raise OSError("TLS backend") from exc
        except OSError as exc:
            raise httpx.ConnectError("connection failed", request=request) from exc

    offline(monkeypatch, handler)
    sleeps = []
    http = listing_http.ListingHttp(tmp_path, sleep=sleeps.append)
    try:
        with pytest.raises(SourceFetchStopped, match="tls_verify"):
            http.get("https://example.test/")
        assert http.requests == 1
        assert not sleeps
    finally:
        http.close()


@pytest.mark.parametrize("status", [503, 501, None])
def test_exhausted_retries_stop_catalog_and_article(monkeypatch, tmp_path, status):
    def handler(request):
        if status is None:
            raise httpx.ConnectError("fixture connection failed", request=request)
        return httpx.Response(status)

    offline(monkeypatch, handler)
    sleeps = []
    http = listing_http.ListingHttp(tmp_path, sleep=sleeps.append)
    try:
        with pytest.raises(SourceFetchStopped, match="http_failures: three attempts"):
            http.get("https://example.test/catalog", discover=True)
        with pytest.raises(SourceFetchStopped, match="http_failures: three attempts"):
            http.get("https://example.test/article")
        assert sleeps == [60, 120, 60, 120]
        assert http.requests == 6
    finally:
        http.close()


@pytest.mark.parametrize("remaining", [98, 98.01])
def test_http_retry_wait_reserves_pacing_and_checkpoint_time(monkeypatch, tmp_path, remaining):
    replies = iter([503, 200])
    offline(monkeypatch, lambda request: httpx.Response(next(replies)))
    monkeypatch.setattr(listing_http, "remaining_seconds", lambda: remaining)
    sleeps = []
    http = listing_http.ListingHttp(tmp_path, sleep=sleeps.append)
    source = replace(
        ref(INTERFAX, "https://www.interfax.ru"),
        config={"backfill": {"enumerator": "interfax_day", "host_min_interval_seconds": 7}},
    )
    try:
        http.configure(source, lambda: None)
        if remaining == 98:  # 60 s backoff + 7 s interval + 1 s jitter + 30 s reserve
            with pytest.raises(WindowExpired):
                http.get("https://www.interfax.ru" + ARTICLE_PATH)
            assert not sleeps and http.requests == 1
        else:
            assert http.get("https://www.interfax.ru" + ARTICLE_PATH).status_code == 200
            assert sleeps == [60] and http.requests == 2
    finally:
        http.close()


@pytest.mark.parametrize(
    ("status", "body", "reason"),
    [
        (200, b'<article>Normal page<form id="captcha" action="/comment"></form></article>', None),
        (200, b'<form action="/captcha?challenge=fixture"></form>', "captcha"),
        (200, b"<div id = 'id_captcha_frame_div'></div>", "captcha"),
        (200, b"<js-challenge-loader>" + b"article " * 3000, None),
        (503, b"<js-challenge-loader>" + b"article " * 3000, "captcha"),
        (200, b"<p>cf_chl_opt</p>" + b"article " * 3000, "bot_challenge"),
    ],
)
def test_http_captcha_requires_specific_markers_and_checks_response_size(
    monkeypatch, tmp_path, status, body, reason
):
    offline(monkeypatch, lambda request: httpx.Response(status, content=body))
    http = listing_http.ListingHttp(tmp_path)
    try:
        if reason:
            with pytest.raises(SourceFetchStopped, match=reason):
                http.get("https://example.test/")
        else:
            assert http.get("https://example.test/").status_code == 200
        assert http.requests == 1
    finally:
        http.close()


@pytest.mark.parametrize("config", [True, None, "legacy"])
def test_web_backfill_ignores_non_dict_backfill_config(config):
    source = replace(ref(PRIME, "https://1prime.ru/"), config={"backfill": config})
    collector = web.WebCollector(None, source, None, backfill=True)
    assert collector._archive_body_selector is None


def schedule(engine, slug, first, last=None, **options):
    return archive.schedule_archive(
        engine, slug, first, last or first, now=SCHEDULED_AT, spare_quota=True, **options
    )


def work(engine, settings, source=None, *, clock=lambda: RUN_AT, max_jobs=None):
    results = []
    archive.work_archive(
        engine,
        settings=settings,
        now=RUN_AT,
        clock=clock,
        spare_quota=True,
        source_slug=source,
        results=results,
        max_jobs=max_jobs,
    )
    return results


def due_again(engine):
    with Session(engine) as session, session.begin():
        session.execute(
            update(Job).where(Job.state == JobState.QUEUED).values(run_after=SCHEDULED_AT)
        )


@pytest.mark.db
def test_ensure_sources_is_insert_only_and_excludes_regular_collection(engine, settings):
    live_config = {"language": "ru", "access_mode": "public_cffi"}
    with Session(engine) as session, session.begin():
        session.add(Source(slug="moex_news", name="Live", source_type="web", config=live_config))
    summary = ensure_listing_sources(engine)
    assert set(summary["created"]) == {INTERFAX, PRIME}
    assert summary["skipped_missing_pin"] == [ISS]
    assert ensure_listing_sources(engine, iss_ca_sha256="a" * 64)["created"] == [ISS]
    with Session(engine) as session:
        before = {row.slug: (row.updated_at, row.config) for row in session.scalars(select(Source))}
    summary = ensure_listing_sources(engine, iss_ca_sha256="b" * 64)
    assert set(summary["unchanged"]) == {INTERFAX, PRIME, ISS}
    assert summary["ignored"] == {"iss_ca_sha256": "row exists; use --set-iss-pin"}
    with Session(engine) as session:
        after = {row.slug: (row.updated_at, row.config) for row in session.scalars(select(Source))}
        assert before == after
        assert after["moex_news"][1] == live_config
        for slug in (INTERFAX, PRIME, ISS):
            row = session.scalars(select(Source).filter_by(slug=slug)).one()
            assert row.source_type == "web" and not row.enabled and row.tier == 2
            assert row.region_tags == ["RU", "russia"]
            assert row.config["language"] == "ru" and row.config["russian_feed"]
            assert row.config["timezone"] == "Europe/Moscow"
        assert {INTERFAX, PRIME, ISS}.isdisjoint(row.slug for row in load_sources(session))
    scheduled = schedule_day(engine, enabled_kinds=["web"])
    assert {INTERFAX, PRIME, ISS}.isdisjoint(scheduled.enqueued)
    with pytest.raises(SourceConfigError, match="archive-only"):
        collect_now(engine, [INTERFAX, PRIME, ISS], settings=settings)


@pytest.mark.db
def test_set_iss_pin_changes_only_the_existing_archive_fingerprint(engine, monkeypatch):
    monkeypatch.setattr("mi.backfill.cli._engine", lambda: engine)
    command = ["ensure-listing-sources", "--set-iss-pin", "B" * 64]
    assert CliRunner().invoke(backfill_app, command).exit_code != 0
    ensure_listing_sources(engine, iss_ca_sha256="a" * 64)
    with Session(engine) as session, session.begin():
        source = session.scalars(select(Source).filter_by(slug=ISS)).one()
        # Simulate a row created before seeding required a fingerprint.
        trust = {**source.config["tls_trust"], "fingerprints_sha256": []}
        source.config = {**source.config, "tls_trust": trust}
        expected = {**source.config, "tls_trust": {**trust, "fingerprints_sha256": ["b" * 64]}}
    result = CliRunner().invoke(backfill_app, command)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"pin_updated": [ISS]}
    with Session(engine) as session, session.begin():
        source = session.scalars(select(Source).filter_by(slug=ISS)).one()
        assert source.config == expected
        session.add(Document(source_id=source.id, backfill=False))
    with pytest.raises(ValueError, match="no live documents"):
        ensure_listing_sources(engine, set_iss_pin="c" * 64)


@pytest.mark.db
def test_floor_and_source_scoped_cli_schedule(engine, monkeypatch):
    ensure_listing_sources(engine)
    with Session(engine) as session, session.begin():
        source = session.scalars(select(Source).filter_by(slug=INTERFAX)).one()
        source.config = {
            **source.config,
            "backfill": {**source.config["backfill"], "min_date": "2017-09-10"},
        }
    with pytest.raises(ValueError, match="2015-01-01"):
        schedule(engine, PRIME, date(2014, 12, 31))
    with pytest.raises(ValueError, match="2017-09-10"):
        schedule(engine, INTERFAX, date(2017, 9, 9))
    assert schedule(engine, INTERFAX, date(2017, 9, 10)) == 1

    monkeypatch.setattr("mi.backfill.cli._engine", lambda: engine)
    result = CliRunner().invoke(
        backfill_app,
        ["schedule", PRIME, "--from", "2015-03-01", "--to", "2015-03-31", "--spare-quota"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["scheduled"] == 1
    with Session(engine) as session:
        source = SourceRef.from_row(session.scalars(select(Source).filter_by(slug=PRIME)).one())
        assert archive._archive_url(source, date(2015, 3, 1), date(2015, 3, 31)) == (
            "https://1prime.ru/sitemap_article.xml?date_start=20150301&date_end=20150331"
        )
        assert session.scalars(select(Job).where(Job.kind == "backfill.listing")).one()
    assert queue.lease(engine, "no-spare-capacity", allow_backfill=False) is None


@pytest.mark.db
def test_resume_by_day_pit_and_unchanged_rescan(engine, settings, monkeypatch):
    ensure_listing_sources(engine, iss_ca_sha256="a" * 64)
    row = BeautifulSoup(sample("interfax", "biz_20251117.html"), "html.parser").select_one(
        '.an > div[data-id="1058460"]'
    )
    listing = f'<div class="an">{row}</div>'.encode()
    article = sample("interfax", "art_1058460.html")
    tomorrow = BUSY_DAY + timedelta(days=1)
    tomorrow_path = "/business/news/2025/11/18/"
    calls = []
    interrupted = False

    def handler(request):
        nonlocal interrupted
        path = request.url.path
        calls.append(path)
        if path == tomorrow_path and not interrupted:
            interrupted = True
            raise WindowExpired()
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content={
                BUSY_PATH: listing,
                tomorrow_path: b'<div class="an"></div>',
                ARTICLE_PATH: article,
            }[path],
        )

    offline(monkeypatch, handler)
    assert schedule(engine, INTERFAX, BUSY_DAY, tomorrow) == 1
    assert schedule(engine, ISS, BUSY_DAY, tomorrow) == 1
    assert work(engine, settings, INTERFAX)[0]["reason"] == "night_window"
    assert calls == [BUSY_PATH, ARTICLE_PATH, tomorrow_path]
    with Session(engine) as session:
        doc = session.scalars(select(Document)).one()
        assert doc.backfill and doc.published_at == datetime(2025, 11, 17, 16, 52, tzinfo=UTC)
        assert doc.available_at == doc.first_seen_at == doc.ingested_at == RUN_AT
        assert doc.edited_at is None and doc.published_at_confidence == "high"
        assert doc.meta["listing_blob_sha"] == sha256_bytes(listing)
        assert doc.meta["external_id"] == "1058460" and doc.meta["format"] == "listing_v1"
        assert doc.blob_sha == sha256_bytes(article)
        assert doc.story_cluster_id and session.scalar(
            select(Chunk.id).where(Chunk.document_id == doc.id).limit(1)
        )
        assert BlobStore(settings).read(doc.meta["listing_blob_sha"]) == listing
        done = session.scalars(select(BackfillRange).where(BackfillRange.state == "done")).one()
        assert done.date_from == done.date_to == BUSY_DAY
        assert done.input_manifest[DAY_MANIFEST]["complete"]

    due_again(engine)
    calls.clear()
    assert work(engine, settings, INTERFAX)[0]["status"] == "ok"
    assert calls == [tomorrow_path]
    assert schedule(engine, INTERFAX, BUSY_DAY, tomorrow) == 0
    assert schedule(engine, INTERFAX, BUSY_DAY, tomorrow, rescan=True) == 1
    calls.clear()
    report = work(engine, settings, INTERFAX)[0]
    assert report["status"] == "ok" and report["days_skipped"] == 2
    assert calls == [BUSY_PATH, tomorrow_path]
    with Session(engine) as session:
        assert session.scalars(select(Document)).one().content_version == 1


@pytest.mark.db
@pytest.mark.parametrize(
    ("http_status", "body", "reason"),
    [
        (200, None, "captcha"),
        (403, b"blocked", "http_403"),
        (404, b"missing", "http_404"),
        (200, b"<html><h1>Unexpected template</h1></html>", "invalid_listing"),
        (
            200,
            b'<div class="an"><div data-id="1"><a href="/business/1"><h3>No time</h3></a></div></div>',
            "invalid_listing",
        ),
    ],
)
def test_stop_pauses_all_other_ranges(engine, settings, monkeypatch, http_status, body, reason):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        content = sample("tass", "ekonomika.html") if body is None else body
        return httpx.Response(http_status, content=content)

    offline(monkeypatch, handler)
    ensure_listing_sources(engine)
    assert schedule(engine, INTERFAX, date(2015, 1, 31), date(2015, 2, 1)) == 2
    report = work(engine, settings)
    assert len(report) == len(calls) == 1
    assert report[0]["status"] == "failed" and report[0]["reason"] == reason
    assert work(engine, settings) == []
    with Session(engine) as session:
        jobs = {job.state: job for job in session.scalars(select(Job))}
        assert jobs[JobState.FAILED].attempts == 1 and jobs[JobState.QUEUED].attempts == 0
        failed = session.scalars(select(BackfillRange).filter_by(state="failed")).one()
        assert failed.input_manifest[archive.SOURCE_STOP]["reason"] == reason
    assert schedule(engine, INTERFAX, date(2015, 1, 31), resume_stopped=True) == 1


@pytest.mark.db
@pytest.mark.parametrize(
    ("status", "retry_after", "reason", "attempts"),
    [
        (503, None, "http_failures", 3),
        (503, "901", "http_failures", 1),
        (429, None, "rate_limited", 3),
        (429, "90", "rate_limited", 3),
        (429, "901", "rate_limited", 1),
    ],
)
def test_transient_article_failure_stops_and_resumes_unfinished_day(
    engine, settings, monkeypatch, status, retry_after, reason, attempts
):
    ensure_listing_sources(engine)
    blocked = True
    calls = []
    listing = (
        f'<div class="an"><div data-id="1058460"><span>19:52</span>'
        f'<a href="{ARTICLE_PATH}"><h3>Article</h3></a></div></div>'
    )
    headers = {"Retry-After": retry_after} if retry_after else {}

    def handler(request):
        path = request.url.path
        calls.append(path)
        if path == BUSY_PATH:
            return httpx.Response(200, text=listing)
        if blocked:
            return httpx.Response(status, headers=headers)
        return httpx.Response(
            200,
            text='<article itemprop="articleBody">Full article</article>',
            headers={"Content-Type": "text/html"},
        )

    offline(monkeypatch, handler)
    monkeypatch.setattr(listing_http, "remaining_seconds", lambda: None)
    monkeypatch.setattr(
        archive, "ListingHttp", lambda path: listing_http.ListingHttp(path, sleep=lambda _: None)
    )
    assert schedule(engine, INTERFAX, BUSY_DAY) == 1
    report = work(engine, settings, INTERFAX)[0]
    assert report["status"] == "failed" and report["reason"] == reason
    assert calls == [BUSY_PATH, *([ARTICLE_PATH] * attempts)]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert row.state == "failed" and row.completed_at is None
        assert row.input_manifest[archive.SOURCE_STOP]["reason"] == reason
        day = row.input_manifest[DAY_MANIFEST]
        assert not day["complete"] and day["last_id_done"] is None and day["skipped"] == []
        assert session.scalar(select(Document.id)) is None

    blocked = False
    calls.clear()
    assert schedule(engine, INTERFAX, BUSY_DAY, resume_stopped=True) == 1
    assert work(engine, settings, INTERFAX)[0]["status"] == "ok"
    assert calls == [BUSY_PATH, ARTICLE_PATH]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert row.state == "done" and row.input_manifest[DAY_MANIFEST]["complete"]
        assert session.scalars(select(Document)).one().clean_text == "Full article"


@pytest.mark.db
@pytest.mark.parametrize("status", [400, 404, 410, 451, 200])
def test_unavailable_article_is_checkpointed_across_retry_wait_and_can_be_rescanned(
    engine, settings, monkeypatch, status
):
    ensure_listing_sources(engine)
    calls = []
    second_path = "/business/1058461"
    blocked = True
    restore_first_article = False
    listing = f'''<div class="an">
        <div data-id="1058460"><span>19:52</span><a href="{ARTICLE_PATH}"><h3>Missing</h3></a></div>
        <div data-id="1058461"><span>19:53</span><a href="{second_path}"><h3>Second</h3></a></div>
        </div>'''

    def handler(request):
        path = request.url.path
        calls.append(path)
        if path == BUSY_PATH:
            return httpx.Response(200, text=listing)
        if path == ARTICLE_PATH and not restore_first_article:
            return httpx.Response(status, headers={"Content-Type": "application/json"})
        if path == second_path and blocked:
            return httpx.Response(429, headers={"Retry-After": "90"})
        return httpx.Response(
            200,
            text='<article itemprop="articleBody">Full article</article>',
            headers={"Content-Type": "text/html"},
        )

    offline(monkeypatch, handler)
    monkeypatch.setattr(listing_http, "remaining_seconds", lambda: 30)
    sleeps = []
    monkeypatch.setattr(
        archive, "ListingHttp", lambda path: listing_http.ListingHttp(path, sleep=sleeps.append)
    )
    assert schedule(engine, INTERFAX, BUSY_DAY) == 1
    assert work(engine, settings, INTERFAX)[0]["reason"] == "night_window"
    assert calls == [BUSY_PATH, ARTICLE_PATH, second_path]
    assert not sleeps
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        saved = row.input_manifest[DAY_MANIFEST]
        assert not saved["complete"] and saved["last_id_done"] == "1058460"
        assert saved["skipped"] == [
            {
                "id": "1058460",
                "url": "https://www.interfax.ru" + ARTICLE_PATH,
                "reason": f"http_{status}" if status != 200 else "unexpected_content_type",
                "status": status,
            }
        ]
        doc = session.scalars(select(Document)).one()
        assert doc.title == "Missing" and doc.published_at and doc.clean_text is None
        assert doc.meta["article_unavailable"] is True

    blocked = False
    due_again(engine)
    calls.clear()
    assert work(engine, settings, INTERFAX)[0]["status"] == "ok"
    assert calls == [BUSY_PATH, second_path]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert row.state == "done" and row.input_manifest[DAY_MANIFEST]["complete"]
        assert row.input_manifest[DAY_MANIFEST]["last_id_done"] == "1058461"
        assert row.input_manifest[DAY_MANIFEST]["skipped"] == saved["skipped"]

    restore_first_article = True
    calls.clear()
    assert schedule(engine, INTERFAX, BUSY_DAY, rescan=True) == 1
    assert work(engine, settings, INTERFAX)[0]["status"] == "ok"
    assert calls == [BUSY_PATH, ARTICLE_PATH]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert row.input_manifest[DAY_MANIFEST]["skipped"] == []
        doc = session.scalars(select(Document).where(Document.title == "Missing")).one()
        assert doc.clean_text == "Full article" and "article_unavailable" not in doc.meta


@pytest.mark.db
def test_malformed_interfax_rows_are_skipped_and_only_timed_titles_are_stored(
    engine, settings, monkeypatch
):
    ensure_listing_sources(engine)
    bad_url = "https://other.example/business/1"
    listing = f'''<div class="an">
        <div data-id="1"><span>19:52</span><a href="{bad_url}"><h3>Bad host</h3></a></div>
        <div data-id="2"><a href="/business/2"><h3>No time</h3></a></div>
        <div data-id="3"><span>19:53</span><a href="/business/3"><h3>Valid</h3></a></div>
        </div>'''
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(
            200,
            text=listing if request.url.path == BUSY_PATH else "Body",
            headers={"Content-Type": "text/html"},
        )

    offline(monkeypatch, handler)
    assert schedule(engine, INTERFAX, BUSY_DAY) == 1
    assert work(engine, settings, INTERFAX)[0]["status"] == "ok"
    assert calls == [BUSY_PATH, "/business/3"]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert row.input_manifest[DAY_MANIFEST]["skipped"] == [
            {"id": "1", "url": bad_url, "reason": "invalid_listing_row", "status": 200},
            {
                "id": "2",
                "url": "https://www.interfax.ru/business/2",
                "reason": "invalid_listing_row",
                "status": 200,
            },
        ]
        docs = {doc.title: doc for doc in session.scalars(select(Document))}
        assert set(docs) == {"Bad host", "Valid"}
        assert docs["Bad host"].meta["article_unavailable"] is True
        assert docs["Bad host"].clean_text is None


@pytest.mark.db
@pytest.mark.parametrize(
    ("failure", "all_invalid"),
    [
        ("gone", False),
        ("null_body", False),
        ("wrong_id", False),
        ("wrong_type", False),
        ("null_body", True),
    ],
)
def test_iss_invalid_details_only_stop_when_the_entire_day_is_affected(
    engine, settings, monkeypatch, failure, all_invalid
):
    ensure_listing_sources(engine, iss_ca_sha256="a" * 64)
    day = date(2026, 11, 27)
    ids = ("106460", "106462")
    paths = [f"/iss/sitenews/{external_id}.json" for external_id in ids]
    data = json.loads(sample("iss", "sn_0.json"))
    data["sitenews"]["data"] = [row for row in data["sitenews"]["data"] if str(row[0]) in ids]
    data["sitenews.cursor"]["data"] = [[0, 2, 50]]
    detail = json.loads(sample("iss", "one_106460.json"))
    columns = detail["content"]["columns"]
    recovered = False
    calls = []

    def handler(request):
        path = request.url.path
        calls.append(path)
        if path == ISS_LIST:
            return httpx.Response(200, json=data)
        external_id = Path(path).stem
        row = detail["content"]["data"][0].copy()
        row[columns.index("id")] = int(external_id)
        if not recovered and (external_id == ids[0] or all_invalid):
            if failure == "gone":
                return httpx.Response(410)
            if failure == "wrong_type":
                return httpx.Response(200, html="<html></html>")
            if failure == "null_body":
                row[columns.index("body")] = None
            elif failure == "wrong_id":
                row[columns.index("id")] = 100
        return httpx.Response(200, json={"content": {"columns": columns, "data": [row]}})

    offline(monkeypatch, handler)
    assert schedule(engine, ISS, day) == 1
    report = work(engine, settings, ISS)[0]
    assert calls == [ISS_LIST, *paths]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert row.input_manifest[DAY_MANIFEST]["skipped"] == [
            {
                "id": external_id,
                "url": f"https://iss.moex.com/iss/sitenews/{external_id}.json",
                "reason": "http_410" if failure == "gone" else "invalid_detail",
                "status": 410 if failure == "gone" else 200,
            }
            for external_id in (ids if all_invalid else ids[:1])
        ]
        assert row.input_manifest[DAY_MANIFEST]["last_id_done"] == ids[-1]
        docs = {doc.meta["external_id"]: doc for doc in session.scalars(select(Document))}
        doc = docs[ids[0]]
        assert doc.title and doc.clean_text is None and doc.meta["article_unavailable"] is True
        if all_invalid:
            assert report["status"] == "failed" and report["reason"] == "invalid_detail"
            assert row.state == "failed" and not row.input_manifest[DAY_MANIFEST]["complete"]
            assert row.input_manifest[archive.SOURCE_STOP]["reason"] == "invalid_detail"
        else:
            assert report["status"] == "ok"
            assert row.state == "done" and docs[ids[1]].clean_text

    if all_invalid:
        recovered = True
        calls.clear()
        assert schedule(engine, ISS, day, resume_stopped=True) == 1
        assert work(engine, settings, ISS)[0]["status"] == "ok"
        assert calls == [ISS_LIST, *paths]
        with Session(engine) as session:
            row = session.scalars(select(BackfillRange)).one()
            assert row.state == "done" and row.input_manifest[DAY_MANIFEST]["skipped"] == []
            assert all(doc.clean_text for doc in session.scalars(select(Document)))


@pytest.mark.db
@pytest.mark.parametrize(
    "location", ["https://other.example/catalog", "https://iss.moex.com:8443/"]
)
def test_iss_off_origin_catalog_redirect_stops_at_pinned_origin(
    engine, settings, monkeypatch, location
):
    ensure_listing_sources(engine, iss_ca_sha256="a" * 64)
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(302, headers={"Location": location})

    offline(monkeypatch, handler)
    assert schedule(engine, ISS, date(2026, 11, 27)) == 1
    report = work(engine, settings, ISS)[0]
    assert report["status"] == "failed" and report["reason"] == "iss_redirect"
    assert calls == [ISS_LIST]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert (
            row.state == "failed"
            and row.input_manifest[archive.SOURCE_STOP]["reason"] == "iss_redirect"
        )
        job = session.scalars(select(Job)).one()
        assert job.state == JobState.FAILED and job.attempts == 1


@pytest.mark.db
def test_iss_resumes_from_last_detail_id(engine, settings, monkeypatch):
    ensure_listing_sources(engine, iss_ca_sha256="a" * 64)
    day = date(2026, 11, 27)
    data = json.loads(sample("iss", "sn_0.json"))
    recent_rows = {str(row[0]): row for row in data["sitenews"]["data"]}
    ids = ("106460", "106462")
    data["sitenews"]["data"] = [recent_rows[external_id] for external_id in reversed(ids)]
    data["sitenews.cursor"]["data"] = [[0, 2, 50]]
    details = json.loads(sample("iss", "one_106460.json"))
    calls = []
    interrupted = False

    def handler(request):
        nonlocal interrupted
        path = request.url.path
        calls.append(path)
        if path == ISS_LIST:
            return httpx.Response(200, json=data)
        external_id = Path(path).stem
        if external_id == ids[1] and not interrupted:
            interrupted = True
            raise WindowExpired()
        record = details["content"]["data"][0]
        row = recent_rows[external_id]
        detail = {**details["content"], "data": [[row[0], row[2], row[3], record[3]]]}
        return httpx.Response(200, json={"content": detail})

    offline(monkeypatch, handler)
    assert schedule(engine, ISS, day) == 1
    assert work(engine, settings, ISS)[0]["status"] == "deferred"
    with Session(engine) as session:
        checkpoint = session.scalars(select(BackfillRange)).one()
        assert checkpoint.input_manifest[DAY_MANIFEST]["last_id_done"] == ids[0]
        assert session.scalars(select(Document)).one().meta["external_id"] == ids[0]

    due_again(engine)
    calls.clear()
    assert work(engine, settings, ISS)[0]["status"] == "ok"
    assert calls == [ISS_LIST, f"/iss/sitenews/{ids[1]}.json"]
    with Session(engine) as session:
        assert {doc.meta["external_id"] for doc in session.scalars(select(Document))} == set(ids)
        checkpoint = session.scalars(select(BackfillRange)).one()
        assert checkpoint.input_manifest[DAY_MANIFEST]["last_id_done"] == ids[1]
        assert checkpoint.documents_seen == checkpoint.documents_new == 2


@pytest.mark.db
def test_prime_runs_through_archive_and_keeps_early_moscow_day(engine, settings, monkeypatch):
    ensure_listing_sources(engine)
    article_url = "https://1prime.ru/20251117/rubl-864622974.html"
    article = sample("prime", "art_rubl.html").replace(b"20251117T1927+0300", b"20251117T0027+0300")
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if request.url.path == "/sitemap_article.xml":
            return httpx.Response(
                200,
                content=f"<urlset><url><loc>{article_url}</loc></url></urlset>".encode(),
                headers={"Content-Type": "application/xml"},
            )
        if request.headers.get("if-none-match") == '"fixture"':
            return httpx.Response(304)
        return httpx.Response(
            200, content=article, headers={"Content-Type": "text/html", "ETag": '"fixture"'}
        )

    offline(monkeypatch, handler)
    assert schedule(engine, PRIME, BUSY_DAY) == 1
    assert work(engine, settings, PRIME)[0]["kind"] == archive.JOB_KIND
    assert calls == [
        "https://1prime.ru/sitemap_article.xml?date_start=20251117&date_end=20251117",
        article_url,
    ]
    with Session(engine) as session:
        doc = session.scalars(select(Document)).one()
        assert doc.published_at == datetime(2025, 11, 16, 21, 27, tzinfo=UTC)
        assert doc.backfill and doc.available_at == RUN_AT
        assert "Экономика" in doc.meta["tags"]
        assert "Рубль" in doc.clean_text
    assert schedule(engine, PRIME, BUSY_DAY, rescan=True) == 1
    result = work(engine, settings, PRIME)[0]
    assert result["not_modified"] == result["documents_seen"] == 1


def prime_sitemap(*urls):
    entries = "".join(f"<url><loc>{url}</loc></url>" for url in urls)
    return httpx.Response(
        200, text=f"<urlset>{entries}</urlset>", headers={"Content-Type": "application/xml"}
    )


@pytest.mark.db
@pytest.mark.parametrize("article_count", [1, 3])
def test_prime_completed_month_with_dead_articles_does_not_retry(
    engine, settings, monkeypatch, article_count
):
    ensure_listing_sources(engine)
    articles = [f"https://1prime.ru/20150301/dead-{i}.html" for i in range(article_count)]
    monkeypatch.setattr(web, "MAX_ERRORS_KEPT", 2)

    def handler(request):
        if request.url.path == "/sitemap_article.xml":
            return prime_sitemap(*articles)
        assert str(request.url) in articles
        return httpx.Response(404)

    offline(monkeypatch, handler)
    assert schedule(engine, PRIME, date(2015, 3, 1), date(2015, 3, 31)) == 1
    assert work(engine, settings, PRIME)[0]["status"] == "ok"
    assert work(engine, settings, PRIME) == []
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert row.state == "done" and row.input_manifest["error_count"] == article_count
        errors = row.input_manifest["errors"]
        assert [error["url"] for error in errors] == articles[:2]
        assert all("404" in error["reason"] for error in errors)
        job = session.scalars(select(Job)).one()
        assert job.state == JobState.DONE and job.attempts == 1


@pytest.mark.db
@pytest.mark.parametrize(
    ("status", "reason", "attempts"),
    [(503, "http_failures", 3), (200, "bot_challenge", 1)],
)
def test_prime_stops_month_and_resumes_at_interrupted_article(
    engine, settings, monkeypatch, status, reason, attempts
):
    ensure_listing_sources(engine)
    first, last = date(2015, 3, 1), date(2015, 3, 31)
    article_url = "https://1prime.ru/20150301/article-1.html"
    article_path = "/20150301/article-1.html"
    blocked = True
    calls = []

    def handler(request):
        path = request.url.path
        calls.append(path)
        if path == "/sitemap_article.xml":
            return prime_sitemap(article_url)
        if blocked and status == 503:
            return httpx.Response(status)
        if blocked:
            body = "<script>cf_chl_opt = {};</script>" + "challenge " * 2100
        else:
            body = (
                '<meta property="article:published_time" content="20150301T0027+0300">'
                '<div class="article__body">Full PRIME article</div>'
            )
        return httpx.Response(200, text=body, headers={"Content-Type": "text/html"})

    offline(monkeypatch, handler)
    monkeypatch.setattr(listing_http, "remaining_seconds", lambda: None)
    monkeypatch.setattr(
        archive, "ListingHttp", lambda path: listing_http.ListingHttp(path, sleep=lambda _: None)
    )
    if status == 200:
        # Let the response reach WebCollector's check independently of PoliteClient's.
        monkeypatch.setattr(collector_http, "detect_bot_challenge", lambda *_: None)
    assert schedule(engine, PRIME, first, last) == 1
    report = work(engine, settings, PRIME)[0]
    assert report["status"] == "failed" and report["reason"] == reason
    assert calls == ["/sitemap_article.xml", *([article_path] * attempts)]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert row.state == "failed" and row.completed_at is None
        assert row.input_manifest[archive.SOURCE_STOP]["reason"] == reason
        assert session.scalar(select(Document.id)) is None

    blocked = False
    calls.clear()
    assert schedule(engine, PRIME, first, last, resume_stopped=True) == 1
    assert work(engine, settings, PRIME)[0]["status"] == "ok"
    assert calls == [article_path]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange)).one()
        assert row.state == "done" and row.input_manifest["error_count"] == 0
        assert session.scalars(select(Document)).one().clean_text == "Full PRIME article"


@pytest.mark.db
@pytest.mark.parametrize("child", [False, True])
def test_prime_catalog_failure_requeues_with_backoff(engine, settings, monkeypatch, child):
    ensure_listing_sources(engine)

    def handler(request):
        if child and request.url.path == "/sitemap_article.xml":
            return httpx.Response(
                200,
                text="<sitemapindex><sitemap><loc>https://1prime.ru/child.xml</loc></sitemap></sitemapindex>",
                headers={"Content-Type": "application/xml"},
            )
        return httpx.Response(404)

    offline(monkeypatch, handler)
    assert schedule(engine, PRIME, BUSY_DAY) == 1
    assert work(engine, settings, PRIME, max_jobs=1)[0]["status"] != "ok"
    with Session(engine) as session:
        job = session.scalars(select(Job)).one()
        row = session.scalars(select(BackfillRange)).one()
        assert job.state == JobState.QUEUED and job.run_after > job.updated_at
        assert row.state == "failed" and archive.SOURCE_STOP not in row.input_manifest


@pytest.mark.db
def test_prime_preserves_month_cursor_and_errors_through_another_month(
    engine, settings, monkeypatch
):
    ensure_listing_sources(engine)
    jan = date(2015, 1, 1)
    feb = date(2015, 2, 1)
    jan_article = "https://1prime.ru/20150101/jan-1.html"
    first_feb_article = "https://1prime.ru/20150201/first-1.html"
    second_feb_article = "https://1prime.ru/20150201/second-2.html"
    interrupted = False
    calls = []

    def handler(request):
        nonlocal interrupted
        url = str(request.url)
        calls.append(url)
        if request.url.path == "/sitemap_article.xml":
            if request.url.params["date_start"] == "20150101":
                return prime_sitemap(jan_article)
            return prime_sitemap(first_feb_article, second_feb_article)
        if url == first_feb_article:
            return httpx.Response(404)
        day = jan if url == jan_article else feb
        if day == feb and not interrupted:
            interrupted = True
            raise WindowExpired()
        return httpx.Response(
            200,
            text=f'<meta property="article:published_time" content="{day:%Y%m%d}T0027+0300">'
            f'<div class="article__body">Archive body for {day}</div>',
            headers={"Content-Type": "text/html"},
        )

    offline(monkeypatch, handler)
    assert schedule(engine, PRIME, jan, date(2015, 1, 31)) == 1
    assert work(engine, settings, PRIME)[0]["status"] == "ok"
    assert schedule(engine, PRIME, feb, date(2015, 2, 28)) == 1
    assert work(engine, settings, PRIME)[0]["reason"] == "night_window"
    assert calls[-2:] == [first_feb_article, second_feb_article]

    assert schedule(engine, PRIME, jan, date(2015, 1, 31), rescan=True) == 1
    assert work(engine, settings, PRIME, max_jobs=1)[0]["date_from"] == str(jan)
    due_again(engine)
    calls.clear()
    assert work(engine, settings, PRIME)[0]["status"] == "ok"
    assert calls == [second_feb_article]
    with Session(engine) as session:
        row = session.scalars(select(BackfillRange).filter_by(date_from=feb)).one()
        assert row.state == "done" and row.input_manifest["error_count"] == 1
        assert row.input_manifest["errors"][0]["url"] == first_feb_article


@pytest.mark.db
@pytest.mark.parametrize("slug", [INTERFAX, PRIME])
def test_archive_timestamps_follow_each_write(engine, settings, monkeypatch, slug):
    ensure_listing_sources(engine)
    day = RUN_AT.date()
    urls = (
        [f"https://www.interfax.ru/business/{i}" for i in (1, 2)]
        if slug == INTERFAX
        else [f"https://1prime.ru/{day:%Y%m%d}/article-{i}.html" for i in (1, 2)]
    )
    recorded = {}
    current = RUN_AT

    def clock():
        nonlocal current
        current += timedelta(minutes=10)
        return current

    def handler(request):
        if request.url.path == "/sitemap_article.xml":
            return prime_sitemap(*urls)
        if request.url.path.startswith("/business/news/"):
            return httpx.Response(
                200,
                text=f'''<div class="an">
                <div data-id="1"><span>05:01</span><a href="{urls[0]}"><h3>First</h3></a></div>
                <div data-id="2"><span>05:02</span><a href="{urls[1]}"><h3>Second</h3></a></div>
                </div>''',
            )
        url = str(request.url)
        item = urls.index(url) + 1
        recorded[url] = current + timedelta(seconds=1)
        return httpx.Response(
            200,
            text=f'<meta property="article:published_time" content="{day:%Y%m%d}T050{item}+0300">'
            f'<article class="article__body" itemprop="articleBody">Article {item}</article>',
            headers={"Content-Type": "text/html"},
        )

    offline(monkeypatch, handler)
    assert schedule(engine, slug, day) == 1
    assert work(engine, settings, slug, clock=clock)[0]["status"] == "ok"
    with Session(engine) as session:
        docs = session.scalars(select(Document).order_by(Document.url)).all()
        assert len(docs) == 2
        for item, doc in enumerate(docs, start=1):
            assert doc.published_at == RUN_AT + timedelta(minutes=item)
            assert doc.available_at == doc.first_seen_at == doc.ingested_at
            assert doc.available_at >= recorded[doc.url]
        assert docs[0].available_at < docs[1].available_at
        row = session.scalars(select(BackfillRange)).one()
        assert row.started_at == RUN_AT
        if slug == INTERFAX:
            assert row.completed_at == current > docs[-1].available_at


@pytest.mark.db
def test_changed_id_manifest_allows_revision_with_url_fallback(engine, settings, monkeypatch):
    ensure_listing_sources(engine)
    expanded = False
    new_time = RUN_AT + timedelta(days=1)
    known_url = "https://www.interfax.ru" + ARTICLE_PATH

    def handler(request):
        if request.url.path == BUSY_PATH:
            new_listing_row = (
                '<div data-id="1058477"><span>19:53</span><a href="/world/1058477">'
                "<h3>Second archive item</h3></a></div>"
                if expanded
                else ""
            )
            html = (
                '<div class="an"><div data-id="1058460"><span>19:52</span>'
                f'<a href="{ARTICLE_PATH}"><h3>First archive item</h3></a></div>'
                f"{new_listing_row}</div>"
            )
        else:
            body = (
                "Unrelated second article"
                if request.url.path.startswith("/world")
                else "Revised original article"
                if expanded
                else "Original article"
            )
            html = f'<article itemprop="articleBody">{body}</article>'
        return httpx.Response(200, text=html, headers={"Content-Type": "text/html"})

    offline(monkeypatch, handler)
    assert schedule(engine, INTERFAX, BUSY_DAY) == 1
    assert work(engine, settings, INTERFAX)[0]["documents_new"] == 1
    with Session(engine) as session, session.begin():
        doc = session.scalars(select(Document)).one()
        old_id, old_blob = doc.id, doc.blob_sha
        doc.meta = {}  # legacy row with URL identity only

    expanded = True
    assert schedule(engine, INTERFAX, BUSY_DAY, rescan=True) == 1
    results = []
    assert (
        archive.work_archive(
            engine,
            settings=settings,
            now=new_time,
            clock=lambda: new_time,
            spare_quota=True,
            results=results,
        )
        == 1
    )
    assert results[0]["documents_updated"] == results[0]["documents_new"] == 1
    with Session(engine) as session:
        doc = session.get(Document, old_id)
        assert doc.url == known_url and doc.meta["external_id"] == "1058460"
        assert doc.first_seen_at == RUN_AT and doc.ingested_at == doc.available_at == new_time
        assert doc.content_version == 2 and doc.clean_text == "Revised original article"
        assert doc.meta["revisions"][0]["blob_sha"] == old_blob
