"""Round-three P0/P1 regressions; all HTTP is stubbed or served by local fixtures."""

from __future__ import annotations

import socket
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import Engine, event, select
from sqlalchemy.orm import Session

from mi.collectors.cffi import CffiClient
from mi.collectors.http import PoliteClient
from mi.collectors.registry import import_registry
from mi.collectors.rss import parse_rss_config, sync_rss_sources
from mi.collectors.scheduler import collect_now
from mi.core.settings import Settings
from mi.db.models import BackfillRange, Chunk, Document, Source
from mi.importers.news_unified import import_news_unified
from tests.importers.test_news_unified import _write_parquet

from .conftest import Site, add_source, visit
from .test_rss import _rss2_xml
from .test_web_collector import article_html

NOW = datetime(2026, 11, 14, 12, tzinfo=UTC)


def archive_row(ext_id: str, *, url: str | None = None, body: str = "") -> dict:
    return {
        "id": ext_id,
        "source": "Regression Wire",
        "title": f"Report {ext_id}",
        "summary": "Short teaser",
        "article_body": body,
        "url": url or f"https://news.example/{ext_id}",
        "published": NOW - timedelta(days=1),
        "published_date": date(2026, 11, 13),
    }


@pytest.mark.db
def test_registry_reimport_updates_unpromoted_and_promoted_tiers(engine: Engine, tmp_path: Path):
    registry = tmp_path / "sources.yaml"
    tiers = tmp_path / "tiers.yaml"
    registry.write_text("sources: []\n")
    tiers.write_text(
        "tiers:\n- name: tier_1_wire\n  weight: 1.6\n  sources: [Stub Wire, Promoted Wire]\n"
    )
    assert import_registry(engine, registry, tiers).created == 2
    sync_rss_sources(
        engine,
        parse_rss_config(
            {
                "feeds": [
                    {
                        "slug": "promoted",
                        "name": "Promoted Wire",
                        "url": "https://news.example/feed",
                    },
                ]
            }
        ),
    )
    with Session(engine) as session, session.begin():
        promoted = session.scalar(select(Source).where(Source.slug == "promoted"))
        promoted_id = promoted.id
        promoted.my_pick = True
        promoted_config = {k: v for k, v in promoted.config.items() if k != "tier"}
    tiers.write_text(
        "tiers:\n- name: tier_4_other\n  weight: 0.3\n  sources: [Stub Wire, Promoted Wire]\n"
    )
    result = import_registry(engine, registry, tiers)
    assert (result.created, result.updated, result.tier_stubs, result.tier_matched) == (0, 2, 1, 1)
    with Session(engine) as session:
        stub = session.scalar(select(Source).where(Source.slug == "tier-stub-wire"))
        promoted = session.get(Source, promoted_id)
        assert stub.tier == promoted.tier == 4
        assert (
            stub.config["tier"]
            == promoted.config["tier"]
            == {"name": "tier_4_other", "weight": 0.3}
        )
        assert promoted.slug == "promoted" and promoted.source_type == "rss" and promoted.my_pick
        assert {k: v for k, v in promoted.config.items() if k != "tier"} == promoted_config
        assert len(list(session.scalars(select(Source)))) == 2


@pytest.mark.db
def test_rss_config_removes_credentials_before_origin_replacement(
    engine: Engine, site: Site, settings: Settings
):
    old = {
        "slug": "credentials",
        "name": "Credentials Wire",
        "url": site.url("/old.xml"),
        "headers": {"Authorization": "Bearer removed-token"},
        "user_agent": "custom-agent",
        "timezone": "Europe/Moscow",
        "link_allow": [".*"],
        "impersonate": "safari",
        "access_mode": "public_cffi",
    }
    sync_rss_sources(engine, parse_rss_config({"feeds": [old]}))
    with Session(engine) as session, session.begin():
        source = session.scalar(select(Source).where(Source.slug == "credentials"))
        source.config = {**source.config, "tls_trust": {"old": "trust"}, "diagnostic": "keep"}
    replacement = {
        "slug": "credentials",
        "name": "Credentials Wire",
        "url": site.url("/new.xml").replace("127.0.0.1", "localhost"),
        "headers": {},
    }
    site.add("/new.xml", _rss2_xml(), content_type="application/rss+xml")
    sync_rss_sources(engine, parse_rss_config({"feeds": [replacement]}))
    with Session(engine) as session:
        config = session.scalar(select(Source.config).where(Source.slug == "credentials"))
        assert not (
            {"request_headers", "user_agent", "timezone", "tls_trust", "impersonate", "extract"}
            & config.keys()
        )
        assert config["diagnostic"] == "keep"
    [result] = collect_now(engine, ["credentials"], settings=settings)
    assert result.status == "ok", result.error
    assert "authorization" not in site.hits("/new.xml")[0].headers


@pytest.mark.db
def test_public_cffi_rss_without_user_agent_polls_successfully(
    engine: Engine, site: Site, settings: Settings
):
    site.add("/cffi.xml", _rss2_xml(), content_type="application/rss+xml")
    add_source(
        engine,
        "cffi_wire",
        site.url("/cffi.xml"),
        source_type="rss",
        config={"access_mode": "public_cffi"},
    )
    [result] = collect_now(engine, ["cffi_wire"], settings=settings)
    assert result.status == "ok", result.error
    assert "Chrome/" in site.hits("/cffi.xml")[0].headers["user-agent"]


def test_cffi_reset_user_agent_restores_impersonated_default(site: Site):
    site.page("/ua")
    with CffiClient(delay_seconds=0) as client:
        client.set_user_agent("temporary-agent")
        client.get(site.url("/ua"))
        client.set_user_agent(None)
        client.get(site.url("/ua"))
    assert site.hits("/ua")[0].headers["user-agent"] == "temporary-agent"
    assert "Chrome/" in site.hits("/ua")[1].headers["user-agent"]


class MemorySocket:
    def __init__(self, connected):
        self.payload = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
        self.connected = connected

    def recv(self, max_bytes):
        payload, self.payload = self.payload, b""
        return payload

    def send(self, data):
        return len(data)

    def settimeout(self, timeout):
        pass

    def setsockopt(self, *args):
        pass

    def connect(self, address):
        self.connected.append(address[0])

    def close(self):
        pass


def test_real_http_transport_retries_transient_dns_then_succeeds(monkeypatch: pytest.MonkeyPatch):
    calls = []
    connected = []

    def resolve(host, port, **kwargs):
        calls.append(host)
        if len(calls) == 1:
            raise socket.gaierror(socket.EAI_AGAIN, "temporary failure")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", port))]

    def make_socket(*args, **kwargs):
        return MemorySocket(connected)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "socket", make_socket)
    sleeps = []
    with PoliteClient(delay_seconds=0, retries=2, sleep=sleeps.append) as client:
        assert client.get("http://news.example/story").text == "ok"
    assert calls == ["news.example", "news.example"]
    assert connected == ["8.8.8.8"] and len(sleeps) == 1


@pytest.mark.parametrize("destination", ["http://news.example/story", "http://127.0.0.2/story"])
def test_real_http_transport_failures_obey_fetcher_contract(
    destination, monkeypatch: pytest.MonkeyPatch
):
    def fail(*args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "no such host")

    monkeypatch.setattr(socket, "getaddrinfo", fail)
    with PoliteClient(delay_seconds=0, retries=0) as client, pytest.raises(httpx.ConnectError):
        client.get(destination)


@pytest.mark.parametrize("redirect", [False, True])
def test_cffi_pins_even_without_url_callback_and_rejects_private_hops(
    redirect, monkeypatch: pytest.MonkeyPatch
):
    sent = []

    class StubSession:
        def __init__(self, **kwargs):
            self.curl_options = {}

        def get(self, url, **kwargs):
            sent.append(url)
            return SimpleNamespace(
                status_code=302, headers={"location": "http://127.0.0.2/internal"}
            )

        def close(self):
            pass

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", port))],
    )
    url = "http://news.example/start" if redirect else "http://127.0.0.2/internal"
    with (
        CffiClient(session_factory=StubSession, delay_seconds=0, retries=0) as client,
        pytest.raises(httpx.ConnectError, match="publicly routable"),
    ):
        client.get(url)
    assert sent == ([url] if redirect else [])


@pytest.mark.db
@pytest.mark.parametrize("failure", ["dns", "private"])
def test_web_visit_continues_after_unsafe_or_unresolvable_child(
    engine: Engine, site: Site, settings: Settings, monkeypatch: pytest.MonkeyPatch, failure
):
    site.page("/catalog", "/bad.pdf", "/healthy")
    site.add("/healthy", article_html("Healthy report"))
    target = (
        "http://127.0.0.2/private.pdf" if failure == "private" else "http://dead.example/bad.pdf"
    )
    site.add("/bad.pdf", "", status=302, headers={"Location": target})
    if failure == "dns":
        resolve = socket.getaddrinfo

        def fail(host, *args, **kwargs):
            if host == "dead.example":
                raise socket.gaierror(socket.EAI_NONAME, "dead host")
            return resolve(host, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", fail)
    ref = add_source(
        engine, "child_errors", site.url("/catalog"), config={"extract": {"capture_articles": True}}
    )
    with PoliteClient(delay_seconds=0, retries=0) as client:
        result = visit(engine, ref, settings, client=client)
    assert result.status == "partial", result.error
    assert len(result.stats.errors) == 1 and "/bad.pdf" in result.stats.errors[0]
    with Session(engine) as session:
        assert (
            session.scalar(select(Document).where(Document.url == site.url("/healthy"))) is not None
        )


@pytest.mark.db
@pytest.mark.parametrize("has_body", [False, True])
def test_archive_overlap_preserves_collected_full_text_and_live_provenance(
    engine: Engine, site: Site, settings: Settings, tmp_path: Path, has_body
):
    link = site.url("/article")
    full_text = "Distinctive full article content on inflation and monetary policy. " * 40
    site.add("/article", article_html("Live article", extra=full_text))
    site.add(
        "/live.xml",
        _rss2_xml(("live-guid", "Live article", link, "Short teaser", "")),
        content_type="application/rss+xml",
    )
    add_source(
        engine,
        "live_wire",
        site.url("/live.xml"),
        source_type="rss",
        config={"fetch_full_text": True, "news_unified_source": "Regression Wire"},
    )
    [collected] = collect_now(engine, ["live_wire"], settings=settings, now=lambda: NOW)
    assert collected.stats.documents_new == 1, collected.error
    with Session(engine) as session:
        doc = session.scalar(select(Document))
        before = (
            doc.id,
            doc.blob_sha,
            doc.clean_text,
            doc.content_version,
            doc.available_at,
            doc.ingested_at,
            doc.edited_at,
            doc.first_seen_at,
            doc.backfill,
            doc.story_cluster_id,
        )
        chunks_before = list(
            session.scalars(
                select(Chunk.text).where(Chunk.document_id == doc.id).order_by(Chunk.ord)
            )
        )
        assert full_text.strip() in doc.clean_text and doc.meta["full_text_fetched"]
        assert not doc.backfill
    row = archive_row(
        "archive-id",
        url=link + "?utm_source=archive",
        body="Archive enriched full body" if has_body else "",
    )
    directory = tmp_path / "overlap"
    _write_parquet(directory / "batch.parquet", [row])
    imported_at = NOW + timedelta(days=1)
    result = import_news_unified(engine, settings, directory, now=imported_at)
    assert (
        result.new == 0
        and result.updated == int(has_body)
        and result.unchanged == int(not has_body)
    ), result.errors
    with Session(engine) as session:
        docs = list(session.scalars(select(Document)))
        assert len(docs) == 1
        doc = docs[0]
        assert doc.id == before[0] and not doc.backfill
        assert doc.first_seen_at == before[7] and doc.edited_at == before[6]
        chunks_after = list(
            session.scalars(
                select(Chunk.text).where(Chunk.document_id == doc.id).order_by(Chunk.ord)
            )
        )
        if has_body:
            assert doc.content_version == before[3] + 1 and doc.available_at == imported_at
            assert "Archive enriched full body" in doc.clean_text
        else:
            assert (
                doc.id,
                doc.blob_sha,
                doc.clean_text,
                doc.content_version,
                doc.available_at,
                doc.ingested_at,
                doc.edited_at,
                doc.first_seen_at,
                doc.backfill,
                doc.story_cluster_id,
            ) == before
            assert chunks_after == chunks_before


@pytest.mark.db
@pytest.mark.parametrize("mode", ["rss", "archive"])
def test_url_identity_matching_loads_history_once_without_article_payloads(
    engine: Engine, site: Site, settings: Settings, tmp_path: Path, mode
):
    ref = add_source(
        engine,
        "identity_wire",
        site.url("/feed"),
        source_type="rss",
        config={"news_unified_source": "Regression Wire"},
    )
    with Session(engine) as session, session.begin():
        for index in range(50):
            session.add(
                Document(
                    source_id=ref.id,
                    url=f"https://news.example/old/{index}/?utm_source=old",
                    clean_text="Historical full article payload " * 100,
                    meta={"external_id": f"old-{index}"},
                )
            )
    rows = [archive_row(f"new-{i}") for i in range(8)]
    # A legacy URL without canonical metadata must match despite tracking differences.
    rows.append(archive_row("legacy-new-guid", url="https://news.example/old/0?utm_source=new"))
    site.add(
        "/feed",
        _rss2_xml(*[(r["id"], r["title"], r["url"], r["summary"], "") for r in rows]),
        content_type="application/rss+xml",
    )
    _write_parquet(tmp_path / "archive" / "batch.parquet", rows)
    history_loads = []
    identity_queries = []

    def loaded(doc, context):
        if doc.url and "/old/" in doc.url:
            history_loads.append(doc.id)

    def query(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("SELECT documents.id, documents.url,"):
            identity_queries.append(statement)

    event.listen(Document, "load", loaded)
    event.listen(engine, "before_cursor_execute", query)
    try:
        if mode == "rss":
            [result] = collect_now(engine, ["identity_wire"], settings=settings, now=lambda: NOW)
            assert result.stats.documents_new == 8, result.error
        else:
            result = import_news_unified(engine, settings, tmp_path / "archive", now=NOW)
            assert result.new == 8 and not result.errors, result.errors
    finally:
        event.remove(Document, "load", loaded)
        event.remove(engine, "before_cursor_execute", query)
    assert len(history_loads) <= 3, "unrelated historical article payloads must never be loaded"
    assert len(identity_queries) == 1
    assert all(
        "documents.clean_text" not in query and "documents.meta," not in query
        for query in identity_queries
    )


@pytest.mark.db
def test_checkpoint_skips_unchanged_slices_tracks_supplements_and_resets_timing(
    engine: Engine, settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import mi.importers.news_unified as importer

    directory = tmp_path / "checkpoints"
    _write_parquet(directory / "first.parquet", [archive_row("a"), archive_row("b")])
    assert import_news_unified(engine, settings, directory, now=NOW).new == 2
    later = NOW + timedelta(days=2)
    original = importer._import_slice
    with monkeypatch.context() as patch:
        patch.setattr(
            importer,
            "_import_slice",
            lambda *args, **kwargs: pytest.fail("unchanged slice was imported"),
        )
        result = import_news_unified(engine, settings, directory, now=later)
    assert result.ranges_skipped == 1 and result.ranges_done == 0
    with Session(engine) as session:
        checkpoint = session.scalar(select(BackfillRange))
        assert checkpoint.started_at == checkpoint.completed_at == NOW
    # Simulate upgrading an old checkpoint before importing a supplementary batch.
    with Session(engine) as session, session.begin():
        checkpoint = session.scalar(select(BackfillRange))
        checkpoint.input_manifest = {}

    # Simulate importing only a supplementary batch in a different directory.
    supplement = tmp_path / "supplement"
    _write_parquet(supplement / "second.parquet", [archive_row("b"), archive_row("c")])
    result = import_news_unified(engine, settings, supplement, now=later)
    assert result.new == 1 and result.unchanged == 1
    with Session(engine) as session:
        checkpoint = session.scalar(select(BackfillRange))
        assert checkpoint.documents_seen == 3 and checkpoint.documents_new == 3
        assert checkpoint.started_at == checkpoint.completed_at == later
    # --rescan explicitly invokes row-level validation even for the same digest.
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(importer, "_import_slice", counted)
    result = import_news_unified(engine, settings, supplement, rescan=True, now=later)
    assert calls == [True] and result.ranges_skipped == 0 and result.unchanged == 2

    # A partial replacement of an input file must not erase earlier seen IDs either.
    _write_parquet(supplement / "second.parquet", [archive_row("c")])
    result = import_news_unified(engine, settings, supplement, now=later)
    assert result.unchanged == 1 and result.ranges_done == 1
    with Session(engine) as session:
        checkpoint = session.scalar(select(BackfillRange))
        assert checkpoint.documents_seen == 3 and checkpoint.documents_new == 3


@pytest.mark.db
def test_rss_retries_transient_dns_for_feed_and_article(
    engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
):
    from mi.collectors.blobs import BlobStore
    from mi.collectors.rss import RssCollector

    attempts = {}
    real_resolve = socket.getaddrinfo

    def resolve(host, port, *args, **kwargs):
        if host in {"localhost", "127.0.0.1", "::1"}:
            return real_resolve(host, port, *args, **kwargs)
        assert host in {"feed.example", "article.example"}
        attempts[host] = attempts.get(host, 0) + 1
        if attempts[host] == 1:
            raise socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    feed = "https://feed.example/feed.xml"
    article = "https://article.example/report"
    xml = _rss2_xml(("dns-item", "DNS report", article, "Teaser", ""))

    def respond(request):
        content = xml if str(request.url) == feed else article_html("DNS report")
        return httpx.Response(
            200,
            content=content,
            headers={
                "Content-Type": "application/rss+xml" if str(request.url) == feed else "text/html"
            },
        )

    ref = add_source(engine, "dns_wire", feed, source_type="rss", config={"fetch_full_text": True})
    with PoliteClient(
        delay_seconds=0, retries=1, sleep=lambda _: None, transport=httpx.MockTransport(respond)
    ) as client:
        result = RssCollector(
            engine, ref, BlobStore(settings), client=client, now=lambda: NOW
        ).run()
    assert result.status == "ok" and result.stats.documents_new == 1, result.error
    assert attempts == {"feed.example": 2, "article.example": 2}
    with Session(engine) as session:
        assert session.scalar(select(Document)).meta["full_text_fetched"] is True
