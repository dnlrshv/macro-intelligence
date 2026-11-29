"""Exercise the real collector/blob store with offline HTTP and durable database state."""

import json
from dataclasses import asdict, replace
from datetime import date

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.backfill.anchors import Anchor, import_anchors
from mi.backfill.coverage import coverage_report
from mi.collectors.blobs import BlobStore
from mi.collectors.http import PoliteClient
from mi.collectors.sources import SourceRef
from mi.collectors.web import WebCollector
from mi.core.ids import sha256_text
from mi.db.models import Blob, Document, FetchState, LicenseClass, Source

from .test_import import make_pdf


def anchor(name, *, source="house", host="example.test", year=2020, regions=("US",)):
    return Anchor(
        id=name,
        source=source,
        publisher="Fixture House",
        authors=("Analyst A",),
        published_at=date(year, 12, 1),
        doc_type="outlook",
        horizon="",
        url=f"https://{host}/{name}.pdf",
        tier=1,
        my_pick=False,
        regions=regions,
    )


class Clock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds


@pytest.mark.db
def test_default_downloader_shares_per_host_limits_across_sources_and_redirects(
    engine, settings, monkeypatch
):
    from mi.backfill import anchors as module

    clock = Clock()
    hits = []
    entries = (
        anchor("a", source="one"),
        anchor("b", source="two"),
        anchor("c", source="three", host="other.test"),
    )

    def respond(request):
        hits.append((request.url.host, request.url.path, clock.now))
        if request.url.path == "/b.pdf":
            return httpx.Response(302, headers={"location": "https://example.test/redirect.pdf"})
        return httpx.Response(
            200, content=make_pdf(str(request.url)), headers={"content-type": "application/pdf"}
        )

    factory_calls = []

    def client_factory(**kwargs):
        factory_calls.append(kwargs)
        return PoliteClient(
            **kwargs,
            transport=httpx.MockTransport(respond),
            sleep=clock.sleep,
            monotonic=lambda: clock.now,
        )

    monkeypatch.setattr(module, "PoliteClient", client_factory)
    results = import_anchors(
        engine, settings=settings, anchors=entries, host_delays={"example.test": 5.0}
    )
    assert all(r.status == "ok" for r in results)
    assert len(factory_calls) == 1
    assert hits == [
        ("example.test", "/a.pdf", 0),
        ("example.test", "/b.pdf", 5),
        ("example.test", "/redirect.pdf", 10),
        ("other.test", "/c.pdf", 10),
    ]
    with Session(engine) as session:
        assert all(not source.enabled for source in session.scalars(select(Source)))


@pytest.mark.db
def test_interrupted_download_resumes_committed_documents_and_retries_failures(engine, settings):
    entries = (anchor("done"), anchor("interrupted"))
    hits = []

    def interrupted(request):
        hits.append(request.url.path)
        if request.url.path == "/interrupted.pdf":
            raise KeyboardInterrupt("simulated process interruption")
        return httpx.Response(
            200, content=make_pdf("committed"), headers={"content-type": "application/pdf"}
        )

    with (
        PoliteClient(transport=httpx.MockTransport(interrupted), delay_seconds=0) as client,
        pytest.raises(KeyboardInterrupt),
    ):
        import_anchors(engine, settings=settings, anchors=entries, client=client)
    assert hits == ["/done.pdf", "/interrupted.pdf"]
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 1
    hits.clear()

    def resume(request):
        hits.append(request.url.path)
        return httpx.Response(
            200, content=make_pdf("retried"), headers={"content-type": "application/pdf"}
        )

    with PoliteClient(transport=httpx.MockTransport(resume), delay_seconds=0) as client:
        results = import_anchors(engine, settings=settings, anchors=entries, client=client)
    assert hits == ["/interrupted.pdf"]
    assert results[0].stats.pages_fetched == 0 and results[0].stats.documents_unchanged == 1
    assert results[1].stats.documents_new == 1
    with Session(engine) as session:
        docs = list(session.scalars(select(Document)))
        assert len(docs) == 2 and all(doc.backfill for doc in docs)
        assert all(doc.authors == ["Analyst A"] and doc.doc_type == "outlook" for doc in docs)
        assert all(doc.meta["publisher"] == "Fixture House" for doc in docs)
    # A new invocation/client proves the checkpoint is durable rather than process memory.
    with PoliteClient(transport=httpx.MockTransport(resume), delay_seconds=0) as client:
        import_anchors(engine, settings=settings, anchors=entries, client=client)
    assert hits == ["/interrupted.pdf"]


@pytest.mark.db
@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("text/html", '<a href="https://example.test/unrequested.pdf">PDF</a>'),
        (
            "application/xml",
            "<urlset><url><loc>https://example.test/unrequested.pdf</loc></url></urlset>",
        ),
    ],
)
def test_failed_documents_retry_and_discovery_pages_do_not_expand_into_a_backfill(
    engine, settings, content_type, body
):
    entry = anchor("expected-pdf")
    hits = []

    def bad_response(request):
        hits.append(str(request.url))
        return httpx.Response(
            200,
            headers={"content-type": content_type},
            text=body,
        )

    with PoliteClient(transport=httpx.MockTransport(bad_response), delay_seconds=0) as client:
        [failed] = import_anchors(engine, settings=settings, anchors=(entry,), client=client)
    assert failed.status == "error" and "expected a document" in failed.error
    assert hits == [entry.url]
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 0
    with PoliteClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=make_pdf("valid"), headers={"content-type": "application/pdf"}
            )
        ),
        delay_seconds=0,
    ) as client:
        [retried] = import_anchors(engine, settings=settings, anchors=(entry,), client=client)
    assert retried.status == "ok" and retried.stats.documents_new == 1


@pytest.mark.db
@pytest.mark.parametrize(
    "content_type", ["application/pdf", "application/octet-stream", "text/plain"]
)
@pytest.mark.parametrize(
    "body",
    [b"<html><body>Service unavailable</body></html>", b"%PDF-1.4\ntruncated PDF"],
    ids=["html-error", "truncated-pdf"],
)
def test_pdf_parse_failures_retry_without_completion_and_resume_after_recovery(
    engine, settings, content_type, body
):
    entries = (anchor("done"), anchor("retry"))
    hits = []
    recovered = False

    def respond(request):
        hits.append((request.url.path, request.headers.get("if-none-match")))
        # Saving these validators would make every later attempt return 304.
        if request.headers.get("if-none-match") == '"v1"':
            return httpx.Response(304, headers={"etag": '"v1"'})
        content = (
            make_pdf(request.url.path) if recovered or request.url.path == "/done.pdf" else body
        )
        return httpx.Response(
            200, content=content, headers={"content-type": content_type, "etag": '"v1"'}
        )

    def run():
        # Each invocation has a fresh client; only durable state can skip a GET.
        with PoliteClient(transport=httpx.MockTransport(respond), delay_seconds=0) as client:
            return import_anchors(engine, settings=settings, anchors=entries, client=client)

    for attempt in range(2):
        done, failed = run()
        assert done.status == "ok"
        assert done.stats.pages_fetched == (1 if attempt == 0 else 0)
        assert failed.status == "error"
        assert failed.error and "parse failed" in failed.error
        assert "pdfplumber:" in failed.error and "pypdf:" in failed.error
        assert failed.stats.errors and failed.stats.documents_new == 0
        with Session(engine) as session:
            docs = list(session.scalars(select(Document)))
            assert len(docs) == 1 and docs[0].url == entries[0].url
            assert set(docs[0].meta["anchor_imports"]) == {entries[0].id}
            assert session.scalar(select(func.count()).select_from(FetchState)) == 1
            raw = session.scalar(select(Blob).where(Blob.size_bytes == len(body)))
            assert raw is not None and BlobStore(settings).read(raw.sha256) == body
    assert hits == [("/done.pdf", None), ("/retry.pdf", None), ("/retry.pdf", None)]

    recovered = True
    done, retried = run()
    assert done.stats.pages_fetched == 0
    assert retried.status == "ok" and retried.stats.documents_new == 1
    assert hits[-1] == ("/retry.pdf", None) and len(hits) == 4
    with Session(engine) as session:
        docs = list(session.scalars(select(Document)))
        assert len(docs) == 2 and all(doc.backfill for doc in docs)
        assert all(doc.meta["anchor_imports"] and "parse_error" not in doc.meta for doc in docs)
    assert all(result.stats.pages_fetched == 0 for result in run())
    assert len(hits) == 4


@pytest.mark.db
@pytest.mark.parametrize("checkpoint", [False, True])
def test_resume_repairs_legacy_failed_pdf_with_saved_validators(engine, settings, checkpoint):
    entry = anchor("legacy-failure")
    with Session(engine) as session, session.begin():
        source = Source(
            slug=entry.source,
            name=entry.publisher,
            url=entry.url,
            source_type="web",
            license_class=LicenseClass.PUBLIC,
            config={"access_mode": "public_http"},
        )
        session.add(source)
        session.flush()
        ref = SourceRef.from_row(source)
    # Model the previous permissive capture, including its durable HTTP validators.
    with PoliteClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                content=b"<html>Service unavailable</html>",
                headers={"content-type": "application/pdf", "etag": '"v1"'},
            )
        ),
        delay_seconds=0,
    ) as client:
        WebCollector(
            engine,
            ref,
            BlobStore(settings),
            client=client,
            backfill=True,
            document_only=True,
            document_metadata={"anchor_id": entry.id},
        ).run()
    with Session(engine) as session, session.begin():
        doc = session.scalar(select(Document))
        assert doc.meta["parse_error"]
        if checkpoint:
            signature = sha256_text(json.dumps(asdict(entry), default=str, sort_keys=True))
            doc.meta = {**doc.meta, "anchor_imports": {entry.id: signature}}
        doc_id = doc.id
    hits = []

    def respond(request):
        hits.append(request.headers.get("if-none-match"))
        if request.headers.get("if-none-match"):
            return httpx.Response(304)
        return httpx.Response(
            200, content=make_pdf("repaired"), headers={"content-type": "application/pdf"}
        )

    with PoliteClient(transport=httpx.MockTransport(respond), delay_seconds=0) as client:
        [result] = import_anchors(engine, settings=settings, anchors=(entry,), client=client)
    assert hits == [None]
    assert result.status == "ok" and result.stats.documents_updated == 1
    with Session(engine) as session:
        doc = session.get(Document, doc_id)
        assert doc.clean_text == "repaired" and "parse_error" not in doc.meta
        assert entry.id in doc.meta["anchor_imports"]


@pytest.mark.db
def test_valid_pdf_without_extractable_text_can_complete(engine, settings):
    entry = anchor("textless")
    with PoliteClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=make_pdf(""), headers={"content-type": "application/pdf"}
            )
        ),
        delay_seconds=0,
    ) as client:
        [result] = import_anchors(engine, settings=settings, anchors=(entry,), client=client)
    assert result.status == "ok"
    with Session(engine) as session:
        doc = session.scalar(select(Document))
        assert doc is not None and doc.clean_text is None
        assert doc.meta["anchor_imports"] and "parse_error" not in doc.meta


@pytest.mark.db
def test_sha256_dedup_reuses_existing_blob_across_sources_and_aliases(engine, settings):
    content = make_pdf("same bytes")
    store = BlobStore(settings)
    with Session(engine) as session, session.begin():
        sha = store.put(session, content, "application/pdf")
    before = store.path_for(sha).stat().st_mtime_ns
    entries = (anchor("one"), anchor("alias"), anchor("other-source", source="other"))
    with PoliteClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=content, headers={"content-type": "application/pdf"}
            )
        ),
        delay_seconds=0,
    ) as client:
        results = import_anchors(engine, settings=settings, anchors=entries, client=client)
    assert [r.stats.documents_duplicate for r in results] == [0, 1, 0]
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Blob)) == 1
        docs = list(session.scalars(select(Document)))
        assert len(docs) == 2 and {d.blob_sha for d in docs} == {sha}
        assert all(d.backfill for d in docs)
    assert store.path_for(sha).stat().st_mtime_ns == before
    assert list(store.root.glob("*/*")) == [store.path_for(sha)]
    # Both aliases retain completion checkpoints on the shared document.
    with PoliteClient(
        transport=httpx.MockTransport(lambda request: pytest.fail("already captured"))
    ) as client:
        assert all(
            r.stats.pages_fetched == 0
            for r in import_anchors(engine, settings=settings, anchors=entries, client=client)
        )


@pytest.mark.db
def test_resume_repairs_missing_blob_and_reapplies_changed_metadata(engine, settings):
    entry = anchor("repair")
    headers_seen = []

    def respond(request):
        headers_seen.append(request.headers.get("if-none-match"))
        if "if-none-match" in request.headers:
            return httpx.Response(304)
        return httpx.Response(
            200, content=make_pdf("raw"), headers={"content-type": "application/pdf", "etag": "v1"}
        )

    def run(item):
        with PoliteClient(transport=httpx.MockTransport(respond), delay_seconds=0) as client:
            return import_anchors(engine, settings=settings, anchors=(item,), client=client)

    run(entry)
    [updated] = run(replace(entry, authors=("Corrected author",)))
    assert updated.stats.not_modified == 1
    store = BlobStore(settings)
    with Session(engine) as session:
        doc = session.scalar(select(Document))
        assert doc.authors == ["Corrected author"]
        path = store.path_for(doc.blob_sha)
    path.unlink()
    [repaired] = run(replace(entry, authors=("Corrected author",)))
    assert repaired.status == "ok" and repaired.stats.pages_fetched == 1
    assert path.is_file() and headers_seen == [None, "v1", None]


@pytest.mark.db
def test_coverage_counts_captures_by_source_year_region_with_unknowns(engine, settings):
    entries = (
        anchor("a", year=2019, regions=("US", "global")),
        anchor("b", year=2024, source="other", regions=("JP",)),
    )
    with PoliteClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=make_pdf(str(request.url)), headers={"content-type": "application/pdf"}
            )
        ),
        delay_seconds=0,
    ) as client:
        import_anchors(engine, settings=settings, anchors=entries, client=client)
    with Session(engine) as session, session.begin():
        source = session.scalar(select(Source).where(Source.slug == "house"))
        source.region_tags = []
        session.add(Document(source_id=source.id, backfill=True, meta={}))
        session.add(Document(source_id=source.id, backfill=False, meta={}))
    report = coverage_report(engine)
    assert report["documents"] == 3  # excludes foreground; region membership counts may overlap
    assert report["coverage"] == [
        {"source": "house", "year": "2019", "region": "US", "documents": 1},
        {"source": "house", "year": "2019", "region": "global", "documents": 1},
        {"source": "house", "year": "unknown", "region": "unknown", "documents": 1},
        {"source": "other", "year": "2024", "region": "JP", "documents": 1},
    ]
    assert {s["source"] for s in report["seeds"] if s["status"] == "unverified"} == {
        "dbresearch",
        "crimsonanalytics",
    }


@pytest.mark.db
def test_coverage_includes_existing_crimson_p1_export_without_http(engine, settings):
    from pathlib import Path

    from mi.importers.custom import import_jsonl

    fixture = Path(__file__).parents[1] / "fixtures" / "jsonl" / "sponsr.jsonl"
    # The supplied P1 fixture is an explicit local export; no URL is synthesized/fetched.
    summary = import_jsonl(engine, settings, fixture, "crimsonanalytics")
    assert summary["new"] == 3
    report = coverage_report(engine)
    assert report["documents"] == 3
    assert all(row["source"] == "crimsonanalytics" for row in report["coverage"])
    assert sum(row["documents"] for row in report["coverage"]) == 3
    with Session(engine) as session:
        docs = list(session.scalars(select(Document)))
        assert all(doc.backfill and doc.authors == ["Crimson Analytics"] for doc in docs)


@pytest.mark.db
def test_downloader_rejects_existing_source_without_public_access_class(engine, settings):
    entry = anchor("public-claim")
    with Session(engine) as session, session.begin():
        session.add(Source(slug="house", name="Existing source", source_type="web"))
    with (
        PoliteClient(
            transport=httpx.MockTransport(lambda request: pytest.fail("no HTTP permitted"))
        ) as client,
        pytest.raises(ValueError, match="requires public access"),
    ):
        import_anchors(engine, settings=settings, anchors=(entry,), client=client)
