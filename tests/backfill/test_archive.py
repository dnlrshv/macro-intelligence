import uuid
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from mi.backfill.archive import (
    PRIORITY,
    collect_progress,
    in_nightly_window,
    month_ranges,
    schedule_archive,
    work_archive,
)
from mi.collectors.blobs import BlobStore
from mi.collectors.http import HttpResponse
from mi.collectors.parse import ParsedDocument
from mi.collectors.sources import SourceRef
from mi.collectors.web import WebCollector
from mi.db import queue
from mi.db.models import Document, LicenseClass, PublishedAtConfidence, Source
from mi.health.queries import collect_health


def test_month_ranges_keep_inclusive_per_source_dates():
    assert month_ranges(date(2019, 12, 30), date(2020, 2, 2)) == (
        (date(2019, 12, 30), date(2019, 12, 31)),
        (date(2020, 1, 1), date(2020, 1, 31)),
        (date(2020, 2, 1), date(2020, 2, 2)),
    )
    with pytest.raises(ValueError):
        month_ranges(date(2020, 2, 2), date(2020, 2, 1))


@pytest.mark.parametrize("hour,expected", [(0, True), (5, True), (6, False), (23, False)])
def test_backfill_is_restricted_to_host_nightly_window(hour, expected):
    assert in_nightly_window(datetime(2026, 10, 30, hour, tzinfo=UTC)) is expected


def test_archive_worker_does_not_lease_without_spare_quota_or_at_daytime(engine):
    assert work_archive(engine, spare_quota=False, now=datetime(2026, 10, 30, 2, tzinfo=UTC)) == 0
    assert work_archive(engine, spare_quota=True, now=datetime(2026, 10, 30, 12, tzinfo=UTC)) == 0


@pytest.mark.parametrize("kinds", [None, ["backfill.archive"]])
def test_scheduled_archive_requires_explicit_backfill_lease_permission(engine, kinds):
    slug = f"archive-lease-{uuid.uuid4().hex[:8]}"
    with Session(engine) as session, session.begin():
        source = Source(
            slug=slug,
            name="Fixture",
            source_type="web",
            config={"backfill": {"sitemap_url": "https://example.test/archive.xml"}},
        )
        session.add(source)
    # Schedule in an elapsed nightly window so the real queue clock considers it due.
    night = (datetime.now(UTC) - timedelta(days=1)).replace(
        hour=2, minute=0, second=0, microsecond=0
    )
    assert in_nightly_window(night)
    assert (
        schedule_archive(
            engine, slug, date(2019, 1, 1), date(2019, 1, 31), now=night, spare_quota=True
        )
        == 1
    )
    with engine.connect() as conn:
        job = conn.execute(
            text(
                "SELECT id, payload, run_after, max_attempts FROM jobs WHERE kind='backfill.archive'"
            )
        ).one()
    assert "backfill" not in job.payload
    assert job.max_attempts >= 200
    assert job.run_after == night

    assert work_archive(engine, spare_quota=False, now=night) == 0
    assert work_archive(engine, spare_quota=True, now=night.replace(hour=12)) == 0
    assert queue.lease(engine, "foreground", kinds=kinds, allow_backfill=False) is None
    with engine.connect() as conn:
        state, attempts = conn.execute(
            text("SELECT state, attempts FROM jobs WHERE id=:id"), {"id": job.id}
        ).one()
        assert state == "queued" and attempts == 0
        assert conn.execute(text("SELECT count(*) FROM job_attempts")).scalar_one() == 0

    held = queue.lease(engine, "nightly-spare-quota", kinds=kinds, allow_backfill=True)
    assert held is not None and held.job_id == job.id
    assert held.kind == "backfill.archive" and held.payload == job.payload
    assert held.attempt_no == 1


def test_archive_partial_result_retries_and_license_class_is_enum(
    engine, clean_backfill_rows, settings, monkeypatch
):
    slug = f"partial-fixture-{uuid.uuid4().hex[:8]}"
    with engine.begin() as conn:
        source_id = conn.execute(
            text("""
            INSERT INTO sources (slug, name, source_type, license_class, config)
            VALUES (:slug, 'Fixture', 'web', 'premium',
                    '{"backfill":{"archive_url_template":"https://example.test/{date_from}/{date_to}"}}')
            RETURNING id
            """),
            {"slug": slug},
        ).scalar_one()
        range_id = conn.execute(
            text("""
            INSERT INTO backfill_ranges (source_id, date_from, date_to)
            VALUES (:source, '2019-01-01', '2019-01-31') RETURNING id
            """),
            {"source": source_id},
        ).scalar_one()
    queue.enqueue(
        engine,
        "backfill.archive",
        {"range_id": str(range_id), "source_id": str(source_id), "slug": slug},
        idempotency_key=f"test:{range_id}",
        priority=PRIORITY,
    )

    class PartialCollector:
        def __init__(self, _engine, ref, _blobs, *, backfill, published_at_range, progress):
            assert callable(progress)
            assert isinstance(ref, SourceRef)
            assert ref.license_class is LicenseClass.PREMIUM
            assert backfill is True
            assert published_at_range == (date(2019, 1, 1), date(2019, 1, 31))

        def run(self):
            return SimpleNamespace(
                status="partial",
                error="one PDF failed",
                stats=SimpleNamespace(documents_seen=1, documents_new=1),
                summary=lambda: {"status": "partial"},
            )

    monkeypatch.setattr("mi.backfill.archive.WebCollector", PartialCollector)
    assert (
        work_archive(
            engine,
            spare_quota=True,
            now=datetime(2026, 10, 30, 2, tzinfo=UTC),
            max_jobs=1,
            settings=settings,
        )
        == 1
    )
    with engine.connect() as conn:
        state = conn.execute(
            text("SELECT state FROM backfill_ranges WHERE id=:id"), {"id": range_id}
        ).scalar_one()
        job_state = conn.execute(
            text("SELECT state FROM jobs WHERE kind='backfill.archive'")
        ).scalar_one()
    assert state == "failed"
    assert job_state == "queued"


def test_sitemap_index_imports_child_pdf_and_enforces_publication_range(
    engine, clean_backfill_rows, settings, monkeypatch
):
    slug = f"sitemap-fixture-{uuid.uuid4().hex[:8]}"
    root = "https://example.test/sitemap-index.xml"
    child = "https://example.test/2019-sitemap.xml"
    inside = "https://example.test/inside.pdf"
    outside = "https://example.test/outside.pdf"

    class SitemapClient:
        def __init__(self):
            self.requested = []

        def get(self, url, validators=None, *, discover=False):
            self.requested.append(url)
            if url == root:
                body = (
                    f"<sitemapindex><sitemap><loc>{child}</loc></sitemap></sitemapindex>".encode()
                )
                content_type = "application/xml"
            elif url == child:
                body = (
                    "<urlset><url><loc>" + inside + "</loc></url>"
                    "<url><loc>" + outside + "</loc></url></urlset>"
                ).encode()
                content_type = "application/xml"
            else:
                body = b"%PDF-fixture"
                content_type = "application/pdf"
            return HttpResponse(url, url, 200, {"content-type": content_type}, body)

        def close(self):
            pass

    with Session(engine) as session, session.begin():
        source = Source(
            slug=slug,
            name="Fixture",
            url=root,
            source_type="web",
            config={"access_mode": "public_http", "language": "en"},
        )
        session.add(source)
        session.flush()
        ref = SourceRef.from_row(source)

    def parse_document(_self, response, _kind, _link_text, _now):
        published = (
            datetime(2019, 1, 15, tzinfo=UTC)
            if response.final_url == inside
            else datetime(2025, 1, 15, tzinfo=UTC)
        )
        return ParsedDocument(
            text="Historical outlook",
            title=response.final_url,
            published_at=published,
            published_at_confidence=PublishedAtConfidence.MEDIUM,
        )

    monkeypatch.setattr(WebCollector, "_parse", parse_document)
    client = SitemapClient()
    result = WebCollector(
        engine,
        ref,
        BlobStore(settings),
        client=client,
        backfill=True,
        published_at_range=(date(2019, 1, 1), date(2019, 1, 31)),
    ).run()
    assert result.status == "ok"
    assert {inside, outside} <= set(client.requested)
    with Session(engine) as session:
        docs = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
    assert [doc.url for doc in docs] == [inside]
    assert docs[0].published_at == datetime(2019, 1, 15, tzinfo=UTC)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM fetch_state WHERE source_id=:id"), {"id": ref.id})
        conn.execute(text("DELETE FROM documents WHERE source_id=:id"), {"id": ref.id})
        conn.execute(text("DELETE FROM sources WHERE id=:id"), {"id": ref.id})


def test_archive_schedule_requires_spare_quota_and_enqueues_lowest_priority(
    engine, clean_backfill_rows
):
    slug = f"backfill-fixture-{uuid.uuid4().hex[:8]}"
    with engine.begin() as conn:
        conn.execute(
            text("""
            INSERT INTO sources (slug, name, source_type, config)
            VALUES (:slug, 'Fixture', 'web',
                    '{"backfill":{"archive_url_template":"https://example.test/{date_from}/{date_to}"}}')
        """),
            {"slug": slug},
        )
    assert (
        schedule_archive(
            engine,
            slug,
            date(2019, 1, 1),
            date(2019, 2, 2),
            now=datetime(2026, 10, 30, 12, tzinfo=UTC),
            spare_quota=False,
        )
        == 0
    )
    assert (
        schedule_archive(
            engine,
            slug,
            date(2019, 1, 1),
            date(2019, 2, 2),
            now=datetime(2026, 10, 30, 12, tzinfo=UTC),
            spare_quota=True,
        )
        == 2
    )
    with engine.connect() as conn:
        jobs = conn.execute(
            text(
                "SELECT priority, run_after FROM jobs WHERE kind='backfill.archive' ORDER BY run_after"
            )
        ).all()
        ranges = conn.execute(
            text("SELECT date_from, date_to, state FROM backfill_ranges ORDER BY date_from")
        ).all()
    assert len(jobs) == 2
    assert all(row.priority == PRIORITY for row in jobs)
    assert all(
        row.run_after.astimezone(UTC) == datetime(2026, 10, 30, 23, 30, tzinfo=UTC) for row in jobs
    )
    assert [(r.date_from, r.date_to, r.state) for r in ranges] == [
        (date(2019, 1, 1), date(2019, 1, 31), "queued"),
        (date(2019, 2, 1), date(2019, 2, 2), "queued"),
    ]
    assert collect_progress(engine).ranges_total == 2
    health = collect_health(engine).to_dict()["backfill"]
    assert health["ranges_total"] == 2
    assert health["sources"][0]["source"] == slug


def test_source_configured_static_sitemap_schedule_can_run(
    engine, clean_backfill_rows, settings, monkeypatch
):
    slug = f"configured-sitemap-{uuid.uuid4().hex[:8]}"
    sitemap = "https://fixture.example.test/archive.xml"
    with engine.begin() as conn:
        conn.execute(
            text("""
            INSERT INTO sources (slug, name, source_type, config)
            VALUES (:slug, 'Fixture', 'web', :config)
            """),
            {
                "slug": slug,
                "config": '{"backfill":{"sitemap_url":"https://fixture.example.test/archive.xml"}}',
            },
        )
    assert (
        schedule_archive(
            engine,
            slug,
            date(2020, 1, 1),
            date(2020, 1, 31),
            now=datetime(2026, 10, 30, 2, tzinfo=UTC),
            spare_quota=True,
        )
        == 1
    )
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE jobs SET run_after=now() - interval '1 minute' WHERE kind='backfill.archive'"
            )
        )

    class Collector:
        def __init__(self, _engine, ref, _blobs, *, backfill, published_at_range, progress):
            assert callable(progress)
            assert ref.url == sitemap
            assert backfill is True
            assert published_at_range == (date(2020, 1, 1), date(2020, 1, 31))

        def run(self):
            return SimpleNamespace(
                status="ok",
                error=None,
                stats=SimpleNamespace(documents_seen=1, documents_new=1),
                summary=lambda: {"status": "ok"},
            )

    monkeypatch.setattr("mi.backfill.archive.WebCollector", Collector)
    assert (
        work_archive(
            engine,
            spare_quota=True,
            now=datetime(2026, 10, 30, 2, tzinfo=UTC),
            max_jobs=1,
            settings=settings,
        )
        == 1
    )


def test_progress_tracks_completed_ranges_and_projects_finish(engine, clean_backfill_rows):
    slug = f"progress-fixture-{uuid.uuid4().hex[:8]}"
    with engine.begin() as conn:
        source_id = conn.execute(
            text("""
            INSERT INTO sources (slug, name, source_type) VALUES (:slug, 'Fixture', 'web')
            RETURNING id
        """),
            {"slug": slug},
        ).scalar_one()
        conn.execute(
            text("""
            INSERT INTO backfill_ranges (source_id, date_from, date_to, state, documents_seen,
                                         documents_new, started_at, completed_at)
            VALUES (:source, '2019-01-01', '2019-01-31', 'done', 12, 10,
                    now() - interval '2 hours', now() - interval '1 hour'),
                   (:source, '2019-02-01', '2019-02-28', 'queued', 0, 0, NULL, NULL)
        """),
            {"source": source_id},
        )
    progress = collect_progress(engine)
    assert (
        progress.ranges_total,
        progress.ranges_done,
        progress.documents_seen,
        progress.documents_new,
    ) == (2, 1, 12, 10)
    assert progress.projected_finish_at is not None
    source_progress = collect_health(engine).to_dict()["backfill"]["sources"][0]
    assert source_progress["projected_finish_at"] is not None


@pytest.mark.parametrize("capture_articles", [False, True])
def test_sitemap_index_recurses_to_html_outlook(
    engine, clean_backfill_rows, settings, monkeypatch, capture_articles
):
    slug = f"nested-sitemap-{uuid.uuid4().hex[:8]}"
    root = "https://example.test/sitemap-index.xml"
    child = "https://example.test/child.xml"
    article = "https://example.test/outlook.html"
    pdf = "https://example.test/outlook.pdf"

    class SitemapClient:
        def __init__(self):
            self.requested = []

        def get(self, url, validators=None, *, discover=False):
            self.requested.append(url)
            bodies = {
                root: (
                    f"<sitemapindex><sitemap><loc>{child}</loc></sitemap></sitemapindex>"
                ).encode(),
                child: (f"<urlset><url><loc>{article}</loc></url></urlset>").encode(),
                article: f'<html><title>Outlook</title><a href="{pdf}">PDF</a></html>'.encode(),
                pdf: b"%PDF-outlook",
            }
            ctype = (
                "application/xml"
                if url in {root, child}
                else ("application/pdf" if url == pdf else "text/html")
            )
            return HttpResponse(url, url, 200, {"content-type": ctype}, bodies[url])

        def close(self):
            pass

    with Session(engine) as session, session.begin():
        source = Source(
            slug=slug,
            name="Fixture",
            url=root,
            source_type="web",
            config={
                "access_mode": "public_http",
                "extract": {"capture_articles": capture_articles},
            },
        )
        session.add(source)
        session.flush()
        ref = SourceRef.from_row(source)
    monkeypatch.setattr(
        WebCollector,
        "_parse",
        lambda _self, response, _kind, _link_text, _now: ParsedDocument(
            text="Outlook content",
            title="Outlook",
            published_at=datetime(2020, 1, 1, tzinfo=UTC),
            published_at_confidence=PublishedAtConfidence.MEDIUM,
        ),
    )
    client = SitemapClient()
    result = WebCollector(engine, ref, BlobStore(settings), client=client).run()
    assert result.status == "ok"
    assert {root, child, article} <= set(client.requested)
    with Session(engine) as session:
        docs = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
    assert docs
    assert (
        any(doc.url == article for doc in docs)
        if capture_articles
        else any(doc.url == pdf for doc in docs)
    )


def test_static_sitemap_is_refetched_for_each_monthly_range(
    engine, clean_backfill_rows, settings, monkeypatch
):
    slug = f"monthly-sitemap-{uuid.uuid4().hex[:8]}"
    root = "https://example.test/static.xml"
    january = "https://example.test/january.pdf"
    february = "https://example.test/february.pdf"

    class StaticSitemapClient:
        def __init__(self):
            self.requested = []

        def get(self, url, validators=None, *, discover=False):
            self.requested.append((url, bool(validators)))
            if validators:
                return HttpResponse(url, url, 304, {"etag": "v1"}, not_modified=True)
            if url == root:
                content = f"<urlset><url><loc>{january}</loc></url><url><loc>{february}</loc></url></urlset>".encode()
                ctype = "application/xml"
            else:
                content = b"%PDF-january" if url == january else b"%PDF-february"
                ctype = "application/pdf"
            return HttpResponse(url, url, 200, {"content-type": ctype, "etag": "v1"}, content)

        def close(self):
            pass

    with Session(engine) as session, session.begin():
        source = Source(
            slug=slug,
            name="Fixture",
            url=root,
            source_type="web",
            config={"access_mode": "public_http"},
        )
        session.add(source)
        session.flush()
        ref = SourceRef.from_row(source)

    def parse(_self, response, _kind, _link_text, _now):
        month = 1 if response.final_url == january else 2
        return ParsedDocument(
            text="Monthly outlook",
            title=f"Month {month}",
            published_at=datetime(2020, month, 15, tzinfo=UTC),
            published_at_confidence=PublishedAtConfidence.MEDIUM,
        )

    monkeypatch.setattr(WebCollector, "_parse", parse)
    client = StaticSitemapClient()
    for first, last in (
        (date(2020, 1, 1), date(2020, 1, 31)),
        (date(2020, 2, 1), date(2020, 2, 29)),
    ):
        result = WebCollector(
            engine,
            ref,
            BlobStore(settings),
            client=client,
            backfill=True,
            published_at_range=(first, last),
        ).run()
        assert result.status == "ok"

    assert (root, False) in client.requested
    assert client.requested.count((root, False)) == 2
    with Session(engine) as session:
        docs = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
    assert {doc.url for doc in docs} == {january, february}


@pytest.mark.parametrize("failure", ["parser", "undated"])
def test_archive_parser_and_unknown_date_failures_keep_raw_pdf(
    engine, clean_backfill_rows, settings, monkeypatch, failure
):
    slug = f"archive-failure-{failure}-{uuid.uuid4().hex[:8]}"
    pdf = "https://example.test/undated.pdf"
    with Session(engine) as session, session.begin():
        source = Source(
            slug=slug,
            name="Fixture",
            url=pdf,
            source_type="web",
            config={"access_mode": "public_http"},
        )
        session.add(source)
        session.flush()
        ref = SourceRef.from_row(source)

    class PdfClient:
        def get(self, url, validators=None, *, discover=False):
            return HttpResponse(url, url, 200, {"content-type": "application/pdf"}, b"%PDF-raw")

        def close(self):
            pass

    def parse(_self, _response, _kind, _link_text, _now):
        if failure == "parser":
            return ParsedDocument(text=None, parser="failed", error="malformed PDF")
        return ParsedDocument(text="No publication date", title="Undated")

    monkeypatch.setattr(WebCollector, "_parse", parse)
    result = WebCollector(
        engine,
        ref,
        BlobStore(settings),
        client=PdfClient(),
        backfill=True,
        published_at_range=(date(2020, 1, 1), date(2020, 1, 31)),
    ).run()
    assert result.status in {"partial", "error"} and result.stats.errors
    with Session(engine) as session:
        doc = session.scalar(select(Document).where(Document.source_id == ref.id))
    assert doc is not None
    assert BlobStore(settings).read(doc.blob_sha) == b"%PDF-raw"
