import uuid
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.backfill.anchors import Anchor, _slug, import_anchors
from mi.collectors.blobs import BlobStore
from mi.collectors.http import HttpResponse
from mi.collectors.sources import SourceRef
from mi.collectors.web import WebCollector
from mi.db.models import Document, LicenseClass, Source
from mi.extraction.contracts import ForecastPayload, validate_forecast
from mi.extraction.pipeline import _document


def make_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for n, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{n} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    )
    return bytes(output)


class PdfClient:
    def get(self, url, validators=None, *, discover=False):
        if validators:
            return HttpResponse(url, url, 304, {"etag": "v1"}, not_modified=True)
        return HttpResponse(
            url,
            url,
            200,
            {"content-type": "application/pdf", "etag": "v1"},
            make_pdf("Rates will fall"),
        )

    def close(self):
        pass


class LandingPagePdfClient:
    def get(self, url, validators=None, *, discover=False):
        if validators:
            return HttpResponse(url, url, 304, {"etag": "v1"}, not_modified=True)
        if url.endswith("/landing"):
            content = b'<a href="/files/linked-outlook.pdf">Annual outlook</a>'
            return HttpResponse(
                url,
                url,
                200,
                {"content-type": "text/html; charset=utf-8"},
                content,
            )
        return HttpResponse(
            url,
            url,
            200,
            {"content-type": "application/pdf"},
            make_pdf("Rates will fall"),
        )

    def close(self):
        pass


@pytest.mark.db
def test_anchor_import_persists_backfill_publisher_author_date_and_type(engine, settings):
    token = uuid.uuid4().hex[:8]
    anchor = Anchor(
        id=f"fixture-{token}-2020-year-ahead",
        publisher="Fixture House",
        authors=("Analyst A",),
        published_at=date(2020, 12, 1),
        doc_type="outlook",
        horizon="year-ahead",
        url=f"https://research.example.test/{token}/outlook.pdf",
        tier=1,
        my_pick=False,
    )
    result = import_anchors(
        engine, settings=settings, anchors=(anchor,), client_factory=lambda _ref: PdfClient()
    )
    assert len(result) == 1 and result[0].status == "ok"
    with Session(engine) as session:
        doc = session.scalar(select(Document).where(Document.url == anchor.url))
    assert doc is not None
    assert doc.backfill is True
    assert doc.published_at == datetime(2020, 12, 1, tzinfo=UTC)
    assert doc.published_at_confidence.value == "medium"
    assert doc.doc_type == "outlook" and doc.authors == ["Analyst A"]
    assert doc.meta["backfill"] is True and doc.meta["anchor_id"] == anchor.id


@pytest.mark.db
def test_linked_anchor_pdf_receives_anchor_metadata(engine, settings):
    token = uuid.uuid4().hex[:8]
    anchor = Anchor(
        id=f"linked-{token}-2020-year-ahead",
        publisher="Fixture House",
        authors=("Analyst A",),
        published_at=date(2020, 12, 15),
        doc_type="outlook",
        horizon="year-ahead",
        url=f"https://research.example.test/{token}/landing",
        tier=1,
        my_pick=False,
    )
    result = import_anchors(
        engine,
        settings=settings,
        anchors=(anchor,),
        client_factory=lambda _ref: LandingPagePdfClient(),
    )
    assert result[0].status == "ok"
    with Session(engine) as session:
        doc = session.scalar(
            select(Document).where(Document.url.endswith("/files/linked-outlook.pdf"))
        )
    assert doc is not None
    assert doc.doc_type == "outlook"
    assert doc.authors == ["Analyst A"]
    assert doc.published_at == datetime(2020, 12, 15, tzinfo=UTC)
    assert doc.meta["anchor_id"] == anchor.id and doc.meta["backfill"] is True
    with Session(engine) as session:
        extracted = _document(session, doc.id)
    assert extracted.meta["backfill"] is True
    forecast = ForecastPayload.model_validate(
        {
            "forecaster": {"person": "Analyst A", "institution": "Fixture House"},
            "sighting_tier": "primary_author_doc",
            "target_text": "rates",
            "forecast_type": "direction",
            "direction": -1,
            "made_at": "2020-12-15T00:00:00Z",
            "horizon_end": "2021-12-31T00:00:00Z",
            "horizon_explicit": False,
            "quote": "Rates will fall",
            "char_start": 0,
            "char_end": 15,
            "retrospective": False,
        }
    )
    with pytest.raises(ValueError, match="backfill"):
        validate_forecast(
            forecast,
            "Rates will fall",
            datetime.fromisoformat(extracted.meta["published_at"]),
            extracted.meta["backfill"],
        )


@pytest.mark.db
def test_web_backfill_flag_is_set_when_existing_capture_is_not_modified(engine, settings):
    token = uuid.uuid4().hex[:8]
    url = f"https://research.example.test/{token}/outlook.pdf"
    with Session(engine) as session, session.begin():
        from mi.db.models import LicenseClass, Source

        source = Source(
            slug=f"fixture-{token}",
            name="Fixture House",
            url=url,
            source_type="web",
            license_class=LicenseClass.PUBLIC,
            region_tags=[],
            asset_tags=[],
            type_tags=[],
            config={"access_mode": "public_http", "request_delay_seconds": 0},
        )
        session.add(source)
        session.flush()
        ref = SourceRef.from_row(source)
    initial = WebCollector(engine, ref, BlobStore(settings), client=PdfClient()).run()
    assert initial.status == "ok"
    result = WebCollector(engine, ref, BlobStore(settings), client=PdfClient(), backfill=True).run()
    assert result.status == "ok" and result.stats.documents_unchanged == 1
    with Session(engine) as session:
        doc = session.scalar(select(Document).where(Document.url == url))
    assert doc is not None and doc.backfill is True and doc.meta["backfill"] is True


@pytest.mark.db
def test_anchor_metadata_is_applied_when_existing_capture_returns_304(engine, settings):
    token = uuid.uuid4().hex[:8]
    anchor = Anchor(
        id="goldman-sachs-2020-year-ahead",
        publisher="Goldman Sachs",
        authors=("Research Team",),
        published_at=date(2019, 12, 12),
        doc_type="outlook",
        horizon="year-ahead",
        url=f"https://research.example.test/{token}/outlook.pdf",
        tier=2,
        my_pick=False,
    )
    source_id = uuid.uuid5(uuid.NAMESPACE_URL, "mi-anchor:goldman-sachs")
    with Session(engine) as session, session.begin():
        source = Source(
            id=source_id,
            slug="goldman-sachs",
            name="Goldman Sachs",
            url=anchor.url,
            license_class=LicenseClass.PUBLIC,
            source_type="web",
            config={"access_mode": "public_http"},
        )
        session.add(source)
        session.flush()
        ref = SourceRef.from_row(source)
    assert WebCollector(engine, ref, BlobStore(settings), client=PdfClient()).run().status == "ok"

    [result] = import_anchors(
        engine, settings=settings, anchors=(anchor,), client_factory=lambda _ref: PdfClient()
    )
    assert result.status == "ok" and result.stats.not_modified == 1
    with Session(engine) as session:
        doc = session.scalar(select(Document).where(Document.url == anchor.url))
    assert doc is not None
    assert doc.meta["anchor_id"] == anchor.id
    assert doc.meta["publisher"] == "Goldman Sachs"
    assert doc.authors == ["Research Team"]
    assert doc.published_at == datetime(2019, 12, 12, tzinfo=UTC)
    assert doc.doc_type == "outlook" and doc.backfill is True


@pytest.mark.db
def test_anchor_slug_keeps_multiword_publishers_for_yearly_and_quarterly_ids(engine, settings):
    token = uuid.uuid4().hex[:8]
    annual = Anchor(
        f"goldman-sachs-{token}-2020-year-ahead",
        "Goldman Sachs",
        ("Team",),
        date(2019, 12, 1),
        "outlook",
        "year-ahead",
        f"https://example.test/{token}/annual.pdf",
        2,
        False,
    )
    quarterly = Anchor(
        f"goldman-sachs-{token}-2020-q1",
        "Goldman Sachs",
        ("Team",),
        date(2019, 12, 1),
        "outlook",
        "Q1",
        f"https://example.test/{token}/q1.pdf",
        2,
        False,
    )
    expected_slug = f"goldman-sachs-{token}"
    assert _slug(annual) == _slug(quarterly) == expected_slug
    results = import_anchors(
        engine,
        settings=settings,
        anchors=(annual, quarterly),
        client_factory=lambda _ref: PdfClient(),
    )
    assert len(results) == 2 and all(result.status == "ok" for result in results)
    with Session(engine) as session:
        sources = list(session.scalars(select(Source).where(Source.slug == expected_slug)))
    assert len(sources) == 1 and sources[0].name == "Goldman Sachs"
