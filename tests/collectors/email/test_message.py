"""Message-level helpers: PDF attachment selection and publication dates."""

from __future__ import annotations

from datetime import UTC, datetime
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser

from mi.collectors.email.collector import _published_at, pdf_attachments
from mi.db.models import PublishedAtConfidence
from tests.collectors.email.conftest import eml

PDF = b"%PDF-1.4\n%%EOF\n"
SEEN = datetime(2026, 10, 28, 12, 0, tzinfo=UTC)


def _msg(**headers: str) -> EmailMessage:
    msg = EmailMessage()
    for name, value in headers.items():
        msg[name.replace("_", "-")] = value
    msg.set_content("body")
    return msg


def test_recorded_newsletter_yields_its_pdf_and_rejects_csv() -> None:
    msg = BytesParser(policy=policy.default).parsebytes(eml("db_research_html_pdf.eml"))
    found = list(pdf_attachments(msg))  # type: ignore[arg-type]
    assert [name for name, _ in found] == ["EMR_2026-10-27.pdf", "data.csv"]
    assert found[0][1] is not None and found[0][1].startswith(b"%PDF-1.4")
    assert found[1][1] is None


def test_pdf_detection_by_type_extension_and_magic() -> None:
    msg = _msg()
    msg.add_attachment(PDF, maintype="application", subtype="octet-stream", filename="Note.PDF")
    msg.add_attachment(PDF, maintype="application", subtype="octet-stream", filename="note.bin")
    msg.add_attachment(b"<html>", maintype="application", subtype="pdf", filename="fake.pdf")
    msg.add_attachment(PDF, maintype="application", subtype="pdf")  # no filename
    found = list(pdf_attachments(msg))
    assert [(n, p is not None) for n, p in found] == [
        ("Note.PDF", True),
        ("note.bin", False),
        ("fake.pdf", False),  # not a PDF despite the label
        ("attachment", True),
    ]


def test_inline_body_parts_are_not_attachments() -> None:
    assert list(pdf_attachments(_msg())) == []


def test_published_at_from_date_header() -> None:
    value, conf = _published_at(_msg(Date="Tue, 27 Oct 2026 07:30:00 +0100"), SEEN)
    assert value == datetime(2026, 10, 27, 6, 30, tzinfo=UTC)
    assert conf is PublishedAtConfidence.HIGH


def test_published_at_without_zone_is_medium_confidence() -> None:
    value, conf = _published_at(_msg(Date="Mon, 26 Oct 2026 18:00:00 -0000"), SEEN)
    assert value == datetime(2026, 10, 26, 18, 0, tzinfo=UTC)
    assert conf is PublishedAtConfidence.MEDIUM


def test_published_at_out_of_bounds_or_garbage_is_unknown() -> None:
    for date in ("Fri, 31 Dec 2027 10:00:00 +0000", "Mon, 1 Jan 1800 00:00:00 +0000", "soon"):
        assert _published_at(_msg(Date=date), SEEN) == (None, PublishedAtConfidence.UNKNOWN)
    assert _published_at(_msg(), SEEN) == (None, PublishedAtConfidence.UNKNOWN)
    # within the two-day timezone slack
    assert _published_at(_msg(Date="Thu, 29 Oct 2026 10:00:00 +0000"), SEEN)[0] is not None
