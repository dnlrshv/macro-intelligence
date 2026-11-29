"""Replay the PDF parser against stored source blobs without fetching documents."""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.parse import parse_pdf
from mi.collectors.revisions import replace_document_content
from mi.core.chunking import sync_document_chunks
from mi.core.doc_time import resolve_publisher_timezone
from mi.db.events import record_event
from mi.db.models import Document, Source


@dataclass
class ReparseReport:
    examined: int = 0
    changed: int = 0
    unchanged: int = 0
    unavailable: int = 0
    layout_skipped: int = 0
    layout_timeout: int = 0
    before_chars: int = 0
    after_chars: int = 0
    before_lines: int = 0
    after_lines: int = 0


def reparse_pdfs(
    session: Session,
    blobs: BlobStore,
    *,
    source: str,
    apply: bool,
    limit: int | None,
) -> dict[str, int]:
    ref = session.scalar(select(Source).where(Source.slug == source))
    if ref is None:
        raise ValueError(f"unknown source {source!r}")
    timezone = resolve_publisher_timezone(ref.slug, ref.config)
    statement = (
        select(Document)
        .where(Document.source_id == ref.id, Document.doc_type == "pdf")
        .order_by(Document.id)
        .limit(limit)
        .execution_options(yield_per=50)
    )
    if apply:
        statement = statement.with_for_update()
    report = ReparseReport()
    for doc in session.scalars(statement):
        report.examined += 1
        before = doc.clean_text or ""
        report.before_chars += len(before)
        report.before_lines += len(before.splitlines())
        after = before
        try:
            raw = blobs.read(doc.blob_sha) if doc.blob_sha else b""
        except FileNotFoundError:
            raw = b""
        now = datetime.now(UTC)
        parsed = (
            parse_pdf(raw, now=now, fallback_title=doc.title, default_tz=timezone) if raw else None
        )
        if parsed is not None:
            report.layout_skipped += parsed.layout_skipped
        if parsed is not None and parsed.layout_timeout:
            report.layout_timeout += 1
        elif parsed is None or not parsed.text:
            report.unavailable += 1
        elif parsed.text == before:
            report.unchanged += 1
        else:
            report.changed += 1
            after = parsed.text
            if apply:
                revisions = replace_document_content(
                    doc, text=after, blob_sha=doc.blob_sha, now=now
                )
                # The archived document retains its original availability.
                metadata = {**doc.meta, "parser": parsed.parser, "revisions": revisions}
                metadata.pop("layout_skipped", None)
                if parsed.layout_skipped:
                    metadata["layout_skipped"] = parsed.layout_skipped
                doc.meta = metadata
                session.flush()
                sync_document_chunks(session, doc.id, after)
                record_event(
                    session,
                    "document.pdf_reparsed",
                    entity_type="document",
                    entity_id=doc.id,
                    actor="mi collect reparse-pdfs",
                    payload={
                        "content_version": doc.content_version,
                        "before_chars": len(before),
                        "after_chars": len(after),
                    },
                )
        report.after_chars += len(after)
        report.after_lines += len(after.splitlines())
    return asdict(report)
