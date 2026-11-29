"""Content versioning shared by web refetch and offline PDF re-parse."""

from datetime import datetime

from mi.core.doc_time import append_revision, build_revision_entry
from mi.core.ids import sha256_text
from mi.db.models import Document


def replace_document_content(
    doc: Document, *, text: str | None, blob_sha: str | None, now: datetime
) -> list[dict]:
    previous_version = int(doc.content_version or 1)
    revisions = append_revision(
        doc.meta.get("revisions"),
        build_revision_entry(
            version=previous_version,
            blob_sha=doc.blob_sha,
            text_sha256=doc.text_sha256,
            superseded_at=now,
            published_at=doc.published_at,
            edited_at=doc.edited_at,
            ingested_at=doc.ingested_at,
        ),
    )
    doc.blob_sha = blob_sha
    doc.content_version = previous_version + 1
    doc.text_sha256 = sha256_text(text) if text else None
    doc.clean_text = text
    return revisions
