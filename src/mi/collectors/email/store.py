"""Persistence for the email collector: blobs, sources, documents and per-folder cursors.

* Blobs are content-addressed files ``<data root>/blobs/sha256/<aa>/<sha256><ext>`` written
  atomically (never rewritten) plus a ``blobs`` row.
* Per-folder IMAP state is an append-only ``events`` trail (kind ``collector.email.cursor``,
  entity ``imap_folder`` / ``<account>:<folder>``); the cursor is the highest UID recorded for
  the folder's current UIDVALIDITY, so it never moves backwards and is written in the same
  transaction as the message's documents.
* Documents are idempotent by Message-ID plus content hash (clean-text sha256 for the body,
  blob sha256 for attachments), checked under a transaction-scoped advisory lock.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import BigInteger, Connection, Engine, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from mi.collectors.email.allowlist import SenderRule
from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster, document_event_time
from mi.core.guard import DataRootError
from mi.core.ids import sha256_bytes, uuid7
from mi.db.events import record_event
from mi.db.models import Blob, Document, Event, Institution, PublishedAtConfidence, Source

DOC_TYPE = "newsletter"
CURSOR_EVENT = "collector.email.cursor"
CURSOR_ENTITY = "imap_folder"


def blob_relpath(sha256: str, ext: str) -> str:
    return f"blobs/sha256/{sha256[:2]}/{sha256}{ext}"


def write_blob_file(root: Path, relpath: str, data: bytes) -> bool:
    """Write ``data`` at ``root/relpath`` atomically; False if the file is already there."""
    target = (root / relpath).resolve()
    if not target.is_relative_to(root):
        raise DataRootError(f"{str(target)!r} escapes the data root {str(root)!r}")
    if (root / relpath).is_symlink():
        raise DataRootError(f"blob path {str(root / relpath)!r} is a symlink")
    if target.is_file():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-", suffix=target.suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return True


@dataclass(frozen=True)
class StoredBlob:
    sha256: str
    uri: str
    size_bytes: int
    written: bool


def store_blob(conn: Connection, root: Path, data: bytes, *, ext: str, mime: str) -> StoredBlob:
    """File + ``blobs`` row for ``data``; reuses an existing row's location."""
    sha = sha256_bytes(data)
    existing = conn.execute(select(Blob.uri).where(Blob.sha256 == sha)).scalar_one_or_none()
    uri = existing or blob_relpath(sha, ext)
    written = write_blob_file(root, uri, data)
    if existing is None:
        conn.execute(
            pg_insert(Blob)
            .values(sha256=sha, uri=uri, size_bytes=len(data), mime=mime)
            .on_conflict_do_nothing(index_elements=[Blob.sha256])
        )
    return StoredBlob(sha256=sha, uri=uri, size_bytes=len(data), written=written)


@dataclass
class SourceResolver:
    """Map allowlist rules to ``sources`` rows (creating email sources on first use).

    A source created inside a transaction only enters the cache once that transaction commits
    (use :meth:`begin`); after a rollback the row is gone, so its id must not be reused.
    """

    _cache: dict[str, uuid.UUID] = field(default_factory=dict)  # committed rows only
    _pending: dict[str, uuid.UUID] = field(default_factory=dict)  # created, not yet committed

    @contextmanager
    def begin(self, engine: Engine) -> Iterator[Connection]:
        """``engine.begin()`` that keeps sources created in it only if it commits."""
        try:
            with engine.begin() as conn:
                yield conn
        except BaseException:
            self._pending.clear()
            raise
        self._cache.update(self._pending)
        self._pending.clear()

    def institution_id(self, conn: Connection, ref: str | None) -> uuid.UUID | None:
        if not ref:
            return None
        by_slug = conn.execute(select(Institution.id).where(Institution.slug == ref)).first()
        if by_slug:
            return by_slug[0]
        by_name = conn.execute(
            select(Institution.id)
            .where(func.lower(Institution.name) == ref.lower())
            .order_by(Institution.id)
            .limit(1)
        ).first()
        return by_name[0] if by_name else None

    def source_id(self, conn: Connection, rule: SenderRule) -> uuid.UUID:
        known = self._cache.get(rule.source) or self._pending.get(rule.source)
        if known is not None:
            return known
        found = conn.execute(select(Source.id).where(Source.slug == rule.source)).first()
        if found is not None:
            self._cache[rule.source] = found[0]
            return found[0]
        conn.execute(
            pg_insert(Source)
            .values(
                id=uuid7(),
                slug=rule.source,
                name=rule.source_name or rule.source,
                source_type="email",
                license_class=rule.license_class,
                institution_id=self.institution_id(conn, rule.institution),
                config={"created_by": "collector.email", "sender": rule.pattern},
            )
            .on_conflict_do_nothing(index_elements=[Source.slug])
        )
        created = conn.execute(select(Source.id).where(Source.slug == rule.source)).scalar_one()
        self._pending[rule.source] = created
        return created


def lock_key(conn: Connection, key: str) -> None:
    """Serialize concurrent writers of the same dedupe key until the transaction ends."""
    conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": key})


def find_document(
    conn: Connection,
    *,
    message_id: str | None,
    role: str,
    text_sha256: str | None = None,
    blob_sha: str | None = None,
) -> uuid.UUID | None:
    """An existing collector document with this Message-ID and content hash."""
    query = select(Document.id).where(
        Document.doc_type == DOC_TYPE,
        Document.meta["collector"].astext == "email",
        Document.meta["content_role"].astext == role,
        Document.meta["message_id"].astext.is_not_distinct_from(message_id),
    )
    if text_sha256 is not None:
        query = query.where(Document.text_sha256 == text_sha256)
    if blob_sha is not None:
        query = query.where(Document.blob_sha == blob_sha)
    row = conn.execute(query.order_by(Document.id).limit(1)).first()
    return row[0] if row else None


def insert_document(
    conn: Connection,
    *,
    source_id: uuid.UUID,
    blob_sha: str,
    title: str | None,
    authors: list[str],
    published_at: datetime | None,
    published_at_confidence: PublishedAtConfidence,
    published_at_tz: str | None = None,
    seen_at: datetime,
    ingested_at: datetime | None = None,
    clean_text: str | None,
    text_sha256: str | None,
    meta: dict[str, Any],
) -> uuid.UUID:
    doc_id = uuid7()
    ingested = ingested_at or seen_at
    evt_time = document_event_time(
        published_at=published_at,
        first_seen_at=seen_at,
        ingested_at=ingested,
    )
    cluster_id = assign_story_cluster(
        conn,
        title=title,
        clean_text=clean_text,
        event_time=evt_time,
        blob_sha=blob_sha,
    )
    conn.execute(
        pg_insert(Document).values(
            id=doc_id,
            source_id=source_id,
            blob_sha=blob_sha,
            url=None,
            title=title,
            authors=authors,
            doc_type=DOC_TYPE,
            published_at=published_at,
            published_at_confidence=published_at_confidence,
            published_at_tz=published_at_tz,
            first_seen_at=seen_at,
            ingested_at=ingested,
            available_at=seen_at,
            content_version=1,
            story_cluster_id=cluster_id,
            text_sha256=text_sha256,
            clean_text=clean_text,
            meta=meta,
        )
    )
    sync_document_chunks(conn, doc_id, clean_text)
    return doc_id


def cursor_entity(account: str, folder: str) -> str:
    return f"{account}:{folder}"


def read_cursor(conn: Connection, account: str, folder: str, uidvalidity: int) -> int:
    """Highest UID already handled in ``folder`` for this UIDVALIDITY (0 if none)."""
    last = conn.execute(
        select(func.max(Event.payload["last_uid"].astext.cast(BigInteger))).where(
            Event.kind == CURSOR_EVENT,
            Event.entity_type == CURSOR_ENTITY,
            Event.entity_id == cursor_entity(account, folder),
            Event.payload["uidvalidity"].astext == str(uidvalidity),
        )
    ).scalar_one_or_none()
    return int(last or 0)


def advance_cursor(
    conn: Connection, account: str, folder: str, uidvalidity: int, uid: int, run_id: uuid.UUID
) -> None:
    record_event(
        conn,
        CURSOR_EVENT,
        entity_type=CURSOR_ENTITY,
        entity_id=cursor_entity(account, folder),
        actor="collector.email",
        payload={"uidvalidity": str(uidvalidity), "last_uid": uid, "run_id": str(run_id)},
    )
