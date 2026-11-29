"""Collect newsletters from the dedicated IMAP inbox into blobs + ``documents``.

Per folder: EXAMINE it (read-only), read the cursor for its UIDVALIDITY, ``UID SEARCH`` the
UIDs above it, and for each UID fetch its ``RFC822.SIZE``, then (if within
``MI_IMAP_MAX_MESSAGE_BYTES``) its ``BODY.PEEK[]`` and, in one transaction, store

* the raw ``.eml`` as a blob and a ``doc_type=newsletter`` document whose ``clean_text`` is
  the HTML/plain body reduced to text, attributed per the sender allowlist;
* every PDF attachment as a blob and its own ``doc_type=newsletter`` document (parsed later);
* the folder cursor advanced to the UID.

Mail from senders not on the allowlist is skipped (the cursor still moves past it). When a UID
fails, the cursor stays below it so the next run retries it; later UIDs are still collected
and the retry is a no-op for them (documents are idempotent). A message over the size limit
fails its UID the same way, unread, until the limit is raised. Nothing is deleted or flagged.
Message content is untrusted data: it is stored, never interpreted, and kept out of logs, results
and events, so failures are reported by :func:`error_detail` instead of their exception text.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Engine
from sqlalchemy.exc import StatementError

from mi.collectors.email.allowlist import SenderAllowlist
from mi.collectors.email.imap import ImapConnectionLost, ImapError, ImapFactory, ReadOnlyMailbox
from mi.collectors.email.settings import ImapSettings
from mi.collectors.email.store import (
    SourceResolver,
    advance_cursor,
    find_document,
    insert_document,
    lock_key,
    read_cursor,
    store_blob,
)
from mi.collectors.email.text import message_text
from mi.collectors.redact import driver_diagnostics as _driver_diagnostics
from mi.collectors.redact import traceback_frames as _frames
from mi.core.doc_time import provenance_from_aware_datetime
from mi.core.guard import DataRootError, check_data_root
from mi.core.ids import sha256_text, uuid7
from mi.core.settings import Settings
from mi.db.events import record_event
from mi.db.models import PublishedAtConfidence
from mi.ops.window import heavy

log = logging.getLogger(__name__)

RUN_EVENT = "collector.email.run"
MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024
PDF_MIME = "application/pdf"
_PDF_ALIASES = frozenset({"application/x-pdf", "application/octet-stream", "binary/octet-stream"})
_EARLIEST = datetime(1900, 1, 1, tzinfo=UTC)
_FUTURE_SLACK = timedelta(days=2)  # matches the documents.published_at bounds check


@dataclass
class FolderResult:
    folder: str
    uidvalidity: int | None = None
    start_uid: int | None = None
    messages: int = 0
    skipped_sender: int = 0
    missing: int = 0
    documents_created: int = 0
    documents_existing: int = 0
    attachments_stored: int = 0
    attachments_rejected: int = 0
    blobs_written: int = 0
    last_uid: int | None = None
    errors: list[str] = field(default_factory=list)


@dataclass
class CollectResult:
    run_id: uuid.UUID
    account: str
    folders: list[FolderResult] = field(default_factory=list)
    run_errors: list[str] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return self.run_errors + [f"{f.folder}: {e}" for f in self.folders for e in f.errors]

    def total(self, name: str) -> int:
        return sum(getattr(f, name) for f in self.folders)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": str(self.run_id),
            "account": self.account,
            "folders": [asdict(f) for f in self.folders],
            "errors": self.errors,
        }

    def summary_lines(self) -> list[str]:
        lines = [
            f"{f.folder}: {f.messages} messages, {f.documents_created} new documents, "
            f"{f.documents_existing} already stored, {f.skipped_sender} skipped senders, "
            f"{f.attachments_stored} PDFs, cursor uid {f.last_uid}"
            for f in self.folders
        ]
        return lines + [f"error: {e}" for e in self.errors]


@dataclass(frozen=True)
class _Context:
    engine: Engine
    root: Path
    allowlist: SenderAllowlist
    account: str
    run_id: uuid.UUID
    sources: SourceResolver
    now: Callable[[], datetime]


@heavy
def collect_email(
    engine: Engine,
    imap: ImapSettings,
    allowlist: SenderAllowlist,
    *,
    settings: Settings | None = None,
    folders: tuple[str, ...] | None = None,
    limit: int | None = None,
    rescan: bool = False,
    imap_factory: ImapFactory | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> CollectResult:
    """One collection run over ``folders`` (default: the configured folders)."""
    root = check_data_root(settings)  # refuse before touching the mailbox
    ctx = _Context(
        engine=engine,
        root=root,
        allowlist=allowlist,
        account=imap.account_key,
        run_id=uuid7(),
        sources=SourceResolver(),
        now=now,
    )
    result = CollectResult(run_id=ctx.run_id, account=ctx.account)
    mailbox = ReadOnlyMailbox.open(imap, imap_factory)
    try:
        for folder in folders or imap.folders:
            folder_result = FolderResult(folder=folder)
            result.folders.append(folder_result)
            try:
                _collect_folder(ctx, mailbox, folder_result, limit=limit, rescan=rescan)
            except ImapConnectionLost as exc:
                result.run_errors.append(error_detail(exc))
                break
            except Exception as exc:
                detail = error_detail(exc)
                log.error(
                    "email collection of folder %r failed: %s\n%s", folder, detail, _frames(exc)
                )
                folder_result.errors.append(detail)
    finally:
        mailbox.logout()
    summary = result.to_dict()
    record_event(
        engine,
        RUN_EVENT,
        entity_type="imap_account",
        entity_id=ctx.account,
        actor="collector.email",
        payload={**summary, "ok": not summary["errors"]},
    )
    return result


def _collect_folder(
    ctx: _Context,
    mailbox: ReadOnlyMailbox,
    out: FolderResult,
    *,
    limit: int | None,
    rescan: bool,
) -> None:
    out.uidvalidity = mailbox.examine(out.folder)
    with ctx.engine.connect() as conn:
        cursor = read_cursor(conn, ctx.account, out.folder, out.uidvalidity)
    if cursor == 0:
        log.info(
            "folder %r (UIDVALIDITY %s): no cursor, reading from UID 1", out.folder, out.uidvalidity
        )
    out.last_uid = cursor
    out.start_uid = 1 if rescan else cursor + 1
    uids = mailbox.uids_from(out.start_uid)
    frontier_open = True
    for uid in uids[:limit] if limit else uids:
        out.messages += 1
        try:
            raw = mailbox.fetch(uid)
            with ctx.sources.begin(ctx.engine) as conn:
                if raw is None:
                    out.missing += 1  # expunged by someone else since the search
                else:
                    _store_message(ctx, conn, out, uid, raw)
                if frontier_open and uid > cursor:
                    advance_cursor(conn, ctx.account, out.folder, out.uidvalidity, uid, ctx.run_id)
                    out.last_uid = uid
        except ImapConnectionLost:
            raise
        except Exception as exc:
            # Keep the cursor below this UID so the next run retries it.
            frontier_open = False
            detail = error_detail(exc)
            log.error("email uid %s in %r failed: %s\n%s", uid, out.folder, detail, _frames(exc))
            out.errors.append(f"uid {uid}: {detail}")


def error_detail(exc: BaseException) -> str:
    """Describe ``exc`` for logs, results and events without its text.

    Exception text can quote the message: SQLAlchemy lists the statement's bound parameters
    (``clean_text``, the subject, the Message-ID) and Postgres repeats the failing row or the
    rejected value. So a database error is reduced to the driver's error class, its SQLSTATE and
    the schema objects involved, an OS error to its errno and anything else to its type. Only
    the collector's own IMAP and data-root errors keep their text, built from protocol replies
    and paths.
    """
    name = type(exc).__name__
    if isinstance(exc, ImapError | DataRootError):
        return f"{name}: {exc}"
    if isinstance(exc, StatementError):  # includes every DBAPIError
        return f"{name} ({', '.join(_driver_diagnostics(exc.orig))})" if exc.orig else name
    if isinstance(exc, OSError) and exc.errno is not None:
        return f"{name}: [Errno {exc.errno}] {os.strerror(exc.errno)}"
    return name


def _published_at_with_tz(
    message: EmailMessage, seen_at: datetime
) -> tuple[datetime | None, PublishedAtConfidence, str | None]:
    raw = message.get("Date")
    if raw is None:
        return None, PublishedAtConfidence.UNKNOWN, None
    try:
        value = parsedate_to_datetime(str(raw))
    except (TypeError, ValueError, IndexError):
        return None, PublishedAtConfidence.UNKNOWN, None
    confidence = PublishedAtConfidence.HIGH
    if value.tzinfo is None:  # "-0000": UTC with no zone information
        value = value.replace(tzinfo=UTC)
        confidence = PublishedAtConfidence.MEDIUM
        tz_prov = "naive_utc"
    else:
        tz_prov = provenance_from_aware_datetime(value)
        value = value.astimezone(UTC)
    if not _EARLIEST <= value <= seen_at + _FUTURE_SLACK:
        return None, PublishedAtConfidence.UNKNOWN, None
    return value, confidence, tz_prov


def _published_at(
    message: EmailMessage, seen_at: datetime
) -> tuple[datetime | None, PublishedAtConfidence]:
    value, confidence, _tz = _published_at_with_tz(message, seen_at)
    return value, confidence


def _header(message: EmailMessage, name: str) -> str | None:
    try:
        value = message.get(name)
    except Exception:  # malformed header the parser could not model
        return None
    if value is None:
        return None
    cleaned = " ".join(str(value).split())
    return cleaned or None


def pdf_attachments(message: EmailMessage) -> Iterator[tuple[str, bytes | None]]:
    """(filename, payload) for each attachment; payload None when it is not an acceptable PDF."""
    for part in message.walk():
        if part.is_multipart():
            continue
        filename = part.get_filename()
        if not filename and part.get_content_disposition() != "attachment":
            continue
        name = " ".join((filename or "attachment").split())
        ctype = part.get_content_type()
        if ctype != PDF_MIME and not (ctype in _PDF_ALIASES and name.lower().endswith(".pdf")):
            yield name, None
            continue
        payload = part.get_payload(decode=True)
        if (
            not isinstance(payload, bytes)
            or not payload.startswith(b"%PDF-")
            or len(payload) > MAX_ATTACHMENT_BYTES
        ):
            yield name, None
            continue
        yield name, payload


def _store_message(ctx: _Context, conn: Any, out: FolderResult, uid: int, raw: bytes) -> None:
    message = BytesParser(policy=policy.default).parsebytes(raw)
    sender_header = _header(message, "From") or ""
    rule = ctx.allowlist.match(sender_header)
    if rule is None:
        out.skipped_sender += 1
        log.info("uid %s in %r: sender not on the allowlist, skipped", uid, out.folder)
        return
    seen_at = ctx.now()
    message_id = _header(message, "Message-ID")
    body_text, body_format = message_text(message)
    text_sha = sha256_text(body_text)
    published_at, confidence, published_tz = _published_at_with_tz(message, seen_at)
    source_id = ctx.sources.source_id(conn, rule)
    institution_id = ctx.sources.institution_id(conn, rule.institution)
    common = {
        "collector": "email",
        "untrusted_content": True,
        "message_id": message_id,
        "sender": parseaddr(sender_header)[1].strip().lower(),
        "sender_rule": rule.pattern,
        "institution": rule.institution,
        "institution_id": str(institution_id) if institution_id else None,
        "imap": {
            "account": ctx.account,
            "folder": out.folder,
            "uid": uid,
            "uidvalidity": out.uidvalidity,
        },
        "run_id": str(ctx.run_id),
    }
    eml = store_blob(conn, ctx.root, raw, ext=".eml", mime="message/rfc822")
    out.blobs_written += eml.written

    attachments: list[tuple[str, Any]] = []
    for filename, payload in pdf_attachments(message):
        if payload is None:
            out.attachments_rejected += 1
            log.info("uid %s in %r: attachment is not an acceptable PDF, skipped", uid, out.folder)
            continue
        pdf = store_blob(conn, ctx.root, payload, ext=".pdf", mime=PDF_MIME)
        out.blobs_written += pdf.written
        out.attachments_stored += 1
        attachments.append((filename, pdf))

    lock_key(conn, f"mi.email:{message_id}:{text_sha}")
    body_id = find_document(conn, message_id=message_id, role="body", text_sha256=text_sha)
    if body_id is None:
        body_id = insert_document(
            conn,
            source_id=source_id,
            blob_sha=eml.sha256,
            title=_header(message, "Subject"),
            authors=list(rule.authors),
            published_at=published_at,
            published_at_confidence=confidence,
            published_at_tz=published_tz,
            seen_at=seen_at,
            ingested_at=seen_at,
            clean_text=body_text,
            text_sha256=text_sha,
            meta={
                **common,
                "content_role": "body",
                "body_format": body_format,
                "attachments": [
                    {"filename": name, "sha256": pdf.sha256, "size_bytes": pdf.size_bytes}
                    for name, pdf in attachments
                ],
            },
        )
        out.documents_created += 1
    else:
        out.documents_existing += 1

    for filename, pdf in attachments:
        lock_key(conn, f"mi.email:{message_id}:{pdf.sha256}")
        if find_document(conn, message_id=message_id, role="attachment", blob_sha=pdf.sha256):
            out.documents_existing += 1
            continue
        insert_document(
            conn,
            source_id=source_id,
            blob_sha=pdf.sha256,
            title=filename,
            authors=list(rule.authors),
            published_at=published_at,
            published_at_confidence=confidence,
            published_at_tz=published_tz,
            seen_at=seen_at,
            ingested_at=seen_at,
            clean_text=None,
            text_sha256=None,
            meta={
                **common,
                "content_role": "attachment",
                "filename": filename,
                "mime": PDF_MIME,
                "parent_document_id": str(body_id),
            },
        )
        out.documents_created += 1
