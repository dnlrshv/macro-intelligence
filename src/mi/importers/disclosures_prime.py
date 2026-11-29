"""Import daily Prime disclosure parquet slices with resumable BackfillRange checkpoints."""

from __future__ import annotations

import html
import json
import logging
import re
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from sqlalchemy import Engine, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.document_identity import DocumentUrlIndex
from mi.collectors.urls import canonical_url
from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster
from mi.core.doc_time import (
    MAX_REVISIONS,
    MIN_PUBLISHED_AT,
    PUBLISHED_AT_FUTURE_SLACK,
    append_revision,
    as_utc,
    build_revision_entry,
)
from mi.core.ids import sha256_bytes, sha256_text
from mi.core.settings import Settings
from mi.db.events import record_event
from mi.db.models import BackfillRange, Document, LicenseClass, PublishedAtConfidence, Source
from mi.ops.window import heavy

log = logging.getLogger(__name__)
SOURCE_SLUG = "disclosure_1prime"
SOURCE_HOST = "disclosure.1prime.ru"
PUBLISHER_TZ = "Europe/Moscow"
FORMAT = "prime_disclosure_v1"
ACTOR = "mi.importers.disclosures_prime"
_DATE_STEM_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MESSAGE_FIELDS = ("title", "url", "issuer_inn", "filing_type", "published_ts_utc")


class DisclosuresPrimeImportError(ValueError):
    """Raised when the archive directory or date window is invalid."""


@dataclass
class DisclosuresPrimeImportResult:
    files_seen: int = 0
    slices_done: int = 0
    slices_skipped: int = 0
    ranges_failed: int = 0
    rows_seen: int = 0
    messages_seen: int = 0
    documents_new: int = 0
    documents_updated: int = 0
    documents_unchanged: int = 0
    invalid: int = 0
    out_of_bounds: int = 0
    blobs_written: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, int | list[str]]:
        return asdict(self)


@dataclass(frozen=True)
class _Message:
    external_id: str
    prime_message_id: str
    title: str
    url: str
    issuer_inn: str
    filing_type: str
    published_ts_utc: datetime
    tickers: list[str]


def _ensure_source(session: Session) -> uuid.UUID:
    source_id = session.scalar(
        pg_insert(Source)
        .values(
            slug=SOURCE_SLUG,
            name="Prime disclosure newswire (disclosure.1prime.ru, 714-P)",
            url=f"https://{SOURCE_HOST}/",
            source_type="disclosure_archive",
            license_class=LicenseClass.PUBLIC,
            region_tags=["RU", "russia"],
            asset_tags=["equities", "credit"],
            type_tags=["regulatory"],
            tier=1,
            enabled=False,
            config={
                "timezone": PUBLISHER_TZ,
                "russian_feed": True,
                "collector_kind": "archive_import",
                "archive": SOURCE_HOST,
            },
        )
        .on_conflict_do_nothing(index_elements=[Source.slug])
        .returning(Source.id)
    )
    if source_id is None:
        source_id = session.scalar(select(Source.id).where(Source.slug == SOURCE_SLUG))
    assert source_id is not None
    return source_id


def _read_messages(
    file_path: Path, seen_external_ids: set[str], result: DisclosuresPrimeImportResult
) -> list[_Message]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_rows = pq.read_table(file_path).to_pylist()
    result.rows_seen += len(raw_rows)
    for row in raw_rows:
        guid = row.get("source_message_id")
        if not isinstance(guid, str) or not (
            normalized := guid.strip().strip("{}").strip().upper()
        ):
            result.messages_seen += 1
            result.invalid += 1
            continue
        row["issuer_inn"] = row.get("issuer_inn") or ""
        row["filing_type"] = row.get("filing_type") or ""
        groups[f"prime:{normalized}"].append(row)

    result.messages_seen += len(groups)
    messages: list[_Message] = []
    for external_id, rows in groups.items():
        if external_id in seen_external_ids:
            # Files are sorted by day. A GUID can only belong to its first input day.
            result.invalid += 1
            continue
        seen_external_ids.add(external_id)

        first = rows[0]
        fields = tuple(first.get(field) for field in _MESSAGE_FIELDS)
        title, url, issuer_inn, filing_type, published = fields
        if (
            not title
            or not url
            or not published
            or any(tuple(row.get(field) for field in _MESSAGE_FIELDS) != fields for row in rows[1:])
        ):
            result.invalid += 1
            continue

        messages.append(
            _Message(
                external_id=external_id,
                prime_message_id=first["source_message_id"].strip(),
                title=title,
                url=url,
                issuer_inn=issuer_inn,
                filing_type=filing_type,
                published_ts_utc=published.astimezone(UTC),
                tickers=sorted({ticker for row in rows if (ticker := row.get("ticker"))}),
            )
        )
    return messages


def _lock_import(session: Session, source_id: uuid.UUID) -> None:
    session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
        {"k": f"mi.import.disclosures_prime:{source_id}"},
    )


def _range_insert(source_id: uuid.UUID, day: date):
    return pg_insert(BackfillRange).values(source_id=source_id, date_from=day, date_to=day)


def _existing_documents(
    session: Session, source_id: uuid.UUID, messages: list[_Message]
) -> dict[str, Document]:
    if not messages:
        return {}
    return {
        doc.meta["external_id"]: doc
        for doc in session.scalars(
            select(Document).where(
                Document.source_id == source_id,
                Document.meta["external_id"].astext.in_([row.external_id for row in messages]),
            )
        )
    }


@heavy
def import_disclosures_prime(
    engine: Engine,
    settings: Settings,
    directory: Path,
    *,
    since: date | None = None,
    until: date | None = None,
    rescan: bool = False,
    now: datetime | None = None,
) -> DisclosuresPrimeImportResult:
    """Import one backfill document per Prime message GUID, with import-time availability."""
    started = as_utc(now) if now is not None else datetime.now(UTC)
    directory = Path(directory)
    if not directory.is_dir():
        raise DisclosuresPrimeImportError(
            f"disclosures_prime directory not found: {str(directory)!r}"
        )
    if since and until and until < since:
        raise DisclosuresPrimeImportError(f"until ({until}) must be on or after since ({since})")

    blobs = BlobStore(settings)
    with Session(engine) as session, session.begin():
        source_id = _ensure_source(session)

    result = DisclosuresPrimeImportResult()
    run_id = uuid.uuid4().hex
    seen_external_ids: set[str] = set()
    for file_path in sorted(directory.glob("*.parquet")):
        if not file_path.is_file() or not _DATE_STEM_RE.fullmatch(file_path.stem):
            continue
        try:
            day = date.fromisoformat(file_path.stem)
        except ValueError:
            continue
        if (since and day < since) or (until and day > until):
            continue

        result.files_seen += 1
        try:
            # Read even completed slices so later files cannot claim their GUIDs.
            messages = _read_messages(file_path, seen_external_ids, result)
            input_key = str(file_path.resolve())
            slice_date = day.isoformat()
            writes = DisclosuresPrimeImportResult()
            with Session(engine) as session, session.begin():
                _lock_import(session, source_id)
                # Check stored GUID ownership even when this slice can be skipped.
                existing_by_ext = _existing_documents(session, source_id, messages)
                cross_day_ids = {
                    external_id
                    for external_id, doc in existing_by_ext.items()
                    if (doc.meta.get("archive_import") or {}).get("slice_date") != slice_date
                }
                result.invalid += len(cross_day_ids)
                messages = [
                    message for message in messages if message.external_id not in cross_day_ids
                ]
                digest = sha256_text(
                    json.dumps([asdict(row) for row in messages], sort_keys=True, default=str)
                )
                session.execute(
                    _range_insert(source_id, day).on_conflict_do_nothing(
                        constraint="uq_backfill_source_range"
                    )
                )
                checkpoint = session.scalar(
                    select(BackfillRange)
                    .where(
                        BackfillRange.source_id == source_id,
                        BackfillRange.date_from == day,
                        BackfillRange.date_to == day,
                    )
                    .with_for_update()
                )
                assert checkpoint is not None
                manifest = dict(checkpoint.input_manifest)
                previous = manifest.get(input_key, {})
                if not rescan and checkpoint.state == "done" and previous.get("sha256") == digest:
                    result.slices_skipped += 1
                    continue

                checkpoint.state = "running"
                checkpoint.started_at = started
                checkpoint.completed_at = None
                _import_slice(
                    session,
                    blobs,
                    source_id=source_id,
                    messages=messages,
                    existing_by_ext=existing_by_ext,
                    started=started,
                    provenance={
                        "input_file": file_path.name,
                        "slice_date": slice_date,
                        "run_id": run_id,
                        "imported_at": started.isoformat(),
                    },
                    result=writes,
                )
                manifest[input_key] = {
                    "sha256": digest,
                    "external_ids": sorted(
                        set(previous.get("external_ids", []))
                        | {message.external_id for message in messages}
                    ),
                }
                checkpoint.input_manifest = manifest
                checkpoint.state = "done"
                checkpoint.completed_at = started if now is not None else datetime.now(UTC)
                checkpoint.documents_seen = max(
                    checkpoint.documents_seen,
                    len(
                        {ext_id for entry in manifest.values() for ext_id in entry["external_ids"]}
                    ),
                )
                checkpoint.documents_new += writes.documents_new
            result.slices_done += 1
            result.documents_new += writes.documents_new
            result.documents_updated += writes.documents_updated
            result.documents_unchanged += writes.documents_unchanged
            result.out_of_bounds += writes.out_of_bounds
            result.blobs_written += writes.blobs_written
        except Exception as exc:
            failed = {"state": "failed", "started_at": started, "completed_at": None}
            with Session(engine) as session, session.begin():
                _lock_import(session, source_id)
                session.execute(
                    _range_insert(source_id, day)
                    .values(**failed)
                    .on_conflict_do_update(constraint="uq_backfill_source_range", set_=failed)
                )
            result.ranges_failed += 1
            error = f"{file_path.name}: {type(exc).__name__}"
            result.errors.append(error)
            log.warning("Prime disclosure slice failed: %s", error)

    record_event(
        engine,
        "import.disclosures_prime",
        actor=ACTOR,
        payload={"directory": str(directory), "run_id": run_id, **result.to_dict()},
    )
    return result


def _render_blob(message: _Message) -> bytes:
    title = html.escape(message.title)
    return (
        '<!doctype html>\n<html lang="ru"><head><meta charset="utf-8">'
        f"<title>{title}</title></head>\n<body>\n"
        f'<article data-format="{FORMAT}" data-source="{SOURCE_HOST}" '
        f'data-external-id="{html.escape(message.external_id)}" '
        f'data-url="{html.escape(message.url)}"><h1>{title}</h1></article>\n'
        "</body></html>\n"
    ).encode()


def _import_slice(
    session: Session,
    blobs: BlobStore,
    *,
    source_id: uuid.UUID,
    messages: list[_Message],
    existing_by_ext: dict[str, Document],
    started: datetime,
    provenance: dict[str, str],
    result: DisclosuresPrimeImportResult,
) -> None:
    if not messages:
        return
    source = session.get(Source, source_id)
    assert source is not None
    url_index: DocumentUrlIndex | None = None
    for message in messages:
        doc = existing_by_ext.get(message.external_id)
        if doc is None:
            if url_index is None:
                url_index = DocumentUrlIndex(session, source_id)
            doc = url_index.find(session, message.url)
            if doc is not None:
                matched_id = doc.meta.get("external_id")
                if (
                    isinstance(matched_id, str)
                    and matched_id.startswith("prime:")
                    and matched_id != message.external_id
                ):
                    # A canonical URL match cannot claim another Prime message's GUID.
                    doc = None

        first_seen_at = doc.first_seen_at if doc is not None else started
        published_at: datetime | None = message.published_ts_utc
        upper_bound = min(started, first_seen_at) + PUBLISHED_AT_FUTURE_SLACK
        if MIN_PUBLISHED_AT <= published_at <= upper_bound:
            confidence = PublishedAtConfidence.HIGH
        else:
            published_at = None
            confidence = PublishedAtConfidence.UNKNOWN
            result.out_of_bounds += 1

        meta: dict[str, Any] = {
            "external_id": message.external_id,
            "format": FORMAT,
            "collector": "disclosures_prime_import",
            "untrusted_content": True,
            "license_class": source.license_class.value,
            "ticker": message.tickers[0] if message.tickers else "",
            "tickers": message.tickers,
            "issuer_inn": message.issuer_inn,
            "prime_message_id": message.prime_message_id,
            "filing_type": message.filing_type,
            "summary": "",
            "body": None,
            "published_at_raw": message.published_ts_utc.isoformat(),
            "published_at_date_only": False,
            "canonical_url": canonical_url(message.url),
            "archive_import": provenance,
        }
        text_hash = sha256_text(message.title)
        if doc is not None and doc.text_sha256 == text_hash and doc.title == message.title:
            same_identity = doc.meta.get("external_id") == message.external_id
            published_changed = published_at is not None and doc.published_at != published_at
            if (
                same_identity
                and doc.url == message.url
                and not published_changed
                and set(doc.meta.get("tickers") or []) == set(message.tickers)
                and all(
                    doc.meta.get(key) == meta[key]
                    for key in ("issuer_inn", "filing_type", "ticker")
                )
            ):
                result.documents_unchanged += 1
                continue
            updates = (
                {
                    key: meta[key]
                    for key in ("issuer_inn", "filing_type", "ticker", "tickers", "canonical_url")
                }
                if same_identity
                else meta
            )
            if published_changed:
                doc.published_at = published_at
                doc.published_at_confidence = confidence
                doc.published_at_tz = PUBLISHER_TZ
                updates["published_at_raw"] = meta["published_at_raw"]
                updates["published_at_date_only"] = meta["published_at_date_only"]
            doc.meta = {**doc.meta, **updates}
            doc.url = message.url
            doc.available_at = max(doc.available_at, started)
            result.documents_updated += 1
            if url_index is not None:
                url_index.add(doc.id, doc.url)
            continue

        blob_bytes = _render_blob(message)
        existed_on_disk = blobs.path_for(sha256_bytes(blob_bytes)).is_file()
        blob_sha = blobs.put(session, blob_bytes, "text/html")
        if not existed_on_disk:
            result.blobs_written += 1

        cluster_id = assign_story_cluster(
            session,
            title=message.title,
            clean_text=message.title,
            published_at=published_at or (doc.published_at if doc is not None else None),
            first_seen_at=first_seen_at,
            ingested_at=started,
            blob_sha=blob_sha,
            exclude_doc_id=doc.id if doc is not None else None,
        )
        if doc is None:
            doc = Document(
                source_id=source_id,
                doc_type="disclosure",
                lang="ru",
                authors=[],
                published_at=published_at,
                published_at_confidence=confidence,
                published_at_tz=PUBLISHER_TZ,
                first_seen_at=started,
                available_at=started,
                backfill=True,
                content_version=1,
                meta=meta,
            )
            session.add(doc)
            result.documents_new += 1
        else:
            _revise_document(doc, meta, started)
            if published_at is not None:
                doc.published_at = published_at
                doc.published_at_confidence = confidence
                doc.published_at_tz = PUBLISHER_TZ
            result.documents_updated += 1

        doc.url = message.url
        doc.title = message.title
        doc.clean_text = message.title
        doc.text_sha256 = text_hash
        doc.blob_sha = blob_sha
        doc.ingested_at = started
        doc.story_cluster_id = cluster_id
        session.flush()
        sync_document_chunks(session, doc.id, message.title)
        if url_index is not None:
            url_index.add(doc.id, doc.url, message.url)


def _revise_document(doc: Document, meta: dict[str, Any], started: datetime) -> None:
    version = int(doc.content_version or 1)
    revisions = append_revision(
        doc.meta.get("revisions"),
        build_revision_entry(
            version=version,
            blob_sha=doc.blob_sha,
            text_sha256=doc.text_sha256,
            superseded_at=started,
            published_at=doc.published_at,
            edited_at=doc.edited_at,
            ingested_at=doc.ingested_at,
        ),
        max_revisions=MAX_REVISIONS,
    )
    previous_shas = [*doc.meta.get("previous_blob_shas", [])]
    if doc.blob_sha:
        previous_shas.append(doc.blob_sha)
    doc.meta = {
        **doc.meta,
        **meta,
        "previous_blob_shas": previous_shas,
        "revisions": revisions,
    }
    doc.available_at = max(doc.available_at, started)
    doc.content_version = version + 1
