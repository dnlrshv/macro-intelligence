"""Idempotent, resumable importer for trading-bot ``news_unified`` RSS parquet archives.

Reads day-partitioned (or batch) ``*.parquet`` files containing trading-bot raw RSS rows
(``id, source, title, summary, article_body, url, published, published_ts_utc, raw_text,
published_date`` — plus older 8/9-column historical variants without ``article_body`` or
``published_ts_utc``) and writes raw blobs (under guarded ``MI_DATA_ROOT``), ``documents``,
story clusters, and ``chunks``.

Progress is tracked per ``(source_id, day, day)`` in ``backfill_ranges``. Each checkpoint
stores a manifest of input slice digests and external IDs. Unchanged completed input slices
are skipped unless ``rescan`` is set. Changed, interrupted, and failed slices are retried.
"""

from __future__ import annotations

import html
import json
import math
import re
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pyarrow.parquet as pq
from bs4 import BeautifulSoup
from sqlalchemy import Engine, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.document_identity import DocumentUrlIndex
from mi.collectors.parse import clean_line, clean_text
from mi.collectors.rss_sources import resolve_or_create_rss_source
from mi.collectors.urls import canonical_url
from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster
from mi.core.doc_time import (
    MAX_REVISIONS,
    MIN_PUBLISHED_AT,
    PUBLISHED_AT_FUTURE_SLACK,
    ParsedTimestamp,
    append_revision,
    build_revision_entry,
    parse_timestamp_with_provenance,
    resolve_publisher_timezone,
)
from mi.core.ids import sha256_text
from mi.core.settings import Settings
from mi.db.events import record_event
from mi.db.models import BackfillRange, Document, PublishedAtConfidence, Source
from mi.ops.window import heavy

ACTOR = "mi.importers.news_unified"
_DATE_STEM_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")


class NewsUnifiedImportError(ValueError):
    """Raised when ``news_unified`` input arguments are missing or invalid."""


@dataclass
class NewsUnifiedImportResult:
    run_id: str
    files_seen: int = 0
    files_processed: int = 0
    ranges_done: int = 0
    ranges_skipped: int = 0
    ranges_failed: int = 0
    sources_created: int = 0
    sources_mapped: int = 0
    seen: int = 0
    new: int = 0
    updated: int = 0
    unchanged: int = 0
    empty: int = 0
    invalid: int = 0
    blobs_written: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "files_seen": self.files_seen,
            "files_processed": self.files_processed,
            "ranges_done": self.ranges_done,
            "ranges_skipped": self.ranges_skipped,
            "ranges_failed": self.ranges_failed,
            "sources_created": self.sources_created,
            "sources_mapped": self.sources_mapped,
            "seen": self.seen,
            "new": self.new,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "empty": self.empty,
            "invalid": self.invalid,
            "blobs_written": self.blobs_written,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class _NormalizedRow:
    external_id: str
    source_name: str
    title: str
    summary: str
    article_body: str
    clean_text: str
    url: str | None
    published_raw: Any
    published_ts_utc_raw: Any
    published_date_raw: Any
    slice_date: date


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    # pandas NaT / numpy NaT stringifies to "NaT" if present
    return type(value).__name__ == "NaTType"


def _clean_html_fragment(raw: str) -> str:
    if not raw:
        return ""
    text_val = html.unescape(raw)
    if "<" in text_val and ">" in text_val:
        soup = BeautifulSoup(text_val, "lxml")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text_val = soup.get_text("\n")
    return clean_text(text_val)


def _compose_clean_text(title: str, summary: str, article_body: str, raw_text: str) -> str:
    body_clean = _clean_html_fragment(article_body)
    summary_clean = _clean_html_fragment(summary)
    raw_clean = _clean_html_fragment(raw_text)
    title_clean = clean_line(title) or ""

    chosen = body_clean or raw_clean or summary_clean
    if not chosen:
        return clean_text(title_clean)
    if title_clean and not chosen.lower().startswith(title_clean.lower()):
        return clean_text(f"{title_clean}\n\n{chosen}")
    return clean_text(chosen)


def _render_rss_blob(
    *,
    external_id: str,
    source_name: str,
    url: str | None,
    title: str,
    summary: str,
    article_body: str,
    body_text: str,
    lang: str | None,
) -> bytes:
    esc = html.escape
    lang_attr = f' lang="{esc(lang, quote=True)}"' if lang else ""
    url_attr = f' data-url="{esc(url, quote=True)}"' if url else ""
    parts = [
        "<!doctype html>",
        f'<html{lang_attr}><head><meta charset="utf-8"><title>{esc(title)}</title></head>',
        "<body>",
        (
            f'<article data-format="news_unified" '
            f'data-external-id="{esc(external_id, quote=True)}" '
            f'data-source="{esc(source_name, quote=True)}"{url_attr}>'
        ),
    ]
    if title:
        parts.append(f"<h1>{esc(title)}</h1>")
    if summary and summary != body_text:
        parts.append(f'<section data-field="summary"><p>{esc(summary)}</p></section>')
    content_for_blob = article_body or body_text
    if content_for_blob:
        paragraphs = [
            f"<p>{esc(line)}</p>" for line in content_for_blob.splitlines() if line.strip()
        ]
        parts.append(f'<section data-field="body">{"".join(paragraphs)}</section>')
    parts.append("</article></body></html>\n")
    return "\n".join(parts).encode("utf-8")


def _parse_row_date(value: Any) -> date | None:
    if _is_missing(value):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        s = value.strip()[:10]
        if _DATE_STEM_RE.match(s):
            try:
                return date.fromisoformat(s)
            except ValueError:
                return None
    return None


def _resolve_published(
    row: _NormalizedRow,
    *,
    default_tz: str | None,
    first_seen_at: datetime,
    now: datetime,
) -> tuple[datetime | None, PublishedAtConfidence, str | None, bool, str | None]:
    """Return ``(published_at, confidence, tz_provenance, date_only, raw_repr)`` under Q1a rules."""
    parsed: ParsedTimestamp | None = None
    raw_repr: str | None = None

    if not _is_missing(row.published_raw):
        raw_repr = str(row.published_raw)
        parsed = parse_timestamp_with_provenance(row.published_raw, default_tz=default_tz)
        if parsed is None:
            return None, PublishedAtConfidence.UNKNOWN, None, False, raw_repr
    elif not _is_missing(row.published_ts_utc_raw):
        raw_repr = str(row.published_ts_utc_raw)
        parsed = parse_timestamp_with_provenance(row.published_ts_utc_raw, default_tz="UTC")
        if parsed is None:
            return None, PublishedAtConfidence.UNKNOWN, None, False, raw_repr
    elif not _is_missing(row.published_date_raw):
        raw_repr = str(row.published_date_raw)
        parsed = parse_timestamp_with_provenance(row.published_date_raw, default_tz=default_tz)
        if parsed is None:
            return None, PublishedAtConfidence.UNKNOWN, None, False, raw_repr
    else:
        return None, PublishedAtConfidence.UNKNOWN, None, False, None

    upper_bound = min(now, first_seen_at) + PUBLISHED_AT_FUTURE_SLACK
    if not (MIN_PUBLISHED_AT <= parsed.value <= upper_bound):
        return None, PublishedAtConfidence.UNKNOWN, None, False, raw_repr

    confidence = PublishedAtConfidence.MEDIUM if parsed.date_only else PublishedAtConfidence.HIGH
    return parsed.value, confidence, parsed.tz_provenance, parsed.date_only, raw_repr


def _normalize_record(
    raw: dict[str, Any],
    *,
    file_date: date | None,
    fallback_date: date,
) -> tuple[_NormalizedRow | None, str]:
    """Validate and normalize one raw parquet dict. Returns ``(row, status)`` where status is
    ``'ok' | 'invalid' | 'empty'``."""
    source_val = raw.get("source")
    if _is_missing(source_val) or not isinstance(source_val, str):
        return None, "invalid"
    source_name = source_val.strip()

    title_raw = "" if _is_missing(raw.get("title")) else str(raw.get("title")).strip()
    summary_raw = "" if _is_missing(raw.get("summary")) else str(raw.get("summary")).strip()
    body_raw = "" if _is_missing(raw.get("article_body")) else str(raw.get("article_body")).strip()
    raw_text_val = "" if _is_missing(raw.get("raw_text")) else str(raw.get("raw_text")).strip()

    url_val: str | None = None
    if not _is_missing(raw.get("url")):
        u = str(raw.get("url")).strip()
        if u:
            try:
                parsed_url = urlparse(u)
                if parsed_url.scheme.lower() in {"http", "https"} and parsed_url.hostname:
                    url_val = u
            except ValueError:
                pass

    title_clean = clean_line(_clean_html_fragment(title_raw)) or ""
    text_clean = _compose_clean_text(title_clean, summary_raw, body_raw, raw_text_val)
    if not text_clean:
        return None, "empty"

    ext_raw = raw.get("id")
    if not _is_missing(ext_raw):
        external_id = str(ext_raw).strip()
    else:
        external_id = sha256_text(f"{source_name}|{title_clean}|{url_val or ''}")[:16]

    slice_date = (
        file_date
        or _parse_row_date(raw.get("published_date"))
        or _parse_row_date(raw.get("published"))
        or _parse_row_date(raw.get("published_ts_utc"))
        or fallback_date
    )

    return (
        _NormalizedRow(
            external_id=external_id,
            source_name=source_name,
            title=title_clean,
            summary=_clean_html_fragment(summary_raw),
            article_body=_clean_html_fragment(body_raw),
            clean_text=text_clean,
            url=url_val,
            published_raw=raw.get("published"),
            published_ts_utc_raw=raw.get("published_ts_utc"),
            published_date_raw=raw.get("published_date"),
            slice_date=slice_date,
        ),
        "ok",
    )


def _infer_lang(text_val: str, configured_lang: str | None) -> str | None:
    if configured_lang in ("ru", "en"):
        return configured_lang
    if _CYRILLIC_RE.search(text_val):
        return "ru"
    return configured_lang or "en"


@heavy
def import_news_unified(
    engine: Engine,
    settings: Settings,
    directory: Path,
    *,
    since: date | None = None,
    until: date | None = None,
    rescan: bool = False,
    now: datetime | None = None,
) -> NewsUnifiedImportResult:
    """Import trading-bot ``news_unified`` parquet directory into ``documents``/``blobs``/``chunks``."""
    started = now or datetime.now(UTC)
    directory = Path(directory)
    if not directory.is_dir():
        raise NewsUnifiedImportError(f"news_unified directory not found: {str(directory)!r}")
    if since and until and until < since:
        raise NewsUnifiedImportError(f"until ({until}) must be on or after since ({since})")

    # Validate guarded MI_DATA_ROOT before touching any files or DB state.
    blobs = BlobStore(settings)

    parquet_files = sorted(directory.glob("*.parquet"))
    res = NewsUnifiedImportResult(run_id=uuid.uuid4().hex)
    seen_sources: set[str] = set()

    for file_path in parquet_files:
        file_date = (
            date.fromisoformat(file_path.stem) if _DATE_STEM_RE.match(file_path.stem) else None
        )
        if file_date is not None:
            if since and file_date < since:
                continue
            if until and file_date > until:
                continue
        res.files_seen += 1

        try:
            table = pq.read_table(file_path)
            raw_rows = table.to_pylist()
        except Exception as exc:
            msg = f"{file_path.name}: failed reading parquet: {exc}"
            res.errors.append(msg)
            res.invalid += 1
            continue

        res.files_processed += 1
        by_source_day: dict[tuple[str, date], list[_NormalizedRow]] = defaultdict(list)

        for raw in raw_rows:
            res.seen += 1
            norm, status = _normalize_record(raw, file_date=file_date, fallback_date=started.date())
            if status == "invalid":
                res.invalid += 1
                continue
            if status == "empty" or norm is None:
                res.empty += 1
                continue
            if since and norm.slice_date < since:
                continue
            if until and norm.slice_date > until:
                continue
            # Deduplicate identical external_id within the same slice (last wins)
            by_source_day[(norm.source_name, norm.slice_date)].append(norm)

        # Resolve sources up-front in deterministic order
        source_ids: dict[str, uuid.UUID] = {}
        with Session(engine) as session, session.begin():
            for source_name in sorted({sn for (sn, _d) in by_source_day}):
                src_row, created = resolve_or_create_rss_source(
                    session, source_name, enabled_on_create=False
                )
                source_ids[source_name] = src_row.id
                if source_name not in seen_sources:
                    seen_sources.add(source_name)
                    if created:
                        res.sources_created += 1
                    else:
                        res.sources_mapped += 1

        by_resolved_source_day: dict[tuple[uuid.UUID, date], list[_NormalizedRow]] = defaultdict(
            list
        )
        for (source_name, slice_date), raw_rows_for_slice in by_source_day.items():
            by_resolved_source_day[(source_ids[source_name], slice_date)].extend(raw_rows_for_slice)

        for (source_id, slice_date), slice_rows_raw in sorted(
            by_resolved_source_day.items(), key=lambda kv: (kv[0][1], str(kv[0][0]))
        ):
            # Collapse intra-file duplicate external_ids while preserving order
            deduped_map: dict[str, _NormalizedRow] = {}
            for item in slice_rows_raw:
                deduped_map[item.external_id] = item
            slice_rows = list(deduped_map.values())
            # Digest normalized slice contents, so equal-count rewrites are retried while
            # unchanged input batches remain resumable. IDs keep cumulative seen counts
            # correct for supplementary and overlapping files.
            input_key = str(file_path.resolve())
            digest = sha256_text(
                json.dumps(
                    [asdict(row) for row in slice_rows],
                    sort_keys=True,
                    default=str,
                )
            )
            try:
                with Session(engine) as session, session.begin():
                    session.execute(
                        text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
                        {"k": f"mi.import.news_unified:{source_id}"},
                    )
                    session.execute(
                        pg_insert(BackfillRange)
                        .values(
                            source_id=source_id,
                            date_from=slice_date,
                            date_to=slice_date,
                        )
                        .on_conflict_do_nothing(constraint="uq_backfill_source_range")
                    )
                    checkpoint = session.scalar(
                        select(BackfillRange)
                        .where(
                            BackfillRange.source_id == source_id,
                            BackfillRange.date_from == slice_date,
                            BackfillRange.date_to == slice_date,
                        )
                        .with_for_update()
                    )
                    assert checkpoint is not None
                    manifest = dict(checkpoint.input_manifest)
                    if not manifest and checkpoint.documents_seen:
                        # Bootstrap checkpoints created before the manifest migration,
                        # including when the first resumed input is a supplementary file.
                        legacy_ids = session.scalars(
                            select(Document.meta["external_id"].astext).where(
                                Document.source_id == source_id,
                                Document.meta["archive_import"]["slice_date"].astext
                                == slice_date.isoformat(),
                                Document.meta["external_id"].astext.is_not(None),
                            )
                        )
                        manifest["legacy"] = {"external_ids": list(legacy_ids)}
                    if (
                        not rescan
                        and checkpoint.state == "done"
                        and manifest.get(input_key, {}).get("sha256") == digest
                    ):
                        res.ranges_skipped += 1
                        continue
                    checkpoint.state = "running"
                    checkpoint.started_at = started
                    checkpoint.completed_at = None
                    slice_new = _import_slice(
                        session,
                        blobs,
                        source_id=source_id,
                        file_name=file_path.name,
                        slice_date=slice_date,
                        rows=slice_rows,
                        started=started,
                        res=res,
                    )
                    manifest[input_key] = {
                        "sha256": digest,
                        "external_ids": sorted(
                            set(manifest.get(input_key, {}).get("external_ids", []))
                            | {row.external_id for row in slice_rows}
                        ),
                    }
                    checkpoint.input_manifest = manifest
                    checkpoint.state = "done"
                    checkpoint.completed_at = now or datetime.now(UTC)
                    checkpoint.documents_seen = max(
                        checkpoint.documents_seen,
                        len(
                            {
                                ext_id
                                for entry in manifest.values()
                                for ext_id in entry["external_ids"]
                            }
                        ),
                    )
                    checkpoint.documents_new += slice_new
                res.ranges_done += 1
            except Exception as exc:
                with Session(engine) as session, session.begin():
                    session.execute(
                        pg_insert(BackfillRange)
                        .values(
                            source_id=source_id,
                            date_from=slice_date,
                            date_to=slice_date,
                            state="failed",
                            started_at=started,
                        )
                        .on_conflict_do_update(
                            constraint="uq_backfill_source_range",
                            set_={"state": "failed"},
                        )
                    )
                res.ranges_failed += 1
                res.errors.append(f"{file_path.name} [{source_id} {slice_date}]: {exc}")

    record_event(
        engine,
        "import.news_unified",
        actor=ACTOR,
        payload={"directory": str(directory), **res.to_dict()},
    )
    return res


def _import_slice(
    session: Session,
    blobs: BlobStore,
    *,
    source_id: uuid.UUID,
    file_name: str,
    slice_date: date,
    rows: list[_NormalizedRow],
    started: datetime,
    res: NewsUnifiedImportResult,
) -> int:
    """Import one ``(source_id, slice_date)`` slice transactionally; returns newly inserted count."""
    slice_new = 0
    provenance = {
        "input_file": file_name,
        "slice_date": slice_date.isoformat(),
        "run_id": res.run_id,
        "imported_at": started.isoformat(),
    }

    source = session.get(Source, source_id)
    assert source is not None
    default_tz = resolve_publisher_timezone(source.slug, source.config)
    cfg_lang = (source.config or {}).get("language")

    ext_ids = [r.external_id for r in rows]
    existing_by_ext: dict[str, Document] = {}
    if ext_ids:
        for doc in session.scalars(
            select(Document).where(
                Document.source_id == source.id,
                Document.meta["external_id"].astext.in_(ext_ids),
            )
        ):
            ext_key = doc.meta.get("external_id")
            if isinstance(ext_key, str):
                existing_by_ext[ext_key] = doc

    url_index = DocumentUrlIndex(session, source.id)
    for row in rows:
        lang = _infer_lang(row.clean_text, cfg_lang if isinstance(cfg_lang, str) else None)
        blob_bytes = _render_rss_blob(
            external_id=row.external_id,
            source_name=row.source_name,
            url=row.url,
            title=row.title,
            summary=row.summary,
            article_body=row.article_body,
            body_text=row.clean_text,
            lang=lang,
        )
        doc = existing_by_ext.get(row.external_id)
        if doc is None and row.url:
            doc = url_index.find(session, row.url)

        if (
            doc is not None
            and not row.article_body
            and (doc.meta.get("full_text_fetched") or doc.meta.get("has_article_body"))
        ):
            # Final cutover archives can contain only an older feed teaser. Retain
            # the collected payload, chunks, revisions, and prospective timestamps.
            res.unchanged += 1
            existing_by_ext[row.external_id] = doc
            continue

        if doc is not None and doc.text_sha256 == sha256_text(row.clean_text):
            # The collector and archive importer render different HTML wrappers. A
            # serialization-only blob difference is not a document revision and must
            # not move point-in-time availability or edited timestamps.
            res.unchanged += 1
            existing_by_ext[row.external_id] = doc
            continue

        from mi.core.ids import sha256_bytes

        candidate_sha = sha256_bytes(blob_bytes)
        if doc is not None and doc.blob_sha == candidate_sha:
            res.unchanged += 1
            continue

        existed_on_disk = blobs.path_for(candidate_sha).is_file()
        blob_sha = blobs.put(session, blob_bytes, "text/html")
        if not existed_on_disk:
            res.blobs_written += 1

        first_seen_at = doc.first_seen_at if doc is not None else started
        published_at, confidence, published_at_tz, date_only, raw_pub = _resolve_published(
            row,
            default_tz=default_tz,
            first_seen_at=first_seen_at,
            now=started,
        )

        cluster_id = assign_story_cluster(
            session,
            title=row.title or None,
            clean_text=row.clean_text,
            published_at=published_at,
            first_seen_at=first_seen_at,
            ingested_at=started,
            blob_sha=blob_sha,
            exclude_doc_id=doc.id if doc is not None else None,
        )

        meta: dict[str, Any] = {
            "external_id": row.external_id,
            "format": "news_unified",
            "news_unified_source": row.source_name,
            "untrusted_content": True,
            "license_class": source.license_class.value,
            "archive_import": provenance,
        }
        if row.url:
            try:
                meta["canonical_url"] = canonical_url(row.url)
            except Exception:
                meta["canonical_url"] = row.url
        if raw_pub is not None:
            meta["published_at_raw"] = raw_pub
        if date_only:
            meta["published_at_date_only"] = True
        if row.article_body:
            meta["has_article_body"] = True

        text_hash = sha256_text(row.clean_text)

        if doc is None:
            doc = Document(
                source_id=source.id,
                blob_sha=blob_sha,
                url=row.url,
                title=row.title or None,
                lang=lang,
                authors=[],
                doc_type="news",
                published_at=published_at,
                published_at_confidence=confidence,
                published_at_tz=published_at_tz,
                first_seen_at=first_seen_at,
                ingested_at=started,
                available_at=started,
                content_version=1,
                story_cluster_id=cluster_id,
                text_sha256=text_hash,
                clean_text=row.clean_text,
                backfill=True,
                meta=meta,
            )
            session.add(doc)
            session.flush()
            sync_document_chunks(session, doc.id, row.clean_text)
            existing_by_ext[row.external_id] = doc
            res.new += 1
            slice_new += 1
        else:
            prev_version = int(doc.content_version or 1)
            revisions = append_revision(
                doc.meta.get("revisions"),
                build_revision_entry(
                    version=prev_version,
                    blob_sha=doc.blob_sha,
                    text_sha256=doc.text_sha256,
                    superseded_at=started,
                    published_at=doc.published_at,
                    edited_at=doc.edited_at,
                    ingested_at=doc.ingested_at,
                ),
                max_revisions=MAX_REVISIONS,
            )
            previous_shas = [
                *doc.meta.get("previous_blob_shas", []),
                *([doc.blob_sha] if doc.blob_sha else []),
            ]
            doc.blob_sha = blob_sha
            doc.url = row.url or doc.url
            doc.title = row.title or doc.title
            doc.lang = lang or doc.lang
            if published_at is not None:
                doc.published_at = published_at
                doc.published_at_confidence = confidence
                doc.published_at_tz = published_at_tz
            doc.ingested_at = started
            doc.available_at = max(doc.available_at, started)
            doc.content_version = prev_version + 1
            doc.story_cluster_id = cluster_id
            doc.text_sha256 = text_hash
            doc.clean_text = row.clean_text
            doc.meta = {
                **doc.meta,
                **meta,
                "previous_blob_shas": previous_shas,
                "revisions": revisions,
            }
            session.flush()
            sync_document_chunks(session, doc.id, row.clean_text)
            res.updated += 1
        url_index.add(doc.id, doc.url, row.url)

    return slice_new
