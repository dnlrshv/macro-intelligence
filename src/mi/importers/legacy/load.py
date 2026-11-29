"""Write mapped legacy records to Postgres: idempotent, resumable, committed in batches."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, case, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError

from mi.core.chunking import sync_document_chunks_batch
from mi.core.clusters import (
    StoryCandidate,
    assign_story_cluster,
    document_event_time,
    story_fingerprint,
)
from mi.db.models import Blob, Document, Source
from mi.importers.legacy.mapping import MappedDocument, as_utc, map_document
from mi.importers.legacy.reader import LegacyDocument, open_clone
from mi.importers.legacy.registry import LegacyConfig, SourceInfo, infer_source, load_config
from mi.ops.window import heavy

DEFAULT_BATCH_SIZE = 200


@dataclass
class ImportStats:
    documents_seen: int = 0
    documents_imported: int = 0
    documents_unchanged: int = 0
    documents_failed: int = 0
    sources: int = 0
    blobs: int = 0
    chunks: int = 0
    chunks_unlocated: int = 0
    documents_without_text: int = 0
    dates_rejected: int = 0
    orphan_processed: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.documents_imported} imported, {self.documents_unchanged} unchanged, "
            f"{self.documents_failed} failed of {self.documents_seen} documents; "
            f"{self.sources} sources, {self.blobs} blobs, {self.chunks} chunks "
            f"({self.chunks_unlocated} unlocated), {self.dates_rejected} dates rejected, "
            f"{self.documents_without_text} without parsed text"
        )


Progress = Callable[[str], None]


def _upsert_sources(engine: Engine, infos: list[SourceInfo]) -> dict[str, uuid.UUID]:
    """Create or refresh the ``sources`` rows (keyed by slug) and return slug -> id."""
    ids: dict[str, uuid.UUID] = {}
    with engine.begin() as conn:
        for info in infos:
            values = {
                "slug": info.slug,
                "name": info.name,
                "url": info.url,
                "source_type": info.source_type,
                "license_class": info.license_class,
                "region_tags": info.region_tags,
                "asset_tags": info.asset_tags,
                "type_tags": info.type_tags,
                "tier": info.tier,
                "enabled": info.enabled,
                "config": info.config,
            }
            stmt = insert(Source).values(**values)
            # the legacy registry stays authoritative until cutover; owner fields
            # (my_pick, notes, institution_id) are never touched
            stmt = stmt.on_conflict_do_update(
                index_elements=[Source.slug],
                set_={
                    **{k: getattr(stmt.excluded, k) for k in values if k not in {"slug", "config"}},
                    # Refresh inferred provenance/language without erasing live collector
                    # settings (extract, headers, politeness, etc.) absent from info.config.
                    "config": Source.config.op("||")(stmt.excluded.config),
                    "updated_at": func.now(),
                },
            ).returning(Source.id)
            ids[info.slug] = conn.execute(stmt).scalar_one()
    return ids


def _previous(
    conn: Connection, ids: list[uuid.UUID]
) -> dict[uuid.UUID, tuple[str | None, str | None]]:
    """(fingerprint, text_state) of already-imported documents."""
    rows = conn.execute(
        select(
            Document.id,
            Document.meta["legacy"]["fingerprint"].astext,
            Document.meta["legacy"]["text_state"].astext,
        ).where(Document.id.in_(ids))
    ).all()
    return {row[0]: (row[1], row[2]) for row in rows}


def _write(
    conn: Connection, items: list[MappedDocument], sources: dict[str, uuid.UUID]
) -> tuple[int, int]:
    """Upsert blobs, documents and chunks for ``items``; returns (blobs, chunks) written."""
    blobs = {item.blob["sha256"]: item.blob for item in items if item.blob}
    if blobs:
        conn.execute(
            insert(Blob).on_conflict_do_nothing(index_elements=[Blob.sha256]),
            list(blobs.values()),
        )

    batch_candidates: list[StoryCandidate] = []
    rows: list[dict[str, Any]] = []
    for item in items:
        evt_time = document_event_time(
            published_at=item.row.get("published_at"),
            forward_origin_at=item.row.get("forward_origin_at"),
            first_seen_at=item.row.get("first_seen_at"),
            ingested_at=item.row.get("ingested_at"),
        )
        cluster_id = assign_story_cluster(
            conn,
            title=item.row.get("title"),
            clean_text=item.row.get("clean_text"),
            event_time=evt_time,
            blob_sha=item.row.get("blob_sha"),
            exclude_doc_id=item.id,
            batch_candidates=batch_candidates,
        )
        fp = story_fingerprint(
            item.row.get("title"),
            item.row.get("clean_text"),
            blob_sha=item.row.get("blob_sha"),
        )
        batch_candidates.append(
            StoryCandidate(
                document_id=item.id,
                story_cluster_id=cluster_id,
                event_time=evt_time,
                fingerprint=fp,
            )
        )
        rows.append(
            {
                **item.row,
                "source_id": sources[item.legacy.source_id],
                "story_cluster_id": cluster_id,
            }
        )

    stmt = insert(Document)
    text_recovered = Document.clean_text.is_(None) & stmt.excluded.clean_text.is_not(None)
    text_changed = (
        Document.text_sha256.is_not(None)
        & stmt.excluded.text_sha256.is_not(None)
        & (Document.text_sha256 != stmt.excluded.text_sha256)
    )
    conn.execute(
        stmt.on_conflict_do_update(
            index_elements=[Document.id],
            set_={
                "source_id": stmt.excluded.source_id,
                "blob_sha": func.coalesce(stmt.excluded.blob_sha, Document.blob_sha),
                "url": stmt.excluded.url,
                "title": stmt.excluded.title,
                "lang": stmt.excluded.lang,
                "authors": stmt.excluded.authors,
                "doc_type": stmt.excluded.doc_type,
                "published_at": stmt.excluded.published_at,
                "published_at_confidence": stmt.excluded.published_at_confidence,
                "published_at_tz": stmt.excluded.published_at_tz,
                "first_seen_at": stmt.excluded.first_seen_at,
                "ingested_at": stmt.excluded.ingested_at,
                "available_at": case(
                    (
                        # The row and chunks hold only the current text, so a revision
                        # must not be searchable in the previous version's time window.
                        text_recovered | text_changed,
                        func.greatest(Document.available_at, stmt.excluded.ingested_at),
                    ),
                    else_=Document.available_at,
                ),
                "edited_at": case(
                    (
                        text_changed,
                        func.coalesce(stmt.excluded.edited_at, stmt.excluded.ingested_at),
                    ),
                    else_=func.coalesce(stmt.excluded.edited_at, Document.edited_at),
                ),
                "forward_origin_at": func.coalesce(
                    stmt.excluded.forward_origin_at, Document.forward_origin_at
                ),
                "content_version": case(
                    (text_changed, Document.content_version + 1),
                    else_=Document.content_version,
                ),
                "story_cluster_id": stmt.excluded.story_cluster_id,
                # a re-import without readable text must not erase text imported earlier
                "text_sha256": func.coalesce(stmt.excluded.text_sha256, Document.text_sha256),
                "clean_text": func.coalesce(stmt.excluded.clean_text, Document.clean_text),
                "meta": Document.meta.op("||")(stmt.excluded.meta),
                "updated_at": func.now(),
            },
        ),
        rows,
    )

    chunks_written = sync_document_chunks_batch(
        conn, [(item.id, item.chunks) for item in items if item.manages_chunks]
    )
    return len(blobs), chunks_written


@heavy
def import_legacy(
    engine: Engine,
    duckdb_path: Path,
    archive_root: Path,
    *,
    since: datetime | None = None,
    config_dir: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress: Progress | None = None,
    now: datetime | None = None,
) -> ImportStats:
    """Import the trading-bot research archive.

    The DuckDB clone is opened read-only and blobs are only referenced by URI under
    ``archive_root``. Every batch is its own transaction and a document's id is derived from
    ``(source_id, content_hash)``, so a re-run (or a run resumed after a crash) skips what
    is already imported and unchanged and rewrites nothing twice.
    """
    emit: Progress = progress or (lambda _message: None)
    now = as_utc(now) if now else datetime.now(UTC)
    since = since or datetime(1900, 1, 1)
    stats = ImportStats()
    config: LegacyConfig = load_config(config_dir)
    stats.warnings.extend(config.warnings)
    for warning in config.warnings:
        emit(f"warning: {warning}")

    with open_clone(duckdb_path) as clone:
        total = clone.count(since)
        stats.orphan_processed = clone.orphan_processed_count()
        if stats.orphan_processed:
            message = (
                f"{stats.orphan_processed} processed records have no research_documents row "
                "and are not imported"
            )
            stats.warnings.append(message)
            emit(f"warning: {message}")

        clone_rows = clone.source_rows()
        facts = clone.source_facts()
        infos = [
            infer_source(sid, config, clone_rows.get(sid), *facts.get(sid, ([], [])))
            for sid in clone.source_ids(since)
        ]
        sources = _upsert_sources(engine, infos)
        stats.sources = len(sources)
        languages = {info.slug: info.config.get("language") for info in infos}
        emit(f"{len(sources)} sources, {total} documents to consider (since {since:%Y-%m-%d})")

        for batch in clone.documents(since, batch_size):
            _import_batch(engine, batch, archive_root, now, sources, languages, stats)
            stats.documents_seen += len(batch)
            emit(f"{stats.documents_seen}/{total} documents: {stats.summary()}")
    emit(f"done: {stats.summary()}")
    return stats


def _import_batch(
    engine: Engine,
    batch: list[LegacyDocument],
    archive_root: Path,
    now: datetime,
    sources: dict[str, uuid.UUID],
    languages: dict[str, str | None],
    stats: ImportStats,
) -> None:
    items: list[MappedDocument] = []
    for doc in batch:
        try:
            items.append(
                map_document(
                    doc,
                    archive_root=archive_root,
                    now=now,
                    source_language=languages.get(doc.source_id),
                )
            )
        except Exception as exc:  # one unmappable document must not stop the batch
            stats.documents_failed += 1
            stats.errors.append(
                f"{doc.source_id}/{doc.content_hash}: cannot map ({type(exc).__name__}: {exc})"
            )
    if not items:
        return
    with engine.begin() as conn:
        previous = _previous(conn, [item.id for item in items])
    todo: list[MappedDocument] = []
    for item in items:
        fingerprint, text_state = previous.get(item.id, (None, None))
        # an import made while the parsed files were unreachable is redone once they are
        done = fingerprint == item.fingerprint and text_state != "missing"
        if done:
            stats.documents_unchanged += 1
        else:
            todo.append(item)
    if not todo:
        return
    try:
        with engine.begin() as conn:
            blobs, chunks = _write(conn, todo, sources)
        written = todo
    except DBAPIError as exc:
        # isolate the offending document(s) instead of failing the whole batch
        stats.warnings.append(f"batch failed ({type(exc).__name__}); retrying one by one")
        written = []
        blobs = chunks = 0
        for item in todo:
            try:
                with engine.begin() as conn:
                    b, c = _write(conn, [item], sources)
            except DBAPIError as item_exc:
                stats.documents_failed += 1
                stats.errors.append(
                    f"{item.legacy.source_id}/{item.legacy.content_hash}: "
                    f"{str(item_exc.orig).splitlines()[0] if item_exc.orig else item_exc}"
                )
                continue
            written.append(item)
            blobs += b
            chunks += c
    stats.documents_imported += len(written)
    stats.blobs += blobs
    stats.chunks += chunks
    for item in written:
        stats.chunks_unlocated += item.chunks_unlocated
        stats.dates_rejected += item.rejected_dates
        stats.documents_without_text += item.row["clean_text"] is None


__all__ = ["DEFAULT_BATCH_SIZE", "ImportStats", "import_legacy"]
