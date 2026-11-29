"""Shared Q1a document persistence for native and public-preview Telegram posts."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import Engine, or_, select, text

from mi.collectors.blobs import BlobStore
from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster, story_fingerprint
from mi.core.doc_time import append_revision, build_revision_entry
from mi.core.ids import sha256_text
from mi.db.engine import session_factory
from mi.db.models import Document, PublishedAtConfidence

if TYPE_CHECKING:
    from mi.collectors.sources import SourceRef
    from mi.collectors.telegram.collector import NormalizedTelegramPost, TelegramConfig


_PUBLISHED_AT_MIN = datetime(1900, 1, 1, tzinfo=UTC)
_PUBLISHED_AT_SLACK = timedelta(days=2)
_MAX_REVISIONS = 50


def store_telegram_post(
    engine: Engine,
    source: SourceRef,
    blobs: BlobStore,
    config: TelegramConfig,
    post: NormalizedTelegramPost,
    *,
    now: datetime,
    is_backfill: bool,
    confidence_override: PublishedAtConfidence | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Persist one post and return new/updated/unchanged without touching traversal cursors."""
    from mi.collectors.telegram.collector import render_telegram_html

    post_id_str = str(post.post_id)
    html_bytes = render_telegram_html(post, config.language)
    text_sha = sha256_text(post.clean_text)

    with session_factory(engine)() as session, session.begin():
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
            {"k": f"mi.collect.telegram:{source.id}:{post_id_str}"},
        )
        blob_sha = blobs.put(session, html_bytes, "text/html")
        existing = session.scalars(
            select(Document).where(
                Document.source_id == source.id,
                or_(
                    Document.meta["external_id"].astext == post_id_str,
                    Document.url == post.url,
                ),
            )
        ).first()

        first_seen_at = existing.first_seen_at if existing is not None else now
        upper_bound = min(now, first_seen_at) + _PUBLISHED_AT_SLACK
        if _PUBLISHED_AT_MIN <= post.published_at <= upper_bound:
            published_at: datetime | None = post.published_at
            confidence = (
                PublishedAtConfidence.MEDIUM
                if post.published_at_date_only
                else PublishedAtConfidence.HIGH
            )
            published_at_tz: str | None = post.published_at_tz
        else:
            published_at = None
            confidence = PublishedAtConfidence.UNKNOWN
            published_at_tz = None

        if confidence_override == PublishedAtConfidence.UNKNOWN:
            published_at = None
            confidence = PublishedAtConfidence.UNKNOWN
            published_at_tz = None
        elif confidence_override is not None and published_at is not None:
            confidence = confidence_override

        fp = story_fingerprint(post.title, post.clean_text, blob_sha=blob_sha)
        meta: dict[str, Any] = {
            "collector": "telegram",
            "untrusted_content": True,
            "license_class": source.license_class.value,
            "channel": config.channel,
            "external_id": post_id_str,
            "published_at_raw": post.published_at.astimezone(UTC).isoformat(),
            "story_cluster": fp.to_meta(),
        }
        if metadata:
            meta.update(metadata)
        if post.views is not None:
            meta["views"] = post.views
        if post.edited_at is not None:
            meta["edit_date"] = post.edited_at.astimezone(UTC).isoformat()
        if post.forward_origin is not None:
            meta["forward_origin"] = post.forward_origin
        if post.published_at_date_only:
            meta["published_at_date_only"] = True
        if is_backfill:
            meta["backfill"] = True

        if existing is None:
            cluster_id = assign_story_cluster(
                session,
                title=post.title,
                clean_text=post.clean_text,
                published_at=published_at,
                forward_origin_at=post.forward_origin_at,
                first_seen_at=first_seen_at,
                ingested_at=now,
                blob_sha=blob_sha,
            )
            doc = Document(
                source_id=source.id,
                blob_sha=blob_sha,
                url=post.url,
                title=post.title,
                lang=config.language,
                authors=list(config.authors),
                doc_type="post",
                published_at=published_at,
                published_at_confidence=confidence,
                published_at_tz=published_at_tz,
                first_seen_at=first_seen_at,
                ingested_at=now,
                available_at=now,
                edited_at=post.edited_at,
                forward_origin_at=post.forward_origin_at,
                content_version=1,
                story_cluster_id=cluster_id,
                text_sha256=text_sha,
                clean_text=post.clean_text,
                backfill=is_backfill,
                meta=meta,
            )
            session.add(doc)
            session.flush()
            sync_document_chunks(session, doc.id, post.clean_text)
            outcome = "new"
        elif existing.blob_sha != blob_sha:
            prev_version = int(existing.content_version or 1)
            previous_blobs = [
                *existing.meta.get("previous_blob_shas", []),
                existing.blob_sha,
            ]
            rev_entry = build_revision_entry(
                version=prev_version,
                blob_sha=existing.blob_sha,
                text_sha256=existing.text_sha256,
                superseded_at=now,
                published_at=existing.published_at,
                edited_at=existing.edited_at,
                ingested_at=existing.ingested_at,
            )
            revisions = append_revision(
                existing.meta.get("revisions"),
                rev_entry,
                max_revisions=_MAX_REVISIONS,
            )
            cluster_id = assign_story_cluster(
                session,
                title=post.title,
                clean_text=post.clean_text,
                published_at=published_at or existing.published_at,
                forward_origin_at=post.forward_origin_at or existing.forward_origin_at,
                first_seen_at=existing.first_seen_at,
                ingested_at=now,
                blob_sha=blob_sha,
                exclude_doc_id=existing.id,
            )
            existing.blob_sha = blob_sha
            existing.url = post.url
            existing.title = post.title
            existing.lang = config.language or existing.lang
            if config.authors:
                existing.authors = list(config.authors)
            if published_at is not None:
                existing.published_at = published_at
                existing.published_at_confidence = confidence
                existing.published_at_tz = published_at_tz
            existing.edited_at = post.edited_at or now
            if post.forward_origin_at is not None:
                existing.forward_origin_at = post.forward_origin_at
            existing.ingested_at = now
            existing.available_at = max(existing.available_at, now)
            existing.content_version = prev_version + 1
            existing.story_cluster_id = cluster_id
            existing.text_sha256 = text_sha
            existing.clean_text = post.clean_text
            existing.meta = {
                **existing.meta,
                **meta,
                "previous_blob_shas": [p for p in previous_blobs if p],
                "revisions": revisions,
            }
            session.flush()
            sync_document_chunks(session, existing.id, post.clean_text)
            outcome = "updated"
        else:
            # Same text/blob; refresh mutable post metadata (views, edit_date, forward_origin).
            updated_meta = {**existing.meta, **meta}
            if existing.meta.get("revisions"):
                updated_meta["revisions"] = existing.meta["revisions"]
            if existing.meta.get("previous_blob_shas"):
                updated_meta["previous_blob_shas"] = existing.meta["previous_blob_shas"]
            existing.meta = updated_meta
            if post.edited_at is not None and existing.edited_at is None:
                existing.edited_at = post.edited_at
            if post.forward_origin_at is not None and existing.forward_origin_at is None:
                existing.forward_origin_at = post.forward_origin_at
            outcome = "unchanged"
    return outcome
