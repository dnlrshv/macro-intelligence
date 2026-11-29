"""Durable day checkpoints and point-in-time documents for archive listings."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx
from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mi.backfill.enumerators import ENUMERATORS, Enumerator, ItemUnavailable, Listed, ListingItem
from mi.backfill.listing_http import host_interval
from mi.collectors.blobs import BlobStore
from mi.collectors.document_identity import DocumentUrlIndex
from mi.collectors.http import (
    ARCHIVE_ITEM_UNAVAILABLE_STATUSES,
    Fetcher,
    HttpResponse,
    SourceFetchStopped,
)
from mi.collectors.lang import ingestion_lang
from mi.collectors.parse import ParsedDocument, clamp_published, clean_line, clean_text, parse_html
from mi.collectors.sources import SourceRef
from mi.collectors.urls import canonical_url
from mi.collectors.web import _jsonb_safe
from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster
from mi.core.doc_time import (
    append_revision,
    build_revision_entry,
    resolve_publisher_timezone,
)
from mi.core.ids import sha256_bytes, sha256_text
from mi.db.models import BackfillRange, Document, PublishedAtConfidence

DAY_MANIFEST = "listing_v1"
NEXT_DAY = "listing_next_day"


@dataclass(frozen=True)
class ListingConfig:
    key: str
    params: dict[str, Any]
    fetch_article: str
    store_locked_body: bool
    categories: frozenset[str]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ListingConfig:
        key = config.get("enumerator")
        if not isinstance(key, str) or key not in ENUMERATORS:
            raise ValueError("backfill.enumerator must name a registered listing enumerator")
        params = config.get("params", {})
        filters = config.get("filter", {})
        if not isinstance(params, dict) or not isinstance(filters, dict):
            raise ValueError("backfill.params and backfill.filter must be objects")
        fetch = config.get("fetch_article", "never" if key == "iss_sitenews" else "always")
        if fetch not in ("always", "if_no_body", "never"):
            raise ValueError("backfill.fetch_article must be always, if_no_body or never")
        if key == "iss_sitenews" and fetch != "never":
            raise ValueError("iss_sitenews requires backfill.fetch_article=never")
        store_locked = config.get("store_locked_body", True)
        if not isinstance(store_locked, bool):
            raise ValueError("backfill.store_locked_body must be a boolean")
        categories = filters.get("categories", [])
        if not isinstance(categories, list) or not all(isinstance(cat, str) for cat in categories):
            raise ValueError("backfill.filter.categories must be a list of strings")
        host_interval(config)
        return cls(key, params, fetch, store_locked, frozenset(categories))


@dataclass
class ListingStats:
    days_done: int = 0
    days_skipped: int = 0
    documents_seen: int = 0
    documents_new: int = 0
    documents_updated: int = 0
    documents_unchanged: int = 0

    def summary(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class Publication:
    time: datetime | None
    confidence: PublishedAtConfidence
    timezone: str | None
    raw: str | None
    date_only: bool = False
    listing_disagreement: datetime | None = None
    edited: datetime | None = None


def reconcile_publication(
    item: ListingItem, article: ParsedDocument, *, now: datetime
) -> Publication:
    listing_time = clamp_published(item.published_at, now=now)
    article_time = clamp_published(article.published_at, now=now)
    precise_listing = listing_time is not None and item.precision in ("minute", "second")
    disagreement = (
        precise_listing
        and listing_time is not None
        and article_time is not None
        and not article.published_at_date_only
        and abs(listing_time - article_time) > timedelta(minutes=5)
    )
    edited = clamp_published(article.edited_at, now=now)
    if article_time is None or (edited is not None and edited <= article_time):
        edited = None

    if precise_listing and not disagreement:
        raw = item.raw.get("published_at")
        assert listing_time is not None
        return Publication(
            listing_time,
            PublishedAtConfidence.HIGH,
            item.published_at_tz,
            str(raw) if raw is not None else listing_time.isoformat(),
            edited=edited,
        )
    if article_time is not None:
        return Publication(
            article_time,
            PublishedAtConfidence.HIGH,
            article.published_at_tz,
            article.published_at_raw,
            article.published_at_date_only,
            listing_time if disagreement else None,
            edited,
        )
    return Publication(None, PublishedAtConfidence.UNKNOWN, None, None)


class ListingBackfill:
    def __init__(
        self,
        engine: Engine,
        source: SourceRef,
        blobs: BlobStore,
        client: Fetcher,
        *,
        progress: Callable[[], None],
        started_at: datetime | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        rescan_id: str | None = None,
    ) -> None:
        self.engine, self.source, self.blobs, self.client = engine, source, blobs, client
        self.progress, self.now = progress, now
        self.started_at = started_at or datetime.now(UTC)
        self.rescan_id = rescan_id
        self.config = ListingConfig.from_config(source.config["backfill"])
        self.enumerator: Enumerator = ENUMERATORS[self.config.key](source, self.config.params)
        self.timezone = resolve_publisher_timezone(source.slug, source.config)
        self.stats = ListingStats()
        self._url_index: DocumentUrlIndex | None = None

    def run(self, range_id: uuid.UUID, first: date, last: date) -> ListingStats:
        separate_parent = first != last
        with Session(self.engine) as session:
            parent = session.get(BackfillRange, range_id)
            assert parent is not None
            resume = parent.input_manifest.get(NEXT_DAY) if separate_parent else None
        start = max(first, date.fromisoformat(resume)) if resume else first
        if start > last:
            return self.stats
        for day, items in self.enumerator.day_batches(start, last, self.client):
            self.progress()
            self._day(range_id if separate_parent else None, day, items)
        return self.stats

    def _day(self, parent_id: uuid.UUID | None, day: date, listed: Sequence[Listed]) -> None:
        entries: dict[str, Listed] = {}
        for entry in listed:
            external_id = entry.item.external_id
            if external_id not in entries or (entries[external_id].error and not entry.error):
                entries[external_id] = entry
        ids = sorted(entries)
        digest = sha256_text(json.dumps(ids, ensure_ascii=False, separators=(",", ":")))
        selected = [
            value
            for value in ids
            if not self.config.categories
            or self.config.categories.intersection(entries[value].item.rubric)
        ]
        # Include the pre-fetch selection so a change in the category filter reopens the day.
        chosen_digest = sha256_text(json.dumps(selected, ensure_ascii=False, separators=(",", ":")))

        def all_details_invalid(skipped: dict[str, dict]) -> bool:
            return (
                self.config.key == "iss_sitenews"
                and bool(selected)
                and all(
                    skipped.get(external_id, {}).get("reason") == "invalid_detail"
                    for external_id in selected
                )
            )

        with Session(self.engine) as session, session.begin():
            session.execute(
                insert(BackfillRange)
                .values(source_id=self.source.id, date_from=day, date_to=day)
                .on_conflict_do_nothing(constraint="uq_backfill_source_range")
            )
            checkpoint = session.scalars(
                select(BackfillRange).filter_by(
                    source_id=self.source.id, date_from=day, date_to=day
                )
            ).one()
            checkpoint_id = checkpoint.id
            previous = checkpoint.input_manifest.get(DAY_MANIFEST, {})
            matches = (
                previous.get("sha256") == digest
                and previous.get("selected_sha256") == chosen_digest
            )
            rescan = self.rescan_id is not None and self.rescan_id != previous.get("rescan_id")
            skipped = {entry["id"]: entry for entry in previous.get("skipped", [])}
            retry_ids = previous.get("retry_ids") if matches else None
            retry_details = all_details_invalid(skipped)
            if matches and previous.get("complete") and not ((rescan and skipped) or retry_details):
                self._finish_day(session, checkpoint, previous, parent_id, day)
                self.stats.days_skipped += 1
                return
            cursor = previous.get("last_id_done") if matches else None
            if retry_details:
                # A day-wide schema failure must retry every detail after the source resumes.
                cursor = retry_ids = None
                skipped.clear()
            elif rescan and skipped:
                if matches and previous.get("complete"):
                    retry_ids = [external_id for external_id in selected if external_id in skipped]
                cursor = None
                skipped.clear()
            pending = selected[selected.index(cursor) + 1 :] if cursor in selected else selected
            pending = [
                external_id
                for external_id in pending
                if external_id not in skipped and (retry_ids is None or external_id in retry_ids)
            ]
            manifest = {
                "sha256": digest,
                "selected_sha256": chosen_digest,
                "last_id_done": cursor if cursor in selected else None,
                "complete": False,
                "skipped": list(skipped.values()),
            }
            if retry_ids is not None:
                manifest["retry_ids"] = retry_ids
            if rescan_id := self.rescan_id or previous.get("rescan_id"):
                manifest["rescan_id"] = rescan_id
            checkpoint.input_manifest = {**checkpoint.input_manifest, DAY_MANIFEST: manifest}
            checkpoint.documents_seen = len(ids)
            checkpoint.completed_at = None
            checkpoint.started_at = checkpoint.started_at or self.started_at
            if parent_id is not None:
                # The parent carries running state. This row remains resumable until done.
                checkpoint.state = "queued"
            existing_ids = dict(
                session.execute(
                    select(Document.meta["external_id"].astext, Document.id).where(
                        Document.source_id == self.source.id,
                        Document.meta["external_id"].astext.in_(pending),
                    )
                ).all()
            )
            if pending and self._url_index is None:
                self._url_index = DocumentUrlIndex(session, self.source.id)

        for external_id in pending:
            self.progress()
            entry = entries[external_id]
            article, raw = None, None
            unavailable = entry.error
            if unavailable is None:
                try:
                    article, raw = self._article(entry.item)
                except ItemUnavailable as exc:
                    unavailable = exc
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code not in ARCHIVE_ITEM_UNAVAILABLE_STATUSES:
                        raise
                    unavailable = ItemUnavailable(
                        f"http_{exc.response.status_code}",
                        exc.response.status_code,
                        str(exc.response.url),
                    )
            if unavailable:
                skipped[external_id] = _jsonb_safe(
                    {
                        "id": external_id,
                        "url": unavailable.url,
                        "reason": unavailable.reason,
                        "status": unavailable.status,
                    }
                )
            self.progress()
            with Session(self.engine) as session, session.begin():
                checkpoint = session.get(BackfillRange, checkpoint_id)
                assert checkpoint is not None
                outcome = None
                if not unavailable or (entry.item.title and entry.item.published_at is not None):
                    outcome = self._write(
                        session,
                        entry,
                        article,
                        raw,
                        existing_ids.get(external_id),
                        article_unavailable=unavailable is not None,
                    )
                if outcome == "new":
                    checkpoint.documents_new += 1
                manifest = {
                    **manifest,
                    "last_id_done": external_id,
                    "skipped": list(skipped.values()),
                }
                checkpoint.input_manifest = {**checkpoint.input_manifest, DAY_MANIFEST: manifest}
            self.stats.documents_seen += 1
            if outcome == "new":
                self.stats.documents_new += 1
            elif outcome == "updated":
                self.stats.documents_updated += 1
            elif outcome == "unchanged":
                self.stats.documents_unchanged += 1

        if all_details_invalid(skipped):
            raise SourceFetchStopped("invalid_detail", f"all ISS details for {day} are malformed")

        with Session(self.engine) as session, session.begin():
            checkpoint = session.get(BackfillRange, checkpoint_id)
            assert checkpoint is not None
            manifest.pop("retry_ids", None)
            if selected:
                manifest["last_id_done"] = selected[-1]
            self._finish_day(session, checkpoint, {**manifest, "complete": True}, parent_id, day)
        self.stats.days_done += 1

    def _finish_day(
        self,
        session: Session,
        checkpoint: BackfillRange,
        manifest: dict,
        parent_id: uuid.UUID | None,
        day: date,
    ) -> None:
        checkpoint.state = "done"
        checkpoint.completed_at = checkpoint.completed_at or self.now()
        checkpoint.input_manifest = {**checkpoint.input_manifest, DAY_MANIFEST: manifest}
        if parent_id is not None:
            parent = session.get(BackfillRange, parent_id)
            assert parent is not None
            parent.input_manifest = {
                **parent.input_manifest,
                NEXT_DAY: (day + timedelta(days=1)).isoformat(),
            }

    def _article(self, item: ListingItem) -> tuple[ParsedDocument | None, HttpResponse | None]:
        if item.paywalled and not self.config.store_locked_body:
            return ParsedDocument(text=None), None
        if result := self.enumerator.detail(item, self.client):
            return result
        fetch = self.config.fetch_article
        if fetch == "never" or (fetch == "if_no_body" and item.body):
            return ParsedDocument(text=None), None
        response = self.client.get(item.url)
        if response.content_type not in {"text/html", "application/xhtml+xml"}:
            raise ItemUnavailable(
                "unexpected_content_type", response.status_code, response.final_url
            )
        return None, response

    def _parse_article(
        self, item: ListingItem, response: HttpResponse, now: datetime
    ) -> ParsedDocument:
        charset = response.headers.get("content-type", "").partition("charset=")[2]
        return parse_html(
            response.content,
            url=response.final_url,
            now=now,
            header_charset=charset.split(";", 1)[0].strip(' "') or None,
            fallback_title=item.title,
            default_lang=self.source.config.get("language"),
            default_tz=self.timezone,
            body_selector=self.enumerator.body_selector,
            capture_article_metadata=True,
            publication_metadata_only=True,
        )

    def _write(
        self,
        session: Session,
        entry: Listed,
        article: ParsedDocument | None,
        raw: HttpResponse | None,
        existing_id: uuid.UUID | None,
        *,
        article_unavailable: bool,
    ) -> str:
        item = entry.item
        now = self.now()
        if article is None:
            article = self._parse_article(item, raw, now) if raw else ParsedDocument(text=None)
        url = canonical_url(raw.final_url if raw else item.url)
        assert self._url_index is not None
        doc = session.get(Document, existing_id) if existing_id else None
        if doc is None:
            doc = self._url_index.find(session, item.url) or self._url_index.find(session, url)
        if article_unavailable and doc is not None and not doc.meta.get("article_unavailable"):
            return "unchanged"  # A failed rescan cannot erase a previously collected body.
        title = clean_line(article.title or item.title)
        lead = clean_line(item.lead or article.lead)
        paywalled = item.paywalled if item.paywalled is not None else article.paywalled
        body = article.text or item.body
        if paywalled and not self.config.store_locked_body:
            body = None
            raw = None
        text = (
            None
            if article_unavailable
            else clean_text(body or "\n\n".join(filter(None, (title, lead)))) or None
        )
        text_hash = sha256_text(text) if text else None
        publication = reconcile_publication(item, article, now=now)
        listing_sha = self.blobs.put(
            session, entry.listing.content, entry.listing.content_type or None
        )
        meta = {
            "external_id": item.external_id,
            "format": "listing_v1",
            "enumerator": self.config.key,
            "rubric": list(dict.fromkeys([*item.rubric, *article.rubric])),
            "tags": list(dict.fromkeys([*item.tags, *article.tags])),
            "lead": lead,
            "paywalled": paywalled,
            "listing": item.raw,
            "listing_blob_sha": listing_sha,
            "canonical_url": url,
            "published_at_raw": publication.raw,
            "published_at_date_only": publication.date_only,
            "untrusted_content": True,
            "license_class": self.source.license_class.value,
            "backfill": True,
        }
        if publication.listing_disagreement is not None:
            meta["listing_published_at"] = publication.listing_disagreement.isoformat()
        if publication.timezone is not None:
            meta["published_at_tz"] = publication.timezone
        if article_unavailable:
            meta["article_unavailable"] = True
        meta = _jsonb_safe(meta)

        content = raw.content if raw else entry.listing.content
        mime = raw.content_type if raw else entry.listing.content_type
        content_sha = sha256_bytes(content) if raw else listing_sha
        same_article = raw is not None and doc is not None and doc.blob_sha == content_sha
        same_text = (
            doc is not None
            and doc.text_sha256 == text_hash
            and (not article_unavailable or doc.title == title)
        )
        if doc is not None and (same_article or same_text):
            # Serialization-only differences in article HTML are not new versions.
            if same_article and not self.blobs.path_for(content_sha).is_file():
                self.blobs.put(session, content, mime or None)
            if not doc.meta.get("external_id"):
                doc.meta = {**doc.meta, "external_id": item.external_id}
            return "unchanged"

        blob_sha = self.blobs.put(session, content, mime or None) if raw else listing_sha
        outcome = "new" if doc is None else "updated"
        if doc is None:
            doc = Document(source_id=self.source.id, first_seen_at=now, content_version=1)
            session.add(doc)
        else:
            meta["revisions"] = append_revision(
                doc.meta.get("revisions"),
                build_revision_entry(
                    version=doc.content_version,
                    blob_sha=doc.blob_sha,
                    text_sha256=doc.text_sha256,
                    superseded_at=now,
                    published_at=doc.published_at,
                    edited_at=doc.edited_at,
                    ingested_at=doc.ingested_at,
                ),
            )
            meta["previous_blob_shas"] = [
                *doc.meta.get("previous_blob_shas", []),
                *([doc.blob_sha] if doc.blob_sha else []),
            ]
            # Rebuild provenance for this version. Preserve unrelated metadata from an older row.
            doc.meta = {
                key: val
                for key, val in doc.meta.items()
                if key not in {"listing_published_at", "published_at_tz", "article_unavailable"}
            }
            doc.content_version += 1
        doc.blob_sha = blob_sha
        doc.url = url
        doc.title = title
        doc.lang = ingestion_lang(article.lang, text, self.source.config.get("language"))
        doc.authors = article.authors
        doc.doc_type = "news"
        doc.published_at = publication.time
        doc.published_at_confidence = publication.confidence
        doc.published_at_tz = publication.timezone
        doc.edited_at = publication.edited
        doc.ingested_at = now
        doc.available_at = max(doc.available_at, now) if outcome == "updated" else now
        doc.backfill = True
        doc.text_sha256 = text_hash
        doc.clean_text = text
        doc.meta = {**(doc.meta or {}), **meta}
        with session.no_autoflush:
            doc.story_cluster_id = assign_story_cluster(
                session,
                title=title,
                clean_text=text,
                published_at=publication.time,
                first_seen_at=doc.first_seen_at,
                ingested_at=now,
                # The fallback blob is a shared listing page, so it cannot identify this story.
                blob_sha=None if article_unavailable else blob_sha,
                exclude_doc_id=doc.id,
            )
        session.flush()
        sync_document_chunks(session, doc.id, text)
        self._url_index.add(doc.id, item.url, url)
        return outcome
