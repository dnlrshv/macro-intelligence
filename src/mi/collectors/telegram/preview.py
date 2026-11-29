"""Public Telegram channel collector over ``https://t.me/s/<channel>`` web previews.

Used for ``collect.telegram`` jobs configured with ``public_http`` access. Native MTProto
collection remains in :mod:`mi.collectors.telegram.collector`. Each text post across the channel preview pages is normalised with the same deterministic
HTML layout and ``external_id`` deduplication as :mod:`mi.importers.custom`, stored content-addressed
via :class:`mi.collectors.blobs.BlobStore`, and recorded in ``source_coverage``.

Pages are read by :mod:`mi.collectors.telegram.tme_preview`. The paced, resumable full-history
walk that reuses this module's page storage lives in :mod:`mi.collectors.telegram.history`.
"""

from __future__ import annotations

import html
import logging
import re
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from sqlalchemy import Engine, or_, select, text
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.challenge import BotChallengeError
from mi.collectors.coverage import (
    STATUS_BLOCKED,
    STATUS_ERROR,
    STATUS_OK,
    VisitOutcome,
    record_visit,
)
from mi.collectors.fetchers import build_fetcher
from mi.collectors.http import Fetcher
from mi.collectors.redact import redact_text, redact_url
from mi.collectors.sources import CrawlConfig, SourceConfigError, SourceRef
from mi.collectors.telegram.collector import NormalizedTelegramPost, TelegramConfig
from mi.collectors.telegram.storage import store_telegram_post
from mi.collectors.telegram.tme_preview import (
    PreviewMessage,
    has_channel_chrome,
    page_post_ids,
    parse_preview_messages,
)
from mi.collectors.web import MAX_ERROR_CHARS, CollectResult, VisitStats
from mi.core.doc_time import parse_timestamp_with_provenance, resolve_publisher_timezone
from mi.core.ids import sha256_bytes, sha256_text
from mi.db.engine import session_factory
from mi.db.events import record_event
from mi.db.models import Document, Event, PublishedAtConfidence
from mi.db.queue import LeaseLost
from mi.importers.custom import (
    TITLE_MAX_CHARS,
    ArchivePost,
    render_html,
)
from mi.ops.window import allowed

log = logging.getLogger(__name__)

_CHANNEL_RE = re.compile(r"^[A-Za-z0-9_]{3,64}$")
_TELEGRAM_HOSTS = frozenset({"t.me", "www.t.me", "telegram.me", "www.telegram.me"})
_PUBLISHED_AT_MIN = datetime(1900, 1, 1, tzinfo=UTC)
_PUBLISHED_AT_SLACK = timedelta(days=2)
_MAX_REVISIONS = 50
# Revisit the last 20 message IDs for edits; this is an ID window, not a document/page cap.
_EDIT_LOOKBACK_IDS = 20
_CURSOR_EVENT = "collector.telegram.completed"


def _completed_id(session: Session, entity: str) -> int:
    value = session.scalar(
        select(Event.payload["high_id"].astext)
        .where(
            Event.kind == _CURSOR_EVENT,
            Event.entity_type == "telegram_preview",
            Event.entity_id == entity,
        )
        .order_by(Event.id.desc())
        .limit(1)
    )
    return int(value or 0)


def _page_ids(raw_html: str, channel: str) -> list[int]:
    return page_post_ids(raw_html, channel)


def frontier_entity(source: SourceRef, channel: str, fetch_url: str) -> str:
    """Entity id of the ``collector.telegram.completed`` frontier event for this channel."""
    return f"{source.id}:{channel.lower()}:{sha256_text(fetch_url)}"


def record_completed_frontier(engine: Engine, source: SourceRef, entity: str, high_id: int) -> None:
    """Record that every post up to ``high_id`` is stored; never regress an earlier frontier."""
    with session_factory(engine)() as session, session.begin():
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
            {"k": f"mi.import.jsonl:{source.id}"},
        )
        record_event(
            session,
            _CURSOR_EVENT,
            entity_type="telegram_preview",
            entity_id=entity,
            actor="collector.telegram",
            payload={"high_id": max(high_id, _completed_id(session, entity))},
        )


class _TelegramFeedError(RuntimeError):
    """The fetched page is not a readable Telegram channel preview."""


def resolve_telegram_target(ref: SourceRef) -> tuple[str, str]:
    """Return ``(channel, fetch_url)`` for ``ref`` or raise :class:`SourceConfigError`."""
    raw_channel = ref.config.get("channel")
    channel: str | None = None
    if raw_channel is not None and str(raw_channel).strip():
        candidate = str(raw_channel).strip().lstrip("@")
        if not _CHANNEL_RE.match(candidate):
            raise SourceConfigError(f"invalid telegram channel {raw_channel!r}")
        channel = candidate
    elif ref.url:
        parts = urlsplit(ref.url)
        path = parts.path
        candidate = (
            path.removeprefix("/s/").strip("/") if path.startswith("/s/") else path.strip("/")
        )
        if not _CHANNEL_RE.match(candidate):
            raise SourceConfigError(
                f"cannot determine telegram channel from url {redact_url(ref.url)!r}"
            )
        channel = candidate
    else:
        raise SourceConfigError("telegram source requires config.channel or a channel url")

    if ref.url:
        parts = urlsplit(ref.url)
        host = (parts.hostname or "").lower()
        if host in _TELEGRAM_HOSTS and not parts.path.startswith("/s/"):
            fetch_url = f"https://t.me/s/{channel}"
        else:
            fetch_url = ref.url
    else:
        fetch_url = f"https://t.me/s/{channel}"
    return channel, fetch_url


def _published_at(
    raw_dt: str | None, started: datetime, default_tz: str | None = None
) -> tuple[datetime | None, PublishedAtConfidence]:
    if not raw_dt:
        return None, PublishedAtConfidence.UNKNOWN
    parsed = parse_timestamp_with_provenance(raw_dt, default_tz=default_tz)
    if parsed is None or not (_PUBLISHED_AT_MIN <= parsed.value <= started + _PUBLISHED_AT_SLACK):
        return None, PublishedAtConfidence.UNKNOWN
    confidence = PublishedAtConfidence.MEDIUM if parsed.date_only else PublishedAtConfidence.HIGH
    return parsed.value, confidence


def parse_preview_page(
    raw_html: str,
    channel: str,
    *,
    requested_url: str,
    final_url: str,
) -> list[PreviewMessage]:
    """Every post of a ``t.me/s/<channel>`` page (media-only included), or raise if the page is
    not a readable channel preview."""
    req_host = (urlsplit(requested_url).hostname or "").lower()
    if req_host in _TELEGRAM_HOSTS and not urlsplit(final_url).path.startswith("/s/"):
        raise _TelegramFeedError(
            f"telegram web preview redirected off /s/ for @{channel} (private or unavailable)"
        )
    soup = BeautifulSoup(raw_html, "lxml")
    if soup.select_one("[data-post]") is None and not has_channel_chrome(soup):
        raise _TelegramFeedError(f"telegram web preview feed not found for @{channel}")
    return parse_preview_messages(soup, channel, base_url=f"https://t.me/s/{channel}")


def archive_post(
    message: PreviewMessage,
    channel: str,
    *,
    started: datetime,
    default_tz: str | None = None,
) -> tuple[ArchivePost, PublishedAtConfidence, str | None]:
    """One text post as the importer-shaped record the shared storage path expects."""
    lines = message.text.splitlines()
    published_at, confidence = _published_at(message.datetime_raw, started, default_tz)
    post = ArchivePost(
        post_id=str(message.post_id),
        published_at=published_at or started,
        title=lines[0][:TITLE_MAX_CHARS],
        body_html="\n".join(f"<p>{html.escape(line)}</p>" for line in lines),
        clean_text="\n".join(lines),
        source_url=f"https://t.me/{channel}/{message.post_id}",
        metadata=message.metadata(),
    )
    return post, confidence, message.datetime_raw


def parse_channel_posts(
    raw_html: str,
    channel: str,
    *,
    requested_url: str,
    final_url: str,
    started: datetime,
    default_tz: str | None = None,
) -> list[tuple[ArchivePost, PublishedAtConfidence, str | None]]:
    """Extract the text posts from a ``t.me/s/<channel>`` HTML document.

    Media-only posts have no text to store and are left out (see :func:`parse_preview_page`)."""
    return [
        archive_post(message, channel, started=started, default_tz=default_tz)
        for message in parse_preview_page(
            raw_html, channel, requested_url=requested_url, final_url=final_url
        )
        if message.has_text
    ]


def _previous_page_url(raw_html: str, page_url: str, *, end_ok: bool = True) -> str | None:
    """Follow the preview's older-page cursor, never a link embedded in a post.

    Pages below the newest also carry a newer-page link (``?after=<id>``, no ``before``); it is
    not a cursor. A page with only that link is the channel's first page, or a page whose
    older-page link went missing: callers that cannot tell (``end_ok=False``) get an error
    instead of ``None``, so a gap is never mistaken for the end of history."""
    soup = BeautifulSoup(raw_html, "lxml")
    newer_only = False
    for link in soup.select("a.tme_messages_more[href]"):
        if link.find_parent(attrs={"data-post": True}) is not None:
            continue
        target = urljoin(page_url, str(link["href"]))
        query = parse_qs(urlsplit(target).query)
        if "after" in query and "before" not in query:
            newer_only = True
            continue
        current, older = urlsplit(page_url), urlsplit(target)
        if (older.scheme, older.netloc, older.path) != (
            current.scheme,
            current.netloc,
            current.path,
        ):
            raise _TelegramFeedError("telegram pagination left the channel preview")
        before = parse_qs(older.query).get("before", [])
        previous = parse_qs(current.query).get("before", [])
        if (
            len(before) != 1
            or not before[0].isdigit()
            or int(before[0]) <= 0
            or (previous and int(before[0]) >= int(previous[0]))
        ):
            raise _TelegramFeedError("telegram pagination cursor did not move to older posts")
        return target
    if newer_only and not end_ok:
        raise _TelegramFeedError("telegram pagination has only a newer-page link")
    return None


@dataclass(frozen=True)
class PreviewTarget:
    """What storing a channel's posts needs besides the posts themselves."""

    channel: str
    access_mode: str  # the source's configured mode, recorded in document meta
    language: str | None
    authors: tuple[str, ...]
    publisher_tz: str | None

    @classmethod
    def for_source(cls, source: SourceRef, channel: str, crawl_cfg: CrawlConfig) -> PreviewTarget:
        return cls(
            channel=channel,
            access_mode=str(source.config.get("access_mode") or "public_http"),
            language=crawl_cfg.language,
            authors=tuple(str(a) for a in (source.config.get("authors") or [])),
            publisher_tz=resolve_publisher_timezone(source.slug, source.config),
        )


def store_page_posts(
    engine: Engine,
    source: SourceRef,
    blobs: BlobStore,
    target: PreviewTarget,
    parsed_posts: list[tuple[ArchivePost, PublishedAtConfidence, str | None]],
    *,
    now: datetime,
    is_backfill: bool,
    stats: VisitStats,
    heartbeat: Callable[[], None] = lambda: None,
) -> None:
    """Store one preview page's text posts (each in its own transaction) and count outcomes.

    ``now`` becomes ``first_seen_at`` / ``ingested_at`` / ``available_at`` of new documents."""
    by_ext_id: dict[str, Document] = {}
    by_url: dict[str, Document] = {}
    # Load only this page's documents, not the channel's entire history.
    if parsed_posts:
        with session_factory(engine)() as session:
            for existing_doc in session.scalars(
                select(Document).where(
                    Document.source_id == source.id,
                    or_(
                        Document.meta["external_id"].astext.in_(
                            [p.post_id for p, _, _ in parsed_posts]
                        ),
                        Document.url.in_([p.source_url for p, _, _ in parsed_posts]),
                    ),
                )
            ):
                ext = (existing_doc.meta or {}).get("external_id")
                if isinstance(ext, str) and ext:
                    by_ext_id[ext] = existing_doc
                if existing_doc.url:
                    by_url[existing_doc.url] = existing_doc

    config = TelegramConfig(
        channel=target.channel,
        access_mode=target.access_mode,
        language=target.language,
        authors=target.authors,
    )
    for post, confidence, raw_iso in parsed_posts:
        heartbeat()
        rendered = render_html(post, target.language)
        blob_sha = sha256_bytes(rendered)
        doc = by_ext_id.get(post.post_id) or by_url.get(post.source_url)
        stats.documents_seen += 1
        if doc is not None and doc.blob_sha == blob_sha:
            stats.documents_unchanged += 1
            continue
        parsed_time = (
            parse_timestamp_with_provenance(raw_iso, default_tz=target.publisher_tz)
            if raw_iso
            else None
        )
        views = post.metadata.get("views")
        forward = post.metadata.get("forward_origin")
        normalized = NormalizedTelegramPost(
            post_id=int(post.post_id),
            published_at=post.published_at,
            published_at_tz=parsed_time.tz_provenance if parsed_time else None,
            published_at_date_only=parsed_time.date_only if parsed_time else False,
            title=post.title,
            clean_text=post.clean_text,
            body_html=post.body_html,
            url=post.source_url,
            views=views if isinstance(views, int) else None,
            # The preview shows neither an edit time nor a forward time: none is invented.
            forward_origin=forward if isinstance(forward, dict) else None,
        )
        outcome = store_telegram_post(
            engine,
            source,
            blobs,
            config,
            normalized,
            now=now,
            is_backfill=is_backfill,
            confidence_override=confidence,
            metadata={
                "format": "telegram",
                "access_mode": target.access_mode,
                "published_at_raw": raw_iso,
                **post.metadata,
            },
        )
        if outcome == "new":
            stats.documents_new += 1
        elif outcome == "updated":
            stats.documents_updated += 1
        else:
            stats.documents_unchanged += 1


def _collect_telegram_source(
    engine: Engine,
    source: SourceRef,
    blobs: BlobStore,
    *,
    client: Fetcher | None = None,
    now: Callable[[], datetime] | None = None,
    progress: Callable[[], None] | None = None,
) -> CollectResult:
    """Collect recent public posts for a Telegram channel source and record coverage."""
    clock = now or (lambda: datetime.now(UTC))
    heartbeat = progress or (lambda: None)
    started = clock()
    stats = VisitStats()
    error: str | None = None
    blocked = False
    owns_client = client is None
    active_client = client
    frontier_complete = True

    try:
        channel, fetch_url = resolve_telegram_target(source)
        raw_mode = str(source.config.get("access_mode") or "public_http")
        effective_mode = "public_http" if raw_mode == "telegram_mtproto" else raw_mode
        effective_cfg_dict = {**source.config, "access_mode": effective_mode}
        crawl_cfg = CrawlConfig.from_config(effective_cfg_dict, fetch_url)
        stats.secrets = tuple(v for v in crawl_cfg.headers.values() if v)
        effective_ref = replace(source, url=fetch_url, config=effective_cfg_dict)
        if active_client is None:
            active_client = build_fetcher(crawl_cfg, effective_ref, blobs.data_root)

        # A completed frontier is independent of documents saved by an interrupted run.
        # Never infer it from MAX(document.external_id): traversal is newest-first.
        entity = frontier_entity(source, channel, fetch_url)
        with session_factory(engine)() as session:
            completed = _completed_id(session, entity)
        cutoff = max(0, completed - _EDIT_LOOKBACK_IDS)
        high_id = completed
        target = PreviewTarget.for_source(source, channel, crawl_cfg)
        publisher_tz = target.publisher_tz
        seen_post_ids: set[str] = set()
        seen_pages: set[str] = set()
        page_url: str | None = fetch_url
        while page_url is not None:
            if page_url in seen_pages:
                raise _TelegramFeedError("telegram pagination repeated a preview page")
            seen_pages.add(page_url)
            heartbeat()
            response = active_client.get(page_url, discover=True)
            stats.pages_fetched += 1
            heartbeat()
            parsed_posts = []
            for parsed in parse_channel_posts(
                response.text,
                channel,
                requested_url=page_url,
                final_url=response.final_url,
                started=started,
                default_tz=publisher_tz,
            ):
                if int(parsed[0].post_id) > cutoff and parsed[0].post_id not in seen_post_ids:
                    seen_post_ids.add(parsed[0].post_id)
                    parsed_posts.append(parsed)
            page_ids = _page_ids(response.text, channel)
            high_id = max(high_id, max(page_ids, default=0))
            # Validate the cursor even on the last page we intend to visit. A page with only a
            # newer-page link ends the visit only where the frontier/lookback is reached anyway.
            older_url = _previous_page_url(
                response.text,
                response.final_url,
                end_ok=min(page_ids, default=cutoff + 2) <= cutoff + 1,
            )
            if older_url and int(parse_qs(urlsplit(older_url).query)["before"][0]) <= cutoff + 1:
                older_url = None

            store_page_posts(
                engine,
                source,
                blobs,
                target,
                parsed_posts,
                now=started,
                is_backfill=False,
                stats=stats,
                heartbeat=heartbeat,
            )
            if not allowed() and older_url is not None:
                # Daytime only captures the latest page. Retain the completed frontier
                # so the next night traverses every intervening page without losing posts.
                frontier_complete = False
                break
            page_url = older_url

        # All pages above the old frontier/lookback have committed. Only now may a retry
        # stop at the new frontier. Concurrent successful runs must not regress it.
        if frontier_complete:
            heartbeat()
            record_completed_frontier(engine, source, entity, high_id)
    except LeaseLost:
        raise
    except SourceConfigError as exc:
        error = redact_text(f"config: {exc}", stats.secrets)
    except BotChallengeError as exc:
        if str(source.config.get("access_mode") or "") == "authenticated_manual":
            blocked = True
        error = redact_text(str(exc), stats.secrets)[:MAX_ERROR_CHARS]
    except (_TelegramFeedError, httpx.HTTPError) as exc:
        error = redact_text(str(exc), stats.secrets)[:MAX_ERROR_CHARS]
    except Exception as exc:
        log.error(
            "telegram visit of %s failed\n%s",
            source.slug,
            redact_text("".join(traceback.format_exception(exc)), stats.secrets),
        )
        error = redact_text(f"{type(exc).__name__}: {exc}", stats.secrets)[:MAX_ERROR_CHARS]
    finally:
        if owns_client and active_client is not None:
            active_client.close()

    finished = clock()
    if blocked:
        status = STATUS_BLOCKED
    elif error is not None:
        status = STATUS_ERROR
    else:
        status = STATUS_OK
    record_visit(
        engine,
        source.id,
        VisitOutcome(
            status=status,
            started_at=started,
            finished_at=finished,
            pages_fetched=stats.pages_fetched,
            not_modified=stats.not_modified,
            documents_seen=stats.documents_seen,
            documents_new=stats.documents_new,
            error=error,
        ),
    )
    return CollectResult(source.slug, status, started, finished, stats, error)


def collect_telegram_source(
    engine: Engine,
    source: SourceRef,
    blobs: BlobStore,
    *,
    client: Fetcher | None = None,
    now: Callable[[], datetime] | None = None,
    progress: Callable[[], None] | None = None,
) -> CollectResult:
    from mi.ops.window import collector_work

    with collector_work(engine, source, "telegram"):
        return _collect_telegram_source(
            engine, source, blobs, client=client, now=now, progress=progress
        )
