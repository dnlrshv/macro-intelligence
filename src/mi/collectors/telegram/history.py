"""Resumable full-history walk of a public Telegram channel over ``t.me/s`` previews.

No Telegram account is used: the walk pages the public web preview back from the newest post
to the channel's first one (``?before=<id>``), at a polite 2-5 s per page by default. It is a
manual, foreground job (``mi collect telegram-history <slug>``); sources made for it carry
``config.collector_kind = "telegram_history"``, which the scheduler does not run.

Checkpoints live in ``telegram_channel_state`` (one row per source), with the MTProto
collector's meaning of each column:

* ``backfill_floor_id``: the ``before`` cursor of the next older page. It is written after
  every page's posts have committed, so a run killed at any moment resumes there; a page cut
  short is fetched again and its stored posts dedupe as unchanged.
* ``last_message_id``: the newest post id the walk has seen (its starting point).
* ``backfill_completed_at``: set only once the first post is *confirmed*: a page without an
  older-page link committed and ``?before=<its lowest id>`` shows nothing older (see
  :meth:`_Walk._confirm_end`). Interrupted or stopped walks leave it ``NULL`` and say why in
  ``stop_reason``; once set, no later stop rewrites it.
* ``status``: ``error`` for a stop that needs attention (bot challenge, repeated HTTP failures,
  rate limiting, a cursor or page that does not move back, an unexpected exception);
  otherwise ``ok``.

Documents are stored with ``backfill = true``. Their ``published_at`` is the Telegram post time
and their ``available_at`` the time the page was stored, never earlier (point-in-time rule).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
from sqlalchemy import Connection, Engine, select, text
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.challenge import BotChallengeError
from mi.collectors.coverage import STATUS_ERROR, STATUS_OK, VisitOutcome, record_visit
from mi.collectors.fetchers import http_fetcher
from mi.collectors.http import Fetcher, HttpResponse, PoliteClient
from mi.collectors.redact import redact_text
from mi.collectors.sources import CrawlConfig, SourceConfigError, SourceRef
from mi.collectors.telegram.collector import (
    HISTORY_COLLECTOR_KIND,
    TELEGRAM_SOURCE_TYPE,
    telegram_error_detail,
)
from mi.collectors.telegram.preview import (
    _CURSOR_EVENT,
    PreviewTarget,
    _completed_id,
    _previous_page_url,
    _TelegramFeedError,
    archive_post,
    frontier_entity,
    parse_preview_page,
    resolve_telegram_target,
    store_page_posts,
)
from mi.collectors.telegram.tme_preview import PreviewMessage
from mi.collectors.web import MAX_ERROR_CHARS, VisitStats
from mi.core.doc_time import parse_timestamp_with_provenance
from mi.core.settings import Settings
from mi.db.engine import session_factory
from mi.db.events import record_event
from mi.db.models import LicenseClass, Source, TelegramChannelState
from mi.ops.window import WindowClosed, allowed, checkpoint_work, heavy_work

log = logging.getLogger(__name__)

DEFAULT_HISTORY_DELAY_SECONDS = 2.0
DEFAULT_HISTORY_JITTER_SECONDS = 3.0  # uniform [0, 3] s on top of the delay: 2-5 s per page
DEFAULT_MAX_CONSECUTIVE_FAILURES = 3
DEFAULT_FAILURE_BACKOFF_SECONDS = 60.0
# Honour a Retry-After up to this long; a longer ask stops the walk (resumable) instead.
DEFAULT_MAX_RETRY_AFTER_SECONDS = 900.0
HISTORY_EVENT_KIND = "collector.telegram.history"
_ACTOR = "collector.telegram.history"

STOP_COMPLETED = "completed"
STOP_ALREADY_COMPLETE = "already_complete"
STOP_PAGE_LIMIT = "page_limit"
STOP_INTERRUPTED = "interrupted"
STOP_BOT_CHALLENGE = "bot_challenge"
STOP_HTTP_FAILURES = "http_failures"
STOP_FEED_ERROR = "feed_error"
STOP_RATE_LIMITED = "rate_limited"
STOP_ERROR = "error"  # an unexpected exception (database, disk, a parser bug); re-raised
# Stops that leave the walk resumable but need an operator to look first.
ERROR_STOPS = frozenset(
    {STOP_BOT_CHALLENGE, STOP_HTTP_FAILURES, STOP_FEED_ERROR, STOP_RATE_LIMITED, STOP_ERROR}
)


# --- Source rows ----------------------------------------------------------------------------


@dataclass(frozen=True)
class TelegramHistoryChannel:
    """A public channel whose full preview history is collected into its own ``tgp_`` source."""

    channel: str
    name: str
    tier: int = 2
    language: str = "ru"
    timezone: str = "Europe/Moscow"
    region_tags: tuple[str, ...] = ("russia",)
    asset_tags: tuple[str, ...] = ()
    type_tags: tuple[str, ...] = ("news", "telegram")
    slug: str | None = None

    @property
    def source_slug(self) -> str:
        return self.slug or f"tgp_{self.channel.lower()}"

    @property
    def url(self) -> str:
        return f"https://t.me/s/{self.channel}"

    def source_config(self) -> dict[str, object]:
        return {
            "channel": self.channel,
            "access_mode": "public_http",
            "collector_kind": HISTORY_COLLECTOR_KIND,
            "language": self.language,
            "timezone": self.timezone,
        }


# Usernames checked against the live preview header on 2026-11-27.
TELEGRAM_HISTORY_CHANNELS: tuple[TelegramHistoryChannel, ...] = (
    TelegramHistoryChannel("markettwits", "MarketTwits (Telegram history)", tier=3),
    TelegramHistoryChannel("interfaxonline", "Interfax (Telegram history)"),
    TelegramHistoryChannel("rbc_news", "RBC News (Telegram history)"),
    TelegramHistoryChannel("prime1", "PRIME (Telegram history)"),
    TelegramHistoryChannel("tass_agency", "TASS (Telegram history)"),
    TelegramHistoryChannel("bbbreaking", "Ranshe vseh (Telegram history)", tier=3),
)


@dataclass
class HistorySourceSync:
    created: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    # Left alone: a non-``tgp_`` slug, a non-telegram row, or a row no longer marked
    # ``collector_kind: telegram_history`` (handed over to another collector).
    protected: list[str] = field(default_factory=list)


HISTORY_SLUG_PREFIX = "tgp_"


def sync_telegram_history_sources(
    engine: Engine,
    channels: tuple[TelegramHistoryChannel, ...] = TELEGRAM_HISTORY_CHANNELS,
    *,
    force: bool = False,
) -> HistorySourceSync:
    """Create or refresh the ``tgp_`` source rows. Idempotent; other config keys survive.

    Only ``tgp_`` slugs are written, and an existing row only while it is still a history
    source, so a rerun never takes back a channel handed to the daily collector or converts a
    live ``tg_*`` source. ``force`` lifts both rules for telegram rows (never for other types).
    """
    result = HistorySourceSync()
    with session_factory(engine)() as session, session.begin():
        for spec in channels:
            slug = spec.source_slug
            if not force and not slug.startswith(HISTORY_SLUG_PREFIX):
                result.protected.append(slug)
                continue
            row = session.scalar(select(Source).where(Source.slug == slug))
            if row is None:
                session.add(
                    Source(
                        slug=slug,
                        name=spec.name,
                        url=spec.url,
                        source_type=TELEGRAM_SOURCE_TYPE,
                        license_class=LicenseClass.PUBLIC,
                        region_tags=list(spec.region_tags),
                        asset_tags=list(spec.asset_tags),
                        type_tags=list(spec.type_tags),
                        tier=spec.tier,
                        enabled=True,
                        config=spec.source_config(),
                    )
                )
                result.created.append(slug)
                continue
            is_history = (row.config or {}).get("collector_kind") == HISTORY_COLLECTOR_KIND
            if row.source_type != TELEGRAM_SOURCE_TYPE or not (is_history or force):
                result.protected.append(slug)
                continue
            row.url = spec.url
            row.config = {**(row.config or {}), **spec.source_config()}
            result.updated.append(slug)
    return result


# --- The walk ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class HistoryPage:
    """Progress after one stored page (for foreground logging)."""

    page: int  # pages fetched by this run
    url: str
    cursor: int | None  # ``before`` of the next older page; None once the first post is reached
    oldest_post_id: int | None
    oldest_post_at: str | None  # raw ``time[datetime]`` of the oldest post on the page
    posts: int
    media_only: int
    stats: VisitStats


@dataclass
class HistoryResult:
    slug: str
    status: str  # coverage status: ok | error
    stop: str
    started_at: datetime
    finished_at: datetime
    stats: VisitStats
    cursor: int | None
    completed_at: datetime | None
    media_only: int = 0
    no_text: int = 0
    error: str | None = None

    def summary(self) -> dict[str, object]:
        s = self.stats
        return {
            "slug": self.slug,
            "status": self.status,
            "stop": self.stop,
            "cursor": self.cursor,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "pages_fetched": s.pages_fetched,
            "documents_seen": s.documents_seen,
            "documents_new": s.documents_new,
            "documents_updated": s.documents_updated,
            "documents_unchanged": s.documents_unchanged,
            "media_only": self.media_only,
            "no_text": self.no_text,
            "error": self.error,
        }


class HistoryLockedError(SourceConfigError):
    """Another history walk of the same source is running."""


class HistoryLockLost(RuntimeError):
    """This walk no longer holds its source lock (its connection dropped); stop, do not race."""


@dataclass(frozen=True)
class _State:
    floor: int | None
    high: int | None
    completed_at: datetime | None


def _before(url: str | None) -> int | None:
    if not url:
        return None
    values = parse_qs(urlsplit(url).query).get("before", [])
    return int(values[0]) if len(values) == 1 and values[0].isdigit() else None


def _retry_after_seconds(exc: httpx.HTTPError, now: datetime) -> float | None:
    """Seconds a 429/503 answer asks us to wait (``Retry-After`` seconds or HTTP date)."""
    response = getattr(exc, "response", None) if isinstance(exc, httpx.HTTPStatusError) else None
    if response is None or response.status_code not in {429, 503}:
        return None
    raw = (response.headers.get("retry-after") or "").strip()
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - now).total_seconds())


_LOCK_HELD_SQL = text(
    """
    SELECT EXISTS (
        SELECT 1
        FROM pg_locks l, (SELECT hashtextextended(:k, 0) AS h) s
        WHERE l.locktype = 'advisory' AND l.granted AND l.pid = pg_backend_pid()
          AND l.objsubid = 1
          AND l.classid = ((s.h >> 32) & 4294967295)::oid
          AND l.objid = (s.h & 4294967295)::oid
    )
    """
)


class _WalkLock:
    """A session advisory lock on a dedicated connection, re-verified before every request.

    The check doubles as a keepalive. A dropped connection (which silently releases the lock)
    raises instead of letting a second walker in unnoticed."""

    def __init__(self, conn: Connection, key: str, slug: str) -> None:
        self._conn, self._key, self._slug = conn, key, slug

    def verify(self) -> None:
        try:
            held = self._conn.execute(_LOCK_HELD_SQL, {"k": self._key}).scalar_one()
            self._conn.commit()
        except Exception as exc:
            # Driver diagnostics only: an error message can carry SQL and bound parameters.
            raise HistoryLockLost(
                f"lost the telegram-history lock of {self._slug} ({telegram_error_detail(exc)})"
            ) from exc
        if not held:
            raise HistoryLockLost(f"lost the telegram-history lock of {self._slug}")


@contextmanager
def _walk_lock(engine: Engine, source: SourceRef) -> Iterator[_WalkLock]:
    """One walk per source. Releasing never masks how the walk ended."""
    key = f"mi.collect.telegram-history:{source.id}"
    conn = engine.connect()
    try:
        got = conn.execute(
            text("SELECT pg_try_advisory_lock(hashtextextended(:k, 0))"), {"k": key}
        ).scalar_one()
        conn.commit()
        if not got:
            raise HistoryLockedError(f"a telegram-history walk of {source.slug} is already running")
        try:
            yield _WalkLock(conn, key, source.slug)
        finally:
            try:
                conn.execute(text("SELECT pg_advisory_unlock(hashtextextended(:k, 0))"), {"k": key})
                conn.commit()
            except Exception as exc:
                log.warning(
                    "%s: releasing the history lock failed: %s",
                    source.slug,
                    telegram_error_detail(exc),
                )
    finally:
        try:
            conn.close()
        except Exception:
            log.warning("%s: closing the history lock connection failed", source.slug)


def _load_state(
    engine: Engine, source: SourceRef, channel: str, *, restart: bool, now: datetime
) -> _State:
    with session_factory(engine)() as session, session.begin():
        state = session.get(TelegramChannelState, source.id, with_for_update=True)
        if state is None:
            state = TelegramChannelState(source_id=source.id, channel=channel, status="ok")
            session.add(state)
        state.channel = channel
        if restart:
            state.backfill_floor_id = None
            state.backfill_completed_at = None
            state.last_message_id = None
            state.status = "ok"
            state.stop_reason = None
            state.stopped_at = None
            state.updated_at = now
        session.flush()
        return _State(state.backfill_floor_id, state.last_message_id, state.backfill_completed_at)


def _ensure_frontier(session: Session, source: SourceRef, entity: str, high: int) -> None:
    """The daily collector's completed frontier, recorded once (idempotent, never regressing)."""
    session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
        {"k": f"mi.import.jsonl:{source.id}"},
    )
    if _completed_id(session, entity) >= high:
        return
    record_event(
        session,
        _CURSOR_EVENT,
        entity_type="telegram_preview",
        entity_id=entity,
        actor="collector.telegram",
        payload={"high_id": high},
    )


def _checkpoint(
    engine: Engine,
    source: SourceRef,
    *,
    now: datetime,
    floor: int | None = None,
    high: int | None = None,
    completed_at: datetime | None = None,
    frontier: tuple[str, int] | None = None,
    stop: str | None = None,
    reason: str | None = None,
) -> None:
    """Advance the durable cursor (never backwards) and record why the walk stopped.

    Completion and the frontier commit together. Once completion is recorded, a later stop
    (an interrupt after the last page, say) never rewrites it."""
    with session_factory(engine)() as session, session.begin():
        state = session.get(TelegramChannelState, source.id, with_for_update=True)
        if state is None:  # deleted under a running walk: nothing to resume into
            return
        if floor is not None and (
            state.backfill_floor_id is None or floor < state.backfill_floor_id
        ):
            state.backfill_floor_id = floor
        if high is not None:
            state.last_message_id = max(state.last_message_id or 0, high)
        if completed_at is not None and state.backfill_completed_at is None:
            state.backfill_completed_at = completed_at
        if frontier is not None:
            _ensure_frontier(session, source, *frontier)
        state.updated_at = now
        if state.backfill_completed_at is not None and stop != STOP_COMPLETED:
            return
        if stop is None:
            state.status, state.stop_reason, state.stopped_at = "ok", None, None
        else:
            failed = stop in ERROR_STOPS
            state.status = STATUS_ERROR if failed else "ok"
            label = f"history {stop}" + (f": {reason}" if reason else "")
            state.stop_reason = label[:MAX_ERROR_CHARS]
            state.stopped_at = now if failed else None


def run_telegram_history(
    engine: Engine,
    source: SourceRef,
    blobs: BlobStore,
    *,
    client: Fetcher | None = None,
    delay_seconds: float = DEFAULT_HISTORY_DELAY_SECONDS,
    jitter_seconds: float = DEFAULT_HISTORY_JITTER_SECONDS,
    max_pages: int | None = None,
    restart: bool = False,
    now: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_page: Callable[[HistoryPage], None] | None = None,
    max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    failure_backoff_seconds: float = DEFAULT_FAILURE_BACKOFF_SECONDS,
    max_retry_after_seconds: float = DEFAULT_MAX_RETRY_AFTER_SECONDS,
) -> HistoryResult:
    """Walk ``source``'s preview history back from its checkpoint, one stored page at a time.

    Heavy work: it runs inside the host work window (``mi ops run-now collect.telegram-history``
    overrides it for one invocation) and checkpoints when the window closes. ``KeyboardInterrupt``,
    the window's end and unexpected errors re-raise after the stop reason is saved.

    ``client`` must not retry by itself: the walk owns retrying, backoff and ``Retry-After``.
    """
    if delay_seconds < 0 or jitter_seconds < 0:
        raise SourceConfigError("--delay and --jitter must be nonnegative")
    if max_pages is not None and max_pages <= 0:
        raise SourceConfigError("--max-pages must be positive")
    if not allowed():
        raise WindowClosed("telegram history backfill waits for the night window")
    with heavy_work(), _walk_lock(engine, source) as lock:
        return _Walk(
            engine,
            source,
            blobs,
            lock,
            client=client,
            delay_seconds=delay_seconds,
            jitter_seconds=jitter_seconds,
            max_pages=max_pages,
            clock=now or (lambda: datetime.now(UTC)),
            sleep=sleep,
            on_page=on_page or (lambda _page: None),
            max_failures=max(1, max_consecutive_failures),
            backoff=max(0.0, failure_backoff_seconds),
            max_retry_after=max(0.0, max_retry_after_seconds),
        ).run(restart=restart)


def history_fetcher(
    crawl_cfg: CrawlConfig,
    source: SourceRef,
    data_root: Path,
    *,
    transport: httpx.BaseTransport | None = None,
) -> PoliteClient:
    """The walk's HTTP client: paced by ``crawl_cfg``, one attempt per request (no retries)."""
    return http_fetcher(crawl_cfg, source, data_root, retries=0, transport=transport)


class _Walk:
    def __init__(
        self,
        engine: Engine,
        source: SourceRef,
        blobs: BlobStore,
        lock: _WalkLock,
        *,
        client: Fetcher | None,
        delay_seconds: float,
        jitter_seconds: float,
        max_pages: int | None,
        clock: Callable[[], datetime],
        sleep: Callable[[float], None],
        on_page: Callable[[HistoryPage], None],
        max_failures: int,
        backoff: float,
        max_retry_after: float,
    ) -> None:
        self.engine, self.source, self.blobs, self.lock = engine, source, blobs, lock
        self.client = client
        self.delay_seconds, self.jitter_seconds = delay_seconds, jitter_seconds
        self.max_pages = max_pages
        self.clock, self.sleep, self.on_page = clock, sleep, on_page
        self.max_failures, self.backoff, self.max_retry_after = (
            max_failures,
            backoff,
            max_retry_after,
        )
        self.stats = VisitStats()
        self.cursor: int | None = None
        self.completed_at: datetime | None = None
        self.media_only = self.no_text = 0
        self.stop = STOP_PAGE_LIMIT
        self.reason: str | None = None

    # -- outcome ---------------------------------------------------------------------------

    def _stop(self, stop: str, reason: str | None) -> None:
        self.stop = stop
        self.reason = redact_text(reason, self.stats.secrets) if reason else None

    def _finish(self, started: datetime) -> HistoryResult:
        return _finish(
            self.engine,
            self.source,
            started=started,
            finished=self.clock(),
            stats=self.stats,
            stop=self.stop,
            reason=self.reason,
            cursor=self.cursor,
            completed_at=self.completed_at,
            media_only=self.media_only,
            no_text=self.no_text,
        )

    def _finish_after_raise(self, started: datetime, stop: str, reason: str) -> None:
        """Record how a raising walk ended; a failure to record never hides the original."""
        if self.completed_at is None:
            self._stop(stop, reason)
        else:
            self.stop = STOP_COMPLETED  # completion was durable before the raise
        try:
            with checkpoint_work():
                self._finish(started)
        except Exception as exc:
            log.error(
                "%s: could not record the history stop: %s",
                self.source.slug,
                telegram_error_detail(exc),
            )

    # -- requests --------------------------------------------------------------------------

    def _fetch(self, url: str) -> HttpResponse | None:
        """One page, retried at walk level; ``None`` once a stop has been recorded."""
        failures = 0
        while True:
            self.lock.verify()
            try:
                response = self.active.get(url, discover=True)
            except BotChallengeError as exc:
                self._stop(STOP_BOT_CHALLENGE, str(exc))
                return None
            except httpx.HTTPError as exc:
                failures += 1
                self.stats.error(f"{url}: {type(exc).__name__}: {exc}")
                wait = self.backoff * failures
                asked = _retry_after_seconds(exc, self.clock())
                if asked is not None:
                    if asked > self.max_retry_after:
                        self._stop(
                            STOP_RATE_LIMITED,
                            f"Retry-After {asked:.0f} s exceeds {self.max_retry_after:.0f} s",
                        )
                        return None
                    wait = max(wait, asked)
                if failures >= self.max_failures:
                    self._stop(STOP_HTTP_FAILURES, self.stats.errors[-1])
                    return None
                log.warning(
                    "%s: page failed (%d/%d); retrying in %.0f s",
                    self.source.slug,
                    failures,
                    self.max_failures,
                    wait,
                )
                self.sleep(wait)
                continue
            self.stats.pages_fetched += 1
            return response

    def _confirm_end(self, floor: int) -> bool:
        """A page without an older-page link is the first page only if nothing is below it.

        Below a channel's first post the preview serves its header with no posts and no
        pagination. Anything else (older posts, an older-page link, no preview) is a gap."""
        url = f"{self.fetch_url}?before={floor}"
        response = self._fetch(url)
        if response is None:
            return False
        try:
            below = [
                m.post_id
                for m in parse_preview_page(
                    response.text, self.channel, requested_url=url, final_url=response.final_url
                )
                if m.post_id < floor
            ]
            older = _before(_previous_page_url(response.text, response.final_url))
        except _TelegramFeedError as exc:
            self._stop(STOP_FEED_ERROR, f"end of history not confirmed: {exc}")
            return False
        if below or (older is not None and older < floor):
            self._stop(
                STOP_FEED_ERROR,
                f"page above {floor} had no older-page link, but older posts exist",
            )
            return False
        return True

    # -- the walk --------------------------------------------------------------------------

    def run(self, *, restart: bool) -> HistoryResult:
        started = self.clock()
        source = self.source
        self.channel, self.fetch_url = resolve_telegram_target(source)
        if urlsplit(self.fetch_url).query:
            raise SourceConfigError("telegram history needs a channel preview url without a query")
        cfg = {
            **source.config,
            "access_mode": "public_http",
            "request_delay_seconds": self.delay_seconds,
            "request_jitter_seconds": self.jitter_seconds,
        }
        crawl_cfg = CrawlConfig.from_config(cfg, self.fetch_url)
        self.stats.secrets = tuple(v for v in crawl_cfg.headers.values() if v)
        self.target = PreviewTarget.for_source(source, self.channel, crawl_cfg)
        self.entity = frontier_entity(source, self.channel, self.fetch_url)
        state = _load_state(self.engine, source, self.channel, restart=restart, now=started)
        if state.completed_at is not None:
            if state.high:  # a crash before the frontier was written cannot lose it
                with session_factory(self.engine)() as session, session.begin():
                    _ensure_frontier(session, source, self.entity, state.high)
            return HistoryResult(
                source.slug,
                STATUS_OK,
                STOP_ALREADY_COMPLETE,
                started,
                self.clock(),
                self.stats,
                state.floor,
                state.completed_at,
            )

        owns_client = self.client is None
        self.active = self.client or history_fetcher(
            crawl_cfg, replace(source, url=self.fetch_url, config=cfg), self.blobs.data_root
        )
        self.cursor = state.floor
        self.high = state.high
        try:
            self._pages()
        except (KeyboardInterrupt, SystemExit) as exc:  # includes the window's WindowExpired
            self._finish_after_raise(started, STOP_INTERRUPTED, type(exc).__name__)
            raise
        except Exception as exc:
            # Recorded without the message (SQL, parameters, post text); the raise keeps it.
            detail = telegram_error_detail(exc)
            log.error("%s: telegram history failed: %s", source.slug, detail)
            self._finish_after_raise(started, STOP_ERROR, detail)
            raise
        finally:
            if owns_client:
                self.active.close()
        return self._finish(started)

    def _pages(self) -> None:
        cursor = self.cursor
        page_url = self.fetch_url if cursor is None else f"{self.fetch_url}?before={cursor}"
        while True:
            if self.max_pages is not None and self.stats.pages_fetched >= self.max_pages:
                self._stop(STOP_PAGE_LIMIT, None)
                return
            response = self._fetch(page_url)
            if response is None:
                return
            page_time = self.clock()
            try:
                messages = parse_preview_page(
                    response.text,
                    self.channel,
                    requested_url=page_url,
                    final_url=response.final_url,
                )
                older_url = _previous_page_url(response.text, response.final_url)
                older = _before(older_url)
                if older_url is not None and (
                    older is None or (cursor is not None and older >= cursor)
                ):
                    raise _TelegramFeedError(
                        f"telegram pagination cursor did not move below {cursor}"
                    )
            except _TelegramFeedError as exc:
                self._stop(STOP_FEED_ERROR, str(exc))
                return
            if older_url is None and not messages:
                # Empty, with no older-page link: a throttled/changed page (a gap), or the
                # confirmation page of a walk that stored the first page but stopped before
                # confirming. Only the page holding the stored post ``cursor`` can tell.
                if cursor is not None and self._anchor_is_first_post(cursor):
                    self._complete(page_time)
                    self._report(page_url, [], 0, finished=True)
                return
            posts = [
                archive_post(
                    m, self.channel, started=page_time, default_tz=self.target.publisher_tz
                )
                for m in messages
                if m.has_text
            ]
            page_media_only = sum(1 for m in messages if not m.has_text and m.media)
            self.media_only += page_media_only
            self.no_text += sum(1 for m in messages if not m.has_text and not m.media)
            self.lock.verify()
            store_page_posts(
                self.engine,
                self.source,
                self.blobs,
                self.target,
                posts,
                now=page_time,
                is_backfill=True,
                stats=self.stats,
            )
            ids = [m.post_id for m in messages]
            page_high = max(ids, default=None)
            self.high = max(self.high or 0, page_high or 0) or None
            # Without an older-page link the posts down to the page's lowest id are stored;
            # that id is the resume point whether or not this turns out to be the first page.
            floor = older if older_url is not None else min(ids)
            _checkpoint(self.engine, self.source, now=page_time, floor=floor, high=page_high)
            self.cursor = cursor = floor
            finished = older_url is None and self._confirm_end(floor)
            if finished:
                self._complete(page_time)
            self._report(page_url, messages, page_media_only, finished=finished)
            if older_url is None:
                return  # completed, or a confirmation stop is recorded
            page_url = older_url

    def _complete(self, at: datetime) -> None:
        """Record completion; the daily collector's frontier commits in the same transaction."""
        self.completed_at = at
        _checkpoint(
            self.engine,
            self.source,
            now=at,
            completed_at=at,
            frontier=(self.entity, self.high) if self.high else None,
            stop=STOP_COMPLETED,
        )
        self._stop(STOP_COMPLETED, None)

    def _report(
        self, url: str, messages: list[PreviewMessage], media_only: int, *, finished: bool
    ) -> None:
        oldest = min(messages, key=lambda m: m.post_id, default=None)
        self.on_page(
            HistoryPage(
                page=self.stats.pages_fetched,
                url=url,
                cursor=None if finished else self.cursor,
                oldest_post_id=oldest.post_id if oldest else None,
                oldest_post_at=oldest.datetime_raw if oldest else None,
                posts=len(messages),
                media_only=media_only,
                stats=self.stats,
            )
        )

    def _anchor_is_first_post(self, cursor: int) -> bool:
        """Whether the stored post ``cursor`` is the channel's first: ``?before=cursor+1``
        must show it and nothing older. Otherwise the empty page was a gap (stop)."""
        url = f"{self.fetch_url}?before={cursor + 1}"
        gap = f"page below {cursor} has neither posts nor an older-page link"
        response = self._fetch(url)
        if response is None:
            return False
        try:
            ids = [
                m.post_id
                for m in parse_preview_page(
                    response.text, self.channel, requested_url=url, final_url=response.final_url
                )
            ]
        except _TelegramFeedError as exc:
            self._stop(STOP_FEED_ERROR, f"{gap}: {exc}")
            return False
        if cursor not in ids or any(i < cursor for i in ids):
            self._stop(STOP_FEED_ERROR, gap)
            return False
        return True


def _finish(
    engine: Engine,
    source: SourceRef,
    *,
    started: datetime,
    finished: datetime,
    stats: VisitStats,
    stop: str,
    reason: str | None,
    cursor: int | None,
    completed_at: datetime | None = None,
    media_only: int = 0,
    no_text: int = 0,
) -> HistoryResult:
    error = reason[:MAX_ERROR_CHARS] if reason and stop in ERROR_STOPS else None
    if stop != STOP_COMPLETED:
        _checkpoint(engine, source, now=finished, stop=stop, reason=reason)
    status = STATUS_ERROR if stop in ERROR_STOPS else STATUS_OK
    record_visit(
        engine,
        source.id,
        VisitOutcome(
            status=status,
            started_at=started,
            finished_at=finished,
            pages_fetched=stats.pages_fetched,
            documents_seen=stats.documents_seen,
            documents_new=stats.documents_new,
            error=error,
        ),
    )
    with session_factory(engine)() as session, session.begin():
        record_event(
            session,
            HISTORY_EVENT_KIND,
            entity_type="source",
            entity_id=source.id,
            actor=_ACTOR,
            payload={
                "slug": source.slug,
                "stop": stop,
                "cursor": cursor,
                "pages_fetched": stats.pages_fetched,
                "documents_new": stats.documents_new,
                "documents_updated": stats.documents_updated,
                "documents_unchanged": stats.documents_unchanged,
                "media_only": media_only,
                "no_text": no_text,
                "error": error,
            },
        )
    log.info(
        "%s: telegram history stopped (%s) after %d page(s); cursor=%s",
        source.slug,
        stop,
        stats.pages_fetched,
        cursor,
    )
    return HistoryResult(
        source.slug,
        status,
        stop,
        started,
        finished,
        stats,
        cursor,
        completed_at,
        media_only=media_only,
        no_text=no_text,
        error=error,
    )


def load_history_source(engine: Engine, slug: str) -> SourceRef:
    """The named Telegram source (enabled or not: the walk is always an explicit choice)."""
    with session_factory(engine)() as session:
        row = session.scalar(select(Source).where(Source.slug == slug))
        if row is None:
            raise SourceConfigError(f"unknown source: {slug}")
        if row.source_type != TELEGRAM_SOURCE_TYPE:
            raise SourceConfigError(
                f"{slug} is a {row.source_type!r} source; telegram-history walks telegram sources "
                "(create one with `mi collect telegram-history-sources`)"
            )
        return SourceRef.from_row(row)


def collect_telegram_history_now(
    engine: Engine,
    slug: str,
    *,
    settings: Settings | None = None,
    **kwargs: Any,
) -> HistoryResult:
    """CLI entry: walk one source's history with the configured data root's blob store."""
    blobs = BlobStore(settings)  # validates the data root before any request
    return run_telegram_history(engine, load_history_source(engine, slug), blobs, **kwargs)


def oldest_post_time(raw: str | None) -> str | None:
    """``time[datetime]`` as a UTC ISO string for progress output (unparseable -> raw)."""
    if not raw:
        return None
    parsed = parse_timestamp_with_provenance(raw)
    return parsed.value.astimezone(UTC).isoformat() if parsed else raw
