"""Generic public-web collector (ported from trading-bot ``web_catalog``).

A visit crawls two hops from the source URL:

The access mode picks the client (httpx, curl_cffi impersonation, or Playwright rendering; see
:mod:`mi.collectors.fetchers`); the crawl itself is the same for all of them.

* hop 0: the catalog page (``sources.url``). If it is itself a document (a rolling PDF) it is
  stored; otherwise its links are filtered, deduplicated by canonical URL and split into
  direct document links and article pages.
* hop 1: direct documents are stored; each article page is fetched. A page that turns out to be
  a document is stored; with ``capture_articles`` the HTML page itself is stored; otherwise the
  page is scanned for document links.
* hop 2: documents linked from an article page. Nothing is followed from them.

``link_allow`` / ``link_deny`` apply to both hops. Every fetch is a conditional GET when the last
visit stored validators; an unchanged page (304) skips its whole subtree. Validators of a page
are stored only once everything below it was processed without a fetch error, so a failed child
is retried on the next visit. A sitemap index never keeps validators: its children change on
their own, so its 304 would hide them. Nor does a recovery crawl's catalog
(``crawl_budget_seconds``, which ``pagination_selector`` requires): its later pages and the
article pages it links change on their own too, so every cycle reads them all in full (its
documents stay conditional GETs). A visit is uncapped unless it gets a ``budget`` (the
scheduled worker always passes one): at the first spent dimension (wall time, new documents,
fetched pages) the pending frontier is checkpointed in its ``web_frontier`` row (the
``collector.web.frontier`` event records counts only) and the next visit resumes from it
(status ``partial``, ``stats.budget_stop`` set, no error). The fetcher gets what is left of the
wall time, waits included; a fetch that time cuts moves its URL behind the rest of the cursor,
and a URL cut ``MAX_FETCH_CUTS`` times fails for the crawl cycle. Parent validators are saved
only when the whole frontier drained cleanly (the root catalog's, unless it is a recovery crawl,
so an unchanged catalog is one 304 again); article pages that are only scanned for links are
re-fetched on later cycles.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

import httpx
from bs4 import BeautifulSoup
from sqlalchemy import Connection, Engine, Text, case, func, or_, select
from sqlalchemy.dialects.postgresql import array, insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.browser_guard import BrowserRunDeadlineError
from mi.collectors.budget import VisitBudget
from mi.collectors.challenge import BotChallengeError, detect_bot_challenge
from mi.collectors.coverage import (
    STATUS_BLOCKED,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_PARTIAL,
    VisitOutcome,
    record_visit,
)
from mi.collectors.fetchers import build_fetcher
from mi.collectors.http import (
    ARCHIVE_ITEM_UNAVAILABLE_STATUSES,
    Fetcher,
    HttpResponse,
    SourceFetchStopped,
    Validators,
    deadline_passed,
    response_deadline,
)
from mi.collectors.lang import ingestion_lang
from mi.collectors.links import (
    DocumentLink,
    document_kind,
    extract_links,
    is_document_url,
    is_fetchable_page_url,
    is_legal_boilerplate_link,
)
from mi.collectors.parse import (
    ParsedDocument,
    clean_line,
    clean_text,
    html_title,
    parse_html,
    parse_pdf,
)
from mi.collectors.premium import (
    SKIP_ARTICLE_BUDGET,
    SKIP_DISABLED,
    SKIP_TIME_BUDGET,
    STATUS_SKIPPED,
    PremiumPolicy,
    session_gate,
)
from mi.collectors.probe import detect_paywall_stub
from mi.collectors.redact import failure_detail, redact_text, redact_url, traceback_frames
from mi.collectors.revisions import replace_document_content
from mi.collectors.scope import origin_of
from mi.collectors.sources import CrawlConfig, SourceConfigError, SourceRef
from mi.collectors.urls import UrlFilter, canonical_url
from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster, document_event_time
from mi.core.doc_time import (
    resolve_publisher_timezone,
    resolve_tzinfo,
)
from mi.core.ids import sha256_text
from mi.core.redistribution import (
    is_premium_body,
    keep_premium_provenance,
    premium_body,
    premium_body_meta,
)
from mi.db.engine import session_factory
from mi.db.events import record_event
from mi.db.models import Document, Event, FetchState, LicenseClass, WebFrontier
from mi.db.queue import LeaseLost
from mi.ops.window import WindowExpired, checkpoint_work, heavy

log = logging.getLogger(__name__)

MAX_ERRORS_KEPT = 50
MAX_ERROR_CHARS = 400


class _CatalogFailed(Exception):
    """The source's catalog page could not be fetched."""


class _SourceBlocked(Exception):
    """An authenticated source hit a bot challenge; abort the whole source visit immediately."""


class _CrawlDeferred(Exception):
    """The configured source budget is spent; retain the remaining crawl frontier."""


class _FetchCut(_CrawlDeferred):
    """The visit's wall-time limit ended a fetch (the request, or a backoff or pacing wait
    inside it). Its URL moves behind the rest of the cursor; see ``MAX_FETCH_CUTS``."""


class _CheckpointFailed(Exception):
    """The resume cursor could not be saved. The message never quotes the cursor."""


class _PremiumBudgetReached(_CrawlDeferred):
    """A ``premium_sections`` visit reached its per-run bound (expected, not an error)."""


class _PremiumSkipped(Exception):
    """A ``premium_sections`` visit must not run now (disabled, or no usable session)."""


# A URL whose fetch the visit's time limit cuts this many times in one crawl cycle fails for
# that cycle (an error the coverage reports); until then each cut moves it to the back of the
# cursor, so one slow or hanging URL cannot hold the rest of the frontier visit after visit.
MAX_FETCH_CUTS = 2


def _jsonb_safe(value: Any) -> Any:
    """``value`` with every string storable in PostgreSQL JSONB: no NUL (JSONB rejects
    ``\\u0000``) and no unpaired surrogate. Crawled labels, titles and headers are untrusted."""
    if isinstance(value, str):
        value = value.replace("\x00", "")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            value = value.encode("utf-8", "replace").decode("utf-8")
        return value
    if isinstance(value, dict):
        return {_jsonb_safe(k): _jsonb_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonb_safe(v) for v in value]
    return value


@dataclass
class VisitStats:
    pages_fetched: int = 0
    not_modified: int = 0
    documents_seen: int = 0
    documents_new: int = 0
    documents_updated: int = 0
    documents_unchanged: int = 0
    documents_duplicate: int = 0
    errors: list[str] = field(default_factory=list)
    # why a bounded visit stopped early (budget spent); the frontier is checkpointed and the
    # next visit resumes from it. Not an error: the visit itself worked.
    budget_stop: str | None = None
    # configured header values, scrubbed from error text like URL credentials and cookies
    secrets: tuple[str, ...] = field(default=(), repr=False)

    def error(self, message: str) -> None:
        message = redact_text(message, self.secrets)
        log.warning("%s", message)
        self.errors.append(message[:MAX_ERROR_CHARS])


@dataclass(frozen=True)
class CollectResult:
    slug: str
    status: str
    started_at: datetime
    finished_at: datetime
    stats: VisitStats
    error: str | None = None
    archive_cycle: ArchiveCycle | None = None

    def summary(self) -> dict[str, Any]:
        s = self.stats
        return {
            "slug": self.slug,
            "status": self.status,
            "pages_fetched": s.pages_fetched,
            "not_modified": s.not_modified,
            "documents_seen": s.documents_seen,
            "documents_new": s.documents_new,
            "documents_updated": s.documents_updated,
            "documents_unchanged": s.documents_unchanged,
            "documents_duplicate": s.documents_duplicate,
            "errors": len(s.errors),
            "error": self.error,
            "budget_stop": s.budget_stop,
        }


@dataclass
class ArchiveCycle:
    errors: list[dict[str, str]] = field(default_factory=list)
    error_count: int = 0
    catalog_failed: bool = False
    complete: bool = False


@dataclass
class _Known:
    """What the last visit stored for one URL."""

    validators: Validators
    document_id: uuid.UUID | None
    config_sha: str | None


class WebCollector:
    """Visit one source. ``client`` is injectable for tests; by default it is built from the
    source's crawl config (access mode, per-source delay, timeout, user agent, TLS trust)."""

    def __init__(
        self,
        engine: Engine,
        source: SourceRef,
        blobs: BlobStore,
        *,
        client: Fetcher | None = None,
        now: Callable[[], datetime] | None = None,
        progress: Callable[[], None] | None = None,
        backfill: bool = False,
        document_only: bool = False,
        require_parse_success: bool = False,
        published_at_range: tuple[date, date] | None = None,
        document_metadata: dict[str, Any] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        budget: VisitBudget | None = None,
        resumable: bool = False,
    ) -> None:
        self.engine = engine
        self.source = source
        self.blobs = blobs
        self._client = client
        self._now = now or (lambda: datetime.now(UTC))
        self._progress = progress or (lambda: None)
        self._backfill = backfill
        self._resumable = resumable
        self._archive_cycle = ArchiveCycle() if resumable and backfill else None
        archive_config = source.config.get("backfill")
        self._archive_body_selector = (
            archive_config.get("article_body_selector")
            if backfill and isinstance(archive_config, dict)
            else None
        )
        self._document_only = document_only
        self._require_parse_success = require_parse_success
        self._published_at_range = published_at_range
        self._document_metadata = document_metadata or {}
        self._sessions = session_factory(engine)
        self._stats = VisitStats()
        self._visited: set[str] = set()
        self._known: dict[str, _Known] = {}
        self._article_refetch: tuple[uuid.UUID, int, str] | None = None
        self._cfg = CrawlConfig()
        self._config_sha = ""
        self._filter = UrlFilter()
        self._monotonic = monotonic
        self._deadline: float | None = None
        self._budget = budget
        self._limits = VisitBudget(None, None, None)
        self._bounded = False  # frontier mode: work is queued, checkpointed and resumable
        self._pending: deque[dict[str, Any]] = deque()
        self._catalog_pages = 0
        self._root_key = ""
        self._root: dict[str, Any] | None = None  # root catalog validators of this crawl cycle
        # what the running frontier task has scheduled so far (pending length at its start, the
        # link keys it marked visited), rolled back if a night-window cutoff interrupts it
        self._task_mark: int | None = None
        self._task_visited: list[str] = []
        self._premium: PremiumPolicy | None = None
        self._premium_articles = 0

    # -- entry point ---------------------------------------------------------------------

    @heavy
    def run(self, *, article_refetch: tuple[uuid.UUID, int, str] | None = None) -> CollectResult:
        """Visit the source or refetch one article. Only source visits update coverage.

        Source-level failures become an ``error`` result. A lost job lease propagates.
        """
        started = self._now()
        error: str | None = None
        skipped: str | None = None
        blocked = False
        stopped_by_challenge = False
        owns_client = self._client is None
        try:
            self._cfg = self.source.crawl_config()
            self._apply_premium_policy()
            self._stats.secrets = tuple(v for v in self._cfg.headers.values() if v)
            self._filter = UrlFilter(self._cfg.link_allow, self._cfg.link_deny)
            self._config_sha = self._cfg.fingerprint(self.source.url)
            if self._document_only:
                self._config_sha = sha256_text(f"{self._config_sha}:document-only")
            if self._published_at_range is not None:
                first, last = self._published_at_range
                self._config_sha = sha256_text(
                    f"{self._config_sha}:{first.isoformat()}:{last.isoformat()}"
                )
            self._limits = self._effective_budget()
            self._bounded = (
                self._resumable
                or self._cfg.crawl_budget_seconds is not None
                or self._limits.bounded
            )
            if self._bounded and self._limits.seconds is not None:
                self._deadline = self._monotonic() + self._limits.seconds
            if self._client is None and self._premium is not None:
                # premium_sections: max_seconds also ends a fetch in progress
                self._client = build_fetcher(
                    self._cfg,
                    self.source,
                    self.blobs.data_root,
                    run_deadline=self._deadline,
                    monotonic=self._monotonic,
                )
            elif self._client is None:
                self._client = build_fetcher(self._cfg, self.source, self.blobs.data_root)
            self._article_refetch = article_refetch
            if article_refetch is not None:
                self._refetch_article(*article_refetch)
            elif self._bounded:
                self._load_known()
                self._run_frontier()
            else:
                self._load_known()
                self._visit_catalog(str(self.source.url))
        except (LeaseLost, SourceFetchStopped):
            raise
        except _PremiumSkipped as exc:
            skipped = self._redact(str(exc))[:MAX_ERROR_CHARS]
        except _SourceBlocked as exc:
            stopped_by_challenge = True
            blocked = self._cfg.access_mode == "authenticated_manual"
            error = self._redact(str(exc))[:MAX_ERROR_CHARS]
        except SourceConfigError as exc:
            error = self._redact(f"config: {exc}")
        except _CatalogFailed as exc:
            if self._archive_cycle is not None:
                self._archive_cycle.catalog_failed = True
            error = self._redact(str(exc))[:MAX_ERROR_CHARS]
        except Exception as exc:
            # A database error's text never reaches the log or the error: a failed write quotes
            # the document (SQLAlchemy lists the statement's parameters, Postgres the failing
            # row), a premium article included. Other errors keep their first line, credentials
            # redacted (library errors can quote request headers); the stack is frames only.
            detail = self._redact(failure_detail(exc, self._stats.secrets))
            log.error("visit of %s failed: %s\n%s", self.source.slug, detail, traceback_frames(exc))
            error = detail[:MAX_ERROR_CHARS]
        finally:
            if owns_client and self._client is not None:
                self._client.close()
        finished = self._now()
        stats = self._stats
        if skipped is not None:
            # Skipped cleanly: no client was built, nothing was fetched, coverage is untouched.
            log.info("premium visit of %s skipped: %s", self.source.slug, skipped)
            record_event(
                self.engine,
                "collect.premium.skipped",
                entity_type="source",
                entity_id=self.source.id,
                payload={"reason": skipped},
            )
            return CollectResult(
                self.source.slug, STATUS_SKIPPED, started, finished, stats, skipped
            )
        if blocked:
            status = STATUS_BLOCKED
        elif stopped_by_challenge and stats.documents_seen:
            status = STATUS_PARTIAL
        elif error is not None:
            status = STATUS_ERROR
        elif stats.errors:
            status = (
                STATUS_ERROR
                if stats.documents_seen == 0 and stats.not_modified == 0
                else STATUS_PARTIAL
            )
            error = "; ".join(stats.errors[:5]) + (  # each already redacted
                f"; +{len(stats.errors) - 5} more" if len(stats.errors) > 5 else ""
            )
        elif stats.budget_stop:
            status, error = STATUS_PARTIAL, stats.budget_stop
        else:
            status = STATUS_OK
        if article_refetch is None:
            record_visit(
                self.engine,
                self.source.id,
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
        return CollectResult(
            self.source.slug, status, started, finished, stats, error, self._archive_cycle
        )

    def _effective_budget(self) -> VisitBudget:
        """Per-source ``config.visit_budget`` over the caller's budget. A source's own
        ``crawl_budget_seconds`` (recovery crawls) caps the wall time: the tighter limit wins."""
        if self._budget is None:
            limits = VisitBudget(None, None, None)
            if self._cfg.crawl_budget_seconds is not None:
                limits = VisitBudget(self._cfg.crawl_budget_seconds, None, None)
            return limits
        # the legacy per-source wall time only ever tightens the configured one
        return self._budget.for_source(self.source.config).capped_seconds(
            self._cfg.crawl_budget_seconds
        )

    def _redact(self, text: str) -> str:
        return redact_text(text, self._stats.secrets)

    def _apply_premium_policy(self) -> None:
        """``premium_sections``: a section page of a premium site (e.g. Barron's) and the articles
        it links, read through the stored session (see :mod:`mi.collectors.premium`).

        Off unless ``enabled``; skipped without a browser when the session is not usable; then a
        bounded frontier crawl: at most ``max_articles`` *new* articles (stored ones are never
        re-read) within ``max_seconds``. Pending links are checkpointed for the next run."""
        raw = (self.source.config or {}).get("premium_sections")
        if raw is None:
            return
        policy = PremiumPolicy.from_config(raw, "premium_sections")
        if self._cfg.access_mode != "authenticated_manual":
            raise SourceConfigError("premium_sections requires access_mode authenticated_manual")
        if self.source.license_class is not LicenseClass.PREMIUM:
            # Bodies read through the session are premium whatever the row says: refuse a
            # source that would store them under another license (mi.core.redistribution).
            raise SourceConfigError("premium_sections requires license_class premium")
        if not policy.enabled:
            raise _PremiumSkipped(f"{SKIP_DISABLED}: premium_sections is not enabled")
        gate = session_gate(
            self.blobs.data_root,
            str(self.source.url),
            policy,
            override=self._cfg.storage_state_path,
        )
        if not gate.usable:
            raise _PremiumSkipped(f"{gate.skip_reason}: {gate.detail}")
        budget = policy.max_seconds
        if self._cfg.crawl_budget_seconds is not None:
            budget = min(budget, self._cfg.crawl_budget_seconds)
        self._cfg = dataclasses.replace(
            self._cfg, crawl_budget_seconds=budget, capture_articles=True
        )
        self._premium = policy

    # -- crawl ---------------------------------------------------------------------------

    def _run_frontier(self) -> None:
        """Resume bounded visits without repeatedly spending the budget on the first URLs.

        The cursor is a mutable ``web_frontier`` row (pending URLs and the ones already
        seen); the append-only ``collector.web.frontier`` event records only counts, so URL
        credentials never reach the event log. Document writes and conditional validators still
        use the existing collector. Incomplete parent validators are never saved. Config drift
        invalidates the cursor. A fetch the visit's time limit cuts moves its URL behind the
        rest of the cursor (``MAX_FETCH_CUTS``). Only the root catalog failing fails the visit;
        a pagination page that fails is a failed URL. A night-window cutoff checkpoints too, also
        while the cursor itself is being saved: the interrupted task stays at the head of the
        frontier, minus whatever it had scheduled, and is replayed (documents deduplicate).
        """
        state = self._load_frontier()
        if self._archive_cycle is not None and state.get("pending"):
            saved = state.get("archive_cycle", {})
            self._archive_cycle = ArchiveCycle(
                errors=saved.get("errors", []),
                error_count=saved.get("error_count", 0),
                catalog_failed=saved.get("catalog_failed", False),
            )
        self._root_key = canonical_url(str(self.source.url))
        self._root = state.get("root") if state.get("pending") else None
        cycle_clean = bool(state.get("clean", True)) if state.get("pending") else True
        self._pending = deque(
            state.get("pending") or [{"kind": "catalog", "url": str(self.source.url)}]
        )
        if self._archive_cycle is not None and "archive_cycle" not in state:
            # Older archive cursors queued sitemap-index children as ordinary pages.
            for task in self._pending:
                if task["kind"] == "page" and task["url"].split("?", 1)[0].endswith(".xml"):
                    task["kind"] = "catalog"
        self._visited.update(state.get("visited") or [])
        try:
            try:
                while self._pending:
                    task = self._pending[0]  # popped only once done: a stop or cutoff keeps it
                    self._check_budget()
                    if task["kind"] != "document":
                        if (
                            self._cfg.max_catalog_pages is not None
                            and self._catalog_pages >= self._cfg.max_catalog_pages
                        ):
                            raise _CrawlDeferred(
                                "catalog page budget reached; pending URLs checkpointed"
                            )
                        self._catalog_pages += 1
                    self._task_mark, self._task_visited = len(self._pending), []
                    link = DocumentLink(task["url"], task.get("text"))
                    if task["kind"] == "catalog":
                        try:
                            self._visit_catalog(link.url)
                        except _CatalogFailed as exc:
                            if canonical_url(link.url) == self._root_key:
                                raise  # the source's own catalog: the visit fails
                            # a pagination page is one failed URL, like any other: the crawl
                            # moves past it, and the unclean cycle retries it from the root
                            self._stats.error(str(exc))
                            if self._archive_cycle is not None:
                                self._archive_cycle.catalog_failed = True
                    elif task["kind"] == "document":
                        article = tuple(task["article"]) if task.get("article") else None
                        self._fetch_document(link, article=article)
                    else:
                        self._visit_page(link)
                    # done: keep what it scheduled even if a cutoff lands before the pop (a
                    # replay then finds its links visited and queues nothing twice)
                    self._task_mark = None
                    self._pending.popleft()
            except _FetchCut as exc:
                self._undo_task()
                self._cut_head(exc)
            except _PremiumBudgetReached as exc:
                self._undo_task()
                log.info(
                    "premium visit of %s stopped at its per-run bound: %s", self.source.slug, exc
                )
            except _CrawlDeferred as exc:
                self._undo_task()
                self._stats.budget_stop = str(exc)
            self._finish_cycle(cycle_clean)
        except WindowExpired:
            # The night window closed: mid-task, or while the cursor (or the root's validators)
            # was being saved. Documents already committed stay; the cursor is saved again in
            # the reserved recovery time, so the next window continues here instead of
            # replaying an older checkpoint (or the root).
            self._undo_task()
            with checkpoint_work():
                try:
                    self._finish_cycle(cycle_clean, interrupted="window")
                except _CheckpointFailed as exc:
                    log.error("%s: no cursor saved at the window cutoff: %s", self.source.slug, exc)
            raise
        except SourceFetchStopped:
            self._undo_task()
            try:
                self._finish_cycle(cycle_clean, interrupted="source_stopped")
            except _CheckpointFailed as exc:
                log.error("%s: no cursor saved at source stop: %s", self.source.slug, exc)
            raise

    def _undo_task(self) -> None:
        """Roll back what the interrupted head task scheduled: it stays at the head and its
        replay schedules every link again (none is left marked visited but never queued)."""
        if self._task_mark is None:
            return
        while len(self._pending) > self._task_mark:
            self._pending.pop()
        self._visited.difference_update(self._task_visited)
        self._task_mark, self._task_visited = None, []

    def _cut_head(self, exc: _FetchCut) -> None:
        """The visit's time limit cut the head task's fetch. The task moves behind the rest of
        the cursor, so the next visit starts with the URLs that were waiting behind it; cut
        ``MAX_FETCH_CUTS`` times, it fails for this crawl cycle (an error, so the coverage shows
        it and the cycle stays unclean; the next cycle rediscovers the URL). For
        ``premium_sections`` the time limit is the per-run bound (``max_seconds``), and reaching
        it is no budget stop (see :class:`_PremiumBudgetReached`)."""
        if self._premium is None:
            self._stats.budget_stop = str(exc)
        else:
            log.info("premium visit of %s stopped at its per-run bound: %s", self.source.slug, exc)
        task = self._pending[0]
        cuts = int(task.get("cuts") or 0) + 1
        if cuts >= MAX_FETCH_CUTS:
            reason = f"the visit time limit cut this fetch {cuts} times; skipped until the next crawl cycle"
            if task["kind"] == "catalog":
                self._stats.error(f"{task['url']}: {reason}")
                if self._archive_cycle is not None:
                    self._archive_cycle.catalog_failed = True
            elif self._archive_cycle is not None:
                raise SourceFetchStopped(
                    "http_failures",
                    f"the visit time limit cut the fetch {cuts} times at {redact_url(task['url'])}",
                )
            else:
                self._item_error(task["url"], reason)
            self._pending.popleft()
        else:
            self._pending[0] = {**task, "cuts": cuts}
            self._pending.rotate(-1)

    def _finish_cycle(self, cycle_clean: bool, *, interrupted: str | None = None) -> None:
        """Checkpoint the cursor. Idempotent, so a cutoff during it simply runs it again."""
        clean = cycle_clean and not self._stats.errors
        root = None
        if not self._pending and clean and self._root:
            # The whole cycle (possibly spread over several visits) finished without a failed
            # URL: the root catalog's validators are now safe, so an unchanged catalog is a
            # single 304 again instead of a full re-crawl every night.
            root = HttpResponse(
                str(self.source.url),
                str(self.source.url),
                int(self._root["status_code"]),
                self._root["headers"],
            )
        self._save_frontier(clean=clean, interrupted=interrupted, root=root)
        if self._archive_cycle is not None:
            self._archive_cycle.complete = not self._pending and interrupted is None

    @property
    def _archive_frontier_key(self) -> str:
        return f"archive:{self._config_sha}"

    def _load_frontier(self) -> dict[str, Any]:
        """The saved cursor, or ``{}`` when there is none for the current crawl config."""
        with self._sessions() as session:
            row = session.get(WebFrontier, self.source.id)
            if row is not None:
                if self._archive_cycle is not None and self._archive_frontier_key in row.state:
                    return row.state[self._archive_frontier_key]
                return row.state if row.config_sha == self._config_sha else {}
            # checkpoints written before the cursor table existed carried the URLs in events
            last = session.scalar(
                select(Event)
                .where(
                    Event.kind == "collector.web.frontier", Event.entity_id == str(self.source.id)
                )
                .order_by(Event.id.desc())
                .limit(1)
            )
        legacy = last.payload if last and last.payload.get("config_sha") == self._config_sha else {}
        return legacy if isinstance(legacy.get("pending"), list) else {}

    def _save_frontier(
        self, *, clean: bool, interrupted: str | None = None, root: HttpResponse | None = None
    ) -> None:
        """Upsert the cursor row (with ``root``, the completed cycle's root validators, in the
        same transaction). Every string is made JSONB-safe first; a database error is reported
        without the statement or PostgreSQL's quote of it, which would carry cursor URLs."""
        pending = list(self._pending)
        state = _jsonb_safe(
            {
                "pending": pending,
                "visited": sorted(self._visited) if pending else [],
                "root": self._root if pending else None,
                "clean": clean,
            }
        )
        archive = self._archive_cycle
        if archive is not None and pending:
            state["archive_cycle"] = _jsonb_safe(dataclasses.asdict(archive))
        saved_state = (
            {self._archive_frontier_key: state if pending else {}} if archive is not None else state
        )
        stmt = insert(WebFrontier).values(
            source_id=self.source.id, config_sha=self._config_sha, state=saved_state
        )
        if archive is not None:
            # Keep other months intact and replace the legacy cursor only for its own month.
            kept = case(
                (
                    WebFrontier.config_sha == self._config_sha,
                    WebFrontier.state.op("-")(
                        array(["pending", "visited", "root", "clean"], type_=Text)
                    ),
                ),
                else_=WebFrontier.state,
            )
            changes = {"state": kept.op("||")(stmt.excluded.state)}
        else:
            changes = {"config_sha": self._config_sha, "state": state}
        stmt = stmt.on_conflict_do_update(
            index_elements=["source_id"],
            set_={**changes, "updated_at": func.now()},
        )
        try:
            with self.engine.begin() as conn:
                if root is not None:
                    known = self._known.get(self._root_key)
                    self._save_state(
                        self._root_key,
                        root,
                        document_id=known.document_id if known else None,
                        session=conn,
                    )
                conn.execute(stmt)
                record_event(
                    conn,
                    "collector.web.frontier",
                    entity_type="source",
                    entity_id=self.source.id,
                    payload={  # counts only: the URLs (and credentials in them) stay in the row
                        "config_sha": self._config_sha,
                        "pending_count": len(pending),
                        "visited_count": len(state["visited"]),
                        "clean": clean,
                        "budget_stop": self._stats.budget_stop,
                        "interrupted": interrupted,
                    },
                )
        except SQLAlchemyError as exc:
            cause = type(getattr(exc, "orig", None) or exc).__name__
            raise _CheckpointFailed(f"saving the resume cursor failed ({cause})") from None

    def _time_up(self) -> bool:
        """The visit's wall time is spent. Less than a millisecond left counts: no fetcher can
        use it (``limit_to_deadline`` refuses it), so it must not fail URLs either."""
        return self._deadline is not None and deadline_passed(self._deadline, self._monotonic)

    def _check_budget(self) -> None:
        if self._time_up():
            if self._premium is not None:
                raise _PremiumBudgetReached(f"{SKIP_TIME_BUDGET}; pending URLs checkpointed")
            raise _CrawlDeferred("source time budget reached; pending URLs checkpointed")
        limits, stats = self._limits, self._stats
        if limits.pages is not None and stats.pages_fetched >= limits.pages:
            raise _CrawlDeferred(
                f"page budget reached ({limits.pages} pages); pending URLs checkpointed"
            )
        if limits.new_documents is not None and stats.documents_new >= limits.new_documents:
            raise _CrawlDeferred(
                f"new-document budget reached ({limits.new_documents}); pending URLs checkpointed"
            )

    # Link labels and article titles are untrusted page text. In the persisted cursor they are
    # normalized (``clean_line``: no NUL or other control characters) like the document fields
    # they end up in; PostgreSQL would reject a NUL and with it the whole checkpoint.

    def _schedule_document(self, link: DocumentLink, *, article=None) -> None:
        if not self._bounded:
            self._fetch_document(link, article=article)
        else:
            self._pending.append(
                {
                    "kind": "document",
                    "url": link.url,
                    "text": clean_line(link.text),
                    "article": [article[0], clean_line(article[1])] if article else None,
                }
            )

    def _schedule_page(self, link: DocumentLink) -> None:
        if not self._bounded:
            self._visit_page(link)
        else:
            self._pending.append({"kind": "page", "url": link.url, "text": clean_line(link.text)})

    def _mark_visited(self, key: str) -> None:
        # Journal first: undone if a cutoff interrupts the running task. The window's signal
        # can land between these two lines; this order then leaves a journaled key that was
        # never marked (its rollback is a no-op), never a key marked visited but not journaled,
        # which the checkpoint would keep although no task will fetch it.
        if self._task_mark is not None:
            self._task_visited.append(key)
        self._visited.add(key)

    def _visit_catalog(self, url: str) -> None:
        key = canonical_url(url)
        self._visited.add(key)
        try:
            response = self._fetch(url, key, catalog=True)
        except (httpx.HTTPError, UnicodeError) as exc:
            raise _CatalogFailed(f"catalog {url}: {exc}") from exc
        if response.not_modified:
            self._count_known(key)
            return
        is_sitemap = self._is_sitemap(response)
        if (
            self._archive_cycle is not None
            and url.split("?", 1)[0].endswith(".xml")
            and not is_sitemap
        ):
            raise _CatalogFailed(f"expected a sitemap at {url}, got {response.content_type}")
        if self._document_only:
            if not is_document_url(response.final_url, response.content_type) or is_sitemap:
                raise _CatalogFailed(f"expected a document at {url}, got {response.content_type}")
            self._store_document(response, key)
            return
        if is_sitemap:
            # A URL set's validators cover its own entries. A sitemap index lists child
            # sitemaps that change on their own, so its 304 says nothing about them: an index's
            # validators are never kept, and every cycle walks its children again.
            index = self._is_sitemap_index(response)
            if not index:
                self._remember_root(response, key)
            errors_before = len(self._stats.errors)
            self._visit_sitemap(response)
            if len(self._stats.errors) == errors_before and not self._bounded and not index:
                self._save_state(key, response, document_id=None)
            return
        if is_document_url(response.final_url, response.content_type):
            # a rolling document at the source URL: its fetch state carries the document, which
            # the end-of-cycle root save must never replace
            self._store_document(response, key)
            return
        self._remember_root(response, key)
        subtree_ok = self._crawl_links(response)
        if subtree_ok and not self._bounded:
            self._save_state(key, response, document_id=None)

    @property
    def _rereads_catalog(self) -> bool:
        """A recovery crawl (``crawl_budget_seconds``; every paginated catalog is one) reads its
        catalog in full every crawl cycle, as it did before Q10a: what the catalog leads to
        changes on its own, so the catalog's 304 cannot vouch for it. A paginated catalog's
        later pages gain entries that only the pages before them name (a listing in date order
        gains them on its last page), and the article pages and URL-set entries scanned for
        links gain documents while keeping no validators of their own. Such a catalog keeps no
        validators; documents (a rolling one at the source URL too) keep theirs and stay
        conditional GETs. Other sources keep the root's validators once a cycle drains cleanly,
        as their visits always did, so an unchanged catalog stays one 304."""
        return self._cfg.crawl_budget_seconds is not None

    def _remember_root(self, response: HttpResponse, key: str) -> None:
        """Keep the root catalog's validators of this crawl cycle until the cycle completes
        (a recovery crawl keeps none, see ``_rereads_catalog``)."""
        if not (self._bounded and key == self._root_key) or self._rereads_catalog:
            return
        self._root = (
            {
                "status_code": response.status_code,
                "headers": {
                    name: value
                    for name, value in (
                        ("etag", response.validators.etag),
                        ("last-modified", response.validators.last_modified),
                    )
                    if value
                },
            }
            if response.validators
            else None
        )

    def _crawl_links(self, response: HttpResponse) -> bool:
        """Process the links of a catalog or article page. True when nothing below failed."""
        errors_before = len(self._stats.errors)
        links = self._eligible_links(response, catalog=True)
        direct = [lk for lk in links if is_document_url(lk.url)]
        pages = [
            lk for lk in links if not is_document_url(lk.url) and is_fetchable_page_url(lk.url)
        ]
        for link in direct:
            self._schedule_document(link)
        for link in pages:
            self._schedule_page(link)
        if self._cfg.pagination_selector:
            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup.select(self._cfg.pagination_selector):
                for link in extract_links(str(tag), response.final_url):
                    key = canonical_url(link.url)
                    if (
                        origin_of(link.url) == origin_of(response.final_url)
                        and key not in self._visited
                    ):
                        self._mark_visited(key)
                        self._pending.append({"kind": "catalog", "url": link.url})
        return len(self._stats.errors) == errors_before

    @staticmethod
    def _is_sitemap(response: HttpResponse) -> bool:
        body = response.text.lstrip()[:512].lower()
        return "<sitemapindex" in body or "<urlset" in body

    @staticmethod
    def _is_sitemap_index(response: HttpResponse) -> bool:
        return "<sitemapindex" in response.text.lstrip()[:512].lower()

    def _visit_sitemap(self, response: HttpResponse) -> None:
        """Follow index children recursively and process URL-set entries normally."""
        is_index = self._is_sitemap_index(response)
        for link in self._eligible_links(response, catalog=True, navigation=is_index):
            if is_index:
                if self._archive_cycle is not None:
                    self._pending.append({"kind": "catalog", "url": link.url})
                else:
                    self._schedule_page(link)
            elif is_document_url(link.url):
                self._schedule_document(link)
            elif is_fetchable_page_url(link.url):
                self._schedule_page(link)

    def _eligible_links(
        self, response: HttpResponse, *, catalog: bool = False, navigation: bool = False
    ) -> list[DocumentLink]:
        content = response.text
        if (
            self._cfg.catalog_link_selector
            and not self._is_sitemap(response)
            and "json" not in response.content_type
        ):
            content = "".join(
                str(tag)
                for tag in BeautifulSoup(content, "html.parser").select(
                    self._cfg.catalog_link_selector
                )
            )
        found = extract_links(content, response.final_url, content_type=response.content_type)
        if catalog:  # XHR/JSON bodies a browser captured while rendering the catalog
            for body in response.extra_link_bodies:
                found.extend(
                    extract_links(body, response.final_url, content_type="application/json")
                )
        if catalog and self._cfg.reverse_link_order:
            found.reverse()
        out: list[DocumentLink] = []
        for link in found:
            key = canonical_url(link.url)
            eligible = self._filter.allowed(link.url) and (
                self._cfg.follow_legal_pages or not is_legal_boilerplate_link(link.url, link.text)
            )
            if navigation:
                eligible = (
                    origin_of(link.url) == origin_of(response.final_url)
                    and link.url.split("?", 1)[0].endswith(".xml")
                    and UrlFilter(self._cfg.sitemap_allow).allowed(link.url)
                )
            if key in self._visited or not eligible:
                continue
            self._mark_visited(key)
            out.append(link)
        return out

    def _item_error(self, url: str, reason: str) -> None:
        self._stats.error(f"{url}: {reason}")
        archive = self._archive_cycle
        if archive is not None:
            archive.error_count += 1
            if len(archive.errors) < MAX_ERRORS_KEPT:
                archive.errors.append(
                    _jsonb_safe(
                        {
                            "url": self._redact(redact_url(url)),
                            "reason": self._redact(reason)[:MAX_ERROR_CHARS],
                        }
                    )
                )

    def _fetch_document(
        self, link: DocumentLink, *, article: tuple[str, str | None] | None = None
    ) -> None:
        key = canonical_url(link.url)
        try:
            response = self._fetch(link.url, key)
        except (httpx.HTTPError, UnicodeError) as exc:
            self._item_error(link.url, str(exc))
            return
        if response.not_modified:
            self._count_known(key)
            return
        if not is_document_url(response.final_url, response.content_type):
            # a "document" link that served a page (error page, login wall, interstitial): the
            # child is incomplete, so the parent must not save validators and is retried
            self._item_error(
                link.url, f"expected a document, got {response.content_type or 'unknown type'}"
            )
            return
        self._store_document(response, key, link=link, article=article)

    def _refetch_article(self, document_id: uuid.UUID, version: int, url: str) -> None:
        with self._sessions() as session:
            document = session.get(Document, document_id)
            if (
                document is None
                or document.source_id != self.source.id
                or document.content_version != version
                or document.url != url
            ):
                return
            title = document.title
        if not self._filter.allowed(url) or not is_fetchable_page_url(url):
            raise SourceConfigError("queued article no longer matches the source URL policy")
        if not self._cfg.capture_articles:
            raise SourceConfigError("queued article no longer has an article fetch path")
        self._known[canonical_url(url)] = _Known(Validators(), document_id, None)
        self._visit_page(DocumentLink(url, title))

    def _visit_page(self, link: DocumentLink) -> None:
        key = canonical_url(link.url)
        if self._premium is not None:
            known = self._known.get(key)
            if (
                self._article_refetch is None
                and known is not None
                and known.document_id is not None
            ):
                self._count_known(key)  # a stored premium article is never read again
                return
            if self._premium_articles >= self._premium.max_articles:
                raise _PremiumBudgetReached(f"{SKIP_ARTICLE_BUDGET}; pending URLs checkpointed")
            self._premium_articles += 1
        try:
            response = self._fetch(link.url, key)
        except (httpx.HTTPError, UnicodeError) as exc:
            self._item_error(link.url, str(exc))
            return
        if response.not_modified:
            self._count_known(key)
            return
        if self._archive_cycle is not None and self._archive_body_selector:
            if document_kind(response.final_url, response.content_type) != "html":
                self._item_error(
                    link.url, f"expected HTML, got {response.content_type or 'unknown type'}"
                )
            else:
                self._store_document(response, key, link=link)
            return
        if self._premium is not None and (marker := detect_paywall_stub(response.text, "")):
            # The session no longer reads this article: never store the teaser as the article.
            self._stats.error(f"{link.url}: paywall stub ({marker}); is the session still valid?")
            return
        if self._is_sitemap(response):
            index = self._is_sitemap_index(response)  # an index's 304 would hide its children
            errors_before = len(self._stats.errors)
            self._visit_sitemap(response)
            if len(self._stats.errors) == errors_before and not self._bounded and not index:
                self._save_state(key, response, document_id=None)
            return
        if is_document_url(response.final_url, response.content_type):
            self._store_document(response, key, link=link)
            return
        if self._cfg.capture_articles:
            self._store_document(response, key, link=link)
            return
        errors_before = len(self._stats.errors)
        title = self._page_title(response, link)
        for doc_link in self._eligible_links(response):
            if is_document_url(doc_link.url):  # hop 2: documents only, never followed further
                self._schedule_document(doc_link, article=(response.final_url, title))
        if len(self._stats.errors) == errors_before and not self._bounded:
            self._save_state(key, response, document_id=None)

    def _page_title(self, response: HttpResponse, link: DocumentLink) -> str | None:
        return html_title(response.content, fallback=link.text)

    # -- fetching and state ----------------------------------------------------------------

    def _fetch(self, url: str, key: str, *, catalog: bool = False) -> HttpResponse:
        assert self._client is not None
        self._check_budget()
        known = self._known.get(key)
        validators = (
            known.validators if known and known.config_sha == self._config_sha else Validators()
        )
        if catalog and self._rereads_catalog and not (known and known.document_id):
            # never conditional, even with a root ETag on record from an older collector: a 304
            # would end the cycle before the pages the catalog leads to are read (a document at
            # the source URL keeps its conditional GET)
            validators = Validators()
        # A committed FetchState may outlive a lost raw file. An unconditional fetch
        # repairs it; a 304 would otherwise make the missing blob permanent.
        if known and known.document_id and validators:
            with self._sessions() as session:
                doc = session.get(Document, known.document_id)
                if (
                    doc is None
                    or not doc.blob_sha
                    or not self.blobs.path_for(doc.blob_sha).is_file()
                    or (self._require_parse_success and doc.meta.get("parse_error"))
                ):
                    validators = Validators()
        # every request counts against the page budget, answered or not: a run of failing
        # links must not outrun it
        self._stats.pages_fetched += 1
        try:
            try:
                with self._fetch_deadline():
                    response = self._client.get(url, validators or None, discover=catalog)
                vendor = detect_bot_challenge(response.status_code, response.text, response.headers)
                if vendor:
                    raise BotChallengeError(vendor, response.final_url, response.status_code)
            except BrowserRunDeadlineError:
                if self._premium is None:
                    raise
                # max_seconds ran out during this fetch: nothing of it is kept, and like any
                # fetch the visit's time limit cuts, its URL moves behind the rest of the cursor
                # (MAX_FETCH_CUTS), so an article that hangs cannot hold the section's others
                raise _FetchCut(
                    f"{SKIP_TIME_BUDGET} during a fetch; pending URLs checkpointed"
                ) from None
            except BotChallengeError as exc:
                if self._archive_cycle is not None:
                    raise SourceFetchStopped("bot_challenge", str(exc)) from exc
                raise _SourceBlocked(f"{url}: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                failed = exc.response
                vendor = detect_bot_challenge(failed.status_code, failed.text, failed.headers)
                if vendor:
                    if self._archive_cycle is not None:
                        raise SourceFetchStopped(
                            "bot_challenge", f"{redact_url(url)} ({vendor})"
                        ) from exc
                    raise _SourceBlocked(f"{url}: bot challenge ({vendor})") from exc
                raise
        except (httpx.HTTPError, TimeoutError) as exc:
            if self._time_up():
                # the fetch (or a backoff or pacing wait in it) ran into the visit's wall-time
                # limit: not a failed URL yet; the cursor retries it behind the others
                raise _FetchCut(
                    "source time budget reached during a fetch; pending URLs checkpointed"
                ) from exc
            if self._archive_cycle is not None and not catalog:
                status = (
                    exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                )
                if status not in ARCHIVE_ITEM_UNAVAILABLE_STATUSES:
                    reason = "rate_limited" if status == 429 else "http_failures"
                    raise SourceFetchStopped(reason, redact_url(url)) from exc
            raise
        if response.not_modified:
            self._stats.not_modified += 1
        self._progress()
        return response

    @contextlib.contextmanager
    def _fetch_deadline(self):
        """Hand the fetcher what is left of the visit's wall time: a single request must not
        outlive the budget (HTTP, curl_cffi and browser fetchers all honour the deadline)."""
        if self._deadline is None:
            yield
            return
        with response_deadline(self._deadline, self._monotonic):
            yield

    def _archive_day(self, published: datetime | None, date_only: bool) -> date | None:
        if published is None:
            return None
        if self._archive_body_selector and not date_only:
            publisher_tz = resolve_tzinfo(
                resolve_publisher_timezone(self.source.slug, self.source.config)
            )
            if publisher_tz:
                return published.astimezone(publisher_tz[0]).date()
        return published.date()

    def _count_known(self, key: str) -> None:
        known = self._known.get(key)
        if known and known.document_id is not None:
            if self._published_at_range is not None:
                with self._sessions() as session:
                    doc = session.get(Document, known.document_id)
                    published = (
                        self._archive_day(
                            doc.published_at, bool(doc.meta.get("published_at_date_only"))
                        )
                        if doc
                        else None
                    )
                first, last = self._published_at_range
                if published is None:
                    self._item_error(key, "publication date is unknown for archive range")
                    return
                if not first <= published <= last:
                    return
            if self._backfill or self._document_metadata:
                with self._sessions() as session, session.begin():
                    doc = session.get(Document, known.document_id)
                    if doc is not None:
                        if self._backfill:
                            doc.backfill = True
                        metadata = dict(self._document_metadata)
                        if self._backfill:
                            metadata["backfill"] = True
                            doc.backfill = True
                        if metadata:
                            doc.meta = keep_premium_provenance(doc.meta, {**doc.meta, **metadata})
                        anchor_date = self._document_metadata.get("published_at")
                        if anchor_date:
                            doc.published_at = datetime.combine(
                                date.fromisoformat(anchor_date), datetime.min.time(), UTC
                            )
                        authors = self._document_metadata.get("authors")
                        if authors:
                            doc.authors = authors
                        doc_type = self._document_metadata.get("doc_type")
                        if doc_type:
                            doc.doc_type = doc_type
                        if self._document_metadata.get("publisher") and not doc.title:
                            doc.title = (
                                f"{self._document_metadata['publisher']} "
                                f"{self._document_metadata.get('horizon', '')} outlook"
                            ).strip()
            self._stats.documents_seen += 1
            self._stats.documents_unchanged += 1

    def _load_known(self) -> None:
        with self._sessions() as session:
            for state in session.scalars(
                select(FetchState).where(FetchState.source_id == self.source.id)
            ):
                self._known[state.url_key] = _Known(
                    Validators(state.etag, state.last_modified), state.document_id, state.config_sha
                )

    def _save_state(
        self,
        key: str,
        response: HttpResponse,
        *,
        document_id: uuid.UUID | None,
        session: Session | Connection | None = None,
        content_sha: str | None = None,
    ) -> None:
        validators = response.validators
        values = {
            "source_id": self.source.id,
            "url_key": key,
            "etag": validators.etag,
            "last_modified": validators.last_modified,
            "content_sha256": content_sha,
            "config_sha": self._config_sha,
            "document_id": document_id,
            "last_status_code": response.status_code,
            "last_fetched_at": self._now(),
        }
        update = {k: v for k, v in values.items() if k not in ("source_id", "url_key")}
        stmt = insert(FetchState).values(**values)
        stmt = stmt.on_conflict_do_update(index_elements=["source_id", "url_key"], set_=update)
        if session is not None:
            session.execute(stmt)
        else:
            with self.engine.begin() as conn:
                conn.execute(stmt)
        self._known[key] = _Known(validators, document_id, self._config_sha)

    # -- storing ---------------------------------------------------------------------------

    def _store_document(
        self,
        response: HttpResponse,
        key: str,
        *,
        link: DocumentLink | None = None,
        article: tuple[str, str | None] | None = None,
    ) -> None:
        with self._sessions() as session, session.begin():
            now = self._now()
            kind = document_kind(response.final_url, response.content_type)
            link_text = clean_line(link.text) if link else None
            parsed = self._parse(response, kind, link_text, now)
            if parsed.error and self._require_parse_success:
                # Anchor completion requires a successful parse, not merely a 200 response.
                # Keep the raw evidence, but save neither a document nor HTTP validators:
                # conditional GETs could otherwise turn this failure into a permanent 304.
                self._item_error(response.final_url, f"parse failed: {parsed.error}")
                self.blobs.put(session, response.content, response.content_type or None)
                return
            if parsed.error and self._published_at_range is not None:
                self._item_error(response.final_url, f"parse failed: {parsed.error}")
            if self._published_at_range is not None:
                published = self._archive_day(parsed.published_at, parsed.published_at_date_only)
                first, last = self._published_at_range
                if published is not None and not first <= published <= last:
                    return
                if published is None and (self._archive_cycle is None or not parsed.error):
                    self._item_error(
                        response.final_url, "publication date is unknown for archive range"
                    )
            text = clean_text(parsed.text) if parsed.text else None
            title = parsed.title or link_text or (clean_line(article[1]) if article else None)
            meta: dict[str, Any] = {
                "collector": "web",
                "untrusted_content": True,
                "license_class": self.source.license_class.value,
                "requested_url": response.requested_url,
                "final_url": response.final_url,
                "canonical_url": canonical_url(response.final_url),
                "status_code": response.status_code,
                "content_type": response.content_type,
                "parser": parsed.parser,
            }
            if self._backfill:
                meta["backfill"] = True
            meta.update(self._document_metadata)
            if self._premium is not None:
                meta.update(premium_body_meta())  # keep the stored-session provenance
            if self._cfg.access_mode != "public_http":
                meta["access_mode"] = self._cfg.access_mode
            if response.validators.etag:
                meta["etag"] = response.validators.etag
            if response.validators.last_modified:
                meta["last_modified"] = response.validators.last_modified
            if link_text:
                meta["link_text"] = link_text
            if article:
                meta["article_url"] = article[0]
                if article[1]:
                    meta["article_title"] = clean_line(article[1])
            if parsed.layout_skipped:
                meta["layout_skipped"] = parsed.layout_skipped
            if parsed.error:
                meta["parse_error"] = parsed.error[:MAX_ERROR_CHARS]
            if parsed.published_at_date_only:
                meta["published_at_date_only"] = True
            if parsed.published_at_tz:
                meta["published_at_tz"] = parsed.published_at_tz
            if self._archive_body_selector:
                meta["tags"] = parsed.tags
                meta["published_at_raw"] = parsed.published_at_raw
            mime = response.content_type or None
            if self._article_refetch is not None:
                requested_id, version, url = self._article_refetch
                current = session.get(Document, requested_id, with_for_update=True)
                if current is None or current.content_version != version or current.url != url:
                    return
                if not text or text == current.clean_text:
                    self._stats.error("queued article still has no full-text body")
                    return
            sha = self.blobs.put(session, response.content, mime)
            known = self._known.get(key)
            existing = (
                session.get(Document, known.document_id) if known and known.document_id else None
            )
            if existing is not None and existing.source_id != self.source.id:
                existing = None
            outcome = "unchanged"
            if existing is None:
                existing = session.scalars(
                    select(Document).where(
                        Document.source_id == self.source.id, Document.blob_sha == sha
                    )
                ).first()
                if existing is not None:
                    outcome = "duplicate"
                    aliases = list(existing.meta.get("alias_urls", []))
                    if response.final_url != existing.url and response.final_url not in aliases:
                        existing.meta = {
                            **existing.meta,
                            "alias_urls": [*aliases, response.final_url],
                        }
            # Provenance: a body once read through a premium session stays marked, whichever
            # configuration refreshes the document later (mi.core.redistribution), and so
            # does a copy of it this source stores under another row (_premium_twin).
            was_premium = (
                existing is not None and is_premium_body(existing.meta)
            ) or self._premium_twin(session, text, response.final_url)
            if existing is None:
                evt_time = document_event_time(
                    published_at=parsed.published_at,
                    first_seen_at=now,
                    ingested_at=now,
                )
                cluster_id = assign_story_cluster(
                    session,
                    title=title,
                    clean_text=text,
                    event_time=evt_time,
                    blob_sha=sha,
                )
                doc = Document(
                    source_id=self.source.id,
                    blob_sha=sha,
                    url=response.final_url,
                    title=title,
                    lang=ingestion_lang(parsed.lang, text, self._cfg.language),
                    authors=parsed.authors,
                    doc_type=kind,
                    published_at=parsed.published_at,
                    published_at_confidence=parsed.published_at_confidence,
                    published_at_tz=parsed.published_at_tz,
                    first_seen_at=now,
                    ingested_at=now,
                    available_at=now,
                    edited_at=parsed.edited_at,
                    content_version=1,
                    story_cluster_id=cluster_id,
                    text_sha256=sha256_text(text) if text else None,
                    clean_text=text,
                    backfill=self._backfill,
                    meta=meta,
                )
                session.add(doc)
                session.flush()
                sync_document_chunks(session, doc.id, text)
                existing, outcome = doc, "new"
            elif outcome != "duplicate" and (
                existing.blob_sha != sha or self._article_refetch is not None
            ):
                previous = [*existing.meta.get("previous_blob_shas", []), existing.blob_sha]
                revisions = replace_document_content(existing, text=text, blob_sha=sha, now=now)
                existing.title = title or existing.title
                existing.authors = parsed.authors or existing.authors
                existing.published_at = parsed.published_at or existing.published_at
                if parsed.published_at is not None:
                    existing.published_at_confidence = parsed.published_at_confidence
                    existing.published_at_tz = parsed.published_at_tz
                existing.edited_at = (
                    parsed.edited_at if self._archive_body_selector else parsed.edited_at or now
                )
                existing.available_at = max(existing.available_at, now)
                if self._archive_cycle is not None:
                    existing.ingested_at = now
                existing.backfill = existing.backfill or self._backfill
                evt_time = document_event_time(
                    published_at=existing.published_at,
                    first_seen_at=existing.first_seen_at,
                    ingested_at=existing.ingested_at,
                )
                cluster_id = assign_story_cluster(
                    session,
                    title=existing.title,
                    clean_text=text,
                    event_time=evt_time,
                    blob_sha=sha,
                    exclude_doc_id=existing.id,
                )
                existing.story_cluster_id = cluster_id
                existing.meta = keep_premium_provenance(
                    existing.meta,
                    {
                        **meta,
                        "previous_blob_shas": [p for p in previous if p],
                        "revisions": revisions,
                    },
                )
                session.flush()
                sync_document_chunks(session, existing.id, text)
                outcome = "updated"
            if self._backfill:
                existing.backfill = True
            if self._backfill or self._document_metadata:
                existing.meta = {
                    **existing.meta,
                    **self._document_metadata,
                    **({"backfill": True} if self._backfill else {}),
                }
            marker = premium_body_meta()
            if (self._premium is not None or was_premium) and any(
                existing.meta.get(key) != value for key, value in marker.items()
            ):
                # Read through the session now (e.g. a duplicate of a page stored before
                # premium_sections was enabled), or by an earlier revision: never shareable.
                existing.meta = {**existing.meta, **marker}
            self._save_state(
                key, response, document_id=existing.id, session=session, content_sha=sha
            )
        stats = self._stats
        stats.documents_seen += 1
        if outcome == "new":
            stats.documents_new += 1
        elif outcome == "updated":
            stats.documents_updated += 1
        elif outcome == "duplicate":
            stats.documents_duplicate += 1
        else:
            stats.documents_unchanged += 1

    def _premium_twin(self, session: Session, text: str | None, final_url: str) -> bool:
        """Whether this source already holds a premium body (read through its stored session by
        ``premium_sections``) of the article being stored: the same text, or the same canonical
        URL (a new link that redirects to it). The body stored now is then that premium body
        again and is marked too, whatever this crawl's configuration. Only an
        ``authenticated_manual`` crawl of the same source matches: other sources (a public
        outlet republishing a text included) are never caught (mi.core.redistribution)."""
        if self._premium is not None or self._cfg.access_mode != "authenticated_manual":
            return False  # premium_sections marks its rows anyway; other modes read no session
        same_article = [Document.meta["canonical_url"].astext == canonical_url(final_url)]
        if text:
            same_article.append(Document.text_sha256 == sha256_text(text))
        twin = session.scalar(
            select(Document.id)
            .where(
                Document.source_id == self.source.id,
                premium_body(Document.meta),
                or_(*same_article),
            )
            .limit(1)
        )
        return twin is not None

    def _parse(
        self, response: HttpResponse, kind: str, link_text: str | None, now: datetime
    ) -> ParsedDocument:
        default_tz = resolve_publisher_timezone(self.source.slug, self.source.config)
        try:
            if kind == "html":
                charset = None
                ctype = response.headers.get("content-type", "")
                if "charset=" in ctype:
                    charset = ctype.split("charset=", 1)[1].split(";")[0].strip(' "')
                parsed = parse_html(
                    response.content,
                    url=response.final_url,
                    now=now,
                    header_charset=charset,
                    fallback_title=link_text,
                    default_lang=self._cfg.language,
                    default_tz=default_tz,
                    body_selector=self._archive_body_selector,
                    capture_article_metadata=bool(self._archive_body_selector),
                    publication_metadata_only=bool(self._archive_body_selector),
                )
                if (
                    self._archive_body_selector
                    and parsed.edited_at
                    and (parsed.published_at is None or parsed.edited_at <= parsed.published_at)
                ):
                    parsed = dataclasses.replace(parsed, edited_at=None)
                return parsed
            if kind == "pdf":
                return parse_pdf(
                    response.content,
                    now=now,
                    fallback_title=link_text,
                    default_tz=default_tz,
                )
        except Exception as exc:  # a parser bug must not lose the raw bytes
            error = redact_text(f"{type(exc).__name__}: {exc}", self._stats.secrets)
            log.warning("parse failed for %s: %s", redact_url(response.final_url), error)
            return ParsedDocument(text=None, parser="failed", error=error)
        return ParsedDocument(text=None, parser="none")
