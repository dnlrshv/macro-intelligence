"""Optional premium collection through a stored, authorized session (``authenticated_manual``).

Two uses share this policy:

* ``premium_full_text`` on a ``premium`` RSS source: an item whose link is on a premium session
  host (WSJ, Barron's, FT, Sponsr) has its full article read through the stored session
  (:class:`~mi.collectors.rss.RssCollector`);
* ``premium_sections`` on an ``authenticated_manual`` web source: a section page (e.g. a
  Barron's section) and the articles it links (:class:`~mi.collectors.web.WebCollector`).

Both are **off by default per source** (``enabled: false`` unless configured), run in the **night
window only** (premium sources are refused daytime light access), are **bounded per run** (``max_articles`` fetched, ``max_seconds``
of wall time, which also bounds the browser's pacing, slot wait, launch and navigation) and are **skipped cleanly**, with a reason and no error or browser launch, when the
stored session is missing, unreadable, expired, expiring (fewer than ``min_session_days`` left)
or stale. Bodies stay under the guarded data root, carry the source's ``premium`` license class
and retain their stored-session provenance. Cookies and article text never reach logs or errors.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

from sqlalchemy import Uuid, and_, case, false, func, literal, or_, select
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Session

from mi.collectors.browser import AUTHENTICATED_JITTER_SECONDS, BrowserClient, BrowserSettings
from mi.collectors.links import is_fetchable_page_url
from mi.collectors.redact import redact_text
from mi.collectors.sessions import (
    PREMIUM_HOSTS,
    SESSION_MAX_AGE_DAYS,
    SessionError,
    SessionInfo,
    load_session,
    premium_source_for_url,
)
from mi.collectors.sources import RSS_SOURCE_TYPES, CrawlConfig, SourceConfigError
from mi.collectors.urls import UrlFilter
from mi.core.redistribution import not_premium_body
from mi.core.settings import get_settings
from mi.db.events import record_event
from mi.db.models import Document, Event, LicenseClass, Source
from mi.ops.window import utc_now

STATUS_SKIPPED = "skipped"  # a premium visit that did not run (no browser, not an error)
DEFAULT_MAX_ARTICLES = 20
DEFAULT_MAX_SECONDS = 900.0
DEFAULT_MIN_SESSION_DAYS = 1.0
# An item whose premium fetch failed this many times (paywall stub, challenge, error) is left as
# its summary.
MAX_PREMIUM_ATTEMPTS = 3

SKIP_DISABLED = "premium_disabled"
SKIP_SESSION_MISSING = "premium_session_missing"
SKIP_SESSION_EXPIRED = "premium_session_expired"
SKIP_SESSION_EXPIRING = "premium_session_expiring"
SKIP_SESSION_STALE = "premium_session_stale"
SKIP_ARTICLE_BUDGET = "premium_article_budget"
SKIP_TIME_BUDGET = "premium_time_budget"

_POLICY_KEYS = frozenset({"enabled", "max_articles", "max_seconds", "min_session_days"})


@dataclass(frozen=True)
class PremiumPolicy:
    enabled: bool = False
    max_articles: int = DEFAULT_MAX_ARTICLES
    max_seconds: float = DEFAULT_MAX_SECONDS
    min_session_days: float = DEFAULT_MIN_SESSION_DAYS

    @classmethod
    def from_config(cls, raw: Any, where: str) -> PremiumPolicy:
        """Parse a ``premium_full_text`` / ``premium_sections`` block (``None``: off)."""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise SourceConfigError(f"{where} must be a mapping")
        unknown = set(raw) - _POLICY_KEYS
        if unknown:
            raise SourceConfigError(f"{where}: unknown keys {sorted(map(str, unknown))}")
        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise SourceConfigError(f"{where}.enabled must be true or false")
        try:
            max_articles = raw.get("max_articles", DEFAULT_MAX_ARTICLES)
            if isinstance(max_articles, bool) or int(max_articles) != max_articles:
                raise ValueError("max_articles must be an integer")
            max_articles = int(max_articles)
            max_seconds = float(raw.get("max_seconds", DEFAULT_MAX_SECONDS))
            min_days = float(raw.get("min_session_days", DEFAULT_MIN_SESSION_DAYS))
        except (TypeError, ValueError) as exc:
            raise SourceConfigError(f"{where}: {exc}") from exc
        if max_articles < 1:
            raise SourceConfigError(f"{where}.max_articles must be at least 1")
        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise SourceConfigError(f"{where}.max_seconds must be finite and positive")
        if not math.isfinite(min_days) or min_days < 0:
            raise SourceConfigError(f"{where}.min_session_days must be finite and >= 0")
        return cls(enabled, max_articles, max_seconds, min_days)

    def to_config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_articles": self.max_articles,
            "max_seconds": self.max_seconds,
            "min_session_days": self.min_session_days,
        }


class PremiumBudget:
    """One run's allowance: ``max_articles`` premium fetches within ``max_seconds``, until the
    source halts it (:meth:`halt`, e.g. on a bot challenge). A worker shares one per source
    across every job it runs for that source (the feed poll and the deferred jobs, see
    :func:`mi.collectors.scheduler.work`), so a halt holds for all of them, not only for the
    job that saw it."""

    def __init__(
        self, policy: PremiumPolicy, *, monotonic: Callable[[], float] = time.monotonic
    ) -> None:
        self.max_articles = policy.max_articles
        self.monotonic = monotonic  # the clock of ``deadline``; the browser shares it
        self.max_seconds = policy.max_seconds
        self.deadline: float | None = None
        self.used = 0
        self.halted: str | None = None

    def halt(self, reason: str) -> None:
        """No further premium request in this run (the first reason is kept)."""
        if self.halted is None:
            self.halted = reason

    def exhausted(self) -> str | None:
        if self.halted is not None:
            return self.halted
        if self.used >= self.max_articles:
            return SKIP_ARTICLE_BUDGET
        if self.deadline is not None and self.monotonic() >= self.deadline:
            return SKIP_TIME_BUDGET
        return None

    def start(self) -> None:
        """Start the clock once, at the first session-gated request."""
        if self.deadline is None:
            self.deadline = self.monotonic() + self.max_seconds

    def spend(self) -> None:
        self.start()
        self.used += 1

    def remaining_seconds(self) -> float:
        if self.deadline is None:
            return self.max_seconds
        return max(0.0, self.deadline - self.monotonic())


@dataclass(frozen=True)
class SessionGate:
    info: SessionInfo | None
    skip_reason: str | None = None
    detail: str = ""  # redacted, never a cookie value

    @property
    def usable(self) -> bool:
        return self.info is not None and self.skip_reason is None


def session_gate(
    data_root: Path,
    url: str,
    policy: PremiumPolicy,
    *,
    override: str | None = None,
    now: float | None = None,
) -> SessionGate:
    """Whether the stored session for ``url``'s host may be used for this run."""
    try:
        info = load_session(data_root, url, override=override, now=now)
    except SessionError as exc:
        detail = redact_text(str(exc))
        reason = SKIP_SESSION_EXPIRED if exc.expired_at is not None else SKIP_SESSION_MISSING
        return SessionGate(None, reason, detail)
    if info.days_remaining is not None and info.days_remaining < policy.min_session_days:
        return SessionGate(
            info,
            SKIP_SESSION_EXPIRING,
            f"{info.source} session expires in {info.days_remaining:.1f}d "
            f"(< min_session_days {policy.min_session_days:g}); log in again",
        )
    if info.stale:
        return SessionGate(
            info,
            SKIP_SESSION_STALE,
            f"{info.source} session is {info.age_days:.0f} days old with no known expiry",
        )
    return SessionGate(info)


def session_key(url: str | None) -> str | None:
    """The stored-session key (``wsj``/``barrons``/``ft``/``sponsr``) for ``url``'s host."""
    return premium_source_for_url(url)


def premium_article_link(link: str | None, url_filter: UrlFilter) -> bool:
    """Whether an RSS item points at an article eligible for a publisher session."""
    return bool(
        isinstance(link, str)
        and session_key(link) is not None
        and urlparse(link).scheme == "https"
        and is_fetchable_page_url(link)
        and url_filter.allowed(link)
    )


PREMIUM_ITEM_KEY = "premium_feed_item"
_SESSION_AVAILABILITY = "collector.premium.session_availability"


def premium_rss_sources() -> Any:
    """Enabled registry sources whose RSS summaries are owed a session fetch."""
    return and_(
        Source.enabled.is_(True),
        Source.license_class == LicenseClass.PREMIUM,
        or_(
            Source.config["collector_kind"].astext == "rss",
            Source.config["collector_kind"].astext.is_(None)
            & Source.source_type.in_(RSS_SOURCE_TYPES),
        ),
        Source.config["premium_full_text"]["enabled"].astext == "true",
    )


def premium_rss_summary() -> Any:
    """Stored RSS summaries, including rows captured before premium fetching was enabled."""
    meta = Document.meta
    return and_(
        or_(
            meta["collector"].astext.is_not_distinct_from("rss"),
            meta["feed_entry_sha"].astext.is_not(None),
        ),
        not_premium_body(meta),
        meta["full_text_fetched"].astext.is_distinct_from("true"),
        meta["has_article_body"].astext.is_distinct_from("true"),
        func.coalesce(meta["premium_full_text_attempts"].astext, "0").in_(
            [str(attempt) for attempt in range(MAX_PREMIUM_ATTEMPTS)]
        ),
    )


def _premium_rss_article_link() -> Any:
    item = Document.meta[PREMIUM_ITEM_KEY]
    legacy_link = func.coalesce(
        func.nullif(Document.meta["feed_link"].astext, ""),
        Document.url,
    )
    return case(
        (item.astext.is_not(None) & (item != literal({}, type_=JSONB)), item["link"].astext),
        else_=legacy_link,
    )


def premium_rss_article_host() -> Any:
    link = _premium_rss_article_link()
    return func.coalesce(func.substring(func.lower(link), r"^https://([^:/?#]+)(?=[:/?#]|$)"), "")


def awaiting_premium_full_text(
    session: Session, *, observe: bool = False, document_ids: Sequence[UUID] | None = None
) -> Any:
    """Current SQL hold independent of past document decisions.

    Grace starts at cookie expiry, at the stale age threshold, or at the first observation
    of a missing session. Premium web sections reject paywall summaries before storage.
    """
    if document_ids is not None and not document_ids:
        return false()
    url_filters = {}
    sources = select(Source.id, Source.url, Source.config).where(premium_rss_sources())
    for source_id, source_url, config in session.execute(sources):
        try:
            crawl = CrawlConfig.from_config(config, config.get("feed_url") or source_url)
            url_filters[source_id] = UrlFilter(crawl.link_allow, crawl.link_deny)
        except (TypeError, ValueError):
            continue
    if not url_filters:
        return false()
    summary = Document.source_id.in_(url_filters) & premium_rss_summary()
    if document_ids is not None:
        summary &= Document.id.in_(document_ids)
    host = premium_rss_article_host()
    # UrlFilter uses Python full-match regexes. Stream only candidate IDs and links so
    # annotation can apply the collector's exact URL rules without loading document bodies.
    candidates = (
        select(Document.id, Document.source_id, _premium_rss_article_link(), host)
        .where(summary, host.in_(PREMIUM_HOSTS))
        .execution_options(yield_per=512)
    )
    hosts: set[str] = set()
    ineligible_ids: list[UUID] = []
    with session.execute(candidates) as rows:
        for doc_id, source_id, link, name in rows:
            if premium_article_link(link, url_filters[source_id]):
                hosts.add(name)
            else:
                ineligible_ids.append(doc_id)
    if not hosts:
        return false()
    hosts_by_key = {PREMIUM_HOSTS[name]: name for name in hosts}
    observations = (
        select(
            Event.entity_id,
            Event.occurred_at,
            Event.payload,
            func.row_number()
            .over(
                partition_by=Event.entity_id, order_by=(Event.occurred_at.desc(), Event.id.desc())
            )
            .label("rank"),
        )
        .where(
            Event.kind == _SESSION_AVAILABILITY,
            Event.entity_type == "premium_session",
            Event.entity_id.in_(hosts_by_key),
        )
        .subquery()
    )
    history = {
        event.entity_id: event
        for event in session.execute(select(observations).where(observations.c.rank == 1))
    }
    settings = get_settings()
    now = utc_now()
    grace = timedelta(days=settings.premium_summary_grace_days)
    held = []
    for key, name in hosts_by_key.items():
        missing = False
        since = None
        try:
            info = load_session(settings.data_root, f"https://{name}", now=now.timestamp())
        except SessionError as exc:
            if exc.expired_at is None:
                missing = True
            else:
                since = datetime.fromtimestamp(exc.expired_at, UTC)
        else:
            if info.stale:
                since = now - timedelta(days=info.age_days - SESSION_MAX_AGE_DAYS)
        previous = history.get(key)
        was_missing = previous is not None and previous.payload.get("missing") is True
        if observe and was_missing != missing:
            record_event(
                session,
                _SESSION_AVAILABILITY,
                entity_type="premium_session",
                entity_id=key,
                payload={"missing": missing},
            )
        if missing:
            since = previous.occurred_at if was_missing else now
        if since is None or since + grace > now:
            held.append(key)
    if not held:
        return false()
    if ineligible_ids:
        # Bind one array and use a set subquery even for a large number of rejected URLs.
        rejected = select(func.unnest(literal(ineligible_ids, type_=ARRAY(Uuid))))
        summary &= Document.id.not_in(rejected)
    return summary & host.in_([name for name in hosts if PREMIUM_HOSTS[name] in held])


def premium_browser(
    data_root: Path,
    url: str,
    info: SessionInfo,
    *,
    timeout_seconds: float,
    delay_seconds: float,
    user_agent: str | None = None,
    playwright_factory: Callable[[], AbstractContextManager[Any]] | None = None,
    budget: PremiumBudget | None = None,
) -> BrowserClient:
    """A headed browser with the stored session, as ``authenticated_manual`` uses (see
    :func:`mi.collectors.fetchers.build_fetcher`), under every lifecycle bound.

    With ``budget``, its deadline is the browser's run deadline (on the budget's clock): pacing,
    the slot wait, launch and navigation all end at ``max_seconds``, not just the check made
    before a fetch starts."""
    return BrowserClient(
        BrowserSettings(
            data_root=data_root,
            headed=True,  # DataDome answers headless Chromium with 401
            user_agent=user_agent,
            source_url=url,
            timeout_seconds=timeout_seconds,
            delay_seconds=delay_seconds,
            jitter_seconds=AUTHENTICATED_JITTER_SECONDS if delay_seconds > 0 else None,
            storage_state=info.state,
            run_deadline=budget.deadline if budget is not None else None,
        ),
        playwright_factory=playwright_factory,
        monotonic=budget.monotonic if budget is not None else None,
    )
