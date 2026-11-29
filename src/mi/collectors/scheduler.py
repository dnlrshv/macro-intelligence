"""Daily per-kind collection on the Postgres queue, independently of processing.

Each enabled kind schedules an idempotent ``collect.<kind>:<slug>:<UTC day>`` job.
Web, native RSS, MTProto/public-preview Telegram, IMAP, and native/web disclosures
retain their own collectors. Authenticated challenge blocks prevent same-day visits,
including jobs already in the queue. There is no source cap; each web visit is bounded by an
owner-configurable budget (see :mod:`mi.collectors.budget`) and resumes from a persisted
frontier on the next visit. One open ``collect.web`` job exists per source.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from sqlalchemy import Engine, exists, func, not_, select, text
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.budget import VisitBudget, resolve_visit_budget
from mi.collectors.coverage import (
    STATUS_BLOCKED,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_PARTIAL,
    VisitOutcome,
    record_visit,
)
from mi.collectors.http import Fetcher, PoliteClient
from mi.collectors.links import is_fetchable_page_url
from mi.collectors.premium import (
    PREMIUM_ITEM_KEY,
    STATUS_SKIPPED,
    PremiumBudget,
    PremiumPolicy,
    premium_article_link,
    premium_rss_article_host,
    premium_rss_sources,
    premium_rss_summary,
)
from mi.collectors.redact import redact_text
from mi.collectors.rss import (
    RssCollector,
    RssConfig,
    load_rss_config,
    resolve_rss_config_path,
)
from mi.collectors.sessions import PREMIUM_HOSTS
from mi.collectors.sources import (
    RSS_SOURCE_TYPES,
    SUPPORTED_ACCESS_MODES,
    SourceConfigError,
    SourceRef,
    collectable,
    collector_job_kind,
    load_sources,
)
from mi.collectors.telegram.client import (
    AUTH_STOP_STATUS,
    BAN_STOP_STATUS,
    FLOOD_WAIT_STATUS,
    TelethonClientFactory,
)
from mi.collectors.telegram.collector import (
    VISITED_EVENT_KIND as TELEGRAM_VISITED_EVENT_KIND,
)
from mi.collectors.telegram.collector import (
    AlertHook,
    TelegramCollector,
    TelegramCollectResult,
)
from mi.collectors.urls import UrlFilter
from mi.collectors.web import CollectResult, VisitStats, WebCollector
from mi.collectors.web_backlog import (
    lock_web_schedule,
    open_web_job_keys,
    record_skipped_open,
)
from mi.core.settings import Settings, get_settings
from mi.db import queue
from mi.db.engine import session_factory
from mi.db.events import record_event
from mi.db.models import Document, Job, JobState, LicenseClass, Source, SourceCoverage
from mi.ops.window import (
    WindowClosed,
    WindowExpired,
    allowed,
    checkpoint_work,
    collector_work,
    daytime_mode,
    heavy_work,
    runtime_window,
    utc_now,
    worker_lifecycle,
)

log = logging.getLogger(__name__)

COLLECTOR_KINDS: tuple[str, ...] = ("web", "rss", "telegram", "imap", "disclosures")
JOB_KINDS: dict[str, str] = {kind: f"collect.{kind}" for kind in COLLECTOR_KINDS}
KIND_BY_JOB: dict[str, str] = {job_kind: kind for kind, job_kind in JOB_KINDS.items()}
JOB_KIND = JOB_KINDS["web"]

DEFAULT_ENABLED_KINDS: dict[str, bool] = {
    "web": True,
    "rss": False,
    "telegram": False,
    "imap": False,
    "disclosures": False,
}
RSS_JOB_KIND = "collect.rss"
TELEGRAM_JOB_KIND = "collect.telegram"
FULL_TEXT_JOB_KIND = "collect.rss-fulltext"
WEB_FULL_TEXT_JOB_KIND = "collect.web-fulltext"
KIND_BY_JOB[FULL_TEXT_JOB_KIND] = "rss"
KIND_BY_JOB[WEB_FULL_TEXT_JOB_KIND] = "web"
COLLECT_JOB_KINDS: tuple[str, ...] = (
    *JOB_KINDS.values(),
    FULL_TEXT_JOB_KIND,
    WEB_FULL_TEXT_JOB_KIND,
)
LEASE_SECONDS = 4 * 3600  # a visit is uncapped and polite, so it can take hours
HEARTBEAT_SECONDS = 60.0
MAX_ATTEMPTS = 200


SourceRunner = Callable[[SourceRef], CollectResult]


def _parse_flag(raw: str, var_name: str) -> bool:
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise SourceConfigError(f"{var_name} must be a boolean flag (0/1/true/false), got {raw!r}")


def resolve_enabled_kinds(
    enabled_kinds: Mapping[str, bool] | Iterable[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, bool]:
    """Resolve per-kind enable flags from ``MI_COLLECT_ENABLE_<KIND>`` and explicit overrides."""
    environ = os.environ if env is None else env
    resolved = dict(DEFAULT_ENABLED_KINDS)
    for kind in COLLECTOR_KINDS:
        var = f"MI_COLLECT_ENABLE_{kind.upper()}"
        if var in environ and environ[var].strip() != "":
            resolved[kind] = _parse_flag(environ[var], var)

    if enabled_kinds is None:
        return resolved
    if isinstance(enabled_kinds, str):
        raise SourceConfigError("enabled_kinds must be a mapping or sequence of kind names")
    if isinstance(enabled_kinds, Mapping):
        unknown = sorted(set(enabled_kinds) - set(COLLECTOR_KINDS))
        if unknown:
            raise SourceConfigError(f"unknown collector kind(s): {', '.join(unknown)}")
        if any(enabled_kinds.values()) and set(enabled_kinds) != set(COLLECTOR_KINDS):
            return {kind: bool(enabled_kinds.get(kind, False)) for kind in COLLECTOR_KINDS}
        return {kind: bool(enabled_kinds.get(kind, resolved[kind])) for kind in COLLECTOR_KINDS}

    selected = list(enabled_kinds)
    unknown = sorted(set(selected) - set(COLLECTOR_KINDS))
    if unknown:
        raise SourceConfigError(f"unknown collector kind(s): {', '.join(unknown)}")
    selected_set = set(selected)
    return {kind: (kind in selected_set) for kind in COLLECTOR_KINDS}


def collector_kind_for_source(row: Source) -> str | None:
    """Return the collector kind (``web``, ``rss``, ``telegram``, ``imap``, ``disclosures``)
    for an enabled ``Source`` row, or ``None`` when its configuration is unsupported."""
    if not row.enabled:
        return None
    cfg = row.config or {}
    if cfg.get("backfill_only"):
        return None
    explicit = cfg.get("collector_kind")
    if explicit is not None:
        return str(explicit) if explicit in COLLECTOR_KINDS else None
    mode = cfg.get("access_mode") or "public_http"
    stype = (row.source_type or "").lower()
    tags = set(row.type_tags or ())
    if stype in RSS_SOURCE_TYPES:
        return "rss" if collector_job_kind(row) == RSS_JOB_KIND else None
    if stype == "edisclosure" or cfg.get("collector") == "edisclosure":
        return "disclosures"
    if stype == "telegram" or mode == "telegram_mtproto":
        return "telegram" if (row.url or cfg.get("channel")) else None
    if stype == "email" or mode == "imap":
        return "imap" if mode == "imap" else None
    if stype in {"disclosures", "disclosure"} or "disclosures" in tags or "disclosure" in tags:
        return "disclosures" if row.url and mode in SUPPORTED_ACCESS_MODES else None
    if collectable(row):
        return "web"
    return None


ARTICLE_REFETCH_KEY = "annotation-refetch"
DEFAULT_PREMIUM_BACKFILL_LIMIT = 500


def _article_refetch_request(source: Source, document: Document) -> tuple[str, dict] | None:
    """Build and validate the payload shared by headline refetch and premium backfill."""
    url = document.url
    try:
        if not url or not is_fetchable_page_url(url) or not urlsplit(url).hostname:
            return None
    except ValueError:
        return None
    kind = collector_kind_for_source(source)
    config = source.config or {}
    meta = document.meta or {}
    payload = {
        "source_id": str(source.id),
        "slug": source.slug,
        "document_id": str(document.id),
        "content_version": document.content_version,
        "collector_kind": kind,
    }
    if kind == "web":
        ref = SourceRef.from_row(source)
        try:
            crawl = ref.crawl_config()
            premium_sections = PremiumPolicy.from_config(
                config.get("premium_sections"), "premium_sections"
            )
        except SourceConfigError:
            return None
        if not (crawl.capture_articles or premium_sections.enabled):
            return None
        if not crawl.link_allow and urlsplit(url).hostname != urlsplit(ref.url or "").hostname:
            return None
        job_kind = WEB_FULL_TEXT_JOB_KIND
        payload["article_url"] = url
    elif kind == "rss":
        try:
            policy = PremiumPolicy.from_config(config.get("premium_full_text"), "premium_full_text")
        except SourceConfigError:
            return None
        if source.license_class is LicenseClass.PREMIUM:
            if not policy.enabled:
                return None
        elif not config.get("fetch_full_text") or source.license_class not in {
            LicenseClass.PUBLIC,
            LicenseClass.FREE_REGISTRATION,
        }:
            return None
        entry_sha, external_id = meta.get("feed_entry_sha"), meta.get("external_id")
        if not entry_sha or not external_id:
            return None
        job_kind = FULL_TEXT_JOB_KIND
        payload["entry_sha"] = entry_sha
        payload["item"] = meta.get(PREMIUM_ITEM_KEY) or {
            "external_id": external_id,
            "title": document.title or "",
            "link": meta.get("feed_link") or url,
            "summary_text": "",
            "raw_summary_html": "",
            "published_raw": meta.get("published_at_raw"),
            "updated_raw": None,
            "authors": list(document.authors or ()),
        }
        if source.license_class is LicenseClass.PREMIUM:
            item = payload["item"]
            try:
                crawl = SourceRef.from_row(source).crawl_config()
                scope = UrlFilter(crawl.link_allow, crawl.link_deny)
                if not isinstance(item, Mapping) or not premium_article_link(
                    item.get("link"), scope
                ):
                    return None
            except (TypeError, ValueError):
                return None
    else:
        return None
    return job_kind, payload


def queue_article_refetch(
    session: Session,
    source: Source,
    document: Document,
    *,
    run_after: datetime | None = None,
) -> queue.EnqueueResult | None:
    """Send a teaser revision to the source's existing article fetch pipeline."""
    request = _article_refetch_request(source, document)
    if request is None:
        return None
    job_kind, payload = request
    return queue.enqueue(
        session,
        job_kind,
        payload,
        idempotency_key=f"{ARTICLE_REFETCH_KEY}:{document.id}:{document.content_version}",
        run_after=run_after,
        window_deferred=run_after is not None,
        max_attempts=MAX_ATTEMPTS,
    )


def premium_backfill(
    engine: Engine, *, source: str | None, days: int, limit: int, apply: bool
) -> int:
    """Plan or enqueue bounded, revision-specific fetches for pre-existing RSS summaries."""
    if days < 1 or limit < 1:
        raise ValueError("days and limit must be positive")
    now = utc_now()
    window = runtime_window()
    run_after = now if window.contains(now) else window.next_start(now)
    since = now - timedelta(days=days)
    with Session(engine) as session, session.begin():
        sources = {
            row.id: row
            for row in session.scalars(
                select(Source).where(
                    premium_rss_sources(), Source.slug == source if source is not None else True
                )
            )
            if collector_kind_for_source(row) == "rss"
        }
        if source is not None and not sources:
            raise SourceConfigError(f"{source!r} is not an enabled premium full-text RSS source")
        if not sources:
            return 0
        key = func.concat(ARTICLE_REFETCH_KEY, ":", Document.id, ":", Document.content_version)
        age = func.coalesce(Document.published_at, Document.first_seen_at)
        docs = session.scalars(
            select(Document)
            .where(
                Document.source_id.in_(sources),
                premium_rss_summary(),
                premium_rss_article_host().in_(PREMIUM_HOSTS),
                Document.meta["feed_entry_sha"].astext != "",
                Document.meta["external_id"].astext != "",
                age >= since,
                not_(exists().where(Job.idempotency_key == key)),
            )
            .order_by(age.desc(), Document.id)
            .execution_options(yield_per=100)
        )
        count = 0
        for doc in docs:
            row = sources[doc.source_id]
            if apply:
                result = queue_article_refetch(session, row, doc, run_after=run_after)
                eligible = result is not None and result.created
            else:
                eligible = _article_refetch_request(row, doc) is not None
            if eligible:
                count += 1
                if count == limit:
                    break
        return count


@dataclass
class ScheduleResult:
    day: date
    enqueued: list[str] = field(default_factory=list)
    already_queued: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    disabled: list[str] = field(default_factory=list)
    unsupported: list[str] = field(
        default_factory=list
    )  # enabled in DB, but unsupported or disabled for this scheduler run
    skipped_open: list[str] = field(
        default_factory=list
    )  # web sources whose earlier job is still queued/leased (one open job per source)


def job_key(slug: str, day: date, kind: str = "web") -> str:
    return f"{JOB_KINDS.get(kind, kind)}:{slug}:{day.isoformat()}"


def telegram_job_key(slug: str, day: date) -> str:
    return job_key(slug, day, TELEGRAM_JOB_KIND)


def schedule_day(
    engine: Engine,
    day: date | None = None,
    *,
    enabled_kinds: Mapping[str, bool] | Iterable[str] | None = None,
) -> ScheduleResult:
    """Enqueue today's (or ``day``'s) visit of every enabled source for enabled collector kinds."""
    explicit_day = day is not None
    moment = utc_now()
    day = day or moment.date()
    active_kinds = resolve_enabled_kinds(enabled_kinds)
    day_start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    day_end = day_start + timedelta(days=1)
    result = ScheduleResult(day)
    with session_factory(engine)() as session:
        enabled = list(
            session.scalars(select(Source).where(Source.enabled.is_(True)).order_by(Source.slug))
        )
        blocked_today = set(
            session.scalars(
                select(SourceCoverage.source_id).where(
                    SourceCoverage.last_status == STATUS_BLOCKED,
                    SourceCoverage.last_attempt_at >= day_start,
                    SourceCoverage.last_attempt_at < day_end,
                )
            )
        )
        candidate_keys = [
            job_key(row.slug, day, kind)
            for row in enabled
            if (kind := collector_kind_for_source(row)) is not None
        ]
        blocked_keys = (
            set(
                session.scalars(
                    select(Job.idempotency_key).where(
                        Job.state == JobState.BLOCKED,
                        Job.idempotency_key.in_(candidate_keys),
                    )
                )
            )
            if candidate_keys
            else set()
        )
    with engine.begin() as web_conn:
        # One open collect.web job per source. The check and the web enqueues share a
        # transaction under an advisory lock so concurrent schedulers cannot both insert.
        lock_web_schedule(web_conn)
        open_web = open_web_job_keys(web_conn)
        skipped_keys: dict[str, list[str]] = {}
        for row in enabled:
            kind = collector_kind_for_source(row)
            if kind is None:
                result.unsupported.append(row.slug)
                continue
            if not active_kinds.get(kind, False):
                result.disabled.append(row.slug)
                result.unsupported.append(row.slug)
                continue
            key = job_key(row.slug, day, kind)
            if not explicit_day and kind in {"rss", "telegram"} and daytime_mode(kind) == "light":
                # Per-hour idempotency, shared by scheduler service and calendar invocations.
                key += f":{moment.hour:02d}"
            if row.id in blocked_today or key in blocked_keys:
                result.blocked.append(row.slug)
                continue
            if kind == "web" and (open_keys := open_web.get(str(row.id))) and key not in open_keys:
                # Yesterday's visit has not run yet: a second job would only queue the same
                # (bounded, resumable) visit again. Skip it and record that we did.
                result.skipped_open.append(row.slug)
                skipped_keys[row.slug] = sorted(open_keys)
                continue
            job = queue.enqueue(
                web_conn if kind == "web" else engine,
                JOB_KINDS[kind],
                {
                    "source_id": str(row.id),
                    "slug": row.slug,
                    "day": day.isoformat(),
                    "collector_kind": kind,
                },
                idempotency_key=key,
                max_attempts=MAX_ATTEMPTS,
            )
            (result.enqueued if job.created else result.already_queued).append(row.slug)
        if skipped_keys:
            record_skipped_open(web_conn, day.isoformat(), skipped_keys)
    return result


def _run_imap_source(
    engine: Engine,
    ref: SourceRef,
    *,
    settings: Settings | None,
    now: Callable[[], datetime] | None,
) -> CollectResult:
    from mi.collectors.email.allowlist import AllowlistError, load_allowlist
    from mi.collectors.email.collector import collect_email, error_detail
    from mi.collectors.email.settings import ImapConfigError, load_imap_settings
    from mi.core.guard import DataRootError, check_data_root

    clock = now or (lambda: datetime.now(UTC))
    started = clock()
    stats = VisitStats()
    error: str | None = None
    configured = False
    try:
        root = check_data_root(settings)  # before reading credentials or source-supplied paths
        imap_settings = load_imap_settings(data_root=root)
        stats.secrets = (imap_settings.user, imap_settings.password)
        allowlist_override = ref.config.get("allowlist_path")
        path = allowlist_override or imap_settings.allowlist_path
        if path is None:
            raise AllowlistError("no sender allowlist: set MI_IMAP_ALLOWLIST")
        senders = load_allowlist(path, data_root=root)
        configured = True
        mailbox = ref.config.get("mailbox")
        folders = (str(mailbox),) if mailbox else None
        email_res = collect_email(
            engine,
            imap_settings,
            senders,
            settings=settings,
            folders=folders,
            now=clock,
        )
        created = email_res.total("documents_created")
        existing = email_res.total("documents_existing")
        stats.pages_fetched = len(email_res.folders)
        stats.documents_new = created
        stats.documents_unchanged = existing
        stats.documents_seen = created + existing
        for err in email_res.errors:
            stats.error(err)
    except queue.LeaseLost:
        raise
    except (ImapConfigError, DataRootError) as exc:
        error = redact_text(f"config: {exc}")
    except AllowlistError:
        # Malformed YAML rules may quote arbitrary file contents, including secrets.
        error = "config: invalid or unreadable IMAP sender allowlist"
    except Exception as exc:
        # Reuse email's diagnostics: DB/decoder/OS exceptions can contain credentials or mail.
        detail = redact_text(error_detail(exc), stats.secrets)
        error = detail if configured else f"config: {detail}"

    finished = clock()
    if error is not None:
        status = STATUS_ERROR
    elif stats.errors:
        status = STATUS_PARTIAL if stats.documents_seen else STATUS_ERROR
        error = "; ".join(stats.errors[:5])
    else:
        status = STATUS_OK
    try:
        record_visit(
            engine,
            ref.id,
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
    except queue.LeaseLost:
        raise
    except Exception as exc:
        # Coverage is part of the visit: let the worker fail/release the job and continue.
        status = STATUS_ERROR
        error = redact_text(error_detail(exc), stats.secrets)
    return CollectResult(ref.slug, status, started, finished, stats, error)


def _run_edisclosure_source(
    engine: Engine,
    ref: SourceRef,
    *,
    settings: Settings | None,
    client: Fetcher | None,
    now: Callable[[], datetime] | None,
    progress: Callable[[], None],
) -> CollectResult:
    """Adapt the native Q1d collector to scheduled jobs without replacing its parser/scorer."""
    from mi.edisclosure.collector import (
        DEFAULT_DELAY_SECONDS,
        DEFAULT_JITTER_SECONDS,
        FetchedPage,
        PlaywrightEdisclosureFetcher,
        collect_edisclosure,
    )

    clock = now or (lambda: datetime.now(UTC))
    started = clock()
    stats = VisitStats()
    browser = PlaywrightEdisclosureFetcher(settings=settings) if client is None else None

    def fetch(url: str) -> FetchedPage:
        progress()
        if client is not None:
            response = client.get(url)
            page = FetchedPage(
                response.requested_url,
                response.final_url,
                response.status_code,
                response.text,
                dict(response.headers),
            )
        else:
            assert browser is not None
            page = browser.fetch(url)
        progress()
        return page

    try:
        native = collect_edisclosure(
            engine,
            settings=settings,
            source_slug=ref.slug,
            fetcher=fetch,
            now=started,
            delay_seconds=float(ref.config.get("request_delay_seconds", DEFAULT_DELAY_SECONDS)),
            jitter_seconds=float(ref.config.get("jitter_seconds", DEFAULT_JITTER_SECONDS)),
        )
        stats.pages_fetched = native.pages_fetched
        stats.documents_seen = (
            native.documents_new + native.documents_updated + native.documents_unchanged
        )
        stats.documents_new = native.documents_new
        stats.documents_updated = native.documents_updated
        stats.documents_unchanged = native.documents_unchanged
        for detail in native.error_messages:
            stats.error(detail)
        status = STATUS_BLOCKED if native.stopped_on_challenge else native.status
        error = "; ".join(stats.errors[:5]) or None
    except queue.LeaseLost:
        raise
    except Exception as exc:
        # Native parser/DB errors may contain document text or credentials.
        status = STATUS_ERROR
        error = f"edisclosure visit failed ({type(exc).__name__})"
    finally:
        if browser is not None:
            browser.close()
    return CollectResult(ref.slug, status, started, clock(), stats, error)


def _utc_date(dt: datetime) -> date:
    return (dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)).date()


def _blocked_same_day_reason(session: Session, ref: SourceRef, check_days: set[date]) -> str | None:
    cov = session.get(SourceCoverage, ref.id)
    if (
        cov is not None
        and cov.last_status == STATUS_BLOCKED
        and cov.last_attempt_at is not None
        and _utc_date(cov.last_attempt_at) in check_days
    ):
        return cov.last_error or "source blocked today"
    candidate_keys = [job_key(ref.slug, d, k) for d in check_days for k in COLLECTOR_KINDS]
    blocked_err = session.scalar(
        select(Job.last_error).where(
            Job.state == JobState.BLOCKED,
            Job.idempotency_key.in_(candidate_keys),
        )
    )
    if blocked_err is not None:
        return blocked_err or "source blocked today"
    blocked_exists = session.scalar(
        select(Job.id).where(
            Job.state == JobState.BLOCKED,
            Job.idempotency_key.in_(candidate_keys),
        )
    )
    return "source blocked today" if blocked_exists is not None else None


@dataclass
class WorkResult:
    results: list[CollectResult | TelegramCollectResult] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # jobs whose source is gone or disabled


def _load_optional_owner_rss_config(
    settings: Settings | None, feeds_path: str | Path | None
) -> RssConfig | None:
    effective_settings = settings or get_settings()
    resolved = resolve_rss_config_path(effective_settings, explicit_path=feeds_path)
    return load_rss_config(resolved) if resolved is not None else None


def _can_share_rss_client(ref: SourceRef, owner_cfg: RssConfig | None) -> bool:
    cfg = dict(ref.config or {})
    if owner_cfg is not None and (entry := owner_cfg.match_source(ref.slug, ref.name)):
        cfg.update(entry.to_source_config())
    mode = str(cfg.get("access_mode") or "public_http")
    return (
        mode == "public_http"
        and not cfg.get("request_headers")
        and not cfg.get("tls_trust")
        and cfg.get("verify_tls", True) is True
    )


def _run_collector_for_ref(
    engine: Engine,
    ref: SourceRef,
    blobs: BlobStore,
    *,
    job_kind: str | None = None,
    client: Fetcher | None = None,
    owner_rss_config: RssConfig | None = None,
    now: Callable[[], datetime] | None = None,
    progress: Callable[[], None] | None = None,
    budget: VisitBudget | None = None,
    premium_budgets: dict[uuid.UUID, PremiumBudget] | None = None,
) -> tuple[CollectResult, str]:
    """Dispatch ``ref`` to ``RssCollector`` or ``WebCollector``; returns ``(result, event_kind)``.

    ``premium_budgets`` (per source) is the worker's shared premium allowance: the feed poll
    spends from the same one as the source's deferred full-text jobs."""
    is_rss = job_kind == RSS_JOB_KIND or ref.source_type in RSS_SOURCE_TYPES
    if is_rss:
        collector = RssCollector(
            engine,
            ref,
            blobs,
            client=client,
            owner_config=owner_rss_config,
            now=now,
            progress=progress,
            premium_budget=premium_budgets.get(ref.id) if premium_budgets is not None else None,
        )
        try:
            return collector.run(), "collect.rss.visited"
        finally:
            if premium_budgets is not None and collector.premium_budget is not None:
                premium_budgets[ref.id] = collector.premium_budget
    web_collector = WebCollector(
        engine,
        ref,
        blobs,
        client=client,
        now=now,
        progress=progress,
        budget=budget,
    )
    return web_collector.run(), "collect.web.visited"


@worker_lifecycle
def work(
    engine: Engine,
    *,
    settings: Settings | None = None,
    worker_id: str = "collector",
    max_jobs: int | None = None,
    kinds: Sequence[str] | None = None,
    enabled_kinds: Mapping[str, bool] | Iterable[str] | None = None,
    runners: Mapping[str, SourceRunner] | None = None,
    client_factory: Callable[[SourceRef], Fetcher | None] | None = None,
    telegram_client_factory: TelethonClientFactory | None = None,
    telegram_sleep: Callable[[float], None] | None = None,
    telegram_jitter: Callable[[], float] | None = None,
    telegram_alert_hook: AlertHook | None = None,
    feeds_path: str | Path | None = None,
    now: Callable[[], datetime] | None = None,
    budget: VisitBudget | None = None,
) -> WorkResult:
    """Lease and run due collector jobs (``collect.web``, ``collect.rss``, ``collect.telegram``) until none is due.

    Web visits are bounded by ``budget`` (default: ``MI_WEB_VISIT_*`` over the built-in
    defaults, then each source's ``config.visit_budget``)."""
    from mi.ops.window import require_worker_process

    require_worker_process()
    blobs = BlobStore(settings)  # validates the data root before any request
    owner_rss_cfg = _load_optional_owner_rss_config(settings, feeds_path)
    clock = now or (lambda: datetime.now(UTC))
    visit_budget = resolve_visit_budget(budget, settings)
    pick_owner = ((settings or get_settings()).owner_id or "").strip() or None
    active_kinds = resolve_enabled_kinds(enabled_kinds)
    lease_kinds = (
        list(kinds)
        if kinds is not None
        else [JOB_KINDS[kind] for kind in COLLECTOR_KINDS if active_kinds[kind]]
    )
    for main, full_text in (
        ("collect.rss", FULL_TEXT_JOB_KIND),
        ("collect.web", WEB_FULL_TEXT_JOB_KIND),
    ):
        if main in lease_kinds and full_text not in lease_kinds:
            lease_kinds.append(full_text)
    out = WorkResult()
    shared_rss_client = None
    # One premium full-text allowance per source for everything this worker runs (the feed
    # poll and the deferred jobs), so neither path can multiply a source's per-run budget.
    premium_budgets: dict[uuid.UUID, PremiumBudget] = {}
    try:
        while max_jobs is None or len(out.results) + len(out.skipped) < max_jobs:
            held = queue.lease(
                engine,
                worker_id,
                kinds=lease_kinds,
                lease_seconds=LEASE_SECONDS,
                pick_owner=pick_owner,
            )
            if held is None:
                break
            try:
                with heavy_work() if allowed() else contextlib.nullcontext():
                    check_days: set[date] = {_utc_date(clock())}
                    raw_day = held.payload.get("day")
                    if isinstance(raw_day, str) and raw_day:
                        with contextlib.suppress(ValueError):
                            check_days.add(date.fromisoformat(raw_day))
                    with session_factory(engine)() as session:
                        row = session.get(Source, uuid.UUID(held.payload["source_id"]))
                        ref = (
                            SourceRef.from_row(row)
                            if row is not None
                            and row.enabled
                            and not (row.config or {}).get("backfill_only")
                            else None
                        )
                        blocked_reason = (
                            _blocked_same_day_reason(session, ref, check_days)
                            if ref is not None
                            else None
                        )
                    if ref is None:
                        queue.complete(engine, held, {"skipped": "source missing or disabled"})
                        out.skipped.append(str(held.payload.get("slug")))
                        continue
                    if blocked_reason is not None:
                        queue.block(engine, held, blocked_reason)
                        out.skipped.append(ref.slug)
                        continue
                    lease_box = [held]
                    last_beat = [time.monotonic()]

                    def heartbeat(
                        lease_box: list[queue.Lease] = lease_box, last_beat: list[float] = last_beat
                    ) -> None:
                        if time.monotonic() - last_beat[0] >= HEARTBEAT_SECONDS:
                            lease_box[0] = queue.extend_lease(engine, lease_box[0], LEASE_SECONDS)
                            last_beat[0] = time.monotonic()

                    kind = KIND_BY_JOB[held.kind]
                    if (
                        held.kind == TELEGRAM_JOB_KIND
                        and (ref.config.get("access_mode") or "telegram_mtproto")
                        == "telegram_mtproto"
                        and not (runners and kind in runners)
                    ):
                        tg_collector = TelegramCollector(
                            engine,
                            ref,
                            blobs,
                            client_factory=telegram_client_factory,
                            now=now,
                            sleep=telegram_sleep,
                            jitter=telegram_jitter,
                            progress=heartbeat,
                            alert_hook=telegram_alert_hook,
                        )
                        try:
                            tg_result = tg_collector.run()
                        except queue.LeaseLost:
                            log.warning("lease for %s was lost; abandoning the visit", ref.slug)
                            continue
                        out.results.append(tg_result)
                        held = lease_box[0]
                        summary = tg_result.summary()
                        if (
                            tg_result.stopped
                            or tg_result.status in (AUTH_STOP_STATUS, BAN_STOP_STATUS)
                            or (
                                tg_result.error
                                and tg_result.error.startswith(("config:", "session:"))
                            )
                        ):
                            queue.block(engine, held, tg_result.error or tg_result.status)
                        elif tg_result.status == FLOOD_WAIT_STATUS:
                            queue.fail(engine, held, tg_result.error or "flood_wait")
                            if tg_result.flood_wait_until is not None:
                                with engine.begin() as conn:
                                    conn.execute(
                                        text(
                                            "UPDATE jobs SET run_after = GREATEST(run_after, :until) "
                                            "WHERE id = :id AND state = 'queued'"
                                        ),
                                        {"id": held.job_id, "until": tg_result.flood_wait_until},
                                    )
                        elif tg_result.status == "error":
                            queue.fail(engine, held, tg_result.error or "visit failed")
                        else:
                            queue.complete(engine, held, summary)
                            record_event(
                                engine,
                                TELEGRAM_VISITED_EVENT_KIND,
                                entity_type="source",
                                entity_id=ref.id,
                                actor=worker_id,
                                payload=summary,
                            )
                        continue

                    injected = client_factory(ref) if client_factory else None
                    if (
                        injected is None
                        and client_factory is None
                        and (held.kind == RSS_JOB_KIND or ref.source_type in RSS_SOURCE_TYPES)
                        and _can_share_rss_client(ref, owner_rss_cfg)
                    ):
                        if shared_rss_client is None:
                            shared_rss_client = PoliteClient(delay_seconds=0.0)
                        injected = shared_rss_client

                    try:
                        visited_event = f"{held.kind}.visited"
                        if held.kind == FULL_TEXT_JOB_KIND:
                            full_text = RssCollector(
                                engine,
                                ref,
                                blobs,
                                client=injected,
                                owner_config=owner_rss_cfg,
                                now=now,
                                progress=heartbeat,
                                premium_budget=premium_budgets.get(ref.id),
                            )
                            try:
                                result = full_text.run_full_text(
                                    held.payload["item"],
                                    entry_sha=held.payload.get("entry_sha"),
                                    document_id=held.payload.get("document_id"),
                                    content_version=held.payload.get("content_version"),
                                )
                            finally:
                                if full_text.premium_budget is not None:
                                    premium_budgets[ref.id] = full_text.premium_budget
                        elif held.kind == WEB_FULL_TEXT_JOB_KIND:
                            result = WebCollector(
                                engine,
                                ref,
                                blobs,
                                client=injected,
                                now=now,
                                progress=heartbeat,
                                budget=visit_budget,
                                require_parse_success=True,
                            ).run(
                                article_refetch=(
                                    uuid.UUID(held.payload["document_id"]),
                                    int(held.payload["content_version"]),
                                    held.payload["article_url"],
                                )
                            )
                        elif runners and kind in runners:
                            with collector_work(engine, ref, kind):
                                result = runners[kind](ref)
                        elif kind == "imap":
                            result = _run_imap_source(engine, ref, settings=settings, now=now)
                        elif kind == "disclosures" and (
                            ref.source_type == "edisclosure"
                            or ref.config.get("collector") == "edisclosure"
                        ):
                            result = _run_edisclosure_source(
                                engine,
                                ref,
                                settings=settings,
                                client=injected,
                                now=now,
                                progress=heartbeat,
                            )
                        elif kind == "telegram":
                            from mi.collectors.telegram.preview import collect_telegram_source

                            result = collect_telegram_source(
                                engine, ref, blobs, client=injected, now=now, progress=heartbeat
                            )
                        else:
                            result, visited_event = _run_collector_for_ref(
                                engine,
                                ref,
                                blobs,
                                job_kind=held.kind,
                                client=injected,
                                owner_rss_config=owner_rss_cfg,
                                now=now,
                                progress=heartbeat,
                                budget=visit_budget,
                                premium_budgets=premium_budgets,
                            )
                    except queue.LeaseLost:
                        log.warning("lease for %s was lost; abandoning the visit", ref.slug)
                        continue
                    out.results.append(result)
                    held = lease_box[0]
                    summary = result.summary()
                    if result.status == STATUS_BLOCKED:
                        queue.block(engine, held, result.error or "source blocked")
                        record_event(
                            engine,
                            f"{held.kind}.blocked",
                            entity_type="source",
                            entity_id=ref.id,
                            actor=worker_id,
                            payload=summary,
                        )
                    elif result.error and result.error.startswith("config:"):
                        queue.block(engine, held, result.error)
                    elif (
                        held.kind in (FULL_TEXT_JOB_KIND, WEB_FULL_TEXT_JOB_KIND)
                        and result.status == STATUS_SKIPPED
                    ):
                        # A premium fetch skipped for this run (allowance spent, no usable
                        # session, no browser): no attempt of the article was made, so the job
                        # waits for the next night without spending one of its retries.
                        queue.defer(
                            engine, held, _premium_postponed_until(), result.error or "skipped"
                        )
                    elif result.status == "error":
                        queue.fail(engine, held, result.error or "visit failed")
                    else:
                        queue.complete(engine, held, summary)
                        record_event(
                            engine,
                            visited_event,
                            entity_type="source",
                            entity_id=ref.id,
                            actor=worker_id,
                            payload=summary,
                        )
            except (WindowExpired, WindowClosed) as exc:
                # Committed documents/cursors survive; replay deduplicates them. A checkpoint
                # is not a failed source attempt and must not exhaust retries across nights.
                until = runtime_window().next_start(utc_now())
                if isinstance(exc, WindowClosed) and allowed():
                    raise
                with checkpoint_work():
                    try:
                        queue.defer(engine, held, until)
                    except queue.LeaseLost:
                        # Completion may have committed just before cancellation, or
                        # another reaper already fenced this token. Never reopen it.
                        log.info("lease already finished or reclaimed at checkpoint")
                if isinstance(exc, WindowExpired):
                    break
            except queue.LeaseLost:
                log.warning("lease lost before checkpoint")
    finally:
        if shared_rss_client is not None:
            shared_rss_client.close()
    return out


def _premium_postponed_until() -> datetime:
    """When a deferred job skipped for a premium reason comes due again: the next night window,
    and never before the queue's own retry backoff (the database's clock decides when a job is
    due, so it cannot come due again within this worker run)."""
    return max(
        runtime_window().next_start(utc_now()),
        datetime.now(UTC) + timedelta(seconds=queue.BACKOFF_BASE_SECONDS),
    )


@worker_lifecycle
def collect_now(
    engine: Engine,
    slugs: list[str] | None = None,
    *,
    settings: Settings | None = None,
    client_factory: Callable[[SourceRef], Fetcher | None] | None = None,
    source_types: tuple[str, ...] | None = None,
    feeds_path: str | Path | None = None,
    now: Callable[[], datetime] | None = None,
    budget: VisitBudget | None = None,
) -> list[CollectResult]:
    """Visit the named sources (default: every enabled collectable source) right now,
    one after another; a failing source does not stop the others.

    Web visits are bounded exactly like the scheduled worker's (``budget``, default the
    ``MI_WEB_VISIT_*`` settings over the built-in defaults, then each source's
    ``config.visit_budget``); a bounded visit checkpoints its frontier and the next one
    resumes it."""
    visit_budget = resolve_visit_budget(budget, settings)
    blobs = BlobStore(settings)
    owner_rss_cfg = _load_optional_owner_rss_config(settings, feeds_path)
    with session_factory(engine)() as session:
        refs = [
            SourceRef.from_row(r) for r in load_sources(session, slugs, source_types=source_types)
        ]

    shared_rss_client = PoliteClient(delay_seconds=0.0) if client_factory is None else None
    results: list[CollectResult] = []
    try:
        for ref in refs:
            injected = client_factory(ref) if client_factory else None
            if (
                injected is None
                and shared_rss_client is not None
                and ref.source_type in RSS_SOURCE_TYPES
                and _can_share_rss_client(ref, owner_rss_cfg)
            ):
                injected = shared_rss_client
            with (
                collector_work(engine, ref, "rss" if ref.source_type in RSS_SOURCE_TYPES else "web")
                if ref.source_type not in RSS_SOURCE_TYPES
                else contextlib.nullcontext()
            ):
                res, _ev = _run_collector_for_ref(
                    engine,
                    ref,
                    blobs,
                    client=injected,
                    owner_rss_config=owner_rss_cfg,
                    now=now,
                    budget=visit_budget,
                )
            results.append(res)
    finally:
        if shared_rss_client is not None:
            shared_rss_client.close()
    return results
