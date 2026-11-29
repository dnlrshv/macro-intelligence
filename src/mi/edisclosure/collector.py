"""Polite e-disclosure.ru collector with jitter, stop-on-challenge, and Q1a/Q2b integration.

Repairs and ports the e-disclosure collector from ``dnlrshv/trading-bot``
(``ingestion/edisclosure_feed.py`` and ``ingestion/edisclosure_persistence.py``):
- Polite pacing with configurable base delay and random jitter between requests.
- Immediate stop-on-challenge behavior: halts on the first bot-challenge interstitial
  (warmup page, company page, or event detail page) without ever attempting to solve,
  click through, wait out, or bypass a CAPTCHA.
- Saves diagnostic ``*_blocked_*.html`` and ``*_no_table_*.html`` captures beneath the
  guarded ``MI_DATA_ROOT`` (never on internal disks).
- Deduplicates company and event page requests across dual-class MOEX tickers sharing
  an ``EmitentId`` (e.g. ``SBER`` / ``SBERP`` -> ``3043``), while producing distinct
  per-ticker filing keys and ``DisclosureScore`` rows.
- Reuses MI Q1a time, revision, story-clustering, and chunking contracts:
  ``Europe/Moscow`` (MSK) publication timestamps, preserved ``first_seen_at``,
  non-prospective ``available_at`` on body recovery, ``keep_known_bodies`` protection
  against regressing known Section-2 bodies on failed refetches, ``untrusted_content: True``,
  content-addressed ``BlobStore``, ``assign_story_cluster``, and ``sync_document_chunks``.
"""

from __future__ import annotations

import contextlib
import html as html_lib
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.browser import (
    BrowserUnavailableError,
    RunScratch,
    default_playwright,
    pinned_environment,
    use_run_scratch,
)
from mi.collectors.browser_guard import (
    BrowserBusyError,
    BrowserLimits,
    BrowserProcesses,
    launch_breaker,
    new_launch_marker,
    quarantine,
    reap_quarantined,
    starting,
)
from mi.collectors.challenge import REFUSAL_STATUSES, BotChallengeError
from mi.collectors.coverage import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_PARTIAL,
    VisitOutcome,
    record_visit,
)
from mi.collectors.redact import describe_error
from mi.collectors.safepaths import (
    UnsafePathError,
    check_not_escaping,
    open_dir_nofollow,
    private_dir,
)
from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster, document_event_time
from mi.core.doc_time import (
    MIN_PUBLISHED_AT,
    PUBLISHED_AT_FUTURE_SLACK,
    append_revision,
    build_revision_entry,
)
from mi.core.guard import DataRootError, check_data_root
from mi.core.ids import sha256_text
from mi.core.settings import Settings, get_settings
from mi.db.events import record_event
from mi.db.models import Document, Institution, LicenseClass, PublishedAtConfidence, Source
from mi.edisclosure.content import extract_section2_from_html, summary_from_body
from mi.edisclosure.parsing import (
    COMPANY_PAGE_URL_TEMPLATE,
    EDISCLOSURE_BASE_URL,
    MSK,
    FilingRecord,
    detect_interstitial,
    group_tickers_by_emitent_id,
    load_issuer_mapping,
    normalize_edisclosure_event_url,
    parse_company_page,
)
from mi.edisclosure.scorer import (
    DEFAULT_SCORER_VERSION,
    DisclosureRegistryResolver,
    RegistryResolution,
    score_and_persist_filing,
)
from mi.edisclosure.taxonomy import (
    is_dividend_recommendation,
    needs_content_fetch,
)
from mi.ops.window import heavy

EDISCLOSURE_SOURCE_SLUG = "edisclosure"
EDISCLOSURE_ACTOR = "mi.collect.edisclosure"
DEFAULT_DEDUPE_HORIZON_DAYS = 7
DEFAULT_DELAY_SECONDS = 2.0
DEFAULT_JITTER_SECONDS = 1.5
_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


@dataclass(frozen=True, slots=True)
class FetchedPage:
    """One fetched HTML page from e-disclosure.ru."""

    requested_url: str
    final_url: str
    status_code: int
    html: str
    headers: dict[str, str] = field(default_factory=dict)


class EdisclosurePageFetcher(Protocol):
    """Protocol for fetching e-disclosure pages (Playwright browser or test double)."""

    def fetch(self, url: str) -> FetchedPage: ...

    def close(self) -> None: ...


def resolve_headless(override: bool | None = None) -> bool:
    """Resolve headless mode from explicit CLI/API override or environment."""
    if override is not None:
        return override
    for env_key in ("MI_EDISCLOSURE_HEADLESS", "EDISCLOSURE_HEADLESS"):
        raw = os.environ.get(env_key)
        if raw is not None:
            return raw.strip().lower() not in {"0", "false", "no", "off"}
    return True


class BrowserStartError(BrowserUnavailableError):
    """The fetcher's browser did not start, or may not (the launch breaker suspends launching, an
    earlier browser of this process is still in custody): no page of the run can be fetched. The
    collector ends the run on it (``aborted``, like any start that failed), whatever wraps the
    fetcher (the scheduler hands it in as a plain fetch closure), so the next page never starts
    another browser."""


class PlaywrightEdisclosureFetcher:
    """Polite Playwright page fetcher pinned beneath the guarded ``MI_DATA_ROOT``.

    Its browser is bounded like :class:`~mi.collectors.browser.BrowserClient`'s: it starts only
    while the launch breaker shared by every process of the data root allows it
    (``MI_BROWSER_START_FAILURES`` / ``MI_BROWSER_START_COOLDOWN_SECONDS``), and its failed start
    counts there; a fetcher makes at most one start (a failed one raises
    :class:`BrowserStartError` for this page and every later one, on which the collector ends the
    run: the next page must not start another driver, profile and scratch directory, incident
    2026-11-23); and a browser whose processes cannot be confirmed gone when it closes stays in
    browser_guard's custody (:func:`~mi.collectors.browser_guard.quarantine`) until it is.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        headless: bool | None = None,
        timeout_ms: int = 45_000,
        settle_ms: int = 1_500,
    ) -> None:
        self._settings = settings or get_settings()
        self._headless = resolve_headless(headless)
        self._timeout_ms = timeout_ms
        self._settle_ms = settle_ms
        self._pw_cm: Any = None
        self._pw: Any = None
        self._processes: BrowserProcesses | None = None
        self._run: RunScratch | None = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._start_error: BrowserStartError | None = None  # its one start failed
        self._launching = False  # the driver is being started (a failure from here on counts)
        self._driver_started = False  # the driver answered (a failure from here on is Chromium's)

    def _ensure_started(self) -> Any:
        if self._page is not None:
            return self._page
        if self._start_error is not None:
            raise BrowserStartError(
                f"the browser of this run did not start: {self._start_error}"
            ) from None
        check_data_root(settings=self._settings)
        key = str(self._settings.data_root)
        try:
            limits = BrowserLimits.from_env()
            # Asked before anything is made or spawned; raises while launching is suspended.
            probe = launch_breaker.check(key, limits, time.time())
        except BrowserUnavailableError as exc:
            self._start_error = BrowserStartError(str(exc))
            raise self._start_error from exc
        self._launching = self._driver_started = False
        try:
            if not reap_quarantined():
                raise BrowserBusyError(
                    "an earlier Chromium of this process could not be confirmed gone; no other "
                    "browser is launched until it is"
                )
            page = self._start()
        except BaseException as exc:
            # The wording BrowserClient uses: the driver's own start, or what came after it.
            step = "chromium launch failed" if self._driver_started else "failed to start"
            try:
                if self._launching and isinstance(exc, Exception):
                    launch_breaker.failed(key, limits, time.time())
                else:  # nothing said about the browser (or a stop): the probe lease goes back
                    launch_breaker.settle(key, probe)
            finally:
                self.close()
            if not isinstance(exc, Exception) or isinstance(exc, DataRootError | UnsafePathError):
                raise
            # Raised as BrowserStartError, which collect_edisclosure never takes for one page's
            # error: the run ends here instead of starting a browser for its next page.
            if isinstance(exc, BrowserUnavailableError):
                self._start_error = BrowserStartError(str(exc))
            else:
                self._start_error = BrowserStartError(f"playwright {step}: {describe_error(exc)}")
            raise self._start_error from exc
        launch_breaker.succeeded(key)
        return page

    def _start(self) -> Any:
        downloads_dir = private_dir(self._settings.data_root, "browser", "edisclosure-downloads")
        # Like BrowserClient: the run has a scratch directory of its own in browser-tmp (the
        # driver's and Chromium's temporary directory, so Chromium's profile and singleton socket
        # land in it), and the driver and its Chromium are followed from the first moment, so
        # that a launchd stop (SIGTERM) closes them and deletes the profile (browser_guard), also
        # while the driver is still starting.
        with pinned_environment(self._settings.data_root) as scratch, starting() as pending:
            try:
                self._run = RunScratch(scratch)
            except UnsafePathError as exc:
                raise BrowserUnavailableError(f"unsafe browser scratch path: {exc}") from exc
            pending.cleanup = self._run.remove
            use_run_scratch(self._run)  # restored with the rest on exit
            self._launching = True
            self._pw_cm = default_playwright()
            try:
                self._pw = self._pw_cm.__enter__()
                self._driver_started = True
                driver_pid = getattr(self._pw, "driver_pid", None)
                marker = new_launch_marker() if driver_pid is not None else None
                self._processes = BrowserProcesses(driver_pid, marker=marker)
                self._processes.on_finish(self._run.remove)  # whichever path reaps the tree
                self._processes.register()
                launch_args = ["--disable-blink-features=AutomationControlled"]
                self._browser = self._pw.chromium.launch(
                    headless=self._headless,
                    downloads_path=str(downloads_dir),
                    args=[*launch_args, marker] if marker else launch_args,
                )
                self._processes.refresh()
                self._context = self._browser.new_context(
                    user_agent=_DEFAULT_USER_AGENT,
                    locale="ru-RU",
                    timezone_id="Europe/Moscow",
                    extra_http_headers={
                        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
                    },
                )
                self._page = self._context.new_page()
            except BaseException:
                self.close()  # still covered by ``starting``: a stop meanwhile finds the driver
                raise
        return self._page

    def fetch(self, url: str) -> FetchedPage:
        page = self._ensure_started()
        response = page.goto(url, wait_until="domcontentloaded", timeout=self._timeout_ms)
        if self._settle_ms > 0:
            page.wait_for_timeout(self._settle_ms)
        with contextlib.suppress(Exception):
            page.wait_for_load_state("domcontentloaded", timeout=5_000)
        content = page.content()
        final_url = str(getattr(page, "url", url) or url)
        status_code = int(getattr(response, "status", 200) or 200) if response is not None else 200
        raw_headers = getattr(response, "headers", None)
        headers = dict(raw_headers) if isinstance(raw_headers, Mapping) else {}
        return FetchedPage(
            requested_url=url,
            final_url=final_url,
            status_code=status_code,
            html=content,
            headers=headers,
        )

    def close(self) -> None:
        for obj, method in (
            (self._context, "close"),
            (self._browser, "close"),
        ):
            if obj is not None:
                with contextlib.suppress(Exception):
                    getattr(obj, method)()
        if self._pw_cm is not None:
            with contextlib.suppress(Exception):
                self._pw_cm.__exit__(None, None, None)
        # Nothing of the browser may outlive the close (a graceful close that left Chromium
        # running included); its scratch directory goes once the tree is confirmed gone.
        processes, run = self._processes, self._run
        self._page = None
        self._context = None
        self._browser = None
        self._pw = None
        self._pw_cm = None
        self._processes = None
        self._run = None
        if processes is not None:
            try:
                gone = processes.ensure_gone()
            except Exception:  # an unreadable table, say: nothing is confirmed
                gone = False
            if gone:
                processes.finish()  # runs its cleanups: the run directory goes (RunScratch)
            else:
                # Not confirmed gone (survivors, an unreadable table): the tree is not dropped
                # with this fetcher. browser_guard keeps custody of it: registered for SIGTERM
                # and exit, killed and checked again before this process launches anything
                # else, and its run directory (whose descriptor it holds) removed once it is
                # confirmed gone, never from under a Chromium that may still use it.
                quarantine(processes)
        elif run is not None:
            run.remove()


@dataclass(slots=True)
class EdisclosureCollectResult:
    """Summary and diagnostics of an e-disclosure collection run."""

    source_slug: str
    status: str
    started_at: datetime
    finished_at: datetime
    tickers_attempted: int = 0
    tickers_fetched: int = 0
    tickers_with_filings: int = 0
    emitents_attempted: int = 0
    emitents_fetched: int = 0
    pages_fetched: int = 0
    event_pages_fetched: int = 0
    total_records: int = 0
    documents_new: int = 0
    documents_updated: int = 0
    documents_unchanged: int = 0
    scores_created: int = 0
    scores_existing: int = 0
    blocked: int = 0
    no_table: int = 0
    load_errors: int = 0
    errors: int = 0
    aborted: bool = False
    stopped_on_challenge: bool = False
    challenge_vendor: str | None = None
    challenge_url: str | None = None
    error_messages: list[str] = field(default_factory=list)
    sleep_intervals: list[float] = field(default_factory=list)
    unparsed_samples_saved: list[str] = field(default_factory=list)
    filings: list[FilingRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_slug": self.source_slug,
            "status": self.status,
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat(),
            "tickers_attempted": self.tickers_attempted,
            "tickers_fetched": self.tickers_fetched,
            "tickers_with_filings": self.tickers_with_filings,
            "emitents_attempted": self.emitents_attempted,
            "emitents_fetched": self.emitents_fetched,
            "pages_fetched": self.pages_fetched,
            "event_pages_fetched": self.event_pages_fetched,
            "total_records": self.total_records,
            "documents_new": self.documents_new,
            "documents_updated": self.documents_updated,
            "documents_unchanged": self.documents_unchanged,
            "scores_created": self.scores_created,
            "scores_existing": self.scores_existing,
            "blocked": self.blocked,
            "no_table": self.no_table,
            "load_errors": self.load_errors,
            "errors": self.errors,
            "aborted": int(self.aborted),
            "stopped_on_challenge": self.stopped_on_challenge,
            "challenge_vendor": self.challenge_vendor,
            "challenge_url": self.challenge_url,
            "error_messages": list(self.error_messages),
            "unparsed_samples_saved": list(self.unparsed_samples_saved),
        }

    def summary_lines(self) -> list[str]:
        lines = [
            f"{self.source_slug}: {self.status} "
            f"tickers={self.tickers_fetched}/{self.tickers_attempted} "
            f"records={self.total_records} "
            f"docs_new={self.documents_new} docs_updated={self.documents_updated} "
            f"scores_new={self.scores_created} "
            f"blocked={self.blocked} no_table={self.no_table} "
            f"load_errors={self.load_errors} aborted={int(self.aborted)}"
        ]
        if self.stopped_on_challenge:
            lines.append(
                f"stopped on challenge ({self.challenge_vendor or 'unknown'}) at {self.challenge_url}"
            )
        return lines


def ensure_edisclosure_source(
    session: Session,
    *,
    slug: str = EDISCLOSURE_SOURCE_SLUG,
) -> Source:
    """Create or return the ``edisclosure`` :class:`Source` row with MSK timezone config."""
    session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
        {"k": f"mi.collect.edisclosure.source:{slug}"},
    )
    inst = session.scalar(select(Institution).where(Institution.slug == "interfax_edisclosure"))
    if inst is None:
        inst = Institution(
            slug="interfax_edisclosure",
            name="Interfax Corporate Disclosure Center (e-disclosure.ru)",
            kind="regulator",
            country="RU",
            url=EDISCLOSURE_BASE_URL,
        )
        session.add(inst)
        session.flush()

    source = session.scalar(select(Source).where(Source.slug == slug))
    default_cfg = {
        "timezone": "Europe/Moscow",
        "russian_feed": True,
        "collector": "edisclosure",
    }
    if source is None:
        source = Source(
            slug=slug,
            name="Interfax e-disclosure.ru (714-P Mandatory Corporate Disclosures)",
            url=EDISCLOSURE_BASE_URL,
            source_type="edisclosure",
            license_class=LicenseClass.PUBLIC,
            region_tags=["RU", "russia"],
            asset_tags=["equities", "credit"],
            type_tags=["disclosure", "regulatory"],
            tier=1,
            my_pick=False,
            institution_id=inst.id,
            config=default_cfg,
            notes="Mandatory Russian corporate disclosures (Bank of Russia Regulation 714-P).",
        )
        session.add(source)
        session.flush()
    else:
        if source.institution_id is None:
            source.institution_id = inst.id
        merged_cfg = {**default_cfg, **(source.config or {})}
        if merged_cfg != source.config:
            source.config = merged_cfg
            session.flush()
    return source


def _render_filing_document_html(
    filing: FilingRecord,
    tickers: Sequence[str],
    raw_event_html: str | None,
) -> bytes:
    """Render deterministic HTML evidence for a filing when no raw event HTML was fetched."""
    if raw_event_html:
        return raw_event_html.encode("utf-8", errors="replace")
    esc_title = html_lib.escape(filing.title)
    esc_issuer = html_lib.escape(filing.issuer_text or ", ".join(tickers))
    esc_body = html_lib.escape(filing.body or filing.summary or "")
    esc_pub = html_lib.escape(filing.pub_date_raw)
    esc_evt = html_lib.escape(filing.event_date_raw)
    esc_url = html_lib.escape(filing.event_url)
    return (
        f'<!DOCTYPE html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{esc_title}</title>\n</head>\n<body>\n"
        f'<article data-external-id="{html_lib.escape(filing.canonical_external_id)}" '
        f'data-filing-type="{html_lib.escape(filing.filing_type)}">\n'
        f"<h1>{esc_title}</h1>\n"
        f'<p class="issuer">{esc_issuer}</p>\n'
        f'<p class="dates">Дата события: {esc_evt} | Дата публикации: {esc_pub}</p>\n'
        f'<p class="url">{esc_url}</p>\n'
        f'<div class="section2">{esc_body}</div>\n'
        f"</article>\n</body>\n</html>\n"
    ).encode()


def _build_clean_text(title: str, body: str, summary: str) -> str:
    content = (body or summary or "").strip()
    if content and content != title.strip():
        return f"{title.strip()}\n\n{content}"
    return title.strip()


def _save_unparsed_sample(
    settings: Settings,
    *,
    run_date: date,
    status: str,
    label: str,
    html: str,
) -> str:
    """Save one diagnostic ``{date}_{status}_{label}.html`` beneath guarded ``MI_DATA_ROOT``."""
    check_data_root(settings=settings)
    safe_label = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in label)
    safe_status = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in status)
    unparsed_dir = private_dir(settings.data_root, "edisclosure", "unparsed")
    filename = f"{run_date.isoformat()}_{safe_status}_{safe_label}.html"
    target = check_not_escaping(unparsed_dir, filename)
    dir_fd = open_dir_nofollow(unparsed_dir)
    try:
        with contextlib.suppress(FileExistsError):
            fd = os.open(
                filename,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=dir_fd,
            )
            with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as handle:
                handle.write(html)
    except OSError as exc:
        raise UnsafePathError(f"{target} is unsafe (a symlink or inaccessible target)") from exc
    finally:
        os.close(dir_fd)
    return str(target)


def _bounded_published_at(
    rep: FilingRecord,
    *,
    now: datetime,
    first_seen_at: datetime,
) -> tuple[datetime | None, PublishedAtConfidence, str | None]:
    """Return ``(published_at, confidence, tz_provenance)`` or ``(None, UNKNOWN, None)`` when out of bounds."""
    upper_bound = min(now, first_seen_at) + PUBLISHED_AT_FUTURE_SLACK
    if MIN_PUBLISHED_AT <= rep.published_at <= upper_bound:
        return rep.published_at, rep.published_at_confidence, rep.published_at_tz
    return None, PublishedAtConfidence.UNKNOWN, None


def _sleep_politely(
    delay_seconds: float,
    jitter_seconds: float,
    *,
    rng: random.Random,
    sleep_fn: Callable[[float], None],
    recorded_intervals: list[float],
) -> None:
    base = max(0.0, float(delay_seconds))
    jitter = rng.uniform(0.0, max(0.0, float(jitter_seconds))) if jitter_seconds > 0 else 0.0
    wait_s = base + jitter
    recorded_intervals.append(wait_s)
    if wait_s > 0:
        sleep_fn(wait_s)


def _select_target_mapping(
    full_mapping: Mapping[str, int],
    ticker_filter: str | Sequence[str] | None,
) -> dict[str, int]:
    if ticker_filter is None:
        return {str(k).strip().upper(): int(v) for k, v in full_mapping.items()}
    if isinstance(ticker_filter, str):
        wanted = {t.strip().upper() for t in ticker_filter.split(",") if t.strip()}
    else:
        wanted = {str(t).strip().upper() for t in ticker_filter if str(t).strip()}
    return {
        str(k).strip().upper(): int(v)
        for k, v in full_mapping.items()
        if str(k).strip().upper() in wanted
    }


def _call_fetcher(
    fetcher: EdisclosurePageFetcher | Callable[[str], FetchedPage],
    url: str,
) -> FetchedPage:
    if callable(fetcher):
        return fetcher(url)
    return fetcher.fetch(url)


@heavy
def collect_edisclosure(
    engine: Engine,
    *,
    settings: Settings | None = None,
    source_slug: str = EDISCLOSURE_SOURCE_SLUG,
    mapping_path: Path | None = None,
    issuer_mapping: Mapping[str, int] | None = None,
    ticker_filter: str | Sequence[str] | None = None,
    since_date: date | None = None,
    days: int = DEFAULT_DEDUPE_HORIZON_DAYS,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    jitter_seconds: float = DEFAULT_JITTER_SECONDS,
    fetch_event_bodies: bool = True,
    score_filings: bool = True,
    scorer_version: str = DEFAULT_SCORER_VERSION,
    dry_run: bool = False,
    headless: bool | None = None,
    warmup: bool = True,
    save_unparsed_samples: bool = True,
    fetcher: EdisclosurePageFetcher | Callable[[str], FetchedPage] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    now: datetime | None = None,
    registry_resolver: DisclosureRegistryResolver
    | Callable[..., RegistryResolution | None]
    | None = None,
) -> EdisclosureCollectResult:
    """Collect e-disclosure.ru filings politely, store documents/blobs/chunks, and score them."""
    cfg = settings or get_settings()
    # Fail closed on unsafe/unmounted data root before touching the network or DB.
    check_data_root(settings=cfg)

    started = now or datetime.now(UTC)
    run_date = started.astimezone(MSK).date()
    effective_since = since_date or (run_date - timedelta(days=max(1, days)))
    cutoff_utc = datetime(
        effective_since.year, effective_since.month, effective_since.day, tzinfo=MSK
    ).astimezone(UTC)

    prng = rng or random.Random()
    raw_mapping = (
        dict(issuer_mapping) if issuer_mapping is not None else load_issuer_mapping(mapping_path)
    )
    selected_mapping = _select_target_mapping(raw_mapping, ticker_filter)
    grouped_emitents = group_tickers_by_emitent_id(selected_mapping)

    result = EdisclosureCollectResult(
        source_slug=source_slug,
        status=STATUS_OK,
        started_at=started,
        finished_at=started,
        tickers_attempted=len(selected_mapping),
        emitents_attempted=len(grouped_emitents),
    )

    with Session(engine) as session, session.begin():
        source = ensure_edisclosure_source(session, slug=source_slug)
        source_id = source.id
        # Preload known canonical external_ids -> stored body metadata so we never
        # re-fetch an event detail page whose Section-2 body is already in MI.
        known_bodies: dict[str, dict[str, Any]] = {}
        for preload_doc in session.scalars(select(Document).where(Document.source_id == source_id)):
            doc_meta = preload_doc.meta or {}
            ext_id = doc_meta.get("external_id")
            stored_body = str(doc_meta.get("body") or "").strip()
            if ext_id and stored_body:
                known_bodies[str(ext_id)] = {
                    "body": stored_body,
                    "summary": str(doc_meta.get("summary") or ""),
                    "body_source_url": str(doc_meta.get("body_source_url") or ""),
                    "dividend_recommendation": bool(doc_meta.get("dividend_recommendation")),
                }

    if not selected_mapping:
        result.finished_at = now or datetime.now(UTC)
        record_visit(
            engine,
            source_id,
            VisitOutcome(
                status=STATUS_OK,
                started_at=started,
                finished_at=result.finished_at,
                pages_fetched=0,
                not_modified=0,
                documents_seen=0,
                documents_new=0,
                error=None,
            ),
        )
        return result

    owns_fetcher = fetcher is None
    active_fetcher: EdisclosurePageFetcher | Callable[[str], FetchedPage] = (
        PlaywrightEdisclosureFetcher(settings=cfg, headless=headless)
        if fetcher is None
        else fetcher
    )

    # Track per-canonical-filing groups: canonical_external_id -> (list[FilingRecord], raw_event_html)
    canonical_groups: dict[str, tuple[list[FilingRecord], str | None]] = {}
    saved_statuses: set[str] = set()

    def _record_challenge_stop(
        vendor: str,
        reason: str,
        url: str,
        html_body: str,
        label: str,
        *,
        affected_tickers: int = 1,
    ) -> None:
        result.blocked += max(1, affected_tickers)
        result.errors += max(1, affected_tickers)
        result.aborted = True
        result.stopped_on_challenge = True
        result.challenge_vendor = vendor
        result.challenge_url = url
        msg = f"stopped on challenge ({vendor}: {reason}) at {url}"
        result.error_messages.append(msg)
        if save_unparsed_samples and html_body and "blocked" not in saved_statuses:
            saved_path = _save_unparsed_sample(
                cfg,
                run_date=run_date,
                status="blocked",
                label=label,
                html=html_body,
            )
            result.unparsed_samples_saved.append(saved_path)
            saved_statuses.add("blocked")

    def _browser_did_not_start(label: str, exc: BrowserStartError, affected: int = 1) -> None:
        # The fetcher's browser did not start (or may not): no page of the run can be fetched,
        # whichever way the fetcher was handed in. The run ends here, as a failed start always
        # did for an owned fetcher; nothing else is launched for its other pages.
        result.load_errors += affected
        result.errors += affected
        result.aborted = True
        result.error_messages.append(f"{label}: {type(exc).__name__}: {exc}")

    try:
        # 1. Optional warmup visit to e-disclosure home page
        if warmup:
            try:
                home_page = _call_fetcher(active_fetcher, f"{EDISCLOSURE_BASE_URL}/")
                result.pages_fetched += 1
                interstitial = detect_interstitial(
                    home_page.html,
                    home_page.final_url,
                    status_code=home_page.status_code,
                    headers=home_page.headers,
                )
                if interstitial is not None:
                    vendor, reason = interstitial
                    _record_challenge_stop(
                        vendor,
                        reason,
                        home_page.final_url or f"{EDISCLOSURE_BASE_URL}/",
                        home_page.html,
                        "__home__",
                        affected_tickers=1,
                    )
            except BrowserStartError as exc:
                _browser_did_not_start("home warmup failed", exc)
            except (DataRootError, UnsafePathError, BrowserUnavailableError):
                raise
            except BotChallengeError as exc:
                _record_challenge_stop(
                    exc.vendor,
                    str(exc),
                    exc.url,
                    "",
                    "__home__",
                    affected_tickers=1,
                )
            except Exception as exc:
                result.load_errors += 1
                result.errors += 1
                result.error_messages.append(f"home warmup failed: {type(exc).__name__}: {exc}")
                if (
                    isinstance(active_fetcher, PlaywrightEdisclosureFetcher)
                    and active_fetcher._page is None
                ):
                    result.aborted = True

        # 2. Fetch company pages once per EmitentId (polite delay + jitter, stop-on-challenge)
        for idx, (emitent_id, tickers) in enumerate(grouped_emitents.items()):
            if result.stopped_on_challenge or result.aborted:
                break
            if idx > 0 or warmup:
                _sleep_politely(
                    delay_seconds,
                    jitter_seconds,
                    rng=prng,
                    sleep_fn=sleep_fn,
                    recorded_intervals=result.sleep_intervals,
                )

            company_url = COMPANY_PAGE_URL_TEMPLATE.format(emitent_id=emitent_id)
            primary_ticker = tickers[0]
            try:
                page = _call_fetcher(active_fetcher, company_url)
                result.pages_fetched += 1
            except BrowserStartError as exc:
                _browser_did_not_start(f"{primary_ticker} ({company_url})", exc, len(tickers))
                break
            except (DataRootError, UnsafePathError, BrowserUnavailableError):
                raise
            except BotChallengeError as exc:
                _record_challenge_stop(
                    exc.vendor,
                    str(exc),
                    exc.url or company_url,
                    "",
                    primary_ticker,
                    affected_tickers=len(tickers),
                )
                break
            except Exception as exc:
                result.load_errors += len(tickers)
                result.errors += len(tickers)
                result.error_messages.append(
                    f"{primary_ticker} ({company_url}): {type(exc).__name__}: {exc}"
                )
                if (
                    isinstance(active_fetcher, PlaywrightEdisclosureFetcher)
                    and active_fetcher._page is None
                ):
                    result.aborted = True
                    break
                continue

            parsed_primary = parse_company_page(
                page.html,
                primary_ticker,
                emitent_id=emitent_id,
                final_url=page.final_url,
                status_code=page.status_code,
                cutoff_utc=cutoff_utc,
            )
            if parsed_primary.status == "blocked":
                _record_challenge_stop(
                    parsed_primary.challenge_vendor or "servicepipe",
                    parsed_primary.reason or "servicepipe_captcha",
                    page.final_url or company_url,
                    page.html,
                    primary_ticker,
                    affected_tickers=len(tickers),
                )
                break

            if parsed_primary.status == "no_table":
                result.no_table += len(tickers)
                result.errors += len(tickers)
                result.error_messages.append(
                    f"{primary_ticker} ({company_url}): {parsed_primary.reason}"
                )
                if save_unparsed_samples and "no_table" not in saved_statuses:
                    saved_path = _save_unparsed_sample(
                        cfg,
                        run_date=run_date,
                        status="no_table",
                        label=primary_ticker,
                        html=page.html,
                    )
                    result.unparsed_samples_saved.append(saved_path)
                    saved_statuses.add("no_table")
                continue

            # Company page parsed as 'ok'
            result.emitents_fetched += 1
            result.tickers_fetched += len(tickers)
            if parsed_primary.records:
                result.tickers_with_filings += len(tickers)

            # Build per-ticker FilingRecord rows for all tickers sharing this emitent_id
            for t_idx, ticker in enumerate(tickers):
                t_records = (
                    parsed_primary.records
                    if t_idx == 0
                    else parse_company_page(
                        page.html,
                        ticker,
                        emitent_id=emitent_id,
                        final_url=page.final_url,
                        status_code=page.status_code,
                        cutoff_utc=cutoff_utc,
                    ).records
                )
                for rec in t_records:
                    result.filings.append(rec)
                    group_records, raw_html = canonical_groups.get(
                        rec.canonical_external_id, ([], None)
                    )
                    group_records.append(rec)
                    canonical_groups[rec.canonical_external_id] = (group_records, raw_html)

        result.total_records = len(result.filings)

        # 3. Enrich Section-2 bodies for eligible filings (once per canonical filing)
        if fetch_event_bodies and not result.stopped_on_challenge:
            for ext_id, (group_records, _) in list(canonical_groups.items()):
                if result.stopped_on_challenge:
                    break
                rep = group_records[0]
                safe_event_url = normalize_edisclosure_event_url(rep.event_url)
                if not safe_event_url or not needs_content_fetch(rep.filing_type):
                    continue

                # Reuse known body from DB if already stored previously
                cached = known_bodies.get(ext_id)
                if cached is not None:
                    for rec in group_records:
                        rec.body = cached["body"]
                        rec.summary = cached["summary"]
                        rec.body_source_url = cached["body_source_url"]
                        rec.dividend_recommendation = is_dividend_recommendation(
                            rec.filing_type, rec.body or rec.summary
                        )
                    continue

                _sleep_politely(
                    delay_seconds,
                    jitter_seconds,
                    rng=prng,
                    sleep_fn=sleep_fn,
                    recorded_intervals=result.sleep_intervals,
                )
                try:
                    evt_page = _call_fetcher(active_fetcher, safe_event_url)
                    result.pages_fetched += 1
                    result.event_pages_fetched += 1
                except BrowserStartError as exc:
                    _browser_did_not_start(f"event {safe_event_url}", exc)
                    break
                except (DataRootError, UnsafePathError, BrowserUnavailableError):
                    raise
                except BotChallengeError as exc:
                    _record_challenge_stop(
                        exc.vendor,
                        str(exc),
                        exc.url or safe_event_url,
                        "",
                        rep.ticker,
                        affected_tickers=1,
                    )
                    break
                except Exception as exc:
                    result.load_errors += 1
                    result.errors += 1
                    result.error_messages.append(
                        f"event {safe_event_url}: {type(exc).__name__}: {exc}"
                    )
                    if (
                        isinstance(active_fetcher, PlaywrightEdisclosureFetcher)
                        and active_fetcher._page is None
                    ):
                        result.aborted = True
                        break
                    continue

                body = extract_section2_from_html(evt_page.html, title=rep.title)
                if (
                    not body
                    or "back_location=" in evt_page.final_url
                    or evt_page.status_code in REFUSAL_STATUSES
                ):
                    evt_interstitial = detect_interstitial(
                        evt_page.html,
                        evt_page.final_url,
                        status_code=evt_page.status_code,
                        headers=evt_page.headers,
                    )
                    if evt_interstitial is not None:
                        vendor, reason = evt_interstitial
                        _record_challenge_stop(
                            vendor,
                            reason,
                            evt_page.final_url or safe_event_url,
                            evt_page.html,
                            rep.ticker,
                            affected_tickers=1,
                        )
                        break

                summary = summary_from_body(body) if body else ""
                body_source_url = (
                    (normalize_edisclosure_event_url(evt_page.final_url) or safe_event_url)
                    if body
                    else ""
                )
                for rec in group_records:
                    rec.body = body
                    rec.summary = summary
                    rec.body_source_url = body_source_url
                    rec.dividend_recommendation = is_dividend_recommendation(
                        rec.filing_type, body or summary
                    )
                canonical_groups[ext_id] = (group_records, evt_page.html if body else None)
    finally:
        if owns_fetcher and hasattr(active_fetcher, "close"):
            active_fetcher.close()

    # 4. Persist documents, blobs, chunks, story clusters, and deterministic scores
    if not dry_run and canonical_groups:
        blobs = BlobStore(cfg)
        persist_now = now or datetime.now(UTC)
        with Session(engine) as session, session.begin():
            source = ensure_edisclosure_source(session, slug=source_slug)
            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
                {"k": f"mi.collect.edisclosure:{source.id}"},
            )
            existing_by_ext_id: dict[str, Document] = {}
            for doc in session.scalars(select(Document).where(Document.source_id == source.id)):
                ext = (doc.meta or {}).get("external_id")
                if ext:
                    existing_by_ext_id[str(ext)] = doc

            for ext_id, (group_records, raw_event_html) in canonical_groups.items():
                rep = group_records[0]
                existing_doc: Document | None = existing_by_ext_id.get(ext_id)
                existing_meta = dict(existing_doc.meta or {}) if existing_doc is not None else {}

                first_seen_ref = (
                    existing_doc.first_seen_at if existing_doc is not None else persist_now
                )
                doc_published_at, doc_pub_confidence, doc_pub_tz = _bounded_published_at(
                    rep,
                    now=persist_now,
                    first_seen_at=first_seen_ref,
                )

                # Preserve previously stored Section-2 body when current run has empty body
                body = rep.body
                summary = rep.summary
                body_source_url = rep.body_source_url
                if not body and existing_meta.get("body"):
                    body = str(existing_meta["body"])
                    summary = str(existing_meta.get("summary") or summary_from_body(body))
                    body_source_url = str(existing_meta.get("body_source_url") or "")
                    for rec in group_records:
                        rec.body = body
                        rec.summary = summary
                        rec.body_source_url = body_source_url
                        rec.dividend_recommendation = is_dividend_recommendation(
                            rec.filing_type, body or summary
                        )

                div_rec = is_dividend_recommendation(rep.filing_type, body or summary)

                # Merge ticker associations across runs (e.g. SBER + SBERP)
                prev_tickers = [
                    str(t).strip().upper() for t in (existing_meta.get("tickers") or [])
                ]
                cur_tickers = [rec.ticker for rec in group_records]
                merged_tickers = sorted({*prev_tickers, *cur_tickers})

                filing_ids_map = dict(existing_meta.get("filing_ids_by_ticker") or {})
                legacy_ids_map = dict(existing_meta.get("legacy_article_ids_by_ticker") or {})
                for rec in group_records:
                    filing_ids_map[rec.ticker] = rec.id
                    legacy_ids_map[rec.ticker] = rec.legacy_article_id

                clean_text = _build_clean_text(rep.title, body, summary)
                text_sha = sha256_text(clean_text)

                if (
                    existing_doc is not None
                    and not raw_event_html
                    and existing_doc.text_sha256 == text_sha
                    and existing_doc.blob_sha is not None
                ):
                    blob_sha = existing_doc.blob_sha
                else:
                    blob_bytes = _render_filing_document_html(rep, merged_tickers, raw_event_html)
                    blob_sha = blobs.put(session, blob_bytes, "text/html")

                safe_doc_event_url = normalize_edisclosure_event_url(rep.event_url)
                doc_url = (
                    safe_doc_event_url
                    or f"{COMPANY_PAGE_URL_TEMPLATE.format(emitent_id=rep.emitent_id or 0)}"
                    f"#{ext_id}"
                )

                meta: dict[str, Any] = {
                    **existing_meta,
                    "collector": "edisclosure",
                    "untrusted_content": True,
                    "license_class": source.license_class.value,
                    "external_id": ext_id,
                    "event_id": rep.event_id,
                    "emitent_id": rep.emitent_id,
                    "issuer_text": rep.issuer_text or existing_meta.get("issuer_text"),
                    "ticker": merged_tickers[0],
                    "tickers": merged_tickers,
                    "filing_ids_by_ticker": filing_ids_map,
                    "legacy_article_ids_by_ticker": legacy_ids_map,
                    "filing_type": rep.filing_type,
                    "dividend_recommendation": div_rec,
                    "pub_date_raw": rep.pub_date_raw,
                    "published_at_raw": rep.published_at.isoformat(),
                    "event_date_raw": rep.event_date_raw,
                    "published_at_tz": doc_pub_tz,
                    "summary": summary,
                    "body": body,
                    "body_source_url": body_source_url,
                    "event_url": safe_doc_event_url,
                    "source": rep.source,
                }
                if doc_published_at is not None and rep.published_at_date_only:
                    meta["published_at_date_only"] = True
                else:
                    meta.pop("published_at_date_only", None)

                if existing_doc is None:
                    evt_time = document_event_time(
                        published_at=doc_published_at,
                        first_seen_at=persist_now,
                        ingested_at=persist_now,
                    )
                    cluster_id = assign_story_cluster(
                        session,
                        title=rep.title,
                        clean_text=clean_text,
                        event_time=evt_time,
                        blob_sha=blob_sha,
                    )
                    available_at = (
                        max(doc_published_at, persist_now)
                        if doc_published_at is not None
                        else persist_now
                    )
                    doc = Document(
                        source_id=source.id,
                        blob_sha=blob_sha,
                        url=doc_url,
                        title=rep.title,
                        lang="ru",
                        authors=[rep.issuer_text] if rep.issuer_text else [],
                        doc_type="disclosure",
                        published_at=doc_published_at,
                        published_at_confidence=doc_pub_confidence,
                        published_at_tz=doc_pub_tz,
                        first_seen_at=persist_now,
                        ingested_at=persist_now,
                        available_at=available_at,
                        content_version=1,
                        story_cluster_id=cluster_id,
                        text_sha256=text_sha,
                        clean_text=clean_text,
                        backfill=False,
                        meta=meta,
                    )
                    session.add(doc)
                    session.flush()
                    sync_document_chunks(session, doc.id, clean_text)
                    existing_by_ext_id[ext_id] = doc
                    target_doc = doc
                    result.documents_new += 1
                elif existing_doc.text_sha256 != text_sha or existing_doc.blob_sha != blob_sha:
                    prev_version = int(existing_doc.content_version or 1)
                    rev_entry = build_revision_entry(
                        version=prev_version,
                        blob_sha=existing_doc.blob_sha,
                        text_sha256=existing_doc.text_sha256,
                        superseded_at=persist_now,
                        published_at=existing_doc.published_at,
                        edited_at=existing_doc.edited_at,
                        ingested_at=existing_doc.ingested_at,
                    )
                    meta["revisions"] = append_revision(
                        existing_doc.meta.get("revisions"), rev_entry
                    )
                    previous_shas = list(existing_doc.meta.get("previous_blob_shas", []))
                    if existing_doc.blob_sha and existing_doc.blob_sha not in previous_shas:
                        previous_shas.append(existing_doc.blob_sha)
                    meta["previous_blob_shas"] = previous_shas

                    existing_doc.blob_sha = blob_sha
                    existing_doc.url = doc_url or existing_doc.url
                    existing_doc.title = rep.title or existing_doc.title
                    if rep.issuer_text and not existing_doc.authors:
                        existing_doc.authors = [rep.issuer_text]
                    existing_doc.edited_at = persist_now
                    # Newly recovered text cannot be prospectively available before recovery.
                    existing_doc.available_at = max(existing_doc.available_at, persist_now)
                    existing_doc.content_version = prev_version + 1
                    existing_doc.text_sha256 = text_sha
                    existing_doc.clean_text = clean_text
                    evt_time = document_event_time(
                        published_at=existing_doc.published_at,
                        first_seen_at=existing_doc.first_seen_at,
                        ingested_at=existing_doc.ingested_at,
                    )
                    existing_doc.story_cluster_id = assign_story_cluster(
                        session,
                        title=existing_doc.title,
                        clean_text=clean_text,
                        event_time=evt_time,
                        blob_sha=blob_sha,
                        exclude_doc_id=existing_doc.id,
                    )
                    existing_doc.meta = meta
                    session.flush()
                    sync_document_chunks(session, existing_doc.id, clean_text)
                    target_doc = existing_doc
                    result.documents_updated += 1
                else:
                    if existing_doc.meta != meta:
                        existing_doc.meta = meta
                        session.flush()
                    target_doc = existing_doc
                    result.documents_unchanged += 1

                if score_filings:
                    for ticker in merged_tickers:
                        filing_key = filing_ids_map.get(ticker) or f"{ticker}_{ext_id}"
                        _, created = score_and_persist_filing(
                            session,
                            document_id=target_doc.id,
                            filing_key=filing_key,
                            ticker=ticker,
                            title=rep.title,
                            summary=summary,
                            body=body,
                            filing_type=rep.filing_type,
                            emitent_id=rep.emitent_id,
                            issuer_text=rep.issuer_text,
                            published_at=target_doc.published_at,
                            published_at_tz=target_doc.published_at_tz,
                            published_at_date_only=bool(
                                (target_doc.meta or {}).get("published_at_date_only")
                            ),
                            event_url=safe_doc_event_url,
                            body_source_url=body_source_url,
                            scorer_version=scorer_version,
                            registry_resolver=registry_resolver,
                        )
                        if created:
                            result.scores_created += 1
                        else:
                            result.scores_existing += 1

    result.finished_at = now or datetime.now(UTC)
    if result.stopped_on_challenge or (result.errors > 0 and result.tickers_fetched == 0):
        result.status = STATUS_ERROR
    elif result.errors > 0:
        result.status = STATUS_PARTIAL
    else:
        result.status = STATUS_OK

    error_summary = "; ".join(result.error_messages[:5]) if result.error_messages else None
    if not dry_run:
        record_visit(
            engine,
            source_id,
            VisitOutcome(
                status=result.status,
                started_at=started,
                finished_at=result.finished_at,
                pages_fetched=result.pages_fetched,
                not_modified=result.documents_unchanged,
                documents_seen=len(canonical_groups),
                documents_new=result.documents_new,
                error=error_summary,
            ),
        )
        with Session(engine) as session, session.begin():
            if result.stopped_on_challenge:
                record_event(
                    session,
                    "edisclosure.challenge_stopped",
                    entity_type="source",
                    entity_id=source_id,
                    actor=EDISCLOSURE_ACTOR,
                    payload={
                        "source_slug": source_slug,
                        "vendor": result.challenge_vendor,
                        "url": result.challenge_url,
                        "blocked": result.blocked,
                        "pages_fetched": result.pages_fetched,
                        "unparsed_samples_saved": result.unparsed_samples_saved,
                    },
                )
            record_event(
                session,
                "collect.edisclosure",
                entity_type="source",
                entity_id=source_id,
                actor=EDISCLOSURE_ACTOR,
                payload=result.to_dict(),
            )

    return result


__all__ = [
    "DEFAULT_DEDUPE_HORIZON_DAYS",
    "DEFAULT_DELAY_SECONDS",
    "DEFAULT_JITTER_SECONDS",
    "EDISCLOSURE_ACTOR",
    "EDISCLOSURE_SOURCE_SLUG",
    "BrowserStartError",
    "EdisclosureCollectResult",
    "EdisclosurePageFetcher",
    "FetchedPage",
    "PlaywrightEdisclosureFetcher",
    "collect_edisclosure",
    "ensure_edisclosure_source",
    "resolve_headless",
]
