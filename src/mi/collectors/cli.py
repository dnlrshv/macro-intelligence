"""``mi collect``: web/email collection, daily scheduling, registry import, coverage."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from mi.ops.window import window_command

collect_app = typer.Typer(no_args_is_help=True, help="Collect documents from sources.")


def _fail(message: str, code: int = 2) -> typer.Exit:
    from mi.collectors.redact import redact_text

    typer.echo(f"error: {redact_text(message)}", err=True)
    return typer.Exit(code=code)


def _engine():
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine

    try:
        return make_engine(get_settings().require_pg_dsn())
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc


@collect_app.command("diagnose")
def diagnose_source(
    source: Annotated[str, typer.Argument(help="Registry slug or named legacy recovery source.")],
    url: str | None = typer.Option(
        None, help="Explicit public starting URL (including absent registry sources)."
    ),
    candidate: Annotated[
        list[str] | None,
        typer.Option(
            help="Public feed/sitemap/API candidate; repeatable, shares the ten-request limit."
        ),
    ] = None,
    record: bool = typer.Option(
        True, help="Record sanitized evidence under guarded MI_DATA_ROOT/diagnose."
    ),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Read-only polite diagnosis: robots, >=5s/host, <=10 requests, stop at first challenge."""
    import uuid
    from dataclasses import replace

    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from mi.collectors.diagnose import Diagnoser, record_diagnosis
    from mi.collectors.recovery import legacy_source
    from mi.collectors.sources import SourceRef
    from mi.core.guard import DataRootError, check_data_root
    from mi.core.settings import get_settings
    from mi.db.models import LicenseClass, Source

    try:
        check_data_root()
        ref = None
        if get_settings().pg_dsn:
            engine = _engine()
            try:
                with Session(engine) as session:
                    row = session.scalar(select(Source).where(Source.slug == source))
                    ref = SourceRef.from_row(row) if row else None
            finally:
                engine.dispose()
        present = ref is not None
        ref = ref or legacy_source(source)
        if url:
            ref = (
                replace(ref, url=url, config={})
                if ref
                else SourceRef(uuid.uuid4(), source, source, url, LicenseClass.PUBLIC, {})
            )
        if ref is None:
            raise ValueError("unknown source; pass an explicit public --url")
        with Diagnoser() as probe:
            report = probe.diagnose(ref, candidates=candidate or ())
        payload = report.to_dict()
        payload["registry_present"] = present if get_settings().pg_dsn else None
        if record:
            payload["recorded_at"] = str(record_diagnosis(report))
    except (DataRootError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    if as_json:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
    else:
        typer.echo(
            f"{source}: {report.classification}; {report.reason}; requests={len(report.requests)}"
        )
        for request in report.requests:
            typer.echo(f"  {request.purpose}: {request.status or 'failed'} {request.url}")


@collect_app.command("recover-sources")
def recover_sources(
    source: Annotated[list[str] | None, typer.Option("--source", "-s")] = None,
    apply: bool = typer.Option(
        False, "--apply", help="Apply checked-in reviewed recovery decisions, preserving history."
    ),
) -> None:
    """List inclusive non-ok health + legacy scope, or apply reviewed registry decisions."""
    from dataclasses import asdict

    from mi.collectors.recovery import apply_recovery, recovery_scope
    from mi.core.guard import DataRootError, check_data_root

    engine = _engine()
    try:
        if apply:
            check_data_root()
            result = apply_recovery(engine, source)
        else:
            result = [
                asdict(row) for row in recovery_scope(engine) if not source or row.slug in source
            ]
    except (DataRootError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@collect_app.command("backfill-lang")
def backfill_lang(
    source: Annotated[
        list[str] | None,
        typer.Option("--source", "-s", help="Only these source slugs (repeatable)."),
    ] = None,
    doc_type: Annotated[
        list[str] | None,
        typer.Option(
            "--doc-type",
            help="Only these document types (repeatable; default: pdf, the PDF adapter whose "
            "documents declare no language).",
        ),
    ] = None,
    all_doc_types: bool = typer.Option(False, "--all-doc-types", help="Every document type."),
    apply: bool = typer.Option(
        False, "--apply", help="Write the corrections (default: dry run, nothing is changed)."
    ),
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
) -> None:
    """Correct documents.lang where Cyrillic text was stored under another language (Q11a).

    Dry run by default: prints what would change. ``--apply`` writes the detected language and
    records a ``document.lang_corrected`` event per document; the full-text vector follows.
    """
    from mi.collectors.lang import backfill_document_lang
    from mi.core.guard import DataRootError, check_data_root

    engine = _engine()
    try:
        if apply:
            check_data_root()
        report = backfill_document_lang(
            engine,
            sources=source or None,
            doc_types=None if all_doc_types else (doc_type or ["pdf"]),
            apply=apply,
            limit=limit,
        )
    except (DataRootError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()
    typer.echo(json.dumps(report.as_dict(), indent=2, sort_keys=True, ensure_ascii=False))


@collect_app.command("reparse-pdfs")
def reparse_pdfs_command(
    source: Annotated[str, typer.Option("--source", "-s", help="Source slug.")],
    apply: Annotated[
        bool, typer.Option("--apply", help="Write new revisions for changed text.")
    ] = False,
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
) -> None:
    """Compare stored PDF text with the current parser. Dry run by default."""
    from sqlalchemy.orm import Session

    from mi.collectors.blobs import BlobStore
    from mi.collectors.pdf_reparse import reparse_pdfs
    from mi.core.guard import DataRootError

    engine = _engine()
    try:
        blobs = BlobStore()
        with Session(engine) as session, session.begin():
            report = reparse_pdfs(session, blobs, source=source, apply=apply, limit=limit)
    except (DataRootError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


VisitSecondsOption = Annotated[
    float | None,
    typer.Option(
        "--visit-seconds",
        min=0,
        help="Wall-time budget of one web visit (0 = unlimited; default: MI_WEB_VISIT_SECONDS).",
    ),
]
VisitNewDocumentsOption = Annotated[
    int | None,
    typer.Option(
        "--visit-new-documents",
        min=0,
        help="New-document budget of one web visit (0 = unlimited; default: MI_WEB_VISIT_NEW_DOCUMENTS).",
    ),
]
VisitPagesOption = Annotated[
    int | None,
    typer.Option(
        "--visit-pages",
        min=0,
        help="Fetched-page budget of one web visit (0 = unlimited; default: MI_WEB_VISIT_PAGES).",
    ),
]


def _visit_budget(seconds: float | None, new_documents: int | None, pages: int | None):
    """``MI_WEB_VISIT_*`` over the defaults, then the ``--visit-*`` options. At least one
    dimension must stay bounded (``SourceConfigError`` otherwise)."""
    from mi.collectors.budget import VisitBudget
    from mi.core.settings import get_settings

    overrides = {
        key: value
        for key, value in (
            ("seconds", seconds),
            ("new_documents", new_documents),
            ("pages", pages),
        )
        if value is not None
    }
    return VisitBudget.from_settings(get_settings()).overridden(overrides, where="--visit-*")


@collect_app.command()
@window_command
def web(
    source: Annotated[
        list[str] | None,
        typer.Option(
            "--source", "-s", help="Source slug (repeatable). Default: every enabled source."
        ),
    ] = None,
    visit_seconds: VisitSecondsOption = None,
    visit_new_documents: VisitNewDocumentsOption = None,
    visit_pages: VisitPagesOption = None,
) -> None:
    """Visit sources now: crawl, store raw blobs and documents, record coverage.

    Every web visit is bounded like the scheduled worker's (wall time, new documents, pages;
    a source overrides with ``config.visit_budget``); a bounded visit checkpoints its
    frontier and the next visit resumes it."""
    from mi.collectors.redact import redact_text
    from mi.collectors.scheduler import collect_now
    from mi.collectors.sources import SourceConfigError
    from mi.core.guard import DataRootError

    engine = _engine()
    try:
        budget = _visit_budget(visit_seconds, visit_new_documents, visit_pages)
        results = collect_now(engine, list(source) if source else None, budget=budget)
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except SourceConfigError as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()
    failed = 0
    for r in results:
        s = r.stats
        typer.echo(
            f"{r.slug}: {r.status} new={s.documents_new} updated={s.documents_updated} "
            f"seen={s.documents_seen} pages={s.pages_fetched} not_modified={s.not_modified} "
            f"errors={len(s.errors)}" + (f" ({redact_text(r.error)})" if r.error else "")
        )
        failed += r.status in {"error", "blocked"}
    typer.echo(f"visited {len(results)} source(s), {failed} failed")
    if failed:
        raise typer.Exit(code=1)


@collect_app.command()
@window_command
def rss(
    source: Annotated[
        list[str] | None,
        typer.Option(
            "--source",
            "-s",
            help="RSS source slug (repeatable). Default: every enabled RSS source.",
        ),
    ] = None,
    feeds: Annotated[
        Path | None,
        typer.Option(
            "--feeds",
            exists=True,
            dir_okay=False,
            help="Owner RSS feeds YAML to sync & apply (default: MI_RSS_FEEDS_CONFIG or $MI_DATA_ROOT/etc/rss-feeds.yaml).",
        ),
    ] = None,
) -> None:
    """Poll RSS/Atom sources politely now: conditional GETs, jitter, optional full-text fetch."""
    from mi.collectors.redact import redact_text
    from mi.collectors.rss import RssConfigError, load_rss_config, sync_rss_sources
    from mi.collectors.scheduler import collect_now
    from mi.collectors.sources import RSS_SOURCE_TYPES, SourceConfigError
    from mi.core.guard import DataRootError, check_data_root

    engine = _engine()
    try:
        check_data_root()
        if feeds is not None:
            sync_rss_sources(engine, load_rss_config(feeds))
        results = collect_now(
            engine,
            list(source) if source else None,
            source_types=RSS_SOURCE_TYPES,
            feeds_path=feeds,
        )
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except (SourceConfigError, RssConfigError) as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()
    failed = 0
    for r in results:
        s = r.stats
        typer.echo(
            f"{r.slug}: {r.status} new={s.documents_new} updated={s.documents_updated} "
            f"seen={s.documents_seen} pages={s.pages_fetched} not_modified={s.not_modified} "
            f"errors={len(s.errors)}" + (f" ({redact_text(r.error)})" if r.error else "")
        )
        failed += r.status == "error"
    typer.echo(f"visited {len(results)} source(s), {failed} failed")
    if failed:
        raise typer.Exit(code=1)


@collect_app.command("premium-backfill")
def premium_backfill_command(
    days: Annotated[int, typer.Option("--days", min=1, help="Look-back in days.")],
    source: Annotated[str | None, typer.Option("--source", help="One RSS source slug.")] = None,
    all_sources: Annotated[
        bool, typer.Option("--all", help="All enabled premium RSS sources.")
    ] = False,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Maximum jobs (default 500).")
    ] = None,
    apply: Annotated[
        bool, typer.Option("--apply", help="Enqueue the planned night-window jobs.")
    ] = False,
) -> None:
    """Plan or enqueue premium full-text fetches for existing RSS summaries."""
    from mi.collectors.scheduler import DEFAULT_PREMIUM_BACKFILL_LIMIT, premium_backfill
    from mi.collectors.sources import SourceConfigError
    from mi.core.guard import DataRootError, check_data_root

    if (source is None) == (not all_sources):
        raise _fail("specify exactly one of --source or --all")
    engine = _engine()
    try:
        check_data_root()
        count = premium_backfill(
            engine,
            source=source,
            days=days,
            limit=limit or DEFAULT_PREMIUM_BACKFILL_LIMIT,
            apply=apply,
        )
    except (DataRootError, SourceConfigError) as exc:
        raise _fail(str(exc)) from exc
    except OverflowError as exc:
        raise _fail("--days is too large") from exc
    finally:
        engine.dispose()
    action = "queued" if apply else "dry run: would queue"
    typer.echo(f"{action} {count} premium RSS full-text job(s)")


@collect_app.command("sync-rss")
def sync_rss(
    feeds: Annotated[
        Path | None,
        typer.Argument(
            help="Owner RSS feeds YAML (default: MI_RSS_FEEDS_CONFIG or $MI_DATA_ROOT/etc/rss-feeds.yaml)."
        ),
    ] = None,
) -> None:
    """Sync feed URLs, tiers, tags and politeness settings from an owner RSS YAML into sources."""
    from mi.collectors.rss import (
        RssConfigError,
        load_rss_config,
        resolve_rss_config_path,
        sync_rss_sources,
    )
    from mi.core.settings import get_settings

    try:
        resolved = resolve_rss_config_path(get_settings(), explicit_path=feeds)
        if resolved is None:
            raise RssConfigError(
                "no RSS feeds config found: pass a YAML path, set MI_RSS_FEEDS_CONFIG, "
                "or create $MI_DATA_ROOT/etc/rss-feeds.yaml"
            )
        cfg = load_rss_config(resolved)
    except RssConfigError as exc:
        raise _fail(str(exc)) from exc

    engine = _engine()
    try:
        res = sync_rss_sources(engine, cfg)
    finally:
        engine.dispose()
    typer.echo(
        f"synced {len(res.slugs)} RSS source(s) ({res.created} new, {res.updated} updated, "
        f"{res.protected} protected slug collision(s))"
    )


@collect_app.command()
def schedule(
    day: str | None = typer.Option(None, help="UTC day YYYY-MM-DD (default: today)."),
    kind: Annotated[
        list[str] | None,
        typer.Option(
            "--kind",
            "-k",
            help="Collector kind (repeatable: web, rss, telegram, imap, disclosures).",
        ),
    ] = None,
) -> None:
    """Enqueue today's visit of every enabled source (idempotent per source and day)."""
    from mi.collectors.scheduler import schedule_day
    from mi.collectors.sources import SourceConfigError

    try:
        schedule_for = date.fromisoformat(day) if day else None
    except ValueError as exc:
        raise _fail(f"invalid --day {day!r}") from exc
    engine = _engine()
    try:
        result = schedule_day(engine, schedule_for, enabled_kinds=list(kind) if kind else None)
    except SourceConfigError as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()
    blocked_part = f", blocked {len(result.blocked)}" if result.blocked else ""
    open_part = (
        f", skipped {len(result.skipped_open)} (earlier job still open)"
        if result.skipped_open
        else ""
    )
    typer.echo(
        f"{result.day}: enqueued {len(result.enqueued)}, already queued {len(result.already_queued)}, "
        f"unsupported {len(result.unsupported)}{blocked_part}{open_part}"
    )


@collect_app.command("dedupe-web")
def dedupe_web(
    apply: Annotated[
        bool,
        typer.Option("--apply", help="Delete the duplicates (default: dry-run, change nothing)."),
    ] = False,
) -> None:
    """One-off, idempotent: keep one queued collect.web job per source, drop the duplicates."""
    from mi.collectors.web_backlog import collapse_web_backlog

    engine = _engine()
    try:
        report = collapse_web_backlog(engine, apply=apply)
    finally:
        engine.dispose()
    verb = "removed" if apply else "would remove"
    typer.echo(
        f"{verb} {len(report.removed)} duplicate collect.web job(s) across "
        f"{report.sources_with_duplicates} source(s); queued {report.queued_before} -> "
        f"{report.queued_after}" + ("" if apply else " (dry-run; pass --apply)")
    )


@collect_app.command()
@window_command
def work(
    max_jobs: int | None = typer.Option(None, help="Stop after this many jobs (default: drain)."),
    kind: Annotated[
        list[str] | None,
        typer.Option(
            "--kind",
            "-k",
            help="Collector kind to lease (repeatable: web, rss, telegram, imap, disclosures).",
        ),
    ] = None,
    visit_seconds: VisitSecondsOption = None,
    visit_new_documents: VisitNewDocumentsOption = None,
    visit_pages: VisitPagesOption = None,
) -> None:
    """Run queued collector jobs for enabled kinds until none is due.

    Web visits are bounded (wall time, new documents, pages); a bounded visit checkpoints its
    frontier and the next night's visit resumes it. A source overrides the budget with
    ``config.visit_budget``."""
    from mi.collectors.scheduler import work as run_work
    from mi.collectors.sources import SourceConfigError
    from mi.core.guard import DataRootError

    engine = _engine()
    try:
        budget = _visit_budget(visit_seconds, visit_new_documents, visit_pages)
        out = run_work(
            engine,
            max_jobs=max_jobs,
            enabled_kinds=list(kind) if kind else None,
            budget=budget,
        )
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except SourceConfigError as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()
    failed = sum(r.status in {"error", "blocked"} for r in out.results)
    skipped = len(out.skipped) + sum(r.status == "skipped" for r in out.results)
    typer.echo(f"ran {len(out.results)} job(s), {failed} failed, {skipped} skipped")
    if failed:
        raise typer.Exit(code=1)


@collect_app.command("import-sources")
def import_sources(
    registry: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="research_document_sources.yaml")
    ],
    tiers: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="source_tiers.yaml")
    ] = None,
) -> None:
    """One-off: import the trading-bot source registry (and tiers) into the sources table."""
    from mi.collectors.registry import import_registry

    engine = _engine()
    try:
        result = import_registry(engine, registry, tiers)
    finally:
        engine.dispose()
    typer.echo(
        f"imported {len(result.slugs)} sources ({result.created} new, {result.updated} updated; "
        f"{result.tier_matched} matched a tier, {result.tier_stubs} tier-only stubs)"
    )


@collect_app.command()
def coverage(
    by: str | None = typer.Option(None, help="Group by region, asset or type tag."),
) -> None:
    """Per-source coverage: last visit, last success and last yield, plus the web backlog."""
    from mi.collectors.coverage import coverage_by_dimension, coverage_rows
    from mi.collectors.web_backlog import web_collection_status
    from mi.health.render import format_age

    if by is not None and by not in {"region", "asset", "type"}:
        raise _fail("--by must be region, asset or type")
    engine = _engine()
    try:
        rows = coverage_rows(engine)
        web = web_collection_status(engine)
    finally:
        engine.dispose()
    oldest_queued = (
        format_age((web.generated_at - web.oldest_queued_at).total_seconds())
        if web.oldest_queued_at
        else "-"
    )
    typer.echo(
        f"web backlog: queued={web.queued_jobs} leased={web.leased_jobs} "
        f"duplicates={web.duplicate_jobs} oldest_queued={oldest_queued} "
        f"enabled={web.enabled_sources} never_visited={web.never_visited}"
    )
    stalest = web.oldest_unvisited
    if stalest is not None:
        seen = (
            "never visited"
            if stalest.last_attempt_at is None
            else f"last visited {stalest.last_attempt_at.isoformat(timespec='seconds')}"
        )
        typer.echo(
            f"web oldest unvisited: {stalest.slug} ({seen}, {format_age(stalest.age_seconds)} ago)"
        )
    if by:
        for tag, c in coverage_by_dimension(rows, by).items():
            typer.echo(
                f"{tag}: sources={c['sources']} visited={c['visited']} new={c['last_new_documents']}"
            )
        return
    for r in rows:
        ok = r.last_success_at.isoformat(timespec="seconds") if r.last_success_at else "never"
        attempt = r.last_attempt_at.isoformat(timespec="seconds") if r.last_attempt_at else "never"
        typer.echo(
            f"{r.slug}: {r.last_status or 'unvisited'} last_success={ok} "
            f"new={r.last_documents_new}/{r.last_documents_seen} total_new={r.total_documents_new} "
            f"last_attempt={attempt}"
        )


@collect_app.command()
def login(
    source: Annotated[str, typer.Argument(help="Session key: wsj, barrons, ft or sponsr.")],
    url: Annotated[str | None, typer.Option(help="Login page (default: the known one).")] = None,
) -> None:
    """Log in by hand in a visible browser and store the session under the data root."""
    from mi.collectors.browser import BrowserUnavailableError
    from mi.collectors.login import guided_login
    from mi.collectors.sessions import SessionError
    from mi.core.guard import DataRootError, check_data_root

    try:
        root = check_data_root()
        result = guided_login(
            root,
            source,
            url=url,
            confirm=lambda: typer.confirm(
                "Log in in the browser window (handle any 2FA/captcha), then confirm here "
                "to save the session. Do not close the browser first",
                default=False,
            ),
        )
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except (SessionError, BrowserUnavailableError) as exc:
        raise _fail(str(exc)) from exc
    note = "" if result.logged_in_signal else " (no known auth cookie seen; verify with a collect)"
    typer.echo(f"saved session for {result.source} at {result.path}{note}")


@collect_app.command("import-session")
def import_session_command(
    source: Annotated[str, typer.Argument(help="Session key: wsj, barrons, ft or sponsr.")],
    file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Playwright storage_state JSON.")
    ],
) -> None:
    """Store a Playwright storage_state captured elsewhere (mode 0600, under the data root)."""
    from mi.collectors.sessions import SessionError, import_session
    from mi.core.guard import DataRootError, check_data_root

    try:
        path = import_session(check_data_root(), source, file)
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except SessionError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"stored session for {source} at {path}")


@collect_app.command("probe-sessions")
@window_command
def probe_sessions_command(
    source: Annotated[
        list[str] | None,
        typer.Option(
            "--source",
            "-s",
            help="Session key (repeatable): wsj, barrons, ft or sponsr. Default: all.",
        ),
    ] = None,
    url: Annotated[
        str | None,
        typer.Option("--url", help="Override paywalled article URL when probing a single source."),
    ] = None,
    no_send: Annotated[
        bool, typer.Option("--no-send", help="Evaluate probes without sending Telegram alerts.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the probe report as JSON.")
    ] = False,
) -> None:
    """Probe stored premium sessions against paywalled articles and alert on expiry or failure."""
    from mi.collectors.probe import deliver_session_alerts, probe_sessions
    from mi.collectors.redact import redact_text
    from mi.collectors.sessions import SessionError
    from mi.core.guard import DataRootError, check_data_root
    from mi.core.settings import get_settings
    from mi.llm.sandbox import SandboxError, write_private

    selected = list(source) if source else None
    if url is not None and (selected is None or len(selected) != 1):
        raise _fail("--url requires a single --source")
    try:
        settings = get_settings()
        root = check_data_root(settings)
        url_overrides = {selected[0]: url} if url and selected else None
        report = probe_sessions(root, selected, probe_urls=url_overrides)
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except SessionError as exc:
        raise _fail(str(exc)) from exc

    # Publish already-redacted metadata, including failed probes, for read-only
    # health consumers. A publication failure must not suppress existing alerts.
    snapshot_error = None
    try:
        write_private(root, "health/session-probes.json", json.dumps(report.to_dict()) + "\n")
    except (OSError, SandboxError) as exc:
        snapshot_error = type(exc).__name__

    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        for r in report.results:
            state_label = (
                "ok" if r.ok and not r.alert_required else ("expiring" if r.ok else "failed")
            )
            expiry = (
                f" days_remaining={r.days_remaining:.1f}" if r.days_remaining is not None else ""
            )
            note = f" ({redact_text(r.reason)})" if r.reason else ""
            typer.echo(f"{r.source}: {state_label} chars={r.body_chars}{expiry}{note}")

    if not no_send and report.alerting:
        try:
            deliver_session_alerts(report, settings=settings)
        except Exception as exc:
            raise _fail(f"Telegram alert delivery failed ({type(exc).__name__})", code=1) from None
    if snapshot_error:
        raise _fail(f"session health snapshot unavailable ({snapshot_error})", code=1)
    if not report.ok:
        raise typer.Exit(code=1)


@collect_app.command("email")
@window_command
def email_cmd(
    folder: list[str] | None = typer.Option(  # noqa: B008 - typer declaration
        None,
        "--folder",
        "-f",
        help="IMAP folder to collect (repeatable; default MI_IMAP_FOLDERS or INBOX).",
    ),
    allowlist: Path | None = typer.Option(  # noqa: B008 - typer declaration
        None, "--allowlist", help="Sender allowlist YAML (default MI_IMAP_ALLOWLIST)."
    ),
    limit: int | None = typer.Option(None, min=1, help="At most N new messages per folder."),
    rescan: bool = typer.Option(
        False, "--rescan", help="Re-read every message from UID 1 (idempotent; cursor kept)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the run summary as JSON."),
) -> None:
    """Collect newsletters from the dedicated IMAP inbox (read-only, TLS)."""
    from mi.collectors.email.allowlist import AllowlistError, load_allowlist
    from mi.collectors.email.collector import collect_email
    from mi.collectors.email.imap import ImapError
    from mi.collectors.email.settings import ImapConfigError, load_imap_settings
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine

    try:
        imap_settings = load_imap_settings()
        path = allowlist or imap_settings.allowlist_path
        if path is None:
            raise AllowlistError("no sender allowlist: pass --allowlist or set MI_IMAP_ALLOWLIST")
        senders = load_allowlist(path)
    except (ImapConfigError, AllowlistError) as exc:
        raise _fail(str(exc)) from exc
    settings = get_settings()
    try:
        engine = make_engine(settings.require_pg_dsn())
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    try:
        result = collect_email(
            engine,
            imap_settings,
            senders,
            settings=settings,
            folders=tuple(folder) if folder else None,
            limit=limit,
            rescan=rescan,
        )
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except ImapError as exc:
        raise _fail(str(exc), code=1) from exc
    finally:
        engine.dispose()
    if as_json:
        typer.echo(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        for line in result.summary_lines():
            typer.echo(line)
    if result.errors:
        raise typer.Exit(code=1)


@collect_app.command("edisclosure")
@window_command
def edisclosure_cmd(
    ticker: list[str] | None = typer.Option(  # noqa: B008 - typer declaration
        None,
        "--ticker",
        "-t",
        help="Ticker filter (repeatable or comma-separated; default: all mapped tickers).",
    ),
    since: str | None = typer.Option(
        None,
        "--since",
        help="Publication cutoff date YYYY-MM-DD in Europe/Moscow (default: --days).",
    ),
    days: int = typer.Option(
        7,
        "--days",
        min=1,
        help="Horizon in calendar days when --since is omitted.",
    ),
    delay: float = typer.Option(
        2.0,
        "--delay",
        min=0.0,
        help="Base polite delay in seconds between page requests.",
    ),
    jitter: float = typer.Option(
        1.5,
        "--jitter",
        min=0.0,
        help="Random uniform jitter in seconds added to --delay.",
    ),
    mapping: Path | None = typer.Option(  # noqa: B008 - typer declaration
        None,
        "--mapping",
        help="Custom ticker->EmitentId YAML mapping path.",
    ),
    headless: bool | None = typer.Option(
        None,
        "--headless/--no-headless",
        help="Run browser headless (default: MI_EDISCLOSURE_HEADLESS or True).",
    ),
    score: bool = typer.Option(
        True,
        "--score/--no-score",
        help="Run deterministic rule-based disclosure scoring on collected filings.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Fetch and parse without writing documents or scores to the database.",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Print the run summary as JSON.",
    ),
) -> None:
    """Collect mandatory corporate disclosures from e-disclosure.ru politely (stop-on-challenge)."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.edisclosure.collector import collect_edisclosure

    try:
        since_date = date.fromisoformat(since) if since else None
    except ValueError as exc:
        raise _fail(f"invalid --since {since!r}") from exc

    settings = get_settings()
    try:
        engine = make_engine(settings.require_pg_dsn())
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc

    tickers_list: list[str] | None = None
    if ticker:
        tickers_list = [
            item.strip().upper() for raw in ticker for item in raw.split(",") if item.strip()
        ]

    try:
        result = collect_edisclosure(
            engine,
            settings=settings,
            mapping_path=mapping,
            ticker_filter=tickers_list,
            since_date=since_date,
            days=days,
            delay_seconds=delay,
            jitter_seconds=jitter,
            score_filings=score,
            dry_run=dry_run,
            headless=headless,
        )
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    finally:
        engine.dispose()

    if as_json:
        typer.echo(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        for line in result.summary_lines():
            typer.echo(line)
    if result.errors or result.stopped_on_challenge:
        raise typer.Exit(code=1)


@collect_app.command("score-disclosures")
def score_disclosures_cmd(
    ticker: str | None = typer.Option(
        None,
        "--ticker",
        "-t",
        help="Optional single ticker to score.",
    ),
    scorer_version: str = typer.Option(
        "rules_v1",
        "--scorer-version",
        help="Version tag recorded with scorer='rules'.",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Print scoring counts as JSON.",
    ),
) -> None:
    """Run deterministic rule-based disclosure scoring over stored e-disclosure documents."""
    from sqlalchemy.orm import Session

    from mi.edisclosure.scorer import score_edisclosure_documents

    engine = _engine()
    try:
        with Session(engine) as session, session.begin():
            counts = score_edisclosure_documents(
                session,
                ticker_filter=ticker,
                scorer_version=scorer_version,
            )
    finally:
        engine.dispose()

    if as_json:
        typer.echo(json.dumps(counts, indent=2, sort_keys=True))
    else:
        typer.echo(
            f"edisclosure scores: scanned={counts['documents_scanned']} "
            f"created={counts['scores_created']} existing={counts['scores_existing']}"
        )


@collect_app.command("diagnose-edisclosure")
def diagnose_edisclosure_cmd(
    path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            help="Saved *_blocked_*.html / *_no_table_*.html file or directory.",
        ),
    ],
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Print diagnostic findings as JSON.",
    ),
) -> None:
    """Diagnose saved e-disclosure blocked/no_table HTML samples against reference & MI parsers."""
    from mi.edisclosure.parsing import (
        diagnose_unparsed_directory,
        diagnose_unparsed_sample,
    )

    if path.is_dir():
        diags = diagnose_unparsed_directory(path)
    else:
        html = path.read_text(encoding="utf-8", errors="replace")
        diags = [diagnose_unparsed_sample(html, filename=path.name)]

    if as_json:
        typer.echo(
            json.dumps(
                [
                    {
                        "filename": d.filename,
                        "url": d.url,
                        "failure_category": d.failure_category,
                        "reference_status": d.reference_status,
                        "mi_status": d.mi_status,
                        "vendor": d.vendor,
                        "matched_markers": list(d.matched_markers),
                        "recovered_records_count": d.recovered_records_count,
                        "summary": d.summary,
                    }
                    for d in diags
                ],
                indent=2,
                sort_keys=True,
            )
        )
        return

    for d in diags:
        typer.echo(
            f"{d.filename}: category={d.failure_category} "
            f"ref={d.reference_status} mi={d.mi_status} "
            f"vendor={d.vendor or 'none'} recovered={d.recovered_records_count}"
        )


@collect_app.command("telegram")
@window_command
def telegram_cmd(
    source: Annotated[
        list[str] | None,
        typer.Option(
            "--source",
            "-s",
            help="Telegram source slug (repeatable). Default: every enabled Telegram source.",
        ),
    ] = None,
    backfill_days: int | None = typer.Option(
        None,
        "--backfill-days",
        min=1,
        max=365,
        help="Initial backfill window in days (1..365; default: source config or 365).",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the run summary as JSON."),
) -> None:
    """Collect public Telegram channels via Telethon (dedicated secondary session)."""
    from mi.collectors.redact import redact_text
    from mi.collectors.sources import SourceConfigError
    from mi.collectors.telegram import (
        TelegramSessionError,
        collect_telegram_now,
        redact_telegram_secrets,
    )
    from mi.core.guard import DataRootError

    engine = _engine()
    try:
        results = collect_telegram_now(
            engine,
            list(source) if source else None,
            backfill_days=backfill_days,
        )
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except (SourceConfigError, TelegramSessionError) as exc:
        raise _fail(redact_telegram_secrets(str(exc))) from exc
    finally:
        engine.dispose()

    if as_json:
        payload = [
            {
                "slug": r.slug,
                "status": r.status,
                "error": redact_telegram_secrets(redact_text(r.error)) if r.error else None,
                "documents_new": r.stats.documents_new,
                "documents_updated": r.stats.documents_updated,
                "documents_seen": r.stats.documents_seen,
                "pages_fetched": r.stats.pages_fetched,
                "cursor": r.stats.last_message_id,
                "flood_wait_until": (
                    r.flood_wait_until.isoformat() if r.flood_wait_until is not None else None
                ),
            }
            for r in results
        ]
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for r in results:
            s = r.stats
            err_suffix = f" ({redact_telegram_secrets(redact_text(r.error))})" if r.error else ""
            typer.echo(
                f"{r.slug}: {r.status} new={s.documents_new} updated={s.documents_updated} "
                f"seen={s.documents_seen} pages={s.pages_fetched} cursor={s.last_message_id} "
                f"errors={len(s.errors)}{err_suffix}"
            )
        failed_count = sum(r.status != "ok" for r in results)
        typer.echo(f"visited {len(results)} telegram source(s), {failed_count} non-ok")

    if any(r.status != "ok" for r in results):
        raise typer.Exit(code=1)


@collect_app.command("telegram-history")
@window_command
def telegram_history_cmd(
    source: Annotated[str, typer.Argument(help="Telegram source slug, e.g. tgp_markettwits.")],
    delay: Annotated[
        float, typer.Option("--delay", min=0.0, help="Minimum seconds between page requests.")
    ] = 2.0,
    jitter: Annotated[
        float,
        typer.Option("--jitter", min=0.0, help="Extra uniform 0..S seconds added to each wait."),
    ] = 3.0,
    max_pages: Annotated[
        int | None, typer.Option("--max-pages", min=1, help="Stop after N pages (resumable).")
    ] = None,
    restart: Annotated[
        bool,
        typer.Option(
            "--restart",
            help="Forget the checkpoint and walk again from the newest post "
            "(stored documents are kept and dedupe).",
        ),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Walk one public channel's full t.me/s history (no account), resuming from its checkpoint.

    Foreground and paced (default 2-5 s per page). Each page is checkpointed after its posts
    commit, so Ctrl-C, a crash or the night window's end resume from the last stored page.
    Outside the window use `mi ops run-now collect.telegram-history <slug> ...`."""
    from mi.collectors.redact import redact_text
    from mi.collectors.sources import SourceConfigError
    from mi.collectors.telegram.history import (
        STOP_ALREADY_COMPLETE,
        STOP_COMPLETED,
        HistoryLockLost,
        HistoryPage,
        collect_telegram_history_now,
        oldest_post_time,
    )
    from mi.core.guard import DataRootError

    def report(page: HistoryPage) -> None:
        s = page.stats
        typer.echo(
            f"{source}: page={page.page} posts={page.posts} media_only={page.media_only} "
            f"new={s.documents_new} updated={s.documents_updated} "
            f"unchanged={s.documents_unchanged} cursor={page.cursor} "
            f"oldest={page.oldest_post_id}@{oldest_post_time(page.oldest_post_at)}"
        )

    engine = _engine()
    try:
        result = collect_telegram_history_now(
            engine,
            source,
            delay_seconds=delay,
            jitter_seconds=jitter,
            max_pages=max_pages,
            restart=restart,
            on_page=None if as_json else report,
        )
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except (SourceConfigError, HistoryLockLost) as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()

    if as_json:
        typer.echo(json.dumps(result.summary(), indent=2, sort_keys=True))
    else:
        s = result.stats
        done = f" completed_at={result.completed_at.isoformat()}" if result.completed_at else ""
        typer.echo(
            f"{result.slug}: {result.stop} pages={s.pages_fetched} new={s.documents_new} "
            f"updated={s.documents_updated} unchanged={s.documents_unchanged} "
            f"media_only={result.media_only} no_text={result.no_text} "
            f"cursor={result.cursor}{done}"
            + (f" ({redact_text(result.error)})" if result.error else "")
        )
    if result.status != "ok":
        raise typer.Exit(code=1)
    if result.stop not in {STOP_COMPLETED, STOP_ALREADY_COMPLETE}:
        typer.echo(f"resumable: rerun `mi collect telegram-history {source}` to continue")


@collect_app.command("telegram-history-sources")
def telegram_history_sources_cmd(
    channel: Annotated[
        str | None,
        typer.Option(
            "--channel", help="Add one public channel (username) instead of the built-in list."
        ),
    ] = None,
    name: Annotated[
        str | None, typer.Option("--name", help="Display name (with --channel).")
    ] = None,
    slug: Annotated[
        str | None, typer.Option("--slug", help="Source slug (default tgp_<channel>).")
    ] = None,
    tier: Annotated[int, typer.Option("--tier", min=1, max=5, help="Source tier.")] = 3,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Also write a non-tgp_ slug, or a telegram row no longer marked as a history "
            "source (re-takes it from the daily collector).",
        ),
    ] = False,
) -> None:
    """Create or refresh the `tgp_` sources walked by `mi collect telegram-history`.

    Without --channel: the built-in channels (markettwits, interfaxonline, rbc_news, prime1,
    tass_agency, bbbreaking). The rows are never scheduled (config.collector_kind
    telegram_history); the walk is always run by hand. Existing rows are refreshed only while
    they are still history sources; other rows are reported as protected."""
    import re

    from mi.collectors.telegram.history import (
        TELEGRAM_HISTORY_CHANNELS,
        TelegramHistoryChannel,
        sync_telegram_history_sources,
    )

    if channel is None:
        if name or slug:
            raise _fail("--name and --slug need --channel")
        channels = TELEGRAM_HISTORY_CHANNELS
    else:
        clean = channel.strip().lstrip("@")
        if not re.fullmatch(r"[A-Za-z0-9_]{3,64}", clean):
            raise _fail(f"invalid telegram channel {channel!r}")
        if slug is not None and not re.fullmatch(r"[a-z0-9_]{1,64}", slug):
            raise _fail(f"invalid slug {slug!r} (lowercase letters, digits, underscores)")
        channels = (
            TelegramHistoryChannel(
                clean, name or f"@{clean} (Telegram history)", tier=tier, slug=slug
            ),
        )

    engine = _engine()
    try:
        res = sync_telegram_history_sources(engine, channels, force=force)
    finally:
        engine.dispose()
    for label, slugs in (
        ("created", res.created),
        ("updated", res.updated),
        ("protected", res.protected),
    ):
        if slugs:
            typer.echo(f"{label}: {', '.join(slugs)}")
    if res.protected:
        typer.echo(
            "protected: not a tgp_ slug, not a telegram source, or no longer a history source "
            "(pass another --slug, or --force for a telegram row)",
            err=True,
        )
        raise typer.Exit(code=1)


@collect_app.command("telegram-login")
def telegram_login_cmd(
    api_id: int | None = typer.Option(
        None, "--api-id", help="Telegram API ID (or set MI_TELEGRAM_API_ID)."
    ),
    phone: str | None = typer.Option(
        None,
        "--phone",
        help="Dedicated secondary account phone number (prompted interactively if omitted).",
    ),
    reset_banned: bool = typer.Option(
        False,
        "--reset-banned",
        help="Also clear channel-specific ban stops after confirming the new login.",
    ),
) -> None:
    """Interactively log in a dedicated secondary Telegram account under <data_root>/secrets."""
    from mi.collectors.telegram import (
        TelegramSessionError,
        interactive_telegram_login,
        redact_telegram_secrets,
        reset_telegram_stop_states,
    )
    from mi.core.guard import DataRootError, check_data_root
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine

    try:
        root = check_data_root()
        result = interactive_telegram_login(
            root,
            api_id=api_id,
            phone=phone,
            confirm_secondary=lambda: typer.confirm(
                "Confirm this is a dedicated SECONDARY Telegram user account "
                "(never use the owner's main account)",
                default=False,
            ),
            prompt_api_id=lambda: typer.prompt("Telegram API ID"),
            prompt_api_hash=lambda: typer.prompt("Telegram API hash", hide_input=True),
            prompt_phone=lambda: typer.prompt("Secondary account phone number", hide_input=True),
            prompt_code=lambda: typer.prompt("Telegram login code", hide_input=True),
            prompt_password=lambda: typer.prompt("Telegram 2FA password", hide_input=True),
        )
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    except TelegramSessionError as exc:
        raise _fail(redact_telegram_secrets(str(exc))) from exc

    cleared = 0
    settings = get_settings()
    if settings.pg_dsn:
        engine = make_engine(settings.pg_dsn)
        try:
            cleared = reset_telegram_stop_states(
                engine,
                reset_banned=reset_banned,
                previous_user_id=result.previous_user_id,
                current_user_id=result.user_id,
            )
        finally:
            engine.dispose()

    cleared_note = f" (cleared {cleared} channel stop state(s))" if cleared else ""
    typer.echo(
        f"saved secondary telegram session user_id={result.user_id} at {result.path}{cleared_note}"
    )
