"""``mi backfill`` commands."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from mi.ops.window import window_command

backfill_app = typer.Typer(no_args_is_help=True, help="Paced historical archive backfill.")


def _engine():
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine

    try:
        return make_engine(get_settings().require_pg_dsn())
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@backfill_app.command("anchors")
@window_command
def anchors_command(
    manifest: Annotated[Path | None, typer.Option("--manifest")] = None,
    source: Annotated[str | None, typer.Option("--source")] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
    host_delay: Annotated[
        list[str] | None,
        typer.Option("--host-delay", help="HOST=SECONDS; may repeat, minimum 2 seconds."),
    ] = None,
) -> None:
    """Resume verified public PDFs only; discovery pages and unverified entries are skipped."""
    from math import isfinite

    from mi.backfill.anchors import import_anchors, load_anchors

    try:
        entries = load_anchors(str(manifest) if manifest else None)
        if source:
            entries = tuple(entry for entry in entries if entry.source == source)
        if limit is not None:
            entries = entries[:limit]
        delays = {}
        for value in host_delay or []:
            host, seconds = value.split("=", 1)
            delay = float(seconds)
            if not host or not isfinite(delay) or delay < 2:
                raise ValueError("host delays must be HOST=SECONDS with finite seconds >= 2")
            delays[host.lower()] = delay
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    engine = _engine()
    try:
        result = import_anchors(engine, anchors=entries, host_delays=delays)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        engine.dispose()
    errors = sum(item.status != "ok" for item in result)
    typer.echo(f"anchors={len(entries)} results={len(result)} errors={errors}")
    if errors:
        raise typer.Exit(code=1)


@backfill_app.command("schedule")
def schedule_command(
    date_from: Annotated[str, typer.Option("--from", help="Inclusive YYYY-MM-DD.")],
    date_to: Annotated[str, typer.Option("--to", help="Inclusive YYYY-MM-DD.")],
    slug: Annotated[str | None, typer.Argument(help="Source slug.")] = None,
    source_option: Annotated[str | None, typer.Option("--source", "-s")] = None,
    spare_quota: Annotated[
        bool, typer.Option("--spare-quota", help="Confirm spare subscription quota is available.")
    ] = False,
    rescan: Annotated[
        bool, typer.Option("--rescan", help="Recheck completed listing ranges.")
    ] = False,
    resume_stopped: Annotated[
        bool,
        typer.Option("--resume-stopped", help="Retry the original stopped range after review."),
    ] = False,
) -> None:
    """Queue date-bounded monthly ranges; actual work waits for the nightly window."""
    from mi.backfill.archive import schedule_archive

    source = slug or source_option
    if not source or (slug and source_option and slug != source_option):
        raise typer.BadParameter("provide one source slug")
    try:
        first, last = date.fromisoformat(date_from), date.fromisoformat(date_to)
    except ValueError as exc:
        typer.echo("error: dates must be YYYY-MM-DD", err=True)
        raise typer.Exit(code=2) from exc
    engine = _engine()
    try:
        count = schedule_archive(
            engine,
            source,
            first,
            last,
            spare_quota=spare_quota,
            rescan=rescan,
            resume_stopped=resume_stopped,
        )
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        engine.dispose()
    typer.echo(
        json.dumps(
            {
                "source": source,
                "date_from": str(first),
                "date_to": str(last),
                "scheduled": count,
            }
        )
    )


@backfill_app.command("ensure-listing-sources")
def ensure_listing_sources_command(
    iss_ca_sha256: Annotated[
        str | None,
        typer.Option("--iss-ca-sha256", help="Verified SHA-256 fingerprint of the ISS root CA."),
    ] = None,
    set_iss_pin: Annotated[
        str | None,
        typer.Option(
            "--set-iss-pin", help="Update the root CA fingerprint of the existing ISS source."
        ),
    ] = None,
) -> None:
    """Insert the disabled archive-only Interfax, PRIME and MOEX ISS sources."""
    from mi.backfill.listing_sources import ensure_listing_sources

    engine = _engine()
    try:
        summary = ensure_listing_sources(
            engine, iss_ca_sha256=iss_ca_sha256, set_iss_pin=set_iss_pin
        )
    except ValueError as exc:
        raise typer.BadParameter(
            str(exc), param_hint="--set-iss-pin" if set_iss_pin is not None else "--iss-ca-sha256"
        ) from exc
    finally:
        engine.dispose()
    typer.echo(json.dumps(summary, ensure_ascii=False))


@backfill_app.command("work")
@window_command
def work_command(
    spare_quota: Annotated[
        bool, typer.Option("--spare-quota", help="Confirm spare subscription quota is available.")
    ] = False,
    max_jobs: Annotated[int | None, typer.Option("--max-jobs", min=1)] = None,
    source: Annotated[str | None, typer.Option("--source", "-s")] = None,
    kind: Annotated[str | None, typer.Option("--kind", help="archive or listing.")] = None,
) -> None:
    """Process due archive ranges only in the host spare-quota work window."""
    from mi.backfill.archive import work_archive

    if kind not in (None, "archive", "listing"):
        raise typer.BadParameter("use archive or listing", param_hint="--kind")
    results: list[dict] = []
    engine = _engine()
    try:
        count = work_archive(
            engine,
            spare_quota=spare_quota,
            max_jobs=max_jobs,
            source_slug=source,
            kind=f"backfill.{kind}" if kind else None,
            results=results,
        )
    finally:
        engine.dispose()
    typer.echo(
        json.dumps(
            {
                "processed": count,
                "failed": sum(result["status"] not in {"ok", "deferred"} for result in results),
                "deferred": sum(result["status"] == "deferred" for result in results),
                "results": results,
            },
            ensure_ascii=False,
        )
    )


@backfill_app.command("coverage")
def coverage_command() -> None:
    """Report captured backfill by source/year/region, and seed verification status as JSON."""
    from mi.backfill.coverage import coverage_report

    engine = _engine()
    try:
        typer.echo(json.dumps(coverage_report(engine), ensure_ascii=False))
    finally:
        engine.dispose()


@backfill_app.command("chunks")
@window_command
def chunks_command(
    source: Annotated[str | None, typer.Option("--source", "-s")] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", min=1)] = 200,
) -> None:
    """Backfill chunks for existing unchunked documents with clean_text."""
    from mi.core.chunking import backfill_chunks

    engine = _engine()
    try:
        summary = backfill_chunks(
            engine,
            source_slug=source,
            limit=limit,
            batch_size=batch_size,
        )
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        engine.dispose()
    typer.echo(json.dumps(summary, ensure_ascii=False))
