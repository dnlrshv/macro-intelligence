"""``mi annotate batches``: Batch API delivery for paid API seats (Q9d, see mi.llm.batch_api).

``submit`` is heavy work (night window, like ``mi annotate run``); ``poll``, ``list`` and
``cancel`` are light, network-only commands allowed at any time.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

import typer
from sqlalchemy import Engine

from mi.annotation.panel import PanelConfigError
from mi.core.guard import DataRootError
from mi.llm.types import LLMError, QuotaExceeded
from mi.ops.window import window_command

batches_app = typer.Typer(
    no_args_is_help=True,
    help="Batch API delivery (about 50% cheaper) for paid API annotation seats.",
)


@batches_app.callback()
def _group() -> None:
    """Batch API delivery (about 50% cheaper) for paid API annotation seats."""


@contextmanager
def _engine() -> Iterator[Engine]:
    from mi.core.guard import check_data_root
    from mi.core.settings import Settings
    from mi.db.engine import make_engine

    check_data_root(Settings())  # check the root before even opening the database
    engine = make_engine()
    try:
        yield engine
    finally:
        engine.dispose()


def _fail(exc: BaseException) -> typer.Exit:
    from mi.llm.secrets import redact

    blocked = isinstance(exc, QuotaExceeded)
    typer.echo(f"{'blocked' if blocked else 'error'}: {redact(str(exc))}", err=True)
    return typer.Exit(code=1 if blocked else 2)


@batches_app.command("submit")
@window_command
def submit_command(
    seat: Annotated[str, typer.Option("--seat", help="Paid API seat with delivery: batch.")],
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=5, help="Maximum documents to submit (minimum 5)."),
    ] = None,
) -> None:
    """Submit one batch seat's missing cells as a provider batch (night window).

    Same path as ``mi annotate run --seat S``: the gate (mode, kill switch, weekly doc and USD
    caps, budget), the seat's source selector and the runner's storage identity all apply.
    """
    from mi.annotation.panel import load_panel_config
    from mi.annotation.runner import run_panel

    try:
        cfg = load_panel_config().seat(seat)
        if cfg.mode == "off":
            raise PanelConfigError(f"seat {seat!r} is off; enable it before spending money")
        if cfg.cli_mode != "api" or cfg.delivery != "batch":
            raise PanelConfigError(
                f"seat {seat!r} is not a batch-delivery API seat (cli_mode: api, delivery: batch)"
            )
        with _engine() as engine:
            reports = run_panel(engine, seat=seat, limit=limit)
    except (DataRootError, PanelConfigError, KeyError, LLMError, ValueError) as exc:
        raise _fail(exc) from None
    for report in reports:
        for line in getattr(report, "recovered", ()):
            typer.echo(f"{report.seat}\trecovered\t{line}")
        for line in getattr(report, "repairs", ()):
            typer.echo(f"{report.seat}\tquote_repair\t{line}")
        typer.echo(f"{report.seat}\t{report.status}\tbatches={report.batches}\t{report.reason}")
    if any(report.status in {"blocked", "failed"} for report in reports):
        raise typer.Exit(code=1)


@batches_app.command("poll")
def poll_command(
    job: Annotated[str | None, typer.Option("--job", help="Poll only this job id.")] = None,
) -> None:
    """Recover prepared jobs, poll submitted batches and ingest finished ones.

    Light work, any time; recovery sends a never-sent job only inside the night window."""
    from mi.llm.batch_api import poll_batches

    try:
        with _engine() as engine:
            reports = poll_batches(engine, job_id=uuid.UUID(job) if job else None)
    except (DataRootError, PanelConfigError, LLMError, ValueError) as exc:
        raise _fail(exc) from None
    for r in reports:
        typer.echo(
            f"{r.job_id}\t{r.status}\tprovider={r.provider_status or '-'} "
            f"succeeded={r.succeeded} invalid={r.invalid} errored={r.errored} "
            f"expired={r.expired} canceled={r.canceled} usd={r.usd}\t{r.error}"
        )
    if any(r.error for r in reports):
        raise typer.Exit(code=1)


@batches_app.command("list")
def list_command(
    limit: Annotated[int, typer.Option("--limit", min=1)] = 50,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """List recent batch jobs with their request outcomes and USD."""
    from mi.llm.batch_api import list_batches

    try:
        with _engine() as engine:
            rows = list_batches(engine, limit=limit)
    except (DataRootError, LLMError, ValueError) as exc:
        raise _fail(exc) from None
    if as_json:
        payload = [
            {
                "job_id": str(r.job_id),
                "seat": r.seat,
                "provider": r.provider,
                "model": r.model,
                "status": r.status,
                "provider_batch_id": r.provider_batch_id,
                "provider_status": r.provider_status,
                "request_count": r.request_count,
                "reserved_usd": str(r.reserved_usd),
                "settled_usd": str(r.settled_usd),
                "requests_by_status": dict(r.requests_by_status),
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "submitted_at": r.submitted_at.isoformat() if r.submitted_at else None,
                "ingested_at": r.ingested_at.isoformat() if r.ingested_at else None,
            }
            for r in rows
        ]
        typer.echo(json.dumps(payload, indent=2))
        return
    for r in rows:
        counts = ",".join(f"{k}={v}" for k, v in sorted(r.requests_by_status.items()))
        typer.echo(
            f"{r.job_id}\t{r.seat}\t{r.provider}/{r.model}\t{r.status}"
            f"\t{r.provider_batch_id or '-'}\t{r.provider_status or '-'}\trequests={counts}"
            f"\treserved_usd={r.reserved_usd} settled_usd={r.settled_usd}"
        )


@batches_app.command("cancel")
def cancel_command(
    job: Annotated[str, typer.Argument(help="Batch job id.")],
    confirm_not_submitted: Annotated[
        bool,
        typer.Option(
            "--confirm-not-submitted",
            help=(
                "You verified with the provider that the ambiguous submission never created "
                "a batch. Releases the held "
                "reservations; see docs/llm-batches.md."
            ),
        ),
    ] = False,
    settle_at_estimate: Annotated[
        bool,
        typer.Option(
            "--settle-at-estimate",
            help=(
                "Charge every request at its reserved estimate when a terminal batch's data "
                "is unavailable, or an unidentified submission's completion window has passed. "
                "See docs/llm-batches.md."
            ),
        ),
    ] = False,
    inaccessible: Annotated[
        bool,
        typer.Option(
            "--inaccessible",
            help=(
                "With --settle-at-estimate: MI can no longer reach the submitted batch (key "
                "revoked, access lost). Allowed once the provider's execution window is over "
                "(24 h plus results retention); charges every request its reservation."
            ),
        ),
    ] = False,
) -> None:
    """Cancel a batch job (provider-side, or release reservations if never submitted)."""
    from mi.llm.batch_api import cancel_batch

    try:
        with _engine() as engine:
            status = cancel_batch(
                engine,
                uuid.UUID(job),
                confirm_not_submitted=confirm_not_submitted,
                settle_at_estimate=settle_at_estimate,
                inaccessible=inaccessible,
            )
    except (DataRootError, KeyError, LLMError, ValueError) as exc:
        raise _fail(exc) from None
    typer.echo(f"{job}\t{status}")


@batches_app.command("adopt")
def adopt_command(
    job: Annotated[str, typer.Argument(help="Batch job id whose create reply was lost.")],
    provider_batch_id: Annotated[
        str, typer.Argument(help="The provider's batch id, e.g. from the Anthropic console.")
    ],
) -> None:
    """Attach a provider batch to a job whose submission reply was lost, after verifying that
    its request custom_ids are exactly this job's; the next poll ingests it."""
    from mi.llm.batch_api import adopt_batch

    try:
        with _engine() as engine:
            status = adopt_batch(engine, uuid.UUID(job), provider_batch_id)
    except (DataRootError, KeyError, LLMError, ValueError) as exc:
        raise _fail(exc) from None
    typer.echo(f"{job}\t{status}")
