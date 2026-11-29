"""``mi health``: pipeline stage backlog and per-source collection status (read-only)."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mi.health.model import HealthReport
from mi.health.queries import DEFAULT_WINDOW_DAYS, STAGES
from mi.health.services import service_failures, service_log_dir

if TYPE_CHECKING:
    from sqlalchemy import Engine

    from mi.core.settings import Settings
    from mi.health.alerts import AlertResult

# Bounds on the database waits of `mi health-watch`. It works out the service alerts before its
# database check and sends them after it, so no wait in that check may be unbounded: a server
# that takes the connection and never answers, a statement that runs on (a stalling disk) or
# waits for a lock (a migration) would hold back alerts that are ready to go, for as long as it
# lasts (launchd starts no second watcher while one runs). Each fails the check instead, and the
# alerts go out with the database alert.
WATCH_CONNECT_TIMEOUT_SECONDS = 15
WATCH_STATEMENT_TIMEOUT_MS = 120_000
WATCH_LOCK_TIMEOUT_MS = 30_000


_ALERT_STAGE_HELP = (
    f"Per-stage threshold STAGE=HOURS (stages: {', '.join(STAGES)}, web_visits = hours since the "
    "stalest enabled web source was visited). Repeatable."
)


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=2)


def health_command(
    as_json: bool = typer.Option(False, "--json", help="Emit JSON instead of a table."),
    window_days: int = typer.Option(
        DEFAULT_WINDOW_DAYS, "--window-days", min=1, help="Window for per-source document yield."
    ),
    alert_max_age_hours: float | None = typer.Option(
        None,
        "--alert-max-age-hours",
        min=0,
        envvar="MI_HEALTH_ALERT_MAX_AGE_HOURS",
        help="Alert when any stage's oldest unprocessed content is older than this.",
    ),
    alert_stage: Annotated[
        list[str] | None, typer.Option("--alert-stage", help=_ALERT_STAGE_HELP)
    ] = None,
    fail_on_alert: bool = typer.Option(
        False, "--fail-on-alert", help="Exit 1 when an alert is raised."
    ),
    notify_telegram: bool = typer.Option(
        False,
        "--notify-telegram",
        help="Send raised alerts to the owner chats (not repeated within 6 hours).",
    ),
) -> None:
    """Show per-stage eligible/processed counts, oldest unprocessed content age and source status."""
    from mi.collectors.browser import check_chromium_executable
    from mi.core.guard import check_data_root
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.health.alerts import AlertThresholds, run_alerts
    from mi.health.queries import collect_health
    from mi.health.render import render_table

    per_stage: dict[str, float | None] = {}
    for item in alert_stage or []:
        name, sep, hours = item.partition("=")
        try:
            if not sep:
                raise ValueError
            per_stage[name.strip()] = float(hours) * 3600
        except ValueError as exc:
            raise _fail(f"invalid --alert-stage {item!r} (expected STAGE=HOURS)") from exc
    try:
        thresholds = AlertThresholds(
            default_seconds=None if alert_max_age_hours is None else alert_max_age_hours * 3600,
            per_stage_seconds=per_stage,
        )
    except ValueError as exc:
        raise _fail(str(exc)) from exc

    try:
        settings = get_settings()
        dsn = settings.require_pg_dsn()
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    try:
        root = check_data_root(settings)
        check_chromium_executable(root)
    except RuntimeError as exc:
        raise _fail(f"browser chromium check failed: {exc}") from exc
    engine = make_engine(dsn)
    try:
        report = collect_health(engine, window_days=window_days)
    finally:
        engine.dispose()
    from mi.health.syslog_recovery import load_recovered

    failures = service_failures(service_log_dir(root), recovered=load_recovered(root))
    alerts = run_alerts(report, thresholds, service_failures=failures)
    typer.echo(report.to_json(alerts) if as_json else render_table(report, alerts))
    if notify_telegram:
        _notify(alerts, root, settings)
    if fail_on_alert and alerts.triggered:
        raise typer.Exit(code=1)


def _notify(alerts: AlertResult, root: Path, settings: Settings) -> None:
    from mi.health.notify import notify_alerts

    try:
        notify_alerts(alerts.alerts, root, settings)
    except Exception as exc:  # the report is already printed; an undelivered alert is an error
        typer.echo(
            f"error: alerts not delivered to Telegram: {type(exc).__name__}: {exc}", err=True
        )
        raise typer.Exit(code=1) from exc


def _watch_engine(dsn: str) -> Engine:
    """The watcher's engine, every database wait bounded (``WATCH_*``): psycopg gives up on a
    connection that has not started within the connect timeout, and the server starts each
    session with the statement and lock timeouts (``options``), so they hold from its first
    statement. The rendered MI_PG_DSN has no ``options`` of its own (the backup tools refuse a
    DSN with any, :mod:`mi.ops.pgtools`)."""
    from mi.db.engine import make_engine

    return make_engine(
        dsn,
        connect_args={
            "connect_timeout": WATCH_CONNECT_TIMEOUT_SECONDS,
            "options": (
                f"-c statement_timeout={WATCH_STATEMENT_TIMEOUT_MS}"
                f" -c lock_timeout={WATCH_LOCK_TIMEOUT_MS}"
            ),
        },
    )


def watch_command() -> None:
    """Check LaunchAgent starts and collection activity, and send new alerts to Telegram.

    Run by the ``com.mi.health-watch`` agent every few minutes. Unlike ``mi health`` it needs no
    Chromium, and an unreachable database is itself an alert, while the service-log check still
    runs: the agents that cannot start are the ones that cannot report on themselves. A database
    that does not answer within the ``WATCH_*`` bounds counts as unreachable. It first
    recovers from syslog the refusals that could not reach a service log
    (:mod:`mi.health.syslog_recovery`)."""
    from mi.core.guard import check_data_root
    from mi.core.settings import get_settings
    from mi.health.alerts import (
        DB_STAGE,
        SERVICE_STAGE,
        Alert,
        AlertResult,
        AlertThresholds,
        run_alerts,
    )
    from mi.health.queries import collect_health
    from mi.health.syslog_recovery import recover_refusals

    try:
        settings = get_settings()
        root = check_data_root(settings)
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    hours = os.environ.get("MI_HEALTH_ALERT_MAX_AGE_HOURS")
    thresholds = AlertThresholds(default_seconds=float(hours) * 3600 if hours else None)
    log_dir = service_log_dir(root)
    recovery = recover_refusals(root, log_dir)
    failures = service_failures(log_dir, recovered=recovery.records)
    try:
        engine = _watch_engine(settings.require_pg_dsn())
        try:
            report = collect_health(engine)
        finally:
            engine.dispose()
        alerts = run_alerts(report, thresholds, service_failures=failures)
    except Exception as exc:
        db_alert = Alert(
            DB_STAGE, 0.0, 0.0, 0, 0,
            detail=f"health check cannot read the database ({type(exc).__name__}): {exc}"[:500],
        )  # fmt: skip
        # nothing is known about the pipeline: only the checks that need no database apply
        empty = HealthReport(generated_at=datetime.now(UTC), stages=(), sources=())
        base = run_alerts(empty, thresholds, service_failures=failures)
        alerts = AlertResult((*base.alerts, db_alert), (*base.checked, DB_STAGE))
    if recovery.error is not None:
        # Refusals that only syslog has would go unreported: say so instead.
        missed = Alert(
            SERVICE_STAGE, 0.0, 0.0, 0, 0,
            subject="system-log",
            detail=(
                f"health-watch: {recovery.error}; a refusal that never reached a service log "
                "(data volume or checkout missing, unsafe log path) is not reported"
            )[:700],
        )  # fmt: skip
        alerts = AlertResult((*alerts.alerts, missed), alerts.checked)
    degraded = os.environ.get("MI_HEALTH_WATCH_DEGRADED", "").strip()
    if degraded:
        # ops/bin/mi-service ran this watcher although a guard refused (the watcher is how the
        # other services' refusals reach the owner): say what was refused.
        alerts = AlertResult(
            (
                *alerts.alerts,
                Alert(
                    SERVICE_STAGE,
                    0.0,
                    0.0,
                    0,
                    0,
                    subject="health-watch",
                    detail=(
                        "service health-watch: started in a degraded mode (alerting only, with "
                        f"directories of its own) because a start guard refused: {degraded}"
                    )[:700],
                ),
            ),
            alerts.checked,
        )
    typer.echo(f"{len(alerts.alerts)} alert(s)")
    for alert in alerts.alerts:
        typer.echo(f"  {alert.message}")
    _notify(alerts, root, settings)
