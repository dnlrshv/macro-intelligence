"""Backlog-age alerts. Pure evaluation plus an optional caller-supplied hook; nothing is sent
anywhere by default.

A stage alerts when its oldest unprocessed content age is **strictly greater** than its
threshold (equal to the threshold does not alert). A stage with no backlog (age ``None``) never
alerts. A stage with no threshold is not checked.

``web_visits`` is a pseudo-stage for the web collector: it alerts when the stalest enabled web
source (never attempted counts from its creation) was last visited longer ago than the
threshold, so a queue that stops draining is noticed.

Two more checks have no threshold knob and run whenever their input is supplied (Q10c). They
are not listed in ``checked`` (that lists the thresholded stages), only in ``alerts``:

* ``collect_idle`` alerts when no collect job finished since the last night window opened while
  enabled sources of a switched-on collector kind existed before it did: a night of collection
  went missing, also when scheduling never created the first job.
* ``service_start`` alerts for each LaunchAgent whose starts keep failing (see
  :mod:`mi.health.services`), with the reason from its service log.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from mi.health.model import HealthReport
from mi.health.queries import STAGES
from mi.health.services import REPEAT_SECONDS, ServiceFailure

WEB_STAGE = "web_visits"
COLLECT_IDLE_STAGE = "collect_idle"
SERVICE_STAGE = "service_start"
DB_STAGE = "health_db"
ALERT_STAGES = (*STAGES, WEB_STAGE)


@dataclass(frozen=True)
class AlertThresholds:
    """Max tolerated backlog age in seconds: ``default_seconds`` for every stage, overridden
    per stage by ``per_stage_seconds``. ``None`` disables a check; any other value must be
    finite and >= 0."""

    default_seconds: float | None = None
    per_stage_seconds: Mapping[str, float | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.per_stage_seconds) - set(ALERT_STAGES)
        if unknown:
            raise ValueError(f"unknown stage(s): {', '.join(sorted(unknown))}")
        for value in (self.default_seconds, *self.per_stage_seconds.values()):
            # NaN compares false against every age and inf can never be exceeded: either would
            # silently disable the check while still reporting the stage as checked.
            if value is not None and not (math.isfinite(value) and value >= 0):
                raise ValueError("alert thresholds must be finite and >= 0")

    def for_stage(self, stage: str) -> float | None:
        if stage in self.per_stage_seconds:
            return self.per_stage_seconds[stage]
        return self.default_seconds


# Free-form text in an alert (a refusal reason, an exception) goes to Telegram: a password in a
# URL or DSN, or a bot token, is masked first.
_SECRETS = (
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^\s:/@]*):[^\s/]*@"), r"\1:***@"),
    (re.compile(r"(?i)\b(password\s*=\s*)(?:'[^']*'|\S+)"), r"\1***"),
    (re.compile(r"(?<!\d)\d{5,}:[A-Za-z0-9_-]{30,}"), "***"),  # a Telegram bot token
)


def redact(text: str) -> str:
    """``text`` with credentials masked (see ``_SECRETS``)."""
    for pattern, replacement in _SECRETS:
        text = pattern.sub(replacement, text)
    return text


@dataclass(frozen=True)
class Alert:
    stage: str
    age_seconds: float
    threshold_seconds: float
    eligible: int
    processed: int
    subject: str | None = None  # e.g. the stalest web source
    detail: str | None = None  # the full message of checks that are not about a backlog age

    @property
    def message(self) -> str:
        if self.detail is not None:
            return redact(self.detail)
        if self.stage == WEB_STAGE:
            return (
                f"web collection: {self.subject or 'a source'} was last visited"
                f" {self.age_seconds / 3600:.1f}h ago, threshold {self.threshold_seconds / 3600:.1f}h"
                f" ({self.processed}/{self.eligible} enabled web sources visited in time)"
            )
        return (
            f"stage {self.stage}: oldest unprocessed content is {self.age_seconds / 3600:.1f}h old,"
            f" threshold {self.threshold_seconds / 3600:.1f}h"
            f" ({self.processed}/{self.eligible} processed)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "age_seconds": self.age_seconds,
            "threshold_seconds": self.threshold_seconds,
            "eligible": self.eligible,
            "processed": self.processed,
            "subject": self.subject,
            "message": self.message,
        }


@dataclass(frozen=True)
class AlertResult:
    alerts: tuple[Alert, ...]
    checked: tuple[str, ...]  # stages that had a threshold

    @property
    def triggered(self) -> bool:
        return bool(self.alerts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "triggered": self.triggered,
            "checked": list(self.checked),
            "alerts": [a.to_dict() for a in self.alerts],
        }


AlertHook = Callable[[Alert], None]


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%MZ")


def _collect_idle_alert(report: HealthReport) -> Alert | None:
    activity = report.collection
    if activity is None or not activity.idle:
        return None
    since = (report.generated_at - activity.window_start).total_seconds()
    last = (
        "no collect job has ever finished"
        if activity.last_finished_at is None
        else f"the last one finished {_stamp(activity.last_finished_at)}"
    )
    return Alert(
        COLLECT_IDLE_STAGE,
        age_seconds=(
            (report.generated_at - activity.last_finished_at).total_seconds()
            if activity.last_finished_at is not None
            else since
        ),
        threshold_seconds=since,
        eligible=0,
        processed=0,
        detail=(
            f"collection: no collect job finished since the night window of "
            f"{_stamp(activity.window_start)}-{_stamp(activity.window_end)} opened; {last}"
            f" ({activity.sources_expected} enabled source(s) expected a visit)"
        ),
    )


def _service_alert(failure: ServiceFailure, now: datetime) -> Alert:
    return Alert(
        SERVICE_STAGE,
        age_seconds=failure.age_seconds(now),
        threshold_seconds=REPEAT_SECONDS,
        eligible=failure.failures,
        processed=0,
        subject=failure.service,
        detail=(
            f"service {failure.service}: {failure.failures} consecutive failed start(s) since "
            f"{_stamp(failure.first_at)}; last reason: {failure.reason}"
            + (
                f" (a start at {_stamp(failure.running_since)} has not ended yet)"
                if failure.running_since is not None
                else ""
            )
        ),
    )


def evaluate_alerts(
    report: HealthReport,
    thresholds: AlertThresholds,
    service_failures: Sequence[ServiceFailure] | None = None,
) -> AlertResult:
    """``service_failures`` are the repeatedly failing LaunchAgents (``None``: the service logs
    were not read, so that check does not run)."""
    alerts: list[Alert] = []
    checked: list[str] = []
    for stage in report.stages:
        limit = thresholds.for_stage(stage.stage)
        if limit is None:
            continue
        checked.append(stage.stage)
        age = stage.oldest_unprocessed_age_seconds
        if age is not None and age > limit:
            alerts.append(
                Alert(stage.stage, age, limit, eligible=stage.eligible, processed=stage.processed)
            )
    limit = thresholds.for_stage(WEB_STAGE)
    if limit is not None and report.web is not None:
        checked.append(WEB_STAGE)
        oldest = report.web.oldest_unvisited
        if oldest is not None and oldest.age_seconds > limit:
            visits = report.web.visits
            alerts.append(
                Alert(
                    WEB_STAGE,
                    oldest.age_seconds,
                    limit,
                    eligible=len(visits),
                    processed=sum(v.age_seconds <= limit for v in visits),
                    subject=oldest.slug,
                )
            )
    if report.collection is not None:
        idle = _collect_idle_alert(report)
        if idle is not None:
            alerts.append(idle)
    if service_failures is not None:
        alerts.extend(_service_alert(f, report.generated_at) for f in service_failures)
    return AlertResult(tuple(alerts), tuple(checked))


def run_alerts(
    report: HealthReport,
    thresholds: AlertThresholds,
    hook: AlertHook | None = None,
    service_failures: Sequence[ServiceFailure] | None = None,
) -> AlertResult:
    """Evaluate and call ``hook`` once per alert (in stage order). Without a hook this is
    side-effect free."""
    result = evaluate_alerts(report, thresholds, service_failures)
    if hook is not None:
        for alert in result.alerts:
            hook(alert)
    return result
