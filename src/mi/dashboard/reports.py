"""Presentation of existing grading/eval artifacts; never runs an evaluation."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from mi.collectors.probe import SessionProbeResult
from mi.collectors.sessions import AUTH_COOKIES
from mi.grading.schema import GradingPlan

GRADING_PATH = "grading/report.json"
QUALITY_PATH = "eval/annotation-bakeoff.md"
SESSION_PATH = "health/session-probes.json"


def json_object(raw: str | None) -> dict:
    def invalid_constant(value):
        raise ValueError(f"non-finite JSON number: {value}")

    value = json.loads(raw or "null", parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    json.dumps(value, allow_nan=False)  # also reject overflow such as 1e999
    return value


def predictive_report(raw: str | None) -> dict:
    report = json_object(raw)
    # Validate the existing protocol rather than inventing dashboard evaluation rules.
    GradingPlan.model_validate(report["protocol"])
    if (
        report["holdout"] != "sealed"
        or not isinstance(report["metrics"], list)
        or not isinstance(report["daily_ic"], list)
        or not isinstance(report["splits"], list)
        or not report["holdout_start"]
        or not report["multiple_comparison"]
        or not isinstance(report["family_size"], int)
        or any(
            m.get("stratum") not in {"prospective", "retrospective"}
            for m in report["metrics"] + report["daily_ic"]
        )
    ):
        raise ValueError("invalid grading report")
    return report


def model_sections(predictive: dict | None, quality: str | None) -> list[dict]:
    sections = [
        {
            "title": "Annotation quality",
            "text": quality or "",
            "note": "Stored mi eval annotation bake-off: field agreement and gold accuracy. "
            "Wilson intervals apply only to binary accuracy."
            if quality is not None
            else "Annotation quality unavailable. Publish the annotation bake-off report.",
        }
    ]
    if predictive is None:
        sections.append(
            {
                "title": "Predictive value",
                "note": "Predictive value unavailable. Publish a Q4b JSON report.",
            }
        )
        return sections
    for track in ("prospective", "retrospective"):
        sections.append(
            {
                "title": f"Predictive value — {track}",
                "note": "Cross section: mean daily rank IC against excess reaction. Context: "
                "pooled Pearson against raw reaction, per calendar/asset. Null means "
                "insufficient support. Coverage is independent-story annotation coverage; "
                "outcome missingness is separate. Retrospective results risk model memorisation.",
                "rows": [m for m in predictive["metrics"] if m["stratum"] == track],
            }
        )
    sections += [
        {
            "title": "Protocol and grading hygiene",
            "note": "Predeclared cohorts; story collapse; purged walk-forward splits and "
            "h-session embargo. Final quarter sealed. ESS and simultaneous block-bootstrap "
            "intervals, with declared multiple-comparison control. No auto-actions.",
            "rows": [
                {k: v for k, v in predictive.items() if k not in {"metrics", "daily_ic", "splits"}}
            ],
        },
        {"title": "Split ledger", "rows": predictive["splits"]},
        {"title": "Daily rank IC", "rows": predictive["daily_ic"]},
    ]
    return sections


def session_rows(raw: str | None, now: datetime) -> tuple[list[dict], str]:
    report = json_object(raw)
    checked_at = datetime.fromisoformat(report["checked_at"])
    if checked_at.utcoffset() is None or not isinstance(report["results"], list):
        raise ValueError("invalid probe report")
    age = (now - checked_at).total_seconds()
    stale = age < 0 or age > timedelta(days=1).total_seconds()
    results = {}
    for record in report["results"]:
        result = SessionProbeResult(**record)
        if (
            result.source not in AUTH_COOKIES
            or result.source in results
            or type(result.ok) is not bool
            or type(result.alert_required) is not bool
        ):
            raise ValueError("invalid probe result")
        results[result.source] = result
    rows = []
    for source in AUTH_COOKIES:
        result = results.get(source)
        rows.append(
            {
                **(result.to_dict() if result else {"source": source, "ok": None}),
                "status": ("expiring" if result.alert_required else "ok")
                if result and result.ok
                else "failed"
                if result
                else "not_probed",
                "checked_at": checked_at.astimezone(UTC).isoformat() if result else None,
                "probe_stale": stale if result else True,
            }
        )
    return (
        rows,
        f"Last probe {checked_at.isoformat()} ({'stale' if stale else 'fresh'}). Saved metadata only; no live probe.",
    )
