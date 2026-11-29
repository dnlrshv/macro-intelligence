"""Human-readable health tables."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from mi.collectors.web_backlog import WebCollection
from mi.health.alerts import AlertResult
from mi.health.model import HealthReport


def format_age(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = int(seconds)
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    if days:
        return f"{days}d {hours:02d}h"
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m"


def _when(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%d %H:%M") if value is not None else "never"


def _table(headers: list[str], rows: list[list[str]], right: set[int]) -> list[str]:
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)
    ]

    def line(cells: list[str]) -> str:
        return "  ".join(
            c.rjust(widths[i]) if i in right else c.ljust(widths[i]) for i, c in enumerate(cells)
        ).rstrip()

    return [line(headers), line(["-" * w for w in widths]), *(line(r) for r in rows)]


def _render_web(web: WebCollection) -> list[str]:
    out = [
        "",
        "Web collection",
        f"jobs queued {web.queued_jobs}  leased {web.leased_jobs}  duplicates {web.duplicate_jobs}"
        f"  oldest queued "
        + (
            format_age((web.generated_at - web.oldest_queued_at).total_seconds())
            if web.oldest_queued_at
            else "-"
        ),
        f"enabled sources {web.enabled_sources}  never visited {web.never_visited}",
    ]
    oldest = web.oldest_unvisited
    if oldest is not None:
        out.append(
            f"stalest source {oldest.slug}: "
            + ("never visited, " if oldest.last_attempt_at is None else "last visited ")
            + f"{format_age(oldest.age_seconds)} ago"
        )
        rows = [
            [
                v.slug,
                str(v.tier) + ("*" if v.my_pick else ""),
                _when(v.last_attempt_at),
                v.last_status or "-",
                "-" if v.pending_urls is None else str(v.pending_urls),
            ]
            for v in web.visits[:10]
        ]
        out += _table(["stalest sources", "tier", "last visit", "status", "cursor"], rows, {1, 4})
    return out


def _usd(value: Any, places: int) -> str:
    return f"{float(value):.{places}f}" if value is not None else "-"


def _llm_spend_lines(spend: dict[str, Any]) -> list[str]:
    if spend.get("error"):
        return ["LLM spend", f"(unavailable: {spend['error']})"]
    out = [f"LLM spend {spend['month']} (prices {spend['price_version']})"]
    rows = [
        [
            a["account"],
            f"{float(a['budget_usd']):.2f}",
            f"{float(a['spent_usd']):.4f}",
            f"{float(a['reserved_usd']):.4f}",
            f"{float(a['remaining_usd']):.4f}",
            "BLOCKED" if a["blocked"] else ("disabled" if float(a["budget_usd"]) <= 0 else "ok"),
        ]
        for a in spend.get("accounts", [])
    ]
    out += _table(
        ["account", "budget", "spent", "reserved", "remaining", "status"], rows, {1, 2, 3, 4}
    )
    seats = spend.get("seats", [])
    if seats:
        out += [""]
        out += _table(
            ["seat", f"week {spend['week']}", "weekly cap", "remaining", "month"],
            [
                [
                    s["seat"],
                    f"{float(s['week_usd']):.4f}",
                    _usd(s.get("weekly_usd_cap"), 2),
                    _usd(s.get("weekly_usd_remaining"), 4),
                    f"{float(s['month_usd']):.4f}",
                ]
                for s in seats
            ],
            {1, 2, 3, 4},
        )
    return out


def render_table(report: HealthReport, alerts: AlertResult | None = None) -> str:
    out = [f"Pipeline health at {_when(report.generated_at)} UTC", ""]
    if report.window is not None:
        w = report.window
        out += [
            f"Work window {w['start']}–{w['end']} {w['timezone']}; inside={w['inside']}; next={w['next_start']}",
            "Deferred to next window: "
            + ", ".join(f"{stage}={count}" for stage, count in w["deferred"].items()),
            "",
        ]
    stage_rows = [
        [
            s.stage,
            str(s.eligible),
            str(s.processed),
            f"{s.processed_ratio:.1%}" if s.processed_ratio is not None else "-",
            format_age(s.oldest_unprocessed_age_seconds),
        ]
        for s in report.stages
    ]
    out += _table(
        ["stage", "eligible", "processed", "done", "oldest unprocessed"], stage_rows, {1, 2, 3}
    )
    if report.backfill is not None:
        progress = report.backfill
        finish = progress["projected_finish_at"] or "not yet estimable"
        out += [
            "",
            "Backfill",
            f"ranges {progress['ranges_done']}/{progress['ranges_total']}  "
            f"documents {progress['documents_new']} new  projected finish {finish}",
        ]
        for source in progress.get("sources", []):
            finish = source["projected_finish_at"] or "not yet estimable"
            out.append(
                f"  {source['source']}: ranges {source['ranges_done']}/{source['ranges_total']}  "
                f"projected finish {finish}"
            )
    if report.web is not None:
        out += _render_web(report.web)
    if report.collection is not None:
        c = report.collection
        out += [
            "",
            "Collection activity",
            f"last collect job finished {_when(c.last_finished_at)}; last night window "
            f"{_when(c.window_start)}-{_when(c.window_end)} UTC"
            + ("  IDLE: nothing finished since it opened" if c.idle else ""),
        ]
    if report.llm_spend is not None:
        out += ["", *_llm_spend_lines(report.llm_spend)]
    out += ["", "Sources"]
    if report.sources:
        window = report.sources[0].window_days
        source_rows = [
            [
                s.slug + ("" if s.enabled else " (disabled)"),
                _when(s.last_success_at),
                "-" if s.last_success_documents is None else str(s.last_success_documents),
                str(s.documents_window),
                str(s.documents_total),
            ]
            for s in report.sources
        ]
        out += _table(
            ["source", "last success", "last yield", f"docs {window}d", "docs total"],
            source_rows,
            {2, 3, 4},
        )
    else:
        out.append("(no sources)")
    if alerts is not None and alerts.alerts:
        out += ["", "ALERTS", *(f"  {a.message}" for a in alerts.alerts)]
    return "\n".join(out)
