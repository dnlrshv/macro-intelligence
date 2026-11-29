"""Panel-aware paid-API spend payload shared by ``mi annotate budget`` and ``mi health``."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mi.annotation.panel import PanelConfig
    from mi.llm.spend import SpendSummary


def budget_payload(summary: SpendSummary, panel: PanelConfig | None) -> dict[str, Any]:
    """``SpendSummary.as_dict()`` plus every configured API seat with its caps."""
    payload = summary.as_dict()
    seats = {row["seat"]: row for row in payload["seats"]}
    for cfg in panel.seats.values() if panel is not None else ():
        if cfg.is_api and cfg.name not in seats:
            seats[cfg.name] = {
                "seat": cfg.name,
                "week": summary.week,
                "week_usd": "0",
                "month_usd": "0",
            }
    for name, row in seats.items():
        known = panel.seats.get(name) if panel is not None else None
        row["mode"] = known.mode if known is not None else None
        row["provider"] = known.provider if known is not None else None
        row["model"] = known.model if known is not None else None
        cap = known.weekly_usd_cap if known is not None else None
        row["weekly_usd_cap"] = str(cap) if cap is not None else None
        # Remaining this ISO week under the seat's cap (spend settled + still reserved).
        row["weekly_usd_remaining"] = (
            str(max(Decimal(0), Decimal(str(cap)) - Decimal(str(row["week_usd"]))))
            if cap is not None
            else None
        )
    payload["seats"] = [seats[name] for name in sorted(seats)]
    return payload


def render_budget(payload: dict[str, Any]) -> str:
    lines = [
        f"LLM spend {payload['month']} (week {payload['week']}, prices {payload['price_version']})",
        "",
        "account      budget    settled   reserved      spent  remaining  status",
    ]
    for a in payload["accounts"]:
        status = (
            f"BLOCKED: {a['block_reason']}"
            if a["blocked"]
            else ("disabled" if float(a["budget_usd"]) <= 0 else "ok")
        )
        lines.append(
            f"{a['account']:<10} {float(a['budget_usd']):>8.2f} {float(a['settled_usd']):>10.4f} "
            f"{float(a['reserved_usd']):>10.4f} {float(a['spent_usd']):>10.4f} "
            f"{float(a['remaining_usd']):>10.4f}  {status}"
        )
    lines += [
        "",
        "seat                         mode   week usd   weekly cap    remaining   month usd",
    ]
    if not payload["seats"]:
        lines.append("(no paid seats)")
    for row in payload["seats"]:
        cap = row.get("weekly_usd_cap")
        left = row.get("weekly_usd_remaining")
        cap_text = f"{float(cap):.2f}" if cap is not None else "-"
        left_text = f"{float(left):.4f}" if left is not None else "-"
        lines.append(
            f"{row['seat']:<28} {row.get('mode') or '-':<6} {float(row['week_usd']):>9.4f} "
            f"{cap_text:>12} {left_text:>12} {float(row['month_usd']):>11.4f}"
        )
    return "\n".join(lines)
