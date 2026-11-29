"""Markdown and JSON serialization for briefs."""

from __future__ import annotations

from typing import Any

from mi.briefs.engine import BriefResult, result_json


def render_markdown(result: BriefResult) -> str:
    lines = [f"# {result.topic}", ""]
    if result.delta:
        lines.extend(["_Changes since the previous brief._", ""])
    if result.claims:
        lines.append("## Brief")
        lines.extend(
            f"- {claim.text} " + " ".join(f"[{citation}]" for citation in claim.citations)
            for claim in result.claims
        )
    else:
        lines.extend(["## Brief", "No new cited claims."])
    if result.forecasts:
        lines.extend(
            [
                "",
                "## Forecasts",
                "",
                "| Forecaster | Institution | Forecast | Track record | Evidence |",
                "|---|---|---|---|---|",
            ]
        )
        for forecast in result.forecasts:
            record = forecast.get("track_record")
            track = "—"
            if record:
                score = record.get("score", "—")
                count = record.get("sample_size", "—")
                track = f"{score} ({count} forecasts)"
            refs = ", ".join(f"[{value}]" for value in forecast.get("citations", []))
            cells = [
                forecast.get("forecaster") or "—",
                forecast.get("institution") or "—",
                forecast.get("call", "—"),
                track,
                refs,
            ]
            lines.append(
                "| "
                + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in cells)
                + " |"
            )
    if result.insights:
        lines.extend(["", "## Forecast insights"])
        lines.extend(f"- {line}" for line in result.insights)
    return "\n".join(lines).strip() + "\n"


def render_json(result: BriefResult) -> dict[str, Any]:
    return result_json(result)
