"""Parsers for finite dated forecasts in official release HTML tables.

The source-specific selectors exclude comparison vintages, revisions, ranges and
undated longer-run entries. Unsupported table structures raise rather than return
an apparently successful empty result. See the recorded fixture provenance.
"""

from __future__ import annotations

import re
from io import BytesIO
from typing import Any

from bs4 import BeautifulSoup
from pypdf import PdfReader


def snb_pdf_records(content: bytes, publication_date: Any) -> list[dict[str, Any]]:
    """Read dated annual projections from the SNB English policy release PDF."""
    if not publication_date:
        raise ValueError("snb_conditional_inflation: missing publication_date for official release")
    text = " ".join((page.extract_text() or "") for page in PdfReader(BytesIO(content)).pages)
    text = re.sub(r"\s+", " ", text)
    match = re.search(r"puts average annual inflation at (.*?)(?:\s*\(cf\.|\.\s+[A-Z])", text)
    if not match:
        raise ValueError("snb_conditional_inflation: unsupported annual forecast paragraph")
    pairs = re.findall(r"(-?\d+(?:\.\d+)?)% for (\d{4})", match[1])
    if not pairs:
        raise ValueError("snb_conditional_inflation: no dated annual forecasts")
    return [
        {
            "publication_date": publication_date,
            "country": "CH",
            "target": "CPI",
            "period": year,
            "value": value,
            "unit": "percent year over year",
            "source_series": "conditional inflation forecast",
        }
        for value, year in pairs
    ]


def html_records(provider: str, content: str, publication_date: Any) -> list[dict[str, Any]]:
    if not publication_date:
        raise ValueError(f"{provider}: missing publication_date for official release")
    soup = BeautifulSoup(content, "html.parser")
    table = soup.find("table")
    if table is None or table.thead is None or table.tbody is None:
        raise ValueError(f"{provider}: unsupported official forecast table")
    header_rows = table.thead.find_all("tr")
    if len(header_rows) != 2:
        raise ValueError(f"{provider}: expected two forecast header rows")
    group = header_rows[0].find_all("th")
    expected = {
        "fomc_sep": "Median",
        "ecb_staff": str(publication_date.year),
        "ecb_spf": "Survey horizon",
    }[provider]
    if len(group) < 2 or expected not in group[1].get_text(" ", strip=True):
        raise ValueError(f"{provider}: unsupported forecast column group")
    width = int(group[1].get("colspan", 1))
    years = [cell.get_text(" ", strip=True) for cell in header_rows[1].find_all("th")][:width]
    if len(years) != width or not any(re.fullmatch(r"\d{4}", year) for year in years):
        raise ValueError(f"{provider}: missing dated forecast columns")
    result: list[dict[str, Any]] = []
    metric = None
    for tr in table.tbody.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells or (len(cells) == 1 and cells[0].has_attr("colspan")):
            continue
        label = cells[0].get_text(" ", strip=True)
        values = [cell.get_text(" ", strip=True) for cell in cells[1:]]
        if provider == "ecb_spf":
            if not any(values):
                metric = label
                continue
            if not re.fullmatch(r"SPF Q[1-4] \d{4}|Q[1-4] \d{4} SPF", label):
                continue  # Revisions and comparisons are not this survey's forecasts.
            if metric is None:
                raise ValueError("ecb_spf: forecast row without a metric header")
            label = metric
        elif provider == "fomc_sep" and "projection" in label.casefold():
            continue  # Prior meeting's projections, printed for comparison.
        if len(values) < width:
            raise ValueError(f"{provider}: truncated forecast row {label!r}")
        target = {"HICP": "CPI inflation", "HICP inflation": "CPI inflation"}.get(label, label)
        if "unemployment" in label.casefold() or label == "Federal funds rate":
            target = "unemployment rate" if "unemployment" in label.casefold() else label
            unit = "percent"
        else:
            unit = "percent year over year"
        for year, value in zip(years, values[:width], strict=True):
            if not re.fullmatch(r"\d{4}", year):
                continue  # Undated longer-run horizons cannot become a dated forecast.
            if int(year) < publication_date.year:
                continue  # Historical annual observations printed next to the projections.
            if value in {"", "-", "–"}:
                continue
            period = year
            if provider == "fomc_sep" and label != "Federal funds rate":
                # SEP unemployment is a Q4 average; growth/inflation are Q4/Q4.
                period = f"{year}Q4"
                if target != "unemployment rate":
                    unit = "percent fourth quarter over fourth quarter"
            result.append(
                {
                    "publication_date": publication_date,
                    "country": "US" if provider == "fomc_sep" else "EA",
                    "target": target,
                    "period": period,
                    "value": value,
                    "unit": unit,
                    "source_series": label,
                }
            )
    if not result:
        raise ValueError(f"{provider}: no dated forecasts in official table")
    return result
