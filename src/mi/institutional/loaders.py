"""Offline parsers and source adapters for official forecast vintage tables.

All parsers normalize to ``publication_date,country,target,period,value``. Provider
adapters handle the specific official layouts documented with the fixtures. Fetching is deliberately
separate from parsing so fixture tests never need network access.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from io import BytesIO, StringIO
from posixpath import normpath
from typing import IO, Any
from xml.etree import ElementTree
from zipfile import ZipFile

from mi.institutional.official import html_records, snb_pdf_records
from mi.institutional.targets import map_target


@dataclass(frozen=True, slots=True)
class ForecastRow:
    provider: str
    institution_slug: str
    publication_date: datetime
    target_id: str | None
    unresolved_target_text: str | None
    country: str | None
    period: str
    horizon_end: datetime
    value: float
    unit: str | None = None
    source_series: str | None = None
    condition_text: str | None = None


@dataclass(frozen=True, slots=True)
class Provider:
    name: str
    institution_slug: str
    format: str = "csv"
    condition_text: str | None = None


PROVIDERS: dict[str, Provider] = {
    "imf_weo": Provider("imf_weo", "imf"),
    "oecd_eo": Provider("oecd_eo", "oecd"),
    "fomc_sep": Provider("fomc_sep", "federal-reserve", "json"),
    "ecb_staff": Provider("ecb_staff", "ecb", "json"),
    "snb_conditional_inflation": Provider(
        "snb_conditional_inflation",
        "snb",
        condition_text="Conditional inflation forecast published by the Swiss National Bank",
    ),
    "philly_spf": Provider("philly_spf", "philadelphia-fed"),
    "ecb_spf": Provider("ecb_spf", "ecb"),
}

_ALIASES = {
    "publication_date": ("publication_date", "published_at", "vintage_date", "release_date"),
    "country": ("country", "country_name", "economy", "geo"),
    "target": ("target", "indicator", "series", "variable", "measure"),
    "period": ("period", "forecast_period", "reference_period", "year", "horizon"),
    "value": ("value", "forecast", "median", "level", "estimate"),
    "unit": ("unit", "units"),
}


def _canonical_record(record: dict[str, Any], provider: Provider, line: int) -> ForecastRow:
    normalized = {str(key).strip().casefold(): value for key, value in record.items()}
    fields = {
        field: next((normalized[key] for key in aliases if key in normalized), None)
        for field, aliases in _ALIASES.items()
    }
    missing = [
        key for key in ("publication_date", "target", "period", "value") if fields[key] is None
    ]
    if missing:
        raise ValueError(f"{provider.name} row {line}: missing {', '.join(missing)}")
    try:
        published = _datetime(fields["publication_date"])
        horizon = period_end(str(fields["period"]))
        value = float(fields["value"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{provider.name} row {line}: {exc}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{provider.name} row {line}: forecast value must be finite")
    target_text = str(fields["target"]).strip()
    country = str(fields["country"]).strip() if fields["country"] not in (None, "") else None
    period = str(fields["period"]).strip()
    target_id = map_target(
        target=target_text,
        country=country,
        period=period,
        unit=str(fields["unit"]).strip() if fields["unit"] else None,
    )
    return ForecastRow(
        provider=provider.name,
        institution_slug=provider.institution_slug,
        publication_date=published,
        target_id=target_id,
        unresolved_target_text=None if target_id else target_text,
        country=country,
        period=period,
        horizon_end=horizon,
        value=value,
        unit=str(fields["unit"]).strip() if fields["unit"] else None,
        source_series=str(normalized.get("source_series") or target_text),
        condition_text=provider.condition_text,
    )


def _datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, date):
        result = datetime.combine(value, time.max)
    else:
        raw = str(value).strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            result = datetime.combine(date.fromisoformat(raw), time.max)
        else:
            try:
                result = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError:
                result = datetime.combine(date.fromisoformat(raw), time.max)
    if result.tzinfo is None:
        result = result.replace(tzinfo=UTC)
    return result.astimezone(UTC)


def period_end(period: str) -> datetime:
    """Return the end instant of an annual, quarterly, or monthly forecast period."""
    value = period.strip().upper()
    if match := re.fullmatch(r"(\d{4})", value):
        return datetime(int(match[1]), 12, 31, 23, 59, 59, tzinfo=UTC)
    if match := re.fullmatch(r"(\d{4})-?Q([1-4])", value):
        year, quarter = int(match[1]), int(match[2])
        month = quarter * 3
        end_month = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=UTC)
        return end_month - timedelta(seconds=1)
    if match := re.fullmatch(r"(\d{4})-?(?:M)?(\d{2})", value):
        year, month = int(match[1]), int(match[2])
        if not 1 <= month <= 12:
            raise ValueError(f"invalid forecast period {period!r}")
        if month == 12:
            return datetime(year, 12, 31, 23, 59, 59, tzinfo=UTC)
        return datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=UTC) - timedelta(seconds=1)
    raise ValueError(
        f"unsupported forecast period {period!r}; expected YYYY, YYYYQn, or YYYY-MM/YYYYMmm"
    )


def _records_csv(source: str | bytes | IO[str]) -> list[dict[str, Any]]:
    if hasattr(source, "read"):
        stream = source
    else:
        stream = StringIO(source.decode("utf-8-sig") if isinstance(source, bytes) else source)
    return list(csv.DictReader(stream))


def _records_tsv(source: str | bytes | IO[str]) -> list[dict[str, Any]]:
    raw = source.read() if hasattr(source, "read") else source
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    return list(csv.DictReader(StringIO(text), delimiter="\t"))


def _records_xlsx(source: bytes | IO[bytes]) -> list[dict[str, Any]]:
    """Read every worksheet in an SPF .xlsx, including growth workbooks."""
    raw = source.read() if hasattr(source, "read") else source
    with ZipFile(BytesIO(raw)) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(node.itertext()) for node in root]
        workbook_ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        sheets = ["xl/worksheets/sheet1.xml"]
        if "xl/workbook.xml" in archive.namelist():
            workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
            relationships = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            paths = {
                rel.attrib["Id"]: normpath("xl/" + rel.attrib["Target"])
                if not rel.attrib["Target"].startswith("/")
                else rel.attrib["Target"].lstrip("/")
                for rel in relationships
            }
            sheets = [
                paths[
                    node.attrib[
                        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
                    ]
                ]
                for node in workbook.findall("x:sheets/x:sheet", workbook_ns)
            ]
        records: list[dict[str, Any]] = []
        for path in sheets:
            sheet = ElementTree.fromstring(archive.read(path))
            matrix: list[list[str]] = []
            for row in sheet.findall(".//x:sheetData/x:row", workbook_ns):
                values: list[str] = []
                for cell in row.findall("x:c", workbook_ns):
                    ref = cell.attrib.get("r", "A1")
                    letters = re.match(r"[A-Z]+", ref)
                    column = 0
                    for letter in letters.group(0) if letters else "A":
                        column = column * 26 + ord(letter) - 64
                    while len(values) < column:
                        values.append("")
                    value_node = cell.find("x:v", workbook_ns)
                    value = (value_node.text or "") if value_node is not None else ""
                    if cell.attrib.get("t") == "s" and value:
                        value = shared[int(value)]
                    elif cell.attrib.get("t") == "inlineStr":
                        inline = cell.find("x:is", workbook_ns)
                        value = "".join(inline.itertext()) if inline is not None else ""
                    values[column - 1] = value
                matrix.append(values)
            if not matrix:
                continue
            headers = [value.strip() for value in matrix[0]]
            records.extend(dict(zip(headers, row, strict=False)) for row in matrix[1:] if any(row))
    return records


def _integer(value: Any, field: str) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"SPF {field} must be an integer, got {value!r}") from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"SPF {field} must be an integer, got {value!r}")
    return int(numeric)


def _spf_records(records: list[dict[str, Any]], release: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    undated_surveys = False
    selected_survey = False
    # SPF documentation sections 2/3: suffix 2 is the survey quarter, 3..6
    # are +1..+4 quarters. Suffix 1 is the preceding quarter's level.
    # A..D are annual horizons for the survey year through year +3.
    for record in records:
        normalized = {str(key).strip().casefold(): value for key, value in record.items()}
        year = normalized.get("year") or normalized.get("forecast year")
        if year is None:
            result.append(record)
            continue
        year = _integer(year, "year")
        quarter = _integer(normalized.get("quarter"), "quarter")
        if not 1 <= quarter <= 4:
            raise ValueError(f"SPF quarter must be 1..4, got {quarter}")
        vintage = (
            normalized.get("publication_date")
            or normalized.get("publication date")
            or normalized.get("date")
        )
        if not vintage:
            if not release:
                raise ValueError("philly_spf: missing publication_date for survey vintage")
            # One supplied release can date only its own survey, never every row
            # of the historical workbook. Row-specific dates support bulk history.
            undated_surveys = True
            released = _datetime(release)
            if (year, quarter) != (released.year, (released.month - 1) // 3 + 1):
                continue
            selected_survey = True
            vintage = release
        published = _datetime(vintage)
        if published < datetime(year, quarter * 3 - 2, 1, tzinfo=UTC):
            raise ValueError("philly_spf: publication_date precedes survey quarter")
        for name, value in record.items():
            label = str(name).strip()
            if label.casefold() in {
                "year",
                "forecast year",
                "quarter",
                "date",
                "publication date",
                "publication_date",
                "unit",
                "units",
            }:
                continue
            # Blank cells and Excel #N/A are the source's unavailable observations.
            if value is None or str(value).strip() in {"", "#N/A", "NA"}:
                continue
            match = re.fullmatch(r"(D?[A-Z]+)([1-6A-D])", label.upper())
            if not match:
                raise ValueError(f"philly_spf: unsupported horizon column {label!r}")
            series, suffix = match.groups()
            if suffix.isdigit():
                index = year * 4 + quarter - 1 + int(suffix) - 2
                period = f"{index // 4}Q{index % 4 + 1}"
            else:
                period = str(year + ord(suffix) - ord("A"))
            target = label
            default_unit = (
                "percent quarter over quarter annualized" if series.startswith("D") else None
            )
            if series == "DRGDP":
                # SPF RGDP is real GNP before the 1992Q1 survey, including
                # horizons into 1992. No canonical GNP target exists.
                target = "GNP growth" if year < 1992 else "GDP growth"
            elif series == "RGDP":
                target = "Real GNP" if year < 1992 else "Real GDP"
                default_unit = "billions of chained dollars"
            elif series in {"CPI", "PCE"}:
                target = f"{series} inflation"
                default_unit = (
                    "percent quarter over quarter annualized"
                    if suffix.isdigit()
                    else "percent fourth quarter over fourth quarter"
                )
                if not suffix.isdigit():
                    # Annual SPF inflation is Q4/Q4, not annual-average YoY.
                    # There is no registry target for this reference window.
                    target += " Q4/Q4"
                    period += "Q4"
            elif series == "UNEMP":
                target, default_unit = "unemployment rate", "percent"
            if period_end(period) < published:
                # Suffix 1 is historical. Delayed releases can also contain
                # other completed periods; none are scorable forecasts.
                continue
            result.append(
                {
                    "publication_date": vintage,
                    "country": "US",
                    "target": target,
                    "period": period,
                    "value": value,
                    "unit": normalized.get("unit") or normalized.get("units") or default_unit,
                    "source_series": label,
                }
            )
    if undated_surveys and not selected_survey:
        raise ValueError("philly_spf: no survey matches publication_date")
    return result


_OECD_AREAS = {
    "USA": "US",
    "CAN": "CA",
    "MEX": "MX",
    "BRA": "BR",
    "ARG": "AR",
    "CHL": "CL",
    "GBR": "GB",
    "CHE": "CH",
    "SWE": "SE",
    "NOR": "NO",
    "DNK": "DK",
    "POL": "PL",
    "CZE": "CZ",
    "HUN": "HU",
    "TUR": "TR",
    "RUS": "RU",
    "CHN": "CN",
    "JPN": "JP",
    "KOR": "KR",
    "IND": "IN",
    "IDN": "ID",
    "AUS": "AU",
    "NZL": "NZ",
    "SGP": "SG",
    "ZAF": "ZA",
    "NGA": "NG",
    "EGY": "EG",
    "SAU": "SA",
    "ISR": "IL",
    "EA20": "EA",
    "EA19": "EA",
}


def _oecd_records(records: list[dict[str, Any]], release: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    # EO SDMX measure codes carry the measurement, unlike a generic CPI label.
    metrics = {
        "CPI_YTYPCT": ("CPI inflation", "percent year over year"),
        "CPI": ("CPI", "index"),
        "GDPV_ANNPCT": ("GDP growth", "percent quarter over quarter annualized"),
        "GDPV": ("Real GDP", "level"),
        "UNR": ("unemployment rate", "percent"),
    }
    for record in records:
        n = {str(key).strip().casefold(): value for key, value in record.items()}
        if "ref_area" not in n:
            result.append(record)
            continue
        series = n.get("measure")
        if not series:
            raise ValueError("oecd_eo: missing MEASURE")
        period = str(n.get("time_period") or "").strip()
        frequency = n.get("freq")
        patterns = {"A": r"\d{4}", "Q": r"\d{4}-?Q[1-4]", "M": r"\d{4}-?\d{2}"}
        if frequency and (
            frequency not in patterns or not re.fullmatch(patterns[frequency], period)
        ):
            raise ValueError(
                f"oecd_eo: FREQ {frequency!r} is incompatible with TIME_PERIOD {period!r}"
            )
        target, default_unit = metrics.get(series, (series, None))
        unit = n.get("unit_measure") or n.get("unit") or default_unit
        # Supplied units take precedence; never turn a price index into inflation.
        unit = {"PT": default_unit or "percent", "IX": "index"}.get(unit, unit)
        result.append(
            {
                "publication_date": n.get("publication_date") or release,
                "country": _OECD_AREAS.get(n["ref_area"], n["ref_area"]),
                "target": target,
                "period": n.get("time_period"),
                "value": n.get("obs_value"),
                "unit": unit,
                "source_series": series,
            }
        )
    return result


def _source_records(
    provider: Provider,
    source: str | bytes | IO[str] | IO[bytes],
    publication_date: str | date | datetime | None,
) -> list[dict[str, Any]]:
    raw = source.read() if hasattr(source, "read") else source
    if isinstance(raw, bytes) and raw.startswith(b"%PDF"):
        if provider.name != "snb_conditional_inflation":
            raise ValueError(f"{provider.name}: unsupported PDF input")
        return snb_pdf_records(raw, _datetime(publication_date) if publication_date else None)
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) and not raw.startswith(b"PK") else raw
    if isinstance(text, str) and text.lstrip().startswith("<"):
        if provider.name not in {"fomc_sep", "ecb_staff", "ecb_spf"}:
            raise ValueError(f"{provider.name}: unsupported HTML input")
        return html_records(
            provider.name, text, _datetime(publication_date) if publication_date else None
        )
    if provider.name == "philly_spf" and isinstance(raw, bytes) and raw.startswith(b"PK"):
        records = _records_xlsx(raw)
    elif provider.name == "imf_weo" and (
        (isinstance(raw, bytes) and b"\t" in raw) or (isinstance(raw, str) and "\t" in raw)
    ):
        records = _records_tsv(raw)
    elif provider.format == "json":
        records = _records_json(raw)
    else:
        text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
        records = _records_csv(text)

    release = (
        publication_date.isoformat()
        if isinstance(publication_date, (date, datetime))
        else publication_date
    )
    if (
        provider.name == "imf_weo"
        and records
        and any(
            str(key).strip().casefold() in {"subject descriptor", "weo subject code"}
            for key in records[0]
        )
    ):
        result: list[dict[str, Any]] = []
        for record in records:
            normalized = {str(key).strip().casefold(): value for key, value in record.items()}
            vintage = (
                normalized.get("publication_date") or normalized.get("release_date") or release
            )
            country = normalized.get("country") or normalized.get("iso")
            target = normalized.get("subject descriptor") or normalized.get("weo subject code")
            unit = normalized.get("units")
            code = normalized.get("weo subject code")
            target = {
                "PCPIPCH": "CPI inflation",
                "NGDP_RPCH": "GDP growth",
                "LUR": "unemployment rate",
            }.get(code, target)
            if not vintage:
                raise ValueError("imf_weo: missing publication_date for WEO vintage")
            for year, value in record.items():
                if (
                    re.fullmatch(r"\d{4}", str(year).strip())
                    and value is not None
                    and str(value).strip() not in {"", "--", "n/a"}
                    and (not vintage or int(str(year).strip()) >= _datetime(vintage).year)
                ):
                    result.append(
                        {
                            "publication_date": vintage,
                            "country": country,
                            "target": target,
                            "period": str(year).strip(),
                            "value": str(value).strip().replace(",", ""),
                            "unit": unit,
                            "source_series": normalized.get("weo subject code") or target,
                        }
                    )
        records = result
    elif provider.name == "philly_spf":
        records = _spf_records(records, release)
    elif provider.name == "oecd_eo":
        records = _oecd_records(records, release)
    if release:
        for record in records:
            if not any(
                str(key).strip().casefold() in _ALIASES["publication_date"] for key in record
            ):
                record["publication_date"] = release
    return records


def _records_json(source: str | bytes | IO[str]) -> list[dict[str, Any]]:
    raw = source.read() if hasattr(source, "read") else source
    data = json.loads(raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw)
    if isinstance(data, dict):
        data = data.get("forecasts", data.get("data"))
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError("JSON forecast input must be a list or an object containing forecasts")
    return data


def parse(
    provider_name: str,
    source: str | bytes | IO[str] | IO[bytes],
    *,
    publication_date: str | date | datetime | None = None,
) -> list[ForecastRow]:
    """Parse provider fixture/content without performing I/O beyond the supplied input."""
    try:
        provider = PROVIDERS[provider_name]
    except KeyError as exc:
        raise ValueError(f"unknown institutional provider {provider_name!r}") from exc
    records = _source_records(provider, source, publication_date)
    rows = [_canonical_record(record, provider, index) for index, record in enumerate(records, 2)]
    return rows


def load_forecasts(
    provider_name: str,
    source: str | bytes | IO[str] | IO[bytes],
    *,
    publication_date: str | date | datetime | None = None,
) -> list[ForecastRow]:
    """Compatibility name for the fixture-first parser API."""
    return parse(provider_name, source, publication_date=publication_date)
