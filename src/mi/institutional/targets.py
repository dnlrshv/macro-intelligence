"""Conservative mapping from official source series to canonical registry targets."""

from __future__ import annotations

import re

from mi.registry.loader import tracked_target_ids

_COUNTRIES = {
    "united states": "US",
    "united states of america": "US",
    "usa": "US",
    "us": "US",
    "canada": "CA",
    "mexico": "MX",
    "brazil": "BR",
    "argentina": "AR",
    "chile": "CL",
    "united kingdom": "GB",
    "uk": "GB",
    "euro area": "EA",
    "eurozone": "EA",
    "switzerland": "CH",
    "swiss": "CH",
    "sweden": "SE",
    "norway": "NO",
    "denmark": "DK",
    "poland": "PL",
    "czechia": "CZ",
    "czech republic": "CZ",
    "hungary": "HU",
    "türkiye": "TR",
    "turkey": "TR",
    "russia": "RU",
    "china": "CN",
    "japan": "JP",
    "korea": "KR",
    "south korea": "KR",
    "india": "IN",
    "indonesia": "ID",
    "australia": "AU",
    "new zealand": "NZ",
    "singapore": "SG",
    "south africa": "ZA",
    "nigeria": "NG",
    "egypt": "EG",
    "saudi arabia": "SA",
    "israel": "IL",
}
_COUNTRY_CODES = {code.casefold(): code for code in _COUNTRIES.values()}
_METRICS = {
    "cpi": "CPI.YOY",
    "cpi yoy": "CPI.YOY",
    "cpi inflation": "CPI.YOY",
    "inflation": "CPI.YOY",
    "consumer prices": "CPI.YOY",
    "pcpipch": "CPI.YOY",
    "prc": "CPI.YOY",
    "real gdp": "GDP.QOQ",
    "gdp qoq": "GDP.QOQ",
    "gdp growth": "GDP.QOQ",
    "gdp growth qoq": "GDP.QOQ",
    "quarterly gdp growth": "GDP.QOQ",
    "pce": "PCE.YOY",
    "pce inflation": "PCE.YOY",
    "unemployment": "UNEMPLOYMENT",
    "unemployment rate": "UNEMPLOYMENT",
    "lur": "UNEMPLOYMENT",
}
_SPACE = re.compile(r"\s+")


def _compatible_measurement(
    metric: str, *, label: str, period: str | None, unit: str | None
) -> bool:
    """Check source measurements before either alias or canonical-ID resolution.

    Missing units retain the normalized-input contract for known rate labels. A supplied
    unit must describe a percentage rate with the transform required by the target.
    GDP.QOQ registry targets are annualized, so nonannualized QoQ is incompatible too.
    """
    if metric not in {"CPI.YOY", "PCE.YOY", "GDP.QOQ", "UNEMPLOYMENT"}:
        return True
    unit_text = _SPACE.sub(" ", (unit or "").casefold()).strip()
    measurement = re.sub(r"[-_]", " ", f"{label} {unit_text}")
    if any(
        term in measurement
        for term in ("index", "level", "dollar", "billions", "millions", "basis point")
    ):
        return False
    if unit_text and not any(term in unit_text for term in ("%", "percent")):
        return False
    if metric == "UNEMPLOYMENT":
        # This target is a percent level of the labor force, not a change,
        # headcount, ratio or a value expressed in basis/percentage points.
        return not unit_text or bool(
            re.fullmatch(
                r"(?:%|percent(?:age)?)(?: of (?:the )?(?:total )?labou?r force)?", unit_text
            )
        )
    if re.search(r"fourth quarter|q4\s*(?:/|over)\s*q4", measurement):
        # The registry has no Q4/Q4 inflation or GDP growth measurement.
        return False
    yoy = bool(re.search(r"year (?:over|on) year|y/y|yoy|annual (?:change|growth)", measurement))
    qoq = bool(re.search(r"quarter (?:over|on) quarter|q/q|qoq|quarterly", measurement))
    mom = bool(re.search(r"month (?:over|on) month|m/m|mom|monthly", measurement))
    annualized = "annualized" in measurement or "annualised" in measurement
    if metric in {"CPI.YOY", "PCE.YOY"}:
        return not (qoq or mom or annualized)
    if yoy or mom or re.search(r"(?:non ?|not |un)annual[io][sz]ed", measurement):
        return False
    if period is not None and not re.fullmatch(r"\d{4}-?Q[1-4]", period.strip().upper()):
        return False
    if unit_text:
        return annualized
    return label != "real gdp"


def map_target(
    *, target: str, country: str | None = None, period: str | None = None, unit: str | None = None
) -> str | None:
    """Resolve known metrics only when their supplied measurement matches the registry.

    Incompatible and unknown measurements remain unresolved, including when the input
    uses an explicit canonical target ID.
    """
    raw = target.strip()
    label = _SPACE.sub(" ", raw.casefold()).strip()
    if re.fullmatch(r"[A-Z]{2,3}\.[A-Z0-9_.]+", raw):
        if raw not in tracked_target_ids():
            return None
        metric = raw.split(".", 1)[1]
        return (
            raw if _compatible_measurement(metric, label=label, period=period, unit=unit) else None
        )
    metric = _METRICS.get(label)
    if metric is None or not _compatible_measurement(metric, label=label, period=period, unit=unit):
        return None
    if metric == "GDP.QOQ" and period is None:
        return None
    country_text = (country or "").strip().casefold()
    code = _COUNTRY_CODES.get(country_text) or _COUNTRIES.get(country_text)
    if code is None:
        return None
    canonical = f"{code}.{metric}"
    return canonical if canonical in tracked_target_ids() else None
