"""IMF: SDMX 2.1 data API (structure-specific XML) and the DataMapper JSON API (WEO)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import date
from urllib.parse import quote

import pandas as pd

from mi.marketdata.base import Adapter
from mi.marketdata.frames import macro_frame
from mi.marketdata.http import MarketDataError
from mi.marketdata.periods import parse_period

SDMX_URL = "https://api.imf.org/external/sdmx/2.1/data"
DATAMAPPER_URL = "https://www.imf.org/external/datamapper/api/v1"
_MESSAGE_NS = "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message"


def _series_dims(
    attrib: dict[str, str], key_parts: list[str], dimensions: Sequence[str] | None
) -> list[str]:
    """Dimension values of one <Series>, in key order.

    XML attribute order is not significant, so with `dimensions` (the dataflow's dimension ids in
    key order, e.g. `COUNTRY`, `INDEX_TYPE`, ...) they are picked by name. Without it we fall back
    to the first len(key) attributes (what IMF emits) but verify every concrete key part against
    them, so a reordered/extended attribute list raises instead of yielding a corrupt series_id.
    Wildcards and multi-value selections require explicit dimension names: matching attribute
    values alone cannot establish their identity.
    """
    if dimensions is not None:
        if len(dimensions) != len(key_parts):
            raise MarketDataError("IMF dimensions= must name every key dimension")
        missing = [d for d in dimensions if d not in attrib]
        if missing:
            raise MarketDataError(f"IMF series is missing dimension attribute(s) {missing}")
        return [attrib[d] for d in dimensions]
    if any(not part or "+" in part for part in key_parts):
        raise MarketDataError("IMF wildcard/multi-value keys require dimensions= in key order")
    dims = list(attrib.values())[: len(key_parts)]
    if len(dims) != len(key_parts):
        raise MarketDataError("IMF series has too few attributes; pass dimensions=")
    for part, got in zip(key_parts, dims, strict=True):
        if part != got:
            raise MarketDataError(
                f"IMF series attributes {attrib} do not match key dimension {part!r}; "
                "pass `dimensions=` to select them by name"
            )
    return dims


def parse_sdmx_xml(
    text: str,
    dataflow: str,
    key: str,
    known_at: pd.Timestamp,
    dimensions: Sequence[str] | None = None,
) -> pd.DataFrame:
    """series_id = `<dataflow>/<dimension values>` (see `_series_dims` for how they are chosen)."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise MarketDataError(f"IMF {dataflow}/{key}: invalid XML ({exc})") from exc

    def local_name(element: ET.Element) -> str:
        return element.tag.rsplit("}", 1)[-1]

    for element in root.iter():
        if local_name(element) in {"Error", "ErrorMessage"} or element.get(
            "severity", ""
        ).lower() in {"error", "fatal"}:
            message = " ".join(t.strip() for t in element.itertext() if t.strip())
            raise MarketDataError(f"IMF {dataflow}/{key}: SDMX error: {message}")
    datasets = root.findall(f"{{{_MESSAGE_NS}}}DataSet")
    if root.tag != f"{{{_MESSAGE_NS}}}StructureSpecificData" or not datasets:
        message = " ".join(t.strip() for t in root.itertext() if t.strip())
        raise MarketDataError(f"IMF {dataflow}/{key}: invalid SDMX envelope: {message[:200]}")
    key_parts = key.split(".")
    rows = []
    for series in (e for dataset in datasets for e in dataset.iter() if local_name(e) == "Series"):
        dims = _series_dims(series.attrib, key_parts, dimensions)
        sid = f"{dataflow}/{'.'.join(dims)}"
        for obs in (e for e in series.iter() if local_name(e) == "Obs"):
            if obs.get("OBS_VALUE") in (None, ""):
                continue
            rows.append(
                {
                    "series_id": sid,
                    "as_of": parse_period(obs.attrib["TIME_PERIOD"]),
                    "value": obs.attrib["OBS_VALUE"],
                    "known_at": known_at,
                    "source": "imf",
                }
            )
    return macro_frame(rows)


def parse_datamapper(
    payload: dict, indicator: str, known_at: pd.Timestamp, countries: list[str] | None = None
) -> pd.DataFrame:
    """series_id = `<indicator>/<country>`; as_of = 1 Jan of the year (WEO years after the
    current one are projections)."""
    by_country = (payload.get("values") or {}).get(indicator)
    if not by_country:
        raise MarketDataError(f"IMF DataMapper: no values for {indicator}")
    rows = []
    for country, years in by_country.items():
        if countries and country not in countries:
            continue
        for year, value in years.items():
            if value is None:
                continue
            rows.append(
                {
                    "series_id": f"{indicator}/{country}",
                    "as_of": parse_period(year),
                    "value": value,
                    "known_at": known_at,
                    "source": "imf",
                }
            )
    return macro_frame(rows)


class ImfAdapter(Adapter):
    source = "imf"
    min_interval = 1.0
    cache_ttl = 24 * 3600.0

    def series(
        self,
        dataflow: str,
        key: str,
        start: date | str | None = None,
        end: date | str | None = None,
        dimensions: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """SDMX, e.g. `series("IMF.STA,CPI", "USA.CPI.CP01.IX.M")`. `key` must name every dimension;
        `dimensions` optionally lists their ids in key order (see `parse_sdmx_xml`)."""

        def fetch() -> pd.DataFrame:
            params: dict[str, str | int] = {}
            if start:
                params["startPeriod"] = str(start)
            if end:
                params["endPeriod"] = str(end)
            resp = self.fetcher.get(
                f"{SDMX_URL}/{quote(dataflow, safe='')}/{quote(key, safe='')}", params=params
            )
            return parse_sdmx_xml(resp.text, dataflow, key, self._now(), dimensions)

        return self._cached(
            f"sdmx:{dataflow}/{key}:{start}:{end}:{','.join(dimensions or [])}", fetch
        )

    def datamapper(self, indicator: str, countries: list[str] | None = None) -> pd.DataFrame:
        """DataMapper JSON, e.g. WEO `NGDP_RPCH` (real GDP growth), filtered to `countries`."""

        def fetch() -> pd.DataFrame:
            payload = self.fetcher.get_json(f"{DATAMAPPER_URL}/{quote(indicator, safe='')}")
            return parse_datamapper(payload, indicator, self._now(), countries)

        return self._cached(f"datamapper:{indicator}:{','.join(sorted(countries or []))}", fetch)
