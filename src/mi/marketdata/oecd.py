"""OECD Data Explorer SDMX REST API (CSV)."""

from __future__ import annotations

from datetime import date

import pandas as pd

from mi.marketdata.base import Adapter
from mi.marketdata.periods import parse_sdmx_csv

BASE_URL = "https://sdmx.oecd.org/public/rest/data"


class OecdAdapter(Adapter):
    source = "oecd"
    min_interval = 3.0  # the public API is aggressively rate limited
    cache_ttl = 24 * 3600.0

    def dataset(
        self,
        dataflow: str,
        key: str,
        start: date | str | None = None,
        end: date | str | None = None,
    ) -> pd.DataFrame:
        """e.g. `dataset("OECD.SDD.STES,DSD_STES@DF_CLI", "USA.M.LI...AA...H")`.
        series_id = `<dataflow>/<dimension values joined by '.'>`."""

        def fetch() -> pd.DataFrame:
            params: dict[str, str | int] = {"format": "csvfile"}
            if start:
                params["startPeriod"] = str(start)
            if end:
                params["endPeriod"] = str(end)
            resp = self.fetcher.get(f"{BASE_URL}/{dataflow}/{key}", params=params)
            return parse_sdmx_csv(
                resp.text, source=self.source, known_at=self._now(), series_prefix=dataflow
            )

        return self._cached(f"{dataflow}/{key}:{start}:{end}", fetch)
