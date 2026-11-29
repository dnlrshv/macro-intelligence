"""ECB Data Portal (SDMX 2.1 REST, CSV)."""

from __future__ import annotations

from datetime import date

import pandas as pd

from mi.marketdata.base import Adapter
from mi.marketdata.periods import parse_sdmx_csv

BASE_URL = "https://data-api.ecb.europa.eu/service/data"


class EcbAdapter(Adapter):
    source = "ecb"
    min_interval = 0.5
    cache_ttl = 12 * 3600.0

    def series(
        self, flow: str, key: str, start: date | str | None = None, end: date | str | None = None
    ) -> pd.DataFrame:
        """e.g. `series("EXR", "D.USD.EUR.SP00.A")`. series_id is the ECB KEY (`EXR.D.USD...`)."""

        def fetch() -> pd.DataFrame:
            params: dict[str, str | int] = {"format": "csvdata"}
            if start:
                params["startPeriod"] = str(start)
            if end:
                params["endPeriod"] = str(end)
            resp = self.fetcher.get(
                f"{BASE_URL}/{flow}/{key}", params=params, headers={"Accept": "text/csv"}
            )
            return parse_sdmx_csv(resp.text, source=self.source, known_at=self._now())

        return self._cached(f"{flow}/{key}:{start}:{end}", fetch)
