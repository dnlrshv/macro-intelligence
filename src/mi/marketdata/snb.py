"""SNB data portal (data.snb.ch cube CSV: `;`-separated, quoted, metadata preamble)."""

from __future__ import annotations

import csv
import io
from datetime import date
from urllib.parse import quote

import pandas as pd

from mi.marketdata.base import Adapter
from mi.marketdata.frames import macro_frame
from mi.marketdata.http import MarketDataError
from mi.marketdata.periods import parse_period

CUBE_URL = "https://data.snb.ch/api/cube/{cube}/data/csv/en"


def parse_cube_csv(text: str, cube: str, known_at: pd.Timestamp) -> pd.DataFrame:
    """series_id = `<cube>/<D0>/<D1>...` (the dimension values on each row). Blank lines and
    rows with an empty value (no observation) are skipped; any other row that does not fit
    the header raises `MarketDataError` instead of being dropped."""
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿")), delimiter=";"))
    header_idx = next((i for i, r in enumerate(rows) if r and r[0] == "Date"), None)
    if header_idx is None:
        raise MarketDataError(f"SNB {cube}: no Date header in response")
    header = rows[header_idx]
    dims = header[1:-1]
    out = []
    for r in rows[header_idx + 1 :]:
        if not any(f.strip() for f in r):
            continue  # blank line
        if len(r) != len(header):
            raise MarketDataError(
                f"SNB {cube}: malformed row {r!r} ({len(r)} fields, header has {len(header)})"
            )
        as_of = parse_period(r[0])  # validated even when the value is missing
        if not r[-1].strip():
            continue  # no observation for this period
        out.append(
            {
                "series_id": "/".join([cube, *r[1 : 1 + len(dims)]]),
                "as_of": as_of,
                "value": r[-1],
                "known_at": known_at,
                "source": "snb",
            }
        )
    return macro_frame(out)


class SnbAdapter(Adapter):
    source = "snb"
    min_interval = 1.0
    cache_ttl = 12 * 3600.0

    def cube(
        self, cube: str, start: date | str | None = None, end: date | str | None = None
    ) -> pd.DataFrame:
        def fetch() -> pd.DataFrame:
            params: dict[str, str | int] = {}
            if start:
                params["fromDate"] = str(start)
            if end:
                params["toDate"] = str(end)
            resp = self.fetcher.get(CUBE_URL.format(cube=quote(cube, safe="")), params=params)
            return parse_cube_csv(resp.text, cube, self._now())

        return self._cached(f"{cube}:{start}:{end}", fetch)
