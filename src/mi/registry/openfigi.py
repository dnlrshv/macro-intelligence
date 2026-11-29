"""OpenFIGI lookup client and validated single-stock target creation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import httpx
from sqlalchemy.orm import Session

from mi.db.models import OpenFigiCache, Target

LookupKind = Literal["isin", "ticker", "name"]
OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"


class OpenFigiProviderError(RuntimeError):
    """The provider returned an error or an unexpected response shape."""


@dataclass(frozen=True)
class FigiResult:
    figi: str
    ticker: str | None
    name: str | None
    exchange: str | None
    market_sector: str | None = None
    security_type: str | None = None

    @property
    def is_common_stock(self) -> bool:
        return self.market_sector == "Equity" and self.security_type == "Common Stock"


class OpenFigiClient:
    """Resolve an unambiguous common stock by identifier or name and cache it."""

    def __init__(
        self,
        session: Session,
        *,
        api_key: str | None = None,
        client: httpx.Client | None = None,
        endpoint: str = OPENFIGI_URL,
    ) -> None:
        self.session = session
        self.api_key = api_key
        self.client = client or httpx.Client(timeout=30.0)
        self._owns_client = client is None
        self.endpoint = endpoint
        self.search_endpoint = endpoint.rsplit("/", 1)[0] + "/search"

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def lookup(self, kind: LookupKind, value: str) -> FigiResult | None:
        if kind not in {"isin", "ticker", "name"} or not value.strip():
            raise ValueError("lookup needs a non-empty ISIN, ticker, or name")
        query_key = f"{kind}:{value.strip().casefold()}"
        cached = self.session.get(OpenFigiCache, query_key)
        if cached is not None:
            result = FigiResult(
                cached.figi,
                cached.ticker,
                cached.name,
                cached.exchange,
                cached.market_sector,
                cached.security_type,
            )
            if result.is_common_stock:
                return result
            # Rows created before classification checks cannot be trusted.
            self.session.delete(cached)
            self.session.flush()

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-OPENFIGI-APIKEY"] = self.api_key
        if kind != "name":
            request = {
                "idType": "ID_ISIN" if kind == "isin" else "TICKER",
                "idValue": value.strip(),
            }
            response = self.client.post(self.endpoint, json=[request], headers=headers)
            response.raise_for_status()
            payload = response.json()
            rows = _mapping_rows(payload)
        else:
            rows = self._search_name(value.strip(), headers)

        candidates: dict[str, list[dict[str, object]]] = {}
        for row in rows:
            if (
                row.get("marketSector") != "Equity"
                or row.get("securityType") != "Common Stock"
                or not _figi_identifier(row, "figi")
            ):
                continue
            # Venue FIGIs can differ for the same stock. Keep distinct share classes
            # separate, falling back to composite or venue identity when necessary.
            identity = (
                _figi_identifier(row, "shareClassFIGI")
                or _figi_identifier(row, "compositeFIGI")
                or row["figi"]
            )
            candidates.setdefault(identity, []).append(row)
        if len(candidates) != 1:
            return None
        listings = next(iter(candidates.values()))
        composite_listings = [row for row in listings if row["figi"] == row.get("compositeFIGI")]
        # Prefer a composite listing and otherwise choose consistently across response order.
        row = min(composite_listings or listings, key=lambda row: row["figi"])
        figi = _figi_identifier(row, "compositeFIGI") or row["figi"]
        result = FigiResult(
            figi,
            row.get("ticker"),
            row.get("name"),
            # A venue's exchange code does not describe its composite FIGI.
            row.get("exchCode") if figi == row["figi"] else None,
            row.get("marketSector"),
            row.get("securityType"),
        )
        self.session.merge(
            OpenFigiCache(
                query_key=query_key,
                figi=result.figi,
                ticker=result.ticker,
                name=result.name,
                exchange=result.exchange,
                market_sector=result.market_sector,
                security_type=result.security_type,
            )
        )
        return result

    def _search_name(self, name: str, headers: dict[str, str]) -> list[dict[str, object]]:
        request: dict[str, str] = {"query": name}
        rows: list[dict[str, object]] = []
        # Follow every page so a second valid stock cannot hide behind `next`.
        for _ in range(150):
            response = self.client.post(self.search_endpoint, json=request, headers=headers)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise OpenFigiProviderError("OpenFIGI search returned a non-object response")
            if payload.get("error"):
                raise OpenFigiProviderError(f"OpenFIGI search error: {payload['error']}")
            data = payload.get("data", [])
            if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
                raise OpenFigiProviderError("OpenFIGI search returned malformed data")
            rows.extend(data)
            next_page = payload.get("next")
            if not next_page:
                return rows
            if not isinstance(next_page, str):
                raise OpenFigiProviderError("OpenFIGI search returned an invalid page token")
            request["start"] = next_page
        raise OpenFigiProviderError("OpenFIGI search exceeded the 150-page limit")


def _figi_identifier(row: dict[str, object], key: str) -> str | None:
    value = row.get(key)
    return value if isinstance(value, str) and value else None


def _mapping_rows(payload: object) -> list[dict[str, object]]:
    if not isinstance(payload, list):
        if isinstance(payload, dict) and payload.get("error"):
            raise OpenFigiProviderError(f"OpenFIGI mapping error: {payload['error']}")
        raise OpenFigiProviderError("OpenFIGI mapping returned a non-list response")
    if len(payload) != 1 or not isinstance(payload[0], dict):
        raise OpenFigiProviderError("OpenFIGI mapping returned an unexpected response shape")
    job = payload[0]
    if job.get("error"):
        raise OpenFigiProviderError(f"OpenFIGI mapping error: {job['error']}")
    data = job.get("data", [])
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise OpenFigiProviderError("OpenFIGI mapping returned malformed data")
    return data


def ensure_stock_target(session: Session, result: FigiResult) -> Target:
    """Create/return a canonical target only from validated common-stock evidence."""
    if not result.is_common_stock:
        raise ValueError("OpenFIGI result is not validated as a common stock")
    target_id = f"STOCK:{result.figi}"
    target = session.get(Target, target_id)
    if target is None:
        label = result.name or result.ticker or result.figi
        target = Target(
            id=target_id,
            kind="stock",
            name=label,
            asset_class="equity",
            unit="price return",
            sign_convention="positive means price appreciation; negative means depreciation",
            reference_period="daily close",
            description=f"Single security identified by OpenFIGI {result.figi}.",
            meta={"figi": result.figi, "ticker": result.ticker, "exchange": result.exchange},
        )
        session.add(target)
        session.flush()
    return target
