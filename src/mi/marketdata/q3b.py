"""Q3b price ingestion contracts, official-source adapters, and safe export importer.

Vendor publication time is kept only when the payload explicitly supplies it. Otherwise
``known_at`` is the retrieval/import instant and ``published_at`` stays unknown. MOEX daily
ISS candles are tagged as aggregate daily bars; they are not certified main-session opens.
Date-only daily aggregates use Europe/Moscow midnight in both exports and ISS.
An adjusted equity main open is accepted only with an explicit main-session basis and factor.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mi.core.guard import check_data_root
from mi.core.settings import Settings, get_settings
from mi.db.models import BackfillRange, Price, PriceVintage, SeriesBinding, Source
from mi.marketdata.base import Adapter
from mi.marketdata.frames import utc
from mi.marketdata.http import HttpFetcher, MarketDataError

MOEX_ISS = "https://iss.moex.com/iss"
CBR_DAILY = "https://www.cbr.ru/scripts/XML_daily.asp"
MOEX_MIN_INTERVAL = 1.0
CBR_MIN_INTERVAL = 1.0
PRICE_FIELDS = frozenset(
    {"open", "high", "low", "close", "volume", "adjusted_open", "adjustment_factor", "yield"}
)
YIELD_UNITS = frozenset({"percentage_points", "fractional_rate", "basis_points"})
DAILY_BAR_CLOCK = "session date at Europe/Moscow midnight, stored in UTC"
OFZ_YIELD_BASES = {"YIELDATWAP": "daily_yield_at_wap", "YIELDCLOSE": "daily_yield_at_close"}


def _aware_utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True)
class PricePoint:
    symbol: str
    field: str
    as_of: datetime
    value: float
    known_at: datetime
    currency: str | None = None
    published_at: datetime | None = None
    valid_until: datetime | None = None
    unit: str | None = None
    basis: str | None = None
    session: str | None = None
    adjustment_factor: float | None = None
    adjustment_vendor: str | None = None
    adjustment_method: str | None = None
    cash_dividends_adjusted: bool | None = None
    corporate_action_coverage: str | None = None
    adjustment_limitations: str | None = None
    asset_type: str | None = None
    market: str = "MOEX"

    def __post_init__(self) -> None:
        if self.market not in {"MOEX", "US"}:
            raise ValueError("market must be MOEX or US")
        if not self.symbol.strip() or self.field not in PRICE_FIELDS:
            raise ValueError("price point requires a symbol and supported field")
        for name in ("as_of", "known_at"):
            value = getattr(self, name)
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{name} must be timezone-aware")
        for name in ("published_at", "valid_until"):
            value = getattr(self, name)
            if value is not None and (value.tzinfo is None or value.utcoffset() is None):
                raise ValueError(f"{name} must be timezone-aware when supplied")
        if not math.isfinite(self.value):
            raise ValueError("price value must be finite")
        if self.field == "yield" and self.unit not in YIELD_UNITS:
            raise ValueError(
                "yield points require explicit percentage_points, fractional_rate, or basis_points units"
            )
        if self.field == "adjusted_open":
            if self.basis != "main_open" or self.session != "main":
                raise ValueError("adjusted equity opens require basis=main_open and session=main")
            if self.asset_type not in (None, "equity"):
                raise ValueError("adjusted_open is reserved for equities")
            if (
                self.adjustment_factor is None
                or not math.isfinite(self.adjustment_factor)
                or self.adjustment_factor <= 0
            ):
                raise ValueError("adjusted equity opens require a positive adjustment factor")
            if not self.adjustment_vendor or not self.adjustment_method:
                raise ValueError(
                    "adjusted equity opens require adjustment vendor and method provenance"
                )
            if (
                self.cash_dividends_adjusted is not True
                or self.corporate_action_coverage != "splits_and_cash_dividends"
            ):
                raise ValueError(
                    "adjusted equity opens require split and cash-dividend corporate-action coverage"
                )
        if self.field == "open" and self.basis == "main_open":
            if self.session != "main":
                raise ValueError("main_open levels require session=main")
            if self.asset_type == "equity":
                raise ValueError("equities require dividend-adjusted adjusted_open, not raw open")
            if self.asset_type not in {"index", "fx", "commodity"}:
                raise ValueError("main_open raw opens require a declared non-equity asset_type")
        if (
            self.field == "yield"
            and self.basis == "main_open"
            and (self.session != "main" or self.asset_type != "yield")
        ):
            raise ValueError("main-open yields require session=main and asset_type=yield")
        if self.basis == "main_open" and self.field not in {"open", "adjusted_open", "yield"}:
            raise ValueError("main_open basis is valid only for open-level price fields")
        if self.basis == "reference_fixing" and (
            self.session != "reference_fx" or self.valid_until is None
        ):
            raise ValueError(
                "reference fixings require reference_fx session and explicit valid_until"
            )
        if self.field == "adjustment_factor" and self.value <= 0:
            raise ValueError("adjustment factors must be positive")
        if self.valid_until is not None and self.valid_until <= self.as_of:
            raise ValueError("valid_until must be after as_of")


@dataclass(frozen=True)
class PriceVintageInput:
    id: uuid.UUID
    source: str
    cutoff: datetime
    manifest: dict[str, Any]

    def __post_init__(self) -> None:
        if self.cutoff.tzinfo is None or self.cutoff.utcoffset() is None:
            raise ValueError("price vintage cutoff must be timezone-aware")
        if not self.source.strip():
            raise ValueError("price vintage source is required")


def new_vintage(source: str, cutoff: datetime, manifest: dict[str, Any]) -> PriceVintageInput:
    """Create a unique immutable dataset identity; cutoff alone is not an identity."""
    return PriceVintageInput(uuid.uuid4(), source, cutoff, manifest)


def _parse_time(value: Any, *, date_only_tz: str | None = None) -> datetime:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        if len(str(value)) <= 10 and date_only_tz is not None:
            stamp = stamp.tz_localize(date_only_tz)
        else:
            raise ValueError(f"timestamp must include a timezone: {value!r}")
    return stamp.tz_convert("UTC").to_pydatetime()


def _is_missing(value: Any) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _optional_time(row: dict[str, Any], name: str) -> datetime | None:
    value = row.get(name)
    return None if _is_missing(value) else _parse_time(value)


def _optional_string(row: dict[str, Any], name: str) -> str | None:
    value = row.get(name)
    return None if _is_missing(value) else str(value)


def _optional_float(row: dict[str, Any], name: str) -> float | None:
    value = row.get(name)
    return None if _is_missing(value) else float(value)


def _optional_bool(row: dict[str, Any], name: str) -> bool | None:
    value = row.get(name)
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _point_as_of(
    value: Any, *, basis: str | None, session: str | None, market: str = "MOEX"
) -> datetime:
    """Place date-only validated points on their documented market clock."""
    date_only_value = len(str(value)) <= 10 or (
        isinstance(value, (datetime, pd.Timestamp))
        and value.tzinfo is None
        and value.time() == datetime.min.time()
    )
    if date_only_value:
        day = (
            value.date()
            if isinstance(value, (datetime, pd.Timestamp))
            else date.fromisoformat(str(value)[:10])
        )
        if basis == "main_open" and session == "main":
            from mi.labels.calendars import MOEX_2026, US_2025_2026

            calendar = US_2025_2026 if market == "US" else MOEX_2026
            clock = calendar.opens[0].timetz().replace(tzinfo=None)
            local = datetime.combine(day, clock, ZoneInfo(calendar.timezone))
            return local.astimezone(UTC)
        if basis == "reference_fixing":
            return (
                datetime.combine(day, datetime.min.time())
                .replace(tzinfo=ZoneInfo("Europe/Moscow"))
                .astimezone(UTC)
            )
        timezone = "Europe/Moscow" if basis == "daily_aggregate" else "UTC"
        return _parse_time(day.isoformat(), date_only_tz=timezone)
    return _parse_time(value)


def parse_export_rows(
    rows: list[dict[str, Any]], *, imported_at: datetime, source: str = "prices_all"
) -> tuple[list[PricePoint], dict[str, Any]]:
    """Parse canonical long-form or OHLCV wide trading-bot export rows.

    Accepted long form: ``symbol, field, as_of, value``. Wide form emits each present
    OHLCV field. Equity adjusted opens must be explicit and carry factor, basis, session,
    source publication time is optional, and timestamps without offsets are rejected.
    """
    imported_at = _aware_utc(imported_at, "imported_at")
    points: list[PricePoint] = []
    seen_points: set[tuple[str, str, datetime, datetime]] = set()
    for row_number, raw in enumerate(rows, start=1):
        row = {str(k).strip().lower(): v for k, v in raw.items()}
        symbol = _optional_string(row, "symbol") or _optional_string(row, "ticker") or ""
        as_of_raw = row.get("as_of", row.get("date"))
        if not symbol or _is_missing(as_of_raw):
            raise ValueError(f"export row {row_number} requires symbol and date/as_of")
        basis = _optional_string(row, "basis")
        session = _optional_string(row, "session")
        known_at = _optional_time(row, "known_at") or imported_at
        published_at = _optional_time(row, "published_at") or _optional_time(
            row, "source_published_at"
        )
        valid_until = _optional_time(row, "valid_until")
        fields: list[tuple[str, Any]]
        is_long_form = not _is_missing(row.get("field"))
        if is_long_form:
            fields = [(str(row["field"]).strip().lower(), row.get("value"))]
        else:
            fields = [
                (field, row[field])
                for field in ("open", "high", "low", "close", "volume", "adjusted_open", "yield")
                if not _is_missing(row.get(field))
            ]
        if not fields:
            raise ValueError(f"export row {row_number} has no price fields")
        for field, value in fields:
            if field not in PRICE_FIELDS:
                raise ValueError(f"export row {row_number} has unsupported field {field!r}")
            if _is_missing(value):
                raise ValueError(f"export row {row_number} has no numeric value for {field}")
            factor = _optional_float(row, "adjustment_factor")
            field_basis = _optional_string(row, f"{field}_basis")
            field_session = _optional_string(row, f"{field}_session")
            if field_basis is None:
                field_basis = basis
            if field_session is None:
                field_session = session
            asset_type = _optional_string(row, "asset_type")
            if not is_long_form and field in {"open", "high", "low", "close", "volume"}:
                field_basis = _optional_string(row, f"{field}_basis") or "daily_aggregate"
                field_session = _optional_string(row, f"{field}_session") or "daily_aggregate"
            market = _optional_string(row, "market") or "MOEX"
            as_of = _point_as_of(as_of_raw, basis=field_basis, session=field_session, market=market)
            point = PricePoint(
                symbol=symbol,
                field=field,
                as_of=as_of,
                value=float(value),
                known_at=known_at,
                currency=_optional_string(row, "currency"),
                published_at=published_at,
                valid_until=valid_until,
                unit=_optional_string(row, "unit"),
                basis=field_basis,
                session=field_session,
                adjustment_factor=factor,
                adjustment_vendor=_optional_string(row, "adjustment_vendor"),
                adjustment_method=_optional_string(row, "adjustment_method"),
                cash_dividends_adjusted=_optional_bool(row, "cash_dividends_adjusted"),
                corporate_action_coverage=_optional_string(row, "corporate_action_coverage"),
                adjustment_limitations=(
                    _optional_string(row, "adjustment_limitations")
                    or _optional_string(row, "corporate_action_limitations")
                ),
                asset_type=asset_type,
                market=market,
            )
            key = (point.symbol, point.field, point.as_of, point.known_at)
            if key in seen_points:
                raise ValueError(f"duplicate price point revision in export row {row_number}")
            seen_points.add(key)
            points.append(point)
    return points, {
        "format": "prices_all_export",
        "source": source,
        "row_count": len(rows),
        "point_count": len(points),
        "daily_bar_clock": DAILY_BAR_CLOCK,
        "known_at_rule": "supplied known_at, otherwise import time",
        "published_at_rule": "preserve supplied source publication timestamp; otherwise unknown",
        "adjustment_rule": "adjusted_open is accepted only with main_open/main, positive factor, and vendor/method provenance",
        **adjustment_manifest(points),
    }


def read_export(
    path: Path, *, settings: Settings | None = None, imported_at: datetime
) -> tuple[list[PricePoint], dict[str, Any]]:
    """Read CSV/Parquet only from the guarded MI_DATA_ROOT volume."""
    root = check_data_root(settings or get_settings()).resolve(strict=True)
    source_path = path.expanduser()
    if source_path.is_symlink():
        raise ValueError("export path must not be a symlink")
    resolved = source_path.resolve(strict=True)
    if not resolved.is_relative_to(root) or resolved == root or not resolved.is_file():
        raise ValueError("export file must be inside guarded MI_DATA_ROOT")
    suffix = resolved.suffix.lower()
    if suffix == ".csv":
        with resolved.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    elif suffix in {".parquet", ".pq"}:
        rows = pd.read_parquet(resolved).to_dict(orient="records")
    else:
        raise ValueError("price export must be .csv, .parquet, or .pq")
    return parse_export_rows(rows, imported_at=imported_at)


def _iss_table(payload: dict[str, Any], name: str) -> tuple[list[str], list[list[Any]]]:
    try:
        table = payload[name]
        return table["columns"], table["data"]
    except (KeyError, TypeError) as exc:
        raise MarketDataError(f"MOEX ISS response is missing {name} table") from exc


def _iss_all_pages(
    fetcher: HttpFetcher, url: str, params: dict[str, str | int], table_name: str
) -> dict[str, Any]:
    """Read every ISS page using its cursor metadata and the shared paced fetcher."""
    payload = fetcher.get_json(url, params=params)
    columns, rows = _iss_table(payload, table_name)
    cursor_key = f"{table_name}.cursor"
    if cursor_key not in payload:
        # Candle ISS responses use offset pagination and may omit cursor metadata.
        # The service's default candle page is 500 rows; a short page is terminal.
        if table_name != "candles" or len(rows) < 500:
            return payload
        all_rows = list(rows)
        offset = len(rows)
        while True:
            page = fetcher.get_json(url, params={**params, "start": offset})
            next_columns, next_rows = _iss_table(page, table_name)
            if next_columns != columns:
                raise MarketDataError(f"MOEX ISS {table_name} columns changed between pages")
            all_rows.extend(next_rows)
            if len(next_rows) < 500:
                break
            offset += len(next_rows)
        payload[table_name] = {**payload[table_name], "data": all_rows}
        return payload
    cursor_columns, cursor_rows = _iss_table(payload, cursor_key)
    if not cursor_rows:
        return payload
    cursor = {
        str(key).upper(): value for key, value in zip(cursor_columns, cursor_rows[0], strict=True)
    }
    total = int(cursor.get("TOTAL", len(rows)))
    page_size = int(cursor.get("PAGESIZE", max(len(rows), 1)))
    offset = int(cursor.get("INDEX", 0)) + page_size
    if total < 0 or page_size < 1:
        raise MarketDataError(f"MOEX ISS {table_name} cursor has invalid bounds")
    all_rows = list(rows)
    while offset < total:
        next_params = {**params, "start": offset}
        page = fetcher.get_json(url, params=next_params)
        next_columns, next_rows = _iss_table(page, table_name)
        if next_columns != columns:
            raise MarketDataError(f"MOEX ISS {table_name} columns changed between pages")
        if not next_rows:
            raise MarketDataError(f"MOEX ISS {table_name} ended before cursor total {total}")
        all_rows.extend(next_rows)
        offset += page_size
    payload[table_name] = {**payload[table_name], "data": all_rows}
    return payload


def _cached_points(
    adapter: Adapter,
    key: str,
    fetch,
) -> tuple[list[PricePoint], dict[str, Any]]:
    """Use the shared ParquetCache for normalized provider results."""
    if adapter.cache is not None:
        check_data_root()

    def fetch_frame() -> pd.DataFrame:
        points, manifest = fetch()
        payload = {
            "points": [
                {
                    **asdict(point),
                    **{
                        name: getattr(point, name).isoformat()
                        for name in ("as_of", "known_at", "published_at", "valid_until")
                        if getattr(point, name) is not None
                    },
                }
                for point in points
            ],
            "manifest": manifest,
        }
        return pd.DataFrame({"payload": [json.dumps(payload, sort_keys=True, default=str)]})

    frame = adapter._cached(key, fetch_frame)
    payload = json.loads(str(frame.loc[0, "payload"]))
    points = []
    for raw in payload["points"]:
        row = dict(raw)
        for name in ("as_of", "known_at", "published_at", "valid_until"):
            if row.get(name) is not None:
                row[name] = datetime.fromisoformat(row[name])
        points.append(PricePoint(**row))
    return points, payload["manifest"]


def parse_moex_iss_daily(
    payload: dict[str, Any], *, symbol: str, retrieved_at: datetime, index: bool = False
) -> tuple[list[PricePoint], dict[str, Any]]:
    """Parse ISS daily bars without claiming they are certified main-session opens."""
    retrieved_at = _aware_utc(retrieved_at, "retrieved_at")
    columns, data = _iss_table(payload, "candles")
    result = []
    for row in data:
        item = {str(key).lower(): value for key, value in zip(columns, row, strict=True)}
        begin = item.get("begin") or item.get("date")
        if not begin:
            continue
        as_of = _parse_time(str(begin)[:10], date_only_tz="Europe/Moscow")
        known_at = retrieved_at
        for field in ("open", "high", "low", "close", "volume"):
            value = item.get(field)
            if value is None:
                continue
            result.append(
                PricePoint(
                    symbol=symbol,
                    field=field,
                    as_of=as_of,
                    value=float(value),
                    known_at=known_at,
                    currency="RUB" if not index else None,
                    basis="daily_aggregate",
                    session="daily_aggregate",
                    asset_type="index" if index else "equity",
                )
            )
    return result, {
        "provider": "moex_iss",
        "instrument_kind": "index" if index else "equity",
        "bar_basis": "daily_aggregate",
        "daily_bar_clock": DAILY_BAR_CLOCK,
        "main_open_certified": False,
        "adjusted_open": "unavailable from daily candles; Q3a corporate_action_basis_unavailable",
        "known_at_rule": "ISS retrieval time; API payload has no publication timestamp",
        "point_count": len(result),
    }


def parse_moex_iss_ofz_yields(
    payload: dict[str, Any],
    *,
    symbol: str,
    retrieved_at: datetime,
    board: str = "TQOB",
    yield_column: str = "YIELDATWAP",
) -> tuple[list[PricePoint], dict[str, Any]]:
    """Parse one board and yield basis in percentage points, without row-wise fallback."""
    retrieved_at = _aware_utc(retrieved_at, "retrieved_at")
    if yield_column not in OFZ_YIELD_BASES:
        raise ValueError("yield_column must be YIELDATWAP or YIELDCLOSE")
    columns, data = _iss_table(payload, "history")
    for required in ("BOARDID", yield_column):
        if required not in {str(column).upper() for column in columns}:
            raise MarketDataError(f"MOEX ISS history is missing {required} column")
    basis = OFZ_YIELD_BASES[yield_column]
    points = []
    for row in data:
        item = {str(key).lower(): value for key, value in zip(columns, row, strict=True)}
        if item.get("boardid") != board:
            continue
        effective_date = item.get("tradedate") or item.get("begin")
        yield_value = item.get(yield_column.lower())
        if not effective_date or yield_value in (None, ""):
            continue
        points.append(
            PricePoint(
                symbol=symbol,
                field="yield",
                as_of=_parse_time(str(effective_date)[:10], date_only_tz="Europe/Moscow"),
                value=float(yield_value),
                known_at=retrieved_at,
                unit="percentage_points",
                basis=basis,
                session="daily",
                asset_type="yield",
            )
        )
    return points, {
        "provider": "moex_iss",
        "instrument_kind": "OFZ benchmark yield",
        "board": board,
        "source_field": yield_column,
        "unit": "percentage_points",
        "basis": basis,
        "known_at_rule": "ISS retrieval time; API payload has no publication timestamp",
        "point_count": len(points),
    }


def parse_cbr_xml(
    content: bytes,
    *,
    retrieved_at: datetime,
    valid_until: datetime | None = None,
    published_at: datetime | None = None,
) -> tuple[list[PricePoint], dict[str, Any]]:
    """Parse CBR XML. Effective date is not treated as a publication timestamp."""
    retrieved_at = _aware_utc(retrieved_at, "retrieved_at")
    if published_at is not None:
        published_at = _aware_utc(published_at, "published_at")
    root = ElementTree.fromstring(content)
    if valid_until is None:
        raise ValueError("CBR reference fixings require an explicit valid_until interval")
    effective = root.attrib.get("Date")
    if not effective:
        raise MarketDataError("CBR XML has no effective Date")
    valid_from = _parse_time(
        datetime.strptime(effective, "%d.%m.%Y").date().isoformat(), date_only_tz="Europe/Moscow"
    )
    valid_until = _aware_utc(valid_until, "valid_until")
    points: list[PricePoint] = []
    symbols = {"USD": "USD/RUB", "CNY": "CNY/RUB"}
    for node in root.findall("Valute"):
        char_code = node.findtext("CharCode")
        symbol = symbols.get(char_code or "")
        if symbol is None:
            continue
        try:
            nominal = float(node.findtext("Nominal", "1").replace(",", "."))
            quoted_value = float(node.findtext("Value", "").replace(",", "."))
        except ValueError as exc:
            raise MarketDataError(f"CBR {char_code}: invalid nominal or value") from exc
        if not math.isfinite(nominal) or nominal <= 0 or not math.isfinite(quoted_value):
            raise MarketDataError(
                f"CBR {char_code}: nominal and value must be finite and nominal positive"
            )
        value = quoted_value / nominal
        points.append(
            PricePoint(
                symbol=symbol,
                field="close",
                as_of=valid_from,
                value=value,
                known_at=retrieved_at,
                published_at=published_at,
                valid_until=valid_until,
                currency="RUB",
                basis="reference_fixing",
                session="reference_fx",
                asset_type="reference_fx",
            )
        )
    if not points:
        raise MarketDataError("CBR XML contains neither USD nor CNY rates")
    return points, {
        "provider": "cbr",
        "effective_date": effective,
        "valid_interval_rule": "explicit valid_until supplied by caller from adjacent CBR effective dates",
        "published_at": "source-provided timestamp only; effective Date is never used as publication time",
        "known_at_rule": "retrieval time",
        "basis": "reference_fixing",
        "point_count": len(points),
    }


class MoexIssAdapter(Adapter):
    """Paced read-only MOEX ISS daily-bar adapter."""

    source = "moex_iss"
    min_interval = MOEX_MIN_INTERVAL
    cache_ttl = 24 * 3600.0

    def __init__(self, fetcher: HttpFetcher | None = None, *args: Any, **kwargs: Any) -> None:
        if fetcher is not None:
            super().__init__(fetcher, *args, **kwargs)
        else:
            super().__init__(HttpFetcher(min_interval=self.min_interval), *args, **kwargs)

    def daily_bars(
        self,
        symbol: str,
        *,
        start: date | str | None = None,
        end: date | str | None = None,
        market: str = "shares",
        index: bool | None = None,
    ) -> tuple[list[PricePoint], dict[str, Any]]:
        if market not in {"shares", "index"}:
            raise ValueError("market must be shares or index; use ofz_yields for OFZ yields")
        is_index = market == "index"
        if index is not None and index != is_index:
            raise ValueError("index flag conflicts with market")
        params: dict[str, str | int] = {"iss.meta": "off", "interval": 24}
        if start:
            params["from"] = str(start)
        if end:
            params["till"] = str(end)
        path = f"/engines/stock/markets/{market}/securities/{symbol}/candles.json"

        def fetch():
            payload = _iss_all_pages(self.fetcher, f"{MOEX_ISS}{path}", params, "candles")
            return parse_moex_iss_daily(
                payload, symbol=symbol, retrieved_at=self._now().to_pydatetime(), index=is_index
            )

        return _cached_points(
            self, f"daily:{market}:{symbol}:{start}:{end}:index={is_index}", fetch
        )

    def ofz_yields(
        self,
        symbol: str,
        *,
        start: date | str | None = None,
        end: date | str | None = None,
        board: str = "TQOB",
        yield_column: str = "YIELDATWAP",
    ) -> tuple[list[PricePoint], dict[str, Any]]:
        if not re.fullmatch(r"[A-Z0-9]+", board):
            raise ValueError("board must be an uppercase MOEX board ID")
        if yield_column not in OFZ_YIELD_BASES:
            raise ValueError("yield_column must be YIELDATWAP or YIELDCLOSE")
        params: dict[str, str | int] = {"iss.meta": "off"}
        if start:
            params["from"] = str(start)
        if end:
            params["till"] = str(end)
        url = f"{MOEX_ISS}/history/engines/stock/markets/bonds/boards/{board}/securities/{symbol}.json"

        def fetch():
            payload = _iss_all_pages(self.fetcher, url, params, "history")
            return parse_moex_iss_ofz_yields(
                payload,
                symbol=symbol,
                retrieved_at=self._now().to_pydatetime(),
                board=board,
                yield_column=yield_column,
            )

        return _cached_points(
            self, f"ofz-yields:{board}:{yield_column}:{symbol}:{start}:{end}", fetch
        )


class CbrAdapter(Adapter):
    """Paced CBR daily fixing adapter for USD/RUB and CNY/RUB."""

    source = "cbr"
    min_interval = CBR_MIN_INTERVAL
    cache_ttl = 24 * 3600.0

    def __init__(self, fetcher: HttpFetcher | None = None, *args: Any, **kwargs: Any) -> None:
        if fetcher is not None:
            super().__init__(fetcher, *args, **kwargs)
        else:
            super().__init__(HttpFetcher(min_interval=self.min_interval), *args, **kwargs)

    def daily_fixings(
        self,
        day: date,
        *,
        valid_until: datetime | None = None,
    ) -> tuple[list[PricePoint], dict[str, Any]]:
        def fetch():
            response = self.fetcher.get(CBR_DAILY, params={"date_req": day.strftime("%d/%m/%Y")})
            last_modified = response.headers.get("Last-Modified")
            try:
                publication = (
                    utc(pd.Timestamp(last_modified)).to_pydatetime() if last_modified else None
                )
            except (TypeError, ValueError):
                publication = None
            points, manifest = parse_cbr_xml(
                response.content,
                retrieved_at=self._now().to_pydatetime(),
                valid_until=valid_until,
                published_at=publication,
            )
            effective = points[0].as_of.astimezone(ZoneInfo("Europe/Moscow")).date()
            if effective != day:
                raise MarketDataError(
                    f"CBR response effective date {effective} differs from requested {day}"
                )
            return points, manifest

        return _cached_points(self, f"daily:{day}:{valid_until}", fetch)

    def history(
        self, start: date, end: date, *, effective_intervals: dict[date, datetime]
    ) -> tuple[list[PricePoint], dict[str, Any]]:
        """Fetch explicit CBR daily dates; callers provide each interval end from later fixing dates."""
        if end < start:
            raise ValueError("end must not precede start")
        points: list[PricePoint] = []
        manifests: list[dict[str, Any]] = []
        effective_days = sorted(day for day in effective_intervals if start <= day <= end)
        for current in effective_days:
            points_for_day, manifest = self.daily_fixings(
                current, valid_until=effective_intervals[current]
            )
            points.extend(points_for_day)
            manifests.append(manifest)
        return points, {
            "provider": "cbr",
            "range": [start.isoformat(), end.isoformat()],
            "interval_source": "caller-provided effective_intervals keyed by CBR effective date",
            "days": manifests,
        }


def _immutable_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Reject opaque non-JSON metadata before creating a persistent vintage."""
    import json

    return json.loads(json.dumps(manifest, sort_keys=True, default=str))


def calendar_manifest(points: list[PricePoint]) -> dict[str, Any]:
    """Describe Q3a calendar checks without extrapolating its bounded snapshot."""
    from mi.labels.calendars import MOEX_2026, US_2025_2026

    calendars = {"MOEX": MOEX_2026, "US": US_2025_2026}
    certified = 0
    unsupported: set[str] = set()
    rejected: list[str] = []
    used = set()
    for point in points:
        if point.basis != "main_open" or point.session != "main":
            continue
        calendar = calendars[point.market]
        used.add(point.market)
        local = point.as_of.astimezone(ZoneInfo(calendar.timezone))
        if not calendar.start <= local.date() <= calendar.end:
            unsupported.add(local.date().isoformat())
        elif point.as_of not in calendar.opens:
            rejected.append(f"{point.symbol}:{local.isoformat()}")
        else:
            certified += 1
    if rejected:
        raise ValueError(
            f"main_open points do not match Q3a {', '.join(sorted(used))} sessions: {', '.join(rejected[:5])}"
        )
    return {
        # Retain the original Q3b MOEX summary for existing consumers.
        "calendar": MOEX_2026.name,
        "calendar_version": MOEX_2026.version,
        "calendar_timezone": MOEX_2026.timezone,
        "calendar_coverage": [MOEX_2026.start.isoformat(), MOEX_2026.end.isoformat()],
        "calendars": [
            {
                "name": calendars[name].name,
                "version": calendars[name].version,
                "timezone": calendars[name].timezone,
                "coverage": [calendars[name].start.isoformat(), calendars[name].end.isoformat()],
            }
            for name in sorted(used)
        ],
        "calendar_scope": "main_open points only; no OFZ bond-session calendar is certified",
        "certified_main_open_points_within_calendar": certified,
        "unsupported_history_dates": sorted(unsupported),
        "unsupported_history_rule": "no session extrapolation; Q3a must return calendar_out_of_range",
    }


def adjustment_manifest(points: list[PricePoint]) -> dict[str, Any]:
    adjusted = [point for point in points if point.field == "adjusted_open"]
    factors = [point.adjustment_factor for point in adjusted]
    factor_rows = [
        {
            "symbol": point.symbol,
            "as_of": point.as_of.astimezone(UTC).isoformat(),
            "known_at": point.known_at.astimezone(UTC).isoformat(),
            "factor": point.adjustment_factor,
            "vendor": point.adjustment_vendor,
            "method": point.adjustment_method,
            "cash_dividends_adjusted": point.cash_dividends_adjusted,
            "corporate_action_coverage": point.corporate_action_coverage,
            "adjustment_limitations": point.adjustment_limitations,
        }
        for point in sorted(adjusted, key=lambda row: (row.symbol, row.as_of, row.known_at))
    ]
    factor_digest = hashlib.sha256(
        json.dumps(factor_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "adjustment_provenance": [
            {
                "vendor": vendor,
                "method": method,
                "cash_dividends_adjusted": dividends_adjusted,
                "corporate_action_coverage": coverage,
                "adjustment_limitations": limitations,
            }
            for vendor, method, dividends_adjusted, coverage, limitations in sorted(
                {
                    (
                        point.adjustment_vendor,
                        point.adjustment_method,
                        point.cash_dividends_adjusted,
                        point.corporate_action_coverage,
                        point.adjustment_limitations,
                    )
                    for point in adjusted
                    if point.adjustment_vendor and point.adjustment_method
                },
                key=lambda row: tuple("" if item is None else str(item) for item in row),
            )
        ],
        "adjusted_open_factor_count": len(factors),
        "adjusted_open_factor_range": [min(factors), max(factors)] if factors else None,
        "adjusted_open_factor_sha256": factor_digest,
        "adjusted_open_factor_storage": "prices rows for this vintage_id where field=adjusted_open",
        "asset_types": sorted({point.asset_type for point in points if point.asset_type}),
    }


def pointset_manifest(points: list[PricePoint]) -> dict[str, Any]:
    rows = []
    for point in sorted(points, key=lambda row: (row.symbol, row.field, row.as_of, row.known_at)):
        item = asdict(point)
        for name in ("as_of", "known_at", "published_at", "valid_until"):
            if item[name] is not None:
                item[name] = item[name].astimezone(UTC).isoformat()
        rows.append(item)
    digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    return {"price_point_count": len(rows), "price_points_sha256": digest}


def persist_prices(
    session: Session,
    points: list[PricePoint],
    vintage: PriceVintageInput,
    *,
    vendor: str | None = None,
) -> int:
    """Append one immutable source manifest and its bitemporal price points."""
    cutoff = _aware_utc(vintage.cutoff, "price vintage cutoff")
    for point in points:
        if _aware_utc(point.known_at, "known_at") > cutoff:
            raise ValueError("price point known_at cannot be later than its vintage cutoff")
    manifest = _immutable_manifest(
        {
            **vintage.manifest,
            **calendar_manifest(points),
            **adjustment_manifest(points),
            **pointset_manifest(points),
        }
    )
    existing = session.get(PriceVintage, vintage.id)
    if existing is not None:
        if (
            existing.source != vintage.source
            or utc(existing.cutoff) != cutoff
            or existing.manifest != manifest
        ):
            raise ValueError("price vintage ID already exists with different immutable inputs")
    else:
        session.add(
            PriceVintage(
                id=vintage.id, source=vintage.source, cutoff=vintage.cutoff, manifest=manifest
            )
        )
        session.flush()
    rows = [
        {
            "vendor": vendor or vintage.source,
            "symbol": point.symbol,
            "field": point.field,
            "as_of": point.as_of,
            "known_at": point.known_at,
            "value": point.value,
            "currency": point.currency,
            "vintage_id": vintage.id,
            "basis": point.basis,
            "session": point.session,
            "published_at": point.published_at,
            "valid_until": point.valid_until,
            "unit": point.unit,
            "adjustment_factor": point.adjustment_factor,
        }
        for point in points
    ]
    if not rows:
        return 0
    keys = [
        (
            row["vendor"],
            row["symbol"],
            row["field"],
            row["as_of"],
            row["known_at"],
            row["vintage_id"],
        )
        for row in rows
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate price point revision in one price vintage")
    for key in keys:
        if session.get(Price, key) is not None:
            raise ValueError("duplicate price point revision already exists in this vintage")
    session.add_all(Price(**row) for row in rows)
    session.flush()
    return len(rows)


def record_backfill_range(
    session: Session,
    *,
    source_key: str,
    points: list[PricePoint],
    manifest: dict[str, Any],
    completed_at: datetime,
) -> BackfillRange | None:
    """Record the completed Q3b source window in the shared resumable backfill table."""
    if not points:
        return None
    completed_at = _aware_utc(completed_at, "completed_at")
    normalized = re.sub(r"[^a-z0-9-]+", "-", source_key.lower()).strip("-") or "source"
    slug_hash = hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:10]
    slug = f"q3b-{normalized[:45].strip('-')}-{slug_hash}"
    session.execute(
        pg_insert(Source)
        .values(
            slug=slug,
            name=f"Q3b market data: {source_key}",
            source_type="marketdata",
            license_class="public",
            enabled=False,
            notes="Read-only price loader checkpoint identity.",
            config={"marketdata_source": source_key},
        )
        .on_conflict_do_nothing(index_elements=[Source.slug])
    )
    source = session.scalar(select(Source).where(Source.slug == slug))
    if source is None:
        raise RuntimeError(f"failed to resolve Q3b checkpoint source {slug}")
    days = [point.as_of.astimezone(ZoneInfo("Europe/Moscow")).date() for point in points]
    first, last = min(days), max(days)
    digest = pointset_manifest(points)["price_points_sha256"]
    statement = (
        pg_insert(BackfillRange)
        .values(
            source_id=source.id,
            date_from=first,
            date_to=last,
            state="done",
            input_manifest={
                "kind": "marketdata_price_load",
                "source_key": source_key,
                "point_count": len(points),
                "price_points_sha256": digest,
                "provider_manifest": manifest,
            },
            started_at=completed_at,
            completed_at=completed_at,
        )
        .on_conflict_do_nothing(constraint="uq_backfill_source_range")
    )
    session.execute(statement)
    checkpoint = session.scalar(
        select(BackfillRange)
        .where(
            BackfillRange.source_id == source.id,
            BackfillRange.date_from == first,
            BackfillRange.date_to == last,
        )
        .with_for_update()
    )
    if checkpoint is None:
        raise RuntimeError("failed to record Q3b price backfill range")
    checkpoint.state = "done"
    checkpoint.input_manifest = {
        "kind": "marketdata_price_load",
        "source_key": source_key,
        "point_count": len(points),
        "price_points_sha256": digest,
        "provider_manifest": manifest,
    }
    checkpoint.started_at = completed_at
    checkpoint.completed_at = completed_at
    return checkpoint


def latest_known_points(
    session: Session,
    *,
    vendor: str,
    symbol: str,
    field: str,
    vintage_id: uuid.UUID,
    cutoff: datetime,
) -> list[Price]:
    """Select bitemporal versions known by cutoff through shared ``as_known_at`` semantics."""
    from mi.marketdata.bitemporal import as_known_at

    vintage = session.get(PriceVintage, vintage_id)
    if vintage is None:
        raise ValueError(f"unknown price vintage {vintage_id}")
    cutoff = min(_aware_utc(cutoff, "cutoff"), utc(vintage.cutoff)).astimezone(UTC)
    rows = list(
        session.scalars(
            select(Price).where(
                Price.vendor == vendor,
                Price.symbol == symbol,
                Price.field == field,
                Price.vintage_id == vintage_id,
                Price.known_at <= cutoff,
            )
        )
    )
    if not rows:
        return []
    frame = pd.DataFrame(
        [
            {
                "series_id": f"{row.vendor}:{row.symbol}:{row.field}",
                "as_of": row.as_of,
                "value": row.value,
                "known_at": row.known_at,
                "source": row.vendor,
                "_row": row,
            }
            for row in rows
        ]
    )
    return list(as_known_at(frame, cutoff)["_row"])


def prices_for_binding(
    session: Session,
    binding: SeriesBinding,
    *,
    as_of: date,
    vintage_id: uuid.UUID,
    cutoff: datetime,
) -> list[Price]:
    """Read points through an existing dated ``SeriesBinding`` contract."""
    if binding.valid_from is not None and as_of < binding.valid_from:
        return []
    if binding.valid_to is not None and as_of > binding.valid_to:
        return []
    return latest_known_points(
        session,
        vendor=binding.vendor,
        symbol=binding.symbol,
        field=binding.calc,
        vintage_id=vintage_id,
        cutoff=cutoff,
    )


def vintage_points(session: Session, vintage_id: uuid.UUID) -> tuple[PriceVintage, list[Price]]:
    """Read one complete immutable vintage, retaining revisions for Q3a sampling.

    In particular, CBR sampling must see earlier revisions when a later revision was
    published after the sampling instant. Do not pre-collapse those intervals.
    """
    vintage = session.get(PriceVintage, vintage_id)
    if vintage is None:
        raise ValueError(f"unknown price vintage {vintage_id}")
    if not vintage.manifest.get("price_points_sha256"):
        raise ValueError("price vintage must have an immutable Q3b source manifest")
    rows = list(session.scalars(select(Price).where(Price.vintage_id == vintage_id)))
    if len(rows) != vintage.manifest["price_point_count"]:
        raise ValueError("price vintage no longer matches its immutable source manifest")
    return vintage, rows
