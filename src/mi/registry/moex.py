"""MOEX ISS reference-universe builder and CSV reader.

The CSV is a versioned registry input, not a runtime cache. Live refreshes are an
explicit maintainer action; production only reads the checked-in snapshot.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import date
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx

from mi.core.guard import DataRootError, check_data_root

ISS_BASE = "https://iss.moex.com/iss/"
# This market endpoint is MOEX's reference list for securities on the shares
# market. It returns one row per board, so symbols must be deduplicated. Its
# response is currently smaller than one page, but we still page by offset for
# future growth and for fixture parity with ISS endpoints that honor `start`.
ISS_REFERENCE_ENDPOINTS = ("engines/stock/markets/shares/securities.json",)
ISS_PAGE_SIZE = 100
ISS_RETRIES = 4
ISS_STOCK_TYPES = {"1": "common_share", "2": "preferred_share", "D": "depositary_receipt"}
CSV_FIELDS = (
    "target_id",
    "symbol",
    "name",
    "shortname",
    "isin",
    "type",
    "primary_board",
    "status",
    "valid_from",
    "valid_to",
    "aliases",
)
DEFAULT_CSV = Path(__file__).resolve().parents[3] / "registry" / "moex_securities.csv"


def _normalize_status(status: str) -> str:
    value = status.strip()
    canonical = value.casefold()
    return {"a": "active", "n": "not_traded"}.get(
        canonical,
        canonical if canonical in {"active", "not_traded", "renamed", "delisted"} else value,
    )


def validate_refresh_destination(path: Path | str) -> Path:
    """Allow writes to the tracked snapshot or inside the guarded data root."""
    destination = Path(path)
    tracked_source = destination.resolve() == DEFAULT_CSV.resolve() and not DEFAULT_CSV.is_symlink()
    if not tracked_source:
        data_root = check_data_root()
        if not destination.resolve().is_relative_to(data_root):
            raise DataRootError(f"MOEX refresh output must be inside MI_DATA_ROOT ({data_root})")
    return destination


def _block(payload: Mapping[str, Any], name: str) -> tuple[list[str], list[list[Any]]]:
    if not isinstance(payload, Mapping):
        raise ValueError("MOEX ISS response must be a JSON object")
    block = payload.get(name)
    if not isinstance(block, Mapping):
        raise ValueError(f"MOEX ISS response is missing the {name!r} block")
    columns = block.get("columns")
    data = block.get("data")
    if (
        not isinstance(columns, list)
        or not all(isinstance(column, str) for column in columns)
        or not isinstance(data, list)
        or not all(isinstance(row, list) for row in data)
    ):
        raise ValueError(f"MOEX ISS response has a malformed {name!r} block")
    return list(columns), list(data)


def _rows(payload: Mapping[str, Any]) -> list[dict[str, str]]:
    sec_cols, securities = _block(payload, "securities")
    if "SECID" not in sec_cols:
        raise ValueError("MOEX ISS securities block is missing the 'SECID' column")
    if any(len(raw) != len(sec_cols) for raw in securities):
        raise ValueError("MOEX ISS securities block contains a row with the wrong column count")
    result = []
    for raw in securities:
        item = dict(zip(sec_cols, raw, strict=False))
        symbol = str(item.get("SECID") or "").strip()
        if not symbol:
            continue
        sec_type = str(item.get("SECTYPE") or "").strip()
        instrument_type = str(item.get("TYPE") or "").strip().casefold()
        if sec_type:
            if sec_type not in ISS_STOCK_TYPES:
                continue
            instrument_type = ISS_STOCK_TYPES[sec_type]
        elif instrument_type and not any(
            marker in instrument_type for marker in ("share", "stock", "акц", "депозитар")
        ):
            continue
        result.append(
            {
                "target_id": f"EQ.MOEX.{symbol}",
                "symbol": symbol,
                "name": str(
                    item.get("NAME") or item.get("SECNAME") or item.get("SHORTNAME") or ""
                ).strip(),
                "shortname": str(item.get("SHORTNAME") or "").strip(),
                "isin": str(item.get("ISIN") or "").strip(),
                "type": instrument_type or str(item.get("TYPE") or item.get("GROUP") or "").strip(),
                "primary_board": str(item.get("PRIMARYBOARDID") or "").strip(),
                "status": _normalize_status(str(item.get("STATUS") or "")),
                "valid_from": "",
                "valid_to": "",
                "aliases": str(item.get("SHORTNAME") or "").strip(),
            }
        )
    return result


def fetch_moex_reference(
    *,
    client: httpx.Client | None = None,
    get_json: Callable[[str], Mapping[str, Any]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, str]]:
    """Fetch public securities reference blocks; ``get_json`` supports fixture tests."""
    owned = client is None and get_json is None
    client = client or httpx.Client(timeout=30, headers={"User-Agent": "mi-registry-builder/1"})
    try:

        def fetch(url: str) -> Mapping[str, Any]:
            error: Exception | None = None
            for attempt in range(ISS_RETRIES):
                try:
                    if get_json is not None:
                        return get_json(url)
                    response = client.get(url)
                    response.raise_for_status()
                    return response.json()
                except (httpx.HTTPError, ValueError) as exc:
                    error = exc
                    if attempt + 1 < ISS_RETRIES:
                        sleep(0.5 * (2**attempt))
            assert error is not None
            raise error

        found: dict[str, dict[str, str]] = {}
        for endpoint in ISS_REFERENCE_ENDPOINTS:
            start = 0
            seen_pages: set[tuple[tuple[str, ...], ...]] = set()
            while True:
                url = urljoin(ISS_BASE, endpoint) + (
                    f"?iss.meta=off&iss.only=securities&limit={ISS_PAGE_SIZE}&start={start}"
                )
                data = fetch(url)
                raw_rows = _block(data, "securities")[1]
                raw_page_size = len(raw_rows)
                signature = tuple(tuple(str(value) for value in row) for row in raw_rows)
                repeated_page = signature in seen_pages
                seen_pages.add(signature)
                page = _rows(data)
                for row in page:
                    found.setdefault(row["symbol"], row)
                # Some ISS reference endpoints return the complete block and
                # ignore offsets. Stop when a page adds no new symbols.
                if raw_page_size < ISS_PAGE_SIZE or repeated_page:
                    break
                start += raw_page_size
        return [found[key] for key in sorted(found)]
    finally:
        if owned:
            client.close()


def write_csv(rows: Iterable[Mapping[str, str]], path: Path | str = DEFAULT_CSV) -> Path:
    """Write the checked-in reference snapshot deterministically."""
    destination = validate_refresh_destination(path)
    normalized = sorted(
        ({field: str(row.get(field, "")).strip() for field in CSV_FIELDS} for row in rows),
        key=lambda row: (row["symbol"], row["valid_from"]),
    )
    for row in normalized:
        row["status"] = _normalize_status(row["status"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(normalized)
    return destination


def merge_reference_rows(
    fetched: Iterable[Mapping[str, str]], curated: Iterable[Mapping[str, str]]
) -> list[dict[str, str]]:
    """Refresh live labels while retaining reviewed IDs, aliases, and historical symbols."""
    previous = {
        (row["symbol"], row.get("valid_from", "")): {
            field: str(row.get(field, "")).strip() for field in CSV_FIELDS
        }
        for row in curated
    }
    for row in previous.values():
        row["status"] = _normalize_status(row["status"])
    merged: dict[tuple[str, str], dict[str, str]] = {}
    for row in fetched:
        current = {field: str(row.get(field, "")).strip() for field in CSV_FIELDS}
        current["status"] = _normalize_status(current["status"])
        # A symbol can span multiple instruments (TCSG GDR -> ordinary share).
        # Refresh its latest window without collapsing the earlier identities.
        latest_key = max(
            (key for key in previous if key[0] == current["symbol"]),
            key=lambda key: key[1],
            default=None,
        )
        old = previous.pop(latest_key) if latest_key is not None else None
        if old:
            current["target_id"] = old["target_id"] or current["target_id"]
            current["valid_from"] = old["valid_from"] or current["valid_from"]
            current["valid_to"] = old["valid_to"] or current["valid_to"]
            if old["status"] in {"renamed", "delisted"} or old["valid_to"]:
                current["status"] = old["status"] or current["status"]
                # Closed windows describe the reviewed historical instrument,
                # even if ISS later reuses the symbol for a different security.
                current["isin"] = old["isin"]
                current["type"] = old["type"]
            else:
                current["status"] = current["status"] or old["status"]
            aliases = [
                *old["aliases"].split(";"),
                *current["aliases"].split(";"),
                *(old[field] for field in ("name", "shortname") if old[field] != current[field]),
            ]
            current["aliases"] = ";".join(dict.fromkeys(a.strip() for a in aliases if a.strip()))
        merged[(current["symbol"], current["valid_from"])] = current
    merged.update(previous)
    return [merged[symbol] for symbol in sorted(merged)]


def read_csv(path: Traversable | str = DEFAULT_CSV) -> list[dict[str, str]]:
    if isinstance(path, str):
        path = Path(path)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError(f"{path}: unexpected MOEX CSV columns")
        rows = list(reader)
    if any(not row["symbol"] or not row["name"] for row in rows):
        raise ValueError(f"{path}: every MOEX row requires symbol and name")
    windows: dict[str, list[tuple[date, date]]] = {}
    for row in rows:
        row["status"] = _normalize_status(row["status"])
        start = date.fromisoformat(row["valid_from"]) if row["valid_from"] else date.min
        end = date.fromisoformat(row["valid_to"]) if row["valid_to"] else date.max
        if end < start:
            raise ValueError(f"{path}: reversed MOEX validity window for {row['symbol']}")
        previous = windows.setdefault(row["symbol"], [])
        if any(start <= old_end and old_start <= end for old_start, old_end in previous):
            raise ValueError(f"{path}: overlapping MOEX validity windows for {row['symbol']}")
        previous.append((start, end))
    return rows


def coverage_report(path: Path | str = DEFAULT_CSV) -> dict[str, Any]:
    """Observable seed coverage, with renamed/delisted symbols counted explicitly."""
    rows = read_csv(path)
    required = ("YNDX", "YDEX", "TCSG", "T", "POLY")
    by_symbol = {row["symbol"]: row for row in sorted(rows, key=lambda row: row["valid_from"])}
    required_rows = {
        symbol: {
            "present": symbol in by_symbol,
            "status": by_symbol.get(symbol, {}).get("status", ""),
            "valid_from": by_symbol.get(symbol, {}).get("valid_from", ""),
            "valid_to": by_symbol.get(symbol, {}).get("valid_to", ""),
            "target_id": by_symbol.get(symbol, {}).get("target_id", ""),
        }
        for symbol in required
    }
    return {
        "securities": len(rows),
        "open_bindings": sum(not row["valid_to"] for row in rows),
        "dated_or_delisted": sum(bool(row["valid_from"] or row["valid_to"]) for row in rows),
        "delisted_or_renamed": sum(row["status"] in {"delisted", "renamed"} for row in rows),
        "status_counts": {
            status: sum(row["status"] == status for row in rows)
            for status in sorted({row["status"] for row in rows if row["status"]})
        },
        "required_symbols": required_rows,
    }
