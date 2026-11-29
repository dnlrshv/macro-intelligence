"""Offline Q6 gate over supplied legacy data; never opens a trading-bot checkout."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from mi.tb_feed.snapshot import _utc, read_snapshot


def parity_report(directory: Path, reference: Path, *, start: date, end: date) -> dict[str, Any]:
    """Reference columns: kind ('news'/'disclosure'), key, day (date32), available_at (UTC).

    News key is news_unified's id (MI meta.external_id); disclosure key is the legacy
    article id preserved in meta. A per-ticker disclosure is one legacy sighting.
    """
    if end < start:
        raise ValueError("end precedes start")
    old: dict[tuple[str, date], dict[str, datetime]] = defaultdict(dict)
    new: dict[tuple[str, date], dict[str, datetime]] = defaultdict(dict)
    duplicates = []

    def add(index, kind, day, key, available):
        if (
            kind not in {"news", "disclosure"}
            or not isinstance(day, date)
            or isinstance(day, datetime)
        ):
            raise ValueError("reference requires news/disclosure kind and date32 day")
        if not isinstance(key, str) or not key:
            raise ValueError("reference requires a non-empty string key")
        if not isinstance(available, datetime):
            raise ValueError("reference requires timezone-aware availability")
        available = _utc(available)
        if not start <= day <= end:
            return
        cell = index[kind, day]
        if key in cell:
            duplicates.append({"kind": kind, "day": day.isoformat(), "key": key})
        cell[key] = max(cell.get(key, available), available)

    reference_table = pq.read_table(reference)
    if set(reference_table.column_names) != {"kind", "key", "day", "available_at"}:
        raise ValueError("reference columns must be kind, key, day, available_at")
    for row in reference_table.to_pylist():
        add(old, row["kind"], row["day"], row["key"], row["available_at"])
    undated = []
    for row in read_snapshot(directory)["documents"]:
        doc = json.loads(row["payload"])
        published = doc.get("published_at")
        if not published:
            undated.append(row["id"])
            continue
        day = _utc(datetime.fromisoformat(published)).date()
        meta = doc.get("meta", {})
        kind = "disclosure" if doc.get("doc_type") == "disclosure" else "news"
        keys = (
            list((meta.get("legacy_article_ids_by_ticker") or {}).values())
            if kind == "disclosure"
            else [meta.get("external_id")]
        )
        for key in keys or [None]:
            add(new, kind, day, str(key) if key else f"unmapped:{row['id']}", row["available_at"])
    cells = []
    for kind, day in sorted(old.keys() | new.keys()):
        before, after = old[kind, day], new[kind, day]
        shared = before.keys() & after.keys()
        cells.append(
            {
                "kind": kind,
                "day": day.isoformat(),
                "legacy_count": len(before),
                "mi_count": len(after),
                "missing": sorted(before.keys() - after.keys()),
                "extra": sorted(after.keys() - before.keys()),
                "later_available": sorted(key for key in shared if after[key] > before[key]),
            }
        )
    passed = (
        bool(old)
        and not duplicates
        and not undated
        and all(
            cell["legacy_count"] == cell["mi_count"]
            and not cell["missing"]
            and not cell["extra"]
            and not cell["later_available"]
            for cell in cells
        )
    )
    return {
        "passed": passed,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "cells": cells,
        "duplicates": duplicates,
        "undated_document_ids": undated,
    }
