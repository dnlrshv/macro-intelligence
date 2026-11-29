"""Loader inputs required by Q3c's global and yield measurements."""

from datetime import UTC, datetime

import pytest

from mi.labels.calendars import US_2025_2026
from mi.marketdata.q3b import PricePoint, calendar_manifest, parse_export_rows


def test_us_main_opens_use_existing_versioned_us_calendar():
    point = PricePoint(
        "SPX",
        "open",
        US_2025_2026.opens[300],
        6000,
        datetime(2026, 12, 31, tzinfo=UTC),
        basis="main_open",
        session="main",
        asset_type="index",
        market="US",
    )
    manifest = calendar_manifest([point])
    assert manifest["calendars"][0]["version"] == US_2025_2026.version
    with pytest.raises(ValueError, match="sessions"):
        calendar_manifest(
            [
                PricePoint(
                    "SPX",
                    "open",
                    datetime(2026, 1, 19, 14, 30, tzinfo=UTC),
                    6000,
                    point.known_at,
                    basis="main_open",
                    session="main",
                    asset_type="index",
                    market="US",
                )
            ]
        )


def test_yield_main_open_and_market_roundtrip_through_export_parser():
    points, _ = parse_export_rows(
        [
            {
                "symbol": "UST10y",
                "field": "yield",
                "as_of": "2026-03-10",
                "value": -0.2,
                "basis": "main_open",
                "session": "main",
                "asset_type": "yield",
                "unit": "percentage_points",
                "market": "US",
            }
        ],
        imported_at=datetime(2026, 3, 11, tzinfo=UTC),
    )
    assert points[0].as_of == datetime(2026, 3, 10, 13, 30, tzinfo=UTC)
    assert points[0].market == "US"
    calendar_manifest(points)
