"""A unit clock's optional final field must leave complete calendars visible."""

import pandas as pd
import pytest

from mi.scoring import DirectionForecast, first_print
from mi.scoring.timestamps import parse_timestamp, to_utc, utc_instant

UNIT_CLOCKS = [
    ("10h", "10:00"),
    ("30m", "00:30"),
    ("30s", "00:00:30"),
    ("30minutes15seconds", "00:30:15"),
]
APIS = ["column", "scalar", "forecast", "first_print"]


def _assert_timestamp(api, text, expected):
    utc = expected.tz_localize("UTC") if expected.tz is None else expected.tz_convert("UTC")
    if api == "column":
        assert to_utc(pd.Series([text], name="made_at")).iloc[0] == utc
    elif api == "scalar":
        actual = parse_timestamp(text, "made_at")
        assert actual == expected
        assert actual.tz == expected.tz
        assert utc_instant(text, "made_at") == utc
    elif api == "forecast":
        forecast = DirectionForecast("call", "a", "spx", text, 1, horizon=1)
        assert forecast.made_at == text
    else:
        vintages = pd.DataFrame({"period": ["Q1"], "known_at": [text], "value": [1.0]})
        value, actual = first_print(vintages, "Q1")
        assert value == 1.0
        assert actual == expected
        assert actual.tz == expected.tz


@pytest.mark.parametrize(("clock", "time"), UNIT_CLOCKS)
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("year", ["2020", "20"])
def test_unit_clock_preserves_following_named_calendar_day(clock, time, api, year):
    text = f"{clock} 2 Jan {year}"
    _assert_timestamp(api, text, pd.Timestamp(f"2020-01-02 {time}"))


@pytest.mark.parametrize(
    ("clock", "time"),
    [("10h", "10:00"), ("10h30", "10:30"), ("10h00m30", "10:00:30"), ("00h30m", "00:30")],
)
@pytest.mark.parametrize("zone", ["+0100", "-0200"])
@pytest.mark.parametrize(
    "form",
    [
        "{clock} {date} {zone}",
        "{clock} {zone} {date}",
        "{date} {clock} {zone}",
        "{clock} 2020 Jan 2 {zone}",
    ],
)
def test_named_calendar_and_zone_remain_separate_in_each_position(clock, time, zone, form):
    # Include an hour field: pandas does not treat zones on minute/second-only clocks as offsets.
    text = form.format(clock=clock, date="2 Jan 2020", zone=zone)
    expected = pd.Timestamp(f"2020-01-02 {time}{zone}")
    for api in APIS:
        _assert_timestamp(api, text, expected)


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
@pytest.mark.parametrize(
    ("anchor", "date"), [("13/01/2020", "2020-01-02"), ("01/13/2020", "2020-02-01")]
)
@pytest.mark.parametrize(("clock", "time"), [("10h", "10:00"), ("10h30", "10:30")])
@pytest.mark.parametrize("calendar", ["02 01 20", "02 01 2020", "02 / 01 20"])
@pytest.mark.parametrize("zone", ["", " +0100"])
def test_numeric_calendar_after_unit_clock_keeps_column_order(
    dtype, anchor, date, clock, time, calendar, zone
):
    dates = pd.Series(
        [anchor, f"{clock} {calendar}{zone}"], name="made_at", dtype=dtype, index=[4, 4]
    )
    expected_at = pd.Timestamp(f"{date} {time}{zone.strip()}")
    expected_at = (
        expected_at.tz_localize("UTC") if expected_at.tz is None else expected_at.tz_convert("UTC")
    )
    expected = pd.Series(
        [pd.Timestamp("2020-01-13", tz="UTC"), expected_at], index=dates.index, name=dates.name
    )
    pd.testing.assert_series_equal(to_utc(dates), expected)


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
@pytest.mark.parametrize(
    ("calendar", "expected", "conflict"),
    [("13 01 20", "2020-01-02", "01/13/2020"), ("01 13 20", "2020-02-01", "13/01/2020")],
)
def test_numeric_calendar_after_unit_clock_establishes_and_enforces_order(
    dtype, calendar, expected, conflict
):
    text = f"10h {calendar}"
    dates = pd.Series([text, "02/01/2020"], name="made_at", dtype=dtype)
    assert to_utc(dates).iloc[1] == pd.Timestamp(expected, tz="UTC")
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        to_utc(pd.Series([conflict, text], name="made_at", dtype=dtype))


@pytest.mark.parametrize(("clock", "_time"), UNIT_CLOCKS)
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("zone", ["", " +0100", " -0200"])
def test_unit_clocks_still_require_a_calendar_year(clock, _time, api, zone):
    text = f"{clock} 2 Jan{zone}"
    name = "known_at" if api == "first_print" else "made_at"
    with pytest.raises(ValueError, match=rf"^{name} .*cannot read"):
        _assert_timestamp(api, text, pd.Timestamp("2020-01-02"))
