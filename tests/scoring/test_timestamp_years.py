"""Two-digit calendar years have a fixed century in every scoring parser path."""

import pandas as pd
import pytest
from dateutil.parser import parserinfo

from mi.scoring.timestamps import (
    parse_timestamp,
    parse_timestamps,
    to_utc,
    utc_instant,
    validate_timestamp,
)


@pytest.mark.parametrize(
    ("form", "clock"),
    [
        ("Jan 2 {year}", "00:00"),
        ("2 January {year}", "00:00"),
        ("2nd-Jan-{year}", "00:00"),
        ("Jan 2 10:00:30.123456 {year} +0100", "10:00:30.123456+01:00"),
        ("10h30 Jan 2 {year} +0100", "10:30+01:00"),
        ("{year} Jan 2", "00:00"),
        ("Jan {year} 2", "00:00"),
        ("02/01/{year}", "00:00"),
        ("02.01-{year}", "00:00"),
        ("02 / 01  {year}", "00:00"),
        ("02nd/01/{year}", "00:00"),
        ("10h30 02 / 01  {year} +0100", "10:30+01:00"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_all_two_digit_years_have_a_fixed_century(form, clock, reverse):
    years = list(range(100))
    if reverse:
        years.reverse()
    # A four-digit anchor fixes numeric order and exercises mixed/full-year format fallback.
    texts = ["13/01/2020", *(form.format(year=f"{year:02d}") for year in years)]
    dates = pd.Series(texts, index=[4] * len(texts), name="made_at")
    expected = pd.Series(
        [
            pd.Timestamp("2020-01-13"),
            *(pd.Timestamp(f"{2000 + year}-01-02 {clock}") for year in years),
        ],
        index=dates.index,
        name=dates.name,
        dtype=object,
    )
    pd.testing.assert_series_equal(parse_timestamps(dates), expected)
    pd.testing.assert_series_equal(to_utc(dates), pd.to_datetime(expected, utc=True))


@pytest.mark.parametrize("year", [0, 1, 19, 20, 49, 50, 68, 69, 74, 75, 76, 99])
@pytest.mark.parametrize("form", ["Jan 2 {year}", "2nd-Jan-{year}", "01/02/{year}"])
def test_scalar_two_digit_years_preserve_exact_instants(year, form):
    text = form.format(year=f"{year:02d}") + " 10:30:15.123456 -0200"
    expected = pd.Timestamp(year=2000 + year, month=1, day=2, hour=10, minute=30, second=15)
    expected = (expected + pd.Timedelta(microseconds=123456)).tz_localize("Etc/GMT+2")
    validate_timestamp(text, "made_at")
    actual = parse_timestamp(text, "made_at")
    assert actual == expected
    assert actual.utcoffset() == expected.utcoffset()
    assert utc_instant(text, "made_at") == expected.tz_convert("UTC")


@pytest.mark.parametrize("clock_year", [1900, 1970, 2026, 2050, 2099, 2150])
def test_two_digit_years_ignore_the_execution_year_and_format_path(monkeypatch, clock_year):
    original = parserinfo.convertyear

    def convertyear(self, year, century_specified=False):
        # Simulate dateutil's moving 100-year window, including already-created parser instances.
        simulated = parserinfo()
        simulated._year = clock_year
        simulated._century = clock_year // 100 * 100
        return original(simulated, year, century_specified)

    monkeypatch.setattr(parserinfo, "convertyear", convertyear)
    for year in [0, 19, 49, 50, 68, 69, 75, 76, 99]:
        at = pd.Timestamp(year=2000 + year, month=1, day=13)
        for date in [f"Jan 13 {year:02d}", f"13/01/{year:02d}"]:
            # Leading clock uses mixed parsing; a trailing clock can use an inferred format.
            for text in [f"10:00 {date} +0100", f"{date} 10:00 +0100"]:
                expected = (at + pd.Timedelta(hours=10)).tz_localize("Etc/GMT-1")
                assert parse_timestamp(text, "made_at") == expected
                for anchor in ["13/01/2020", "13/01/20"]:
                    dates = pd.Series([anchor, text], name="made_at")
                    assert to_utc(dates).iloc[1] == expected.tz_convert("UTC")
    for text in ["Feb 29 00", "29/02/00", "29/02 -00"]:
        assert utc_instant(text, "made_at") == pd.Timestamp("2000-02-29", tz="UTC")


@pytest.mark.parametrize("text", ["Feb 29 00", "29th February 00", "29/02/00"])
def test_two_digit_leap_year_is_expanded_before_calendar_validation(text):
    assert utc_instant(text, "made_at") == pd.Timestamp("2000-02-29", tz="UTC")


@pytest.mark.parametrize("text", ["Jan 2 1969", "Jan 2 1999", "02/01/1969", "02/01/1999"])
def test_explicit_four_digit_years_keep_their_century(text):
    year = int(text[-4:])
    expected = pd.Timestamp(year=year, month=1, day=2, tz="UTC")
    dates = pd.Series(["13/01/2020", text], name="made_at")
    assert to_utc(dates).iloc[1] == expected
