import re

import pandas as pd
import pytest

from mi.scoring.timestamps import to_utc, utc_instant

WHITESPACE_DATES = [
    "{a}/{b}  2020",
    "{a}/{b}\t2020",
    "{a} /{b} 2020",
    "{a}/ {b} 2020",
    "{a} / {b} - 2020",
    "{a}\t{b} 2020",
    "{a}  {b}  2020",
    "{a} . {b}\t2020",
]


@pytest.mark.parametrize(
    ("second", "expected_at"),
    [
        ("01/02-2020", "2020-02-01"),
        ("01/02 2020", "2020-02-01"),
        ("01/02-20", "2020-02-01"),
        ("01.02/20", "2020-02-01"),
        ("10:00 01/02-2020", "2020-02-01 10:00"),
        ("10:00:00.12 01/02-2020", "2020-02-01 10:00:00.12"),
    ],
)
def test_mixed_numeric_separators_follow_the_column_order(second, expected_at):
    dates = pd.Series(["13/01/2020", second], name="made_at", index=[4, 4])
    expected = pd.Series(
        pd.to_datetime(["2020-01-13", expected_at], format="mixed", utc=True),
        index=[4, 4],
        name="made_at",
    )
    pd.testing.assert_series_equal(to_utc(dates), expected)


@pytest.mark.parametrize("second", ["13/01 2020", "13/01-2020", "13.01/20", "10:00 13/01-2020"])
def test_mixed_numeric_separators_cannot_change_the_column_order(second):
    dates = pd.Series(["01/02/2020", second], name="made_at")
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([second]))}$"):
        to_utc(dates)


@pytest.mark.parametrize(
    "text",
    ["10:00 Jan 2", "10:00 January 2", "10:00 2 Jan", "10:00 Jan 2 +0100"],
)
def test_leading_time_does_not_supply_a_missing_year(text):
    dates = pd.Series(["2020-01-01", text], name="made_at")
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([text]))}$"):
        to_utc(dates)


@pytest.mark.parametrize(
    "text",
    [
        "2020-01-02 10",
        "2020 01 02 10",
        "10:00 2020-01-02",
        "10:00 Jan 2 20",
        "10:00 January 2, 2020",
        "10:00 2 Jan 20",
        "Jan 2 20 10:00",
        "Jan 2 10:00 20",
        "2-Jan-20 10:00",
        "2020 Jan 2 10:00",
    ],
)
def test_explicit_years_still_parse_with_a_time(text):
    # A preceding day-first date must not make year-first text read as 1 February.
    dates = pd.Series(["13/01/2020", text], name="made_at")
    expected = pd.Series(
        pd.to_datetime(["2020-01-13", "2020-01-02 10:00"], format="mixed", utc=True), name="made_at"
    )
    pd.testing.assert_series_equal(to_utc(dates), expected)


@pytest.mark.parametrize("form", WHITESPACE_DATES)
def test_numeric_whitespace_follows_and_establishes_column_order(form):
    dates = pd.Series(["13/01/2020", form.format(a="01", b="02")], index=[4, 4], name="made_at")
    expected = pd.Series(
        pd.to_datetime(["2020-01-13", "2020-02-01"], utc=True), index=[4, 4], name="made_at"
    )
    pd.testing.assert_series_equal(to_utc(dates), expected)
    # The whitespace form itself must select the order, in either direction.
    for first, expected_at in (
        (form.format(a="13", b="01"), "2020-02-01"),
        (form.format(a="01", b="13"), "2020-01-02"),
    ):
        dates = pd.Series([first, "01/02/2020"], name="made_at", index=[4, 4])
        assert to_utc(dates).iloc[1] == pd.Timestamp(expected_at, tz="UTC")


@pytest.mark.parametrize("form", WHITESPACE_DATES)
@pytest.mark.parametrize(
    ("anchor", "a", "b"), [("01/02/2020", "13", "01"), ("13/01/2020", "01", "13")]
)
def test_numeric_whitespace_cannot_switch_column_order(form, anchor, a, b):
    bad = form.format(a=a, b=b)
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series([anchor, bad], name="made_at"))


@pytest.mark.parametrize(
    "bad", ["01 / /02 2020", "01,02,2020", "2020,01,02", "01/02 10:00 +0100 20"]
)
def test_unsupported_numeric_separators_do_not_reach_fallback(bad):
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series(["13/01/2020", bad], name="made_at"))


@pytest.mark.parametrize(
    "clock", ["10:00", "10:00:0", "10:00:00,12", "10:0:0.12", "10:00,12", "10:00:000.12"]
)
@pytest.mark.parametrize(
    "offset", ["+0100", "-0200", "+01", "+01:00", "GMT+01", "UTC+01", "+1", "+1:00", "+01:0"]
)
@pytest.mark.parametrize("date", ["Jan 2", "2 Jan", "01/02", ""])
def test_leading_clock_offsets_cannot_supply_a_year(clock, offset, date):
    bad = f"{clock} {offset} {date}".rstrip()
    # Rejection must hold regardless of the execution date or year.
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series(["2020-01-01", bad], name="made_at"))


@pytest.mark.parametrize(
    ("text", "expected_at"),
    [
        ("2-Jan-20", "2020-01-02"),
        ("2020 Jan 2", "2020-01-02"),
        ("2020 - 01 / 02 10", "2020-01-02 10:00"),
        ("10:00 +0100 Jan 2 2020", "2020-01-02 09:00"),
        ("10:00 -0200 2 Jan 20", "2020-01-02 12:00"),
        ("10:00 +01 Jan 2 20", "2020-01-02 09:00"),
        ("10:00 +01:00 2-Jan-20", "2020-01-02 09:00"),
        ("10:00 GMT+01 Jan 2 2020", "2020-01-02 11:00"),
        ("10:00 UTC+01 Jan 2 2020", "2020-01-02 11:00"),
        ("10:00:00.12 +0100 01 / 02  2020", "2020-02-01 09:00:00.12"),
        ("Jan 2 2020 10:00 +0100", "2020-01-02 09:00"),
        ("Thu, 02 Jan 2020 10:00:00 +0100", "2020-01-02 09:00"),
        ("10:0:0.12 +1 Jan 2 2020", "2020-01-02 09:00:00.12"),
        ("10:00,12 +1:00 Jan 2 20", "2020-01-02 09:00:07"),
        ("10:00:000.12 +01:0 Jan 2 20", "2020-01-02 09:00:00.12"),
        ("13/01 -2020 10:00 a.m. UTC+01", "2020-01-13 11:00"),
        ("02/01 -2020 10:00 a.m. UTC+01", "2020-01-02 11:00"),
    ],
)
def test_date_normalization_and_year_validation_preserve_exact_instants(text, expected_at):
    dates = pd.Series(["13/01/2020", text], name="made_at")
    assert to_utc(dates).iloc[1] == pd.Timestamp(expected_at, tz="UTC")


@pytest.mark.parametrize("text", ["2020Q1", "1Q2020", "2020-Q1"])
def test_pandas_quarter_dates_with_an_explicit_year_still_parse(text):
    # Preserve pandas' non-calendar notation as well as ordinary explicit-year dates.
    assert to_utc(pd.Series([text], name="made_at")).iloc[0] == pd.Timestamp("2020-01-01", tz="UTC")


@pytest.mark.parametrize(("clock", "fraction"), [("10:00:0", ""), ("10:00:00,12", ".12")])
@pytest.mark.parametrize(
    "form",
    [
        "{clock} +0100 Jan 2 20",
        "{clock} +0100 Jan 2 2020",
        "{clock} +0100 2-Jan-20",
        "{clock} +0100 2020 Jan 2",
        "{clock} +0100 2020-01-02",
        "{clock} +0100 02 / 01  20",
        "{clock} +0100 02 / 01  2020",
        "Jan 2 20 {clock} +0100",
        "January 2, 2020 {clock} +0100",
        "2020-01-02 {clock} +0100",
        "02 / 01  2020 {clock} +0100",
        "Thu, 02 Jan 2020 {clock} +0100",
    ],
)
def test_complete_clocks_with_real_years_preserve_exact_instants(clock, fraction, form):
    # The numeric date must keep the column's day-first order, including mixed whitespace.
    text = form.format(clock=clock)
    dates = pd.Series(["13/01/2020", text], name="made_at", index=[4, 4])
    assert to_utc(dates).iloc[1] == pd.Timestamp(f"2020-01-02 09:00:00{fraction}", tz="UTC")


@pytest.mark.parametrize(
    "clock", ["10:00", "10:00:0", "10:00:0.12", "10:00:0,12", "10:0:0.12", "10:00,12"]
)
@pytest.mark.parametrize(
    "suffix",
    [
        "a.m. +0100",
        "p.m. -0200",
        "A.m. +0100",
        "P.M. +0100",
        "a. m. +0100",
        "a . m . +0100",
        "a +0100",
        "Z +0100",
        "z -0200",
        "a.m. UTC+01",
        "UTC +0100",
        "GMT -0200",
        "a.m., +0100",
        "a.m. on +0100",
        "UTC a.m. +0100",
        "Z +0100 +0200",
    ],
)
@pytest.mark.parametrize("date", ["Jan 2", "2 Jan", "01/02", ""])
@pytest.mark.parametrize(
    "form", ["{clock}{suffix} {date}", "{clock} {suffix} {date}", "{date} {clock} {suffix}"]
)
def test_meridiem_and_timezone_tokens_cannot_supply_a_year(clock, suffix, date, form):
    bad = form.format(clock=clock, suffix=suffix, date=date).strip()
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series(["2020-01-01", bad], name="made_at"))


@pytest.mark.parametrize("clock", ["10:00", "10:00:0 a.m.", "10:00:0,12 p.m.", "10:00Z"])
@pytest.mark.parametrize("date", ["Jan 2", "2 Jan", "01/02"])
@pytest.mark.parametrize("offset", ["+0100", "-0200"])
def test_offset_after_a_yearless_date_cannot_be_normalized_into_a_year(clock, date, offset):
    bad = f"{clock} {date} {offset}"
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series(["2020-01-01", bad], name="made_at"))


@pytest.mark.parametrize(
    ("text", "expected_at"),
    [
        ("10:00 UTC a.m. +0100 Jan 2 2020", "2020-01-02 10:00"),
        ("10:00Z +0100 +0200 Jan 2 2020", "2020-01-02 10:00"),
        ("10h00m +0100 Jan 2 2020", "2020-01-02 09:00"),
        ("10AM +0100 Jan 2 2020", "2020-01-02 09:00"),
    ],
)
def test_year_validation_preserves_additional_pandas_clock_forms(text, expected_at):
    assert to_utc(pd.Series([text], name="made_at")).iloc[0] == pd.Timestamp(expected_at, tz="UTC")


@pytest.mark.parametrize(
    ("clock", "fraction"),
    [("10:00:0", ""), ("10:00:0.12", ".12"), ("10:00:00,12", ".12")],
)
@pytest.mark.parametrize(
    ("suffix", "hour"),
    [
        ("a.m. +0100", "09"),
        ("p.m. +0100", "21"),
        ("a. m. -0200", "12"),
        ("a . m . +0100", "09"),
        ("a +0100", "09"),
        ("Z +0100", "10"),
        ("z -0200", "10"),
        ("a.m. UTC+01", "11"),
        ("UTC +0100", "10"),
        ("GMT -0200", "10"),
        ("a.m., +0100", "09"),
        ("a.m. on +0100", "09"),
    ],
)
@pytest.mark.parametrize(
    "form",
    [
        "{clock}{suffix} Jan 2 20",
        "{clock} {suffix} January 2, 2020",
        "{clock} {suffix} 2-Jan-20",
        "{clock} {suffix} 2020 Jan 2",
        "{clock} {suffix} 2020-01-02",
        "{clock} {suffix} 02 / 01  2020",
        "Jan 2 2020 {clock} {suffix}",
        "2020-01-02 {clock}{suffix}",
        "02 / 01  20 {clock} {suffix}",
        "Thu, 02 Jan 2020 {clock} {suffix}",
    ],
)
def test_meridiem_and_timezone_tokens_preserve_explicit_years(clock, fraction, suffix, hour, form):
    text = form.format(clock=clock, suffix=suffix)
    dates = pd.Series(["13/01/2020", text], name="made_at", index=[4, 4])
    # Preserve pandas' existing inferred-format UTC results when a fully specified date comes
    # before the clock. Its mixed parser instead gives the UTC/Z term precedence over the offset.
    if form.startswith(("Jan", "2020", "Thu")) and "," not in clock:
        if suffix in ("Z +0100", "UTC +0100"):
            hour = "09"
        elif suffix in ("z -0200", "GMT -0200"):
            hour = "12"
    assert to_utc(dates).iloc[1] == pd.Timestamp(f"2020-01-02 {hour}:00:00{fraction}", tz="UTC")


@pytest.mark.parametrize("clock", ["10AM", "10a.m.", "10h00m"])
@pytest.mark.parametrize(
    ("zone", "leading_hour", "trailing_hour"),
    [("+0100", 9, 9), ("UTC +0100", 10, 9), ("Z +0100", 10, 9), ("GMT -0200", 10, 12)],
)
@pytest.mark.parametrize(
    "form",
    [
        "{clock} {zone} Jan 2 20",
        "{clock} {zone} 2-Jan-2020",
        "{clock} {zone} 2020 Jan 2",
        "{clock} {zone} 2020-01-02",
        "Jan 2 2020 {clock} {zone}",
        "2020-01-02 {clock} {zone}",
        "01/02/2020 {clock} {zone}",
        "Thu, 02 Jan 2020 {clock} {zone}",
    ],
)
def test_compact_clock_exact_instants_match_delta_base(
    clock, zone, leading_hour, trailing_hour, form
):
    # Exact controls verified against 60cf23a. Pandas' inferred format for a leading date
    # gives the offset precedence over UTC/Z; its mixed parser for a leading clock does not.
    text = form.format(clock=clock, zone=zone)
    hour = leading_hour if form.startswith("{clock}") else trailing_hour
    assert to_utc(pd.Series([text], name="made_at")).iloc[0] == pd.Timestamp(
        f"2020-01-02 {hour}:00", tz="UTC"
    )


@pytest.mark.parametrize("clock", ["10AM", "10a.m.", "10h00m", "10h00", "10h00m00"])
@pytest.mark.parametrize("form", ["{clock} +0100 {date}", "{date} {clock} +0100"])
@pytest.mark.parametrize(
    "date", ["{a}/{b}/2020", "{a}/{b}-2020", "{a}/{b}-20", "{a}.{b}/20", *WHITESPACE_DATES]
)
def test_compact_clocks_keep_numeric_column_order_and_separators(clock, form, date):
    for anchor, expected_at in [("13/01/2020", "2020-01-02"), ("01/13/2020", "2020-02-01")]:
        text = form.format(clock=clock, date=date.format(a="02", b="01"))
        dates = pd.Series([anchor, text], index=[4, 4], name="made_at")
        assert to_utc(dates).iloc[1] == pd.Timestamp(f"{expected_at} 09:00", tz="UTC")
    # A compact clock must also let its date establish the order, or reject a conflict.
    first = form.format(clock=clock, date=date.format(a="13", b="01"))
    assert to_utc(pd.Series([first, "02/01/2020"], name="made_at")).iloc[1] == pd.Timestamp(
        "2020-01-02", tz="UTC"
    )
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([first]))}$"):
        to_utc(pd.Series(["01/02/2020", first], name="made_at"))


@pytest.mark.parametrize("clock", ["10AM", "10a.m.", "10h00m"])
@pytest.mark.parametrize("date", ["Jan 2", "2 Jan", "01/02", ""])
@pytest.mark.parametrize("zone", ["+0100", "UTC +0100", "Z +0100", "GMT -0200"])
@pytest.mark.parametrize(
    "form", ["{clock} {zone} {date}", "{date} {clock} {zone}", "{clock} {date} {zone}"]
)
def test_compact_clocks_and_offsets_cannot_supply_missing_year(clock, date, zone, form):
    bad = form.format(clock=clock, date=date, zone=zone).strip()
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series(["2020-01-01", bad], name="made_at"))


@pytest.mark.parametrize("clock", ["10AM", "10a.m.", "10h00m"])
@pytest.mark.parametrize(
    "date", ["01 / /02 2020", "01,02,2020", "2020,01,02", "01/02 {clock} +0100 20"]
)
def test_compact_clocks_preserve_unsupported_date_boundaries(clock, date):
    bad = date.format(clock=clock)
    if "{clock}" not in date:
        bad = f"{clock} +0100 {bad}"
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series(["13/01/2020", bad], name="made_at"))


@pytest.mark.parametrize(
    ("clock", "fraction"),
    [("10h", ""), ("10 h 00 m", ""), ("10hours00minutes", ""), ("10h00m00.12s", ".12")],
)
def test_unit_clock_fields_share_date_and_year_masking(clock, fraction):
    dates = pd.Series(
        ["13/01/2020", f"{clock} +0100 Jan 2 2020", f"{clock} +0100 02 / 01  2020"],
        name="made_at",
    )
    expected = pd.Timestamp(f"2020-01-02 09:00:00{fraction}", tz="UTC")
    assert to_utc(dates).iloc[1:].tolist() == [expected, expected]
    bad = f"{clock} +0100 Jan 2"
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series([bad], name="made_at"))


@pytest.mark.parametrize(
    ("clock", "utc_clock"),
    [
        ("10AM", "09:00:00"),
        ("10a.m.", "09:00:00"),
        ("10h", "09:00:00"),
        ("10h00", "09:00:00"),
        ("10h30", "09:30:00"),
        ("10h00m", "09:00:00"),
        ("10h00m30", "09:00:30"),
        ("10h00m30s", "09:00:30"),
        ("10h00m30.12", "09:00:30.12"),
        ("10hours00minutes30", "09:00:30"),
        ("10h30s", "09:00:30"),
    ],
)
@pytest.mark.parametrize(
    ("form", "offset"),
    [
        ("{clock} +0100 {date}", True),
        ("{clock} {date} +0100", True),
        ("{date} {clock} +0100", True),
        ("{date} {clock}", False),
    ],
)
def test_calendar_year_is_separate_from_compact_clock_fields_and_offsets(
    clock, utc_clock, form, offset
):
    # ec30ec4 supports offsets separated from the clock by a date. Keep pandas
    # responsible for parsing the original instant, including these clock positions.
    at = pd.Timestamp(f"2020-01-02 {utc_clock}", tz="UTC")
    if not offset:
        at += pd.Timedelta(hours=1)
    for date in ("Jan 2 2020", "Jan 2 20", "02 / 01  2020", "2020-01-02"):
        text = form.format(clock=clock, date=date)
        dates = pd.Series(["13/01/2020", text], name="made_at", index=[4, 4])
        assert to_utc(dates).iloc[1] == at
    for date in ("Jan 2", "2 Jan", "01/02", ""):
        bad = form.format(clock=clock, date=date).strip()
        with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
            to_utc(pd.Series(["13/01/2020", bad], name="made_at"))


@pytest.mark.parametrize(
    ("clock", "utc_clock"),
    [("10h", "10:00"), ("10h00m", "10:00"), ("30m", "00:30"), ("30s", "00:00:30")],
)
def test_unit_clock_does_not_mask_a_separated_calendar_year(clock, utc_clock):
    for text in (f"{clock} 2020 Jan 2", f"{clock} Jan 2 2020"):
        expected = pd.Timestamp(f"2020-01-02 {utc_clock}", tz="UTC")
        assert to_utc(pd.Series([text], name="made_at")).iloc[0] == expected


@pytest.mark.parametrize(
    ("clock", "utc_clock"),
    [("10h 30", "10:30"), ("10h 00m 30", "10:00:30"), ("30m 15", "15:30")],
)
def test_spaced_implicit_unit_clock_final_field(clock, utc_clock):
    # Pandas reads an unlabelled field after whitespace only at the end of the text.
    text = f"Jan 2 2020 {clock}"
    assert to_utc(pd.Series([text], name="made_at")).iloc[0] == pd.Timestamp(
        f"2020-01-02 {utc_clock}", tz="UTC"
    )
    bad = f"Jan 2 {clock}"
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series([bad], name="made_at"))


@pytest.mark.parametrize(
    ("clock", "leading", "trailing"),
    [
        ("30m", "00:30", "00:30"),
        ("30m15", "00:30:15", "15:30"),
        ("30minutes15seconds", "00:30:15", "00:30:15"),
        ("30s", "00:00:30", "00:00:30"),
        ("30seconds", "00:00:30", "00:00:30"),
    ],
)
def test_standalone_minute_and_second_fields_preserve_delta_base_instants(clock, leading, trailing):
    # The inferred format for a trailing `30m15` gives 15:30; the mixed parser for
    # a leading clock gives 00:30:15. Preserve both results from ec30ec4.
    for form, utc_clock in (("{clock} {date}", leading), ("{date} {clock}", trailing)):
        text = form.format(clock=clock, date="Jan 2 2020")
        assert to_utc(pd.Series([text], name="made_at")).iloc[0] == pd.Timestamp(
            f"2020-01-02 {utc_clock}", tz="UTC"
        )
        bad = form.format(clock=clock, date="Jan 2")
        with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
            to_utc(pd.Series([bad], name="made_at"))


@pytest.mark.parametrize(
    ("clock", "seconds"), [("10AM", "00"), ("10a.m.", "00"), ("10h00", "00"), ("10h00m30", "30")]
)
@pytest.mark.parametrize(
    ("zone", "hour"),
    [
        ("+0100", "09"),
        ("-0200", "12"),
        ("+01", "09"),
        ("+1:00", "09"),
        ("+01:0", "09"),
        ("GMT+01", "11"),
        ("UTC+01", "11"),
        ("Z +0100", "09"),
        ("UTC +0100", "09"),
        ("GMT -0200", "12"),
        ("Z +0100 +0200", "10"),
    ],
)
def test_compact_clock_zones_after_the_date_preserve_exact_utc_instants(clock, seconds, zone, hour):
    text = f"{clock} Jan 2 2020 {zone}"
    assert to_utc(pd.Series([text], name="made_at")).iloc[0] == pd.Timestamp(
        f"2020-01-02 {hour}:00:{seconds}", tz="UTC"
    )
    bad = f"{clock} Jan 2 {zone}"
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        to_utc(pd.Series([bad], name="made_at"))


@pytest.mark.parametrize(
    ("clock", "zone", "utc_clock"),
    [
        ("30m 15", "+0100", "14:30"),
        ("30minutes 15", "+0100", "14:30"),
        ("30m 15", "-0200", "17:30"),
        ("30m 15", "+1:00", "14:30"),
        ("30m 15", "UTC+01", "16:30"),
        ("30m 15", "Z", "15:30"),
        ("30m 15", "+0100 +0200", "13:30"),
    ],
)
def test_spaced_final_clock_fields_before_zones_keep_exact_instants(clock, zone, utc_clock):
    at = pd.Timestamp(f"2020-01-02 {utc_clock}", tz="UTC")
    for date in ("Jan 2 2020", "Jan 2 20", "2 Jan 2020", "2020 Jan 2", "2020-01-02"):
        text = f"{date} {clock} {zone}"
        dates = pd.Series(["13/01/2020", text], index=[4, 4], name="made_at")
        assert to_utc(dates).iloc[1] == at
        assert utc_instant(text, "made_at") == at
    for date in ("Jan 2", "2 Jan", "01/02", ""):
        bad = f"{date} {clock} {zone}".strip()
        with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
            to_utc(pd.Series([bad], name="made_at"))
    # A clock before the date must leave its separate calendar year visible; an offset
    # may follow that date too. These complete forms retain pandas' original instants.
    for text in ("10h 2020 Jan 2 +0100", "10h30 Jan 2 2020 +0100", "10h30 +0100 Jan 2 2020"):
        expected = "09:00" if text.startswith("10h ") else "09:30"
        assert utc_instant(text, "made_at") == pd.Timestamp(f"2020-01-02 {expected}", tz="UTC")


def test_spaced_final_clock_fields_keep_numeric_date_order_and_boundaries():
    for anchor, date, expected in (
        ("13/01/2020", "02 / 01  2020", "2020-01-02"),
        ("01/13/2020", "02 / 01  2020", "2020-02-01"),
    ):
        text = f"{date} 30m 15 +0100"
        assert to_utc(pd.Series([anchor, text], name="made_at")).iloc[1] == pd.Timestamp(
            f"{expected} 14:30", tz="UTC"
        )
    # The date attached to this clock can also establish the column order.
    assert to_utc(pd.Series(["13/01/2020 30m 15 +0100", "02/01/2020"])).iloc[1] == pd.Timestamp(
        "2020-01-02", tz="UTC"
    )
    for bad in ("13/01/2020 30m 15 +0100", "01 / /02 2020 30m 15 +0100"):
        with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
            to_utc(pd.Series(["01/02/2020", bad], name="made_at"))


@pytest.mark.parametrize("relative", ["now", "today"])
@pytest.mark.parametrize("api", [to_utc, utc_instant])
def test_relative_timestamps_cannot_bypass_explicit_year_validation(relative, api):
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([relative]))}$"):
        if api is to_utc:
            api(pd.Series([pd.Timestamp("2020-01-01"), relative], name="made_at", index=[4, 4]))
        else:
            api(relative, "made_at")
    # The fast path must still preserve calendar ISO forms, offsets and nanoseconds.
    for text, expected in (
        ("20200102", "2020-01-02"),
        ("2020", "2020-01-01"),
        ("2020-01-02T10:00:00.123456789+01:00", "2020-01-02 09:00:00.123456789"),
    ):
        assert utc_instant(text, "made_at") == pd.Timestamp(expected, tz="UTC")
