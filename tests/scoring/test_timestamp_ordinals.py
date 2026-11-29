"""Ordinal days must preserve explicit years without letting clocks supply missing ones."""

from dataclasses import replace

import pandas as pd
import pytest

from mi.scoring import (
    DirectionForecast,
    ScoringPolicy,
    calibration_table,
    dedupe_trials,
    first_print,
    leaderboard,
    macro_forecast_error,
    score_direction_forecasts,
)
from mi.scoring.timestamps import parse_timestamp, parse_timestamps, to_utc, utc_instant

# Spell these out independently of the parser's grammar, including the teen exceptions.
ORDINAL_DAYS = [
    "1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th",
    "11th", "12th", "13th", "14th", "15th", "16th", "17th", "18th", "19th", "20th",
    "21st", "22nd", "23rd", "24th", "25th", "26th", "27th", "28th", "29th", "30th", "31st",
]  # fmt: skip
NAMED_DAY_FORMS = ["January {day}, 2020", "{day} January 2020", "2020 Jan {day}", "Jan 2020 {day}"]
NUMERIC_DAY_FORMS = [
    "2020-01-{day}",
    "2020 / 01 / {day}",
    "2020 01 {day}",
    "{day}/01/2020",
    "{day}-01-20",
    "{day}.01/2020",
    "{day} / 01 2020",
    "{day} 01 20",
    "01/{day}/2020",
    "01 {day} 2020",
]
CLOCK_FORMS = [
    ("{date}", ""),
    ("{date} 10:00", " 10:00"),
    ("{date} 10:00 +0100", " 10:00+01:00"),
    ("10:00 -0200 {date}", " 10:00-02:00"),
    ("10h {date} +0100", " 10:00+01:00"),
    ("10h 30m {date} -0200", " 10:30-02:00"),
    ("10h30 +0100 {date}", " 10:30+01:00"),
]
MALFORMED_ORDINALS = [
    "1nd", "2th", "3st", "4rd", "11st", "12nd", "13rd", "21th", "22rd", "23th", "31th",
    "01nd", "02th", "1stnd", "2zz", "0th", "32nd",
]  # fmt: skip

# Exact instants, independent of the execution date and pandas' interpretation of the input.
ORDINAL_DATES = [
    ("Jan 2nd 2020", "2020-01-02"),
    ("2nd January 2020", "2020-01-02"),
    ("2020 Jan 2nd", "2020-01-02"),
    ("January 2nd, 2020 10:00 +0100", "2020-01-02 10:00+01:00"),
    ("2nd January 2020 10:00 +0100", "2020-01-02 10:00+01:00"),
    ("2020 Jan 2nd 10:00 +0100", "2020-01-02 10:00+01:00"),
    ("10h 2nd Jan 2020", "2020-01-02 10:00"),
    ("10h 2nd Jan 2020 +0100", "2020-01-02 10:00+01:00"),
    ("10h 2nd Jan 20 +0100", "2020-01-02 10:00+01:00"),
    ("10h 2nd Jan 2020 -0200", "2020-01-02 10:00-02:00"),
    ("10h 30m 2nd Jan 2020 +0100", "2020-01-02 10:30+01:00"),
    ("10:00 +0100 2nd Jan 2020", "2020-01-02 10:00+01:00"),
    ("January 2020 2nd 10:00 +0100", "2020-01-02 10:00+01:00"),
    ("Jan 1st 2020", "2020-01-01"),
    ("3rd January 2020", "2020-01-03"),
    ("2020 Jan 4th", "2020-01-04"),
]
# Exercise each suffix through every consumer and calendar order, rotating clock forms.
ORDINAL_DATES += [
    (
        CLOCK_FORMS[(day - 1) % len(CLOCK_FORMS)][0].format(date=form.format(day=ordinal)),
        f"2020-01-{day:02d}{CLOCK_FORMS[(day - 1) % len(CLOCK_FORMS)][1]}",
    )
    for day, ordinal in enumerate(ORDINAL_DAYS, start=1)
    for form in NAMED_DAY_FORMS
]
DTYPES = ["object", "string", "category"]
TRIAL_APIS = [dedupe_trials, leaderboard, calibration_table]


@pytest.mark.parametrize("form", NAMED_DAY_FORMS)
@pytest.mark.parametrize(("clock", "time"), CLOCK_FORMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("suffixed", [False, True])
def test_all_named_days_with_and_without_suffixes_preserve_clock_boundaries(
    form, clock, time, dtype, suffixed
):
    days = ORDINAL_DAYS if suffixed else [str(day) for day in range(1, 32)]
    texts = [clock.format(date=form.format(day=day)) for day in days]
    dates = pd.Series(texts, name="made_at", dtype=dtype)
    expected = pd.Series(
        [pd.Timestamp(f"2020-01-{day:02d}{time}") for day in range(1, 32)],
        name="made_at",
        dtype=object,
    )
    pd.testing.assert_series_equal(parse_timestamps(dates), expected)
    pd.testing.assert_series_equal(to_utc(dates), pd.to_datetime(expected, utc=True))


@pytest.mark.parametrize("day", MALFORMED_ORDINALS)
@pytest.mark.parametrize("form", [*NAMED_DAY_FORMS, *NUMERIC_DAY_FORMS])
@pytest.mark.parametrize(("clock", "time"), CLOCK_FORMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_malformed_ordinals_reject_in_every_named_day_order_and_clock(
    day, form, clock, time, dtype
):
    bad = clock.format(date=form.format(day=day))
    dates = pd.Series(["13/01/2020", bad], name="made_at", dtype=dtype)
    for api in [parse_timestamps, to_utc]:
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            api(dates)
    for api in [parse_timestamp, utc_instant]:
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            api(bad, "made_at")
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        DirectionForecast("k", "a", "spx", bad, 1, horizon=1)
    # Even a malformed release in another period must be validated before filtering.
    vintages = pd.DataFrame(
        {"period": ["Q1", "Q2"], "known_at": dates.rename("known_at"), "value": [1.0, 2.0]}
    )
    with pytest.raises(ValueError, match=r"^known_at .*cannot read"):
        first_print(vintages, "Q1")
    trials = pd.DataFrame(
        {
            "forecast_key": ["k"],
            "forecaster": "a",
            "made_at": pd.Series([bad], dtype=dtype),
            "rank_score": [0.1],
            "probability": [0.8],
            "outcome": [1.0],
            "policy_version": ScoringPolicy().policy_version,
        }
    )
    for api in TRIAL_APIS:
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            api(trials)


@pytest.mark.parametrize("form", NUMERIC_DAY_FORMS)
@pytest.mark.parametrize(("clock", "time"), CLOCK_FORMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_valid_numeric_ordinals_follow_column_order(form, clock, time, dtype):
    # The suffix validates a day token; it does not exempt the calendar from column order.
    anchor = "01/13/2020" if form.startswith("01") else "13/01/2020"
    dates = pd.Series(
        [anchor, *[clock.format(date=form.format(day=day)) for day in ORDINAL_DAYS]],
        name="made_at",
        dtype=dtype,
    )
    expected = pd.Series(
        [
            pd.Timestamp("2020-01-13"),
            *[pd.Timestamp(f"2020-01-{day:02d}{time}") for day in range(1, 32)],
        ],
        name="made_at",
        dtype=object,
    )
    pd.testing.assert_series_equal(parse_timestamps(dates), expected)
    pd.testing.assert_series_equal(to_utc(dates), pd.to_datetime(expected, utc=True))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("clock", ["{date}", "10h {date} +0100"])
@pytest.mark.parametrize("date", ["02nd/01/2020", "02ND-01-20", "02nd 01 2020", "02nd / 01 20"])
def test_numeric_ordinals_choose_the_correct_sighting_and_macro_first_print(dtype, clock, date):
    text = clock.format(date=date)
    at = pd.Timestamp("2020-01-02 10:00+0100" if clock.startswith("10h") else "2020-01-02")
    dates = pd.Series(["13/01/2020", text], dtype=dtype)
    trials = pd.DataFrame(
        {
            "forecast_key": ["k", "k"],
            "forecaster": "a",
            "made_at": dates,
            "rank_score": [-0.25, 0.75],
            "probability": [0.2, 0.8],
            "outcome": [0.0, 1.0],
            "policy_version": ScoringPolicy().policy_version,
        }
    )
    pd.testing.assert_frame_equal(dedupe_trials(trials), trials.iloc[[1]].reset_index(drop=True))
    typed = trials.assign(made_at=[pd.Timestamp("2020-01-13"), at])
    for api in [leaderboard, calibration_table]:
        pd.testing.assert_frame_equal(api(trials), api(typed))
    vintages = pd.DataFrame({"period": "Q1", "known_at": dates, "value": [2.0, 1.0]})
    assert first_print(vintages, "Q1") == (1.0, at)
    score = macro_forecast_error(3.0, vintages, "Q1")
    assert score.first_print == 1.0
    assert score.first_print_at == at
    assert score.first_print_at.tz == at.tz


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("first", "expected", "conflict"),
    [
        ("13th/01/2020", "2020-01-02", "01/13th/2020"),
        ("01/13th/2020", "2020-02-01", "13th/01/2020"),
    ],
)
def test_numeric_ordinals_establish_and_enforce_order(dtype, first, expected, conflict):
    dates = pd.Series([first, "02/01/2020"], name="made_at", dtype=dtype)
    assert to_utc(dates).iloc[1] == pd.Timestamp(expected, tz="UTC")
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        to_utc(pd.Series([first, conflict], name="made_at", dtype=dtype))


@pytest.mark.parametrize("suffix", ["st", "nd", "rd", "th", "stnd", "zz"])
@pytest.mark.parametrize("year", ["21", "2021"])
@pytest.mark.parametrize(
    "form",
    ["10h 30 Jan {year}{suffix}", "10h 00m 30 Jan {year}{suffix}", "30/01/{year}{suffix} 10h"],
)
def test_year_fields_cannot_consume_ordinal_prefixes(suffix, year, form):
    bad = form.format(year=year, suffix=suffix)
    for dtype in DTYPES:
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            parse_timestamps(pd.Series([bad], name="made_at", dtype=dtype))
    for api in [parse_timestamp, utc_instant]:
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            api(bad, "made_at")


@pytest.mark.parametrize(("text", "expected"), ORDINAL_DATES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_ordinal_dates_preserve_exact_utc_instants_and_numeric_order(text, expected, dtype):
    dates = pd.Series(
        ["13/01/2020", text, "02/01/2020"], name="made_at", dtype=dtype, index=[4, 4, 2]
    )
    expected = pd.Series(
        [
            pd.Timestamp("2020-01-13", tz="UTC"),
            utc_instant(pd.Timestamp(expected), "made_at"),
            pd.Timestamp("2020-01-02", tz="UTC"),
        ],
        name=dates.name,
        index=dates.index,
    )
    pd.testing.assert_series_equal(to_utc(dates), expected)


@pytest.mark.parametrize(("text", "expected"), ORDINAL_DATES)
def test_ordinal_scalar_helpers_preserve_the_instant_and_supplied_timezone(text, expected):
    at = pd.Timestamp(expected)
    parsed = parse_timestamp(text, "made_at")
    assert parsed == at
    assert parsed.tz == at.tz
    assert utc_instant(text, "made_at") == utc_instant(at, "made_at")


@pytest.mark.parametrize(("text", "expected"), ORDINAL_DATES)
@pytest.mark.parametrize("field", ["made_at", "condition_deadline", "condition_met_at"])
def test_ordinal_forecast_construction_and_scoring_preserve_instants(text, expected, field):
    at = pd.Timestamp(expected)
    # Intraday observations make an incorrect clock or offset change the selected window.
    index = pd.date_range("2019-12-31", "2020-02-04", freq="30min", tz=at.tz)
    prices = pd.Series(100.0 + pd.RangeIndex(len(index)).to_numpy() ** 2, index=index)
    forecast = DirectionForecast(
        "k", "a", "spx", at, 1, horizon=1, condition_deadline=at, condition_met_at=at
    )
    actual = score_direction_forecasts([replace(forecast, **{field: text})], {"spx": prices})
    pd.testing.assert_frame_equal(actual, score_direction_forecasts([forecast], {"spx": prices}))
    assert actual.loc[0, "made_at"] == at


@pytest.mark.parametrize(("text", "expected"), ORDINAL_DATES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_ordinal_first_print_preserves_release_timezone_and_selects_earliest(text, expected, dtype):
    at = pd.Timestamp(expected)
    later = utc_instant(at, "known_at") + pd.Timedelta(minutes=30)
    vintages = pd.DataFrame(
        {
            "period": ["Q1", "Q1"],
            "known_at": pd.Series([later.isoformat(), text], dtype=dtype),
            "value": [2.0, 1.0],
        }
    )
    value, released = first_print(vintages, "Q1")
    assert value == 1.0
    assert released == at
    assert released.tz == at.tz


@pytest.mark.parametrize(("text", "expected"), ORDINAL_DATES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("api", TRIAL_APIS)
def test_ordinal_trial_consumers_choose_the_same_call_as_exact_timestamps(
    text, expected, dtype, api
):
    at = utc_instant(pd.Timestamp(expected), "made_at")
    later = at + pd.Timedelta(minutes=30)
    trials = pd.DataFrame(
        {
            "forecast_key": ["k", "k"],
            "forecaster": "a",
            "made_at": pd.Series([later.isoformat(), text], dtype=dtype),
            "resolve_at": pd.Series([later.isoformat(), text], dtype=dtype),
            "rank_score": [-0.25, 0.75],
            "probability": [0.2, 0.8],
            "outcome": [0.0, 1.0],
            "policy_version": ScoringPolicy().policy_version,
        }
    )
    actual = api(trials)
    if api is dedupe_trials:
        pd.testing.assert_frame_equal(actual, trials.iloc[[1]].reset_index(drop=True))
    else:
        typed = trials.assign(made_at=[later, at], resolve_at=[later, at])
        pd.testing.assert_frame_equal(actual, api(typed))


@pytest.mark.parametrize("day", ["1st", "2nd", "3rd", "4th"])
@pytest.mark.parametrize(
    "form",
    [
        "Jan {day}",
        "{day} January",
        "10h {day} Jan +0100",
        "10h 30 {day} Jan -0200",
        "Jan {day} 10:00 +0100",
        "10:00 +0100 {day} Jan",
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_yearless_ordinals_reject_in_table_scalar_and_producer_paths(day, form, dtype):
    bad = form.format(day=day)
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        to_utc(pd.Series(["2020-01-01", bad], dtype=dtype, name="made_at"))
    for api in [parse_timestamp, utc_instant]:
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            api(bad, "made_at")
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        DirectionForecast("k", "a", "spx", bad, 1, horizon=1)
    vintages = pd.DataFrame(
        {
            "period": ["Q1", "Q2"],
            "known_at": pd.Series(["2020-01-01", bad], dtype=dtype),
            "value": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match=r"^known_at .*cannot read"):
        first_print(vintages, "Q1")
    for api in TRIAL_APIS:
        trials = pd.DataFrame(
            {
                "forecast_key": ["k"],
                "forecaster": "a",
                "made_at": pd.Series([bad], dtype=dtype),
                "rank_score": [0.1],
                "probability": [0.8],
                "outcome": [1.0],
                "policy_version": ScoringPolicy().policy_version,
            }
        )
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            api(trials)
