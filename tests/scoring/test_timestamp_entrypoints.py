"""Text dates must be validated before a producer can erase their original spelling."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mi.scoring import (
    DirectionForecast,
    ScoringPolicy,
    calibration_table,
    condition_status,
    correlation_matrix,
    dedupe_trials,
    direction_score,
    effective_sample_size,
    first_print,
    leaderboard,
    macro_forecast_error,
    price_target_score,
    rating_score,
    score_direction_forecasts,
    soft_direction_scores,
    value_score,
)
from mi.scoring.direction import realised_hit
from mi.scoring.series import anchor_position, end_position, resolve_window
from mi.scoring.timestamps import parse_timestamp, parse_timestamps, to_utc, utc_instant

TIMELESS = [
    "now",
    "today",
    "Jan 2",
    "2 January",
    "10:00",
    "10:00 +0100 Jan 2",
    "10h 30 +0100 Jan 2",
    "10h 30 Jan 2",
    "10h 00m 30 +0100 Jan 2",
    "30m 15 +0100 Jan 2",
]
# Fully specified dates still require a day-appropriate ordinal in every strict API.
TIMELESS += [
    f"{day} January 2020 10:00 +0100"
    for day in ["1nd", "2th", "3st", "4rd", "11st", "12nd", "13rd", "21th", "22rd", "23th", "31th"]
]
# Numeric calendars must reject the same malformed suffixes through every API variant.
TIMELESS += [
    f"{form.format(day=day)} 10:00 +0100"
    for day in ["1nd", "2th", "3st", "4rd", "11st", "12nd", "13rd", "21th", "22rd", "23th", "31th"]
    for form in [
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
]
TIMELESS += [
    "10h 30 Jan 21st",
    "10h 30 Jan 21th",
    "10h 30 Jan 2021st",
    "10h 30 Jan 2021th",
]
# Attached ordinals cannot mark a month; detached suffixes are unsupported even when
# the number and suffix agree. Exercise these through every scalar/producer API below.
TIMELESS += [
    "01st/02/2020",
    "01st/02nd/2020",
    "2020-01st-02",
    "2020 / 01ST / 02nd 10:00 +0100",
    "10h 2020-01st-02 +0100",
    "2020-01-11 st",
    "2020-01-11th st",
    "02 nd/01/2020",
    "11 st January 2020",
    "2020 Jan 11 st",
    "10h 02 nd/01/2020 +0100",
    "02\tND/01/2020",
    "02\u00a0nd/01/2020",
    "02 . nd/01/2020",
    "2020-01. st-02",
    "02 , ND January 2020",
    "2020-01-02nd . nd",
]
ORDINAL_CONFLICTS = [
    ("01/13/2020", "01st/02/2020"),
    ("13/01/2020", "02/01st/2020"),
    ("13/01/2020", "2020-01st-02"),
    ("13/01/2020", "2020 / 01ST / 02nd 10:00 +0100"),
    ("13/01/2020", "10h 2020-01st-02 +0100"),
    ("01/13/2020", "01ST / 02 2020 10:00 +0100"),
    ("13/01/2020", "10h 02 / 01ST 2020 +0100"),
    ("13/01/2020", "02 nd/01/2020"),
    ("01/13/2020", "01/02 nd/2020"),
    ("13/01/2020", "2020-01-11 st"),
    ("13/01/2020", "02 . nd/01/2020"),
    ("01/13/2020", "01/02 , nd/2020"),
    ("13/01/2020", "2020-01. st-02"),
    ("13/01/2020", "10h 02 / nd/01/2020 +0100"),
    ("13/01/2020", "02 , ND January 2020"),
    ("13/01/2020", "2020-01-02nd . nd"),
]
TEXT_DTYPES = ["object", "str", "string", "string[python]", "string[pyarrow]", "category"]
WINDOW_APIS = [leaderboard, correlation_matrix, effective_sample_size]
TRIAL_APIS = [dedupe_trials, calibration_table, *WINDOW_APIS]
THURSDAY_DATES = [
    ("2 Jan 2020, Thu", "2020-01-02"),
    ("2 Jan 2020, Thursday", "2020-01-02"),
    ("2nd January 2020, THU", "2020-01-02"),
    ("Jan 2nd, 2020, thursday 10:00 +0100", "2020-01-02 10:00+01:00"),
    ("2020 Jan 2, Thu 10:00 -0200", "2020-01-02 10:00-02:00"),
    ("13/02/2020, Thursday 10:00 +0100", "2020-02-13 10:00+01:00"),
    ("2020-01-02, Thu 10:00 +0100", "2020-01-02 10:00+01:00"),
]


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize(("text", "expected"), THURSDAY_DATES)
def test_thursday_tokens_preserve_instants_in_every_text_dtype(dtype, text, expected):
    dates = pd.Series(["13/01/2020", text, None], name="made_at", dtype=dtype, index=[4, 4, 2])
    stamps = pd.Series(
        [pd.Timestamp("2020-01-13"), pd.Timestamp(expected), pd.NaT],
        name=dates.name,
        index=dates.index,
        dtype=object,
    )
    pd.testing.assert_series_equal(parse_timestamps(dates), stamps)
    pd.testing.assert_series_equal(to_utc(dates), pd.to_datetime(stamps, utc=True))


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize(
    "bad",
    [
        "2 Jan 2020, th",
        "2 Jan 2020, thurs",
        "2 Jan 2020, thufoo",
        "2 Jan 2020, thursdayst",
        "2 Jan 2020Thu",
        "2 Jan 2020Thursday",
        "2 nd Jan 2020, Thu",
        "2nd nd Jan 2020, Thursday",
    ],
)
def test_weekday_exception_still_rejects_malformed_and_detached_ordinals(dtype, bad):
    for api in [parse_timestamps, to_utc]:
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            api(pd.Series([bad], name="made_at", dtype=dtype))
    for api in [parse_timestamp, utc_instant]:
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            api(bad, "made_at")


@pytest.mark.parametrize(("text", "expected"), THURSDAY_DATES)
@pytest.mark.parametrize("field", ["made_at", "condition_deadline", "condition_met_at", "as_of"])
def test_thursday_tokens_preserve_scalar_and_forecast_instants(
    timestamp_data, text, expected, field
):
    at = pd.Timestamp(expected)
    parsed = parse_timestamp(text, field)
    assert parsed == at
    assert parsed.tz == at.tz
    assert utc_instant(text, field) == utc_instant(at, field)
    prices = timestamp_data.tz_localize("UTC") if at.tz is not None else timestamp_data
    forecast = replace(_forecast(at), condition_deadline=at, condition_met_at=at)
    if field == "as_of":
        actual = score_direction_forecasts([forecast], {"spx": prices}, as_of=text)
        expected_result = score_direction_forecasts([forecast], {"spx": prices}, as_of=at)
    else:
        actual = score_direction_forecasts([replace(forecast, **{field: text})], {"spx": prices})
        expected_result = score_direction_forecasts([forecast], {"spx": prices})
    pd.testing.assert_frame_equal(actual, expected_result)


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize(("text", "expected"), THURSDAY_DATES)
@pytest.mark.parametrize("api", TRIAL_APIS)
@pytest.mark.parametrize("field", ["made_at", "resolve_at"])
def test_thursday_tokens_preserve_trial_consumer_results(dtype, text, expected, api, field):
    at = utc_instant(pd.Timestamp(expected), field)
    later = at + pd.Timedelta(minutes=30)
    made = (
        [later, at]
        if field == "made_at"
        else [later - pd.Timedelta(days=1), at - pd.Timedelta(days=1)]
    )
    trials = _trials().assign(
        forecast_key="repeat",
        made_at=made,
        resolve_at=[t + pd.Timedelta(days=1) for t in made],
    )
    text_trials = trials.assign(**{field: pd.Series([later.isoformat(), text], dtype=dtype)})
    actual, expected_result = api(text_trials), api(trials)
    if api is dedupe_trials:
        pd.testing.assert_frame_equal(actual, text_trials.iloc[[1]].reset_index(drop=True))
    elif isinstance(actual, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected_result)
    else:
        np.testing.assert_allclose(actual, expected_result)


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize(("text", "expected"), THURSDAY_DATES)
def test_thursday_tokens_preserve_macro_release_selection(dtype, text, expected):
    at = pd.Timestamp(expected)
    later = utc_instant(at, "known_at") + pd.Timedelta(minutes=30)
    vintages = pd.DataFrame(
        {
            "period": "Q1",
            "known_at": pd.Series([later.isoformat(), text], dtype=dtype),
            "value": [2.0, 1.0],
        }
    )
    value, released = first_print(vintages, "Q1")
    assert value == 1.0
    assert released == at
    assert released.tz == at.tz
    score = macro_forecast_error(3.0, vintages, "Q1")
    assert score.first_print == 1.0
    assert score.first_print_at == at
    assert score.first_print_at.tz == at.tz


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize(("anchor", "bad"), ORDINAL_CONFLICTS)
@pytest.mark.parametrize("api", [parse_timestamps, to_utc])
def test_ordinal_conflicts_reject_under_inferred_column_order(dtype, anchor, bad, api):
    dates = pd.Series([anchor, bad, None], dtype=dtype, index=[4, 4, 2], name="made_at")
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        api(dates)


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize(("anchor", "bad"), ORDINAL_CONFLICTS)
@pytest.mark.parametrize("api", TRIAL_APIS)
def test_ordinal_conflicts_reject_in_every_trial_consumer(dtype, anchor, bad, api):
    trials = _trials().assign(forecast_key="a", made_at=pd.Series([anchor, bad], dtype=dtype))
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        api(trials)


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize(("anchor", "bad"), ORDINAL_CONFLICTS)
@pytest.mark.parametrize("api", WINDOW_APIS)
def test_ordinal_conflicts_reject_in_every_window_consumer(dtype, anchor, bad, api):
    trials = _trials().assign(resolve_at=pd.Series([anchor, bad], dtype=dtype))
    with pytest.raises(ValueError, match=r"^resolve_at .*cannot read"):
        api(trials)


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize(("anchor", "bad"), ORDINAL_CONFLICTS)
@pytest.mark.parametrize("api", [first_print, macro_forecast_error])
@pytest.mark.parametrize("periods", [["Q1", "Q1"], ["Q1", "Q2"]])
def test_ordinal_conflicts_reject_before_macro_first_print_selection(
    dtype, anchor, bad, api, periods
):
    vintages = pd.DataFrame(
        {"period": periods, "known_at": pd.Series([anchor, bad], dtype=dtype), "value": [2.0, 1.0]}
    )
    with pytest.raises(ValueError, match=r"^known_at .*cannot read"):
        if api is first_print:
            api(vintages, "Q1")
        else:
            api(3.0, vintages, "Q1")


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize("bad", TIMELESS)
def test_every_text_dtype_rejects_timeless_values(dtype, bad):
    dates = pd.Series(["2020-01-01", bad, None], dtype=dtype, index=[4, 4, 2], name="made_at")
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        to_utc(dates)


@pytest.mark.parametrize("ordered", [False, True])
def test_categorical_dates_preserve_row_order_nulls_index_and_exact_instants(ordered):
    values = [
        "13/01/2020",
        "02 / 01  2020",
        None,
        "Jan 2 2020 30m 15 +0100",
        "2020-01-02T10:00:00.123456789+01:00",
        pd.Timestamp("2020-01-03", tz="Europe/Zurich"),
        "NaT",
        "",
    ]
    # Category order and unused categories must not choose a different date order or reject
    # absent values. Actual row order establishes day first, even with repeated index labels.
    dtype = pd.CategoricalDtype([*reversed([v for v in values if v is not None]), "now"], ordered)
    dates = pd.Series(values, dtype=dtype, index=[4, 4, 2, 9, 0, 0, 9, 9], name="made_at")
    expected = pd.Series(
        pd.to_datetime(
            [
                "2020-01-13",
                "2020-01-02",
                None,
                "2020-01-02 14:30Z",
                "2020-01-02 09:00:00.123456789Z",
                "2020-01-02 23:00Z",
                None,
                None,
            ],
            format="mixed",
            utc=True,
        ),
        index=dates.index,
        name=dates.name,
    )
    pd.testing.assert_series_equal(to_utc(dates), expected)


@pytest.mark.parametrize("api", TRIAL_APIS)
@pytest.mark.parametrize("bad", TIMELESS)
def test_categorical_trial_start_rejects_in_every_consumer(api, bad):
    trials = _trials().assign(made_at=pd.Categorical(["2020-01-01", bad]))
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        api(trials)


@pytest.mark.parametrize("api", WINDOW_APIS)
@pytest.mark.parametrize("bad", TIMELESS)
def test_categorical_trial_end_rejects_in_every_window_consumer(api, bad):
    trials = _trials().assign(resolve_at=pd.Categorical(["2020-01-03", bad]))
    with pytest.raises(ValueError, match=r"^resolve_at .*cannot read"):
        api(trials)


def _trials():
    return pd.DataFrame(
        {
            "forecast_key": ["a", "b"],
            "forecaster": "a",
            "target": "spx",
            "made_at": ["2020-01-01", "2020-01-02"],
            "resolve_at": ["2020-01-03", "2020-01-04"],
            "rank_score": [0.25, -0.25],
            "probability": [0.8, 0.2],
            "outcome": [1.0, 0.0],
            "policy_version": ScoringPolicy().policy_version,
        }
    )


@pytest.mark.parametrize("api", TRIAL_APIS)
def test_categorical_trial_dates_keep_numeric_order_and_consumer_results(api):
    trials = _trials().assign(
        forecast_key="a",
        made_at=pd.Categorical(["13/01/2020", "02 / 01  2020"]),
        resolve_at=pd.Categorical(["14/01/2020", "03 / 01  2020"]),
    )
    stamps = trials.assign(
        made_at=pd.to_datetime(["2020-01-13", "2020-01-02"], utc=True),
        resolve_at=pd.to_datetime(["2020-01-14", "2020-01-03"], utc=True),
    )
    actual = api(trials)
    if api is dedupe_trials:
        pd.testing.assert_frame_equal(actual, trials.iloc[[1]].reset_index(drop=True))
    elif isinstance(actual, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, api(stamps))
    else:
        np.testing.assert_allclose(actual, api(stamps))


@pytest.mark.parametrize("api", [first_print, macro_forecast_error])
@pytest.mark.parametrize("bad", TIMELESS)
def test_categorical_release_times_reject_before_period_filtering(api, bad):
    vintages = pd.DataFrame(
        {"period": ["Q1", "Q2"], "known_at": pd.Categorical(["2020-01-02", bad]), "value": 1.0}
    )
    with pytest.raises(ValueError, match=r"^known_at .*cannot read"):
        if api is first_print:
            api(vintages, "Q1")
        else:
            api(2.0, vintages, "Q1")


def test_categorical_release_times_keep_whole_column_order_and_timezone():
    vintages = pd.DataFrame(
        {
            "period": ["Q4", "Q1", "Q1", "Q2"],
            "known_at": pd.Categorical(
                ["13/01/2020", "02 / 01  2020 10:00 +0100", "Jan 2 2020 10:00Z", None]
            ),
            "value": [0.5, 1.0, 2.0, 3.0],
        }
    )
    at = pd.Timestamp("2020-01-02 10:00+0100")
    assert first_print(vintages, "Q1") == (1.0, at)
    score = macro_forecast_error(2.0, vintages, "Q1", made_at="2020-01-02 08:59Z")
    assert score.first_print_at == at
    assert score.first_print_at.utcoffset() == pd.Timedelta(hours=1)


@pytest.fixture
def timestamp_data():
    # Covers both historic partial dates and relative timestamps at any execution date,
    # with enough ex-ante observations for volatility-based metrics to be scored at HEAD.
    index = pd.date_range("1990-01-01", "2100-01-01").as_unit("ns")
    x = np.arange(len(index))
    return pd.Series(100 * np.exp(0.01 * np.sin(x) + 0.00001 * x), index=index)


def _forecast(made_at):
    return DirectionForecast("call", "a", "spx", made_at, 1, horizon=1, probability=0.8)


def _scalar_call(api, s, made_at, horizon):
    if api is anchor_position:
        return api(s.index, made_at)
    if api is end_position:
        return api(s.index, 100, made_at, horizon)
    if api is resolve_window:
        return api(s, made_at, horizon)
    if api is soft_direction_scores:
        return api(s, made_at, 1)
    if api is price_target_score:
        return api(s, made_at, horizon, 101.0)
    if api is rating_score:
        return api(s, s.pow(0.5), made_at, horizon, "buy")
    if api is score_direction_forecasts:
        return api([replace(_forecast(made_at), horizon=horizon)], {"spx": s})
    return api(s, made_at, horizon, 1)


SCALAR_APIS = [
    anchor_position,
    end_position,
    resolve_window,
    realised_hit,
    direction_score,
    value_score,
    price_target_score,
    rating_score,
    soft_direction_scores,
    score_direction_forecasts,
]


@pytest.mark.parametrize("api", SCALAR_APIS)
@pytest.mark.parametrize("bad", TIMELESS)
@pytest.mark.parametrize("horizon", [1, pd.Timedelta(days=1)])
def test_scalar_scoring_entrypoints_reject_timeless_text(timestamp_data, api, bad, horizon):
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        _scalar_call(api, timestamp_data, bad, horizon)


@pytest.mark.parametrize("field", ["made_at", "condition_deadline", "condition_met_at", "as_of"])
@pytest.mark.parametrize("bad", TIMELESS)
@pytest.mark.parametrize("horizon", [1, None])
def test_forecast_producer_rejects_before_status_gating(timestamp_data, field, bad, horizon):
    forecast = replace(_forecast("2020-01-02"), horizon=horizon, condition_deadline="2020-01-04")
    kwargs = {}
    with pytest.raises(ValueError, match=rf"^{field} .*cannot read"):
        if field == "as_of":
            kwargs[field] = bad
        else:
            forecast = replace(forecast, **{field: bad})
        score_direction_forecasts([forecast], {"spx": timestamp_data}, **kwargs)


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
@pytest.mark.parametrize("api", [parse_timestamps, to_utc])
def test_day_first_ordinal_batches_preserve_instants_in_all_text_dtypes(dtype, api):
    dates = pd.Series(
        ["13/01/2020", "02nd/01/2020", "10h 02ND / 01 20 +0100", None],
        dtype=dtype,
        index=[4, 4, 2, 2],
        name="made_at",
    )
    expected = pd.Series(
        [
            pd.Timestamp("2020-01-13"),
            pd.Timestamp("2020-01-02"),
            pd.Timestamp("2020-01-02 10:00+01:00"),
            pd.NaT,
        ],
        dtype=object,
        index=dates.index,
        name=dates.name,
    )
    if api is to_utc:
        expected = pd.to_datetime(expected, utc=True)
    pd.testing.assert_series_equal(api(dates), expected)


@pytest.mark.parametrize("field", ["made_at", "condition_deadline", "condition_met_at"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("02nd/01/2020", "2020-01-02"),
        ("01st/02/2020", "2020-02-01"),
        ("02ND / 01 20 10:00 +0100", "2020-01-02 10:00+01:00"),
        ("10h 02nd/01/2020 +0100", "2020-01-02 10:00+01:00"),
    ],
)
def test_forecast_batch_accepts_day_first_ordinals_before_shared_order(
    timestamp_data, field, text, expected
):
    at = pd.Timestamp(expected)
    anchor = "13/01/2020" + (" 00:00 +0000" if at.tz is not None else "")
    forecasts = [
        replace(
            _forecast(pd.Timestamp("2020-01-02", tz=at.tz)),
            **{
                "condition_deadline": "2020-02-02",
                "condition_met_at": "2020-01-01",
                field: value,
            },
        )
        for value in [anchor, text]
    ]
    assert getattr(forecasts[1], field) == text
    prices = timestamp_data.tz_localize("UTC") if at.tz is not None else timestamp_data
    typed = [
        replace(forecasts[0], **{field: pd.Timestamp("2020-01-13", tz="UTC" if at.tz else None)}),
        replace(forecasts[1], **{field: at}),
    ]
    pd.testing.assert_frame_equal(
        score_direction_forecasts(forecasts, {"spx": prices}),
        score_direction_forecasts(typed, {"spx": prices}),
    )
    # A singleton still uses month first, so this suffix would incorrectly mark its month.
    with pytest.raises(ValueError, match=rf"^{field} .*cannot read"):
        score_direction_forecasts(forecasts[1:], {"spx": prices})


@pytest.mark.parametrize("field", ["made_at", "condition_deadline", "condition_met_at"])
def test_forecast_batch_rejects_suffix_on_month_under_shared_order(timestamp_data, field):
    # Both spellings pass scalar construction: the second alone is February 1st.
    # In the batch the first establishes day first, making the second's suffix a month suffix.
    forecasts = [
        replace(_forecast("2020-01-02"), **{field: text}) for text in ["13/01/2020", "02/01st/2020"]
    ]
    with pytest.raises(ValueError, match=rf"^{field} .*cannot read"):
        score_direction_forecasts(forecasts, {"spx": timestamp_data})


# A numeric ordinal can be a valid day in one batch order but a month in the other.
# Construction must leave that decision to the batch; singleton scoring still rejects it.
@pytest.mark.parametrize("field", ["made_at", "condition_deadline", "condition_met_at"])
@pytest.mark.parametrize("bad", [bad for bad in TIMELESS if bad != "01st/02/2020"])
def test_direction_forecast_construction_rejects_timeless_text(field, bad):
    with pytest.raises(ValueError, match=rf"^{field} .*cannot read"):
        DirectionForecast(
            "call", "a", "spx", **{**{"made_at": "2020-01-02"}, field: bad}, direction=1
        )


@pytest.mark.parametrize("api", [utc_instant, parse_timestamp])
@pytest.mark.parametrize("bad", TIMELESS)
def test_scalar_timestamp_helpers_reject_timeless_text(api, bad):
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        api(bad, "made_at")


@pytest.mark.parametrize("field", ["deadline", "met_at", "as_of"])
@pytest.mark.parametrize("bad", TIMELESS)
def test_condition_entrypoint_rejects_timeless_text(field, bad):
    kwargs = {"deadline": "2020-01-03", "met_at": "2020-01-02", "as_of": "2020-01-04"}
    kwargs[field] = bad
    with pytest.raises(ValueError, match="cannot read"):
        condition_status(**kwargs)


@pytest.mark.parametrize("bad", TIMELESS)
def test_macro_forecast_made_at_rejects_timeless_text(bad):
    vintages = pd.DataFrame({"period": ["Q1"], "known_at": ["2100-01-01"], "value": [1.0]})
    with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
        macro_forecast_error(2.0, vintages, "Q1", made_at=bad)


@pytest.mark.parametrize("api", SCALAR_APIS)
@pytest.mark.parametrize("horizon", [1, pd.Timedelta(days=1)])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        *THURSDAY_DATES,
        ("2020-01-02T10:00:00.123456789+01:00", "2020-01-02 10:00:00.123456789+01:00"),
        ("Jan 2 2020 30m 15 +0100", "2020-01-02 15:30+01:00"),
        ("10h30 +0100 Jan 2 2020", "2020-01-02 10:30+01:00"),
        ("2-Jan-20 10:00", "2020-01-02 10:00"),
        ("2020Q1", "2020-01-01"),
        ("10:00 01/02-2020", "2020-01-02 10:00"),
        ("10:00 01/02 - 2020", "2020-01-02 10:00"),
        ("10:00 01 / 02  2020", "2020-01-02 10:00"),
        ("10:00 01/02-2020 +0100", "2020-01-02 10:00+01:00"),
        ("10:00 01 / 02  2020 -0200", "2020-01-02 10:00-02:00"),
    ],
)
def test_scalar_scoring_preserves_explicit_instants(timestamp_data, api, horizon, text, expected):
    at = pd.Timestamp(expected)
    s = timestamp_data.tz_localize("UTC") if at.tz is not None else timestamp_data
    expected_result = _scalar_call(api, s, at, horizon)
    actual = _scalar_call(api, s, text, horizon)
    if isinstance(actual, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected_result)
        assert actual.loc[0, "made_at"] == at
        assert str(actual.loc[0, "made_at"].tz) == str(at.tz)
        # Produced trials remain accepted by the rank/calibration consumers.
        pd.testing.assert_frame_equal(leaderboard(actual), leaderboard(expected_result))
        pd.testing.assert_frame_equal(calibration_table(actual), calibration_table(expected_result))
    else:
        assert actual == expected_result


def test_typed_datetimes_remain_valid_and_conditions_compare_utc(timestamp_data):
    at = pd.Timestamp("2020-01-02", tz="Europe/Zurich")
    s = timestamp_data.tz_localize("UTC")
    typed = at.to_pydatetime()
    pd.testing.assert_frame_equal(
        score_direction_forecasts([_forecast(typed)], {"spx": s}),
        score_direction_forecasts([_forecast(at)], {"spx": s}),
    )
    assert (
        condition_status("2020-01-02 10:00+0100", "2020-01-02 09:00Z", "2020-01-02 09:00") == "met"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2020-01-04T10:00:00.123456789+01:00", "2020-01-04 10:00:00.123456789+01:00"),
        ("Jan 4 2020 30m 15 +0100", "2020-01-04 15:30+01:00"),
        ("10h30 +0100 Jan 4 2020", "2020-01-04 10:30+01:00"),
        ("4-Jan-20 10:00", "2020-01-04 10:00"),
    ],
)
def test_forecast_as_of_preserves_explicit_instants(timestamp_data, text, expected):
    at = pd.Timestamp(expected)
    s = timestamp_data.tz_localize("UTC") if at.tz is not None else timestamp_data
    made = s.index[s.index.searchsorted("2020-01-02")]
    forecast = _forecast(made)
    pd.testing.assert_frame_equal(
        score_direction_forecasts([forecast], {"spx": s}, as_of=text),
        score_direction_forecasts([forecast], {"spx": s}, as_of=at),
    )


@pytest.mark.parametrize("field", ["deadline", "met_at", "as_of"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2020-01-02T10:00:00.123456789+01:00", "2020-01-02 09:00:00.123456789Z"),
        ("Jan 2 2020 30m 15 +0100", "2020-01-02 14:30Z"),
        ("10h30 +0100 Jan 2 2020", "2020-01-02 09:30Z"),
    ],
)
def test_condition_timestamps_preserve_exact_utc_instants(field, text, expected):
    at = pd.Timestamp(expected)
    # Compare at and immediately on either side of the same instant; an offset, fraction,
    # or clock-field error would change met/unmet/pending at one of these boundaries.
    for shift in [-1, 0, 1]:
        other = at + pd.Timedelta(nanoseconds=shift)
        kwargs = dict.fromkeys(["deadline", "met_at", "as_of"], other)
        assert condition_status(**{**kwargs, field: text}) == condition_status(
            **{**kwargs, field: at}
        )


@pytest.mark.parametrize("bad", TIMELESS)
def test_unused_as_of_still_rejects(bad):
    with pytest.raises(ValueError, match=r"^as_of .*cannot read"):
        score_direction_forecasts([], {}, as_of=bad)
    with pytest.raises(ValueError, match=r"^as_of .*cannot read"):
        condition_status(None, None, bad)


@pytest.mark.parametrize("clock", ["10h 30", "10h 00m 30", "30m 15", "10h30", "10:00"])
@pytest.mark.parametrize("date", ["Jan 2", "2 Jan", "01/02", ""])
@pytest.mark.parametrize("zone", ["+0100", "-0200", "UTC+01", ""])
@pytest.mark.parametrize(
    "form", ["{clock} {zone} {date}", "{clock} {date} {zone}", "{date} {clock} {zone}"]
)
def test_full_yearless_clock_matrix(clock, date, zone, form):
    bad = form.format(clock=clock, date=date, zone=zone).strip()
    for dtype in ("object", "string", "category"):
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            to_utc(pd.Series([bad], dtype=dtype, name="made_at"))
    for api in (utc_instant, parse_timestamp, _forecast):
        with pytest.raises(ValueError, match=r"^made_at .*cannot read"):
            api(bad) if api is _forecast else api(bad, "made_at")


@pytest.mark.parametrize("text", ["10:00 01/02-2020", "10:00 01 / 02  2020", "10h30 01/02-2020"])
@pytest.mark.parametrize("zone", ["", " +0100", " -0200"])
def test_macro_release_uses_normalized_date_and_timezone(text, zone):
    text += zone
    at = pd.Timestamp(f"2020-02-01 {'10:30' if text.startswith('10h') else '10:00'}{zone.strip()}")
    vintages = pd.DataFrame(
        {"period": ["Q4", "Q1"], "known_at": ["13/01/2020", text], "value": [0.0, 1.0]}
    )
    assert first_print(vintages, "Q1") == (1.0, at)
    assert first_print(vintages, "Q1")[1].tz == at.tz
    assert macro_forecast_error(2.0, vintages, "Q1").first_print_at == at


@pytest.mark.parametrize("date", ["02/01/20", "02 / 01 20", "02 01 2020", "02 01/2020"])
def test_unit_clock_before_explicit_numeric_date_preserves_column_order(date):
    dates = pd.Series(["13/01/2020", f"10h {date} +0100"], name="made_at")
    assert to_utc(dates).iloc[1] == pd.Timestamp("2020-01-02 09:00Z")


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
@pytest.mark.parametrize("date", ["02/01-2020", "02 / 01 2020", "02/01 - 2020"])
def test_normalized_numeric_dates_keep_exact_instants_in_all_text_dtypes(dtype, date):
    dates = pd.Series(
        ["13 / 01 2020", f"10:00:00.123456789 {date} +0100"],
        name="made_at",
        dtype=dtype,
        index=[4, 4],
    )
    expected = pd.Series(
        # Pandas' mixed non-ISO parser reads this fraction to microseconds at the baseline.
        [pd.Timestamp("2020-01-13", tz="UTC"), pd.Timestamp("2020-01-02 09:00:00.123456Z")],
        name="made_at",
        index=dates.index,
    )
    pd.testing.assert_series_equal(to_utc(dates), expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10:00 01/02-2020", "2020-01-02 10:00"),
        ("10:00 01/02-2020 +0100", "2020-01-02 10:00+01:00"),
        ("10:00 01 / 02 2020 -0200", "2020-01-02 10:00-02:00"),
        ("10h30 +0100 Jan 2 2020", "2020-01-02 10:30+01:00"),
        ("Jan 2 2020 10h 30", "2020-01-02 10:30"),
    ],
)
def test_scalar_helpers_share_normalized_calendar_clock_and_timezone(text, expected):
    at = pd.Timestamp(expected)
    parsed = parse_timestamp(text, "made_at")
    assert parsed == at
    assert parsed.tz == at.tz
    assert utc_instant(text, "made_at") == (at.tz_localize("UTC") if at.tz is None else at)
