import math
import re

import numpy as np
import pandas as pd
import pytest

from mi.scoring.information import direction_information, information_score
from mi.scoring.macro import first_print, macro_forecast_error
from mi.scoring.policy import ScoringPolicy
from mi.scoring.series import ScoringDataError, TargetSpec

NEW_YORK = "America/New_York"


def test_consensus_call_carries_zero_information():
    sc = information_score(2.5, 2.5, 4.0)
    assert sc.deviation == 0
    assert sc.gain == 0.0
    assert math.isnan(sc.bold_hit)


def test_bold_call_right_and_wrong_vs_consensus():
    right = information_score(forecast_value=4.0, reference_value=2.5, actual_value=4.2, scale=0.5)
    assert right.gain == pytest.approx((1.7 - 0.2) / 0.5)
    assert right.bold_hit == 1.0
    wrong = information_score(1.0, 2.5, 4.2, scale=0.5)
    assert wrong.gain == pytest.approx((1.7 - 3.2) / 0.5)
    assert wrong.bold_hit == 0.0


def test_reference_must_be_external_not_corpus():
    information_score(1.0, 2.0, 3.0, reference_kind="market_implied")
    with pytest.raises(ValueError, match="external"):
        information_score(1.0, 2.0, 3.0, reference_kind="corpus")
    with pytest.raises(ValueError):
        direction_information(+1, 5.0, 4.5, 4.0, reference_kind="corpus")


def test_direction_vs_market_implied_path():
    # Policy rate 5.00, OIS implies 4.50 at horizon, outcome 4.75.
    dovish = direction_information(-1, start_value=5.0, reference_value=4.5, actual_value=4.75)
    assert dovish.agrees_with_reference
    assert dovish.hit_vs_reference == 0.0  # rates fell, but by less than priced: no information
    hawkish = direction_information(+1, 5.0, 4.5, 4.75)
    assert not hawkish.agrees_with_reference
    assert hawkish.hit_vs_reference == 1.0
    # On an inverted quote the call maps through the target spec.
    inv = direction_information(-1, 5.0, 4.5, 4.75, target=TargetSpec(quote_direction=-1))
    assert inv.hit_vs_reference == 1.0


def _vintages() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period": ["2024Q1", "2024Q1", "2024Q1", "2024Q2"],
            "known_at": pd.to_datetime(["2024-06-27", "2024-04-25", "2024-05-30", "2024-07-25"]),
            "value": [1.4, 1.6, 1.3, 2.8],
        }
    )


def test_first_print_ignores_later_revisions():
    value, at = first_print(_vintages(), "2024Q1")
    assert value == 1.6
    assert at == pd.Timestamp("2024-04-25")


def test_macro_error_vs_first_print_and_consensus():
    sc = macro_forecast_error(2.0, _vintages(), "2024Q1", consensus=2.5, scale=0.4)
    assert sc.first_print == 1.6
    assert sc.error == pytest.approx(0.4)
    assert sc.abs_error == pytest.approx(0.4)
    assert sc.information is not None
    assert sc.information.reference_kind == "consensus"
    assert sc.information.gain == pytest.approx((0.9 - 0.4) / 0.4)
    assert macro_forecast_error(2.0, _vintages(), "2024Q1").information is None


def test_macro_rejects_forecast_made_after_first_print_and_missing_period():
    with pytest.raises(ScoringDataError):
        macro_forecast_error(2.0, _vintages(), "2024Q1", made_at=pd.Timestamp("2024-05-01"))
    with pytest.raises(ScoringDataError):
        macro_forecast_error(2.0, _vintages(), "2023Q4")


def test_information_policy_version():
    pol = ScoringPolicy(policy_version="c/2")
    assert information_score(1, 2, 3, policy=pol).policy_version == "c/2"
    assert macro_forecast_error(2.0, _vintages(), "2024Q2", policy=pol).policy_version == "c/2"


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_missing_first_print_is_not_replaced_by_revision(bad):
    vintages = pd.DataFrame(
        {
            "period": ["Q1", "Q1"],
            "known_at": pd.to_datetime(["2024-04-01", "2024-05-01"]),
            "value": [bad, 3.0],
        }
    )
    with pytest.raises(ScoringDataError, match="first print"):
        first_print(vintages, "Q1")
    # A forecast made after the real first release must not be scored against the revision.
    with pytest.raises(ScoringDataError):
        macro_forecast_error(3.0, vintages, "Q1", made_at=pd.Timestamp("2024-04-15"))


@pytest.mark.parametrize(
    "known_at",
    [
        ["2024-04-25", "2024-05-30T12:00:00"],
        ["2024-04-25", "2024-05-30T12:00:00Z"],
        ["2024-04-25T08:30:00-04:00", "2024-05-30T12:30:00Z"],
        [pd.Timestamp("2024-04-25"), pd.Timestamp("2024-05-30", tz="UTC")],
        ["April 25, 2024", pd.Timestamp("2024-05-30 08:30", tz=NEW_YORK)],
    ],
    ids=["date_and_time", "date_and_z", "offset_and_z", "naive_and_utc", "text_and_zone"],
)
def test_first_print_from_release_times_in_mixed_forms_and_zones(known_at):
    """First print on 25 April, revision on 30 May, the two release times written in different
    forms or zones. Reading them in one format, or comparing naive with aware times, failed before
    any value was looked at."""
    v = pd.DataFrame({"period": "Q1", "known_at": known_at, "value": [1.6, 1.3]})
    assert first_print(v, "Q1")[0] == 1.6
    sc = macro_forecast_error(2.0, v, "Q1", made_at=pd.Timestamp("2024-04-24"))
    assert sc.first_print == 1.6
    assert sc.error == pytest.approx(0.4)


def test_first_print_is_the_earliest_release_in_utc():
    """Two releases late on 25 April: 20:00 in New York (00:00 UTC on the 26th) and 23:00 UTC. By
    wall clock, text or row order the New York release comes first; in UTC the other one does."""
    v = pd.DataFrame(
        {
            "period": "Q1",
            "known_at": ["2024-04-25T20:00:00-04:00", "2024-04-25T23:00:00Z"],
            "value": [1.3, 1.6],
        }
    )
    assert first_print(v, "Q1") == (1.6, pd.Timestamp("2024-04-25 23:00", tz="UTC"))
    # The earliest release is still picked before its value is looked at: missing stays missing.
    with pytest.raises(ScoringDataError, match="first print"):
        first_print(v.assign(value=[1.3, np.nan]), "Q1")
    # Two offsets of one instant are one release, so different values there conflict.
    same = v.assign(known_at=["2024-04-25T19:00:00-04:00", "2024-04-25T23:00:00Z"])
    with pytest.raises(ValueError, match="conflicting first-print values"):
        first_print(same, "Q1")
    assert first_print(same.assign(value=1.6), "Q1")[0] == 1.6


@pytest.mark.parametrize(
    ("released", "made_at", "scored"),
    [
        ("2024-04-25T08:30:00-04:00", pd.Timestamp("2024-04-25 12:00"), True),  # naive: UTC
        ("2024-04-25T08:30:00-04:00", pd.Timestamp("2024-04-25 13:00"), False),
        (pd.Timestamp("2024-04-25 12:30"), pd.Timestamp("2024-04-25 08:00", tz=NEW_YORK), True),
        (pd.Timestamp("2024-04-25 12:30"), "2024-04-25T09:00:00-04:00", False),
    ],
)
def test_forecast_cutoff_compares_release_and_forecast_in_utc(released, made_at, scored):
    """The first print came out at 12:30 UTC (08:30 in New York). A forecast is scored only if it
    was made before that instant, whichever zone either time is written in; naive times are UTC.
    Comparing a naive with an aware time raised TypeError."""
    known_at = [released, "2024-05-30T12:30:00Z"]
    v = pd.DataFrame({"period": "Q1", "known_at": known_at, "value": [1.6, 1.3]})
    if scored:
        assert macro_forecast_error(2.0, v, "Q1", made_at=made_at).first_print == 1.6
    else:
        with pytest.raises(ScoringDataError, match="before the forecast"):
            macro_forecast_error(2.0, v, "Q1", made_at=made_at)


def test_release_dates_read_the_same_whichever_period_is_asked():
    """known_at written day first, which only Q4's 13/04/2024 shows. Read with Q1's rows alone,
    01/05/2024 and 02/05/2024 became 5 January and 5 February, and a forecast made on 1 March
    looked late for a first print released on 1 May."""
    v = pd.DataFrame(
        {
            "period": ["Q4", "Q1", "Q1"],
            "known_at": ["13/04/2024", "02/05/2024", "01/05/2024"],
            "value": [0.9, 1.3, 1.6],
        }
    )
    sc = macro_forecast_error(2.0, v, "Q1", made_at=pd.Timestamp("2024-03-01"))
    assert (sc.first_print, sc.first_print_at) == (1.6, pd.Timestamp("2024-05-01"))


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (pd.Timestamp("2024-04-25 08:30", tz=NEW_YORK), "2024-04-25 08:30:00-04:00"),
        ("2024-04-25T08:30:00-04:00", "2024-04-25 08:30:00-04:00"),
        ("2024-04-25 12:30", "2024-04-25 12:30:00"),  # naive stays naive
    ],
)
def test_first_print_time_comes_back_as_the_table_gives_it(given, expected):
    """The revision is a UTC time, so the column mixes zones; the first print's release time still
    comes back in its own zone, or naive."""
    v = pd.DataFrame(
        {
            "period": "Q1",
            "known_at": [given, pd.Timestamp("2024-05-30", tz="UTC")],
            "value": [1.6, 1.3],
        }
    )
    assert str(first_print(v, "Q1")[1]) == expected


@pytest.mark.parametrize(
    ("known_at", "bad"),
    [
        (["2024-04-25", "2024-02-30"], "2024-02-30"),  # no such day
        (["01/05/2024", "13/05/2024"], "13/05/2024"),  # month first, then day first
        (["01/02/2020", "13/01 2020"], "13/01 2020"),  # mixed separators, wrong order
        (["2020-01-01", "10:00 Jan 2"], "10:00 Jan 2"),
        (["2020-01-01", "10:00 January 2"], "10:00 January 2"),
        (["2020-01-01", "10:00 2 Jan"], "10:00 2 Jan"),
        (["01/02/2020", "13/01  2020"], "13/01  2020"),
        (["01/02/2020", "13 / 01 - 2020"], "13 / 01 - 2020"),
        (["2020-01-01", "10:00 +0100 Jan 2"], "10:00 +0100 Jan 2"),
        (["2020-01-01", "10:00 -0200 Jan 2"], "10:00 -0200 Jan 2"),
        (["2020-01-01", "10:00 +01 Jan 2"], "10:00 +01 Jan 2"),
        (["2020-01-01", "10:00 GMT+01 Jan 2"], "10:00 GMT+01 Jan 2"),
        (["2020-01-01", "10:00 UTC+01 Jan 2"], "10:00 UTC+01 Jan 2"),
        (["2020-01-01", "10:00 +0100"], "10:00 +0100"),
        (["2020-01-01", "10:00 +0100 01/02"], "10:00 +0100 01/02"),
        (["2020-01-01", "10:00:0 +0100 Jan 2"], "10:00:0 +0100 Jan 2"),
        (["2020-01-01", "10:00:00,12 +0100 Jan 2"], "10:00:00,12 +0100 Jan 2"),
        (["2020-01-01", "10:00:0 +0100 01/02"], "10:00:0 +0100 01/02"),
        (["2020-01-01", "10:00:00,12 +0100 01/02"], "10:00:00,12 +0100 01/02"),
        (["2020-01-01", "10:00:0 +0100"], "10:00:0 +0100"),
        (["2020-01-01", "10:00:00,12 +0100"], "10:00:00,12 +0100"),
        (["2020-01-01", "10:00:0 a.m. +0100 Jan 2"], "10:00:0 a.m. +0100 Jan 2"),
        (["2020-01-01", "10:00:0 a.m. +0100 01/02"], "10:00:0 a.m. +0100 01/02"),
        (["2020-01-01", "10:00:0 a.m. +0100"], "10:00:0 a.m. +0100"),
        (["2020-01-01", "10:00:0.12 a.m. +0100 Jan 2"], "10:00:0.12 a.m. +0100 Jan 2"),
        (["2020-01-01", "10:00:0,12 p.m. +0100 01/02"], "10:00:0,12 p.m. +0100 01/02"),
        (["2020-01-01", "10:00Z +0100 Jan 2"], "10:00Z +0100 Jan 2"),
        (["2020-01-01", "10:00Z +0100 01/02"], "10:00Z +0100 01/02"),
        (["2020-01-01", "10:00Z +0100"], "10:00Z +0100"),
    ],
)
def test_unreadable_release_time_raises_for_every_period(known_at, bad):
    """known_at is read whole, so a value it cannot read, here in Q2, fails Q1 too."""
    v = pd.DataFrame({"period": ["Q1", "Q2"], "known_at": known_at, "value": [1.6, 1.3]})
    with pytest.raises(ValueError, match=rf"^known_at .*cannot read {re.escape(str([bad]))}$"):
        first_print(v, "Q1")
    with pytest.raises(ValueError, match=rf"^known_at .*cannot read {re.escape(str([bad]))}$"):
        macro_forecast_error(2.0, v, "Q1", made_at="2019-12-31")


@pytest.mark.parametrize("revision", ["01/02-2020", "01/02  2020", "01/02\t2020", "01 / 02 - 2020"])
def test_mixed_numeric_separators_preserve_first_print_and_forecast_cutoff(revision):
    v = pd.DataFrame({"period": "Q1", "known_at": ["13/01/2020", revision], "value": [1.6, 1.3]})
    assert first_print(v, "Q1") == (1.6, pd.Timestamp("2020-01-13"))
    score = macro_forecast_error(2.0, v, "Q1", made_at="2020-01-10")
    assert score.first_print == 1.6
    with pytest.raises(ScoringDataError, match="before the forecast"):
        macro_forecast_error(2.0, v, "Q1", made_at="2020-01-20")


@pytest.mark.parametrize(
    "made_at",
    [
        "10:00 Jan 2",
        "10:00 January 2",
        "10:00 2 Jan",
        "10:00 +0100 Jan 2",
        "10:00 -0200 Jan 2",
        "10:00 +01 Jan 2",
        "10:00 GMT+01 Jan 2",
        "10:00 UTC+01 Jan 2",
        "10:00 +0100",
        "10:00 +0100 01/02",
        "10:00:0 +0100 Jan 2",
        "10:00:00,12 +0100 Jan 2",
        "10:00:0 +0100 01/02",
        "10:00:00,12 +0100 01/02",
        "10:00:0 +0100",
        "10:00:00,12 +0100",
        "10:00:0 a.m. +0100 Jan 2",
        "10:00:0 a.m. +0100 01/02",
        "10:00:0 a.m. +0100",
        "10:00:0.12 a.m. +0100 Jan 2",
        "10:00:0,12 p.m. +0100 01/02",
        "10:00Z +0100 Jan 2",
        "10:00Z +0100 01/02",
        "10:00Z +0100",
    ],
)
def test_macro_forecast_time_requires_an_explicit_year(made_at):
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([made_at]))}$"):
        macro_forecast_error(2.0, _vintages(), "2024Q1", made_at=made_at)


@pytest.mark.parametrize("released", ["2020-01-02 10", "10:00 Jan 2 20", "10:00 2 Jan 20"])
def test_explicit_year_release_times_preserve_macro_chronology(released):
    v = pd.DataFrame({"period": ["Q1"], "known_at": [released], "value": [1.6]})
    assert first_print(v, "Q1") == (1.6, pd.Timestamp("2020-01-02 10:00"))
    assert macro_forecast_error(2.0, v, "Q1", made_at="09:00 Jan 2 20").first_print == 1.6
    with pytest.raises(ScoringDataError, match="before the forecast"):
        macro_forecast_error(2.0, v, "Q1", made_at="2020-01-02 10")


@pytest.mark.parametrize(
    ("clock", "utc_clock"),
    [
        ("10:00:0", "09:00:00"),
        ("10:00:00,12", "09:00:00.12"),
        ("10:00:0 a.m.", "09:00:00"),
        ("10:00:0.12 a.m.", "09:00:00.12"),
        ("10:00:00,12 a.m.", "09:00:00.12"),
        ("10:00:00,12 p.m.", "21:00:00.12"),
        ("10:00:00,12Z", "10:00:00.12"),
    ],
)
@pytest.mark.parametrize("form", ["{clock} +0100 Jan 2 20", "Jan 2 2020 {clock} +0100"])
def test_complete_clocks_preserve_first_print_and_forecast_cutoff(clock, utc_clock, form):
    released = form.format(clock=clock)
    at = pd.Timestamp(f"2020-01-02 {utc_clock}", tz="UTC")
    later = (at + pd.Timedelta(milliseconds=10)).isoformat()
    v = pd.DataFrame(
        {
            "period": "Q1",
            "known_at": [later, released],
            "value": [1.3, 1.6],
        }
    )
    assert first_print(v, "Q1") == (1.6, at)
    before = (at - pd.Timedelta(milliseconds=10)).isoformat()
    assert macro_forecast_error(2.0, v, "Q1", made_at=before).first_print == 1.6
    # Check the fallback clock form as both a release and a forecast time, including equality.
    after = v.assign(known_at=["2020-01-03", later])
    assert macro_forecast_error(2.0, after, "Q1", made_at=released).first_print == 1.6
    with pytest.raises(ScoringDataError, match="before the forecast"):
        macro_forecast_error(2.0, v, "Q1", made_at=released)


@pytest.mark.parametrize("clock", ["10AM", "10a.m.", "10h00m"])
@pytest.mark.parametrize("date", ["02 / 01  2020", "Jan 2 2020", "2020-01-02"])
@pytest.mark.parametrize("form", ["{clock} +0100 {date}", "{date} {clock} UTC +0100"])
def test_compact_clock_column_order_selects_macro_first_print(clock, date, form):
    released = form.format(clock=clock, date=date)
    v = pd.DataFrame({"period": "Q1", "known_at": ["13/01/2020", released], "value": [1.3, 1.6]})
    # The anchor supplies the inferred numeric format, so a later numeric clock uses
    # pandas' mixed parser, which gives UTC precedence over its following offset.
    hour = 10 if date == "02 / 01  2020" and form.startswith("{date}") else 9
    at = pd.Timestamp(f"2020-01-02 {hour}:00", tz="UTC")
    assert first_print(v, "Q1") == (1.6, at)
    assert macro_forecast_error(2.0, v, "Q1", made_at="2020-01-02 08:59").first_print == 1.6
    with pytest.raises(ScoringDataError, match="before the forecast"):
        macro_forecast_error(2.0, v, "Q1", made_at=released)


@pytest.mark.parametrize(
    ("released", "utc_clock"),
    [
        ("10AM Jan 2 2020 +0100", "09:00"),
        ("10a.m. Jan 2 2020 +0100", "09:00"),
        ("10h00m Jan 2 2020 +0100", "09:00"),
        ("10h00 +0100 Jan 2 2020", "09:00"),
        ("Jan 2 2020 10h30", "10:30"),
        ("10h00m30 Jan 2 2020 +0100", "09:00:30"),
        ("Jan 2 2020 30m15", "15:30"),
        ("Jan 2 2020 30s", "00:00:30"),
    ],
)
def test_calendar_year_and_unit_clocks_preserve_macro_errors_and_cutoffs(released, utc_clock):
    at = pd.Timestamp(f"2020-01-02 {utc_clock}", tz="UTC")
    as_given = at if "+0100" in released else at.tz_localize(None)
    before, later = (at + pd.Timedelta(milliseconds=ms) for ms in (-10, 10))
    v = pd.DataFrame({"period": "Q1", "known_at": [later, released], "value": [1.3, 1.6]})
    assert first_print(v, "Q1") == (1.6, as_given)
    score = macro_forecast_error(2.0, v, "Q1", made_at=before)
    assert (score.first_print, score.first_print_at) == (1.6, as_given)
    assert score.error == pytest.approx(0.4)
    assert score.abs_error == pytest.approx(0.4)
    assert macro_forecast_error(2.0, v.iloc[[0]], "Q1", made_at=released).first_print == 1.3
    with pytest.raises(ScoringDataError, match="before the forecast"):
        macro_forecast_error(2.0, v, "Q1", made_at=released)
    bad = released.replace("2020 ", "").replace(" 2020", "")
    with pytest.raises(ValueError, match=rf"^known_at .*cannot read {re.escape(str([bad]))}$"):
        first_print(v.assign(known_at=[later, bad]), "Q1")
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        macro_forecast_error(2.0, v, "Q1", made_at=bad)


def test_spaced_final_clock_field_and_offset_preserve_macro_chronology():
    released = "Jan 2 2020 30m 15 +0100"
    at = pd.Timestamp("2020-01-02 14:30", tz="UTC")
    before, later = (at + pd.Timedelta(milliseconds=ms) for ms in (-10, 10))
    v = pd.DataFrame({"period": "Q1", "known_at": [later, released], "value": [1.3, 1.6]})
    assert first_print(v, "Q1") == (1.6, at)
    score = macro_forecast_error(2.0, v, "Q1", made_at=before)
    assert score.first_print_at == at
    assert score.error == pytest.approx(0.4)
    assert macro_forecast_error(2.0, v.iloc[[0]], "Q1", made_at=released).first_print == 1.3
    with pytest.raises(ScoringDataError, match="before the forecast"):
        macro_forecast_error(2.0, v, "Q1", made_at=released)
    bad = "Jan 2 30m 15 +0100"
    with pytest.raises(ValueError, match=rf"^known_at .*cannot read {re.escape(str([bad]))}$"):
        first_print(v.assign(known_at=[later, bad]), "Q1")
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        macro_forecast_error(2.0, v, "Q1", made_at=bad)


@pytest.mark.parametrize("relative", ["now", "today"])
@pytest.mark.parametrize("api", [first_print, macro_forecast_error])
def test_relative_release_times_reject_even_in_another_period(relative, api):
    v = pd.DataFrame(
        {"period": ["Q1", "Q2"], "known_at": ["2020-01-02", relative], "value": [1.6, 1.3]}
    )
    with pytest.raises(ValueError, match=rf"^known_at .*cannot read {re.escape(str([relative]))}$"):
        if api is first_print:
            api(v, "Q1")
        else:
            api(2.0, v, "Q1", made_at="2020-01-01")


@pytest.mark.parametrize("relative", ["now", "today"])
def test_relative_macro_forecast_times_reject(relative):
    v = pd.DataFrame({"period": ["Q1"], "known_at": ["2200-01-02"], "value": [1.6]})
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([relative]))}$"):
        macro_forecast_error(2.0, v, "Q1", made_at=relative)
