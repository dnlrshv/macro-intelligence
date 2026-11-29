from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from mi.core.doc_time import effective_availability
from mi.labels.calendars import MOEX_2026, US_2025_2026, SessionCalendar, Suspension, anchor


def stamp(text):
    return datetime.fromisoformat(text)


def availability(text, **kwargs):
    at = stamp(text)
    fields = {
        "published_at": at,
        "published_at_confidence": "high",
        "available_at": at,
        "first_seen_at": at,
        "ingested_at": at,
    }
    fields.update(kwargs)
    return effective_availability(**fields)


@pytest.mark.parametrize(
    "calendar,before,expected",
    [
        (US_2025_2026, "2025-01-08T14:30:00+00:00", "2025-01-10T14:30:00+00:00"),
        (US_2025_2026, "2026-07-02T13:30:00+00:00", "2026-07-06T13:30:00+00:00"),
        (MOEX_2026, "2026-01-06T07:00:00+00:00", "2026-01-08T07:00:00+00:00"),
        (MOEX_2026, "2026-02-20T07:00:00+00:00", "2026-02-24T07:00:00+00:00"),
    ],
)
def test_holidays_exceptional_closures_and_strict_after(calendar, before, expected):
    assert anchor(calendar, availability(before)).at == stamp(expected)
    assert calendar.version
    assert calendar.sources


@pytest.mark.parametrize(
    "text,expected",
    [
        ("2026-03-06T14:29:59+00:00", "2026-03-06T14:30:00+00:00"),
        ("2026-03-06T14:30:00+00:00", "2026-03-09T13:30:00+00:00"),
        ("2026-10-30T13:30:00+00:00", "2026-11-02T14:30:00+00:00"),
    ],
)
def test_us_dst_opens_are_local_instants(text, expected):
    result = anchor(US_2025_2026, availability(text))
    assert result.at == stamp(expected)
    assert result.at.tzinfo.key == "America/New_York"
    assert (result.at.hour, result.at.minute) == (9, 30)


def test_moex_opens_are_moscow_instants_and_special_holiday_workdays():
    for text in (
        "2026-01-05T06:59:59+00:00",
        "2026-03-09T06:59:59+00:00",
        "2026-05-11T06:59:59+00:00",
    ):
        at = anchor(MOEX_2026, availability(text)).at
        assert at.tzinfo.key == "Europe/Moscow"
        assert at.hour == 10
        assert at.utcoffset() == timedelta(hours=3)
        assert at.date() == stamp(text).date()


@pytest.mark.parametrize(
    "extra",
    [
        {"date_only": True},
        {"published_at_confidence": "low"},
        {"published_at_confidence": "unknown"},
    ],
)
def test_uncertain_availability_skips_same_market_date(extra):
    result = anchor(US_2025_2026, availability("2026-06-01T00:00:00-04:00", **extra))
    assert result.at == stamp("2026-06-02T09:30:00-04:00")


def test_effective_availability_respects_available_at_revision_and_prospective_ingestion():
    doc = availability(
        "2026-06-01T01:00:00-04:00",
        available_at=stamp("2026-06-02T12:00:00-04:00"),
        ingested_at=stamp("2026-06-04T12:00:00-04:00"),
        backfill=True,
    )
    assert anchor(US_2025_2026, doc).at == stamp("2026-06-05T09:30:00-04:00")
    assert anchor(US_2025_2026, doc, prospective=False).at == stamp("2026-06-03T09:30:00-04:00")
    edited = replace(
        doc,
        edited_at=stamp("2026-06-08T12:00:00-04:00"),
        reaction_effective_at=stamp("2026-06-08T12:00:00-04:00"),
    )
    assert anchor(US_2025_2026, edited).at == stamp("2026-06-09T09:30:00-04:00")


def test_first_seen_fallback_is_conservative():
    doc = availability("2026-06-01T00:00:00-04:00", published_at=None)
    assert anchor(US_2025_2026, doc).at == stamp("2026-06-02T09:30:00-04:00")


@pytest.mark.parametrize("prospective", [True, False])
@pytest.mark.parametrize(
    "extra",
    [
        {"date_only": True},
        {"published_at_confidence": "low"},
        {"published_at_confidence": "unknown"},
        {"published_at": None},
    ],
)
@pytest.mark.parametrize(
    "text,expected,reason",
    [
        ("2026-06-01T00:00:00+00:00", "2026-06-02T10:00:00+03:00", None),
        ("2025-12-31T00:00:00+00:00", None, "calendar_out_of_range"),
        ("2026-01-01T00:00:00+00:00", "2026-01-05T10:00:00+03:00", None),
        ("2026-12-31T00:00:00+00:00", None, "calendar_out_of_range"),
    ],
)
def test_moex_uncertain_dates_and_coverage_use_market_timezone(
    text, expected, reason, extra, prospective
):
    result = anchor(MOEX_2026, availability(text, **extra), prospective=prospective)
    assert result.at == (stamp(expected) if expected else None)
    assert result.reason == reason


@pytest.mark.parametrize("confidence", ["low", "unknown"])
@pytest.mark.parametrize("published", [True, False])
def test_cross_timezone_uncertainty_recomputes_publication_or_first_seen_date(
    confidence, published
):
    doc = availability(
        "2026-06-01T01:00:00+03:00",
        published_at=stamp("2026-06-01T01:00:00+03:00") if published else None,
        published_at_tz="Europe/Moscow",
        published_at_confidence=confidence,
    )
    assert anchor(US_2025_2026, doc).at == stamp("2026-06-01T09:30:00-04:00")
    assert anchor(MOEX_2026, doc).at == stamp("2026-06-02T10:00:00+03:00")


@pytest.mark.parametrize("published_at_tz", [None, "UTC", "date_only:Europe/Moscow"])
def test_date_only_publication_retains_q1a_date_across_markets(published_at_tz):
    doc = availability("2026-06-01T00:00:00+00:00", date_only=True, published_at_tz=published_at_tz)
    assert anchor(US_2025_2026, doc).at == stamp("2026-06-02T09:30:00-04:00")
    assert anchor(MOEX_2026, doc).at == stamp("2026-06-02T10:00:00+03:00")


@pytest.mark.parametrize("extra", [{"date_only": True}, {"published_at_confidence": "low"}])
def test_moex_uncertain_real_availability_and_revision_floors(extra):
    doc = availability(
        "2026-06-01T00:00:00+00:00",
        available_at=stamp("2026-06-02T08:00:00+03:00"),
        ingested_at=stamp("2026-06-03T08:00:00+03:00"),
        **extra,
    )
    assert anchor(MOEX_2026, doc, prospective=False).at == stamp("2026-06-03T10:00:00+03:00")
    assert anchor(MOEX_2026, doc).at == stamp("2026-06-04T10:00:00+03:00")
    edited = replace(doc, edited_at=stamp("2026-06-04T08:00:00+03:00"))
    assert anchor(MOEX_2026, edited, prospective=False).at == stamp("2026-06-05T10:00:00+03:00")


@pytest.mark.parametrize("text", ["2024-12-31T12:00:00+00:00", "2026-12-31T22:00:00+00:00"])
def test_calendar_coverage_never_guesses_weekdays(text):
    result = anchor(US_2025_2026, availability(text))
    assert result.at is None
    assert result.reason == "calendar_out_of_range"


def test_suspension_is_asset_specific_and_does_not_move_session_grid():
    suspension = Suspension(
        "SBER",
        stamp("2026-06-01T00:00:00+03:00"),
        stamp("2026-06-03T00:00:00+03:00"),
        "fixture suspension",
    )
    calendar = replace(MOEX_2026, version="moex/fixture-suspension-v1", suspensions=(suspension,))
    at = anchor(calendar, availability("2026-06-01T00:00:00+03:00")).at
    assert at.date() == date(2026, 6, 1)
    assert calendar.is_suspended("SBER", at)
    assert not calendar.is_suspended("SBERP", at)
    assert not calendar.is_suspended("SBER", suspension.end)
    assert calendar.opens == MOEX_2026.opens


def test_calendar_rejects_naive_duplicate_unsorted_wrong_zone_and_unexplained_gaps():
    for opens in (
        (datetime(2026, 1, 5),),
        (MOEX_2026.opens[0],) * 2,
        tuple(reversed(MOEX_2026.opens)),
        (datetime(2026, 1, 5, tzinfo=UTC),),
    ):
        with pytest.raises(ValueError):
            replace(MOEX_2026, opens=opens)
    with pytest.raises(ValueError):
        replace(MOEX_2026, opens=MOEX_2026.opens[1:])
    assert isinstance(US_2025_2026, SessionCalendar)


def test_uncertain_later_effective_availability_also_skips_its_calendar_date():
    doc = availability(
        "2026-06-01T00:00:00-04:00",
        published_at_confidence="low",
        available_at=stamp("2026-06-03T08:00:00-04:00"),
        ingested_at=stamp("2026-06-03T08:00:00-04:00"),
    )
    assert anchor(US_2025_2026, doc).at == stamp("2026-06-04T09:30:00-04:00")


def test_moex_2022_exceptional_equity_shutdown_fixture():
    import json
    from pathlib import Path
    from zoneinfo import ZoneInfo

    fixture = json.loads(
        (Path(__file__).parent / "fixtures/moex_equity_crisis_2022.json").read_text()
    )
    calendar = SessionCalendar(
        "MOEX",
        fixture["version"],
        fixture["timezone"],
        date.fromisoformat(fixture["start"]),
        date.fromisoformat(fixture["end"]),
        tuple(stamp(at).replace(tzinfo=ZoneInfo(fixture["timezone"])) for at in fixture["opens"]),
        tuple(
            (date.fromisoformat(day), "exceptional_equity_shutdown")
            for day in fixture["closed_weekdays"]
        ),
        tuple(fixture["sources"]),
    )
    result = anchor(calendar, availability("2022-02-25T10:00:00+03:00"))
    assert result.at == stamp("2022-03-24T10:00:00+03:00")
    assert result.reason is None


def test_us_early_close_retains_open_and_federal_bank_holidays_can_be_sessions():
    for day in (
        "2025-07-03",
        "2025-11-28",
        "2025-12-24",
        "2026-11-27",
        "2026-12-24",
        "2026-10-12",
        "2026-11-11",
    ):
        local = stamp(f"{day}T09:29:59-04:00")
        # Use IANA local time because the UTC offset changes seasonally.
        from zoneinfo import ZoneInfo

        local = local.replace(tzinfo=ZoneInfo("America/New_York"))
        result = anchor(US_2025_2026, availability(local.isoformat()))
        assert result.at.date() == local.date()
        assert (result.at.hour, result.at.minute) == (9, 30)
