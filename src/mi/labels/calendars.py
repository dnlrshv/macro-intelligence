"""Finite, versioned main-session schedules and Q1a anchoring."""

from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from mi.core.doc_time import EffectiveAvailability, effective_availability


def aware(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("an aware instant is required")
    return value


@dataclass(frozen=True)
class Suspension:
    asset: str
    start: datetime
    end: datetime
    reason: str

    def __post_init__(self) -> None:
        if not self.asset or not self.reason or aware(self.start) >= aware(self.end):
            raise ValueError("suspension requires asset, reason, and start < end")


@dataclass(frozen=True)
class SessionCalendar:
    name: str
    version: str
    timezone: str
    start: date
    end: date
    opens: tuple[datetime, ...]
    closures: tuple[tuple[date, str], ...]
    sources: tuple[str, ...]
    suspensions: tuple[Suspension, ...] = ()

    def __post_init__(self) -> None:
        ZoneInfo(self.timezone)
        if not self.name or not self.version or not self.sources or self.start > self.end:
            raise ValueError("calendar needs identity, sources and bounded coverage")
        for field in (self.opens, self.closures, self.sources, self.suspensions):
            if not isinstance(field, tuple):
                raise ValueError("calendar contents must be immutable tuples")
        if any(aware(at).tzinfo != ZoneInfo(self.timezone) for at in self.opens):
            raise ValueError("opens must retain the calendar IANA timezone")
        if any(a >= b for a, b in zip(self.opens, self.opens[1:], strict=False)):
            raise ValueError("opens must be unique and strictly increasing")
        days = {at.date() for at in self.opens}
        closed = dict(self.closures)
        if len(days) != len(self.opens) or len(closed) != len(self.closures):
            raise ValueError("duplicate session or closure date")
        if days & closed.keys() or any(not reason for reason in closed.values()):
            raise ValueError("closure must have a reason and cannot also be open")
        if any(not self.start <= day <= self.end for day in days | closed.keys()):
            raise ValueError("dates outside declared coverage")
        day = self.start
        while day <= self.end:
            if day.weekday() < 5 and day not in days and day not in closed:
                raise ValueError(f"unexplained missing weekday {day}")
            day += timedelta(days=1)

    def is_suspended(self, asset: str, at: datetime) -> bool:
        return any(s.asset == asset and s.start <= aware(at) < s.end for s in self.suspensions)


@dataclass(frozen=True)
class Anchor:
    at: datetime | None
    reason: str | None = None


def anchor(
    calendar: SessionCalendar, availability: EffectiveAvailability, *, prospective: bool = True
) -> Anchor:
    """First main open strictly after availability; uncertainty follows Q1a's date rule.

    Even retrospective labels cannot predate stored ``available_at``. Prospective mode
    additionally floors at ingestion/first-seen/revision time using Q1a's helper.
    """
    # Q1a's uncertainty cutoff is synthetic local end-of-day. Recompute it for
    # each market rather than converting an end-of-day built in another timezone.
    effective = effective_availability(
        published_at=availability.published_at,
        published_at_confidence=availability.published_at_confidence,
        published_at_tz=availability.published_at_tz,
        date_only=availability.date_only,
        first_seen_at=availability.first_seen_at,
        ingested_at=availability.ingested_at,
        available_at=availability.available_at,
        edited_at=availability.edited_at,
        forward_origin_at=availability.forward_origin_at,
        backfill=availability.backfill,
        content_version=availability.content_version,
        market_tz=calendar.timezone,
    )
    effective = replace(
        effective,
        reaction_effective_at=max(effective.reaction_effective_at, effective.available_at),
    )
    base_at = effective.published_at or effective.first_seen_at
    cutoff = max(
        base_at,
        effective.available_at,
        effective.edited_at or base_at,
    )
    if prospective:
        cutoff = max(cutoff, effective.prospective_available_at)
    if effective.anchors_next_session_open:
        # Floor dates and coverage use real timestamps, never the synthetic EOD.
        # Later availability/ingestion/revision dates are also skipped.
        cutoff_date = cutoff.astimezone(ZoneInfo(calendar.timezone)).date()
        effective = replace(
            effective,
            anchor_calendar_date=max(effective.anchor_calendar_date or cutoff_date, cutoff_date),
        )
    if cutoff.astimezone(ZoneInfo(calendar.timezone)).date() < calendar.start:
        return Anchor(None, "calendar_out_of_range")
    result = effective.anchor_session_open(
        calendar.opens, market_tz=calendar.timezone, prospective_only=prospective
    )
    if result is None:
        return Anchor(None, "calendar_out_of_range")
    return Anchor(result.astimezone(ZoneInfo(calendar.timezone)))


def _snapshot(name, version, timezone, start, end, clock, closures, sources):
    closed = tuple((date.fromisoformat(day), reason) for day, reason in closures)
    excluded = {day for day, _ in closed}
    opens = []
    day = date.fromisoformat(start)
    last = date.fromisoformat(end)
    while day <= last:
        if day.weekday() < 5 and day not in excluded:
            opens.append(datetime.combine(day, clock, ZoneInfo(timezone)))
        day += timedelta(days=1)
    return SessionCalendar(
        name, version, timezone, date.fromisoformat(start), last, tuple(opens), closed, sources
    )


# A main-session policy, not a federal/business-day calendar. Half-days retain their open.
US_2025_2026 = _snapshot(
    "US",
    "nyse-main/2025-2026.1",
    "America/New_York",
    "2025-01-01",
    "2026-12-31",
    time(9, 30),
    (
        *tuple(
            (day, "exchange_holiday")
            for day in (
                "2025-01-01",
                "2025-01-20",
                "2025-02-17",
                "2025-04-18",
                "2025-05-26",
                "2025-06-19",
                "2025-07-04",
                "2025-09-01",
                "2025-11-27",
                "2025-12-25",
                "2026-01-01",
                "2026-01-19",
                "2026-02-16",
                "2026-04-03",
                "2026-05-25",
                "2026-06-19",
                "2026-07-03",
                "2026-09-07",
                "2026-11-26",
                "2026-12-25",
            )
        ),
        ("2025-01-09", "exceptional_closure_carter"),
    ),
    (
        "https://ir.theice.com/press/news-details/2024/NYSE-Group-Announces-2025-2026-and-2027-Holiday-and-Early-Closings-Calendar/default.aspx",
        "https://ir.theice.com/press/news-details/2024/The-New-York-Stock-Exchange-Will-Close-Markets-on-January-9-to-Honor-the-Passing-of-Former-President-Jimmy-Carter-on-National-Day-of-Mourning/default.aspx",
        "https://www.nyse.com/markets/hours-calendars",
    ),
)

MOEX_2026 = _snapshot(
    "MOEX",
    "moex-main/2026.1",
    "Europe/Moscow",
    "2026-01-01",
    "2026-12-31",
    time(10),
    tuple(
        (day, "exchange_holiday")
        for day in (
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
            "2026-01-04",
            "2026-01-07",
            "2026-02-23",
            "2026-03-08",
            "2026-05-01",
            "2026-05-09",
            "2026-06-12",
            "2026-11-04",
            "2026-12-31",
        )
    ),
    ("https://www.moex.com/n94207", "https://www.moex.com/s3095"),
)
