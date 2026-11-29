"""Pure insight evaluation; inputs are already-loaded forecast and calendar records."""

from __future__ import annotations

import math
import re
from calendar import monthrange
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from statistics import median
from typing import Any

VALID_RELEASE_KINDS = frozenset({"cpi", "nfp", "central_bank"})
DIRECTION_NAMES = {-1: "down", 0: "flat", 1: "up"}


@dataclass(frozen=True, slots=True)
class ForecastCall:
    """Minimal normalized forecast input shared by all insight evaluators."""

    id: str
    target_id: str
    forecaster_id: str
    direction: int | None
    made_at: datetime
    skill: float | None = None
    value_level: float | None = None
    conviction: float | None = None
    revision_of_id: str | None = None
    active: bool = True
    title: str | None = None
    forecaster_name: str | None = None
    horizon_end: datetime | None = None
    reference_period: str | None = None

    @property
    def display_name(self) -> str:
        return self.forecaster_name or self.forecaster_id

    def __post_init__(self) -> None:
        if self.direction not in (None, -1, 0, 1):
            raise ValueError("direction must be -1, 0, 1 or None")
        if self.made_at.tzinfo is None or self.made_at.utcoffset() is None:
            raise ValueError("made_at must be timezone-aware")
        if self.horizon_end is not None and (
            self.horizon_end.tzinfo is None or self.horizon_end.utcoffset() is None
        ):
            raise ValueError("horizon_end must be timezone-aware")
        for value, name in ((self.skill, "skill"), (self.conviction, "conviction")):
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")


@dataclass(frozen=True, slots=True)
class ConsensusInsight:
    """Identity-normalized consensus with raw call counts in n_forecasts/directions."""

    target_id: str
    n_forecasts: int
    unweighted: float
    skill_weighted: float
    top_decile: float | None
    diverges: bool
    directions: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class InsightAlert:
    kind: str
    target_id: str
    forecaster_id: str | None
    message: str
    forecast_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RevisionInsight:
    alert: InsightAlert
    baseline_up_rate: float
    baseline_n: int
    surprise_z: float | None
    capitulation: bool


@dataclass(frozen=True, slots=True)
class ThesisInsight:
    thesis_id: str
    title: str
    target_id: str
    contrary_forecasters: tuple[str, ...]
    contrary_directions: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ReleaseEvent:
    name: str
    kind: str
    target_id: str
    release_at: datetime
    consensus: float | None = None
    reference_period: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_RELEASE_KINDS:
            raise ValueError("release kind must be cpi, nfp or central_bank")
        if self.release_at.tzinfo is None or self.release_at.utcoffset() is None:
            raise ValueError("release_at must be timezone-aware")
        if self.reference_period is not None:
            _period_bounds(self.reference_period)


@dataclass(frozen=True, slots=True)
class ReleasePreNote:
    event: ReleaseEvent
    consensus: float | None
    top_forecasters: tuple[tuple[str, int | None, float | None], ...]
    message: str


def _directional(calls: Iterable[ForecastCall]) -> list[ForecastCall]:
    return [call for call in calls if call.active and call.direction is not None]


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


@dataclass(frozen=True, slots=True)
class _ForecasterStance:
    forecaster_id: str
    display_name: str
    stance: float
    skill: float | None

    @property
    def direction(self) -> int:
        return (self.stance > 0) - (self.stance < 0)


def _forecaster_stances(calls: Iterable[ForecastCall]) -> list[_ForecasterStance]:
    """One equally normalized vote per identity for a single target.

    Independent active calls share a vote; opposing directions cancel. Skill is
    identity-level metadata, never summed across calls. Use the latest call (then
    ID) for metadata so input ordering cannot change names, weights or ranking.
    """
    grouped: dict[str, list[ForecastCall]] = defaultdict(list)
    for call in _directional(calls):
        grouped[call.forecaster_id].append(call)
    stances = []
    for identity, rows in sorted(grouped.items()):
        representative = max(rows, key=lambda call: (call.made_at, call.id))
        stances.append(
            _ForecasterStance(
                identity,
                representative.display_name,
                _mean(call.direction or 0 for call in rows),
                representative.skill,
            )
        )
    return stances


def _top_cohort(
    stances: Iterable[_ForecasterStance], fraction: float = 0.1
) -> list[_ForecasterStance]:
    ranked = sorted(
        (stance for stance in stances if stance.skill is not None),
        key=lambda stance: (-stance.skill, stance.forecaster_id),
    )
    return ranked[: max(1, math.ceil(len(ranked) * fraction))]


def evaluate_consensus(calls: Iterable[ForecastCall]) -> list[ConsensusInsight]:
    """Calculate one consensus row per target and flag a top-decile directional split."""
    grouped: dict[str, list[ForecastCall]] = defaultdict(list)
    for call in _directional(calls):
        grouped[call.target_id].append(call)
    results = []
    for target, rows in sorted(grouped.items()):
        signs = [call.direction or 0 for call in rows]
        stances = _forecaster_stances(rows)
        unweighted = _mean(stance.stance for stance in stances)
        weights = [math.exp(max(-20.0, min(20.0, stance.skill or 0.0))) for stance in stances]
        weighted = sum(
            stance.stance * weight for stance, weight in zip(stances, weights, strict=True)
        ) / sum(weights)
        top = _top_cohort(stances)
        top_decile = _mean(stance.stance for stance in top) if top else None
        diverges = bool(unweighted and top_decile and (unweighted > 0) != (top_decile > 0))
        results.append(
            ConsensusInsight(
                target,
                len(rows),
                unweighted,
                weighted,
                top_decile,
                diverges,
                {"down": signs.count(-1), "flat": signs.count(0), "up": signs.count(1)},
            )
        )
    return results


def _baseline(
    calls: Iterable[ForecastCall], forecaster: str, cutoff: datetime
) -> tuple[float, int]:
    history = [
        call.direction
        for call in calls
        if call.forecaster_id == forecaster and call.direction is not None and call.made_at < cutoff
    ]
    ups = sum(direction == 1 for direction in history)
    # Beta(1, 1) smoothing avoids a certainty from a small observed sample.
    return (ups + 1) / (len(history) + 2), len(history)


def evaluate_revisions(
    calls: Iterable[ForecastCall], *, capitulation_conviction: float = 0.7
) -> list[RevisionInsight]:
    """Find linked stance reversals and measure how unusual the revised stance is to its author."""
    rows = list(calls)
    by_id = {call.id: call for call in rows}
    results = []
    for current in rows:
        prior = by_id.get(current.revision_of_id or "")
        if (
            not current.active
            or prior is None
            or current.direction is None
            or prior.direction is None
        ):
            continue
        if prior.forecaster_id != current.forecaster_id or prior.target_id != current.target_id:
            continue
        if prior.direction == current.direction:
            continue
        baseline, n = _baseline(rows, current.forecaster_id, current.made_at)
        z = (current.direction - (2 * baseline - 1)) / math.sqrt(
            max(1e-12, 4 * baseline * (1 - baseline))
        )
        capitulation = (prior.conviction or 0) >= capitulation_conviction
        label = "capitulation" if capitulation else "stance_change"
        message = (
            f"{current.display_name} revised {current.target_id} from "
            f"{DIRECTION_NAMES[prior.direction]} to {DIRECTION_NAMES[current.direction]}"
        )
        if n:
            message += (
                f"; baseline up rate {baseline:.0%} over {n} prior calls (surprise z={z:.2f})"
            )
        results.append(
            RevisionInsight(
                InsightAlert(
                    label, current.target_id, current.forecaster_id, message, (prior.id, current.id)
                ),
                baseline,
                n,
                z if n else None,
                capitulation,
            )
        )
    return results


def evaluate_theses(
    theses: Iterable[Mapping[str, Any]],
    calls: Iterable[ForecastCall],
    *,
    top_decile: float = 0.1,
) -> list[ThesisInsight]:
    """Flag active owner forecasts challenged by a different ranked directional stance.

    Compare the sign of each forecaster's mean current stance with the thesis.
    Up, flat and down are mutually exclusive, including a neutralized stance
    versus an up/down thesis. Attribution is unique by identity, not name.
    """
    rows = _directional(calls)
    by_target: dict[str, list[ForecastCall]] = defaultdict(list)
    for call in rows:
        by_target[call.target_id].append(call)
    results = []
    for thesis in theses:
        if thesis.get("status", "active") != "active":
            continue
        forecast_id = thesis.get("forecast_id")
        thesis_call = next((call for call in rows if call.id == str(forecast_id)), None)
        if thesis_call is None or thesis_call.forecaster_id.lower() != "owner":
            continue
        top = _top_cohort(
            _forecaster_stances(
                call
                for call in by_target[thesis_call.target_id]
                if call.forecaster_id.casefold() != "owner"
            ),
            top_decile,
        )
        contrary = [stance for stance in top if stance.direction != thesis_call.direction]
        if contrary:
            results.append(
                ThesisInsight(
                    str(thesis.get("id", "")),
                    str(thesis.get("title", "Owner thesis")),
                    thesis_call.target_id,
                    tuple(stance.display_name for stance in contrary),
                    tuple(stance.direction for stance in contrary),
                )
            )
    return results


def _period_bounds(period: str) -> tuple[date, date]:
    """Canonical bounds for persisted annual, quarterly, monthly or daily periods."""
    value = period.strip().upper()
    if re.fullmatch(r"\d{4}", value):
        year = int(value)
        return date(year, 1, 1), date(year, 12, 31)
    if match := re.fullmatch(r"(\d{4})-?Q([1-4])", value):
        year, quarter = map(int, match.groups())
        end_month = quarter * 3
        return date(year, end_month - 2, 1), date(year, end_month, monthrange(year, end_month)[1])
    if match := re.fullmatch(r"(\d{4})(?:-|M)(\d{1,2})", value):
        year, month = map(int, match.groups())
        return date(year, month, 1), date(year, month, monthrange(year, month)[1])
    day = date.fromisoformat(value)
    return day, day


def _relevant_to_release(call: ForecastCall, event: ReleaseEvent) -> bool:
    if event.reference_period is not None:
        expected = _period_bounds(event.reference_period)
        if call.reference_period is not None:
            try:
                actual = _period_bounds(call.reference_period)
                # Resolution stores macro period labels as ISO start dates;
                # institutional inputs use YYYY-MM, YYYYQn or YYYY instead.
                return actual == expected or actual == (expected[0], expected[0])
            except ValueError:
                return False
        # A stated horizon may identify the measurement period even though that
        # period ends before publication (e.g. October CPI released in November).
        return (
            call.horizon_end is not None and call.horizon_end.astimezone(UTC).date() == expected[1]
        )
    # A period-specific view cannot be assigned to an unspecified release period.
    if call.reference_period is not None:
        return False
    return call.horizon_end is None or call.horizon_end >= event.release_at


def release_prenotes(
    events: Iterable[ReleaseEvent],
    calls: Iterable[ForecastCall],
    *,
    now: datetime,
    window: timedelta = timedelta(days=7),
    top_n: int = 5,
) -> list[ReleasePreNote]:
    """Build pre-release notes from configured events, consensus, and ranked forecasters."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    rows = list(calls)
    notes = []
    for event in events:
        if not now <= event.release_at <= now + window:
            continue
        target_calls = [
            call
            for call in rows
            if call.active
            and call.target_id == event.target_id
            and call.made_at <= now
            and _relevant_to_release(call, event)
        ]
        values = [call.value_level for call in target_calls if call.value_level is not None]
        consensus = (
            event.consensus if event.consensus is not None else median(values) if values else None
        )
        ranked = sorted(
            (call for call in target_calls if call.skill is not None),
            key=lambda call: call.skill,
            reverse=True,
        )
        top = tuple(
            (call.display_name, call.direction, call.value_level) for call in ranked[:top_n]
        )
        expectations = (
            ", ".join(
                f"{name}: {DIRECTION_NAMES.get(direction, 'no directional call')}"
                + (f", {value:g}" if value is not None else "")
                for name, direction, value in top
            )
            or "no ranked forecasts available"
        )
        consensus_text = (
            f"consensus {consensus:g}" if consensus is not None else "consensus unavailable"
        )
        message = f"{event.name} ({event.kind.upper()}) on {event.release_at.isoformat()}: {consensus_text}; top forecasters: {expectations}."
        notes.append(ReleasePreNote(event, consensus, top, message))
    return notes


def parse_calendar(data: Iterable[Mapping[str, Any]]) -> list[ReleaseEvent]:
    """Parse a configuration calendar without doing network or filesystem I/O."""
    events = []
    for item in data:
        raw_at = item["release_at"]
        release_at = raw_at if isinstance(raw_at, datetime) else datetime.fromisoformat(str(raw_at))
        if release_at.tzinfo is None or release_at.utcoffset() is None:
            raise ValueError("calendar release_at values must include a timezone")
        events.append(
            ReleaseEvent(
                name=str(item["name"]),
                kind=str(item["kind"]).lower(),
                target_id=str(item["target_id"]),
                release_at=release_at.astimezone(UTC),
                consensus=float(item["consensus"]) if item.get("consensus") is not None else None,
                reference_period=str(item["reference_period"])
                if item.get("reference_period") is not None
                else None,
            )
        )
    return events
