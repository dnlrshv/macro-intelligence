"""Pure window measurement and versioned identities; normative rules in docs/labels.md."""

import itertools
import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from mi.labels.calendars import SessionCalendar, aware
from mi.marketdata.bitemporal import as_known_at
from mi.marketdata.frames import utc
from mi.scoring.series import ScoringDataError, trailing_difference_vol, trailing_vol

HORIZONS = (1, 3, 5, 10, 20, 60)
POLICY_VERSION = "reaction-label/1.0.0"


def _identity(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("identity must be a nonempty string")


@dataclass(frozen=True)
class LabelPolicy:
    version: str = POLICY_VERSION
    vol_window: int = 60
    min_observations: int = 20

    def __post_init__(self) -> None:
        _identity(self.version)
        if any(type(v) is not int for v in (self.vol_window, self.min_observations)):
            raise ValueError("volatility observation counts must be integers")
        if not 20 <= self.min_observations <= self.vol_window:
            raise ValueError("need 20 <= min_observations <= vol_window")
        if self.version == POLICY_VERSION and (self.vol_window, self.min_observations) != (60, 20):
            raise ValueError("changing parameters requires a new policy version")


DEFAULT_POLICY = LabelPolicy()


@dataclass(frozen=True)
class PriceVintage:
    id: str
    cutoff: datetime

    def __post_init__(self) -> None:
        _identity(self.id)
        aware(self.cutoff)


@dataclass(frozen=True)
class ReturnKey:
    asset: str
    anchor: datetime
    horizon: int
    policy_version: str
    calendar_version: str
    price_vintage: PriceVintage

    def __post_init__(self) -> None:
        for value in (self.asset, self.policy_version, self.calendar_version):
            _identity(value)
        aware(self.anchor)
        if type(self.horizon) is not int or self.horizon not in HORIZONS:
            raise ValueError(f"horizon must be one of {HORIZONS}")
        if not isinstance(self.price_vintage, PriceVintage):
            raise ValueError("price_vintage is required")


@dataclass(frozen=True)
class LabelKey:
    document_id: str
    document_revision: int
    returns: ReturnKey

    def __post_init__(self) -> None:
        _identity(self.document_id)
        if type(self.document_revision) is not int or self.document_revision < 1:
            raise ValueError("document_revision must be a positive content version")
        if not isinstance(self.returns, ReturnKey):
            raise ValueError("a document-independent return key is required")


@dataclass(frozen=True)
class Asset:
    id: str
    kind: str  # equity, price, yield, reference_fx
    unit: str  # price, percent, fraction, bp (input units, not outcome units)
    basis: str

    def __post_init__(self) -> None:
        _identity(self.id)
        _identity(self.basis)
        units = {
            "equity": ("price",),
            "price": ("price",),
            "reference_fx": ("price",),
            "yield": ("percent", "fraction", "bp"),
        }
        if self.kind not in units or self.unit not in units[self.kind]:
            raise ValueError("unsupported asset kind/unit combination")

    @property
    def bp_factor(self) -> int:
        return {"percent": 100, "fraction": 10000, "bp": 1}[self.unit]

    @property
    def outcome_unit(self) -> str:
        return "bp" if self.kind == "yield" else "fraction"

    @property
    def basis_reason(self) -> str | None:
        expected = {"equity": "dividend_adjusted_open", "reference_fx": "reference_fixing"}
        if self.basis != expected.get(self.kind, "main_open"):
            return "corporate_action_basis_unavailable"
        return None


@dataclass(frozen=True)
class Point:
    at: datetime
    value: float | None
    known_at: datetime

    def __post_init__(self) -> None:
        aware(self.at)
        aware(self.known_at)


@dataclass(frozen=True)
class ReferenceFixing:
    valid_from: datetime
    valid_until: datetime
    value: float | None
    published_at: datetime | None
    known_at: datetime

    def __post_init__(self) -> None:
        if aware(self.valid_from) >= aware(self.valid_until):
            raise ValueError("reference interval must have positive duration")
        aware(self.known_at)
        if self.published_at is not None:
            aware(self.published_at)


@dataclass(frozen=True)
class LevelSeries:
    asset: Asset
    points: tuple[Point, ...] = ()
    fixings: tuple[ReferenceFixing, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.points, tuple) or not isinstance(self.fixings, tuple):
            raise ValueError("series inputs must be immutable tuples")
        if (self.asset.kind == "reference_fx" and self.points) or (
            self.asset.kind != "reference_fx" and self.fixings
        ):
            raise ValueError("reference FX requires fixing metadata, other assets require points")
        keys = [(p.at, p.known_at) for p in self.points]
        fixing_keys = [(f.valid_from, f.known_at) for f in self.fixings]
        if len(set(keys)) != len(keys) or len(set(fixing_keys)) != len(fixing_keys):
            raise ValueError("duplicate point/fixing revision")
        intervals = sorted({(f.valid_from, f.valid_until) for f in self.fixings})
        if any(a[1] > b[0] for a, b in itertools.pairwise(intervals)):
            raise ValueError("reference intervals overlap (revisions must retain interval bounds)")


@dataclass(frozen=True)
class Sample:
    value: float | None
    reason: str | None = None


def reference_sample(
    fixings: tuple[ReferenceFixing, ...], at: datetime, vintage: PriceVintage
) -> Sample:
    """Sample an explicit reference interval without inventing a tradable open."""
    aware(at)
    covering = [f for f in fixings if f.valid_from <= at < f.valid_until]
    if not covering:
        return Sample(None, "reference_fixing_missing")
    known = [f for f in covering if f.known_at <= vintage.cutoff]
    if not known:
        return Sample(None, "not_known_at_vintage")
    available = [f for f in known if f.published_at is not None and f.published_at <= at]
    if not available:
        reason = (
            "reference_availability_unknown"
            if any(f.published_at is None for f in known)
            else "reference_not_available"
        )
        return Sample(None, reason)
    return _valid(max(available, key=lambda f: f.known_at).value, positive=True)


def _valid(value: float | None, *, positive: bool) -> Sample:
    if value is None or not math.isfinite(value) or (positive and value <= 0):
        return Sample(None, "invalid_level")
    return Sample(float(value))


class _Samples:
    def __init__(self, data: LevelSeries, vintage: PriceVintage) -> None:
        self.data = data
        self.vintage = vintage
        self.present = {p.at for p in data.points}
        rows = [
            {
                "series_id": data.asset.id,
                "as_of": utc(p.at),
                "value": p.value,
                "known_at": utc(p.known_at),
            }
            for p in data.points
        ]
        frame = pd.DataFrame(rows, columns=["series_id", "as_of", "value", "known_at"])
        # Shared bitemporal rule: latest non-null print at the inclusive cutoff.
        selected = as_known_at(frame, utc(vintage.cutoff)) if rows else frame
        self.levels = dict(zip(selected["as_of"], selected["value"], strict=True))
        self.known = {p.at for p in data.points if p.known_at <= vintage.cutoff}

    def get(self, at: datetime, missing: str) -> Sample:
        if self.data.asset.kind == "reference_fx":
            return reference_sample(self.data.fixings, at, self.vintage)
        if at not in self.present:
            return Sample(None, missing)
        if at not in self.known:
            return Sample(None, "not_known_at_vintage")
        return _valid(self.levels.get(at), positive=self.data.asset.kind != "yield")


@dataclass(frozen=True)
class Reaction:
    key: ReturnKey
    unit: str
    matured: bool | None
    raw: float | None
    excess: float | None
    scaled: float | None
    sigma: float | None
    raw_reason: str | None
    excess_reason: str | None
    scaled_reason: str | None

    def __post_init__(self) -> None:
        for field in ("raw", "excess", "scaled"):
            value, reason = getattr(self, field), getattr(self, f"{field}_reason")
            if (value is None) != (reason is not None):
                raise ValueError("each NULL needs a reason; numeric values must have no reason")
            if value is not None and not math.isfinite(value):
                raise ValueError("reactions must be finite")


def _missing(key: ReturnKey, unit: str, matured: bool | None, reason: str) -> Reaction:
    return Reaction(key, unit, matured, None, None, None, None, reason, reason, reason)


def _change(asset: Asset, start: float, end: float) -> float:
    if asset.kind == "yield":
        return end * asset.bp_factor - start * asset.bp_factor
    return end / start - 1


def measure(
    key: ReturnKey,
    calendar: SessionCalendar,
    data: LevelSeries,
    *,
    evaluated_at: datetime,
    benchmark: LevelSeries | None = None,
    policy: LabelPolicy = DEFAULT_POLICY,
) -> Reaction:
    """Evaluate one already-anchored window, with no document join or persistence."""
    aware(evaluated_at)
    if (
        key.asset != data.asset.id
        or key.policy_version != policy.version
        or key.calendar_version != calendar.version
    ):
        raise ValueError("return identity does not match asset, policy or calendar")
    if data.asset.kind == "reference_fx" and calendar.name != "MOEX":
        raise ValueError("CBR reference FX uses the MOEX main-session sampling clock")
    unit = data.asset.outcome_unit
    try:
        pos = calendar.opens.index(key.anchor)
    except ValueError:
        return _missing(key, unit, None, "calendar_out_of_range")
    if pos + key.horizon >= len(calendar.opens):
        return _missing(key, unit, None, "calendar_out_of_range")
    end = calendar.opens[pos + key.horizon]
    if end > evaluated_at:
        return _missing(key, unit, False, "not_matured")
    if data.asset.basis_reason:
        return _missing(key, unit, True, data.asset.basis_reason)
    if calendar.is_suspended(key.asset, key.anchor) or calendar.is_suspended(key.asset, end):
        return _missing(key, unit, True, "suspended")
    observed_vintage = PriceVintage(
        key.price_vintage.id, min(key.price_vintage.cutoff, evaluated_at)
    )
    samples = _Samples(data, observed_vintage)
    start_level = samples.get(key.anchor, "anchor_missing")
    end_level = samples.get(end, "end_missing")
    if start_level.reason or end_level.reason:
        return _missing(key, unit, True, start_level.reason or end_level.reason)
    raw = _change(data.asset, start_level.value, end_level.value)
    if not math.isfinite(raw):
        return _missing(key, unit, True, "invalid_level")

    excess, excess_reason = None, "not_applicable"
    if data.asset.kind == "equity":
        expected = {"MOEX": "IMOEX", "US": "SPX"}.get(calendar.name)
        if expected is None:
            raise ValueError("equity benchmark requires a MOEX or US calendar")
        if benchmark is None:
            excess_reason = "benchmark_missing"
        elif (
            benchmark.asset.id != expected
            or benchmark.asset.kind != "price"
            or benchmark.asset.basis != "main_open"
        ):
            excess_reason = "benchmark_mismatch"
        elif calendar.is_suspended(expected, key.anchor) or calendar.is_suspended(expected, end):
            excess_reason = "suspended"
        else:
            bench = _Samples(benchmark, observed_vintage)
            b_start, b_end = (
                bench.get(key.anchor, "benchmark_missing"),
                bench.get(end, "benchmark_missing"),
            )
            if b_start.reason or b_end.reason:
                excess_reason = b_start.reason or b_end.reason
            else:
                benchmark_return = _change(benchmark.asset, b_start.value, b_end.value)
                if not math.isfinite(benchmark_return):
                    excess_reason = "invalid_level"
                else:
                    excess = raw - benchmark_return
                    excess_reason = None

    count = min(policy.vol_window, max(0, pos - 1))
    sigma, scaled, scaled_reason = None, None, None
    if count < policy.min_observations:
        scaled_reason = "insufficient_volatility_history"
    else:
        # Strictly pre-anchor session instants, sampled in the same observed vintage
        # as the endpoints (including backfills and corporate-action adjustments).
        history = calendar.opens[pos - count - 1 : pos]
        values = []
        for at in history:
            sample = samples.get(at, "volatility_history_missing")
            if sample.reason or calendar.is_suspended(key.asset, at):
                scaled_reason = "volatility_history_missing"
                break
            values.append(sample.value)
        if scaled_reason is None:
            levels = np.asarray(values, dtype=float)
            try:
                sigma = (
                    trailing_difference_vol(
                        levels * data.asset.bp_factor,
                        len(levels),
                        policy.vol_window,
                        policy.min_observations,
                    )
                    if data.asset.kind == "yield"
                    else trailing_vol(levels, len(levels) - 1, count)
                )
            except ScoringDataError:
                scaled_reason = "volatility_zero_or_undefined"
    if data.asset.kind == "equity" and excess_reason:
        scaled_reason = excess_reason
    if scaled_reason is None:
        numerator = excess if data.asset.kind == "equity" else raw
        scaled = numerator / (sigma * math.sqrt(key.horizon))
        if not math.isfinite(scaled):
            scaled, scaled_reason = None, "nonfinite_measurement"
    return Reaction(key, unit, True, raw, excess, scaled, sigma, None, excess_reason, scaled_reason)
