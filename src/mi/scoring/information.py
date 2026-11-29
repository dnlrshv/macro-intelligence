"""C. Information: value added versus an external consensus or the market-implied path.

The reference must be external (survey consensus such as SPF/ECB SPF/FOMC SEP/IMF WEO, or a
market-implied value from forwards/OIS/breakevens). Corpus stance is a UI indicator only and is
rejected here. A call equal to the reference carries exactly zero information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from mi.scoring.policy import DEFAULT_POLICY, ScoringPolicy
from mi.scoring.series import DIRECT, TargetSpec, check_direction

CONSENSUS = "consensus"
MARKET_IMPLIED = "market_implied"
REFERENCE_KINDS = (CONSENSUS, MARKET_IMPLIED)


def _check_reference_kind(kind: str) -> str:
    if kind not in REFERENCE_KINDS:
        raise ValueError(
            f"reference_kind must be one of {REFERENCE_KINDS} (external only; corpus stance is "
            f"UI-only), got {kind!r}"
        )
    return kind


def _finite(**values: float) -> None:
    for name, v in values.items():
        if not math.isfinite(float(v)):
            raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class InformationScore:
    reference_kind: str
    deviation: float  # forecast - reference
    forecast_error: float  # forecast - actual
    reference_error: float  # reference - actual
    gain: float  # (|reference error| - |forecast error|) / scale; > 0 beats the reference
    bold_hit: float  # 1/0 whether the deviation pointed toward the outcome; NaN if no deviation
    policy_version: str


def information_score(
    forecast_value: float,
    reference_value: float,
    actual_value: float,
    scale: float = 1.0,
    reference_kind: str = CONSENSUS,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> InformationScore:
    """Level forecast versus an external reference value, both judged against the outcome."""
    _check_reference_kind(reference_kind)
    _finite(forecast_value=forecast_value, reference_value=reference_value, actual=actual_value)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError("scale must be positive")
    f, c, a = float(forecast_value), float(reference_value), float(actual_value)
    deviation = f - c
    if deviation == 0:
        gain, bold = 0.0, math.nan
    else:
        gain = (abs(c - a) - abs(f - a)) / scale
        bold = float(math.copysign(1, deviation) == math.copysign(1, a - c) and a != c)
    return InformationScore(
        reference_kind=reference_kind,
        deviation=deviation,
        forecast_error=f - a,
        reference_error=c - a,
        gain=gain,
        bold_hit=bold,
        policy_version=policy.policy_version,
    )


@dataclass(frozen=True)
class DirectionInformationScore:
    reference_kind: str
    agrees_with_reference: bool  # the reference already implied this direction
    hit_vs_reference: float  # 1/0: outcome landed on the forecast's side of the reference
    policy_version: str


def direction_information(
    direction: int,
    start_value: float,
    reference_value: float,
    actual_value: float,
    target: TargetSpec = DIRECT,
    reference_kind: str = MARKET_IMPLIED,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> DirectionInformationScore:
    """Direction call versus the reference path (e.g. the forward/OIS-implied level at horizon).

    Values are in the resolution series' quote; `target` maps the call onto that quote. A call
    only carries information if the outcome beats the reference, not merely the start level.
    """
    _check_reference_kind(reference_kind)
    _finite(start_value=start_value, reference_value=reference_value, actual=actual_value)
    sd = target.series_direction(check_direction(direction))
    implied_move = reference_value - start_value
    beat = actual_value - reference_value
    return DirectionInformationScore(
        reference_kind=reference_kind,
        agrees_with_reference=implied_move != 0 and math.copysign(1, implied_move) == sd,
        hit_vs_reference=float(beat != 0 and math.copysign(1, beat) == sd),
        policy_version=policy.policy_version,
    )
