"""Forecast scoring math: pure numpy/pandas, no DB or network.

- A, direction skill: `direction_score` (hit minus base rate; 2x/3x "early" is diagnostic only)
- B, value: `value_score` (ex-ante vol-normalised excess return on total-return series, MAE)
- C, information: `information_score`, `direction_information` (external consensus or market
  path), `macro_forecast_error` (first print), single stocks via `price_target_score` and
  `rating_score`
- horizonless soft scores and conditional gating: `score_direction_forecasts`
- `leaderboard`, `calibration_table`, `brier_score`, `reliability_bins`

Every result carries the `policy_version` of the `ScoringPolicy` it was computed under.
"""

from mi.scoring.calibration import brier_decomposition, brier_score, reliability_bins
from mi.scoring.direction import DirectionScore, base_rate, direction_score
from mi.scoring.forecasts import (
    DirectionForecast,
    condition_status,
    score_direction_forecasts,
    soft_direction_scores,
)
from mi.scoring.information import (
    DirectionInformationScore,
    InformationScore,
    direction_information,
    information_score,
)
from mi.scoring.leaderboard import (
    calibration_table,
    correlation_matrix,
    dedupe_trials,
    effective_sample_size,
    leaderboard,
)
from mi.scoring.macro import MacroScore, first_print, macro_forecast_error
from mi.scoring.policy import DEFAULT_POLICY, ScoringPolicy
from mi.scoring.series import ScoringDataError, TargetSpec
from mi.scoring.single_stock import (
    PriceTargetScore,
    RatingScore,
    barrier_hit_probability,
    price_target_score,
    rating_score,
)
from mi.scoring.value import ValueScore, value_score

__all__ = [
    "DEFAULT_POLICY",
    "DirectionForecast",
    "DirectionInformationScore",
    "DirectionScore",
    "InformationScore",
    "MacroScore",
    "PriceTargetScore",
    "RatingScore",
    "ScoringDataError",
    "ScoringPolicy",
    "TargetSpec",
    "ValueScore",
    "barrier_hit_probability",
    "base_rate",
    "brier_decomposition",
    "brier_score",
    "calibration_table",
    "condition_status",
    "correlation_matrix",
    "dedupe_trials",
    "direction_information",
    "direction_score",
    "effective_sample_size",
    "first_print",
    "information_score",
    "leaderboard",
    "macro_forecast_error",
    "price_target_score",
    "rating_score",
    "reliability_bins",
    "score_direction_forecasts",
    "soft_direction_scores",
    "value_score",
]
