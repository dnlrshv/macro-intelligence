"""Versioned scoring policy: every tunable that changes a score lives here.

Any change to a parameter, or to how a score or rank is computed, must come with a new
`policy_version`; every score object and every leaderboard row carries the version it was computed
under, and the leaderboard refuses to mix versions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

# 1.1.0: `min_bootstrap_clusters`; rank intervals from a non-overlapping block bootstrap with each
# cell's replicate variance floored at s2 / Kish ESS, as if its calls were independent (at the
# shrinkage model's s2 / ESS below `min_bootstrap_clusters` blocks); scored trials validated before
# ranking.
# 1.2.0: every cell's replicate variance floored at s2 / ESS; cells tied in a replicate span all
# their positions in the rank interval (`rank_lo` from the best, `rank_hi` from the worst) instead
# of all counting as first.
# 1.2.1: preserve the earliest call before tier priority; reject ordinals on inferred months
# and unsupported detached suffixes instead of silently changing trial/release selection.
# 1.2.2: select the earliest call before status filtering; validate punctuated detached
# suffixes and allow valid day-first ordinals at forecast construction before batch inference.
DEFAULT_POLICY_VERSION = "p3-scoring/1.2.2"

PRIMARY_TIER = "primary_author_doc"
THIRD_PARTY_TIER = "third_party_quote"


@dataclass(frozen=True)
class ScoringPolicy:
    policy_version: str = DEFAULT_POLICY_VERSION
    # B / barrier: trailing window (observations) for ex-ante volatility at made_at.
    vol_window: int = 60
    # A: "early" diagnostics at these horizon multiples; never part of the rank score.
    early_multiples: tuple[int, ...] = (2, 3)
    # Horizonless views: soft-scored at these horizons (months) with a low ranking weight.
    soft_horizons_months: tuple[int, ...] = (3, 6, 12)
    horizonless_weight: float = 0.25
    # Single-stock ratings are scored versus the sector with a low weight.
    rating_weight: float = 0.5
    # A "hold" rating is right when |relative return| <= hold_band_z * sigma_rel * sqrt(h).
    hold_band_z: float = 0.5
    # Leaderboard.
    min_n: int = 5
    n_bootstrap: int = 1000
    rank_interval: tuple[float, float] = (0.05, 0.95)
    # A cell needs this many bootstrap blocks (independent resampling units) for a rank interval.
    min_bootstrap_clusters: int = 5
    # Correlation assigned to same-institution calls on the same target with overlapping
    # horizons (house views); overlap correlation is used when it is larger.
    institution_rho: float = 1.0
    # Tier priority for sightings at the same earliest timestamp (first wins).
    tier_priority: tuple[str, ...] = (PRIMARY_TIER, THIRD_PARTY_TIER)
    # Calibration.
    reliability_bins: int = 10
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.policy_version or not isinstance(self.policy_version, str):
            raise ValueError("policy_version must be a non-empty string")
        if self.vol_window < 2:
            raise ValueError("vol_window must be >= 2")
        if any(m <= 1 for m in self.early_multiples):
            raise ValueError("early_multiples must all be > 1 (1x is the scored horizon)")
        if not self.soft_horizons_months or any(m <= 0 for m in self.soft_horizons_months):
            raise ValueError("soft_horizons_months must be positive")
        for name in ("horizonless_weight", "rating_weight"):
            w = getattr(self, name)
            if not 0.0 <= w <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.hold_band_z <= 0:
            raise ValueError("hold_band_z must be > 0")
        if self.min_n < 1:
            raise ValueError("min_n must be >= 1")
        if self.n_bootstrap < 1:
            raise ValueError("n_bootstrap must be >= 1")
        if self.min_bootstrap_clusters < 2:
            raise ValueError("min_bootstrap_clusters must be >= 2")
        lo, hi = self.rank_interval
        if not 0.0 <= lo < hi <= 1.0:
            raise ValueError("rank_interval must satisfy 0 <= lo < hi <= 1")
        if not 0.0 <= self.institution_rho <= 1.0:
            raise ValueError("institution_rho must be in [0, 1]")
        if self.reliability_bins < 1:
            raise ValueError("reliability_bins must be >= 1")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


DEFAULT_POLICY = ScoringPolicy()
