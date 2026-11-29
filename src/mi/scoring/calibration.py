"""Calibration of probability calls: Brier score, reliability bins, Murphy decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mi.scoring.policy import DEFAULT_POLICY, ScoringPolicy

RELIABILITY_COLUMNS = [
    "bin", "bin_lo", "bin_hi", "n", "mean_forecast", "observed_freq", "policy_version",
]  # fmt: skip


def _check(p: object, o: object) -> tuple[np.ndarray, np.ndarray]:
    pa = np.asarray(p, dtype=float)
    oa = np.asarray(o, dtype=float)
    if pa.shape != oa.shape or pa.ndim != 1:
        raise ValueError("probabilities and outcomes must be 1-d and the same length")
    if pa.size == 0:
        raise ValueError("no probability calls")
    if not np.all((pa >= 0) & (pa <= 1)):
        raise ValueError("probabilities must be in [0, 1]")
    if not np.all((oa == 0) | (oa == 1)):
        raise ValueError("outcomes must be 0 or 1")
    return pa, oa


def brier_score(p: object, o: object) -> float:
    pa, oa = _check(p, o)
    return float(np.mean((pa - oa) ** 2))


def _bin_index(pa: np.ndarray, n_bins: int) -> np.ndarray:
    return np.minimum((pa * n_bins).astype(int), n_bins - 1)


def reliability_bins(p: object, o: object, policy: ScoringPolicy = DEFAULT_POLICY) -> pd.DataFrame:
    """Equal-width bins on [0, 1] (all bins, empty ones with n=0) with mean forecast vs hit rate."""
    pa, oa = _check(p, o)
    k = policy.reliability_bins
    idx = _bin_index(pa, k)
    rows = []
    for b in range(k):
        m = idx == b
        n = int(m.sum())
        rows.append(
            {
                "bin": b,
                "bin_lo": b / k,
                "bin_hi": (b + 1) / k,
                "n": n,
                "mean_forecast": float(pa[m].mean()) if n else np.nan,
                "observed_freq": float(oa[m].mean()) if n else np.nan,
                "policy_version": policy.policy_version,
            }
        )
    return pd.DataFrame(rows, columns=RELIABILITY_COLUMNS)


def brier_decomposition(
    p: object, o: object, policy: ScoringPolicy = DEFAULT_POLICY
) -> dict[str, float]:
    """Murphy decomposition over the reliability bins: brier ~ reliability - resolution + uncertainty."""
    pa, oa = _check(p, o)
    bins = reliability_bins(pa, oa, policy)
    bins = bins[bins["n"] > 0]
    n = pa.size
    obar = float(oa.mean())
    w = bins["n"].to_numpy() / n
    rel = float(np.sum(w * (bins["mean_forecast"] - bins["observed_freq"]) ** 2))
    res = float(np.sum(w * (bins["observed_freq"] - obar) ** 2))
    return {
        "brier": brier_score(pa, oa),
        "reliability": rel,
        "resolution": res,
        "uncertainty": obar * (1 - obar),
    }
