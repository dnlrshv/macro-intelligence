"""Leaderboard: one call = one trial, sighting strata, effective sample size, empirical-Bayes
shrinkage toward the mean, minimum n per cell, bootstrap rank intervals, Brier per cell.

Input is a trial table, one row per scored forecast sighting:

- required: `forecast_key`, `rank_score`, `policy_version`, and the `by` column(s)
- optional: `status` (only `scored` rows are used), `sighting_tier`, `institution`, `target`,
  `made_at`, `resolve_at` (for overlap/house-view correlation), `is_horizonless`, `weight`
  (per-kind base weight, e.g. ratings), `probability` and `outcome` (probability calls)

Scored rows are validated before anything is computed: `rank_score` must be finite, `weight`
finite and non-negative, `probability` in [0, 1] and `outcome` 0 or 1. NaN in `probability` or
`outcome` means the call has no probability to calibrate; any other bad value raises instead of
silently dropping the trial.

Rows sharing a `forecast_key` are sightings of one call and collapse to a single trial, taking
the earliest `made_at`, with `policy.tier_priority` breaking ties in `sighting_tier`, before
filtering statuses. A pending or void first call cannot be replaced by a later scored sighting.
Horizonless trials are weighted by `policy.horizonless_weight` (0 removes them from the rank)
and are reported in separate columns.

Effective sample size per cell is `(sum w)^2 / (w' R w)`, where R is 1 on the diagonal, the
Brownian overlap correlation `overlap / sqrt(len_i * len_j)` between calls on the same target with
overlapping horizon windows, and at least `policy.institution_rho` when those calls come from
different forecasters at the same institution (house views, syndicated quotes).

Shrinkage is normal-normal empirical Bayes toward the weighted grand mean: cell variance is the
pooled within-cell variance s2 divided by the cell ESS, between-cell variance is a method-of-moments
estimate. Rank intervals come from a bootstrap that resamples each cell's correlation blocks (so
correlated calls move together) and re-runs the shrinkage per replicate. A chain of overlapping
windows on one target (e.g. monthly calls at a 12m horizon) is cut into consecutive time blocks as
long as its longest window, a non-overlapping block bootstrap, instead of one unit that would be
redrawn whole in every replicate.

Resampling blocks cannot by itself show how uncertain a cell is when its blocks are few, identical
(e.g. the same alternating pattern in every window) or constant. Since every cell enters every
other cell's rank, each cell's replicate means are topped up with normal noise to at least the
shrinkage model's own variance for the cell, `s2 / ESS`. However many blocks a cell has, its
overlapping and house-view calls are then as uncertain in the rank intervals as in the shrinkage,
less certain than the same number of independent calls.

A cell with fewer than `policy.min_bootstrap_clusters` blocks, too few for resampling to estimate,
still gets a point rank but no interval of its own (`rank_lo`/`rank_hi` NaN); that threshold does
not change any other cell's interval. No cell gets an interval when no cell's scores vary: there is
no estimate of noise at all.

Point ranks are competition ranks: tied cells share the best position. In a bootstrap replicate a
tie leaves the order of the tied cells open, so each of them occupies every position the tie spans:
`rank_lo` is the low quantile of a cell's best positions and `rank_hi` the high quantile of its
worst, so the interval covers every order the tied cells could take. Ties mostly come from
replicates whose between-cell variance estimate is zero: every score shrinks to the mean, and any
cell could be first or last.

Timestamps are compared in UTC (naive ones are taken as UTC), so one table may mix naive and aware
ones, as datetimes or text, read as in `mi.scoring.timestamps`: forms that fix the date (ISO 8601,
month names) one by one, numeric dates (01/02/2020) all day first or all month first. `made_at` and
`resolve_at` are read once, from every row, before scored rows, calls, strata and cells are picked
out, so which rows those keep cannot change how a date reads. A timestamp that cannot be read
raises. With no scored trials the result is an empty table with the usual columns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from mi.scoring.calibration import RELIABILITY_COLUMNS, brier_score, reliability_bins
from mi.scoring.forecasts import SCORED
from mi.scoring.policy import DEFAULT_POLICY, ScoringPolicy
from mi.scoring.timestamps import to_utc

STRATUM_ALL = "all"
_DAY = pd.Timedelta(days=1)
_WINDOW_COLUMNS = {"made_at", "resolve_at", "target"}  # what overlap correlation needs


def _by_cols(by: str | Sequence[str]) -> list[str]:
    cols = [by] if isinstance(by, str) else list(by)
    if not cols:
        raise ValueError("by must name at least one column")
    return cols


def dedupe_trials(trials: pd.DataFrame, policy: ScoringPolicy = DEFAULT_POLICY) -> pd.DataFrame:
    """One call = one trial: keep the earliest `made_at` (in UTC) per `forecast_key`, using
    sighting tier to break timestamp ties. Kept rows are returned unchanged."""
    if "forecast_key" not in trials.columns:
        raise ValueError("trials need a forecast_key column")
    if trials["forecast_key"].isna().any():
        raise ValueError("forecast_key must not be null")
    df = trials.copy()
    order = {t: i for i, t in enumerate(policy.tier_priority)}
    if "sighting_tier" in df.columns:
        df["_tier_rank"] = df["sighting_tier"].map(order).fillna(len(order))
    else:
        df["_tier_rank"] = 0
    sort_cols = ["forecast_key"]
    if "made_at" in df.columns:
        df["_made_utc"] = to_utc(df["made_at"])
        sort_cols.append("_made_utc")
    sort_cols.append("_tier_rank")
    df = df.sort_values(sort_cols, kind="stable").drop_duplicates("forecast_key", keep="first")
    return df.drop(columns=sort_cols[1:]).reset_index(drop=True)


def _columns(by_cols: list[str]) -> list[str]:
    return [
        "stratum", *by_cols, "n", "n_horizon", "n_horizonless", "sum_weight", "ess", "raw_score",
        "primary_score", "soft_score", "shrunk_score", "eligible", "rank", "rank_lo", "rank_hi",
        "n_prob", "brier", "policy_version",
    ]  # fmt: skip


def _check_scored(df: pd.DataFrame) -> None:
    """Reject unusable numbers on scored rows rather than letting them drop out or poison scores."""
    if not np.isfinite(df["rank_score"].astype(float)).all():
        raise ValueError("scored trials need a finite rank_score (found NaN or infinite)")
    if "weight" in df.columns:
        w = df["weight"].astype(float)
        if not (np.isfinite(w) & (w >= 0)).all():
            raise ValueError("weights must be finite and non-negative")
    for col, valid, rule in (
        ("probability", lambda v: (v >= 0) & (v <= 1), "in [0, 1]"),
        ("outcome", lambda v: (v == 0) | (v == 1), "0 or 1"),
    ):
        if col in df.columns:
            v = df[col].astype(float)
            if not (v.isna() | valid(v)).all():
                raise ValueError(f"{col} must be {rule}, or NaN for no probability call")


def _prepare(
    trials: pd.DataFrame, by_cols: list[str], policy: ScoringPolicy, windows: bool = False
) -> pd.DataFrame:
    """Scored trials, one per call, with `made_at` (and with `windows`, `resolve_at`) in UTC."""
    missing = {"forecast_key", "rank_score", "policy_version", *by_cols} - set(trials.columns)
    if missing:
        raise ValueError(f"trials missing columns {sorted(missing)}")
    versions = set(trials["policy_version"].dropna().unique())
    if trials["policy_version"].isna().any() or versions - {policy.policy_version}:
        raise ValueError(
            f"trials scored under {sorted(map(str, versions))} cannot be ranked under "
            f"policy {policy.policy_version!r}; rescore them"
        )
    # Read on every row, before rows are dropped: a subset could read 01/02/2020 the other way.
    stamps = ["made_at"]
    if windows and set(trials.columns) >= _WINDOW_COLUMNS:
        stamps.append("resolve_at")
    df = trials.assign(**{c: to_utc(trials[c]) for c in stamps if c in trials.columns})
    # Validate every scored sighting, including duplicates, before selecting the first call.
    _check_scored(df[df["status"] == SCORED] if "status" in df.columns else df)
    df = dedupe_trials(df, policy)
    if "status" in df.columns:
        df = df[df["status"] == SCORED]
    if "is_horizonless" not in df.columns:
        df["is_horizonless"] = False
    df["is_horizonless"] = df["is_horizonless"].fillna(False).astype(bool)
    base = df["weight"].astype(float) if "weight" in df.columns else pd.Series(1.0, index=df.index)
    df["_w"] = base * np.where(df["is_horizonless"], policy.horizonless_weight, 1.0)
    df["rank_score"] = df["rank_score"].astype(float)
    return df


def _days(col: pd.Series) -> np.ndarray:
    return ((to_utc(col) - pd.Timestamp("1970-01-01", tz="UTC")) / _DAY).to_numpy(dtype=float)


def _codes(df: pd.DataFrame, col: str, distinct_missing: bool) -> np.ndarray:
    """Integer codes; missing values get -1, or unique codes if `distinct_missing`."""
    n = len(df)
    if col not in df.columns:
        return np.arange(n) if distinct_missing else np.full(n, -1)
    codes, _ = pd.factorize(df[col])
    if distinct_missing:
        missing = codes < 0
        codes = codes.copy()
        codes[missing] = codes.max(initial=-1) + 1 + np.arange(missing.sum())
    return codes


@dataclass(frozen=True)
class _Structure:
    """What the correlation model needs about a set of trials, as arrays."""

    start: np.ndarray
    end: np.ndarray
    target: np.ndarray  # -1: unknown, never correlated
    institution: np.ndarray  # -1: unknown, no house-view floor
    forecaster: np.ndarray  # distinct codes for missing / absent column

    @classmethod
    def of(cls, df: pd.DataFrame) -> _Structure:
        n = len(df)
        has_windows = set(df.columns) >= _WINDOW_COLUMNS
        start = _days(df["made_at"]) if has_windows else np.full(n, np.nan)
        end = _days(df["resolve_at"]) if has_windows else np.full(n, np.nan)
        target = _codes(df, "target", False) if has_windows else np.full(n, -1)
        valid = np.isfinite(start) & np.isfinite(end) & (target >= 0)
        if np.any(valid & (end <= start)):
            raise ValueError("resolve_at must be after made_at")
        target = np.where(valid, target, -1)
        return cls(
            start, end, target, _codes(df, "institution", False), _codes(df, "forecaster", True)
        )

    def take(self, pos: np.ndarray) -> _Structure:
        return _Structure(*(getattr(self, f.name)[pos] for f in fields(self)))

    def blocks(self) -> list[np.ndarray]:
        """Positions sharing a target (only these can be correlated), size >= 2."""
        known = np.flatnonzero(self.target >= 0)
        if known.size < 2:
            return []
        order = known[np.argsort(self.target[known], kind="stable")]
        splits = np.flatnonzero(np.diff(self.target[order])) + 1
        return [b for b in np.split(order, splits) if b.size >= 2]

    def pair_corr(self, rows: np.ndarray, cols: np.ndarray, institution_rho: float) -> np.ndarray:
        """Off-diagonal R entries between same-target trials `rows` x `cols`."""
        sr, er, sc, ec = self.start[rows], self.end[rows], self.start[cols], self.end[cols]
        overlap = np.clip(np.minimum.outer(er, ec) - np.maximum.outer(sr, sc), 0.0, None)
        corr = overlap / np.sqrt(np.outer(er - sr, ec - sc))
        ir, ic = self.institution[rows], self.institution[cols]
        house = (
            (ir[:, None] == ic[None, :])
            & (ir[:, None] >= 0)
            & (self.forecaster[rows][:, None] != self.forecaster[cols][None, :])
            & (overlap > 0)
        )
        return np.where(house, np.maximum(corr, institution_rho), corr)

    def block_corr(self, block: np.ndarray, institution_rho: float) -> np.ndarray:
        corr = self.pair_corr(block, block, institution_rho)
        np.fill_diagonal(corr, 1.0)
        return corr

    def quad_form(self, w: np.ndarray, institution_rho: float, chunk: int = 256) -> float:
        """w' R w without materialising R: per target, sweep start-sorted windows in row
        chunks and only visit later windows that start before the row's window ends."""
        total = float((w**2).sum())
        for b in self.blocks():
            order = b[np.argsort(self.start[b], kind="stable")]
            reach = np.searchsorted(self.start[order], self.end[order], side="left")
            for a in range(0, len(order), chunk):
                z = min(a + chunk, len(order))
                top = int(reach[a:z].max())
                if top <= a + 1:
                    continue
                rows, cols = order[a:z], order[a:top]
                later = np.arange(a, top)[None, :] > np.arange(a, z)[:, None]
                corr = self.pair_corr(rows, cols, institution_rho)
                total += 2.0 * float((np.outer(w[rows], w[cols]) * corr)[later].sum())
        return total

    def clusters(self) -> np.ndarray:
        """Bootstrap resampling units: chains of overlapping windows on one target (connected
        components of R > 0) cut into consecutive blocks of the chain's longest window."""
        chain = np.arange(len(self.start))
        for b in self.blocks():
            order = b[np.argsort(self.start[b], kind="stable")]
            head, reach = order[0], self.end[order[0]]
            for i in order[1:]:
                if self.start[i] < reach:
                    chain[i] = head
                    reach = max(reach, self.end[i])
                else:
                    head, reach = i, self.end[i]
        block = np.zeros(len(chain), dtype=int)
        for pos in pd.Series(np.arange(len(chain))).groupby(chain).indices.values():
            if pos.size < 2:
                continue
            length = float((self.end[pos] - self.start[pos]).max())
            origin = float(self.start[pos].min())
            block[pos] = np.floor((self.start[pos] - origin) / length).astype(int)
        return pd.factorize(pd.MultiIndex.from_arrays([chain, block]))[0]


def correlation_matrix(cell: pd.DataFrame, policy: ScoringPolicy = DEFAULT_POLICY) -> np.ndarray:
    """Trial correlation R used for ESS and cluster bootstrap (see module docstring)."""
    st = _Structure.of(cell)
    rho = np.eye(len(cell))
    for b in st.blocks():
        rho[np.ix_(b, b)] = st.block_corr(b, policy.institution_rho)
    return rho


def effective_sample_size(
    cell: pd.DataFrame, weights: np.ndarray | None = None, policy: ScoringPolicy = DEFAULT_POLICY
) -> float:
    """`(sum w)^2 / (w' R w)`; equals n for independent equal-weight trials."""
    w = np.ones(len(cell)) if weights is None else np.asarray(weights, dtype=float)
    if len(w) == 0 or w.sum() <= 0:
        return 0.0
    return float(w.sum() ** 2 / _Structure.of(cell).quad_form(w, policy.institution_rho))


def _block_counts(labels: np.ndarray, n_bootstrap: int, rng: np.random.Generator) -> np.ndarray:
    """Shared multinomial draws of correlation blocks, one row per replicate."""
    n_blocks = int(labels.max()) + 1
    pick = rng.integers(0, n_blocks, size=(n_bootstrap, n_blocks))
    pick += (np.arange(n_bootstrap) * n_blocks)[:, None]
    return np.bincount(pick.ravel(), minlength=n_bootstrap * n_blocks).reshape(
        n_bootstrap, n_blocks
    )


def correlation_blocks(cell: pd.DataFrame) -> np.ndarray:
    """Public correlation-block identities, also used by the leaderboard rank bootstrap."""
    return _Structure.of(cell).clusters()


def block_bootstrap_indices(cell: pd.DataFrame, *, n_bootstrap: int, seed: int = 0):
    """Yield paired row positions resampled by the leaderboard's overlapping-window blocks.

    Consumers recompute their statistic on each draw. Never resample predictions and
    outcomes independently. ``made_at``/``resolve_at`` can encode session ordinals to
    preserve exchange-session distances across holidays.
    """
    if cell.empty:
        return
    labels = correlation_blocks(cell)
    for counts in _block_counts(labels, n_bootstrap, np.random.default_rng(seed)):
        yield np.repeat(np.arange(len(cell)), counts[labels])


def _pooled_var(m: np.ndarray, ss: np.ndarray, denom: np.ndarray, sw: np.ndarray) -> np.ndarray:
    """Pooled within-cell variance s2 per column (arguments as in `_shrink`); when no cell has two
    trials, the spread of the cell means around the weighted grand mean."""
    tot_w = sw.sum(0)
    mu = (m * sw).sum(0) / tot_w
    d = denom.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, ss.sum(0) / d, ((m - mu) ** 2 * sw).sum(0) / tot_w)


def _shrink(
    m: np.ndarray, ss: np.ndarray, denom: np.ndarray, sw: np.ndarray, ess: np.ndarray
) -> np.ndarray:
    """Normal-normal empirical Bayes toward the weighted grand mean (vectorised over columns).

    m, ss, denom, sw: (k, B) cell means, within sums of squares, variance denominators and
    weight sums; ess: (k,) effective sample sizes.
    """
    k = m.shape[0]
    if k < 2:
        return m.copy()
    mu = (m * sw).sum(0) / sw.sum(0)
    s2 = _pooled_var(m, ss, denom, sw)
    with np.errstate(invalid="ignore", divide="ignore"):
        var_i = s2[None, :] / ess[:, None]
        vb = ((m - m.mean(0)) ** 2).sum(0) / (k - 1)
        tau2 = np.clip(vb - var_i.mean(0), 0.0, None)
        b = np.where(var_i > 0, tau2[None, :] / (tau2[None, :] + var_i), 1.0)
    b = np.nan_to_num(b, nan=0.0)
    return mu[None, :] + b * (m - mu[None, :])


def _rank_span(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best and worst position (1 = best) of each score down axis 0. They differ only for tied
    scores, which span the positions from best to worst; best is the competition rank."""
    if not np.isfinite(scores).all():
        raise ValueError("cannot rank non-finite scores")  # NaN would sort last and rank first
    k = scores.shape[0]
    asc = np.sort(scores, axis=0)
    best = np.empty(scores.shape, dtype=int)
    worst = np.empty(scores.shape, dtype=int)
    for b in range(scores.shape[1]):
        # best: 1 + number of higher scores; worst: number of scores at least as high
        best[:, b] = k - np.searchsorted(asc[:, b], scores[:, b], side="right") + 1
        worst[:, b] = k - np.searchsorted(asc[:, b], scores[:, b], side="left")
    return best, worst


def _ranks(scores: np.ndarray) -> np.ndarray:
    """Competition ranks (1 = best, ties share the best rank) down axis 0."""
    return _rank_span(scores)[0]


def _cell_sums(x: np.ndarray, w: np.ndarray) -> tuple[float, float, float, float]:
    sw = w.sum()
    m = (w * x).sum() / sw
    ss = (w * (x - m) ** 2).sum()
    denom = sw - (w**2).sum() / sw
    return m, ss, denom, sw


@dataclass(frozen=True)
class _Cell:
    """The ranked trials of one leaderboard cell."""

    row: int  # position in the stratum table
    x: np.ndarray  # rank scores
    w: np.ndarray  # weights, all > 0
    blocks: np.ndarray  # bootstrap resampling unit of each trial (`_Structure.clusters`)
    ess: float
    sums: tuple[float, float, float, float]  # `_cell_sums`: mean, within SS, denominator, sum w

    @property
    def n_blocks(self) -> int:
        return int(self.blocks.max()) + 1


def _group_positions(sub: pd.DataFrame, by_cols: list[str]) -> list[tuple[tuple, np.ndarray]]:
    gb = sub.groupby(by_cols, sort=True, dropna=False, observed=True)
    ids = gb.ngroup().to_numpy()
    keys = list(gb.size().index)
    order = np.argsort(ids, kind="stable")
    splits = np.flatnonzero(np.diff(ids[order])) + 1
    return [
        (k if isinstance(k, tuple) else (k,), pos)
        for k, pos in zip(keys, np.split(order, splits), strict=True)
    ]


def _stratum_table(
    sub: pd.DataFrame, by_cols: list[str], stratum: str, policy: ScoringPolicy
) -> pd.DataFrame:
    x_all = sub["rank_score"].to_numpy(dtype=float)
    w_all = sub["_w"].to_numpy(dtype=float)
    soft_all = sub["is_horizonless"].to_numpy(dtype=bool)
    if {"probability", "outcome"} <= set(sub.columns):
        p_all = sub["probability"].to_numpy(dtype=float)
        o_all = sub["outcome"].to_numpy(dtype=float)
    else:
        p_all = o_all = np.full(len(sub), np.nan)
    structure = _Structure.of(sub)
    rows = []
    cells: list[_Cell] = []
    for key, pos in _group_positions(sub, by_cols):
        x, w, soft = x_all[pos], w_all[pos], soft_all[pos]
        ranked = w > 0  # rank scores and weights are validated finite in `_prepare`
        prim, hl = ~soft, soft
        prob = ~np.isnan(p_all[pos]) & ~np.isnan(o_all[pos])  # NaN: not a probability call
        row: dict[str, object] = {"stratum": stratum, **dict(zip(by_cols, key, strict=True))}
        row.update(
            n=int(ranked.sum()),
            n_horizon=int(prim.sum()),
            n_horizonless=int(hl.sum()),
            sum_weight=float(w[ranked].sum()),
            primary_score=float(x[prim].mean()) if prim.any() else np.nan,
            soft_score=float(x[hl].mean()) if hl.any() else np.nan,
            n_prob=int(prob.sum()),
            brier=brier_score(p_all[pos][prob], o_all[pos][prob]) if prob.any() else np.nan,
            ess=0.0,
            raw_score=np.nan,
        )
        if ranked.any():
            st = structure.take(pos[ranked])
            xr, wr = x[ranked], w[ranked]
            ess = float(wr.sum() ** 2 / st.quad_form(wr, policy.institution_rho))
            sums = _cell_sums(xr, wr)
            row.update(ess=ess, raw_score=sums[0])
            cells.append(_Cell(len(rows), xr, wr, st.clusters(), ess, sums))
        rows.append(row)
    out = pd.DataFrame(rows)
    for col in ("shrunk_score", "rank", "rank_lo", "rank_hi"):
        out[col] = np.nan
    out["eligible"] = out["n"] >= policy.min_n
    if cells:
        idx = [c.row for c in cells]
        stats = np.array([c.sums for c in cells])  # (k, 4)
        cols = [stats[:, j : j + 1] for j in range(4)]
        ess = np.array([c.ess for c in cells])
        shrunk = _shrink(*cols, ess)[:, 0]
        out.loc[idx, "shrunk_score"] = shrunk
        elig = out.loc[idx, "eligible"].to_numpy()
        if elig.any():
            # Replicate variance floor per cell (module docstring): the shrinkage model's s2 / ESS,
            # whatever the cell's block count; that count only decides whether it gets an interval.
            supported = np.array([c.n_blocks for c in cells]) >= policy.min_bootstrap_clusters
            floor = float(_pooled_var(*cols)[0]) / ess
            point = _ranks(shrunk[elig][:, None])[:, 0]
            best, worst = _bootstrap_ranks(cells, ess, floor, elig, policy)
            lo_q, hi_q = policy.rank_interval
            el_idx = np.asarray(idx)[elig]
            noise_seen = any(np.ptp(c.x) > 0 for c in cells)  # else s2 = 0: nothing to go on
            enough = supported[elig] & noise_seen
            out.loc[el_idx, "rank"] = point
            # A replicate tie leaves the order open: bound by the best and the worst position.
            lo = np.quantile(best, lo_q, axis=1, method="lower").astype(float)
            hi = np.quantile(worst, hi_q, axis=1, method="higher").astype(float)
            out.loc[el_idx, "rank_lo"] = np.where(enough, lo, np.nan)
            out.loc[el_idx, "rank_hi"] = np.where(enough, hi, np.nan)
    out["policy_version"] = policy.policy_version
    return out[_columns(by_cols)]


def _bootstrap_ranks(
    cells: list[_Cell],
    ess: np.ndarray,
    floor: np.ndarray,
    elig: np.ndarray,
    policy: ScoringPolicy,
) -> tuple[np.ndarray, np.ndarray]:
    """Best and worst (k_eligible, B) positions of shrunk scores over cluster-bootstrap replicates
    (`_rank_span`): they differ where a replicate ties cells.

    Each replicate resamples a cell's correlation blocks (`_Structure.clusters`) with replacement
    (multinomial counts), so correlated calls are drawn together; ESS is held at its full-sample
    value. Normal noise then tops the variance of a cell's replicate means up to `floor[i]` when
    resampling alone varies them less (few, identical or constant blocks).
    """
    rng = np.random.default_rng(policy.seed)
    nb = policy.n_bootstrap
    stats = np.empty((4, len(cells), nb))
    for i, cell in enumerate(cells):
        x, w, labels, n_cl = cell.x, cell.w, cell.blocks, cell.n_blocks
        per_cluster = np.stack(
            [np.bincount(labels, v, n_cl) for v in (w, w * x, w * x * x, w * w)], axis=1
        )
        counts = _block_counts(labels, nb, rng)
        sw, sx, sxx, sww = (counts @ per_cluster).T
        m = sx / sw
        top_up = rng.standard_normal(nb) * np.sqrt(max(floor[i] - m.var(), 0.0))
        stats[0, i] = m + top_up
        stats[1, i] = np.clip(sxx - sx * m, 0.0, None)
        stats[2, i] = sw - sww / sw
        stats[3, i] = sw
    shrunk = _shrink(stats[0], stats[1], stats[2], stats[3], ess)
    return _rank_span(shrunk[elig])


def leaderboard(
    trials: pd.DataFrame,
    by: str | Sequence[str] = "forecaster",
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> pd.DataFrame:
    """Leaderboard rows for the `all` stratum and each `sighting_tier` stratum."""
    by_cols = _by_cols(by)
    df = _prepare(trials, by_cols, policy, windows=True)
    strata = [(STRATUM_ALL, df)]
    if "sighting_tier" in df.columns:
        present = list(df["sighting_tier"].dropna().unique())
        ordered = [t for t in policy.tier_priority if t in present]
        ordered += sorted(t for t in present if t not in ordered)
        strata += [(t, df[df["sighting_tier"] == t]) for t in ordered]
    tables = [_stratum_table(sub, by_cols, name, policy) for name, sub in strata if len(sub)]
    if not tables:
        return pd.DataFrame(columns=_columns(by_cols))
    return pd.concat(tables, ignore_index=True)


def calibration_table(
    trials: pd.DataFrame,
    by: str | Sequence[str] = "forecaster",
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> pd.DataFrame:
    """Reliability bins per cell for probability calls (deduplicated, scored rows only)."""
    by_cols = _by_cols(by)
    df = _prepare(trials, by_cols, policy)
    if not {"probability", "outcome"} <= set(df.columns):
        raise ValueError("trials need probability and outcome columns")
    # NaN marks a call without a probability; other bad values were rejected in `_prepare`.
    df = df[df["probability"].astype(float).notna() & df["outcome"].astype(float).notna()]
    tables = []
    for key, g in df.groupby(by_cols, sort=True, dropna=False, observed=True):
        t = reliability_bins(g["probability"], g["outcome"], policy)
        for j, (col, val) in enumerate(zip(by_cols, key, strict=True)):
            t.insert(j, col, val)
        tables.append(t)
    if not tables:
        return pd.DataFrame(columns=[*by_cols, *RELIABILITY_COLUMNS])
    return pd.concat(tables, ignore_index=True)
