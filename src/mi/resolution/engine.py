"""Resolution jobs: dated bindings -> immutable input snapshots -> versioned scores."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.db.models import Forecast, ForecastSighting, ForecastType, Resolution, Score, Target
from mi.resolution.data import (
    binding_snapshot,
    bindings,
    json_value,
    macro_actual,
    macro_period,
    macro_table,
    market_paths,
    price_level_scale,
    price_series,
    require_fresh_anchors,
    target_spec,
)
from mi.scoring import (
    DEFAULT_POLICY,
    ScoringDataError,
    ScoringPolicy,
    base_rate,
    brier_score,
    direction_information,
    direction_score,
    information_score,
    macro_forecast_error,
    price_target_score,
    rating_score,
    value_score,
)
from mi.scoring.forecasts import condition_status
from mi.scoring.series import clean_series, resolve_window
from mi.scoring.timestamps import utc_instant

FINAL_OUTCOMES = {"right", "wrong", "resolved", "void_condition_unmet", "excluded_retrospective"}


@dataclass
class ResolveResult:
    attempted: int = 0
    resolved: int = 0
    unresolvable: int = 0
    pending_condition: int = 0
    void: int = 0
    skipped: int = 0


def horizons(forecast: Forecast, policy: ScoringPolicy):
    made = utc_instant(forecast.made_at, "made_at")
    if forecast.horizon_explicit:
        delta = utc_instant(forecast.horizon_end, "horizon_end") - made
        for multiple in (1, *policy.early_multiples):
            yield multiple, None, made + delta * multiple
    else:
        for months in policy.soft_horizons_months:
            yield None, months, made + pd.DateOffset(months=months)


def _condition_timestamp(value: object, name: str) -> pd.Timestamp | None:
    if value is None:
        return None
    # JSON numbers are interpreted as epoch offsets by pandas; other JSON types
    # can raise TypeError or bypass truthiness checks. Evidence must name a date.
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a date string or null")
    try:
        instant = utc_instant(value, name)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a valid date string") from exc
    if pd.isna(instant):
        raise ValueError(f"{name} must be a valid date string")
    return instant


def _condition(f: Forecast, as_of: pd.Timestamp) -> str:
    if f.retrospective:
        return "excluded_retrospective"
    if not f.condition_text and f.condition_deadline is None:
        return "unconditional"
    # Predicate interpretation is not guessed. Extraction/owner supplied evidence lives
    # in meta; its knowledge time is respected as well as its occurrence time.
    # Validate both fields before a future knowledge time can hide bad evidence.
    met = _condition_timestamp(f.meta.get("condition_met_at"), "condition_met_at")
    known = _condition_timestamp(
        f.meta.get("condition_known_at", f.meta.get("condition_met_at")), "condition_known_at"
    )
    if known is not None and known > as_of:
        met = None
    if f.condition_deadline is None:
        return "pending_condition"
    state = condition_status(f.condition_deadline, met, as_of)
    return {"unmet": "void_condition_unmet", "pending": "pending_condition"}.get(state, state)


def _put(session: Session, resolution: Resolution, metric: str, value: float | None, details: dict):
    session.add(
        Score(
            forecast_id=resolution.forecast_id,
            resolution_id=resolution.id,
            metric=metric,
            value=value,
            policy_version=resolution.policy_version,
            details=json_value(details),
        )
    )


def _series(session, binding, as_of, made, end, snapshot):
    s, observations = price_series(session, binding, as_of)
    hist, history_snapshot = price_series(session, binding, made)
    snapshot.update(series=observations, history=history_snapshot)
    for name, data in (("outcome", s), ("ex-ante history", hist)):
        if data.empty or not np.isfinite(data.to_numpy()).all() or (data <= 0).any():
            raise ScoringDataError(
                f"{name} total-return data is missing, non-finite or non-positive"
            )
    # Revisions learned later must not change the entry anchor or ex-ante vol.
    # Outcome observations after made_at use the job's knowledge cutoff.
    combined = pd.concat([hist, s[s.index > made]])
    snapshot["price_history_rule"] = (
        "at/before made_at: call-time vintages; after made_at: job-cutoff vintages"
    )
    require_fresh_anchors(combined, made, end)
    return clean_series(combined), clean_series(hist)


def _market(session, f, made, end, binding, snapshot):
    paths = market_paths(session, f.target_id, made, end)
    usable = [p for p in paths if p.snapshot["unit"] == binding.unit and binding.unit is not None]
    snapshot["market_paths"] = [p.snapshot for p in usable]
    snapshot["market_unavailable"] = (
        None if usable else "no exact-maturity quote known at made_at in the resolution units"
    )
    return usable


def _probability(
    f: Forecast,
    actual: float,
    start: float | None,
    direction_hit: float | None,
    level_scale: float = 1.0,
):
    if f.probability is None:
        return None
    if f.direction in (-1, 0, 1) and direction_hit is not None:
        return direction_hit
    if f.value_level is not None:
        op = f.meta.get("event_operator")
        if not isinstance(op, str) or op not in {"above", "below"}:
            raise ScoringDataError(
                "probability level events require meta.event_operator=above/below"
            )
        level = f.value_level * level_scale
        return float(actual > level if op == "above" else actual < level)
    if f.value_low is not None and f.value_high is not None:
        return float(f.value_low * level_scale <= actual <= f.value_high * level_scale)
    raise ScoringDataError("probability call has no defined direction, threshold or range event")


def _price_scores(session, f, target, binding, made, end, as_of, diagnostic, snapshot, policy):
    s, hist = _series(session, binding, as_of, made, end, snapshot)
    spec = target_spec(target, binding)
    level_scale = 1.0
    if f.forecast_type in {ForecastType.LEVEL, ForecastType.RANGE} or (
        f.forecast_type == ForecastType.PROBABILITY
        and f.direction is None
        and any(v is not None for v in (f.value_level, f.value_low, f.value_high))
    ):
        if spec.series_sign != 1:
            raise ScoringDataError(
                "numeric target and total-return proxy have incompatible units/quote"
            )
        source_unit = f.value_unit or target.unit
        level_scale = price_level_scale(target, binding, source_unit)
        snapshot["level_conversion"] = {
            "binding_id": str(binding.id),
            "source_unit": source_unit,
            "outcome_unit": binding.unit,
            "factor": level_scale,
        }
        if any(
            v is not None and not math.isfinite(v * level_scale)
            for v in (f.value_level, f.value_low, f.value_high)
        ):
            raise ScoringDataError("converted numeric target is non-finite")
    horizon = end - made
    w = resolve_window(s, made, horizon)
    start, actual = float(s.iloc[w.start_pos]), float(s.iloc[w.end_pos])
    paths = _market(session, f, made, end, binding, snapshot)
    metrics = {}
    hit = None
    direction = f.direction
    if f.forecast_type == ForecastType.RELATIVE:
        other = session.get(Target, f.relative_target_id) if f.relative_target_id else None
        candidates = bindings(session, other.id, made, ("total_return",)) if other else []
        if not candidates:
            raise ScoringDataError("relative target has no dated total-return binding")
        relative = {}
        sector, _ = _series(session, candidates[0], as_of, made, end, relative)
        snapshot["relative"] = relative
        result = rating_score(s, sector, made, horizon, direction, policy)
        hit = result.hit
        metrics["rating"] = (result.signed_z, asdict(result))
        rank, rank_metric, weight = result.signed_z, "rating", result.weight
    elif f.forecast_type in {ForecastType.LEVEL, ForecastType.RANGE}:
        level = (
            f.value_level
            if f.forecast_type == ForecastType.LEVEL
            else (f.value_low + f.value_high) / 2
        ) * level_scale
        if level <= 0:
            raise ScoringDataError("numeric target must be positive in total-return proxy units")
        result = price_target_score(s, made, horizon, level, policy)
        direction, hit = result.implied_direction, result.direction_hit
        metrics["price_target"] = (-abs(result.terminal_error_z), asdict(result))
        rank, rank_metric, weight = -abs(result.terminal_error_z), "price_target", 1.0
        if f.forecast_type == ForecastType.RANGE:
            low, high = f.value_low * level_scale, f.value_high * level_scale
            metrics["range_coverage"] = (
                float(low <= actual <= high),
                {
                    "low": low,
                    "high": high,
                    "actual": actual,
                },
            )
    elif direction == 0 and f.forecast_type in {ForecastType.DIRECTION, ForecastType.PROBABILITY}:
        hit = float(actual == start)
        br = base_rate(hist, horizon, 0)
        rank, rank_metric, weight = hit - br, "direction", 1.0
        metrics["direction"] = (
            rank,
            {"hit": hit, "base_rate": br, "skill": rank, "label": "right" if hit else "wrong"},
        )
    elif direction in (-1, 1):
        if diagnostic:
            hit = float(np.sign(actual / start - 1) == spec.series_direction(direction))
            return hit, actual, {"diagnostic_hit": (hit, {"rank_eligible": False})}
        result = direction_score(s, made, horizon, direction, spec, hist, policy)
        hit = result.hit
        metrics["direction"] = (result.skill, asdict(result))
        rank, rank_metric, weight = result.skill, "direction", 1.0
    elif f.forecast_type == ForecastType.PROBABILITY:
        outcome = _probability(f, actual, start, None, level_scale)
        rank = -brier_score([f.probability], [outcome])
        hit, rank_metric, weight = outcome, "probability", 1.0
    else:
        raise ScoringDataError("flat direction requires a relative/hold rating or a defined range")
    if diagnostic:
        return hit, actual, {"diagnostic_hit": (hit, {"rank_eligible": False})}
    if direction in (-1, 1) and f.forecast_type != ForecastType.RELATIVE:
        forward = next((p for p in paths if p.kind == "forward" and p.value > 0), None)
        try:
            value = value_score(
                s,
                made,
                horizon,
                direction,
                spec,
                None if forward is None else forward.value / start - 1,
                policy,
            )
            metrics["value"] = (
                value.z,
                {**asdict(value), "benchmark_kind": "zero" if forward is None else "forward"},
            )
        except ScoringDataError as exc:
            metrics["value"] = (None, {"status": "unscorable", "reason": str(exc)})
    for path in paths:
        if rank_metric == "price_target":
            if path.value <= 0:
                metrics[f"market:{path.kind}"] = (
                    None,
                    {"status": "unscorable", "reason": "non-positive implied total-return level"},
                )
                continue
            market = price_target_score(s, made, horizon, path.value, policy)
            metrics[f"market:{path.kind}"] = (
                -abs(market.terminal_error_z),
                {
                    **asdict(market),
                    "rank_metric": "price_target",
                    "hit": market.direction_hit,
                    "expected": path.value,
                    "reference": path.snapshot,
                },
            )
            info = information_score(
                level, path.value, actual, reference_kind="market_implied", policy=policy
            )
            metrics[f"information:{path.kind}"] = (info.gain, asdict(info))
            continue
        if direction in (-1, 1):
            info = direction_information(direction, start, path.value, actual, spec, policy=policy)
            metrics[f"information:{path.kind}"] = (info.hit_vs_reference, asdict(info))
        market_sign = int(np.sign(path.value - start))
        if market_sign:
            market = direction_score(
                s, made, horizon, market_sign * spec.series_sign, spec, hist, policy
            )
            market_rank, market_hit = market.skill, market.hit
        else:
            market_hit = float(actual == start)
            market_rank = market_hit - base_rate(hist, horizon, 0)
        metrics[f"market:{path.kind}"] = (
            market_rank,
            {
                "rank_metric": "direction",
                "resolved_at": w.end_at,
                "hit": market_hit,
                "expected": path.value,
                "reference": path.snapshot,
            },
        )
    outcome = _probability(f, actual, start, hit, level_scale)
    if outcome is not None:
        metrics["brier"] = (
            brier_score([f.probability], [outcome]),
            {"probability": f.probability, "outcome": outcome},
        )
    metrics["rank"] = (
        rank,
        {
            "rank_metric": rank_metric,
            "resolved_at": w.end_at,
            "weight": weight,
            "hit": hit,
            "probability": f.probability,
            "outcome": outcome,
        },
    )
    return hit, actual, metrics


def _macro_direction(table, calc, made, end, actual, direction, snapshot, policy):
    # The direction scorer expects positive levels. A fixed monotonic transform
    # preserves *all* signs (including negative rates) without changing the base
    # rate, while never interpreting macro changes as tradable returns. Ordinal
    # levels preserve signs even when raw values are zero, negative or very large.
    prints = {}
    for period in sorted(table["period"].unique()):
        try:
            value, released = macro_actual(table, period, calc)
        except ScoringDataError:
            continue  # an unavailable historical first print is never replaced by a revision
        if released <= made:
            prints[released] = value
    if not prints:
        raise ScoringDataError("no first-print history known at made_at for macro direction")
    raw = pd.Series(prints, dtype=float).sort_index()
    levels = {value: float(i + 1) for i, value in enumerate(sorted({*raw, actual}))}
    hist = raw.map(levels)
    series = hist.copy()
    series.loc[end] = levels[actual]
    snapshot["direction_history"] = {
        "transform": "positive ordinal levels of first prints; signs only, no return/value score",
        "observations": [{"known_at": at.isoformat(), "value": value} for at, value in raw.items()],
    }
    if direction == 0:
        hit = float(actual == raw.iloc[-1])
        br = base_rate(hist, end - made, 0)
        return hit, hit - br, {"hit": hit, "base_rate": br, "skill": hit - br}
    result = direction_score(series, made, end - made, direction, history=hist, policy=policy)
    return result.hit, result.skill, asdict(result)


def _macro_scores(session, f, target, binding, made, end, as_of, diagnostic, snapshot, policy):
    table, observations = macro_table(session, binding, as_of)
    snapshot["series"] = observations
    period = macro_period(
        target, end, f.meta.get("period") if f.horizon_explicit and not diagnostic else None
    )
    actual, released = macro_actual(table, period, binding.calc)
    snapshot.update(period=period.isoformat(), first_print_at=released.isoformat())
    if released <= made:
        raise ScoringDataError("macro first print was already known when the forecast was made")
    calc = binding.calc
    if f.forecast_type == ForecastType.RELATIVE:
        other = session.get(Target, f.relative_target_id) if f.relative_target_id else None
        candidates = (
            bindings(session, other.id, made, ("first_print", "close", "yoy"))
            if other and other.kind in {"macro", "rate", "yield"}
            else []
        )
        if not candidates or other.unit != target.unit:
            raise ScoringDataError(
                "relative macro target needs a compatible dated binding and units"
            )
        relative_binding = candidates[0]
        relative_table, relative_snapshot = macro_table(session, relative_binding, as_of)
        other_period = macro_period(
            other,
            end,
            f.meta.get("relative_period") if f.horizon_explicit and not diagnostic else None,
        )
        other_actual, other_at = macro_actual(relative_table, other_period, relative_binding.calc)
        snapshot.update(relative=relative_snapshot, leg_actuals=[actual, other_actual])
        actual -= other_actual
        spread = []
        for p in sorted(set(table["period"]) & set(relative_table["period"])):
            try:
                a, at = macro_actual(table, p, binding.calc)
                b, bt = macro_actual(relative_table, p, relative_binding.calc)
            except ScoringDataError:
                continue
            spread.append({"period": p, "known_at": max(at, bt), "value": a - b})
        table = pd.DataFrame(spread, columns=["period", "known_at", "value"])
        calc = "first_print"
        snapshot["first_print_at"] = max(released, other_at).isoformat()
    if f.direction in (-1, 0, 1) and f.forecast_type in {
        ForecastType.DIRECTION,
        ForecastType.PROBABILITY,
        ForecastType.RELATIVE,
    }:
        signed_direction = f.direction * target_spec(target, binding).series_sign
        hit, rank, details = _macro_direction(
            table, calc, made, end, actual, signed_direction, snapshot, policy
        )
        if diagnostic:
            return hit, actual, {"diagnostic_hit": (hit, {"rank_eligible": False})}
        paths = (
            _market(session, f, made, end, binding, snapshot)
            if f.forecast_type != ForecastType.RELATIVE
            else []
        )
        metrics = {"direction": (rank, details)}
        for path in paths:
            start = snapshot["direction_history"]["observations"][-1]["value"]
            market_sign = int(np.sign(path.value - start))
            mhit, mscore, mdetails = _macro_direction(
                table, binding.calc, made, end, actual, market_sign, {}, policy
            )
            metrics[f"market:{path.kind}"] = (
                mscore,
                {
                    **mdetails,
                    "rank_metric": "direction",
                    "hit": mhit,
                    "expected": path.value,
                    "reference": path.snapshot,
                },
            )
            if f.direction:
                info = direction_information(f.direction, start, path.value, actual, policy=policy)
                metrics[f"information:{path.kind}"] = (info.hit_vs_reference, asdict(info))
        outcome = _probability(f, actual, None, hit)
        if outcome is not None:
            metrics["brier"] = (
                brier_score([f.probability], [outcome]),
                {"probability": f.probability, "outcome": outcome},
            )
        metrics["rank"] = (
            rank,
            {
                "rank_metric": "direction",
                "weight": 1.0,
                "hit": hit,
                "probability": f.probability,
                "outcome": outcome,
            },
        )
        return hit, actual, metrics
    if diagnostic:
        # Numeric first-print checks are diagnostic errors, never new ranking trials.
        predicted = (
            f.value_level
            if f.value_level is not None
            else ((f.value_low + f.value_high) / 2 if f.value_low is not None else None)
        )
        if predicted is None:
            raise ScoringDataError("macro diagnostic requires a numeric level/range")
        result = macro_forecast_error(
            predicted,
            pd.DataFrame(
                [
                    {
                        "period": period,
                        "known_at": released,
                        "value": actual,
                    }
                ]
            ),
            period,
            made_at=made,
            policy=policy,
        )
        return None, actual, {"diagnostic_macro_error": (result.error, asdict(result))}
    paths = _market(session, f, made, end, binding, snapshot)
    metrics = {}
    rank_metric = f"macro:{target.id}"
    if f.forecast_type in {ForecastType.LEVEL, ForecastType.RANGE}:
        if f.value_unit is not None and f.value_unit != binding.unit:
            raise ScoringDataError("macro forecast and binding have incompatible units")
        predicted = (
            f.value_level
            if f.forecast_type == ForecastType.LEVEL
            else (f.value_low + f.value_high) / 2
        )
        result = macro_forecast_error(
            predicted,
            pd.DataFrame(
                [
                    {
                        "period": period,
                        "known_at": released,
                        "value": actual,
                    }
                ]
            ),
            period,
            made_at=made,
            policy=policy,
        )
        metrics["macro_error"] = (result.error, asdict(result))
        rank = -result.abs_error
        hit = None
        if f.forecast_type == ForecastType.RANGE:
            hit = float(f.value_low <= actual <= f.value_high)
            metrics["range_coverage"] = (
                hit,
                {"actual": actual, "low": f.value_low, "high": f.value_high},
            )
        for path in paths:
            info = information_score(
                predicted, path.value, actual, reference_kind="market_implied", policy=policy
            )
            metrics[f"information:{path.kind}"] = (info.gain, asdict(info))
            market = macro_forecast_error(
                path.value,
                pd.DataFrame(
                    [
                        {
                            "period": period,
                            "known_at": released,
                            "value": actual,
                        }
                    ]
                ),
                period,
                made_at=made,
                policy=policy,
            )
            metrics[f"market:{path.kind}"] = (
                -market.abs_error,
                {
                    **asdict(market),
                    "rank_metric": rank_metric,
                    "expected": path.value,
                    "reference": path.snapshot,
                },
            )
    elif f.forecast_type == ForecastType.PROBABILITY and f.direction is None:
        hit = _probability(f, actual, None, None)
        rank = -brier_score([f.probability], [hit])
        rank_metric = "probability"
    else:
        raise ScoringDataError("macro direction/relative call needs a numeric release event")
    outcome = _probability(f, actual, None, hit)
    if outcome is not None:
        metrics["brier"] = (
            brier_score([f.probability], [outcome]),
            {"probability": f.probability, "outcome": outcome},
        )
    metrics["rank"] = (
        rank,
        {
            "rank_metric": rank_metric,
            "weight": 1.0,
            "hit": hit,
            "probability": f.probability,
            "outcome": outcome,
        },
    )
    return hit, actual, metrics


def resolve(
    engine: Engine, *, as_of: object, policy: ScoringPolicy = DEFAULT_POLICY
) -> ResolveResult:
    """Resolve every due horizon. Successful snapshots never change on a rerun.

    Missing data is counted as unresolvable and retried on a later as_of; failed
    attempts remain auditable. Row locks serialize concurrent jobs for the same call.
    No inferred horizon is promoted to an explicit horizon.
    """
    cutoff = utc_instant(as_of, "as_of")
    result = ResolveResult()
    with Session(engine, join_transaction_mode="create_savepoint") as session, session.begin():
        forecasts = session.scalars(
            select(Forecast)
            .where(Forecast.made_at <= cutoff)
            .order_by(Forecast.id)
            .with_for_update()
        ).all()
        for f in forecasts:
            made = utc_instant(f.made_at, "made_at")
            for multiple, months, end in horizons(f, policy):
                if end > cutoff:
                    continue
                previous = session.scalars(
                    select(Resolution).where(
                        Resolution.forecast_id == f.id,
                        Resolution.horizon_mult == multiple,
                        Resolution.soft_horizon_months == months,
                        Resolution.policy_version == policy.policy_version,
                        Resolution.evaluated_at <= cutoff,
                    )
                ).all()
                if any(
                    r.input_snapshot.get("policy") != json_value(policy.as_dict()) for r in previous
                ):
                    raise ValueError("policy parameters changed without a new policy_version")
                if any(r.outcome in FINAL_OUTCOMES or r.evaluated_at == cutoff for r in previous):
                    result.skipped += 1
                    continue
                diagnostic = multiple is not None and multiple != 1
                snapshot = {
                    "as_of": cutoff.isoformat(),
                    "made_at": made.isoformat(),
                    "horizon_end": end.isoformat(),
                    "policy": json_value(policy.as_dict()),
                    "forecast": json_value(
                        {
                            k: getattr(f, k)
                            for k in (
                                "forecast_key",
                                "target_id",
                                "forecast_type",
                                "direction",
                                "value_level",
                                "value_low",
                                "value_high",
                                "value_unit",
                                "probability",
                                "conviction",
                                "condition_text",
                                "condition_deadline",
                                "meta",
                            )
                        }
                    ),
                    "diagnostic_only": diagnostic,
                }
                try:
                    state = _condition(f, cutoff)
                except ValueError as exc:
                    state = "unresolvable"
                    snapshot["reason"] = f"invalid condition evidence: {exc}"
                sightings = session.scalars(
                    select(ForecastSighting).where(ForecastSighting.forecast_id == f.id)
                ).all()
                if sightings and all(s.retrospective for s in sightings):
                    state = "excluded_retrospective"
                row = Resolution(
                    forecast_id=f.id,
                    horizon_mult=multiple,
                    soft_horizon_months=months,
                    evaluated_at=cutoff,
                    outcome="unresolvable",
                    input_snapshot={},
                    policy_version=policy.policy_version,
                )
                metrics = {}
                if state in {
                    "unresolvable",
                    "pending_condition",
                    "void_condition_unmet",
                    "excluded_retrospective",
                }:
                    row.outcome = state
                else:
                    try:
                        if end <= made:
                            raise ScoringDataError("horizon must be after made_at")
                        if any(
                            value is not None and not math.isfinite(value)
                            for value in (
                                f.value_level,
                                f.value_low,
                                f.value_high,
                                f.probability,
                            )
                        ):
                            raise ScoringDataError("forecast contains a non-finite numeric value")
                        target = session.get(Target, f.target_id) if f.target_id else None
                        if target is None:
                            raise ScoringDataError("target is unresolved")
                        calcs = (
                            ("first_print", "close", "yoy")
                            if target.kind == "macro"
                            else ("total_return", "first_print", "close", "yoy")
                            if target.kind in {"rate", "yield"}
                            else ("total_return",)
                        )
                        candidates = bindings(session, target.id, made, calcs)
                        if not candidates:
                            raise ScoringDataError("no compatible dated series binding at made_at")
                        binding = candidates[0]
                        snapshot["binding"] = binding_snapshot(binding)
                        snapshot["target"] = json_value(
                            {
                                k: getattr(target, k)
                                for k in (
                                    "id",
                                    "kind",
                                    "region",
                                    "asset_class",
                                    "unit",
                                    "sign_convention",
                                    "reference_period",
                                    "meta",
                                )
                            }
                        )
                        # Rates/yields can bind either to a bond TR proxy or to a
                        # raw published rate. The dated binding determines the path.
                        scorer = _macro_scores if binding.calc != "total_return" else _price_scores
                        hit, actual, metrics = scorer(
                            session,
                            f,
                            target,
                            binding,
                            made,
                            end,
                            cutoff,
                            diagnostic,
                            snapshot,
                            policy,
                        )
                        row.outcome = "resolved" if hit is None else "right" if hit else "wrong"
                        row.outcome_value = actual
                    except ScoringDataError as exc:
                        snapshot["reason"] = str(exc)
                row.input_snapshot = json_value(snapshot)
                session.add(row)
                session.flush()
                for name, (value, details) in metrics.items():
                    if value is not None and not math.isfinite(value):
                        raise ValueError(f"non-finite {name} score")
                    _put(session, row, name, value, details)
                result.attempted += 1
                if row.outcome == "unresolvable":
                    result.unresolvable += 1
                elif row.outcome == "pending_condition":
                    result.pending_condition += 1
                elif row.outcome in {"void_condition_unmet", "excluded_retrospective"}:
                    result.void += 1
                else:
                    result.resolved += 1
    return result
