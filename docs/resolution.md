# Resolution and leaderboards

Run with Python 3.12 and uv after applying migrations and ingesting market data:

```sh
uv run mi db upgrade
uv run mi resolve --as-of 2026-10-30T00:00:00Z
uv run mi leaderboard build --as-of 2026-10-30T00:00:00Z
```

Migration `0006` adds `leaderboard_cells` after extraction migration `0005`
(`extraction_results`). The chain has one head, `0006`; upgrading an existing
`0005` database preserves extraction snapshots. Downgrading to `0005` removes
only the materialized leaderboard table.

Both jobs also accept `--enqueue`. Schedulers can call
`mi.resolution.jobs.work_one(engine, "resolution.resolve")` and
`work_one(engine, "resolution.leaderboard")`. Queue payloads pin the UTC cutoff and
complete scoring policy; enqueueing the same kind/cutoff/policy is idempotent, and
a new policy version can rescore the same cutoff. These jobs reserve an eight-hour lease
and allow 200 attempts. No recurring schedule is installed.

`resolve(engine, as_of=..., policy=...)` resolves due explicit horizons at 1×, 2×
and 3×, and horizonless forecasts at calendar 3/6/12 months. An inferred end date
does not become explicit. Only the 1× result enters ranking; later right results
give the forecaster page an “early” diagnostic label. Soft horizons average into
one trial with the scoring policy's lower weight, never three independent trials.
Conditions require dated evidence in forecast metadata (`condition_met_at`, optionally
`condition_known_at`) and a deadline. Free text alone remains pending. Retrospective
calls and calls with only retrospective sightings do not generate scores. Revisions
retain their original links and distinct forecast keys.

The runner reads existing `prices` and `macro_vintages` tables. It does not fetch
providers, invoke models, or write runtime files. Select dated bindings at `made_at`,
using priority descending and ID ascending to break ties. Binding date bounds are
inclusive. A missing preferred series is reported rather than substituted silently.

Prices require a `total_return` binding and `Price.field="total_return"`. Raw
continuous futures closes, including negative oil spot prices in 2020, cannot stand
in for a total-return proxy. Value uses trailing volatility at the call date and
the forward-implied return when available (explicit zero benchmark otherwise).
Both the observation date and knowledge time must be within the job cutoff; base
rate history is additionally limited to what was known at the call date. The entry
anchor and all pre-call observations used for volatility also use call-time vintages,
so later revisions cannot change the entry or ex-ante volatility. Daily
anchors more than seven calendar days old are unavailable. Missing or delisted
histories remain counted as unresolvable, with a reason and input snapshot.

Macro bindings support `first_print`, `close` (raw first-print level), and `yoy`
(percentage change between current and year-ago first prints). Missing first prints
never fall through to a revision. `forecast.meta.period`, when explicitly supplied,
is a period-start ISO date; otherwise derive it from the explicit end and the target's
monthly/quarterly/annual reference period. Soft and diagnostic horizons derive their
own periods. Direction uses first-print signs and historical base rates, including
zero and negative rates. Positive ordinal levels adapt this sign-only calculation to
the existing direction scorer; macro levels are never treated as tradable returns.
Relative macro calls measure the change in the spread of compatible first-print
series. Price relative calls use the existing sector/rating scorer.
Rate and yield targets also support raw first-print bindings, including the registry's
`policy decision date` and `daily close` periods. A dated `total_return` bond-proxy
binding instead uses the price path with the yield/price sign convention.

Numeric price forecasts require a direct quote and an explicit conversion for the
selected dated binding, even when target and binding unit names match. Configure
`target.meta.price_level_conversions["<binding UUID>"]` with `source_unit` (matching
`forecast.value_unit`, or the target unit when omitted) and a finite positive
`factor`: `outcome_level = forecast_level * factor`. An identity mapping requires
an explicit factor of 1. The mapping must account for the instrument and the actual
total-return series rebasing; no conversion is inferred from a spot price, ETF
symbol or unit name. Without this mapping the numeric call is unresolvable.
The runner converts levels, range bounds and probability thresholds into the outcome
scale and snapshots the conversion alongside the original forecast inputs.
Probability events use a stated direction, a numeric
threshold with `meta.event_operator="above"/"below"`, or an inclusive numeric range.
An undefined event stays unresolvable. Brier and reliability calibration use explicit
binary events; soft calls without a stated deadline have no single calibration trial.

For market benchmarks, add dated bindings with `calc="forward"`, `"ois"`, or
`"breakeven"`. Store the implied **level in outcome-series units**, with
`Price.field` equal to that calc, `as_of` equal to the exact maturity, and `known_at`
equal to the quote timestamp. Only quotes known by `made_at` qualify. There is no
implicit interpolation, annualization, or conversion between yield and price units.
Compatible available paths produce persisted market scores, information comparisons,
and `market:<kind>` leaderboard rows. Repeated human calls sharing a market path do
not multiply the market's trial count.

Resolutions preserve the binding ID, vendor/symbol/calc, dated bounds, vintage,
observation and knowledge timestamps, full used series/history, target metadata,
forecast inputs, cutoff, and complete scoring policy. Scores retain library details
and `policy_version`. Successful resolutions are immutable through the runner;
reruns skip them. A later cutoff retries unavailable data, preserving failed attempts.
Historical queries exclude resolutions evaluated after their cutoff. Changing policy
parameters requires a new version and a rescore.

`build_leaderboard` replaces one policy's cells atomically, using the existing
shrinkage, effective-n, minimum-n and bootstrap rank interval implementation.
Cells cover person, institution, topic, region, person/topic/region, and
institution/topic/region, plus all and sighting-tier strata. Topic comes from
`target.meta.topic`, then asset class, then canonical target ID. Date-valid person
affiliations supply missing institutions; reporting publishers never do. Calls with
no sightings are explicitly stratified as `unsighted`. Macro error metrics stay
separate per target so different units are not averaged. Value has its own metric.
Unavailable ranks or intervals are JSON nulls; cells expose `min_n` and policy.
Correlation windows follow the scorer: explicit price calls end on the observed
terminal bar, while partially resolved soft calls retain the policy's longest window.

`forecaster_page(engine, id, kind="person"|"institution", as_of=..., policy=...)`
returns the record, counts (including unresolvable calls), Brier/reliability,
current open calls, diagnostic labels, revision links and verbatim sighting evidence.
No dashboard or HTTP service is installed by this package.

Postgres regression tests live in `tests/resolution`. Oil 2020, Currie 2022 and
permabull controls use deterministic fixture paths and dated anchors to replay the
relevant failure modes; they are stylized controls, not claims of historically
verified investment returns.
