# Reaction label policy (`reaction-label/1.0.0`)

This is the normative Q3a contract for Layer 3 of
[the news design](05-news-dataset-and-grading.md). `mi.labels.policy` and `mi.labels.calendars` are pure policy libraries.
Q3b supplies validated market data; Q3c materializes shared return windows and joins
document revisions through `mi.labels.build` and `mi labels build`.
Changes to these rules require a new policy version. Calendar changes require a new
calendar version, including changes to asset suspension overlays. Old snapshots remain
reproducible. Scoring's separate forecast-policy version is unchanged.

## Sessions and availability

A session means the **main daily session**, with the opening auction's resulting price
at the start of continuous trading: 10:00 Europe/Moscow for MOEX, 09:30
America/New_York for US cash equities. Morning, evening, overnight and additional
weekend sessions are excluded in this policy. A loader must identify the main-session
open; an aggregate daily bar that includes those sessions cannot be relabelled a main
open. These are reaction measurements, not a claim that all assets can be traded at
these instants (especially reference FX and yields).

The included, immutable schedule snapshots are bounded: `moex-main/2026.1` covers
2026-01-01 through 2026-12-31; `nyse-main/2025-2026.1` covers 2025-01-01 through
2026-12-31. They encode exchange holidays, not government holidays. US early-close
days retain their ordinary open and count as one session. Carter's 2025-01-09 closure
is explicitly excluded. MOEX trades on 2026-01-05/06/08/09, 03-09 and 05-11 even
though these are Russian public holidays. Sources:

- [MOEX 2026 schedule](https://www.moex.com/n94207) and
  [main-session hours](https://www.moex.com/s3095).
- [NYSE 2025–2027 holidays and early closes](https://ir.theice.com/press/news-details/2024/NYSE-Group-Announces-2025-2026-and-2027-Holiday-and-Early-Closings-Calendar/default.aspx),
  [Carter exceptional closure](https://ir.theice.com/press/news-details/2024/The-New-York-Stock-Exchange-Will-Close-Markets-on-January-9-to-Honor-the-Passing-of-Former-President-Jimmy-Carter-on-National-Day-of-Mourning/default.aspx),
  [NYSE hours](https://www.nyse.com/markets/hours-calendars).

There is no extrapolation outside coverage: return `calendar_out_of_range`. A new
snapshot must be reviewed before extending coverage or using a different market
(e.g. a bond-specific calendar). A `SessionCalendar` can carry explicit dated opens,
exceptional closures and per-asset suspensions. Missing weekdays require closure
reasons. Suspensions are half-open instant intervals [start, end), with an asset and
reason. An asset suspension does **not** remove exchange sessions, shift the anchor,
or skip days to obtain a later exit: an affected endpoint returns `suspended`.
Suspensions inside the window do not invalidate two observed endpoints; missing
history in the volatility window is not compressed into an artificial daily return.

Use Q1a `effective_availability` and its `anchor_session_open`. Recompute availability
from the raw document fields with `market_tz=calendar.timezone` for each target market;
an uncertainty cutoff computed in a publisher timezone or UTC cannot be reused across
markets. The label anchor is the first session open **strictly later** than both
stored `available_at` and Q1a's
`reaction_effective_at` (which includes revisions). Date-only and low/unknown-confidence
availability skips the publication/first-seen calendar date, interpreted by Q1a in the
market timezone (date-only publication retains Q1a's explicit publication date).
A later availability/revision calendar date is also skipped for uncertain timestamps.
Compute these date floors and coverage checks from real publication/first-seen,
`available_at`, revision and prospective timestamps, never a synthetic end-of-day cutoff.
Default prospective mode also floors at Q1a's
`prospective_available_at` (ingestion/first-seen/revision). Historical reaction analysis
may explicitly select `prospective=False`; it still respects stored `available_at` and
must be reported separately from prospective grading. Q1a's
`mi.scoring.series.anchor_position` alternative is incompatible: it selects the last observation
at or before a timestamp, whereas labels require strict-after opens.

Horizons are exactly **1, 3, 5, 10, 20, 60 sessions**. End = calendar position(anchor) + h,
never h calendar days or h non-null prices. Evaluate maturity by the endpoint instant
being <= evaluation time; missing endpoints remain missing even when `matured=True`.
Unknown calendar coverage is not evidence of immaturity (`matured=None`).

## Measurements and corporate actions

Prices and reference FX use simple fractional returns `end / start - 1`; multiply by
100 only for display as percent. Do not compute log outcome returns. Yield input units
are explicit: percentage points, fractional rate, or basis points. Convert levels to
bp with factors 100, 10,000 or 1, then raw outcome = `end_bp - start_bp`. Negative and
zero yields are valid. Yields never enter a price-return or log-volatility calculation.

Equities require **split- and cash-dividend-adjusted main opens**, consistently adjusted
at both endpoints and throughout history within one price vintage. A dividend-induced
ex-date drop must not become a negative price reaction. Adjustment factors and vendor
provenance belong to the Q3b vintage manifest. Unadjusted equity opens and adjusted
closes are rejected, rather than combined with adjusted opens. No additional dividend
is added to an already adjusted series. Index/FX/commodity inputs use main-session
levels with the explicit `main_open` basis. These conventions are selected instead of
the alternative total-return/MCFTR policy. `mi.marketdata.total_return_index` reinvests
at **daily closes**; it cannot be used to manufacture adjusted opens. Q3b must provide
open adjustment factors or report `corporate_action_basis_unavailable`.

Equity benchmark excess = asset simple return minus benchmark simple return over the
**same instants**, IMOEX for MOEX names and SPX for US names. No nearest-price joins.
These are price-index benchmarks under the selected adjusted-open policy; do not
silently substitute MCFTR or a close-based total-return index. Other assets have no
benchmark in v1 (`excess_reason=not_applicable`). Missing/wrong-basis benchmark data
keeps the raw reaction and makes excess and scaled excess NULL with explicit reasons.

CBR reference FX has **no tradable open**. It uses the MOEX main-session grid solely
as a deterministic sampling clock, and is explicitly tagged `reference_fx` with
`reference_fixing` basis. At each endpoint, select the fixing whose explicit effective
interval [valid_from, valid_until) contains the sample, whose actual `published_at`
is <= sample and whose `known_at` is <= price-vintage cutoff. Within that interval
select the latest known revision. Never infer publication from the effective date,
never use a later publication at an earlier sample, never backfill across an expired
interval. A fixing can validly span a weekend/holiday if its explicit interval does.
No interval => `reference_fixing_missing`; absent publication provenance =>
`reference_availability_unknown`; publication after the sample =>
`reference_not_available`; no revision known at vintage => `not_known_at_vintage`.
This result is a **reference-rate change**, not an executable FX return. Q3b must
supply these intervals and availability metadata; none is fetched here.

## Strictly trailing scaling

Use at most 60 **daily changes** (61 levels) ending at the session immediately before
the anchor, minimum 20 changes (21 pre-anchor levels). Shorter history of 20–59 changes
uses all of it. Never use the anchor open or any later level in volatility, even if
an overnight jump occurred at the anchor. Sample history under the **same observed
price vintage as the endpoints**: `known_at <= min(price_vintage.cutoff, evaluated_at)`.
`known_at` is retrieval/ingestion time, so pre-anchor levels may be ingested or revised
after the anchor (historical backfills, T+1 daily feeds and post-anchor corporate-action
adjustments). The strict pre-anchor boundary applies to session instants, not ingestion
time. Gaps are not dropped or forward filled; missing sessions within this trailing
window produce `volatility_history_missing`.

- Price sigma: sample standard deviation (ddof=1) of daily log returns, reusing
  `mi.scoring.series.trailing_vol(values, anchor_position - 1, count)`. The existing
  helper includes the observation at its `pos`; its behavior is unchanged.
- Yield sigma: sample standard deviation (ddof=1) of daily **bp level differences**,
  using the separate shared `trailing_difference_vol` with an exclusive anchor boundary.
- Scaled = raw / (sigma × sqrt(h)); for equities scaled = excess / (sigma × sqrt(h)).
- Insufficient history => scaled NULL, `insufficient_volatility_history`. Zero or
  undefined sigma => scaled NULL, `volatility_zero_or_undefined`. Always preserve a
  successfully measured raw outcome, including the unscaled bp yield change.

Reference FX history is sampled using the same fixing rule at every historical session.
Its sigma is a log-change diagnostic on sampled reference rates, not tradable volatility.
A missing or unavailable fixing in this window produces `volatility_history_missing`.

## Missingness, identity and point-in-time data

Every result has independent `raw_reason`, `excess_reason`, `scaled_reason`, plus `matured`.
A present numeric value has no reason. NULL always has an explicit reason. Other reasons
are `not_matured`, `anchor_missing`, `end_missing`, `invalid_level`, `suspended`,
`calendar_out_of_range`, `benchmark_missing`, `benchmark_mismatch`,
`corporate_action_basis_unavailable`, `not_known_at_vintage`, `nonfinite_measurement`,
`not_applicable` and the
reference/scaling reasons above. Invalid configuration (unsupported horizon, unit,
naive timestamp or duplicate point revision) raises ValueError; it is not a missing quote.
At a point, choose latest `known_at <= min(price_vintage.cutoff, evaluated_at)`, using
`mi.marketdata.bitemporal.as_known_at`. Missing quotes never shift session positions.
The vintage ID must resolve to immutable source/adjustment inputs; the cutoff alone
is not an immutable dataset identity. Evaluation time is explicit, never wall-clock time.

Pure `ReturnKey` consists of (asset, anchor instant, horizon, policy version, calendar
version, price vintage). The vintage includes its immutable ID and aware cutoff.
The document-independent result can later be materialized once for that key.
`LabelKey` adds document ID and content revision; it retains all return-key dimensions,
including asset, horizon, policy version and price vintage. Revision, vintage and policy
changes create new identities; documents sharing an identical window share its return
key. Q3c joins these identities in the append-only structures described below; the pure
policy evaluator itself performs no persistence.

## Operations and acceptance

The Q3a policy has no runtime configuration, filesystem paths, network access or database
writes. Q3c checks guarded `MI_DATA_ROOT` before database writes and creates no filesystem
cache. Every loader/cache/export must stay under guarded `MI_DATA_ROOT` and use existing
`mi.marketdata`/bitemporal `prices` conventions. Static fixtures live under `tests/labels`;
test output may use temporary test directories. Do not create live data in the checkout.

Run policy fixtures and shared scoring regression checks with Python 3.12:

```sh
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache uv run --python 3.12 pytest -p no:cacheprovider tests/labels tests/scoring
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache uv run ruff check --no-cache src/mi/labels src/mi/scoring/series.py tests/labels tests/scoring/test_difference_vol.py
```

The offline fixtures also include a bounded MOEX equity crisis schedule (2022-02-25
through the limited 2022-03-24 reopening) from the
[CBR 2022 report](https://www.cbr.ru/collection/collection/file/46299/ar_2022_e.pdf) and
[MOEX reopening notice](https://www.moex.com/n45535?nt=201). It tests the long closure
without claiming an OFZ calendar or a registry of securities eligible at reopening.

The Q3a fixtures need no DB. Q3c adds migration `0016` after `0015` (one Alembic head).
Certified main-open/adjustment vintages and calendar coverage remain prerequisites for
numeric measurements; unsupported history remains explicitly missing. See the
[Q3c runbook](ops.md#q3c-reaction-label-materialization) for deployment and acceptance.


## Q3c materialization and document joins

`reaction_contracts` freezes the complete policy and calendar contents (including sources,
opens, closures and suspension overlays). Suspension overlays use the persisted asset
ID (canonical target ID for linked assets, or the context ID such as IMOEX). Reusing a
version with changed contents fails.
`reaction_returns` stores each complete `ReturnKey` once, referencing the immutable Q3b
`price_vintages` row. Its input snapshot retains the selected asset, vendor, symbol,
field, quote direction and dated registry bindings, plus benchmark inputs. All price
points, adjustment factors and source manifests remain reachable through that vintage.
A vintage must be a complete Q3b point set; the legacy vintage without original source
provenance is rejected. Different vintages are never stitched together implicitly.

`reaction_evaluations` appends the independent raw/excess/scaled values and reasons,
unit, sigma and nullable maturity at explicit evaluation instants. Before maturity there
is no need to evaluate again until the endpoint; after maturity, evaluations may change
only while the observed vintage cutoff advances toward its immutable cutoff. A final
missing endpoint is never replaced by a later non-null price. Evaluating an earlier
instant later preserves both observations. `label_results(..., evaluated_at=...)` joins
to the latest stored evaluation at or before the supplied time; no earlier evaluation
means unknown, not evidence of immaturity. Coverage failures retain all three reasons
and unknown maturity even when no anchor can be formed.

`reaction_labels` retains document ID/content revision, prospective mode and **all**
return dimensions with a composite foreign key to the shared window. Existing joins and
availability snapshots are immutable. New document revisions, policy/calendar versions
or price vintages add identities; older revisions continue to mature. Retrospective
joins are explicitly marked `prospective=false` and must be reported separately.

Every Russian-language document (`ru`, including region variants) or Russian source
(`region_tags` RU/Russia/RUS/Россия, or configured source language ru) receives IMOEX,
USD/RUB and OFZ10y. Other documents receive SPX, UST10y, DXY and Brent. Ticker/alias
candidates in title and clean text use the existing dated Q2b resolver; ambiguous issuer
names remain unresolved. Dated bindings constrain endpoint and volatility history too.
Context selection and deterministic matching never require annotations. Additional
priced entities use an equal-weight strict majority of current-revision successful
annotations available by evaluation time: the latest cell per stable seat contributes
one vote, independent of duplicate entities or prompt/config revisions. Failed, stale
and future annotations do not vote. A single available seat can supply consensus.
Consensus IDs are revalidated through the dated resolver. Joins record the selection
reason and supporting annotation IDs; later coverage may add joins without deleting
previously materialized document labels.

Only reviewed MOEX/US calendar mappings are supported; nonessential targets on other
markets need explicit registry `meta.reaction_market` and a reviewed calendar. No loader
or total-return helper is called from the builder. Source streams with ambiguous vendors
are rejected. Context symbols are matched without case sensitivity; non-benchmark
context assets also use their dated registry symbols (for example OFZ `RUOFZ10Y`).
Registry `reference_rate` bindings select reference FX sampling for linked assets such
as CNY/RUB. SPX also permits its actual index symbol `^GSPC`. SPY/MCFTR proxies and close levels cannot substitute for
SPX/IMOEX main opens. Non-context assets use their dated registry symbols and certified
measurement fields (`adjusted_open`, `open`, `yield`, or reference `close`). Yield units
must be explicit and consistent. CBR intervals retain every revision until Q3a sampling.

All four Q3c tables reject UPDATE, DELETE and TRUNCATE. Database checks enforce supported
horizons, positive document revisions, independent value/reason pairs, finite numeric
outcomes, and complete matching return dimensions on document joins. Builders serialize
with a transaction advisory lock and commit atomically through the CLI. No LLM, network
request, cache, or trading-bot access is needed.
