# Predictive grading runbook (Q4b)

`mi grade report` reads append-only annotations and materialized reaction labels. It
never runs annotation, fetches prices, builds labels, trains a model, opens the final
quarter, or takes a trading action. Annotation quality and frozen-gold bakeoffs remain
in `mi eval`; the forecaster scoreboard remains in `mi leaderboard`. The
[dashboard runbook](dashboard.md) documents Q4c's read-only display of these outputs.

## Declare the protocol before inspecting results

Save a JSON protocol in the data root, under version control or an immutable run
manifest, **before** looking at scores. Do not choose cohorts, dates, thresholds,
fields, horizons or context assets based on this report. The report embeds the entire
protocol so a rerun can be audited. A cohort identifies exactly one immutable seat
revision, template SHA and schema version; friendly names must be unique. Failed,
missing, future, other-prompt, other-schema and other-revision annotations do not fill
that cell. All three fields are always reported, including empty cells.

Example (replace the UUID and cohort identity with existing stored identities):

```json
{
  "start": "2026-01-01",
  "end": "2026-12-31",
  "evaluated_at": "2027-01-10T00:00:00Z",
  "vintage_id": "00000000-0000-0000-0000-000000000001",
  "policy_version": "reaction/1",
  "calendar_versions": ["moex-main/2026.1"],
  "cohorts": [{
    "name": "sonnet-fixed",
    "seat_revision": "REPLACE_WITH_STORED_REVISION",
    "template_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "schema_version": "annotation.v1"
  }],
  "horizons": [1, 3, 5, 10, 20, 60],
  "context_assets": ["IMOEX", "USD/RUB", "OFZ10y"],
  "min_train_sessions": 60,
  "test_sessions": 126,
  "min_cross_section": 5,
  "min_dates": 20,
  "min_coverage": 0.5,
  "min_bootstrap_blocks": 3,
  "bootstrap_reps": 2000,
  "alpha": 0.05,
  "seed": 0
}
```

The example's version strings are illustrative; query the stored Q2a identity and
Q3c contracts instead of assuming defaults. The calendar contract must cover the
entire declared date interval. No new tables or migrations are required.

```sh
uv run mi grade report --plan "$MI_DATA_ROOT/etc/grading.json" --format markdown
uv run mi grade report --plan "$MI_DATA_ROOT/etc/grading.json" --format json \
  --output grading/report.json
uv run mi grade report --plan "$MI_DATA_ROOT/etc/grading.json" --format markdown \
  --output grading/report.md
```

Without `--output`, output goes to stdout. Relative output paths are relative to
`MI_DATA_ROOT`; absolute paths must be inside it. The normal data-volume guard runs
before database access, and symlink/dot-dot escapes are rejected. Files are private
(mode 0600), atomically replaced using the existing sandbox writer. The database
transaction is repeatable-read and read-only. Tests use temporary data roots and a
unique local Postgres database on port 55433; no external network is needed.

## Exact evaluation rules

The entire calendar quarter containing `end` is sealed, including a partial final
quarter. For `end=2026-12-31`, nothing from 2026-10-01 onwards is scored. There is no
holdout-release option. Quarter boundaries and trade dates use the pinned exchange
calendar's timezone. The evaluation clock is normalized to UTC for serialization,
but `end` is checked against its local date in **every** pinned calendar after loading
the contracts. Equivalent instants with different supplied offsets behave identically.
The loader does not fetch evaluations for sealed anchors or windows crossing
development boundaries.

Splits use each pinned calendar's actual session opens. Start with
`min_train_sessions`, then walk forward by `test_sessions`, expanding training history
at every fold. To admit observations at horizon h, a full test fold must contain
more than 2h sessions; shorter/partial folds correctly report no support. Training windows ending at or after test start are purged. The first
h test sessions are embargoed. Test windows ending at or beyond the next split or
holdout boundary are purged too. An exact endpoint on a boundary is excluded. No
calendar-day approximation is used. The JSON split ledger records train boundaries,
retained/purged training sessions, embargo and admitted test counts. These are
fixed diagnostic signals, so nothing is fitted on the training portion; only the
out-of-sample test portions enter predictive metrics.

Labels pin document revision, policy, calendar and immutable price vintage. The
latest stored evaluation at or before `evaluated_at` supplies the outcome; missing or
immature outcomes remain missing. The label must match the annotation content
revision exactly. No outcomes or grading results are sent to any annotation input.

A prospective annotation must have been stored **strictly before** its prospective
label's anchor, on a document not flagged backfill. Every live prospective label
supplies a prospective opportunity; late/missing/failed annotations abstain there.
Backfill documents never supply prospective opportunities.

The tracks use disjoint annotations; there is no pooled third stratum. For a live
cell, the retrospective track selects only matching successful annotations stored
**at or after the prospective label's anchor**, even if its historical label has a
different anchor. A live cell with only pre-anchor annotations is excluded from that
cohort's retrospective opportunities entirely, rather than counted as an abstention.
Live cells with no matching successful annotation remain retrospective abstentions;
late annotations abstain prospectively. Thus retrospective coverage is conditional
on these opportunities, and its denominator can differ by cohort. All backfill
annotations are retrospective regardless of creation time. Within each track the
earliest qualifying annotation is selected.

The retrospective window deterministically prefers the explicit `prospective=False`
label for each document revision/asset/calendar/horizon, before any date or split
filtering. If only a prospective label exists for a live document, it supplies the
retrospective window too, but never changes annotation timing eligibility. Live cells
without a pinned prospective anchor cannot be classified safely and are excluded
from retrospective opportunities; JSON `label_support.live_without_prospective_anchors`
and a Markdown notice disclose them. Label variants never create duplicate
opportunities or compete via SQL row order. For backfill, only an explicit historical
`prospective=False` label is usable; ingestion-anchored prospective labels cannot
substitute for historical windows. JSON
`label_support.backfill_without_retrospective_labels` and a Markdown notice identify
missing historical cells. Materialize these labels separately with the Q3c builder;
grading remains read-only and never synthesizes historical outcomes.

Within each cohort, track, asset, calendar and horizon, a story cluster contributes
only its earliest eligible anchor/document (document UUID breaks ties), even if
that original abstains or is purged and a later repost would qualify. Without a cluster ID, the
document ID is the story key. Distinct stories are then averaged equally to
(calendar, trade date, asset, seat). Multiple entities for the same target are averaged
within the document first. Direction × magnitude and sentiment require an exact linked
target; surprise is document-wide and applies to every selected asset. Confidence
does not weight predictions. Neutral zero is a prediction, not an abstention.

Coverage is predicted independent stories / all eligible independent stories **before
asset averaging**, separately for every seat, track, field and horizon. A successful
story sharing an asset/date with missing stories must not hide those abstentions.
Outcome missingness is reported separately and never changes annotation coverage.
All declared seats remain in the report, even when they have no annotations.

Only pinned equity-kind return inputs enter excess-return cross sections. Selection
provenance (`market_context`, registry match or consensus) never determines an asset's
role. Non-equities retain raw outcomes and enter only explicitly declared context
asset metrics; undeclared non-equities cannot inflate equity coverage or missingness.
Calculate Spearman rank IC for each calendar/date (average ranks for ties), with
MOEX and US benchmark excess returns kept separate. Each calendar/date needs at
least `min_cross_section` distinct assets with predictions and outcomes, and both
ranks must vary. The aggregate score
is the equal-weight mean of these daily ICs. Every JSON metric reports
`candidate_dates` (distinct admitted opportunity dates before pairing),
`dates_below_min_cross_section` (too few assets with both a prediction and outcome),
and `dates_degenerate` (enough paired assets, but constant predictions or outcomes).
For cross sections these drop counts are mutually exclusive and sum with `n_dates`
to `candidate_dates`; even dates with no paired rows count as below minimum. Markdown
shows all four counts alongside annotation coverage, which is unchanged by IC date
filtering. Context metrics also report candidate and used dates; their two IC drop
counts are zero because pooled correlation does not filter daily cross sections.
For each declared market-context asset,
report pooled Pearson correlation across date/asset aggregates against **raw**
reaction: Q3c deliberately marks context excess as `not_applicable`. Context assets
are never pooled across instruments or units (yield basis points and fractional
returns stay separate). JSON metrics and daily IC records carry `calendar`; Markdown
shows it in both tables. Each calendar has its own coverage, eligibility and folds.
Missing links produce missing direction/sentiment, rather than an invented
document-level directional signal. `min_dates` and `min_coverage`
control eligibility; empty/ineligible scores and unsupported intervals are null.

ESS and bootstrap blocks reuse `mi.scoring.leaderboard`. Overlapping h-session windows
are correlated; blocks contain consecutive overlapping windows and are cut at the
longest window length. Each metric uses only its own pinned calendar's session
ordinals so another exchange's holidays cannot alter dependence, ESS or bootstrap
blocks. All observations within a time block move together;
predictions and outcomes are always resampled as pairs. A known limitation is that
bootstrap block length equals h sessions, inherited from leaderboard's
`_Structure.clusters()`. With persistent predictions, standard errors may be up to
roughly 18% too small at h >= 3. Follow-up: add an optional, predeclared grading block
multiplier (for example 2h) and assess sensitivity, without changing leaderboard
behaviour. Daily IC inference resamples dates; context inference recomputes the
pooled correlation in each draw. Intervals
and tests need at least `min_bootstrap_blocks`, `min_dates`, 90% valid replicates,
and nonconstant bootstrap statistics. Constant/degenerate data do not claim certainty.

Bonferroni correction uses the **entire declared family**:
cohorts × two tracks × three fields × horizons × calendars × (cross section + context assets).
Empty/ineligible tests still count. Intervals use alpha / family size, and adjusted
p-values are min(1, p × family size). The two-sided bootstrap test uses centered
bootstrap deviations from the point score, with a plus-one finite-replicate
correction. The report labels the correction and retains raw p-values in JSON.
Bootstrap tail precision is limited by the declared replicate count; increase it in
advance for large families. Wilson intervals apply only to binary annotation
accuracy in the existing gold-set report, never these correlations.

## Acceptance checks

Run the grading suites with `MI_TEST_PG_DSN` pointing at an isolated database:

```sh
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache \
  uv run --python 3.12 pytest tests/grading tests/scoring/test_leaderboard.py
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache \
  uv run --python 3.12 ruff check src/mi/grading src/mi/scoring/leaderboard.py src/mi/cli.py tests/grading
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache \
  uv run --python 3.12 ruff format --check src/mi/grading src/mi/scoring/leaderboard.py src/mi/cli.py tests/grading
```

`test_story_reposts_collapse_before_date_asset_seat_mean` proves deduplication;
`test_purged_walk_forward_embargo_uses_sessions_and_seals_final_quarter` proves split
hygiene; `test_per_date_rank_ic_fields_horizons_and_context_pooled_raw_correlation`
proves metrics; `test_ess_block_bootstrap_and_multiple_comparison_control` proves
inference reuse and adjustment.
`test_live_tracks_classify_annotations_by_prospective_anchor` checks strict timing
against the prospective anchor even when historical anchors differ;
`test_pre_anchor_only_live_cells_are_excluded_from_retrospective_denominator_per_cohort`
checks denominators and abstentions. The IC date diagnostics regressions check
all-neutral predictions at full coverage, insufficient paired assets, constant
outcomes, and Markdown disclosure. DB and CLI tests check pinned identities, separate
tracks, as-of outcomes, queries excluding sealed/purged returns, read-only access,
Markdown/JSON parity and actual guarded output locations.

## Review follow-ups outside this fix

The final review's unrelated P2 items remain deferred: CLI output validation through
symlinked roots, directory output/error handling, and bootstrap replicate resolution
for large Bonferroni families. Declaring more calendars increases the family and can
require more predeclared replicates; this fix does not change bootstrap defaults.
Remaining acceptance gaps include native annotation-store ingestion, explicit
database-to-report non-null bootstrap intervals, and valid absolute CLI outputs
through symlinked roots. These remain follow-ups too.
The previously reported P2 same-asset multi-calendar aggregation collision is fixed
by including calendar identity in both story collapse and asset/date cell keys.
Q3c bilingual-materialization and multi-calendar regression coverage now lives in
`tests/grading/test_label_regressions_db.py` and
`tests/grading/test_calendar_regressions.py`.
