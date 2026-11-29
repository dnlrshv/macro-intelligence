# Dashboard and health runbook (Q4c)

Run the existing authenticated HTTP service with Python 3.12 and the serving extra:

```sh
uv run --python 3.12 --extra serve mi serve dashboard --port 8750
```

Keep the existing API token and private bind configuration. The service chooses a
Tailnet/private interface through the existing bind guard; do not expose it publicly.
Sign in with the private token. All data views require the existing HTTP-only,
same-site authentication cookie. The dashboard provides reads only.

## Views and authoritative inputs

| View | Input and meaning |
|---|---|
| Leaderboard | Existing materialized forecaster scoreboard, unchanged, including rank intervals and filters. |
| Model leaderboard: annotation quality | `MI_DATA_ROOT/eval/annotation-bakeoff.md`, produced by `mi eval bakeoff`. Shown verbatim as escaped text; categorical kappa, numeric correlation, and Wilson intervals for binary accuracy remain distinct. |
| Model leaderboard: predictive value | `MI_DATA_ROOT/grading/report.json`, produced by Q4b `mi grade report`. Prospective and retrospective metrics have separate tables. |
| Pipeline health | Existing `mi.health` stage counts and oldest unprocessed content age, source successes, runtime/deferred work, backfill counts and projected finish. |
| Source coverage | Existing `mi.collectors.coverage` readers over `source_coverage`; every registered source, including disabled and never-visited sources, RSS, Telegram, newsletters and disclosures. Last attempt/status, last success, last-visit seen/new yield, cumulative new documents and consecutive failures. Enabled-source summaries reuse the collector region/asset/type aggregations. |
| Session health | Saved, redacted `MI_DATA_ROOT/health/session-probes.json` from the existing daily probe command. Reports expiry warnings, failures and absent sources without reading session cookies. |
| Annotation progress | Parsed, nonempty, already-available documents at their current content revision, per configured seat and current template/schema. Uses the panel runner's immutable storage-seat identity. Successful document cells complete progress; failed/discarded attempts are separate and never complete a cell. Old prompts, schemas, seat configurations and content revisions do not count. Off and never-run seats remain visible. |
| Quota status | Q2c snapshot reader, panel configuration, kill switch and shared accounting; Q2c's seat-decision API supplies reservations, weekly cap usage, build-lane status, ask eligibility and block reasons. Gemini and Antigravity Claude/GPT buckets remain separate. |

The predictive page preserves every Q4b output field: cohorts and pinned identities,
protocol, sealed holdout boundary, purged walk-forward split ledger and embargo,
coverage/abstentions and missing outcomes, calendar/asset units, candidate/dropped
dates, eligibility, ESS, simultaneous bootstrap intervals, adjusted p-values and
the declared multiple-comparison family. Full protocol and label-support diagnostics
appear below the metric tables. Null scores/intervals remain null. Retrospective
scores retain the model-memorisation caveat. These are reported results; no action
or routing change follows from viewing them.

## Refreshing inputs

These are explicit operator jobs, independent of page requests. Use the existing
predeclared grading plan and frozen-gold annotation eval workflow; see
[grading.md](grading.md) and [evaluation.md](evaluation.md). Grading reads stored data;
the bake-off deliberately calls configured models and belongs in an approved quota
window. Do not schedule it from the dashboard.

```sh
uv run --python 3.12 mi grade report --plan "$MI_DATA_ROOT/etc/grading.json" \
  --format json --output grading/report.json
uv run --python 3.12 mi eval bakeoff "$MI_DATA_ROOT/eval/annotation-gold-frozen.yaml" \
  src/mi/llm/routing.yaml --out "$MI_DATA_ROOT/eval/annotation-bakeoff.md"
uv run --python 3.12 mi collect probe-sessions
```

`probe-sessions` now atomically publishes its existing redacted report with private
permissions before sending alerts or exiting for a failed probe. Its normal daily
schedule and alert policy stay in force. A snapshot publication failure still sends
the existing alerts and returns a nonzero exit status. A run selecting only some sources replaces
the snapshot with that subset; other sources explicitly show `not_probed`.
The dashboard labels a probe older than 24 hours, or dated in the future, stale.
It never presents an absent or malformed snapshot as healthy. Renew expiring/failed
logins with the existing guided login on host1, then rerun the probe independently.

Set `MI_QUOTA_STATUS_PATH` to the existing read-only quota snapshot (or its synced
copy). Q2c treats missing, invalid, future or older-than-30-minute snapshots as no
available quota; the dashboard displays that decision and its timestamp. Reservations,
seat modes, caps and build-lane probes come from `etc/annotation_panel.yaml`. Viewing
status neither locks nor writes accounting, approves ask seats, nor runs annotation.
Malformed panel/accounting state displays unavailable. Approval remains in the
existing `mi annotate suggest` / CLI workflow.

Missing or invalid grading/quality artifacts show unavailable independently, so one
missing score does not hide the other. Publish the missing artifact explicitly.
Artifact paths are fixed, beneath the guarded data root, and use the existing
no-symlink regular-file reader. Requests cannot choose a file path. An unavailable
data volume still refuses access. No page creates directories, recomputes grades,
fetches prices, probes a site, calls a provider, or sends alerts. Database readers
start read-only transactions. No schema change or migration is needed.

## Local verification on host2

Use an isolated local PostgreSQL/pgvector database on port 55433 and background
priority. Test scratch stays beneath the worktree's approved `.ci-data` directory;
production volume guards remain enabled outside tests. No external network is used.

```sh
export UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache
export MI_ALLOW_ANY_DATA_ROOT=1 MI_DATA_ROOT="$PWD/.ci-data"
dashboard_test_db="mi_q4c_$(date +%Y%m%d%H%M%S)_$$"
createdb -h localhost -p 55433 "$dashboard_test_db"
export MI_TEST_PG_DSN="postgresql+psycopg://$USER@localhost:55433/$dashboard_test_db"
trap 'dropdb -h localhost -p 55433 "$dashboard_test_db"' EXIT
nice -n 15 uv run --python 3.12 --extra serve pytest \
  tests/dashboard tests/health tests/collectors/test_probe.py \
  tests/collectors/test_probe_snapshot.py tests/night_window/test_health_override.py \
  --basetemp=.ci-data/test-tmp/dashboard
nice -n 15 uv run --python 3.12 ruff check src/mi/dashboard \
  src/mi/collectors/cli.py tests/dashboard tests/collectors/test_probe_snapshot.py
nice -n 15 uv run --python 3.12 ruff format --check src/mi/dashboard \
  src/mi/collectors/cli.py tests/dashboard tests/collectors/test_probe_snapshot.py
```

Focused acceptance coverage is in `test_reports.py` (authoritative reports,
missingness, session freshness, auth and guards), `test_quota_status.py` (Q2c policy
parity and shared accounting), `test_integration.py` (actual coverage/annotation
cells, read-only transactions and unchanged scoreboard), and
`test_probe_snapshot.py` (producer persistence and symlink refusal).
