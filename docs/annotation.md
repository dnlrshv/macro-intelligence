# Annotation Panel Runner and Quota Policy (Q2a–Q2d)

This runbook documents the quota-aware control plane for the multi-model news annotation panel (`Q2c-quota`, implementing Layer 2 and the quota/policy layer of `docs/05-news-dataset-and-grading.md`).

For Python callers, `mi.annotation.SeatConfig` remains the Q2a storage and provenance
contract (`mi.annotation.store.SeatConfig`). Use `mi.annotation.PanelSeatConfig`
for quota and run-mode policy (`mi.annotation.panel.SeatConfig`), including
`PanelConfig.seats` and `evaluate_seat_decision`. The two types have different
fields and are not interchangeable.

---

## 1. Environment Variables & Guarded Paths

| Variable / Path | Default | Purpose |
| --- | --- | --- |
| `MI_DATA_ROOT` | `/Volumes/mi-archive/market-intelligence` | Guarded ARCHIVE data root (`mi.core.guard.check_data_root`). |
| `MI_QUOTA_STATUS_PATH` | *(unset)* | Read-only path to the `trading-bot` `quota_status.json` snapshot. |
| `<MI_DATA_ROOT>/etc/annotation_panel.yaml` | Initialized on first `annotate run` (Claude auto; Gemini/Codex/Qwen ask; others off) | Hot-reloaded per-seat modes, caps, reserves, bucket reservations, and build-lane probes. |
| `<MI_DATA_ROOT>/etc/ANNOTATION_KILL_SWITCH` | *(absent)* | Global kill-switch file (also checks `MI_ANNOTATION_KILL_SWITCH`, `etc/annotation.kill`, `ANNOTATION_KILL_SWITCH`, `STOP_ANNOTATION`). |
| `<MI_DATA_ROOT>/cache/annotation/quota.json` / `quota.lock` | *(created on use)* | Private process-shared annotation accounting and its filesystem lock. |
| `MI_BUILD_LANE_LOCKS` | *(unset)* | Additional lock paths/globs: `os.pathsep`, comma or semicolon lists; optional `provider=path` selectors. JSON lists/maps preserve literal delimiters. |
| `MI_BUILD_LANE_PROCESS_PATTERNS` | *(unset)* | A single regex, optional `provider=regex`, or a JSON list/map of regexes. Use JSON for multiple regexes or literal top-level delimiters. |

---

## 2. Trading-Bot Quota Snapshot (`MI_QUOTA_STATUS_PATH`)

`src/mi/llm/quota.py` reads the `trading-bot` quota snapshot strictly **read-only** (`O_RDONLY | O_NONBLOCK` on regular files only) with **no network access**.

- **Schema (`QUOTA_STATUS_SCHEMA`)**: Validated via `mi.llm.validate.check_schema` (Draft 2020-12 JSON Schema). Each provider entry (`google`, `codex`, `baba`, `claude`, etc.) requires `confidence` (`live | cached | estimated | stale | unknown`), `as_of` (ISO-8601 timestamp), `pct_used` (`0..100` or `null`), `resets_at` (ISO-8601 timestamp or `null`), and optional `buckets` (`group`, `window`, `pct_used`, `resets_at`).
- **Separate Antigravity Weekly Buckets**: Google / Antigravity (`agy`) reports two independent weekly pools inside `google.buckets`:
  - `Gemini Models` (`window: "weekly"` and `"5h"`) — backs `gemini-3.8-flash`, `gemini-4-argon`, `gemini-4-carbon`.
  - `Claude and GPT models` (`window: "weekly"` and `"5h"`) — backs `claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-oss-120b`.
- **Fail-Closed Freshness**:
  - Missing `MI_QUOTA_STATUS_PATH`, missing file, malformed JSON, schema violations, `confidence` in `{stale, unknown}`, or `as_of` older than **30 minutes** (`max_snapshot_age_minutes`, default `30.0`) all fail closed (`available = False`).
  - If a `5h` burst bucket exists for the pool and is at `100%` used, the pool also fails closed (`burst_window_exhausted`).

---

## 3. Bucket Reservations (`builds`, `briefs`, `qa`)

Before any annotation seat can use a quota pool, configurable shares of that pool are reserved for higher-priority workloads:

```text
bucket_reserved_pct  = builds_pct + briefs_pct + qa_pct
total_reserved_pct   = min(100, bucket_reserved_pct + seat.reserve_pct)
unused_pct           = 100 - pct_used
available_pct        = max(0, unused_pct - total_reserved_pct)
```

Default bucket reservations (`DEFAULT_BUCKET_RESERVATIONS`):
- `Gemini Models` / `codex` / `claude`: `builds_pct: 20`, `briefs_pct: 5`, `qa_pct: 5` (`30%` reserved).
- `baba` (`qwen`): `builds_pct: 10`, `briefs_pct: 5`, `qa_pct: 5` (`20%` reserved).
- `Claude and GPT models` (`agy_claude_gpt`): `builds_pct: 0`, `briefs_pct: 0`, `qa_pct: 0` (dedicated to annotation by default; configurable in `etc/annotation_panel.yaml`).

### Cumulative and shared-bucket accounting

`AnnotationQuotaGate` uses a private JSON ledger at
`<MI_DATA_ROOT>/cache/annotation/quota.json` and a separate `quota.lock`. It reuses
`mi.llm.sandbox` private-file helpers (guarded directories, no symlink following,
atomic replacement) and the existing Telegram state's `flock` reservation pattern.
No database table or Alembic migration is required. The upstream snapshot remains
strictly read-only.

For programmatic gates, an explicit `quota_status_path` takes precedence over
`settings.quota_status_path`; otherwise the reader uses `MI_QUOTA_STATUS_PATH`.

For a seat with cap `C`, a batch of `D` documents consumes the estimated pool share
`D / C`. Charges from **all seats in the same pool** reduce the snapshot's spare
share. Different caps therefore convert to comparable fractions; cap changes do
not revalue existing charges. Fraction arithmetic avoids cumulative rounding drift:

```text
remaining_pct  = max(0, snapshot.available_pct - 100 * sum(charged_pool_shares))
suggested_docs = min(remaining_weekly_cap, floor(C * remaining_pct / 100))
```

The same cumulative share reduces `unused_pct` and `bucket_available_pct`, so ask
thresholds and rendered remaining quota reflect work charged since the snapshot.

The previous rounding-up/minimum-one behavior could cross a reserved boundary.
When less than one whole document fits, the gate now blocks. Calls with `documents`
set to `None` or `[]` consume one document unit, matching their authorization.

Checks and suggestions are advisory. `QuotaGatedLLM` atomically rechecks the seat,
route, snapshot, weekly usage and pool allowance under the ledger lock, then saves
an in-flight charge **before** calling the provider. It releases the lock during
execution so other processes can check and reserve the remaining allowance.
Successful calls finalize their original charge even if configuration or the
snapshot changes during execution. Provider construction and local configuration
checks happen before reservation. Once completion starts, every exception retains
the pending charge: timeouts, provider errors and even later configuration errors
cannot prove that no request was accepted. These uncertain attempts, like worker
termination, remain charged until the pool resets, including across snapshot refreshes.

Snapshot charges are keyed by canonical pool, provider `as_of`, and reset window.
A later snapshot supersedes completed charges only when its `as_of` is strictly
later than their completion. Pending calls remain charged across refreshes, and
replaying an older snapshot cannot replenish its allowance. Weekly document usage
is keyed by seat, pool and reset; refreshing `as_of` does not reset it. A new reset
window starts fresh usage. Imported `weekly_used` baselines are persisted once per
window without charging the current snapshot twice; `weekly_used_docs` cannot lower
persisted usage. Accounting uses the same provider aliases and bucket fallback rules
as quota evaluation. Baseline imports wait for a valid snapshot, usable confidence,
fresh `as_of` within the panel's age limit (at most 30 minutes), and a target reset
strictly after the evaluation time. Unknown or removed seats retain their pending
baseline until configured. A missing Claude/GPT bucket never borrows Gemini's reset.
`record_completed_docs` raises `AnnotationQuotaBlocked` for an unusable window,
before writing any charge; exhausted quota still permits recording completed work
in a live window. Advisory `check_batch` / `suggest` calls with explicit `now` use
that timestamp for both evaluation and accounting, including baseline persistence
and expiration. Expired windows are removed on the next ledger save, with in-memory
state updated to match the saved charges.
Corrupt or unreadable state blocks execution (`quota_accounting_error`);
it is never silently reinitialized.

This enforces cooperating MI processes that share the **same data root and working
POSIX filesystem locks**, including process restarts. It does not coordinate separate
data roots or filesystems without reliable locks, and atomic replacement does not
promise recovery from hardware/power failure. The document-to-pool conversion is an
estimate based on `weekly_cap`, not provider token metering; upstream freshness and
build-lane probes still govern consumption by other workloads between snapshots.

---

## 4. Build-Lane Activity Lock & Process Probes

Before every annotation batch (`AnnotationQuotaGate.check_batch` / `QuotaGatedLLM.preflight`), `probe_build_lane` checks whether a build lane is currently using the target provider:

1. **Lock files / directories / globs**: Checks provider-specific and wildcard (`*`) lock paths in `build_lanes.lock_paths` and `MI_BUILD_LANE_LOCKS`.
2. **Process table probes**: Runs `ps -Ao pid=,command=` against provider regexes. Defaults anchor at the executable (including shell/Node launches) and inspect the full command so model options after multiline prompts remain visible. They recognize agy models with either `--model value` or `--model=value`, Qwen model seat names, and Codex's Baba provider override. Custom regexes retain first-line scope to avoid cross-matching multiline prompt bodies. Any probe error fails closed (`active = True`).

If a build lane is active on the seat's provider, annotation against that provider is blocked (`reason = "build_lane_active"`).

Environment probe examples (shell single quotes preserve regex backslashes):

```bash
export MI_BUILD_LANE_LOCKS='/path/agy.lock:/path/codex.lock'
export MI_BUILD_LANE_PROCESS_PATTERNS='agy=seat\.sh\s{1,3}gemini-'
# JSON maps scope probes to providers; JSON lists apply every entry globally.
export MI_BUILD_LANE_PROCESS_PATTERNS='{"agy":["seat\\.sh\\s{1,3}gemini-","--model=gemini-"],"codex":["codex exec"]}'
```

Lock lists accept `os.pathsep` (`:` on macOS/Linux), commas and semicolons. Process
regexes retain commas inside quantifiers/classes/groups and `=` inside command
options. Multiple process regexes must use JSON; ambiguous top-level `:`, `,` or
`;` delimiters, unknown selectors, empty values, malformed JSON and invalid regexes
fail closed with `build_lane_reason="probe_config_error"`. Use a JSON list for
literal regexes resembling `provider=value`, and JSON for paths containing list
delimiters. Environment locks supplement panel locks. With `use_default_process_patterns`
omitted, applicable custom process regexes replace defaults for that lane; explicit
`true` supplements custom regexes with defaults, and `false` disables defaults.
A provider without any applicable detector
fails closed with `missing_build_lane_detection`; off seats still report `seat_mode_off`.

---

## 5. Panel Configuration (`<MI_DATA_ROOT>/etc/annotation_panel.yaml`)

`PanelConfigLoader` hot-reloads `<MI_DATA_ROOT>/etc/annotation_panel.yaml` on every tick by SHA-256 content hash. The first `mi annotate run` creates that file from `recommended_starting_panel_config`: agy Opus/Sonnet auto, Gemini/Codex/Qwen ask, all others off (including gpt-oss). The initialized batch size is 15. Existing configuration is preserved, including an all-off configuration. Read-only `suggest` and the loader alone remain all-off when no file exists. Seats omitted from an existing file remain off.

### Seat Modes
- `off` *(default)*: Seat never runs and is never suggested.
- `manual`: Runs only when explicitly invoked (`trigger="manual"`).
- `ask`: Never runs unprompted on schedule; surfaced by `mi annotate suggest` when `unused_pct >= ask_min_unused_pct` **and** `0 < hours_until_reset <= ask_reset_within_hours` **and** `available_pct > 0`.
- `auto`: Runs automatically on schedule when quota, reservations, weekly cap, build-lane probes, and kill switch all allow (`gpt-oss-*` seats are forbidden from `mode: auto`, and so is a paid API annotation seat with `triage: off`, Q11a).

### Example `<MI_DATA_ROOT>/etc/annotation_panel.yaml`

```yaml
max_snapshot_age_minutes: 30
kill_switch_file: etc/ANNOTATION_KILL_SWITCH

reservations:
  Gemini Models:
    builds_pct: 20
    briefs_pct: 5
    qa_pct: 5
  Claude and GPT models:
    builds_pct: 0
    briefs_pct: 0
    qa_pct: 0
  codex:
    builds_pct: 20
    briefs_pct: 5
    qa_pct: 5
  baba:
    builds_pct: 10
    briefs_pct: 5
    qa_pct: 5

build_lanes:
  lock_paths:
    agy:
      - /Users/me/mi-buildup/control/locks/agy-*.lock
    codex:
      - /Users/me/mi-buildup/control/locks/codex-*.lock

seats:
  claude-opus-5-5:
    provider: agy
    model: claude-opus-5-5
    bucket: Claude and GPT models
    mode: auto
    effort: high
    weekly_cap: 500
    reserve_pct: 0
  claude-sonnet-5-5:
    provider: agy
    model: claude-sonnet-5-5
    bucket: Claude and GPT models
    mode: auto
    effort: high
    weekly_cap: 500
    reserve_pct: 0
  gemini-3.8-flash:
    provider: agy
    model: gemini-3.8-flash
    bucket: Gemini Models
    mode: ask
    effort: high
    weekly_cap: 500
    reserve_pct: 10
    ask_min_unused_pct: 25
    ask_reset_within_hours: 48
  gpt-6-luna:
    provider: codex
    model: gpt-6-luna
    mode: ask
    effort: high
    weekly_cap: 500
    reserve_pct: 10
    ask_min_unused_pct: 25
    ask_reset_within_hours: 48
  qwen3.8-max:
    provider: baba
    model: qwen3.8-max
    mode: ask
    effort: high
    weekly_cap: 500
    reserve_pct: 10
    ask_min_unused_pct: 25
    ask_reset_within_hours: 48
  gpt-oss-120b:
    provider: agy
    model: gpt-oss-120b
    bucket: Claude and GPT models
    mode: off
```

---

## 6. Global Kill Switch

Creating `<MI_DATA_ROOT>/etc/ANNOTATION_KILL_SWITCH` (or calling `engage_kill_switch("reason")`) immediately stops all annotation batches across every seat (`auto`, `ask`, and `manual`) and suppresses all suggestions in `mi annotate suggest` on the very next batch or tick. Remove the file (or call `clear_kill_switch()`) to resume normal operation.

---

## 7. CLI: `mi annotate suggest`

```bash
# Human-readable spare-quota prompts (no Telegram buttons in Q2c)
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache uv run mi annotate suggest

# Structured JSON report across all seats or a single seat
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache uv run mi annotate suggest --json
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache uv run mi annotate suggest --seat gemini-3.8-flash --quota-status /path/to/quota_status.json
```


## 8. Runner: `mi annotate run`

```bash
# All auto seats, in descending priority; runs until no full batch or policy stops a seat.
uv run --python 3.12 mi annotate run
# Explicit owner authorization of one manual/ask/auto seat, at most 30 attempted documents.
uv run --python 3.12 mi annotate run --seat claude-sonnet-5-5 --limit 30
# Ask-mode suggestions remain read-only; use --seat above to approve one in v1.
uv run --python 3.12 mi annotate suggest
```

`--limit` counts attempted documents **per seat**, with a minimum of five. There is no
implicit total-run cap. Every auto seat runs independently; one failed/exhausted seat does
not suppress the others. Off seats never run, even with `--seat`. Higher numeric priority
runs first, with seat name breaking ties. `active_window` accepts `HH:MM-HH:MM` in UTC,
start inclusive and end exclusive, including windows crossing midnight; equal endpoints
mean the whole day. Invalid windows fail closed.

Work selection is deterministic: non-backfill ingestion by `available_at` descending,
then gold members among historical imports, then remaining backfill by `available_at`
descending (document ID breaks ties). An optional guarded `etc/annotation_gold.yaml` uses
the existing portable `mi.eval.schema.EvalSet` format with MI document UUIDs. Only membership
is used for selection; its text and labels never enter model inputs. A missing gold file
means no gold priority; malformed sets fail before any provider call. Empty document
bodies are skipped. Annotation uses Q2a's sanitized document conversion and normal provider
prompt rendering, untrusted-data delimiters, JSON/schema validation and exact evidence checks.

The runner reuses `Router.panel`, `complete_batched` and Q2c `QuotaGatedLLM`. Every annotation
call sends 5–15 **missing** documents. The packer balances batches where possible (16 becomes
8 + 8); a final tail below five waits for a later run, without padding with completed cells,
except a tail owing cross-family coverage and a triage seat's tail (Q11a, section 10).
`batch_size` settings below five therefore block ordinary annotation work. Scheduled defaults
target 15 documents per call. Version discovery runs locally in the existing guarded CLI sandbox;
agy also receives its native temporary configuration flags. Auth/quota preflight runs before
each annotation batch, with `(backend, quota pool)` isolation for Gemini versus agy Claude/GPT.
Agy effort `low`, `medium`, `high`, `max` resolves to the matching model-ID suffix; Codex
receives `model_reasoning_effort`. gpt-oss adapter execution remains deferred.

Q2a owns all identity and storage: only successful cells for the same document content
version, seat revision, prompt template and schema version are skipped. New seat/config,
content, template or schema revisions backfill missing cells. Each stored annotation retains
the template hash, input signature, immutable seat/config revision, effort, requested model,
resolved effort-specific model, CLI version and extraction-run provenance. Evidence failures
are append-only discarded attempts, and provider failures are separate failed attempts.
A document is attempted at most once per invocation; later runs can retry failed cells.
No schema changes or new quota counter tables are introduced.

Before each batch Q2c rechecks fresh snapshots, reserves, weekly document cap, active build
lanes, active window, modes and kill switch; its atomic reservation rechecks immediately
before completion. A changed seat config stops that seat so subsequent batches cannot use
stale identity/policy. Provider JSON/schema repairs retain the existing validation policy
and share the batch's Q2c reservation; each raw attempt and the final attempt count are
preserved. A terminal provider failure retains Q2c's uncertain reservation and the runner
does not start that batch again in the same invocation. Q2c's existing weekly cap is in **document units**, not measured provider tokens or physical CLI invocations;
preflight is a separate tiny provider call, authorized by the Q2c preflight check. This is the
same conservative pool-share estimate described above, not a new accounting system.

`cache/annotation/runner.lock` serializes invocations sharing one guarded data root. An
overlapping invocation reports `runner_active` and exits 1. Each successful/discarded batch
commits before checking the next batch. No transaction/lock claims to coordinate unrelated
data roots. The CLI prints per-seat status/reason and completed, failed and batch counts;
exit 0 means ok/idle, exit 1 includes blocked/failed/partial, and exit 2 means invalid input
or configuration. Provider calls are logged in guarded `llm_calls/` (since Q9b; see
`docs/llm-call-log.md`); Q2a stores raw outputs and
failed attempts in `extraction_runs`/`annotations`. Quota state remains under guarded
`cache/annotation`. No trading-bot file is modified.

## 9. Nightly user LaunchAgent

`mi ops render --config ops/config/<host>.toml --out <guarded-directory>` now renders
`com.mi.annotation-panel.plist` through the shared ops calendar and `mi-service` volume/cache
guards. It is an Aqua user LaunchAgent, Nice 15, with a daily `StartCalendarInterval` at the
host window start (default 00:30 Europe/Zurich). Rendering installs nothing. Configure the
macOS host timezone to match `[window].timezone`; custom policy is exported by the renderer.
The old standalone weekly template has been replaced by this shared renderer.

Before a deployment, provision the existing quota snapshot and provider logins under the
normal guarded paths. Quota snapshots, seat modes, weekly caps, reserves, kill switch and
build-lane checks still apply independently of the host window. Do not set
`MI_ALLOW_ANY_DATA_ROOT` in production. Install/load the reviewed rendered plist only during
the owner-authorized cutover described in [ops.md](ops.md).

The runner stops selecting new batches at window end. A batch already running has at most
`[window].grace_seconds` (default 600) beyond that end. The process deadline interrupts blocked
provider calls and the existing LLM sandbox kills their process groups. An independent owner
is armed before provider execution, so cancellation during startup or forced worker death
also stops the provider group within the original deadline. Finished batches remain
committed; an interrupted transaction rolls back. Its uncertain quota reservation stays charged.
A paid API request interrupted before it is handed to the HTTP client (e.g. while it waits for
the dispatch lock) was never sent: it is released at $0. One interrupted after that is charged
its reservation.
The next daily tick selects only missing successful annotation cells, preserving revision,
prompt and schema identities. A `deferred` report distinguishes a host-window checkpoint from
a provider/quota failure. Seat `active_window` remains an additional UTC restriction.

For a one-off owner run outside the host window, use:

```sh
mi ops run-now annotate.run --seat claude-opus-5-5 --limit 15
```

This overrides host timing only. Quota and filesystem guards still apply. Runtime caches,
raw logs and temporary workspaces stay under `MI_DATA_ROOT`; no trading-bot files are modified.
Inspect `mi health` for deferred annotation documents and the next host window, and the guarded
raw logs/annotation records for completed work. See [the host window runbook](ops.md#host-work-window)
for DST behavior, queue checkpointing, other job names and manual overrides.


## 9. Paid API seats (Q9b)

Seats in `etc/annotation_panel.yaml` accept these keys besides the CLI-seat keys:

| Key | Values | Default |
|---|---|---|
| `cli_mode` | `cli` (subscription CLI) or `api` (paid HTTP API) | `cli` |
| `delivery` | `sync`, or `batch` (provider Batch APIs, about 50% cheaper; `api` seats of `openai` or `anthropic` only; [docs/llm-batches.md](llm-batches.md)) | `sync` (the packaged bulk seat: `batch`) |
| `sources` | `all`, `tier1`, or a list of source slugs | `all` |
| `weekly_usd_cap` | USD per ISO week for this seat (`api` seats only) | `25.0` for `api` seats |
| `max_output_tokens` | output-token ceiling per call (also the reservation estimate) | `16000` |
| `account` | budget account of an `openai_compat` seat; a first-party provider's seat may only name its own | the provider's account |
| `base_url`, `key_file` | `openai_compat` endpoint (required) and key file under `secrets/`; a first-party provider keeps its priced endpoint and its own key file | the provider's |

```yaml
seats:
  tier1-gpt-6.2-sol:
    mode: manual            # every API seat ships off
    weekly_cap: 200         # documents per ISO week, counted from annotation attempts and paid calls
    weekly_usd_cap: 10
    sources: tier1
```

Before every batch the gate checks, for an API seat: kill switch, mode/trigger, active window,
the cost ledger (`MI_PG_DSN`), the weekly doc cap, a billing block on the account, the
account's monthly budget (`budget_disabled` when 0), a price for the model (`no_price`), the
monthly budget headroom (`budget_exhausted`) and the seat's weekly USD cap
(`weekly_usd_cap_exhausted`). The quota snapshot and build-lane probes do not apply. The
provider then reserves the exact estimate in `llm_cost_ledger` before any network I/O; a
refusal before anything of the group could be billed stops the seat as `blocked` with reason
`budget: ...` and writes no document attempts. Billing/insufficient-quota errors (HTTP 402, or
a billing code, type or message in the JSON error body, whatever its Unicode encoding) block the
account for the month (`billing: ...`); lift it with `mi annotate budget --unblock`. A block
that could not be written (the database failed) is kept in the call log and written by the next
paid call on the account, whatever its seat, model or route (the bake-off and extraction too),
before that call reserves: it is refused (`budget: ...`), and so is any call on the account
whose dispatch would come after the stop was archived. API seats are not probed with a paid
preflight call: the key file and ledger are checked locally.

A first-party provider (`openai`, `anthropic`, `deepseek`) is one billing identity: all of its
seats and routes bill to its own account with its own key file
(`secrets/<provider>-api-key`), whatever their model, so its monthly budget and a billing stop
cover the entire provider (owner decision 2026-11-22). Configuration that would split it is
refused when the panel (or a routing file) is loaded (`mi annotate run` exits 2): another
`account` label for the provider, another `base_url` (its prices hold at its priced endpoint
only), another `key_file` (one provider-owned key file per provider: a key file of another name
has no owner, so a route loaded from another configuration, such as a bake-off routing file,
could share it; e.g. an `anthropic` seat with `openai-api-key` or `anthropic-team-key`; checked
again before the key is read), and shared-key aliases, i.e. an `openai_compat` seat with a
first-party provider's account, key file or endpoint, or two seats sharing a key file under
different accounts. The refusal of an endpoint never prints the configured URL. The generic
`openai_compat` seat names its own `account`, `base_url` and `key_file`.

A paid API seat of `openai` or `anthropic` may use provider Batch APIs (`delivery: batch`,
Q9d; [docs/llm-batches.md](llm-batches.md)): each run polls and ingests the seat's open jobs
(light work), then submits the seat's missing cells as one batch job instead of calling
synchronously. Batch requests are reserved in the same ledger before submission (at batch
prices), so they count against the same monthly budget, billing stop, weekly USD cap and
weekly document cap as sync calls. `delivery: batch` on any other seat (a CLI seat, a
`deepseek` or `openai_compat` seat, a Q11a triage seat) fails configuration validation
(`mi annotate run` exits 2). A batch seat follows Q11a as a sync seat does: the same paid
teacher selection rule (no zero-information document; with `triage: required`, positive
decisions and the audit sample; pair completions first, an overlap seat's extra candidates, an
owed coverage tail sent below five, down to the last document the weekly cap allows), prompt v5
validated per document and per entity at ingest, and the same `data.selection` snapshot
(recorded with the job at submission, stored with each ingested attempt). A request carries
exactly the input its documents were selected on: a document edited between selection and
submission is left out. A never-sent job whose inputs have since changed, become withheld
by the premium body policy or gone on full-text hold is released. Its send
decision applies the rule to the same rows it checks those inputs on, and validates the job's
seat identity (cell identity, account, provider options) against the configuration it reads,
so an edit landing while the run polls never sends old lines or old settings; a run whose seat
or selection policy was edited meanwhile submits nothing new (`seat_config_changed`,
`selection_policy_changed`; see Selection below). Ingest holds documents that need a repair.
The next eligible run submits one linked batch repair of the same seat under the seat's policy.
A repair the seat's caps or budget refuse waits first in line for a later run, for at most
14 days. A repair job interrupted before submission follows the same wait, with its reservation
released at expiry. When a repair fails or becomes unavailable, the original reply proceeds
through validation with the applicable fallback and recorded reason.
Every path that calls a provider directly stays synchronous (`mi.llm.delivery`): routing
files, routes and providers built in code, and call contexts refuse `delivery: batch`, and
`mi eval bakeoff` refuses a batch route before any route reserves or sends anything (exit 2).

Seat names are canonical: surrounding whitespace is not part of a name (`"x "` is seat `x`, as
its stored seat revision spells it), and two configured names that differ only in it are
refused.

Every call (API and CLI) runs inside `mi.llm.context.call_context` with the seat, a per-run
`run_id` and the exact document versions/hashes, so `llm_calls` indexes every call and the
ledger attributes every dollar. Each reservation also records, before dispatch, the call's
logical request id and the references of the documents it is for.

The weekly doc cap (`weekly_cap`, ISO weeks from Monday 00:00 UTC) counts paid documents by
the ledger. Every document of a paid request the provider may have billed (its reservation was
not released) counts once, however many repair attempts it took, in every ISO week of the
request's ledger span: from its reservation's week to the week its settlement was observed in,
and in every week while a reservation is still open, like its USD. Storing or replaying the
results later does not move them: a call settled last week and replayed this week stays in last
week, while a call open across Monday 00:00 UTC, or settled this week, counts this week too.
Results lost to a crash or a truncated call-log append, paid calls not replayed yet and a
billed reply whose repair the USD guard refused (stored as failed attempts; the seat stops
`blocked`, `budget: ...`) all count, so their documents are not paid for again within the cap.
Other stored attempts (ok or failed) count in the week they were stored: a document too large
to send, or a group whose calls were all released.

Before selecting documents, the runner replays paid sync calls whose results were never stored
(`sync:<call id>:recovered=N` in the run output). The call log references documents instead of
copying them (`docs/llm-call-log.md`); it recovers each document of a call whose current
version and text hash are the referenced ones and whose current rendering hashes to the
referenced block hash, so a deleted or revised batchmate never costs the others their paid
result (`documents_deleted=N`, `documents_changed=N`); a revised document is annotated afresh.
Replay applies the current premium body policy. With `premium_bodies = "withhold"`, a body
marked as read through a premium session is left out (`premium_withheld=N`) and its
batchmates' results are stored.
A paid call whose reply was never archived
(`sync:<call id>:unresolved`) holds its documents, at the version it sent, until stale
reconciliation settles its reservation at the estimate (each run after 24 hours, or
`mi annotate budget --reconcile-stale-hours N`); the documents are then eligible again, and a
new paid call for them counts again. A call that crosses a month or ISO week boundary counts
in both periods' budgets and caps.

Replay has no age limit for an archived reply (Q11a Round 2): every logged call from the last
`RECOVERY_DAYS` (8) days is examined, and every older one that still has a *pending* document
(one at the version and text the call sent, compared null-safely so a document stored without
a text hash still matches its reference, Round 3; with no stored result of the call, not done
for the seat, and eligible under the premium body policy), so a seat paused for weeks never buys an archived reply again;
once its documents are done, an old call is not read again. An archived reply whose call index
row was never written (a failed insert after the append) is indexed whatever its age once stale
reconciliation has settled its reservation from the archive. A logged call whose archive cannot
be read is held or given up by cause (Round 3). After a read error (`archive_error:<type>`: a
transient I/O error, an archive being restored) the reply most likely still exists, so its
pending documents are held whatever the call's age and never given up automatically; once the
call is older than `RECOVERY_DAYS` the run output says so
(`archive_error:<type>:held_past_recovery_days`), and an owner release command for such holds
is a follow-up. With no archived body (`body_missing`) the reply is gone: the documents are
held while the call is within `RECOVERY_DAYS` and given up after that (`body_missing:given_up`:
they become eligible and may be bought again, the only way to obtain the data). A paid request whose
replies were all rejected (`INVALID`: the repairs ran out, or the worker died before the next
one) is stored as the live path stores a failed group (`sync:<last call id>:recovered_failed=N`):
failed attempts keeping the last reply's per-document items as raw output, with the request's
call ids and its archived selection; like a live failure, its documents are not sent again in
the same run and are retried by the next one. An `OK` reply that does not split by document id
(a duplicated id passes the JSON schema; Round 3) is stored the same way
(`sync:<call id>:recovered_failed=N:BatchSplitError`): failed attempts or decisions with the
call id, the archived reply as the run's `raw_json` and no per-document raw output (a duplicated
id means the model misattributed a result, so nothing of that reply is kept as a teacher
example); its documents are retried by the next run.

Tier 1 (`sources: tier1`) is `sources.tier = 1`, or `sources.my_pick`, or a slug in
`etc/tier1_sources.yaml` (the packaged `mi/annotation/tier1_sources.yaml` until the owner
copies it; the copy replaces the packaged list entirely).

API keys live in `<MI_DATA_ROOT>/secrets/<provider>-api-key` (0600, no symlinks). Prices:
`etc/llm_pricing.yaml`; monthly budgets: `etc/llm_budgets.yaml` (OpenAI 200 USD, others 0 =
disabled by default).

```bash
mi annotate budget              # spend vs budget per account and seat, this UTC month
mi annotate budget --json --month 2026-11
mi annotate budget --unblock openai --reason "credits topped up"
mi annotate suggest             # ask-mode API seats show USD headroom
mi health                       # includes an "LLM spend" section (JSON: llm_spend)
```

`mi eval bakeoff` accepts API routes too: each route's calls run as seat `bakeoff:<route>`
under the bake-off's run id, the outputs record `usage`, `usd` and `price_version`, and the
report has a cost column. CLI routes show the token counts their CLI prints, and `-` for a kind
it does not report (docs/llm-call-log.md). API routes need `MI_PG_DSN` (the ledger); without it
the bake-off exits with an error before any paid call.


## 10. Annotation quality before paid seats go auto (Q11a)

The 2026-11-24 host1 trial (35 paid annotations: `tier1-claude-sonnet-5-5` ×10,
`tier1-gpt-6.2-sol` ×10 on the same documents, `bulk-gpt-6.1-terra` ×15; reviews in
`control/runs/annot-trial-review/`) found 8 of 25 documents not worth annotating (two BCS
privacy/consent pages sent to both tier-1 seats, six 55–75 character 1prime headline stubs),
5 of 35 annotations lost to one non-verbatim quote each, all eight Bank of Russia reports
stored as `lang=en`, and house views encoded as nothing or neutral. Q11a changes, in the order
a document meets them:

### Ingestion

- **Language.** A PDF declares no language, so the web collector stored the source's configured
  language. `parse_pdf` now recognises Cyrillic-script text (`ru`, or `uk` by its own letters)
  and the collector stores: declared `<html lang>`, else the detected language, else the
  configured one. Latin-script text is never guessed. Existing rows: `mi collect backfill-lang`
  command. `lang` drives the FTS configuration (`documents.tsv`), prompt metadata and the
  market-context labels (`docs/labels.md`).
- **Legal boilerplate links.** The web collector no longer follows a link whose whole text or
  whole last path segment names a privacy policy, personal-data consent, cookie notice, terms
  or disclaimer (RU/EN). That is how the two BCS pages were collected (their titles are the
  footer link texts "Политикой обработки персональных данных" and "обработку персональных
  данных"). A source may opt in with `extract.follow_legal_pages: true`.
- **Why they reached the tier-1 seats.** `sources: tier1` is `sources.tier = 1` OR `my_pick`
  OR a listed slug; the packaged `tier1_sources.yaml` does not list `bcs_express`, so it entered
  through its `sources` row (the legacy registry import sets `tier` from `source_tiers.yaml`;
  `my_pick` is owner-set). Its web collection has been `disabled` since source recovery
  (2026-11-15, servicepipe challenge). Q11a does not change the selector: triage below keeps
  boilerplate of any tier-1 source away from paid seats.

### Teacher selection and triage (Q11b)

```yaml
selection:
  min_chars: 80
  lead_chars: 3000
  triage_gate: triage-gpt-6-luna
  triage_audit_fraction: 0.10
  triage_audit_sources: []
  audit_fraction: 0.05
  overlap_fraction: 0.10
```

All paid seats ship in `mode: off`. The panel runs the configured gate before other triage
seats. The gate triages the union of source lists selected by enabled paid annotation seats
first, newest first within each group. A seat with `sources: all` draws from the entire backlog
and preserves the priority of sources selected by narrower seats. Triage v4 keeps the output
schema and classifies originating data releases, downstream analysis, and forecasts or house
views separately. The reason cites a concrete fact in the supplied lead. Routine municipal
outages and restorations, airport restrictions, broker IT, custody or office notices, and
personality or lifestyle profiles are negative unless the lead gives a material development.
Vague political talk without a concrete measure, decision or call is also negative.

A paid annotation run uses the configured gate's latest successful v7 verdict for the current
revision. A positive must have `worth_annotating=true` and a class other than `stub`. Stubs remain
negative verdicts. The existing `audit_fraction` samples 5% of gate negatives, including stubs,
for annotation with `audit=true`. Gold and overlap flags affect ordering and family coverage.
They use the same gate.

Other triage seats, including Haiku by default, are audit seats. Each runs on the same
deterministic MD5 sample keyed by document ID and content revision. `triage_audit_fraction`
controls its size (default 10%); sampled gate negatives enter even outside the audit seat's
source selector, including when both seats say no. `triage_audit_sources` adds all gate-decided
revisions from listed source slugs. Audit verdicts are stored with their role and never admit or
veto a document. The separate `audit_fraction` controls annotation of gate negatives.

Triage v6 retains v5’s recall-first rules and defaults to yes for plausible material market, economic, policy or named-issuer
implications; short macro, policy and fiscal wires can qualify. Routine client notices, local
outages, accidents and launches are excluded unless broader market impact is established.
Financial-press analysis of consumer or luxury company business is analysis. Classification follows
main purpose: originating official series releases are data releases, downstream coverage is news,
monitors and commentary are analysis, and central house targets and recommendations are forecasts.

Triage v6 treats filing metadata and bare item headings as stubs; static governance documents
as boilerplate unless they announce material changes to rights, fees, limits, control or structure;
and procedural consultation notices without proposals or results as other. Excluded custody,
payment and order-instruction notices are boilerplate. A research note centred on the publisher's
buy, sell or hold call, target or allocation is a forecast or house view. Identifiable financing
with execution terms is worth annotating. Confidence is the calibrated probability that the
worth-annotating verdict, whether true or false, is correct.

Triage v7 gives a specific named issuer's offering or tap with execution terms precedence
above client-order instructions, and classifies it as news. Philanthropy, lifestyle and personality
pieces are other unless a concrete business, market or policy implication is stated. A house call,
target, entry level or thesis in a title, opening, sidebar, summary table or conclusion is a house
view even when the body reviews results. Verdict and class depend on text, not feed or source.

Triage v8 classifies newspaper and wire reports of auction results, data releases and official
statistics as news; the official release itself may be a data release. Social, housing and political
feature teasers without a concrete figure, policy decision or market move are other and excluded.

For a gate no, an offering-specific issuance cue and execution term in the same paragraph and
within 400 characters of one another in the rendered lead or first 40,000 body characters forwards
the document, recording `forward_reason=financing_terms`. Audit reports, financial-statement
notes, social issues and fee schedules are excluded in the matching window. Terms include ISINs,
par prices, coupon or yield percentages, scaled currency amounts, maturities, instrument tenors
and order-book dates; bare amounts and durations do not qualify. The deterministic audit sample is
evaluated independently and recorded in `sampled_reason` even for forwarded rows. Forwarded gate
negatives need no triage audit. Otherwise, a gate no with confidence at least 0.9, body longer than
3,000 characters and an offering-specific execution term in its lead is also audited.

For recognizable front matter, triage scans up to 40,000 characters for the first substantive
passage and sends up to `lead_chars` from there. Skip kinds include covers (a title corroborated by
contents, a board approval or a PUBLIC stamp), disclaimers (including translation notices), TOCs
(including page-numbered entries), and glossaries (including `KISALTMALAR` and `TÜFE: Tüketici Fiyat
Endeksi`). Dotted leaders identify TOC rows even when their labels contain punctuation or market
terms. Undotted page references can continue across blocks. Inferring an unheaded TOC after a
dated cover requires an ordered run of page numbers followed by a data table. The scan continues
through any recognizable front matter after a TOC. Ambiguous lines stay in the lead, including
headings and openings of wrapped sentences, analyst calls, market tables and financing terms.
Metadata records `lead_offset`, `lead_skipped`, `lead_skip_kinds` when applicable, and
`front_matter_only`.
If the bounded scan finds no passage, it sends the original excerpt and overrides a valid negative
gate response to yes with reason `front matter only; routed forward`. Audit responses remain
independent. Recovery checks historical lead renderings against the archived request fingerprint
using the original selection policy.

Run `mi annotate triage-review --since YYYY-MM-DD` to print a read-only JSON report of live
triage decisions whose latest gate verdict was recorded on or after that UTC date. Each row
contains the document and revision, gate verdict, latest verdict from each audit seat,
`disagreements` (seat names), and `sampled_gate_no`. It includes sampled negatives even when
all audits agree or no audit has yet run. It uses the current configured gate and sampling rate;
changing that configuration can change the report. Review does not change selection or seat modes.

Trial exports contain a `review` object inside each existing decision record. It identifies sampled
gate negatives and pairs successful audits with the gate from the same trial and revision,
including when the audit ran first. `disagreement` compares their worth verdicts and document classes; missing or
failed gate decisions have no comparison. Trial and live decisions are never mixed.

The pre-filter passes explicitly marked front matter and some unlabelled notices to the gate even below `min_chars`. It
records other empty text, text below `min_chars`, and `title_only` revisions as
labelled negatives before model calls and stores the `prefilter_reason`. `title_only` covers
text equal to the title or a separate headline followed by too little body. When `min_chars`
is 80 or less, a short body passes with a release figure such as a percentage, basis-point
change or currency amount. A separate headline's figures do not count toward that exception.
A title taken from the start of a continuing body, as on Telegram and parsed PDFs, counts
toward the body's length. Where the source has an enabled article fetch path, the collector
gets a revision-specific refetch job. A refetch that captures a full body goes through the
existing document revision flow. Web article refetches leave the source's coverage unchanged.
When a premium session is unavailable, the job waits for the next night without spending a
fetch attempt.

A stored RSS summary from a source with `premium_full_text.enabled` is held from LLM triage
and paid annotation when its article URL is eligible for a session fetch under the source's
link filters. The panel and extraction worker record `awaiting_full_text` for the current
revision and reevaluate it on each run. A new full-body revision becomes eligible under the
owner redistribution policy. A summary becomes eligible for the ordinary prefilter and
triage after three failed article attempts or after the configured session grace period
(default three days in `[redistribution].premium_summary_grace_days`). Grace starts at
known cookie expiry, when a session with unknown expiry reaches 21 days of age, or at the
first observed missing session. A return to availability restores the hold while a full body
is still owed. Premium web section collection rejects paywall teasers before storage.

### Annotation v4, validation and target maintenance

V4 records its schema version and template SHA. Readiness and dashboard progress count
successful cells under the active v4 template and the accepted v1–v3 templates. Recovery
stores Q11d v4 replies under their original identity using quote repairs already in the call
log. The runner reports these rows as `sync:<call id>:recovered_archived=N` and keeps the
`--limit` allowance available for current work.
Each v4 entity carries a `signal_type`.

| Signal type | Use |
| -- | -- |
| `actual` | Observed move, decision or new release |
| `forecast` | Explicit forward estimate, direction or level |
| `guidance` | A policymaker's or issuer's own guidance |
| `positioning` | Allocation or trade recommendation |
| `spillover` | Indirect conditional effect with confidence at most 0.4 |
| `historical` | Prior figure without a new call, with direction zero |

The deduplication key is target, signal type, measure and horizon. A yield rise is
positive for yield. A bond price decline is negative for price. Horizons use calendar
days: intraday is same-day, days is 1–6, weeks is 7–29, months is 30–364 and long is
365 or more, including explicit 12-month calls. Use `unspecified` when the source
gives no horizon.

Confidence measures certainty of the market or economic direction. Quote anchoring
is a separate evidence check. Confidence above 0.80 is reserved for enacted moves or
actions such as a rate decision, reported figure, rating action or price move.
Forecasts, house views, conditionals and inferred sector or country impacts have a
ceiling of 0.75. Weak, mixed and direction-zero calls should be below 0.50. The
validator adds `confidence_clamped` when it caps forecast, guidance or positioning
confidence. It adds `neutral_confidence` and caps direction-zero confidence at 0.49.

An explicit buy, sell or close recommendation should reflect the author's net call
for that security and horizon. Opposite nonzero directions on the same resolved
security and horizon produce `conflicting_calls` notes. A confidence gap of at least
0.20 keeps the stronger call. Smaller gaps preserve both directions for review.

The resolver applies an explicit compatibility table to canonical IDs, aliases and dated
series bindings. For example, ticker labels match stocks or issuers, rate labels match
rates or yields, and a sector code can match an OKVED2 division. A yen view can resolve to
`JPY`. A USD/JPY view uses its own pair target and direction convention. A generic Europe
reference stays unresolved, and central-bank names are incompatible with FX and bloc
targets. Unmapped and rejected targets remain stored with null target IDs. Validation
records rejected IDs.

V3 and v4 require a verbatim target name in `unresolved_text` and use `label_en` as
the display label. When a legacy `target_id` disagrees with `canonical_id`, validation
keeps the canonical ID and records a note. When legacy `text` disagrees with the source
surface, validation keeps the surface, fills an empty label with the legacy text and
records a note. Quotes are capped at 200 characters. Validation can repair an incomplete
offset pair. One re-ask can repair a quote, a target name or both. The stored repair
outcome counts an entity as fixed once both fields pass final validation. Stored attempts,
raw output and call provenance remain available for audit.

For a synchronous annotation whose English summary exceeds two sentences, the runner makes
one summary-only re-ask for the affected documents before quote repair and final validation.
If the reply is missing, invalid, too long or fails summary grounding, it uses the first two
sentences of the original summary and records `summary_truncated` in validation notes. The
original output remains in the audit record; all other model fields undergo ordinary validation.
Interrupted synchronous calls replay an already logged summary repair, or make the one repair
when it was never sent and the seat can still run. For batch delivery, polling queues the
summary rewrite through the existing linked repair flow. A document needing both a summary
rewrite and quote or target-name fixes requests them together.
The same two-sentence fallback applies if the batch repair fails or cannot be sent, followed
by ordinary validation of the annotation and its entities.

FX direction follows the first currency relative to the second. `FX.USDxxx` with
`+1` means USD strengthens against the second currency. The v4 prompt generates its
ID list from the tracked target registry.

- **FX pairs** `FX.AUDUSD`, `FX.CNYRUB`, `FX.EURCHF`, `FX.EURUSD`, `FX.GBPUSD`, `FX.NZDUSD`,
  `FX.USDCAD`, `FX.USDCHF`, `FX.USDCNY`, `FX.USDINR`, `FX.USDJPY`, `FX.USDMXN`, `FX.USDRUB`,
  `FX.USDTRY`, `FX.USDZAR`
- **Policy rates** `AR.POLICY_RATE`, `BR.POLICY_RATE`, `CA.POLICY_RATE`, `CH.POLICY_RATE`,
  `CL.POLICY_RATE`, `CN.POLICY_RATE`, `CZ.POLICY_RATE`, `DK.POLICY_RATE`, `EA.POLICY_RATE`,
  `GB.POLICY_RATE`, `HU.POLICY_RATE`, `JP.POLICY_RATE`, `KR.POLICY_RATE`, `MX.POLICY_RATE`,
  `NO.POLICY_RATE`, `PL.POLICY_RATE`, `RU.POLICY_RATE`, `SE.POLICY_RATE`, `TR.POLICY_RATE`,
  `US.POLICY_RATE`
- **10Y government yields** `AR.GOVT_YIELD.10Y`, `BR.GOVT_YIELD.10Y`, `CA.GOVT_YIELD.10Y`,
  `CH.GOVT_YIELD.10Y`, `CL.GOVT_YIELD.10Y`, `EA.GOVT_YIELD.10Y`, `GB.GOVT_YIELD.10Y`,
  `MX.GOVT_YIELD.10Y`, `RU.GOVT_YIELD.10Y`, `SE.GOVT_YIELD.10Y`, `US.GOVT_YIELD.10Y`
- **GICS sectors** `SECTOR.GICS.COMMUNICATION_SERVICES`, `SECTOR.GICS.CONSUMER_DISCRETIONARY`,
  `SECTOR.GICS.CONSUMER_STAPLES`, `SECTOR.GICS.ENERGY`, `SECTOR.GICS.FINANCIALS`,
  `SECTOR.GICS.HEALTH_CARE`, `SECTOR.GICS.INDUSTRIALS`, `SECTOR.GICS.INFORMATION_TECHNOLOGY`,
  `SECTOR.GICS.MATERIALS`, `SECTOR.GICS.REAL_ESTATE`, `SECTOR.GICS.UTILITIES`
- **Commodities** `CMDTY.BRENT`, `CMDTY.COPPER`, `CMDTY.GOLD`, `CMDTY.NATGAS`, `CMDTY.SILVER`,
  `CMDTY.WTI`

Run `mi registry sync` and `mi registry coverage` after applying database migrations.
The paid annotation runner requires a current registry. Preview target corrections before
applying them.

```sh
mi annotate re-resolve
mi annotate re-resolve --include-resolved
mi annotate re-resolve --include-resolved --apply
```

By default the command checks null targets. With `--include-resolved` it can also clear
or re-point stored IDs. It uses the document revision's date, checks the stored surface
if a canonical candidate is incompatible, and records an event with the previous and
replacement IDs on each applied change. Apply mode also prints each examined row, its previous
and replacement target, and its resolution reason. Original annotation output remains available.

### Re-parse stored PDFs

```sh
mi collect reparse-pdfs --source solid_invest --limit 25
mi collect reparse-pdfs --source solid_invest --apply
```

The preview reads the source's stored PDF blobs and reports examined, changed, unchanged
and unavailable documents with before/after character and line counts. Apply creates a
new content revision only where text changes. The layout pass keeps chart and table
regions separate from prose for up to 12 pages per PDF and 0.25 seconds per page by default.
Override these limits with `MI_PDF_LAYOUT_MAX_PAGES` and `MI_PDF_LAYOUT_PAGE_SECONDS`.
Use zero to select plain extraction. Pages past either limit use plain extraction and
increment `layout_skipped` in parse metadata. Both extractors strip U+F000–U+F0FF
glyph bullets before hashing and computing quote offsets. Old revision hashes and offsets
remain attached to the original text.

### Matched trials and offline re-score

```sh
mi annotate trial-set suggest --seed 41 --limit 21 > trial-docs.txt
mi annotate trial --docs trial-docs.txt --seats tier1-claude-sonnet-5-5,tier1-gpt-6.2-sol --limit 12
mi annotate rescore EXPORT_DIR --json
```

The suggestion set balances the available research, forecast/house-view, data-release,
filing, tier-1 premium-source, short-release and triage-negative strata. The trial accepts a
whitespace-separated list of UUIDs and uses the first distinct IDs up to `--limit`, in
file order. Each named seat must be in manual, ask or auto mode. Only the trial bypasses
the paid triage and source selection for those explicit revisions. The pre-filter, premium
body restrictions, spend ledger, host window and per-seat caps still apply. An existing successful cell for the
selected revision can be reused. Batch seats submit jobs
through their configured delivery and ingest via the normal polling path.

For a fresh paired triage evaluation, use configured triage seats in manual, ask or auto
mode and save the run ID printed by the first command:

```sh
mi annotate trial --task triage --docs trial-docs.txt --seats triage-gpt-6-luna,triage-claude-haiku-5-5
mi annotate trial-export --run-id RUN_UUID --output triage-export
mi annotate rescore "$MI_DATA_ROOT/triage-export" --compare-triage triage-gpt-6-luna,triage-claude-haiku-5-5 --json
```

Trial exports are written beneath `MI_DATA_ROOT`; relative output paths are rooted there.
Exports refuse the whole run if recorded input metadata or current document provenance
marks a withheld premium body, or the referenced document is missing.

Each invocation makes new calls for the pinned eligible revisions, even if a seat has an
existing decision. The configured gate and audit roles are recorded, but the normal gate and
audit sampling do not select trial inputs. The prefilter and full-text/redistribution holds,
seat modes, eligibility, caps and spend guard still apply. A revision changed after pinning
is not sent. Compare only decisions from the same exported run; failed decisions are missing
verdicts, not negatives.

Trial results are isolated in `extraction_runs` with task `annotation_triage_trial` and a
`trial_run_id` in provenance. Each `trial_decisions` entry contains its decision UUID, role,
seat revision, prompt SHA, document revision and text hash, exact lead and input metadata,
prefilter reason, outcome and raw output. Call provenance and the selection policy are stored
on the extraction run. They do not enter `annotation_triage` and cannot change the live gate.
The export contains the lead text, so protect it according to the source's access policy.

`mi annotate rescore` uses per-attempt validation when present, including recorded storage
drops. Older exports without validation can be rechecked offline using their raw or parsed
output, with original entity ordinals preserved when matching stored rows. Surface overlap
uses the same normalization and typed aliases as the store against tracked registry seeds.
Signal and direction agreement use the resolved target, signal type or legacy view call,
canonical measure and horizon. Untyped legacy entries use the actual-signal category. Repair counts for
quotes and surfaces and final entity survival are reported separately.


### Signal identity and registry resolution

Annotation prompt v5 uses the v4 schema and has its own template SHA; the v4 template remains
available for reading and recovery. Signed actual signals use sentence or table-row evidence:
change words, signed changes and comparisons can establish a move. A pure level such as
“Brent traded at $79.1” is dropped as `actual_without_comparator`; an opposite move such as
“CPI fell” for an upward signal is `actual_sign_mismatch`. “CPI rose” or a weekly comparison
supports the corresponding signal. The runner requests replacement evidence once for either
failure. Actual confidence concerns the price-relevant direction, while
local operational events without broader impact and retrospective portfolio attribution
without a fresh view are omitted. Debt issuance alone is not an equity direction. Explicit
house allocations, including neutral allocations, take priority under the row cap; a quote
supports two signal types only when it states both. Missing compatibility `view_call` values
are derived from forward or positioning signal types at storage.

Conflict checks compare the resolved target (or normalized surface), signal type, canonical
measure and horizon. Net income, net profit and чистая прибыль share a measure key. Debt
instrument rows cannot bind common equity. An FX pair requires both currencies
in the row's surface or evidence quote. An explicitly proposed pair that lacks both legs
remains unresolved; its sign cannot safely be applied to one currency. Re-resolution also
clears transitions between a pair and a single currency rather than retaining the old sign.
Document text is used for re-resolution only when the annotation and current document
revisions match; the stored row label and quote can still supply geography.

The prompt registry list contains the existing selected FX pairs, policy rates, 10-year
government yields, GICS sectors and commodities, plus every single currency and macro series
in the tracked target YAML. RMB and the yen resolve to CNY and JPY; ГК Самолет and Самолет
resolve to EQ.MOEX.SMLT. Government yield targets require yield or rate evidence and their specific tenor in the row;
commodity benchmark targets require the benchmark name. Unsupported benchmark candidates stay
unresolved with `unsupported_benchmark`. Monthly CPI resolves to RU.CPI.MOM when its measure is
monthly CPI and Russian geography is grounded in the row or document. Individual OFZ issue
targets are not in the registry and remain unresolved.

Prompt v5.2 puts explicit house allocations first, including neutral calls. Each instrument or
issuer gets its own row. Buy and overweight are +1, sell and underweight are -1, and neutral is
0 across asset classes, including rates and duration. A guarded continuation requires
12 distinct, grounded explicit calls in the primary reply and at least one eligible
remainder. Calls on the same region in different asset classes count separately. The primary
reply lists the remaining names, signs and quotes. Each reply is capped at 12 rows. The
continuation shares the quote repair request and counts against the same seat and budget limits.
The original reply stays in `raw_output` and the continuation result is recorded under
`validation.reask.allocation_overflow`. Recovery reuses linked paid replies. If a sync
continuation was charged and its reply remains unavailable, recovery records the failure
and keeps the primary rows.

Signed actuals use the target's sentence or table row, preferring the target's own move when
several targets appear. Change cues and explicit comparisons ground a move; opposing signs
produce `actual_sign_mismatch`, while a pure level produces `actual_without_comparator`.
The validator requests replacement evidence once. A quote that already passes is preserved.
Actuals use an unspecified forecast horizon. A stated backward observation period belongs in
`measure`, and routine CPI or credit prints have magnitude at most 1 unless the quote links
them to an asset price. Neutral confidence is below 0.50. The validator strips an anchored
allocation heading's stance when it agrees with the reported direction and resolves the name
again. Name re-asks include the reason, signal, measure, sign and grounded candidate names.

Earlier prompts, including v5.1, v5 and v4, remain available for historical recovery.
The issuer guard rejects debt instruments, coupons and debt issuance while allowing leverage
metrics, share placements and production output. Re-resolution clears an inverted FX pair
because the stored direction uses the original pair's convention. Apply mode reports each
checked row's previous target, resulting target and reason.
Revenue/выручка, dividend/дивиденд and CPI/инфляция share their respective measure keys.
Monthly CPI has its own key and EBITDA is normalized by case.

Sync recovery verifies paid quote repairs against the prompt, schema and document blocks used at
dispatch, including the older quote repair metadata sent before the Q11l rollout. Recovered quotes
and target names go through current evidence validation. Batch repairs request summary and quote
fixes together when both are needed. When a truncated fallback summary fails grounding, storage
uses the marker `Summary unavailable.` and records `summary_dropped_ungrounded`, retaining
otherwise valid entities and signals. Summary repair errors are kept in the repair record.
Guarded triage exports report sandbox failures as
concise CLI errors.

The rescore report prints direction agreement once for comparable signals and lists failed
request records separately from stored annotation discards.

### Revalidating stored attempts

`mi annotate revalidate --since 2025-01-01 [--seat SEAT]` checks saved raw outputs,
including failed and discarded attempts, without model calls or writes. It prints changed
entity indexes, outcomes and reasons, retaining an original quote when it validates.
Persistent replay is a follow-up requiring versioned results consistent with dataset exports;
rerun the trial to restore rows in the meantime.

Prompt v5.3 distinguishes a level from a change: a chart level of 14.61% or a
3.46 rouble dividend has direction zero or is omitted. Rate cuts harming banks
are a negative banks spillover. OIS and futures-implied paths and market-pricing
reference lines are actuals with a `market-implied` measure, not house forecasts.
Illustrative issuer lists stay in one generic bucket row, leaving room for macro,
policy-rate and FX calls. Past records are actuals; forecasts need a future horizon.
An explicit rate hold has magnitude zero. A conditional ruble weakening is a RUB
forecast with direction -1 and confidence at most 0.6.

Allocation recognition joins soft PDF line wraps while retaining bullet, numbered
item and stance-heading boundaries. It recognises positive, constructive, negative,
cautious and neutral house language and uses the target of a change in stance.
Continuation is triggered when distinct grounded primary and remaining calls exceed
12; asset class, target and stance distinguish the calls. Dividend yield, inflation
expectations and monthly CPI retain distinct measures; sovereign yields, policy
rates and asset prices use their corresponding canonical measures.


Prompt v5.4 identifies bond-buy recommendations and auction or placement proceeds by
their positioning or financing flow, reserving yield rows for stated yield moves or views.
Forecast horizons reflect the stated medium term or year-end date when present. Earlier
prompt identities remain available for recovery.

Actual comparator scope retains chart headings with their bullets and a preceding sentence
for bounded anaphora. Clause and tenor evidence prevents borrowing another target's move
or an inexact government-yield cohort. Exact tenor binding requires quote evidence.
Allocation continuation counts validated distinct calls and includes relative preferences,
curve positioning and explicit house forecasts. Soft wraps stop at new paragraphs and headings.
