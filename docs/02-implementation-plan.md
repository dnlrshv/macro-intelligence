# market-intelligence: implementation plan v2 (2026-10-28)

v2 folds in the 4-model review ([03-plan-review-synthesis.md](03-plan-review-synthesis.md)) and
the owner's decisions on it. v1 is in git history.

## Owner decisions after review

| Topic | Decision |
|---|---|
| DB location | Postgres `PGDATA` on the **mi-fast** external SSD. Blobs, model weights, audio, LLM logs and nightly dumps go on **ARCHIVE**. Dumps also get a second copy on mi-fast. Nothing on internal disks. |
| LLM engine | **Subscription CLIs only**: claude, codex, agy (Gemini), qwen. No paid API budget; free credits only when offered. |
| Single stocks | **Kept in v1** (global), sequenced after macro scoring inside Phase 3. |
| Horizonless views | **Soft-scored** at 3/6/12m with a low ranking weight, in their own columns so they can be toggled. |

## Consequences of "subscription only"

The batch runner is built around the failure modes that killed the old pipeline:
- **Runtime.** Runs as a user-session LaunchAgent (Aqua/GUI domain) so keychain and OAuth
  work. It never runs as a system daemon.
- **Auth.** An auth preflight checks every provider before each batch. It sends a Telegram
  alert when a login expires and fails over to the next provider.
- **Batching.** 5–15 triaged documents go in one CLI call to amortise the 10–30k-token tool
  context per call.
- **No tools.** CLIs run with all tools disabled (no shell, no file or network tools) and
  get documents as data. This is also the prompt-injection guard.
- **Quota spread.** Calls rotate across the four providers, with per-provider pacing and
  backoff driven by observed limits.
- **Throughput.** It is whatever the windows allow. The 2019+ backfill is paced over months
  and runs overnight. The health page shows the projected finish date.
- **Fallback.** A local model on the new Mac (December) can take triage later through the
  same adapter interface. That is optional and adds no cost.
- **Open item.** The owner checks the consumer-terms question for automated use with each
  provider.

## Hosts

- **Until December:** host1 does only short test installs. The interim service (Postgres,
  bot, briefs) runs on **host2** at background priority, working on a copy of the legacy
  parsed text (a few GB, rsynced from ARCHIVE). The old trading-bot collector keeps running.
- **December cutover:** production moves to host1 (PGDATA on mi-fast, blobs on ARCHIVE).
  The host2 DB is restored from a dump, which doubles as the first restore drill.
- **Tailnet:** the API, MCP, dashboard and bot listen on the Tailscale interface with a token.

## Phase 0: foundation (week 1)

- Repo setup: uv, ruff, pytest, CI on GitHub-hosted runners with a Postgres + pgvector
  service container.
- Schema (Alembic), including the cheap-now items:
  - UUIDv7 keys and sha256 blob IDs.
  - Bitemporal fields, with `published_at_confidence`.
  - Immutable `extraction_runs` that keep the raw JSON.
  - A deterministic forecast key.
  - Quote char offsets.
  - Separate `targets` and `series_bindings`.
  - Resolution input snapshots.
  - An `events` table.
  - `owner_id` on preferences.
  - `license_class` per source.
  - Sources stored as a table.
- Job queue: Postgres `SKIP LOCKED` with idempotency keys, leases and attempt records.
- Data-root guard: launchd `PathState` checks plus an APFS check. All caches are pinned to
  the data roots.
- LLM layer v0: a `claude` CLI adapter plus a `codex` CLI adapter behind one interface.
  Includes JSON-schema validation and retry, provenance, and a raw log
  (`llm_logs/YYYY-MM.jsonl.zst`).
- **Gate:** one document goes end to end (import → chunk → triage → stored) in CI and on host2.

## Phase 1: vertical slice, briefs first (weeks 1–3)

- Importers:
  - The 25k legacy docs (parsed text plus metadata; blob refs on ARCHIVE).
  - Crimson / Sponsr: 582 posts.
  - The Telegram exports.
- Retrieval: Postgres full-text search first. pgvector embeddings are added when FTS misses.
- `mi brief "<topic>"` and `mi brief --watchlist`. Every claim is cited. Each brief logs the
  IDs it cited, which enables **delta briefs** ("what changed since last time").
- **Telegram Q&A bot:** long polling, owner chat allowlist, read-only, daily cap, cached briefs.
- **Read-only MCP server** and a `/v1` API (pydantic → OpenAPI), shared by the CLI, bot and MCP.
- Manual exposure **watchlist** and the **owner thesis book** (owner theses stored as forecasts).
- IMAP collector on the dedicated inbox. Subscribe it to institutional lists (DB Research, the
  anchors, central-bank alerts).
- **Gate:** the owner uses briefs from Telegram and from another Tailnet host for one week
  and rates them useful.

## Phase 2: forecast extraction (weeks 3–6)

- **Eval set.** About 150 docs, of which roughly 30% are hedged "trap" docs whose gold
  answer is zero forecasts.
  - Labels are drafted independently by 2–3 model families; the owner adjudicates only
    the disagreements.
  - Held-out documents are split by publisher and by time.
  - Metrics are per field: target, direction, horizon, forecaster, condition and quote.
- **Two-tier extraction.**
  - Triage on every doc.
  - Forecast and view extraction on flagged docs, recording:
    - forecaster vs reporting source
    - `sighting_tier` (primary vs third-party quote)
    - condition predicate and deadline
    - explicit vs inferred horizon
    - `retrospective` flag
    - revision links
- **Hindsight guard.** `made_at` must be within a window of `published_at`, unless the
  sighting is flagged retrospective. Backfill documents never get LLM-inferred horizons.
- **Registries.**
  - People and institutions are seeded from a YAML of about 30 key voices.
  - Unmapped entities are auto-clustered; only those with ≥5 sightings surface in a weekly
    review.
  - The target taxonomy covers about 150 macro/market targets plus global single stocks
    (ISIN/ticker mapping via OpenFIGI). Anything unmapped is stored as `unresolved` and
    never guessed.
- **Model bake-off** on the eval set across the available CLIs. The result sets the routing.
- **Gate:** field-level accuracy thresholds; ranking eligibility needs stricter checks than
  storage does.

## Phase 3: resolution and scoreboard (weeks 5–9; code now, scheduled runs from December)

- **Free data:**
  - FRED/ALFRED first prints; ECB, SNB, OECD and IMF.
  - Yahoo/Stooq EOD total-return series for indices, ETFs, FX, commodities and stocks.
  - Forwards/OIS where available.
  - MOEX read-only from the trading-bot DB.
  - IBKR historical bars come in December as an extra source.
- **Institutional forecasters from day one:** IMF WEO vintages, OECD EO, FOMC SEP, ECB/SNB
  staff projections, SPF / ECB SPF. They give instant track records and also serve as the
  consensus baseline.
- **Market as forecaster:** a benchmark row built from forwards, OIS and breakevens.
- **Scores:**
  - **A, direction skill:** hit rate minus the base rate for that target and horizon.
  - **B, value:** ex-ante vol-normalised excess return over a total-return proxy, plus
    MAE as a diagnostic.
  - **C, information:** versus external consensus or the market-implied path. Corpus
    stance is a UI indicator only.
  - **Macro forecasts:** error versus the first print.
  - **Single stocks:** terminal error, and target touch normalised by barrier-hit
    probability. Ratings are scored versus the sector.
  - **"Early" at 2×/3× horizon:** diagnostic only.
  - **Horizonless views:** soft-scored with a low weight.
- **Leaderboard:**
  - shrinkage
  - minimum n per cell
  - rank intervals
  - effective sample size
  - one call counted as one trial
  - strata for primary vs media sightings
  - calibration (Brier / reliability) for probability calls
- **Gate:** scoring tests on synthetic and replayed cases (oil 2020, Currie 2022, a
  permabull control).

## Phase 4: insight features and minimal dashboard (weeks 8–10)

- Skill-weighted vs unweighted consensus per target, with divergence alerts.
- Stance-change and capitulation alerts.
- Thesis-invalidation alerts.
- Release-calendar pre-notes.
- Dissent-protected retrieval.
- Dashboard: leaderboard plus pipeline health (Streamlit or a static report). More pages
  only if MCP and Telegram don't cover the need.

## Phase 5: broaden ingestion (from week 6, paced)

- Port the `public_http` collectors first.
- Port curl_cffi, Playwright and premium sessions last. Paid outlets are preferred via
  their email digests.
- Coverage table per source: last success and yield.
- Backfill:
  - First about 200 anchor outlook PDFs from 2019–2025, plus newsletter archives.
  - Then the paced 2019+ sitemap backfill in spare quota.

## Phase 6: cutover (December)

- Production moves to host1, with a restore drill.
- Retire the trading-bot research lanes, plists, `research_api` and the host2 Qdrant.
- Remove `ingestion/research_documents/` from trading-bot in staged PRs.
- ARCHIVE cleanup of about 55 GB of old backups, only after an explicit owner OK.

## Later

- IBKR read-only portfolio sync drives the watchlist, weighted by exposure. It never places orders.
- Podcasts and YouTube (Whisper on host2).
- Global Telegram channels.
- X, via curated accounts or indirect channels.
