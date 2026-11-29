# Plan review synthesis (2026-10-28)

Four independent reviews of the adjusted view and plan v1: Claude Fable, GPT-6 Astra (codex),
Gemini 4 Argon (agy) and Claude Opus (orchestrator). The raw reviews are in `docs/reviews/`.
Items marked **[3/3]** were raised by all three external reviewers.

## Unanimous corrections

1. **Ship a vertical slice first [3/3].** Plan v1 delivered the first useful output in
   weeks 7–10, which repeats the old system's failure: lots of pipeline, no consumer.
   New order:
   - (a) Postgres, an importer for the 25k legacy docs plus Crimson, full-text search,
     `mi brief`, the Telegram bot and MCP, all in weeks 1–2.
   - (b) Forecast extraction on the anchor sources, plus the eval gate.
   - (c) Resolution and scoreboard on macro targets.
   - (d) Then broaden ingestion.

   Porting the collectors is not urgent: the old collector keeps feeding the raw archive until cutover.
2. **Keep the Postgres data dir off a spinning or USB-bridged bulk drive [3/3].** Postgres
   needs fsync semantics the drive honours, and pgvector needs random I/O. The metadata stays
   small (well under 20 GB even with the backfill). Proposal:
   - `PGDATA` on the mi-fast external SSD.
   - Content-addressed blobs, model weights, audio and exports on ARCHIVE.
   - Nightly `pg_dump` plus Parquet to ARCHIVE.
   - A launchd `PathState` mount guard and APFS check.

   This needs an owner decision: the requirement was "everything on ARCHIVE".
3. **ARCHIVE must not be the only copy [3/3].** It already holds 55 GB of damaged DB copies
   from the 10-05 incident. A second copy of the DB dumps and the blob manifest goes to
   mi-fast or host2, and we run a restore drill before cutover.
4. **Subscription CLIs as the *batch* engine reproduce the old failure [3/3].** The causes:
   - keychain/OAuth in a launchd system domain
   - 5-hour rolling windows
   - 10–30k-token tool-context overhead per call
   - unclear consumer terms for automated batch use

   Options: cheap API batch tiers (Fable estimates about $1–2/day steady state and
   $500–1,500 one-off for the 2019 backfill), or local models on the new Mac or host2.
   If CLIs stay: run them as a user-session LaunchAgent (Aqua) with an auth preflight
   that alerts on expiry, and pack 10–15 triaged documents per call. Needs an owner decision.
5. **Start with 1 CLI + 1 API adapter, not 10 [3/3].** Drop the quota ledger and the
   `ping --all` gate. The Phase 0 gate is one document going end to end into a brief.
6. **Single stocks, OpenFIGI and ratings in v1 [3/3]: defer.** Compromise: about 150
   macro/index/FX/rates/commodity/sector targets, plus a hand-kept list of 20–30 single
   stocks you care about.
7. **IBKR historical bars aren't needed for scoring [3/3].** They need per-exchange data
   subscriptions, weekly 2FA and Gateway babysitting. Scoring v1 uses free EOD
   total-return series (Yahoo/Stooq), FRED/ALFRED, ECB, SNB and forward curves. IBKR comes
   in only with the read-only portfolio sync after cutover.
8. **Scoring fixes [3/3]**, keeping the owner's intent (direction plus how much it was worth):
   - **A → skill, not raw hit rate.** Hit rate minus the base rate for that target and
     horizon, or versus a random-walk/forward forecaster. A permabull on equities scores
     0.70 "right" by default.
   - **B → ex-ante vol-normalised excess return.** Realised minus forward/carry or
     benchmark, divided by trailing vol at `made_at` × √h. Use total-return proxies,
     because spot prices distort commodity roll and FX carry.
   - **"Early" at 2×/3× horizon → diagnostic only, never in ranking.** Otherwise every
     wrong call becomes "early".
   - **C → external consensus, not corpus consensus.** Use Philly Fed SPF, ECB SPF,
     FOMC SEP, IMF WEO/OECD vintages and OIS/forward curves. Corpus bull/bear counts stay
     as a UI indicator only, because they're circular and sparse.
   - **Price-target "touch" → normalise by barrier-hit probability,** and report terminal
     error alongside it.
   - **Horizonless views → excluded from the ranking** and shown as diagnostics. This
     replaces the earlier "soft-score at 3/6/12m" decision; owner to confirm.
   - **Leaderboard statistics:** minimum n per cell, rank intervals, effective sample size
     (house views and syndicated quotes are correlated), and one call counted as one trial.
9. **Eval gate independence [3/3].**
   - Labels come from the union of 2–3 model families; the owner adjudicates only
     disagreements.
   - Metrics are per field: target, direction, horizon, forecaster, condition, quote.
   - About 30% of the set is hedged "trap" documents whose gold answer is zero forecasts.
   - Held-out documents are split by publisher and time.
   - Ranking eligibility needs stricter field correctness than storage does.
10. **Dashboard: minimal [2/3].** Leaderboard and health first, using Streamlit/Marimo or a
    static report. Everything else goes through MCP, the CLI and Telegram.

## New risks surfaced

| Risk | Mitigation |
|---|---|
| **Hindsight leakage in backfill** [3/3]: retrospective mentions ("GS said in 2021…") and model knowledge of outcomes | `made_at` must be close to `published_at`, unless the sighting is flagged `retrospective`, which never creates a first instance. No LLM-inferred horizons on backfill docs. Keep the prospective track record separate from the retrospective one. |
| **Media selection bias** [3/3]: the press quotes the outliers and the winners | `sighting_tier` (primary_author_doc / third_party_quote), with scores stratified by tier. |
| Non-US macro vintages are revised, which leaks look-ahead | Record first prints live from now on. For backfill, use prior/consensus figures cited inside contemporaneous articles. |
| Prompt injection via newsletters and PDFs into agent CLIs that have tools and secrets | Extraction workers run with no tools, no shell and no unrelated credentials. The Telegram bot and MCP are read-only. |
| Rights and delivery: premium text retained, sent to cloud models, delivered to Telegram | `license_class` per source. Premium content is delivered as citations and short excerpts. |
| Registry review queue rots (like the 17 open source issues) | Auto-cluster unmapped entities and surface only those with ≥5 sightings in a weekly digest. |
| Writes escaping the data root (CLI caches, browser profiles, host2 transcription) | Test the actual write locations and pin every cache dir to the data roots. |
| Bad publication dates (baseline found 2028 and year 0001) | `published_at_confidence` enum, with sanity bounds. |

## Cheap now, expensive later (adopt all)

- UUIDv7 primary keys; sha256 blob IDs.
- Bitemporal fields: `published_at` (+ confidence), `first_seen_at`, `available_at`,
  forecast `made_at`; `as_of` / `known_at` on prices and vintages.
- Immutable `extraction_runs` (model, mode, prompt sha, schema version, raw JSON). Raw LLM
  responses are appended to `llm_logs/YYYY-MM.jsonl.zst` on ARCHIVE. Rows are never
  overwritten in place.
- Deterministic forecast key (forecaster, target, made_at, type) so re-extraction is idempotent.
- Verbatim quote with `char_start`/`char_end` and the parsed-text hash; `embedding_model_id` on chunks.
- Canonical `targets` separated from dated `series_bindings` (vendor, symbol, total-return
  calc, sign convention, units, reference period). Kept in git-tracked YAML.
- `resolutions` store their input snapshot: series id, vintage, timestamp.
- Jobs: idempotency keys, leases, attempt records, explicit failed/blocked states.
- One versioned API contract (`/v1`, pydantic → OpenAPI) shared by the CLI, Telegram, MCP and
  dashboard. `owner_id` on private preferences only (watchlist, theses, picks).
- Append-only `events` table; nightly Parquet + JSONL exports and a blob manifest.
- Sources kept as a DB table with notes, replacing the 6,000-line YAML.

## Enhancements adopted

1. **Institutional forecasters from day one, free.** IMF WEO vintages, OECD Economic Outlook,
   FOMC SEP, ECB and SNB staff projections, SPF / ECB SPF. These give track records back to
   the 1990s before any scraping, and they double as the consensus baseline.
2. **The market as a forecaster:** forwards, OIS paths and breakevens as a benchmark row
   every human must beat.
3. **Calibration:** Brier scores and reliability curves for probability and conviction calls.
4. **Delta briefs:** "what changed since my last Switzerland brief"; cited IDs are logged per brief.
5. **Owner thesis book:** your own theses go in the `forecasts` table as forecaster = owner,
   with invalidation alerts when top-ranked forecasters contradict an active thesis.
6. **Skill-weighted vs unweighted consensus** on every target, flagging when the top-decile
   forecasters diverge.
7. **Stance-change / capitulation alerts**, using revision links and each forecaster's
   baseline bias.
8. **Release-calendar pre-notes** before CPI, NFP and central bank decisions: consensus vs
   the top-ranked forecasters.
9. **Protect dissent in retrieval:** credible opposing views are fetched independently of score.
10. **Manual exposure watchlist now;** IBKR positions sync later.

## Deferred

Global single stocks and ratings; Playwright/cffi/premium-session port (email and
`public_http` first); podcasts and YouTube; X; global Telegram; full dashboard; 2019 bulk
sitemap backfill. The bulk backfill is replaced first by institutional vintages plus about
200 anchor outlook PDFs.
