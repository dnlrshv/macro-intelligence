# News dataset, multi-model annotation and grading (design, 2026-11-11)

This is the owner-agreed direction for the next phase of market-intelligence (MI). It
extends the plan in [02-implementation-plan.md](02-implementation-plan.md); it does not
replace it.

The goal is a durable, model-tagged dataset of news and research. Many models annotate
every item, and every item is joined to how markets actually moved afterwards. The
dataset serves three uses:
- briefs and Q&A, as today;
- grading of models and forecasters;
- later fine-tuning of a small financial-news model.

## How this fits into MI: an extension, not a parallel system

Nothing here forks MI. Russian news are simply more sources. The annotation panel is a
second per-document pass next to the existing forecast extraction. Reaction labels are a
new join over the existing `prices` table, and both passes can use them.

The two LLM passes answer different questions:

| Pass | Question | Runs on |
|---|---|---|
| Forecast extraction (exists) | "Who predicted what, about which target, by when?" | Research and commentary that contains forecasts. This feeds the forecaster scoreboard. |
| Annotation (new) | "What happened, which assets does it touch, in which direction, and was it a surprise?" | Every document, including plain news that has no forecast. This feeds the training dataset and the model leaderboard. |

### Reuse map

The rule is: reuse first, and build new only where nothing exists.

| Need | Reused as-is | New |
|---|---|---|
| Source registry and tiers | `sources` table, `mi collect import-sources`. The trading-bot registry, `t.me/s/` channels included, is already imported. | Source rows for the RSS feeds that come through `news_unified`. |
| Web, premium and newsletter collection | `mi.collectors`: web, browser, sessions, cookies, challenge, scheduler, coverage, email/IMAP. `mi collect login` / `import-session`. | Nothing. Only scheduling, plus the session-expiry probe. |
| Russian RSS | Document, blob and dedup model; `mi.importers` pattern from the legacy import. | A `news-unified` importer (incremental, from trading-bot parquet). |
| Telegram full history | Collector registry and coverage; the `t.me/s/` collector as fallback. | A Telethon fetcher as a new collector kind. Since 2026-11-27 also a resumable, account-free `t.me/s/` full-history walk (`mi collect telegram-history`, [telegram-history.md](telegram-history.md)). |
| LLM calls | `mi.llm`: router, routing.yaml, batching, preflight, sandbox (no tools), validate, rawlog, failures/QuotaExceeded. | A "panel" task mode: run **every** enabled seat, not first-success fallback. |
| Annotation storage | `extraction_runs` (immutable raw output with provider, model, prompt_sha, schema_version), job queue. | Parsed annotation rows. Reviewers decide whether these are `extraction_results` with a new task or a new `annotations` table. |
| Triage | `mi extract triage` (summary, tags, doc_type, has_forecasts). | Possibly fold triage into annotation v1, so there is one cheap pass per document instead of two. Reviewers to judge. |
| Prices | `mi.marketdata`: FRED, Stooq, Yahoo, IBKR, ECB, SNB, OECD, IMF, bitemporal `prices` with `known_at`. | A MOEX loader (trading-bot `prices_all` export, MOEX ISS fallback), CBR FX and OFZ. |
| Gold set and annotation accuracy | `mi eval`: split, draft (3 families), adjudicate, score, bakeoff. | An eval contract for the annotation schema; today it covers views and forecasts. |
| Forecaster grading | `mi.scoring`, `mi.resolution`, leaderboard: unchanged. | — |
| Per-model predictive value | — | The new metric: per-seat rank correlation against reaction labels, on walk-forward splits. |
| UI and alerts | Dashboard, health, Telegram bot, insights/alerts. | A model-leaderboard page and quota prompts. |
| Quota tracking | trading-bot `quota_snapshot` already runs every 15 min on host1 and writes `tb-deploy/data/quota_status.json`. It has pct_used and resets_at per provider, including Antigravity's separate "Claude and GPT models" weekly bucket. | A read-only reader of that file. |

## Run policy: everything is opt-in and controlled by flags

The panel **defines** many seats but **runs** almost none of them by default. Collection,
imports, price loads and reaction labels need no LLM and always run. Annotation runs only
on quota that would otherwise go to waste.

A config file, `annotation_panel.yaml`, under the data root's `etc/`, sets each seat to one of four modes. A change takes effect on the next tick, with no deploy.

| Mode | Behaviour |
|---|---|
| `off` | The seat never runs. This is the default for every seat. |
| `manual` | Runs only on `mi annotate run --seat <s> [--limit N]`. |
| `ask` | A quota-aware prompt. When the tracked quota for the seat's provider shows at least X% unused and resets within Y hours, the Telegram bot asks "Gemini weekly: 35% left, resets tomorrow 10:27. Annotate ~N docs with gemini-flash now? [Run] [Skip]". Nothing runs without a tap. The same prompt is also available as `mi annotate suggest`. |
| `auto` | Runs on schedule up to a weekly cap, keeping a reserve %. |

Starting values:
- `auto` only for **agy claude-opus-5-5 and claude-sonnet-5-5**. They use Antigravity's separate weekly "Claude and GPT models" bucket, which the owner doesn't otherwise use, so they may use it fully each week.
- `ask` for Gemini, Codex and Qwen.
- `off` for everything else.

Paid API seats (Q9b, 2026-11-17). A seat may also be a paid HTTP API (`cli_mode: api`,
provider `openai`, `anthropic` or `deepseek`) next to the subscription CLIs (`cli_mode: cli`:
claude, codex, agy, qwen, baba). API seats spend money, so every one ships `off`; a USD guard
(price table, monthly budget per account, per-seat `weekly_usd_cap` and the doc `weekly_cap`)
refuses a call before it is sent. A first-party provider is one billing account: its monthly
budget and a billing stop cover all of its seats, and an alternate account label or a
shared-key alias for it is refused when the panel is loaded. They are heavy work and obey the
night window. A seat can be scoped with `sources: all | tier1 | [slug, ...]`; tier 1 is
`sources.tier = 1`, `my_pick`, or the owner-editable list `etc/tier1_sources.yaml` (premium
WSJ/Barron's/FT, Sponsr, tg_profitking). Example seats: `bulk-gpt-6.1-terra` (all sources), `tier1-gpt-6.2-sol` and
`tier1-claude-sonnet-5-5` (tier 1). API seats make synchronous calls, or (`delivery: batch`,
OpenAI and Anthropic seats; the bulk seat's default) submit provider Batch API jobs at about
half the price, reserved in the same ledger (docs/llm-batches.md). `mi annotate
budget` and `mi health` show spend vs budget. Runbook: `docs/annotation.md` section 9.

Kill switches and limits:
- A global kill-switch file stops all annotation.
- Build lanes, briefs and Telegram Q&A always come before annotation.
- Annotation never runs on a provider while a build lane is using it, unless the owner says so.

## Owner decisions (2026-11-11)

| Topic | Decision |
|---|---|
| Host | MI moves from the host2 interim to **host1** now, then to the new Mac when it arrives. Tests and local CI keep running on host2. |
| Storage | Everything goes on **external SSDs**: Postgres `PGDATA` on mi-fast, and blobs, raw dumps and logs on ARCHIVE. Nothing on internal disks. Today the host2 interim sparsebundle lives on host2's internal disk; it is retired after the migration is verified. |
| Russian news and disclosures | All of it lives **in MI**: RSS, Telegram, e-disclosure, and their scoring. trading-bot pulls raw and scored items from MI (Q7) and keeps no ingestion of its own (Q6). |
| Annotation | **Both**: a structured event plus a per-entity sentiment scalar. The scalar keeps continuity with trading-bot `news_sentiment_v2`. |
| Reaction horizons | **1, 3, 5, 10, 20 and 60 trading sessions.** |
| Logins and tokens | Captured **on host1**, the owner's main machine, and copied to whichever host needs them. This covers WSJ, Barron's, FT, sponsr and the Telegram user session. |
| Implementation | Mostly **Gemini** builds (agy). **Codex** reviews and drives. Claude orchestrates and reviews only at key gates. |

## Layer 1: Collection (always on, slow-paced)

| Source | Method | Notes |
|---|---|---|
| Russian RSS (Lenta, Vedomosti, TASS, RIA, 1Prime, Kommersant, Finam, …) | A daily incremental import of trading-bot `data/raw/news_unified/*.parquet` from prod. MI does not re-crawl these sites. | The ~300 days of history are imported once. Article ids stay stable through the content hash. |
| Telegram public channels (24 in the trading-bot registry) | **Telethon** with a dedicated user session. The existing `t.me/s/` collector stays as a fallback. | Full-history backfill, paced. Every `FloodWait` is honoured: sleep the returned seconds and never retry sooner. Read-only. Owner decision 2026-11-27: full history of public channels may also be collected from the public web preview with no account (`mi collect telegram-history`, 2–5 s per page, no 365-day cap; [telegram-history.md](telegram-history.md)). |
| WSJ, Barron's, FT (and sponsr) | Existing `authenticated_manual` web collector with saved Playwright sessions, headed, one request at a time, human-paced jitter. | Discovery comes from RSS, sitemaps and newsletters, not section-page crawling. Stop the source on the first challenge page; no retries. |
| Newsletters | Existing IMAP collector. | |

Session health:
- A daily probe checks each session.
- A Telegram alert goes out when the auth cookie has 3 days or less left, or a probe fails.
- The owner then re-runs the guided login on host1. The WSJ and Barron's single sign-on lasts about 15 days.

Coverage per source (last success, last yield) is already in `source_coverage`. It should be shown on the dashboard.

## Layer 2: Annotation panel (multi-model, append-only)

### The panel
The panel is a config list of seats. Each seat has:
- provider, model, mode and effort;
- a weekly call budget;
- an active window;
- priority.

Initial roster, all subscription or free:

| Seat | Notes |
|---|---|
| gemini-3.8-flash, gemini-4-argon, gemini-4-carbon | agy |
| gpt-6-luna, gpt-6.1-sol | codex. Only the allowed GPT models. |
| qwen3.8-max | baba |
| claude-sonnet-5-5, claude-opus-5-5 | **Through agy (Antigravity's weekly quota), for annotation only.** The goal is to use that quota every week rather than let it expire. |
| gpt-oss-120b | agy |
| Local small models on the new Mac | Later. |

### Storage
The output goes into a new append-only `annotations` table, one row per document × seat ×
prompt version × schema version. Each row records:
- `document_id`, `seat`, `provider`, `model`, `effort`;
- `prompt_sha`, `schema_version`, `run_id`;
- `created_at`, `latency_ms`;
- `ok` or an error;
- `raw_json`;
- the parsed payload.

Normalised child rows go into `annotation_entities`, one per linked entity.

### Schema v1, per document
- `event_type`, from a fixed taxonomy: earnings, guidance, dividend, M&A, sanctions, regulation, macro_release, central_bank, commodity, geopolitics, legal, management, rating, other.
- `is_new_information` (bool) and `surprise` (−2..2, relative to what the document says was expected).
- `summary_en` (≤ 2 sentences).
- Entities, each with:
  - `kind`: ticker, index, fx, rate, commodity, sector or country;
  - `canonical_id`, resolved through the targets registry plus the MOEX universe; an unresolved entity keeps its text;
  - `direction` (−1/0/1) and `magnitude` (0..3);
  - `sentiment` (−1..1), for continuity with v2;
  - `expected_horizon`, one of intraday, days, weeks, months or long;
  - `confidence` (0..1);
  - `evidence_quote`, a verbatim span.
- For macro and research documents, the existing forecast extraction (`mi extract forecasts`) still runs. It feeds the forecaster scoreboard and is not duplicated.

### Runner
1. It batches 5–15 documents per CLI call, like the existing extraction runner, with tools disabled and the documents passed as data.
2. It is idempotent per (document, seat, prompt_sha, schema_version). Adding a new seat or a new prompt version only backfills the missing cells.
3. It is budget-aware: it stops a seat for the week when its budget or quota is spent. Order of work:
   - newest documents first;
   - then the gold set;
   - then backfill.
4. Build seats and annotation seats share Gemini quota. The panel runs at a lower priority than the build lanes.

## Layer 3: Market-reaction labels (no LLM)

The normative Q3a measurement contract is [labels.md](labels.md); it refines the
original Layer 3 sketch below, including identity, missingness and yield units.

### Prices
Prices go into the existing `prices` table, each with `known_at`.

| Group | Source |
|---|---|
| MOEX equities, IMOEX, MCFTR | Exported daily from trading-bot `prices_all`. The MOEX ISS free API is the fallback. |
| RUB (USD/RUB, CNY/RUB) | trading-bot macro data or CBR. |
| OFZ yields | trading-bot macro data or MOEX ISS. |
| Global: SPX, sector ETFs, UST yields, DXY, EUR/USD, Brent, gold, copper | FRED and other free daily sources. No paid vendor. |

### Anchor
- The anchor is the first trading session whose open is after the document's `available_at`, i.e. after it was published, or after it was first seen when there is no publication time.
- The convention matches trading-bot's: the forward return at horizon h is `open[anchor+h] / open[anchor] − 1`.
- An intraday close-to-open variant is optional later.

### Labels
Labels go into a `reaction_labels` table, keyed by (document, asset, horizon), with h ∈ {1, 3, 5, 10, 20, 60}. Each row holds:
- the raw return;
- the excess return over the benchmark (IMOEX for MOEX names, SPX for US);
- the return scaled by trailing volatility;
- a `matured` flag.

### Which assets each document gets
- **Market context, for every document:** IMOEX, USD/RUB and the 10-year OFZ for Russian-language documents and Russian sources; SPX, UST10y, DXY and Brent for the rest.
- **Linked entities:** every entity in the annotation consensus that resolves to a priced asset.

Labels are recomputed incrementally as horizons mature. The 300 days of RSS history get labels immediately.

## Layer 4: Grading (three separate scores)

Q4b implementation and operational protocol: [Predictive grading runbook](grading.md).

1. **Annotation quality.**
   - Agreement between seats, per field: kappa for categorical fields, correlation for numeric ones.
   - Accuracy on a **gold set** of about 300 documents, about 30% of them traps. Gold labels come from the existing `mi eval draft` and `adjudicate` workflow: the strongest seats draft, and the owner resolves the disagreements.
   - Reported per seat, with Wilson intervals, through the existing bake-off report.
2. **Predictive value.** For each seat and each field (direction × magnitude, sentiment, surprise):
   - the per-date cross-sectional rank correlation against excess reaction, at each horizon;
   - plus a pooled correlation for the market-context assets;
   - computed on walk-forward time splits only, with the final quarter sealed as a holdout.
   
   This shows which teachers are worth distilling. It is reported, never auto-acted on.
3. **Forecaster scoreboard.** Unchanged: the existing resolution and scoring (direction plus value of the call) and the leaderboard.

All three appear on the dashboard as a model leaderboard next to the forecaster leaderboard.

## Layer 5: Training export

Q5 implementation, deterministic v1 policies and operations: [Training export runbook](dataset.md).

`mi dataset export` writes versioned JSONL to ARCHIVE. Each record holds:
- the document text and metadata;
- every seat's annotation;
- a consensus annotation (weighted by gold accuracy);
- the reaction labels.

Splits are by time and by publisher, as in `mi eval split`. Each export comes with a dataset card listing seats, prompt hashes, date range and label coverage. Fine-tuning itself is out of scope for this phase; it happens on dev or the new Mac later.

## Design review (gemini-4-argon-high and gpt-6.1-sol, 2026-11-11)

Both reviewers returned **APPROVE_WITH_CHANGES**; the raw reviews are in `mi-buildup/runs-design05/` on host2. Below are the accepted changes. Each one is a requirement on the item named in brackets.

### Reuse-map corrections (the map above was too optimistic)

- **`AgyCLI` rejects non-Gemini models.** Claude and gpt-oss through agy need adapter work. Router preflight must be keyed by quota pool, because Gemini and "Claude and GPT models" are separate buckets. [Q2d]
- **Collection is not reusable unchanged:**
  - The scheduler supports only `collect.web`.
  - Telegram sources are excluded from collection, and no live `t.me/s/` post collector exists; only the offline JSONL import does. *(Superseded: the public-preview collector `mi.collectors.telegram.preview` exists, and since 2026-11-27 `mi collect telegram-history` walks a channel's whole `t.me/s/` history, paced and resumable; see [telegram-history.md](telegram-history.md).)*
  - Premium crawling continues after a challenge, with `MAX_ATTEMPTS = 8`.
  - The browser uses a fixed delay with no jitter.
  - `sponsr` has no auth-cookie entry.
  
  [Q1e]
- **Only the legacy importer writes `chunks`.** Web and custom documents are invisible to briefs and Q&A. Chunking moves into a shared helper that runs on every insert. [Q1a]
- **`health/queries.py` filters on `jobs.kind = 'collect'`, but the scheduler writes `'collect.web'`.** As a result the dashboard shows "never" for every collector. [Q1e]
- **The host1 deployment config would not run as written.** `ops/config/host1.toml` calls CLI commands that don't exist (`telegram run`, `worker run`, `scheduler run`) and pins PG 18, while the data is PG 17. The external volumes mount `noowners`, which trips the volume guard. Neither Postgres nor the LaunchAgents have RAM caps or `Nice`. [Q0a]
- **Eval and bakeoff hardcode forecast extraction.** Their independence check compares provider names, so Claude and Gemini behind agy would count as the same provider; it has to check model families instead. [Q4a]
- **The Telegram bot polls `message` updates only.** Buttons need `callback_query` handling in the existing single poller; a second poller is forbidden. [Q2e]
- **IBKR is a stub.**
- **Existing tools to reuse:**
  - `mi ops migrate` (with checksums);
  - `mi.db.export` (atomic snapshots);
  - `BackfillRange`;
  - dated `SeriesBinding`;
  - `mi.scoring`'s trailing volatility, effective sample size (ESS) and block bootstrap.

### Correctness requirements

- **Time model.** Each document stores, separately:
  - publication time, with confidence and timezone provenance;
  - upstream first-seen time;
  - MI ingestion time;
  - content revisions (including Telegram edit and forward-origin times).
  
  Rules:
  - A date-only or low-confidence timestamp anchors to the **next** session open.
  - Text recovered today never becomes "prospectively available" in the past.
  - The generic parser's naive-timestamp-is-UTC rule gets publisher-specific timezone overrides, MSK for the Russian feeds.
  
  [Q1a]
- **Cross-source story clusters.** The same story reposted 5–20 times across TASS, RIA and the Telegram channels is grouped. Each sighting is kept, but grading and exports work per story. [Q1a, Q4b]
- **Label math is a written spec with test fixtures before any loader is built.** It covers:
  - versioned MOEX and US calendars, with session-open instants in `Europe/Moscow` and `America/New_York`;
  - suspensions and exceptional closures;
  - yields measured in basis-point changes, not percentage returns;
  - CBR reference FX, which has no tradable open;
  - corporate actions (dividend-adjusted, or total return measured against MCFTR);
  - strictly trailing volatility.
  
  Labels are keyed by document version, policy version and price vintage, and record a missing-data reason; a `matured` flag alone is not enough. Returns are materialised once per (asset, anchor, horizon) and joined to documents. [Q3a, Q3c]
- **Russian securities registry.** It includes:
  - MOEX equities, including delisted and renamed tickers with dated bindings (YNDX→YDEX, TCSG→T, POLY→SOLID);
  - share classes (SBER/SBERP);
  - aliases, grammatical inflections («Сбера», «Норникелю»), transliterations and Cyrillic/Latin lookalike letters;
  - IMOEX, MCFTR, CNY/RUB and OFZ.
  
  Ambiguous names stay unresolved. [Q2b]
- **Annotation identity.** The current `prompt_sha` covers the documents and the batch, so it can't serve as a prompt version. Each annotation instead records:
  - template hash and input signature;
  - an immutable seat/config revision;
  - effort;
  - the requested and the resolved model;
  - the CLI version.
  
  Other requirements:
  - Failed attempts are kept separately.
  - `evidence_quote` must be an exact substring of the document.
  - Document text goes inside untrusted-data delimiters.
  - Outcomes and gold labels are never included in a prompt.
  
  [Q2a]
- **Storage decision.** Both reviewers agree: new append-only tables `annotations` and `annotation_entities`. They reference `extraction_runs(task='annotation')` for the raw output and are registered in `APPEND_ONLY_TABLES`. `extraction_results` would not work: its stage values are restricted, it allows only one result per run, and its payload is an unindexed JSON blob. [Q2a]
- **Triage stays separate in v1.** Forecast extraction depends on a current triage, and annotation is optional and runs only on spare quota. Merging them would make serving coverage depend on spare quota. Argon suggested merging; Sol's reason wins for v1. Revisit once annotation runs routinely.
- **Grading hygiene.** The grading must:
  - aggregate to (trade date, asset, seat) after collapsing story clusters;
  - embargo by h sessions and purge observations whose outcomes cross a split boundary;
  - use ESS and block bootstrap, with multiple-comparison control;
  - predeclare seat cohorts, abstention coverage and minimum cross-sectional counts;
  - report prospective annotations separately from retrospective ones, which are at risk of model memorisation.
  
  Wilson intervals apply only to binary accuracy. [Q4b]
- **Gold set.**
  - The owner labels a 50-document subset blind.
  - Agreements are audited as well as disagreements.
  - Drafting uses distinct model families.
  - The gold set is versioned and frozen.
  - Gold documents and their reposts are excluded from training exports.
  
  [Q4a]
- **Quota enforcement comes before any automatic annotation.** The quota layer:
  - takes its path from configuration (`MI_QUOTA_STATUS_PATH`);
  - defines the snapshot schema;
  - treats a snapshot older than 30 minutes, or a missing one, as "no quota" and fails closed;
  - reserves a share of each bucket for builds, briefs and Q&A;
  - checks for build-lane activity before every batch.
  
  Telegram approvals expire, are allowlisted, are protected against replay, and re-check quota before running. gpt-oss is **not** on auto; only the Claude seats are. [Q2c, Q2e]
- **Telethon.**
  - A file lock on the session.
  - Persistent FloodWait deadlines.
  - 2–5 s jitter between pages.
  - Explicit stop states for ban and auth failures.
  - Initial backfill capped at 365 days.
  
  [Q1c]
- **host1 resources.** Postgres runs with `shared_buffers` of about 512 MB, `work_mem` 16 MB and `max_connections` 30. Background agents run with `Nice` 15. Concurrency limits are measured, not guessed. [Q0a]

### Scope cuts (ship sooner)
Deferred: gpt-oss, a live `t.me/s/` fallback scraper (no longer deferred: the full-history walk shipped 2026-11-27, [telegram-history.md](telegram-history.md)), global instruments beyond the essentials, weighted consensus (v1 uses equal weights), and Telegram buttons (v1 uses the `mi annotate suggest` CLI). Reaction labels for market context and deterministic ticker matches do not wait for the LLM panel.

## Owner decision: one place for news and disclosures (2026-11-11)

All news and disclosure functionality moves to MI: RSS, Telegram, e-disclosure, and the scoring of both. trading-bot keeps no ingestion or scoring of its own. Instead it **pulls from MI**:
- raw documents, for any custom scoring trading-bot wants to do;
- MI's scored annotations and disclosure scores;
- both through a point-in-time feed (Q7).

E-disclosure is broken today. On prod, the last parsed filings are from 2026-07-23. Since then only `*_blocked_*.html` and `*_no_table_*.html` pages are saved; the latest are from 2026-11-10. So the live disclosure feature columns have also been empty (imputed) since July. Repairing the source is part of Q1d.

## Owner decisions on open points (2026-11-11)

| Topic | Decision |
|---|---|
| Gemini quota runs out mid-build | Builders fall back to Codex (gpt-6-luna / gpt-6.1-sol) until Gemini resets. |
| Telethon account | A **new secondary Telegram account**, logged in once on host1. The owner's main account is never used. |
| Q7 feed outage (host1 offline at prod's 01:00 prep) | **Fail-soft.** prod keeps a synced snapshot; a missing day leaves the news and disclosure features empty, as today, and sends an alert. Prep never fails because of the feed. |
| ARCHIVE | Fine for blobs, logs and dumps. Postgres stays on mi-fast. |

## Build order (revised after review)

| Id | Item | Depends on |
|---|---|---|
| Q0a | host1 migration rehearsal: fix `host1.toml` (CLI commands, PG 17), volume ownership, Postgres RAM caps, `Nice`; `mi ops migrate` plus pg_dump/restore with checksums; backup restore drill; rollback plan. | — |
| Q0b | Cutover to host1: writer fencing, a single Telegram poller, verify blobs and counts, retire the host2 sparsebundle (owner OK). | Q0a |
| Q1a | Document time and revision contract; publisher timezone rules; story clusters; shared chunking on insert. | Q0b |
| Q1b | RSS: history import from `news_unified` plus MI's native RSS poller (MI owns RSS from here on). | Q1a |
| Q1c | Telegram via Telethon (lock, jitter, persistent FloodWait, edit and forward times, 365-day cap). | Q1a |
| Q1d | e-disclosure in MI: repair the blocked source, add the collector, and move the rule-based disclosure scoring from trading-bot. | Q1a |
| Q1e | Premium hardening: stop on the first challenge, jitter, `sponsr` cookie, authenticated-article probe, expiry alert. Fix the health query. Schedule all collectors. | Q0b |
| Q2a | Annotation store and contract: tables, identity and provenance, evidence validation, untrusted-data delimiters. | Q1a |
| Q2b | Russian securities registry and resolver (dated, with aliases and inflections). | Q2a |
| Q2c | Quota layer: configurable reader, fail-closed, reservations, build-lane check, mode flags, kill switch. | — |
| Q2d | Panel runner plus agy `claude-*` capability (preflight per quota pool). Only the Claude seats go on auto. | Q2a, Q2c |
| Q2e | Telegram [Run]/[Skip] through `callback_query` in the existing bot (expiry, replay protection). | Q2c (deferrable) |
| Q3a | Label-policy spec plus fixtures: calendars, units, corporate actions, vintages. | Q1a |
| Q3b | MOEX prices (opens plus adjusted or total return) from trading-bot `prices_all` / MOEX ISS; CBR FX and OFZ. | Q3a |
| Q3c | Versioned reaction labels, materialised per (asset, anchor, horizon), with maturation. | Q3b, Q2b |
| Q4a | Annotation eval plus frozen gold set (blind owner subset, family independence). | Q2a |
| Q4b | Purged grading and a CLI report. | Q3c, Q4a |
| Q4c | Coverage, health and dashboard integration (model leaderboard). | Q4b |
| Q5 | Reproducible training export plus dataset card, through `mi.db.export`. | Q4b |
| Q7 | trading-bot feed: a point-in-time pull API or export of raw documents, annotations and disclosure scores, plus the trading-bot client. | Q1b, Q1d, Q2a |
| Q6 | trading-bot cleanup (see below). | Q7 |

Every item requires focused tests, migration compatibility where it applies, operations docs and observable acceptance criteria.

Roster:
- **Builder:** Gemini. gemini-4-argon-high for Q0, Q1a, Q2a, Q2c, Q3a, Q3c and Q4b; gemini-4-carbon-high otherwise.
- **Reviewers:** gpt-6-luna and gpt-6.1-sol.
- **Driver and merge bot:** Codex.
- **Escalation advisor:** gpt-6-astra.
- **Claude:** one Fable review before Q4b merges.
- **Hosts:** builds and CI on host2, with host3 and dev as overflow.

## Compute hosts

| Host | Use |
|---|---|
| host1 | Runs the MI service and its data. Fine for heavy work overnight. |
| host2 | Default host for builds, tests and local CI. Shared with the trading bots, so it runs at background priority. |
| host3, dev | Extra capacity for builds, test runs and backfills when host2 is busy. |

## Phase Q6: trading-bot cleanup (one track, after Q7)

Once MI owns news, Telegram and disclosures, and the Q7 feed runs, trading-bot drops all of its own collection and scoring for them.

What gets removed:
- the research archive: `ingestion/research_documents/` (about 25k lines), `research_api/`, about 66 research scripts, the research, KB and coordinator tests, and the `research-*` / `autoresearch-orchestrator*` plists and wrappers;
- `premium_session` / `premium_login`;
- `ingestion/rss_news.py`;
- e-disclosure ingestion and `disclosure_sentiment`;
- the news-sentiment feature modules: `features/news_sentiment*` and `features/news_dimensions_daily.py`;
- the matching wiki, CLAUDE and `code_map` entries.

What stays: `features/news_aggregation.py`, or its successor, rewired to read from the Q7 feed.

Sequencing (live-model inputs, a money path, so the owner OKs each step):
1. The Q7 feed runs in parallel with the old pipeline. Parity is checked on overlapping dates: counts, and point-in-time timestamps that are no later than the old ones.
2. trading-bot features switch to the feed. The news and disclosure columns have been empty and imputed since 10-15 and 07-23 respectively, so the switch changes nothing live until a retrain picks the columns up again. Any re-enablement goes through the normal OOS gate.
3. A final archive snapshot goes to ARCHIVE and is re-imported into MI. Then the plists are unloaded on every host, and the code is deleted in reviewable PRs under the trading-bot PR and CI rules.

## Out of scope for this phase

- Fine-tuning runs.
- trading-bot consumption of any annotation aggregate. That decision needs its own evidence.
- X/social.
- Paid data vendors.
