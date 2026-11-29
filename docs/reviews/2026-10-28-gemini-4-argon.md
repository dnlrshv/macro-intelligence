# Independent Architecture & Plan Review — `market-intelligence`
**Reviewer:** Gemini 4 Argon  
**Date:** 2026-10-28  

---

## 1. Top Design Flaws & Concrete Alternatives

### 1.1 Live Postgres + `pgvector` on an External USB Drive (`ARCHIVE`)
* **Why it is wrong:** The baseline reveals ~55 GB of damaged/backup DB copies on ARCHIVE following the Oct 5 corruption. Running a live `PGDATA` directory, WAL, and HNSW vector indexes over a macOS USB mount is a high-probability corruption vector. USB bridges routinely drop or spoof `F_FULLFSYNC` on macOS power/sleep transitions, and Spotlight/FSEvents locks cause WAL stalls. Worse, `pgvector` HNSW traversal is random-I/O heavy; on a 7.3 TB USB drive (almost certainly a spinning HDD or high-latency USB bridge), vector queries and index maintenance will suffer 10–50× latency spikes and tie up `host1` I/O wait.
* **Concrete alternative:** Split hot state from cold blobs. Put `PGDATA` on `host1`’s internal SSD (or `mi-fast` SSD). Even 100k documents and 1M chunks using `halfvec(1024)` (float16) with full relational metadata occupy **<6 GB**. Keep `ARCHIVE` strictly for immutable content-addressed raw blobs (`raw/sha256/...`), Whisper weights, audio files, and nightly `pg_dump` / Parquet snapshots.

### 1.2 Subscription CLIs as the Automated Batch Extraction Engine
* **Why it is wrong:** The old pipeline died specifically because `agy` needed the macOS GUI login keychain while `launchd` ran in the system domain, limping along at concurrency 1 and 4 RPM. Subscription CLIs (`claude`, `codex`, `agy`) are interactive agent wrappers: every invocation loads 10k–30k tokens of system prompts and tool schemas, spawns heavy subprocesses, and burns rolling 5-hour/weekly session caps on boilerplate overhead. Running 200+ docs/day plus a 2019+ backfill through headless CLI wrappers risks account throttling/suspension (breaking your interactive coding agents) and recurring OAuth/keychain stalls.
* **Concrete alternative:** Decouple batch extraction from interactive synthesis:
  1. **Triage & Embeddings (100% of docs):** Run locally on `host2` via `mlx-lm` / `llama.cpp` (`Qwen3-8B` or `Gemma-3-12B` + `bge-m3`), or use low-cost Batch APIs (Gemini 2.5 Flash Batch / DeepSeek API costs **<$4 total** for all 25k legacy docs).
  2. **Deep Forecast Extraction (~15–20% of docs passing triage):** If using subscription CLIs, pack **10–15 pre-triaged documents into a single CLI session turn** to amortize the 20k-token CLI system prompt 15×, and run via a user-agent `launchd` plist (`LimitLoadToSessionType=Aqua`) with a pre-flight auth check that alerts Telegram on token expiry. Reserve single-turn CLI calls for interactive `mi brief` queries.

### 1.3 Waterfall Phase Ordering Repeats the Old System's Fatal Mistake
* **Why it is wrong:** The old system accumulated 40k LOC of ingestion and extraction while its consumption layer had zero callers. The new plan repeats this: Phases 0–3 spend **8 weeks** building 5 LLM adapters, 4 registries, OpenFIGI mapping, revision graphs, and 7 market-data adapters before producing a single brief in Phase 4.
* **Concrete alternative:** **Ship a vertical slice in Week 2.** Reorder to:
  * **Weeks 1–2:** Postgres schema + import the 25k legacy docs & 582 Crimson posts + email collector + hybrid search (`pgvector` + FTS) + `mi brief` CLI/Telegram bot + read-only MCP server.
  * **Weeks 3–5:** Forecast extraction + evaluation gate on anchor sources (Crimson, Reid/DB).
  * **Weeks 6–8:** Market resolution + scoreboard.
  This gives the owner daily macro briefs and MCP access 6 weeks earlier and forces extraction schemas to evolve against real queries.

### 1.4 Flawed Scoring Mechanics (Metrics A, B, and C)
* **Why it is wrong:**
  1. **Metric C ("Corpus Consensus"):** Across 300+ global targets and multiple horizons, a personal corpus of ~200 docs/day is far too sparse to estimate contemporaneous consensus. If only two analysts mention SNB rates in a month, "corpus consensus" is statistical noise.
  2. **Metric A (2×/3× Horizon "Early" Credit & Soft 3/6/12m Horizons):** Checking direction at $1\times, 2\times, 3\times$ horizon and scoring horizonless views at 3, 6, and 12 months creates severe serial correlation and rewards permabears/permabulls who eventually get bailed out by mean reversion.
  3. **Price-Target "Touch Within Horizon":** High-volatility assets cross arbitrary price barriers by random walk (barrier-option bias), rewarding reckless targets on volatile names.
* **Concrete alternative:**
  * **Unify Metrics A & B into Ex-Ante Vol-Normalized Excess Return ($z$-score):**
    $$z = \frac{R_{\text{realized}}(t_0, t_0+h) - R_{\text{forward/benchmark}}(t_0, t_0+h)}{\sigma_{\text{ex-ante}}(t_0)\sqrt{h}}$$
    where $\sigma_{\text{ex-ante}}(t_0)$ is 60-day trailing realized vol at `made_at` (never look-ahead vol) and $R_{\text{forward}}$ is the risk-free carry/forward or sector index return.
  * **Normalize Barrier Touch:** Score price-target touches relative to the analytical Brownian barrier-hit probability $P_{\text{touch}} = 2\Phi(-|\ln(K/S_0)| / (\sigma_{\text{ex-ante}}\sqrt{h}))$, so hitting a $+5\%$ target on a $60\%$-vol stock gets minimal credit.
  * **Replace Metric C Corpus Consensus:** Benchmark macro releases against published consensus (Philadelphia Fed / ECB SPF, or text-extracted consensus quotes in the article itself) and tradable assets against the forward curve at `made_at`. Keep "corpus bull/bear count" strictly as a narrative UI indicator, not a score multiplier.
  * **One Call = One Trial:** Score only the primary horizon $1\times h$ in leaderboard aggregations; display $2\times h$ ("early") and horizonless views as secondary diagnostics.

### 1.5 Circular Evaluation Gate (Phase 2)
* **Why it is wrong:** Having Claude draft gold labels for the 150-doc evaluation set and then running a model bake-off biases the benchmark toward Claude's extraction quirks. It also fails to test cross-document deduplication.
* **Concrete alternative:** Generate candidate labels from the **union of 3 distinct model families** (Claude + Codex + Gemini) and adjudicate diffs manually. Ensure **30% of the eval set consists of hedged/conditional trap documents** (e.g., FOMC minutes, balanced outlooks) where the gold standard is `0 scorable forecasts` (views only), explicitly penalizing false-positive forecast hallucination.

---

## 2. Unseen Risks (Ranked by Impact × Likelihood)

| Rank | Risk | Category | Why It Happens & How to Mitigate |
|---|---|---|---|
| **1** | **LLM Training-Cutoff Leakage on 2019–2025 Backfill** | Statistical / Data Quality | *High × High.* When a 2026 LLM extracts "inferred horizons" or resolves ambiguous targets from a 2020/2022 article, it subconsciously uses future knowledge of what actually happened. **Fix:** Strip dates/author names during target/horizon normalization tests, or forbid LLM-inferred horizons on historical backfill docs unless explicitly stated in text. |
| **2** | **Media-Citation Selection Bias ("Outrage Bias")** | Statistical | *High × High.* Secondary news ("Reuters: Goldman says...") only quotes extreme outlier calls, never routine base-case revisions. Mixing media quotes with full primary newsletters (Crimson, DB) penalizes media-quoted analysts. **Fix:** Score `primary_publication` and `media_quoted` sightings in separate strata. |
| **3** | **Spot vs. Total-Return / Carry Distortion** | Financial / Data Quality | *High × High.* Resolving 6–12m calls on commodities (front-month roll yield in contango, e.g., Oil 2020), FX (interest rate differentials), or high-dividend indices against spot prices flips real-world winners into losers. **Fix:** Resolve tradable macro targets against **total-return ETF proxies** (e.g., `USO`/`BNO`, `TLT`, `SPY`) or continuous futures adjusted for roll. |
| **4** | **Non-US Macro Vintage Look-Ahead** | Data Quality | *Med-High × High.* ALFRED gives true first prints for US data, but free ECB, SNB, OECD, and IMF endpoints mostly serve *revised* historical series. Also, baseline defect #11 showed `published_at` dates in 2028/0001 from broken web metadata. **Fix:** Record first-print values live from ingestion day forward; for 2019–2025 non-US backfill, extract the "prior/consensus" numbers cited inside contemporaneous articles. |
| **5** | **Human-in-the-Loop Registry Queue Rot** | Operational / Personal | *Medium × High.* Phase 2 relies on human review for fuzzy-matched people/institutions and `unresolved` targets. At 200+ global docs/day, unmapped entities will pile up and be ignored (like the 17 open source issues in the baseline). **Fix:** Auto-cluster unmapped entities and only surface a weekly digest of entities with **$\ge 5$ sightings**. |
| **6** | **IBKR Gateway Operational Friction** | Technical | *Medium × Med-High.* IB Gateway requires weekly 2FA restarts, paid exchange subscriptions for historical bars, and strict pacing (60 requests/10 min). **Fix:** Do not block Phase 3 scoring on IBKR; use free EOD total-return series first. |

---

## 3. Cheap Things to Include Now (Future-Proofing)

| Addition Now | Cost Now | Cost Later (if omitted) |
|---|---|---|
| **1. Bitemporal Timestamps + Date Confidence**<br>Store `published_at`, `published_at_confidence` (`exact_header`, `sitemap`, `llm_inferred`, `ingest_fallback`), and `ingested_at` on `documents`; store `as_of_at` and `known_at` on `prices`/`macro_vintages`. | **~2 hours** (schema columns + parser enum) | **Weeks:** Full re-scrape and re-scoring to eliminate look-ahead bias if the trading bot ever consumes the API. |
| **2. Immutable `extraction_runs` + Raw LLM JSONL.zst Log**<br>Never overwrite extracted forecasts in place. Link `views`/`forecasts` to `extraction_run_id` (`model`, `prompt_sha`, `schema_ver`) and append every raw LLM response to `ARCHIVE/llm_logs/YYYY-MM.jsonl.zst`. | **~3 hours** (1 table + 25-LOC append wrapper) | **Catastrophic:** Re-paying/re-running tens of thousands of LLM calls when a post-processing bug corrupts DB rows. |
| **3. Character-Offset Span Anchors (`char_start`, `char_end`)**<br>Store exact character offsets of the verbatim quote in `documents.clean_text`, plus `text_sha256` and `embedding_model_id` on `chunks` (using `halfvec`). | **~2 hours** (prompt field + substring locator) | **Days:** Cannot highlight quotes in UI or upgrade embedding models without locking/rewriting the entire `chunks` table. |
| **4. Decouple `targets` from `series_bindings`**<br>Separate canonical targets (`COMMODITY:BRENT`, `MACRO:US_CPI`) from vendor resolution (`vendor='yahoo'`, `symbol='BZ=F'`, `calc='total_return'`). | **~2 hours** (1 join table) | **1–2 weeks:** Ripping apart resolution logic when changing market-data vendors or switching spot to total-return proxies. |
| **5. `sighting_tier` (`primary_author_doc` vs `third_party_quote`)**<br>Explicitly tag on `forecast_sightings` whether the document was authored by the forecaster's institution or quoted by third-party press. | **~30 mins** (1 enum in schema & prompt) | **Re-extraction of corpus** to clean media-selection bias out of the leaderboard. |

---

## 4. High-Value Enhancements for Personal Macro & Allocation

1. **Owner Thesis Book & "Premortem / Invalidation Alert":**
   Log your *own* portfolio theses and macro expectations into the exact same `forecasts` table (`forecaster = 'Owner'`). Every day, run an automated query: *"Which new primary documents or top-quartile forecasters directly contradict an active Owner thesis?"* This turns passive reading into active risk management.
2. **Track-Record-Weighted Consensus vs. Crowd Spread ("Smart Money Divergence"):**
   On every target page and brief, display two numbers: **Unweighted Corpus Stance** vs. **Skill-Weighted Stance** (weighted by shrunk historical $z$-score in that asset class). Highlight when top-decile forecasters diverge from the crowd.
3. **"Out-of-Character" / Capitulation Detector:**
   Track each forecaster's historical directional bias (e.g., a structural permabear with 85% bearish calls). When a forecaster makes a call $\ge 2\sigma$ away from their personal baseline bias—or explicitly revises/capitulates on a high-conviction call—flag it immediately in the daily Telegram brief.
4. **Stateful Delta Briefs ("What Changed Since Last Read"):**
   Log the document and forecast IDs cited in every `mi brief "<topic>"` run. When you ask about `"Switzerland"` two weeks later, render the top half of the brief strictly as **Delta Since [Last Brief Date]**: new calls, revisions, triggered conditions, and newly resolved scores—eliminating repetitive RAG summaries.

---

## 5. What to Cut or Defer to Ship Faster

1. **Cut Single-Stock Price Targets, Analyst Ratings & OpenFIGI from v1 (Saves ~2 weeks):**
   Global single-stock coverage requires corporate-action/split/delisting pipelines and bloats the target registry from ~150 macro instruments to 50,000+ equities. Restrict v1 to **~150 macro/index/FX/rate/commodity/sector targets** plus a manual list of **20–30 single stocks on your personal watchlist**.
2. **Cut the 5-Provider CLI/API Matrix & Custom Quota Ledger in Phase 0 (Saves ~1 week):**
   Do not build 10 adapters (5 providers × CLI/API) before ingesting a single document. Start with **1 local/cheap API model for triage** and **1 primary adapter for extraction/briefs** behind a 100-LOC interface. Add providers only when needed.
3. **Cut the Custom 6-Page FastAPI + JS Frontend in Phase 4 (Saves ~2–3 weeks):**
   For a single user on a Tailnet, a custom web frontend is pure maintenance drag. Ship the **read-only MCP server + CLI + Telegram Q&A bot**, and serve the leaderboard/health views via a **single Marimo / Streamlit app or nightly static HTML report**.
4. **Defer IBKR Historical Price Adapter to Phase 4b (Saves ~1.5 weeks):**
   Use **FRED/ALFRED + Yahoo Finance / Tiingo free EOD total-return series** for all Phase 3 scoring. Only touch IB Gateway in Phase 4b for read-only portfolio position sync once `host1` is in production in December.
5. **Defer 2019+ Sitemap Backfill & Fuzzy Entity Matching Until Anchor Sources Are Scored:**
   Seed `people` and `institutions` with a static YAML of your top 30 macro voices (Reid, Crimson, etc.). Prove the full extraction-to-scoreboard loop on the 582 Crimson posts and 25k existing docs before scraping 6 years of historical archives.
