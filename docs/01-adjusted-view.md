# Macro intelligence system — adjusted view (2026-10-28)

The target state agreed in the 2026-10-28 owner discussion. It replaces the
MOEX-feature framing of the research archive. The as-is state is in
[dev-research-pipeline-baseline-2026-10-28.md](dev-research-pipeline-baseline-2026-10-28.md).
This document seeds the new repository; the trading-bot copy is the record of the decision.

## Purpose

A personal, **global** macro intelligence system. It serves staying informed and
long-term/general portfolio allocation. It is **not** a trading-bot feature pipeline:
the bot may later read its API (for example the MOEX slice), but nothing flows the other way.

It does three things:
1. **Ingest broadly.** Every useful source, in every region and language, parsed as fully as possible.
2. **Answer on demand.** A cited brief on any country, region, sector, asset or theme
   ("Switzerland", "US housing", "European banks"), plus watchlist-driven scheduled briefs.
3. **Keep a forecaster scoreboard.** Extract every scorable prediction, attributed to a person and
   an institution, then resolve it against market and macro data. Rank forecasters by
   track record so new calls arrive weighted by the author's history on that topic.

## Decisions

| Area | Decision |
|---|---|
| Scope | Global; MOEX is one region among many |
| Home | New private repo (name TBD); lightweight CI on GitHub-hosted runners only |
| Old system | Frozen in trading-bot. Collection keeps feeding the raw archive until cutover; processing lanes stay off; monitor import fixed. Removed after cutover |
| Storage | Postgres + pgvector (no Qdrant). DuckDB only for ad-hoc analytics on exports. Raw blobs stay content-addressed on ARCHIVE |
| Collection | Uncapped, decoupled from processing; every source visited daily; coverage map by region / asset class / source type |
| Channels | Web/PDF (ported collectors), **email newsletters to the dedicated inbox (primary for institutions with lists)**, podcasts/YouTube (transcribed), Telegram, X/social (last, curated accounts) |
| Paid access | FT/WSJ/Barron's sessions, Substack, broker/bank research portals; subscribe the dedicated inbox to any useful free list |
| Anchor sources | Crimson Analytics (sponsr.ru), Jim Reid / DB Research (public: dbresearch.com and news quotes) — tier 1, "my picks" flag |
| Backfill | 2019 onward, so track records exist from day one; runs in spare LLM capacity |
| LLM layer | **Model-agnostic**: Claude, OpenAI/Codex, Gemini, DeepSeek, Qwen; each via **subscription CLI (base)** or API (opportunistic free credits). Per-task routing config, JSON-schema validation and retry, per-provider daily quota shares so coding agents are not starved, model provenance on every output |
| Jobs | Scheduled on the minis plus on-demand ad hoc triggers (briefs, re-analysis) |
| Interfaces (v1) | Scheduled + on-demand briefs (any model), web dashboard; a read-only MCP server underneath (also usable from Claude/ChatGPT/Gemini/Codex) |
| Personalisation | Watchlist of regions/assets/sectors drives brief ranking and alerts |
| Market data | **Free**: IBKR API (global equities, indices, FX, futures, bonds; IB Gateway on one host), FRED/ALFRED (first-print macro vintages), ECB, SNB, OECD, IMF, BIS; Yahoo as fallback; MOEX from the trading-bot DB read-only |

## Extraction model

Three layers per document:

| Layer | Content | Serves |
|---|---|---|
| Document | publisher, authors, date, doc type (outlook / note / interview / news / CB statement / newsletter / transcript), region-sector-asset tags, summary, key points | filtering, briefs |
| View (narrative) | stance on a subject plus rationale; not scorable | briefs, corpus consensus |
| Forecast (scorable) | see below | scoreboard |

Forecast fields:
- **forecaster**: person(s), institution and role. This is kept separate from the
  **reporting source** ("Reuters: Goldman says…" means forecaster Goldman, source Reuters).
  One forecast can have many sightings.
- **target**: a canonical ID from the target registry. The registry covers macro series,
  indices, FX, commodities, rates and yields, sectors and **single stocks**. An unmapped
  target is stored as `unresolved` and never guessed.
- **type**: direction, level target, range, probability, or relative (pair).
- **made_at** and **horizon**. The horizon is explicit or inferred and is flagged as such.
  A view with no horizon is soft-scored at 3, 6 and 12 months with lower weight.
- **condition**: a conditional call is scored only if its condition occurred.
- **conviction**, **verbatim quote plus location** (for audit), and **revision link** to the
  same forecaster's prior call on the same target. Only the first instance is scored;
  restatements and "I was wrong" updates stay visible.

Registries:
- **people** and **institutions**, with affiliation history (analysts move between firms)
- **targets** taxonomy, starting with about 300 macro/market targets plus single stocks
  mapped via OpenFIGI/ISIN

Two-tier LLM pass:
1. A cheap model triages every document: summary, tags, and whether it contains forecasts.
2. A strong model does full forecast extraction only on documents that contain forecasts.

## Scoring

Each forecast maps to a proxy instrument where possible. Three metrics:

| Metric | Definition |
|---|---|
| **A. Direction** | Sign correct at the stated horizon. Also checked at 2× and 3× → label *right* / *early* / *wrong* |
| **B. Value** | Vol-normalised return of the implied position over the horizon, plus max adverse excursion (pain before payoff). Not applicable to non-tradable macro calls |
| **C. Information** | Distance from consensus at the time: share of other forecasters in the corpus saying the same, plus market pricing for rates. Consensus calls carry ~0 information |

Rules by forecast kind:
- **Macro releases** (GDP, CPI, unemployment): A, C and forecast error versus the first print.
- **Single-stock price targets**: direction plus whether the target was touched within the horizon.
- **Single-stock ratings**: scored relative to the sector index, with low weight.
- **Delisted names**: if no price history is available, the forecast is marked
  `unresolvable_delisted` and stays counted rather than vanishing.

Leaderboard:
- per person, per institution, per topic and per region
- shrinkage toward the mean on small samples, shown with uncertainty intervals
- "my picks" can be tested against the field

## Architecture (target)

```
Channels: web/PDF · email inbox · podcasts/YouTube · Telegram · X
   → collect (daily, uncapped) → raw blob store (ARCHIVE, content-addressed) + documents (Postgres)
   → parse / transcribe → chunks + embeddings (pgvector)
   → triage LLM → extraction LLM (views, forecasts) → registries (people, institutions, targets)
   → resolution jobs (IBKR, FRED/ALFRED, ECB/SNB/…) → scores → leaderboard
   → brief engine (any model, on-demand + scheduled, watchlist-aware)
   → interfaces: web dashboard · Telegram/email briefs · read-only MCP server
```

What carries over from trading-bot:
- **Port**: web/cffi/browser collectors, premium sessions, PDF/HTML parsing, zip
  unpacking, the source registry (with new region/asset/type tags), the raw archive
  (25k docs) and the Sponsr/Telegram importers.
- **Rewrite**: storage, extraction, LLM layer, scoring, briefs, API.
- **Leave behind**: the staging, watermark and guard layers, the triplicated analysis column
  sets, auto-filed GitHub source issues (replaced by dashboard health), and the single-writer
  coordinator.

## Health metric

One number per stage: eligible documents fully processed, and the age of the oldest
unprocessed document. Shown on the dashboard. The system alerts when the backlog age passes
its threshold, which is measured on content age, never on file or clone age.

## Runtime and access requirements (owner, 2026-10-28)

- **Data on external drives only (revised after review).** Postgres `PGDATA` on the
  mi-fast external SSD; everything else on ARCHIVE. Original wording: Postgres data directory, raw blobs,
  caches, logs, model weights (Whisper) and exports all live under one root on ARCHIVE
  (e.g. `/Volumes/mi-archive/market-intelligence/`). Nothing goes on the internal SSD.
  Services refuse to start if the volume is not mounted, so an unmounted mount point is
  never written onto the internal disk. The code checkout lives on the mi-fast volume.
- **Reachable from other hosts on the Tailnet.** The API, MCP server and dashboard listen
  on the Tailscale interface (or behind `tailscale serve`), with a token or Tailscale
  identity. They are never exposed publicly.
- **Telegram Q&A bot.** The owner texts a question ("brief me on Swiss rates") and gets a
  brief back. The bot uses long polling (no public webhook) and accepts only the owner's
  allowlisted chat ID. It runs the same brief engine as the CLI.
- **Later: portfolio link via IBKR.** Read-only account access lets current holdings feed
  the watchlist automatically. Briefs and alerts are then weighted by exposure, e.g.
  "your positions with the most bearish top-ranked forecasters". No order placement, ever.

## Hosts and timeline

- Repo: **`market-intelligence`** (private).
- host1 stays the owner's workstation until the new Mac arrives (end of November 2026).
  Until December: build and test code; install components on host1 only briefly for tests;
  one-off downloads are fine; no recurring ingestion, extraction or mapping jobs.
- From December: host1 becomes the production host: Postgres, IB Gateway, schedulers,
  and the ARCHIVE raw store attached.
- Whisper transcription runs on host2.

## Open items

- Owner to confirm that each provider's subscription terms allow automated batch use.
  Subscription CLIs are the base of the LLM layer.
- Which IBKR exchanges need market-data permissions for historical bars.
- The X access route (deferred; see the discussion notes).
