# macro-intelligence

**Who called it right?** A personal macro-research system that reads what economists,
strategists and institutions publish, answers questions with cited briefs, and keeps score of
their forecasts against what actually happened.

Macro commentary is abundant; track records are not. Every week brings hundreds of calls on
rates, currencies, inflation and growth, and almost nobody checks them afterwards. This
project collects the commentary, turns it into structured, attributable forecasts with an LLM
pipeline, resolves them against market and macro data, and ranks forecasters by skill rather
than by volume or confidence.

## What it does

- **Ingest.** Research notes, newsletters, news, PDFs, disclosures and public Telegram channels
  from a reviewed registry of 265 sources across countries and languages, with per-host pacing,
  bot-challenge stops and full provenance.
- **Understand.** Two-tier LLM triage, then annotation that extracts each forecast's author,
  target, direction, value and horizon, with every claim grounded in a verbatim quote from the
  source. Entities resolve to a canonical registry of 190 macro, rates, FX, index and commodity
  targets, plus people and institutions.
- **Answer.** `mi brief "euro area inflation"` returns a cited brief: claims are validated
  against retrieved evidence, and unsupported ones are dropped, not paraphrased. Also available
  through an authenticated API, a read-only MCP server (so Claude and other agents can query
  it), a Telegram bot and a private dashboard.
- **Score.** Forecasts are resolved against point-in-time data and ranked on a leaderboard with
  uncertainty intervals.

## How forecasters are scored

Hit rates flatter permabulls, so the scoring separates three questions
([`src/mi/scoring/`](src/mi/scoring/)):

| Lens | Question | Method |
|---|---|---|
| **Direction** | Was the call right more often than chance? | Hit rate at the stated horizon minus the base rate of that move over the full history. A permabull on a rising index scores about zero. |
| **Value** | How much was it worth? | Signed excess total return over a benchmark, scaled by trailing volatility known *at the time of the call*. |
| **Information** | Did it add anything to what was already priced? | Error relative to survey consensus or market-implied expectations (forwards, OIS, breakevens). Repeating consensus scores exactly zero. |

Macro outcomes are judged against the **first print**, not later revisions, using bitemporal
data (`as_known_at`). Leaderboard cells need at least five calls; rank intervals come from a
block bootstrap with an effective-sample-size floor, so correlated calls from one institution
do not count as independent evidence. The scoring policy is versioned, and the leaderboard
refuses to mix versions.

## Architecture

```mermaid
flowchart LR
  S[RSS · web · PDF · email<br/>Telegram · disclosures] --> C[collectors<br/>pacing · provenance]
  C --> DB[(Postgres + pgvector<br/>blob store)]
  DB --> L[mi.llm<br/>triage → annotation → extraction]
  L --> R[resolution<br/>registry · point-in-time data]
  M[market & macro data<br/>bitemporal vintages] --> R
  R --> SC[scoring<br/>leaderboard]
  DB --> RET[retrieval<br/>full-text + vectors]
  RET --> B[cited briefs]
  SC --> B
  B --> UI[CLI · API · MCP · Telegram · dashboard]
```

| Layer | Packages |
|---|---|
| Foundation | `core` (settings, guarded data root, IDs, redistribution policy), `db` (SQLAlchemy, Alembic, Postgres job queue), `registry` |
| Ingestion | `collectors`, `backfill`, `importers`, `edisclosure`, `telegram` |
| Understanding | `llm`, `extraction`, `annotation`, `eval`, `grading`, `labels`, `dataset` |
| Truth data | `marketdata` (bitemporal frames), `institutional` (official forecast vintages) |
| Resolution & scoring | `resolution`, `scoring`, `insights` |
| Serving | `retrieval`, `briefs`, `api`, `mcp`, `dashboard`, `health`, `ops` |

## Engineering notes

- **Model-agnostic LLM layer.** Per-task routing with failover across Claude, Codex, Gemini
  and Qwen CLIs and the Anthropic, OpenAI and OpenAI-compatible APIs. Every attempt, including
  failures and repairs, goes to an append-only call log with cost accounting and monthly
  budgets. CLIs run with tools disabled and documents passed as data, as a prompt-injection
  guard.
- **Evaluation before trust.** Gold sets are drafted by independent model families, split by
  publisher and time, frozen by checksum and excluded from training exports. Reports carry
  Wilson intervals and inter-rater kappa, and grading protocols are declared before results
  are looked at.
- **Fail closed.** The data root must be a verified external volume; private services bind to
  loopback or the tailnet, never a wildcard address; a paid article keeps its provenance marker
  through every later revision, so it cannot leak out through a re-crawl.
- **Tested.** About 98k lines of Python, 4,100+ tests, 23 schema migrations.

## How it is built

The system is developed by a supervised pipeline of coding agents: each work item is
specified, built by one agent, reviewed by a separate agent that did not write it, run
through local CI against a disposable Postgres cluster, and only then merged. The repository conventions that
make this work (code map, high-risk surfaces, task briefs, durable gotchas) are published
separately as [corral](https://github.com/dnlrshv/corral).

## Status

Running daily on a home server since November 2026: collection, annotation, retrieval and
briefs are in use. Scheduled scoring runs start in December 2026. This is a single-user
research tool, not a hosted product, and the operations layer assumes macOS hosts.

## Quickstart

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and Postgres with pgvector.

```bash
uv sync --all-extras
export MI_DATA_ROOT=/Volumes/<external-volume>/market-intelligence  # blobs, logs, exports
export MI_PG_DSN=postgresql+psycopg://mi:mi@localhost:5432/mi
uv run mi db upgrade
uv run mi llm preflight            # which model providers are reachable
uv run mi collect --help           # sources and collection runs
uv run mi brief "euro area inflation"
uv run mi serve dashboard
```

Tests: `uv run pytest` (database tests need `MI_TEST_PG_DSN`; network tests are opt-in with
`-m network`). Design documents start at [docs/01-adjusted-view.md](docs/01-adjusted-view.md).

## Responsible use

Collectors pace requests per host, bound their retries and stop at bot challenges instead of
working around them; source discovery also honours robots.txt. Subscription sources are read
only through the operator's own logged-in session, for publications they pay for; those
article bodies are marked premium and withheld by default from every outward surface: API,
MCP, search, briefs and exports (`mi.core.redistribution`). Nothing here bypasses a paywall or
republishes content. Respect each publisher's terms of service.

## License

[Apache License 2.0](LICENSE).
