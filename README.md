# macro-intelligence

There is more market research than anyone can read: bank research, news, blog posts,
newsletters, Telegram channels, central-bank speeches. That has been true for a long time, and
generative AI is only adding to the pile. What is new is that LLMs can now do the reading.

Reading is the easier half, though. The harder half is judgement. Show a research note to
someone who has spent years in markets and they will tell you what to make of the author:
"he is always alarmist, and nothing much ever happens", or "when she makes a call on rates,
listen". They know which banks' research to trust and which to discount. That knowledge comes
from years of watching who turned out to be right, and it is a large part of what separates
market professionals from everyone else. I don't have it, and most people don't.

So I built a system that tries to do both. It reads everything for me and answers my questions
with sources. And it keeps a record of every forecast it finds, checks each one when the time
comes, and scores the people and institutions who made them, so that over time it builds the
kind of memory experienced professionals carry in their heads.

## Following one forecast through the system

Say a bank strategist writes in a morning note: *"We expect EUR/USD to reach 1.15 by the end
of the year."* This is what happens to that sentence.

**1. Collected.** A collector picks up the note from the bank's research page, an RSS feed, an
email newsletter or a public Telegram channel. There are 265 reviewed sources, in English and
Russian. Each request is paced per host, and if a site shows a bot challenge the collector
stops instead of trying to get around it. The raw bytes go to a blob store; the document, its
source and when it was published go to Postgres.

**2. Indexed.** The text is split into chunks and indexed for full-text search, and embedded
into pgvector for semantic search. This is what lets me ask questions later.

**3. Read by an LLM.** A cheap model first triages the document: is there a forecast or a view
in here at all? If yes, a stronger model extracts it in a structured form: who said it, about
what, in which direction, what level, by when. It also has to copy the exact sentence it relied
on. That quote is checked against the original text, and if it doesn't match, the model is
asked again. This is the main defence against the model inventing a forecast that isn't there.

**4. Resolved.** "EUR/USD" becomes a canonical target in a registry of 190 macro series, rates,
currencies, indices and commodities. The strategist and the bank become known people and
institutions, so calls from the same person are linked across documents.

**5. Checked against reality.** When the horizon passes, the forecast is compared with what
actually happened. For macro data I use the first published figure, not later revisions,
because that is what the forecaster was really trying to predict. Market data is stored
bitemporally, so the system always knows what was known on a given day.

**6. Scored.** Each forecast gets three scores, explained below, and the forecaster's record
goes onto a leaderboard.

Meanwhile, the same indexed text answers questions. When I ask `mi brief "euro area
inflation"`, the system retrieves the relevant passages, writes a short brief and validates
every claim against a cited source; claims without support are dropped rather than softened.
I use it from the command line, a Telegram bot, a small dashboard, and through an
MCP server, which means Claude or any other agent can query it directly.

```mermaid
flowchart LR
  S[Telegram · RSS · web<br/>email · PDFs · disclosures] --> C[collect]
  C --> DB[(Postgres + pgvector<br/>blob store)]
  DB --> L[LLM triage<br/>and extraction]
  L --> R[resolve to registry]
  M[market & macro data<br/>point-in-time] --> X[check against reality]
  R --> X --> SC[score and rank]
  DB --> Q[search: full-text + vectors]
  Q --> B[cited briefs]
  SC --> B
  B --> U[CLI · Telegram · dashboard · MCP]
```

## How the scoring works

The obvious metric, hit rate, is misleading. Someone who says "stocks will go up" every year is
right most of the time, because stocks usually go up. So each forecast is judged in three ways
([`src/mi/scoring/`](src/mi/scoring/)):

- **Direction:** was the call right more often than you'd expect by chance? The hit rate is
  compared with how often that move happens anyway, so the permanent optimist scores about
  zero.
- **Value:** if you had acted on it, how much would it have been worth, relative to a benchmark
  and scaled by the volatility known at the time of the call?
- **Information:** did it say anything the market or the economists' consensus didn't already
  say? A forecast that simply repeats consensus scores exactly zero, even if it turns out right.

A forecaster needs at least five resolved calls before they appear on the leaderboard, and
every rank comes with an uncertainty interval, so a lucky streak of three doesn't put someone at
the top.

## Built with a team of coding agents

Most of the code was written by AI coding agents (Claude, Codex and others), working through a
pipeline I designed and supervise. Each piece of work starts as a written specification; one
agent builds it; a separate agent that didn't write it reviews it; it runs through the test
suite against a throwaway Postgres; then it is merged. My job is mostly deciding what to build,
getting the specification right and making the calls the agents shouldn't make on their own. The repository conventions that make this workable
at this size are published as [corral](https://github.com/dnlrshv/corral).

For scale: about 98,000 lines of Python, 4,100+ tests and 23 database migrations.

The same discipline applies to the LLMs inside the product. Every model call is logged,
including failures and retries, with its cost and against a monthly budget. Prompts that
extract forecasts are measured on frozen gold sets labelled by several independent models
before they are trusted.

## Status

It has been running every day on a small home server since November 2026: collection,
extraction, search and briefs are in daily use. Regular scoring runs start in December 2026,
once enough forecasts have reached their horizon. It is a personal research tool, not a hosted
product, and the operations scripts assume macOS.

## Running it yourself

You need Python 3.12+, [uv](https://docs.astral.sh/uv/) and Postgres with pgvector.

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
`-m network`). The design documents start at
[docs/01-adjusted-view.md](docs/01-adjusted-view.md).

## Responsible use

Collectors pace requests per host, bound their retries and stop at bot challenges instead of
working around them; source discovery also honours robots.txt. Subscription sources are read
only through the operator's own logged-in session, for publications they pay for; those
article bodies are marked premium and withheld by default from every outward surface: API,
MCP, search, briefs and exports (`mi.core.redistribution`). Nothing here bypasses a paywall or
republishes content. Respect each publisher's terms of service.

## License

[Apache License 2.0](LICENSE).
