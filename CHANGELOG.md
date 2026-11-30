# Changelog


## Unreleased

- Q11r: tighten actual comparator and government-yield evidence, recover allocation calls,
  normalize period-qualified measures, and add annotation prompt v5.4.

- Triage v8 tightens financing forwarding to local offering-specific cues and terms, records
  independent audit sample hits on forwarded rows, and refines news and feature classification.

- Q11o: recover wrapped allocation calls, add annotation prompt v5.3 attribution rules, and normalize measures.

- Recall-first actual evidence recognizes directional changes, comparisons and credit events,
  distinguishes opposite signs, and improves benchmark resolution. The annotation revalidate
  command previews saved attempts without model calls or writes, including failed and discarded
  attempts. Persistent replay is a follow-up for consistent immutable dataset snapshots.

- Triage v7 prioritizes specific financing and house calls, forwards financing terms after a gate
  no, adds targeted high-confidence negative audits, and handles continued TOCs while retaining
  the v6 renderer for archived recovery.

- Triage v6 detects multilingual PDF covers and front matter across a 40,000-character scan,
  records skip kinds, preserves Q11k replay, and refines classification and confidence guidance.
  The lead retains wrapped body openings, analyst calls, market tables and financing terms.
  TOC and glossary rows need structural evidence, and approval checks have a bounded cost.

- Triage v5 adds recall-first guidance, front-matter-aware leads, revision-keyed audit sampling,
  and read-only disagreement and negative-sample review. Trial exports pair audit and gate
  decisions regardless of execution order while preserving isolated runs and rescore format.
  Lead scanning handles long single-newline reports and checks title pages in linear time, including
  during recovery of archived requests.

- Annotation v5.2 prioritizes explicit allocations and uses one budget-guarded continuation
  for overflow. It checks realized evidence, normalizes and re-resolves allocation headings,
  preserves reporting periods, calibrates neutral and macro rows, and reports benchmark
  re-resolution per row.

- Annotation follow-ups narrow the equity debt-instrument guard, combine batch summary and
  quote repairs, preserve grounded signals when a truncated summary is dropped, and retain
  repair errors. Prompt v5.1 deduplicates registry IDs; FX inversion, measure synonyms and
  guarded triage export handling are corrected.

- PDF layout separates horizontal bar labels, compact callouts and aligned table labels;
  repeated gutters guide column order and region boundaries no longer slice words. Narrow
  gutters and sections below spanning text are handled on normal and bounded edge-heavy pages.
  Column detection counts distinct lines so justified prose stays together. Stacked charts and
  right-aligned chart labels stay separate from adjacent prose.
- Fresh paired triage trials run the current prompt on pinned eligible revisions and store
  isolated decision provenance for export and rescore without changing the production gate.

- Synchronous and batch annotation repair overlong summaries with one re-ask per affected
  document. If repair fails or cannot be sent, validation uses a recorded two-sentence
  truncation and preserves the other annotation fields for ordinary validation.

- Annotation prompt v5 clarifies signal semantics; conflict validation and registry resolution
  distinguish measures, instruments and FX conventions. Rescore reports signal-level direction
  denominators and failed request records separately.

- Q11e calibrates v4 annotation confidence, flags opposing security calls, repairs legacy
  identity aliases and incomplete quote offsets, and adds trial registry aliases and an FX
  direction convention. Recovery accepts previously logged v3/v4 requests.
- PDF parsing removes private-use glyph bullets and bounds layout by page count and content;
  timed-out reparses cannot create revisions. Offline rescore compares resolved signals by type and horizon, and
  preserves legacy entity ordinals.
- Triage v4 adds routine operational and profile negatives. Dataset export and consensus
  exclude whole-attempt discards and rows that lost every emitted entity.
- Q11f starts RSS premium time budgets on the first request, reports deferred premium jobs as
  skipped, and classifies driver-start failures under memory pressure without tripping the breaker.
  The driver lifecycle deadline is configurable.

- Q11c applies the owner's premium body redistribution policy across models, read surfaces,
  the prod feed and dataset exports. Host1 renders `allow`. Exports preserve access provenance.
- Paid annotation and LLM triage hold premium RSS teasers while full text is owed.
  `mi collect premium-backfill` queues existing summaries for a bounded night-window fetch.
  Full-text jobs complete at the article attempt cap, and holds account for stale sessions
  and source link filters.
- The headline prefilter accepts substantive bodies whose titles are taken from their opening text.

- Q11d ships annotation v4 with typed signals, signal-level deduplication, kind-compatible
  targets and one repair for invalid quotes or target names. Re-resolution can clear or
  correct previous IDs with an audit event. Dataset exports mask unresolved targets and
  exclude attempts that lose every emitted entity.
- PDF parsing keeps chart and table regions separate from prose. Stored PDFs can be
  previewed and re-parsed by source. Triage v3 tightens rationale and classification, and
  offline rescore reports registry overlap, signal agreement and final repair survival.

- Q11b adds a single configurable paid annotation gate, paired triage audits, and
  headline/teaser refetches through the existing collectors.
- Annotation v3 requires grounded target names, captures forecast and guidance directions,
  and records entity losses and per-document cost shares. V1 and v2 cells remain valid.
- Registry sync and coverage verify the deployed target version. Country, EU and OKVED2 targets
  are available to annotation and the dry-run-first `mi annotate re-resolve` backfill.
- Matched trial and trial-set commands support capped teacher comparisons. Dataset exports
  include triage roles and current resolved target IDs. Paid seats ship off.
