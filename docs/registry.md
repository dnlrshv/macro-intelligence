# Russian target registry runbook (Q2b)

The canonical IDs and issuer/security distinctions live in `registry/targets.yaml`.
MOEX instrument symbols and dated ticker aliases live in
`registry/moex_securities.csv`; all provider series bindings, including MOEX, live in
`registry/series_bindings.yaml` plus the CSV-derived MOEX rows. A symbol change keeps
the canonical target stable and closes the old binding on its last valid day.

The checked-in CSV is refreshed from MOEX ISS public reference endpoints by
`mi registry refresh-moex`. The builder reads
`/iss/engines/stock/markets/shares/securities.json` using `limit` and `start`, retries
transient HTTP/JSON errors with bounded exponential backoff, filters the endpoint's
`SECTYPE` values to common shares, preferred shares, and depositary receipts, and
deduplicates securities that appear on multiple boards. It advances pagination using
raw page size (before filtering) and stops if an endpoint returns a repeated page.
On 2026-11-14, the endpoint returned 770 board-level rows representing 261 distinct
equity securities. The endpoint contains current securities only. Historical records
that are absent from that snapshot, including DSKY, HHRU, and QIWI, are retained as
dated entries in the checked-in CSV alongside YNDX, TCSG, and POLY. Refresh merges the
current response with the checked-in rows, preserving the curated history and aliases.
Fresh `--output` files use the tracked CSV as their curated baseline. Refresh normalizes
ISS `A`/`N` statuses to `active`/`not_traded`, updates live status changes, and retains
reviewed rename/delisting statuses and closed binding dates.
The coverage command reports the actual CSV totals and prints each required rename
binding's target, status, and dates.
The index, FX, and OFZ benchmark records are maintained in target YAML and bindings.
MOEX documents ISS as its HTTP interface for market data and security descriptions.
Refreshes are an explicit maintainer action; normal registry sync uses the checked-in
file and makes no network calls. Refresh writes to the tracked CSV by default; an
alternate output must resolve inside the guarded `MI_DATA_ROOT`. Tests inject an offline
fixture provider.

## Deploy / sync

1. Review the CSV diff and verify that renamed symbols retain their canonical target ID
   and non-overlapping validity dates.
2. Run `mi registry coverage`. Acceptance requires all of YNDX, YDEX, TCSG, T, and POLY
   to be present; the report prints the checked-in CSV total, open-binding
   total, dated/delisted totals, and the details for all five required symbols.
3. Run `mi registry sync` against the configured Postgres database. Sync is idempotent.
4. Run `mi registry review` to surface recurring unresolved names. Unknown or ambiguous
   names stay unlinked until the registry is reviewed; do not auto-create targets.

Resolver behavior supports exact canonical IDs, dated MOEX symbols, registered aliases,
Russian inflections, transliteration, and common Cyrillic/Latin lookalikes. When a name
matches multiple targets, including issuer and security levels, it remains unresolved.
`record_unmapped` accepts the entity kinds used by annotations as well as people and
institutions. No schema change is needed: `unmapped_entities.entity_kind` is text with a
composite unique key, so the Q2b contract reuses the existing migration chain.

## Acceptance

- Unit coverage: builder endpoint/pagination and CSV round trip pass with fixture data and
  no network access.
- Database coverage: registry sync loads dated bindings; point-in-time YNDX/TCSG/POLY
  lookups resolve to canonical targets only within their validity; Russian aliases resolve
  uniquely; ambiguous and unknown strings remain unresolved.
- Migration coverage: the migration test reports exactly one Alembic head.
- Runtime storage: registry sync reads checked-in files and writes to Postgres only; it
  creates no cache, download, or scratch files. ISS refresh output is the explicitly
  maintained source CSV, not runtime market data.

## Historical corrections and name levels

`FIVE` and `X5` use canonical target `EQ.MOEX.X5`; `HHRU` and `HEAD` use
`EQ.MOEX.HEAD`. Binding dates describe availability for trading, including suspension
gaps. FIVE ends on 2024-04-04, before its suspension on 2024-04-05; X5 starts on
2025-01-09. HEAD starts on 2024-09-26, when settlement restrictions were lifted.
The reviewed corrections fixture records the source notices and identifiers:
[`moex_reviewed_corrections.json`](../tests/registry/fixtures/moex_reviewed_corrections.json).
Sources include [MOEX's FIVE suspension notice](https://www.moex.com/n68669),
[HEAD settlement restrictions](https://www.moex.com/n73195),
[X5's share details](https://www.x5.ru/ru/investors/shares/), and
[MOEX's POLY identifier notice](https://www.moex.com/n67677).

Sync repairs CSV-owned bindings in databases seeded before these corrections, including
changed canonical targets and start dates. It retains old target IDs for existing
references, marks superseded identities in metadata, and excludes their names from new
matches. Explicit canonical-ID lookups remain available.

For a typed common/preferred pair (`SBER`/`SBERP`, for example), unqualified company
names and shortnames belong to a shared `.ISSUER` identity. Qualified ordinary/preferred
names and explicit tickers identify securities. This rule is applied on sync, so a
refresh cannot reintroduce a bare company alias on the ordinary share. Every historical
row contributes its full name and shortname to the appropriate identity's aliases.

An exact exchange-spelled ticker such as `SBER` explicitly selects the security;
`kind="issuer"` still considers issuer aliases. Mixed-case `Sber` remains ambiguous
without a kind, while native company names `Сбер` and `Сбера` resolve at issuer level.
Undated names require an open MOEX binding; dated names and exact display names require
a binding valid on that date. Non-MOEX targets keep their existing lookup behavior.

## Final escalation corrections (2026-11-14)

MOEX's [September Solidcore notice](https://www.moex.com/n72454) identifies the
security as **POLY**, ISIN **JE00B6T5S470**, through 2024-09-25 (T0/Z0; the
last T+1 order-book day was 2024-09-23). The issuer changed its name from Polymetal
to Solidcore; this was not a MOEX ticker change to SOLID. The fabricated SOLID row
and unrelated ISIN were removed. Solidcore and Polymetal names remain aliases of
`EQ.MOEX.POLY`. This corrects the original task's POLY-to-SOLID example.

YNDX ends on 2024-07-09: [MOEX terminated trading from July 10](https://www.moex.com/n69473?nt=0).
YDEX starts on 2024-07-24, [the announced first trading day](https://www.moex.com/n71076).
These inclusive windows cover permitted trading modes, not just the order book
(YNDX's planned last order-book day was June 14). Names and annotations also stay
unresolved during the gap.

TCSG has two non-overlapping CSV rows under the same canonical `EQ.MOEX.T`:
GDR **US87238U2033** from 2019-10-28 through 2024-02-19, and ordinary share
**RU000A107UL4** from 2024-03-18 through 2024-11-27. Sources are MOEX's
[settlement restrictions](https://www.moex.com/n67373?nt=0),
[February 27 identity conversion](https://www.moex.com/n67851), and
[March 18 trading start](https://www.moex.com/n68303?nt=101).
Conversion and trading availability are different dates. CSV reading rejects
reversed or overlapping windows, refresh preserves all earlier windows, and target
metadata retains each window's ISIN/type in `moex_history`. Coverage shows the
latest window for each required symbol. Sync reconciles the complete CSV-owned
window set, including withdrawn symbols, while retaining manual bindings.

Refresh adds previous full names and shortnames to aliases when labels change, so
subsequent sync retains historical name resolution. Annotation display names use
the same ambiguity checks as registered aliases; a display-name-versus-alias
collision stays unresolved. Exact canonical IDs remain explicit lookups.


Country targets use ISO 3166-1 alpha-2 IDs with EU as a separate bloc. The tracked OKVED2
taxonomy adds sections A–U and their two-digit divisions. An OKVED2 class such as
`OKVED2:63.11` resolves to `OKVED2:63`. The registry also records the fingerprint of the target
files used by each sync. Run `mi registry coverage` against the deployed database to verify
the currently checked-out files have been loaded.

[ISO 3166 country codes](https://www.iso.org/iso-3166-country-codes.html) ·
[Rosstat OKVED2 classifier](https://rosstat.gov.ru/classification)
