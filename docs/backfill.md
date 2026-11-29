# Historical backfill

The 2026-10-31 owner amendment replaces the former 200-PDF corpus gate with
machinery and a small verified seed manifest. Full backfill starts no earlier
than December; this change installs no recurring job. All raw files are stored
by the existing guarded BlobStore under `MI_DATA_ROOT/blobs`. Download
checkpoints, document metadata and coverage use the existing application DB.

## Seed contract

`src/mi/backfill/anchors.yaml` records `source`, `url`, expected `published_at`,
`license_class` and `status`, plus publisher, authors, document type, regions,
verification evidence and notes. `status` is `verified` or `unverified`.
`public` means public access in the existing license classification; it does
not grant redistribution rights. Institutional authors are used where the
publication is attributed to the institution.

The manifest distinguishes these acquisition routes:

- `document`: an exact public PDF reference with a verified publication date;
  only verified documents enter the downloader.
- `catalog`: a verified publisher archive or vintage landing page, for later
  resolution of exact dated documents. Catalogs are never crawled by the seed
  downloader. Their date may be null; no quarter-start date is invented.
- `export`: existing Crimson JSONL acquisition through the P1 importer.
  Availability of a local export remains unverified until an explicit file is
  supplied; a null URL represents this honestly.

Verification on 2026-10-31 used the publisher pages and their indexed PDF links
listed in each entry's `evidence`. The seed contains exact SNB, BoE and BoJ PDFs;
IMF WEO October 2024, OECD Economic Outlook, Fed, ECB and CBR discovery pages.
Three in-memory verification GETs returned HTTP 200, `application/pdf` and a
`%PDF-` header for the SNB (4,404,528 bytes), BoE (3,502,356 bytes) and BoJ
(1,625,321 bytes) references. No importer or scheduling command was invoked.
No paths or identifiers are expanded across years. The IMF report has a later
erratum, recorded in the seed notes. The CBR archive says the report series
ceased in February 2024. DB Research / Jim Reid remains tier 1 but unverified:
the public root returned 410 during this check, so no opaque PDF identifier,
publication date, named authorship or access rights are asserted.

Crimson Analytics remains tier 1 through the existing P1 source seeding. Use an
explicit verified local export with `mi import jsonl PATH --source crimsonanalytics`;
this never turns paid content into public content. Existing importer attribution,
license rules, `backfill=true`, and idempotency apply unchanged.

## Manual downloader and resume

After configuring `MI_PG_DSN` and a guarded `MI_DATA_ROOT`, a small manual fetch is:

```sh
mi backfill anchors --source snb --limit 1 --host-delay www.snb.ch=5
mi backfill coverage
```

`--manifest PATH` accepts another validated manifest. Without selection options,
`anchors` processes all verified document entries in the seed (currently three).
Unverified entries, catalogs and exports never trigger HTTP. A PDF URL serving
HTML or a sitemap fails without following its links. New seed sources have `enabled=false`,
so this command does not enroll them in daily foreground collection.

One serial PoliteClient is shared across the whole invocation. It spaces request
starts at least two seconds apart per hostname, including redirects and retries;
repeatable `--host-delay HOST=SECONDS` options can increase individual host
intervals. Different hosts have independent clocks. Run one manual downloader
at a time; clocks are per process, not a distributed host quota.

Each successful document gets a durable completion fingerprint in
`Document.meta.anchor_imports`, including the URL and expected metadata. On
restart, completed entries with present raw blobs make no HTTP request. Failed
or interrupted entries retry; metadata changes invalidate the checkpoint and
reuse HTTP validators when possible. A missing blob forces an unconditional
fetch. Resume is at document boundaries, not HTTP byte ranges. The content hash
reuses existing SHA-256 blob rows and files across URLs and sources; alias PDFs
within a source share their document and keep each completion fingerprint.

The read-only JSON coverage command reports actual captured backfill by
`source`, publication `year` and `region`. Missing dates and regions are explicit
`unknown` cells. Regions are memberships, so their counts can overlap. The
separate `seeds` inventory shows verification status and readiness; those
references are never counted as captured documents. Existing P1 Crimson exports
are included in captured coverage.

## Document time, revisions, story clusters and chunk backfill

Every document row separately records:

- `published_at`, `published_at_confidence` (`high`, `medium`, `low`, `unknown`),
  and explicit timezone provenance `published_at_tz` (`UTC`, `Europe/Moscow`,
  `naive_utc`, `date_only`, `date_only:<tz>`, or the raw offset);
- `first_seen_at` (earliest upstream discovery / first-collected time);
- `ingested_at` (when MI wrote or refreshed the document row);
- `available_at` (point-in-time retrieval gate; content recovered or imported
  today is never prospectively available in the past);
- `content_version` (`>= 1`), `edited_at`, `forward_origin_at` (Telegram
  forward-origin timestamp when present), and prior revision snapshots in
  `meta.revisions`;
- `story_cluster_id` (`sc1:<uuid>`), which groups cross-source reposts by
  normalized title and near-duplicate text fingerprint within a 48-hour window
  while keeping every source/document sighting row intact.

Unconfigured sources parse naive timestamps as UTC (`naive_utc`), while Russian
news/Telegram feeds (`tass`, `ria`, `interfax`, `rbc`, `kommersant`, `vedomosti`,
`moex`, `edisclosure`, or sources with `config.timezone = "MSK"` /
`Europe/Moscow`) interpret naive publisher timestamps in `Europe/Moscow`.
Date-only timestamps (`published_at_tz` starting with `date_only`) and
`low`/`unknown`-confidence timestamps anchor to the **next** trading session
open via `mi.core.doc_time.effective_availability` and `anchor_session_open`.

Legacy imports persist `available_at` at MI ingestion time; recovering or revising
text advances it to the later of its saved availability and the current MI import
time. Upstream discovery and edit times remain provenance. Search applies
`as_of` directly to this persisted gate. Only current text is stored, so a later
revision is excluded from searches before MI received it.

Apply migration `0009` with `mi db upgrade` to repair existing legacy rows whose
availability predates their saved `ingested_at`. The repair conservatively uses
the latest MI import, including metadata refreshes; rows predating `0008` use the
ingestion timestamp initialized by that migration. Other documents and already
later availability are preserved. Downgrading retains the repaired timestamps.

All collector and importer write paths (`WebCollector`, `RssCollector`,
`collect_email`, `import_jsonl`, `import_news_unified`, `import_anchors`, and
`import_legacy`) invoke the shared chunk synchronizer
(`mi.core.chunking.sync_document_chunks`) on every insert and content update so
`mi.retrieval.search` sees every document immediately. To backfill deterministic
chunks for any pre-existing unchunked documents:

```sh
mi backfill chunks
mi backfill chunks --source cbr
```

## Trading-bot `news_unified` RSS history import

Import trading-bot's raw RSS parquet archive (`data/raw/news_unified/*.parquet`,
copied or mounted read-only; `trading-bot` itself is never modified) with:

```sh
mi import news-unified /path/to/news_unified
mi import news-unified /path/to/news_unified --since 2026-11-01 --until 2026-11-12
mi import news-unified /path/to/news_unified --rescan
```

Behaviour and guarantees:

- **Schema support and blobs:** Reads the 10-column schema (`id`, `source`,
  `title`, `summary`, `article_body`, `url`, `published`, `published_ts_utc`,
  `raw_text`, `published_date`) as well as older 8/9-column historical files
  without `article_body` or `published_ts_utc`. Raw canonical HTML blobs are
  written through `BlobStore` under guarded `MI_DATA_ROOT/blobs/<sha[:2]>/<sha>`.
- **Source mapping:** Maps `source` names to existing `sources` rows (preserving
  non-stub `web` configs and `my_pick`), promotes `tier-*` stubs in place to
  `source_type='rss'`, and creates any missing RSS `sources` rows (`enabled=false`
  on archive-only creation) with tiers (`1..5` matching `source_tiers.yaml`),
  region/type tags, license classes, and `Europe/Moscow` timezone on Russian feeds.
- **Q1a time, revisions and story clusters:** Applies publisher timezone rules on
  naive timestamps (`Europe/Moscow` for Russian feeds), clamps out-of-bounds
  timestamps to `published_at=NULL` (`unknown`), sets `backfill=true` on new archive
  documents and `available_at` to MI ingestion time (never prospectively available
  in the past). Existing live documents retain their prospective status; summary-only
  archive rows preserve previously collected full text. Archive ingestion times are
  not treated as publisher edit timestamps. The importer
  records content updates in `meta.revisions` (`content_version` incremented),
  groups cross-source reposts via `story_cluster_id`, and synchronizes `chunks`.
- **Resumability via `BackfillRange`:** Checkpoints each `(source_id, day, day)`
  slice in `backfill_ranges`. Migration `0012` (following Telegram’s `0011`) adds
  `input_manifest`, recording a digest and external IDs for each normalized input file slice. Completed unchanged
  slices are skipped unless `--rescan` is passed. Equal-count rewrites, appended
  files, and failed/interrupted slices are processed. Supplementary batches retain
  cumulative unique IDs in `documents_seen`; each processed slice resets its timing
  to the current attempt. Documents and checkpoint completion commit atomically.
  Old checkpoints without manifests are validated once to establish their digests.

See [Prime disclosure archive import](disclosures-prime-import.md) for the staged 714-P filings.

## Listing backfills

`mi backfill ensure-listing-sources` seeds dedicated, disabled web sources that
regular collection and its daily scheduler exclude. It preserves existing rows.
Without an ISS fingerprint, the command seeds Interfax and PRIME and reports an
unseeded ISS source under `skipped_missing_pin`.

| Source | Kind and enumerator | Discovery and body |
| --- | --- | --- |
| `arch_interfax_business` | `listing`, `interfax_day` | One archive per Moscow calendar day and section. Follows `page_N` links and deduplicates news IDs across sections. Reads the article's `article[itemprop=articleBody]`. |
| `arch_prime_articles` | `archive`, `prime_sitemap` | Calendar-month sitemap through WebCollector. Uses `.article__body` and the publisher's `article:tag` and `analytics:tags` metadata. The date range uses the article's publication date in Moscow. |
| `arch_moex_iss_sitenews` | `listing`, `iss_sitenews` | Binary-searches the 50-row ISS offset pages for the effective start day, then walks pages toward the end of the requested range. Reads HTML text from the detail JSON's `content.body`. Naive timestamps are Moscow time, with second precision. |

`sources.config.backfill` accepts the following keys. Each source has an
inclusive `min_date` in `YYYY-MM-DD` (default `2015-01-01`). Scheduling rejects
starts before the later of that date and the global `2015-01-01` floor.

| Key | Value |
| --- | --- |
| `kind` | `archive` (default) or `listing`. |
| `enumerator` | `interfax_day` or `iss_sitenews` for listings. PRIME uses the `prime_sitemap` archive profile. |
| `params.section` | Interfax section or list of sections. Defaults to `business`. An empty string selects Interfax's site-wide archive. |
| `filter.categories` | Optional list of exact listing rubric names to keep before fetching articles. |
| `fetch_article` | `always` (default for Interfax), `if_no_body`, or `never` for the HTML article fetch. ISS uses `never` and fetches the JSON detail for each item. |
| `store_locked_body` | Defaults to `true`. When false, a locked item uses its title and lead for document text. |
| `host_min_interval_seconds` | Minimum interval per hostname, default `3.0`, plus uniform jitter of 0–1 second. Applies to listings and the PRIME archive profile. |
| `archive_url_template` or `sitemap_url` | For archives, `{date_from}` and `{date_to}` render as ISO dates. `{date_from_compact}` and `{date_to_compact}` render as `YYYYMMDD`. PRIME sets `article_body_selector` to `.article__body`. |

For ISS, the operator places the **Russian Trusted Root CA** PEM at
`MI_DATA_ROOT/tls_ca/russian_trusted_root_ca.pem`, using the existing
[`tls_trust` loader](04-collector-access-modes.md#tls-trust-pins). Verify the root
certificate's SHA-256 fingerprint against a trusted source and provide it at
seeding time. The pin applies only to `iss.moex.com`. Use `--set-iss-pin` to
replace the fingerprint on an existing, disabled ISS archive source with no live
documents. The command reports `pin_updated`. Passing `--iss-ca-sha256` again on
an existing row reports that the option was ignored. A missing or mismatched pin
or bundle fails before any request. The owner approved use of the public ISS
API despite its robots exclusion.

```sh
mi backfill ensure-listing-sources --iss-ca-sha256 '<verified SHA-256>'
mi backfill ensure-listing-sources --set-iss-pin '<new verified SHA-256>'
mi backfill schedule arch_interfax_business --from 2015-01-01 --to 2015-03-31 --spare-quota
mi backfill work --source arch_interfax_business --spare-quota
mi ops run-now backfill.listing --source arch_interfax_business --spare-quota
```

`schedule` splits the inclusive dates into monthly jobs. `work` processes both
job kinds, and `--source` limits it to a single slug. `mi ops run-now` supports
`backfill.work`, `backfill.listing`, and `backfill.archive` for the one-invocation
night-window override. All still require `--spare-quota`. Source seeding,
scheduling and work report JSON.

Listings checkpoint each `(source_id, day, day)` in `backfill_ranges`. The
`input_manifest.listing_v1` entry contains a digest of sorted listing IDs and
the last committed ID. It includes a `skipped` list with each failed item's ID,
URL, reason and HTTP status when available. ISS re-seeks the unfinished day and
uses that ID to resume as new notices arrive at the head of the feed. Documents
and their item checkpoints commit together. A window cutoff defers the job and
the next visit starts at the first unfinished day. Add `--rescan` to the original
`schedule` command to check a completed range again. When the listing IDs and
category selection match, a rescan retries only previously skipped items. An
ordinary resume carries the skip records forward. PRIME checkpoints its URL
frontier by source and range configuration in `web_frontier`. Once the frontier
drains, a range with only item failures completes with up to 50 entries in
`input_manifest.errors` and the total in `input_manifest.error_count`. Catalog
failures that do not stop the source retry with queue backoff.

Interfax minute and ISS second timestamps have high confidence. A date-only
listing uses the article's publication metadata. When precise listing and
article values differ by more than five minutes, the article timestamp wins and
the listing value is retained for audit in `meta.listing_published_at`. The
article HTML, or ISS detail JSON, is the document's raw blob. The listing page's
SHA-256 is in `meta.listing_blob_sha`. When an article or detail is unavailable,
a listing with a title and publication time yields a title-only document using
the listing blob and `meta.article_unavailable=true`. New documents set
`backfill=true` and `first_seen_at = ingested_at = available_at` from a clock read
inside each document's write transaction. That same reading bounds publication
timestamps. Revisions preserve first-seen time and advance availability on
content changes.

The listing and PRIME jobs share one paced HTTP client per worker process, with
a source lock and a lease heartbeat. Walk-level delays are 60 and 120 seconds
for transport and retryable HTTP errors. For 429 or 503, the client honors
`Retry-After` up to 15 minutes. If the wait cannot fit in the remaining lifecycle
time, the worker defers the range. HTTP 403, an Interfax listing-page 404, a bot
challenge or CAPTCHA, a 429 with an excessive `Retry-After`, or exhausted catalog
retries stop the source. A TLS certificate verification failure stops it
immediately with reason `tls_verify`. The active range is failed with
`input_manifest.listing_stop` and a queue error, and other source jobs stay
parked. Rerun the original `schedule` range with `--resume-stopped --spare-quota`
after resolving the stop reason.

Estimated request budgets for 2015-01-01 through 2026-11-27, at 3.2 seconds per
request, serial per publisher. Elapsed calendar time also depends on how many
hours the work window opens each day.

| Source | Discovery requests | Full-text requests | Serial time |
| --- | ---: | ---: | ---: |
| Interfax business | 4,400 | 215,000 | ≈ 8 days |
| PRIME sitemap | 143 | 700,000 | ≈ 26 days |
| ISS sitenews | 1,200 plus binary searches at range boundaries | 58,000 | ≈ 2.2 days |

## Existing archive and extraction safeguards

The archive range queue, health/progress projection, date filtering, and
night/spare-quota gates remain in place. Archive jobs remain at priority -100
and now receive 200 attempts under the owner limit rule. No scheduling command
was run for this amendment. Foreground workers cannot lease archive jobs without
explicit backfill permission. Backfill extraction remains restricted to spare
overnight capacity. Backfill documents reject LLM-inferred horizons; prospective
`made_at` must be close to publication, and retrospective sightings cannot create
first instances. Document text remains untrusted input to extraction workers.

Offline regressions in `tests/backfill` cover manifest fields/statuses/source
coverage, interruption and failure recovery, per-host pacing across sources,
redirects and retries, SHA-256 reuse, missing-file repair, captured coverage,
P1 Crimson integration and the existing archive/hindsight gates. Collector and
extraction suites exercise the shared HTTP and hindsight code as well.
