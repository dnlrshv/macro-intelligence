# Prime disclosure archive

Prime's newswire at `disclosure.1prime.ru` carries mandatory corporate filings
under Bank of Russia Regulation 714-P. The staged archive covers January 2021
through November 2026 and contains about 79,600 messages across 169 tickers.
Trading-bot's `ingestion/disclosure_prime.py` scraped the archive into daily UTC
parquet files in `/Volumes/mi-fast/trading-bot/disclosures_prime/parquet`.

```sh
mi import disclosures-prime /Volumes/mi-fast/trading-bot/disclosures_prime/parquet
mi import disclosures-prime /Volumes/mi-fast/trading-bot/disclosures_prime/parquet --since 2026-11-01 --until 2026-11-27
```

The date options select file dates inclusively. Rerun the command to resume.
Completed slices with matching digests are skipped, and failed slices can be
retried independently. Pass `--rescan` to reprocess completed slices.
The JSON output lists failed slices in `errors` as `<file name>: <ExceptionType>`.
The command exits with status 1 if any slice fails or any message is invalid.

MI stores one `disclosure` document per Prime message for the source
`disclosure_1prime`. Its external ID is `prime:<GUID>`, with surrounding
whitespace and braces removed and the GUID uppercased. A GUID repeated in a
later file during the same run counts as invalid. Once a document has been
imported, a copy from any other slice date also counts as invalid and leaves
the stored document untouched, even if the original slice falls outside the
selected date range or failed during a later run. Dual-class listings such as
SBER and SBERP share the document and both appear in its sorted `meta.tickers`.
This archive supplies titles only. Filing bodies require a later backfill.

Each new document is marked `backfill=true`, with `first_seen_at`,
`ingested_at` and `available_at` all set to the import run's start time.
`published_at` records Prime's publication instant in UTC to the second.
Historical research that uses the publication clock must explicitly select
`backfill=true` and use `published_at`. Prospective queries use
`available_at`, so the imported filings do not appear at past cutoffs.
