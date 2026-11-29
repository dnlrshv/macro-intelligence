# Trading-bot feed v1 (Q7, MI side)

MI owns Russian RSS, Telegram and e-disclosure documents and their annotation/scoring.
This read-only export is the consumer contract. There is no new network service, no
trading-bot client in this change, and no reverse data flow. The existing source registry,
document/blob/dedup/revision model, Q2a append-only annotations and Q1d disclosure scores
remain authoritative. Exporting never collects, calls a model, scores or changes a DB row.

## Snapshot layout and version

```text
MI_DATA_ROOT/exports/tb-feed/v1/YYYY-MM-DD/<digest>/
    manifest.json
    documents.parquet
    annotations.parquet
    annotation_entities.parquet
    disclosure_scores.parquet
    stories.parquet
    changes.parquet                 # only when --since was supplied
```

Each generation contains **full**, independently usable, zstd Parquet tables, including
typed empty tables. Copy the whole generation, rather than just its delta. The day is the
UTC date of the inclusive `as_of` cutoff, not the document publication date. The snapshot
includes all eligible current documents through that cutoff; it is not a one-day partition.
Eligibility: Russian language (`ru`/`ru-*`), registry region RU/russia or the registry's
`russian_feed` flag, and either a news/disclosure document or an RSS/Telegram/e-disclosure
source. Disabled sources' already collected documents remain eligible. US/global-only
documents are excluded. Explicit source config and credentials are never exported.

The manifest identifies `contract="mi.tb-feed"`, `schema_version=1`, `complete=true`,
`day`, UTC `as_of`, the single `alembic_revision`, and each required table's filename,
row count, byte size and SHA-256. Optional `delta` records the same integrity metadata
plus `base_watermark`. A watermark is `v1:YYYY-MM-DD:<digest>`; the digest is the SHA-256
of the canonical UTF-8 JSON manifest with the `watermark` key omitted (sorted keys,
no spaces, non-ASCII retained). Both the generation directory and watermark use this
digest. This also checks manifest integrity. Hashes detect corruption; authenticity
comes from private, authenticated transport and restricted filesystem access.

Breaking envelope, payload or availability-policy changes require v2 and separate paths.
Additive optional payload fields may appear in v1; consumers must ignore unknown keys.
Annotation `schema_version` and scorer versions are independently preserved. Q7 adds no
DB migration. Each export records the database's current Alembic revision in
`alembic_revision`; the migration graph must retain exactly one head.

## Schema

Every full-table row has this stable envelope:

| Column | Parquet type | Meaning |
|---|---|---|
| `id` | non-null string | Stable MI row ID; story-cluster ID for stories |
| `document_id` | nullable string | Stable MI document UUID; null for stories |
| `content_version` | nullable int32 | Current document revision; null for stories |
| `available_at` | non-null timestamp(us, UTC) | Effective knowledge time of this exported row |
| `payload` | non-null large_string | UTF-8 JSON of original stored data and provenance |

UUIDs and enums in JSON are strings; timestamps are offset-aware ISO UTC strings, lists
are arrays and null stays null. The payload contains the existing model's stored fields,
with the document's generated `tsv` omitted. Consumers should use the envelope for PIT
filtering and joins. Payload `available_at` is the original MI stored timestamp, which
can be earlier than the envelope's conservative effective timestamp.

| Table | Payload and identity |
|---|---|
| `documents` | `id`, `source_id`, `blob_sha`, `url`, `title`, `lang`, `authors`, `doc_type`, `clean_text`, `text_sha256`, `story_cluster_id`, `content_version`, `published_at`, `published_at_confidence`, `published_at_tz`, `first_seen_at`, `ingested_at`, stored `available_at`, `edited_at`, `forward_origin_at`, `backfill`, `meta`, `created_at`, `updated_at`. Added `source` contains registry `id`, `slug`, `name`, `url`, `source_type`, `region_tags`, `tier`, `license_class`; `anchors_next_session_open` comes from Q1a. |
| `annotations` | Original append-only row: `id`, `extraction_run_id`, `document_id`, `content_version`, `input_signature`, `seat_revision`, `template_sha`, annotation `schema_version`, `effort`, `requested_model`, `resolved_model`, `cli_version`, `ok`, `status`, `event_type`, `is_new_information`, `surprise`, `summary_en`, `error`, `data`, `created_at`. `data` preserves the parsed annotation, identity and provenance; failed/discarded attempts retain their status/error and cannot be treated as successful scores. Added `run` contains `id`, `task`, `provider`, `mode`, `model`, `prompt_sha`, `schema_version`, `provenance`, `created_at` from `extraction_runs(task='annotation')`. Whole batch `raw_json` is excluded because it may contain unrelated documents. |
| `annotation_entities` | Original entity `id`, `annotation_id`, `document_id`, `extraction_run_id`, `ordinal`, `kind`, `target_id`, `unresolved_text`, `direction`, `magnitude`, `sentiment`, `expected_horizon`, `confidence`, `evidence_quote`, `char_start`, `char_end`, `text_sha256`, `created_at`. Unresolved entities remain unresolved. |
| `disclosure_scores` | Original `id`, `document_id`, `filing_key`, `ticker`, `emitent_id`, `issuer_text`, `target_id`, `unresolved_target_text`, `institution_id`, `filing_type`, `event_type`, `sentiment`, `direction`, `is_neutral`, `dividend_recommendation`, `rule_source`, `matched_rule`, `scorer`, `scorer_version`, `input_signature`, `data`, `created_at`. `data` retains raw title, summary, body, URLs and rule/registry provenance. Scores are copied without recalculation. Multiple scorer versions stay separate. |
| `stories` | One row per `story_cluster_id`, with sorted `sightings` (`document_id`, `content_version`, effective `available_at`) and `first_available_at`. Unclustered documents get `document:<UUID>` as their singleton story key. |

Raw document text is included, so offline readers need neither the MI DB nor the blob
volume. `blob_sha` preserves original content-addressed identity; original binary
attachments/HTML blobs are not bundled. Relevant revision hashes and timestamps stay in
`meta.revisions` and the document time fields. Each sighting is retained for parity and
provenance; `stories` supplies the per-story grouping for consumers that collapse reposts.
Do not sum every repost or average unrelated model seats implicitly.

## Point-in-time semantics

Publication time, confidence and publisher timezone are distinct from upstream
`first_seen_at`, MI `ingested_at` and effective knowledge. Q1a's
`effective_availability(...).prospective_available_at` bounds a document by stored
availability, first seen, ingestion and edit time. The feed additionally bounds its
current payload by document creation/update, source metadata update and retained
revision `superseded_at` times. This deliberately conservative policy prevents newly
recovered text or changed metadata from becoming prospectively available in the past.

An annotation's effective availability is the maximum of the document bound, annotation
creation and extraction-run creation. Only annotations for the current `content_version`
are exposed. Entities inherit that bound plus their own creation time. Failed annotation
attempts are kept as diagnostics. A disclosure score must match the existing Q1d
`compute_disclosure_input_signature` for the current title/summary/body/filing-type and
its own scorer/version; its bound also includes score creation. Old scores for replaced
text are excluded. The feed never moves score/annotation creation back to publication.

Every row must satisfy envelope `available_at <= as_of`. Consumers applying an earlier
knowledge cutoff must also filter the envelope, never only `published_at`. A story
index row describes all its listed sightings and is available at their maximum;
`first_available_at` describes only the earliest sighting. Low-confidence/date-only
publication retains Q1a's next-session-open flag. Trading-session anchoring requires the
consumer's versioned calendar; the feed does not invent a market open.

The DB read is a single REPEATABLE READ, READ ONLY transaction. `complete` means all
eligible rows **visible in that DB snapshot**, not proof that every publisher collected
successfully. Check MI's existing source coverage/health before delivery. A transaction
that commits after the DB snapshot appears in the next export even if its timestamps
are old. Existing document revisions do not store all former text inline: a historical
`as_of` rebuild excludes a current revision learned later instead of fabricating old
text. Retained daily generations are the authoritative historical replay artifacts.

## Incremental watermark protocol

1. Bootstrap from a verified full generation and persist its manifest `watermark` with
   the locally installed state.
2. Run `mi tb-feed export --since 'v1:YYYY-MM-DD:<digest>'`. The exporter verifies that
   retained base, scans the current DB snapshot and compares full states by `(table,id)`.
   There is no timestamp-only cursor: equal timestamps, backdated imports, late commits,
   text revisions and metadata-only changes are all detected without pagination gaps.
3. `changes.parquet` uses the envelope plus non-null string `table` and `operation`
   (`upsert` or `delete`). `payload` alone becomes nullable: it is null for deletes.
   Upserts carry the full new row; delete rows retain the old identity/version and use
   this snapshot's `as_of` as their retraction time. This includes removal of stale
   annotations/entities/scores after a document revision or an eligibility change.
4. `read_changes(directory, since=checkpoint)` refuses a different base watermark.
   Apply all changes in a local transaction, upserting/deleting by `(table,id)`, then
   atomically advance to the target manifest watermark. Replaying the same batch by
   key is idempotent. Unchanged rows generate no delta; ties generate distinct keys.
   Row/file order is deterministic but is not a temporal ordering contract.
5. Missing/corrupt bases, mismatched consumer checkpoints or an attempted cutoff rewind
   are explicit errors. Bootstrap from the target's complete full tables instead.
   Keep base generations until consumers have acknowledged advancing. Nothing is pruned
   automatically. No append-only annotation or score is changed in MI by a retraction.

Python offline interfaces: `mi.tb_feed.snapshot.verify_snapshot(Path(...))`,
`read_snapshot(Path(...))` and `read_changes(Path(...), since=...)`. They require local
files only; returned payloads remain JSON strings. Snapshots contain one row per key.
File checksums, physical schema, counts, unique keys, future availability and delta
operations are checked before returning any data.

## Daily delivery, recovery and fail-soft preparation

Use the normal pinned environment from [operations](ops.md). All generated files,
logs, transport staging and caches belong under guarded `MI_DATA_ROOT` on external
storage (or test temp directories). Runtime volume checks stay enabled. Export root
and generation directories are private (0700); payloads/manifests are 0600.

```sh
uv run mi tb-feed export
uv run mi tb-feed export --since 'v1:2026-11-13:<digest>'
uv run mi tb-feed verify "$MI_DATA_ROOT/exports/tb-feed/v1/2026-11-14/<digest>" --day 2026-11-14
```

Schedule export and private authenticated copy **before prod's 01:00 prep** in the
production timezone. Choose the UTC snapshot day explicitly across timezone/daylight
saving boundaries. The generic 03:00 backup export is a separate surface and is too
late for same-night 01:00 prep. The MI export command returns JSON containing the exact
generation directory and watermark; the copy job must use those values. A rerun creates
another immutable generation or reuses an identical one. It never overwrites a retained
checkpoint. The shared `mi.db.export` lock/staging/fsync/rename lifecycle publishes a
complete directory atomically; failed runs leave existing generations usable. The next
run removes killed hidden staging directories under that day's export lock.

Copy a generation into a hidden directory on prod's external data volume using the
existing private/Tailnet authenticated transport. Verify it there, including the expected
day, then atomically rename it into the local snapshot cache and advance a local pointer.
Transport, scheduling, alerts and feature consumption on trading-bot are the separate
client task. No public endpoint or unauthenticated share is permitted.

**Fail-soft contract:** at 01:00 prod uses its already synced local snapshot, with no
live MI dependency. A missing day, invalid/incomplete copy or unsupported version means
the affected day's news and disclosure features are **empty** and an **alert** is sent
through the existing prod alert path. Prep **never fails** because the feed is unavailable.
Keep the last verified snapshot for recovery/history; never relabel stale data as a fresh
day. An export/verify nonzero exit belongs to the delivery monitor, not an unhandled prep
exception. Valid empty tables are distinct from an unavailable or corrupt snapshot.

On failure: check mounts/data-root guard, free space, DB and source coverage; rerun export,
verify, recopy, then verify on prod. Do not delete the prior good generation or bypass the
guard. For a missing incremental base, ship the current full generation and reset the
consumer checkpoint only with that complete state. Use `--as-of` (timezone required) for
diagnostic historical cutoffs, remembering the revision-history limitation above.

## Q6 count and PIT parity gate

Before any later client switch, compare overlapping publication dates against authorized
archived `news_unified` and `disclosures` Parquet supplied under the data root. No command
here reads a trading-bot checkout or calls a live bot service. The legacy export owner
normalizes reference data to exactly these Parquet columns:

| Column | Type | Preparation |
|---|---|---|
| `kind` | string | `news` or `disclosure` |
| `key` | string | News: original `news_unified.id`, retained as MI `meta.external_id`. Disclosures: original per-ticker article ID, retained in `meta.legacy_article_ids_by_ticker`. Missing mappings must be investigated, never guessed. |
| `day` | date32 | UTC publication date, normalized from the original publication timestamp using the publisher timezone provenance (MSK for naive Russian feeds); date-only values retain their calendar date. |
| `available_at` | timestamp(us, UTC) | Original legacy effective availability. Preserve first-seen/ingestion knowledge bounds; do not substitute an earlier publication time just to pass. |

Restrict the supplied reference to the agreed Russian source universe and overlap.
News rows are counted per original sighting; disclosures per ticker/article, since one
MI filing can represent several ticker rows. Story counts should additionally be reviewed
from `stories.parquet`, separately from raw-sighting parity. Telegram/native items absent
from legacy archives are explicit extras to investigate. Missing IDs, undated documents,
duplicate keys and empty reference overlap block the gate; equal aggregate counts alone
do not establish parity. Undated MI documents cannot safely be assigned to the overlap
and are reported for investigation.

```sh
uv run mi tb-feed parity \
  "$MI_DATA_ROOT/exports/tb-feed/v1/2026-11-14/<digest>" \
  "$MI_DATA_ROOT/parity/legacy-normalized.parquet" \
  --start 2026-07-01 --end 2026-07-23
```

The JSON report contains each `(kind,day)`'s MI and legacy counts, missing/extra keys,
and `later_available` keys where MI's **effective envelope timestamp is later than the
old timestamp**. Exit 0 means counts and identities match and all matched MI timestamps
are no later than legacy; exit 1 means failed parity; exit 2 means invalid input. Save the
report beneath the data root and review every discrepancy before any consumer cutover.
Backfills ingested today will often fail the timestamp gate correctly: do not backdate
them to force parity. Reconcile provenance or postpone the switch and retain prospective
daily artifacts. Real production parity is an operational gate, not claimed by synthetic
tests or this MI-only implementation.
