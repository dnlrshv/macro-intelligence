# Q5 training export

`mi dataset export` reads existing document, annotation and reaction stores. It does
not collect news, invoke models, build labels, update the database or fine-tune a model.
Python 3.12 and the existing `src/mi` package and uv environment are used.

## Run

Configure `MI_PG_DSN` through the normal service environment and `MI_DATA_ROOT` to the
marked, mounted ARCHIVE data root (normally
`/Volumes/mi-archive/market-intelligence`). The existing volume guard refuses internal
or unmounted storage. `MI_ALLOW_ANY_DATA_ROOT=1` is exclusively for tests; never set it
in the service environment. The existing heavy-work window policy also applies.

Supply **every frozen gold version** that must be excluded. Paths are relative to the
data root or absolute beneath it; symlink and traversal paths are refused. Frozen
YAML/JSONL inputs use the existing eval checksum verification. Missing, unfrozen or
corrupted gold inputs fail before database reads.

```sh
nice -n 15 uv run --python 3.12 mi dataset export \
  --frozen-gold eval/annotation-gold-v1.yaml \
  --frozen-gold eval/annotation-gold-v2.yaml \
  --test-fraction 0.2
```

Success prints JSON containing `directory` and `dataset_id`. Failures print a diagnostic
and exit 2. A deferred work window uses the existing CLI deferral convention.
There is no arbitrary output-path option. Output is private (directories 0700, files
0600) beneath `MI_DATA_ROOT/exports/dataset/v1/<dataset_id>/`:

| File | Contents |
|---|---|
| `dataset.jsonl` | One record per non-gold story, with `train`, `test` or `excluded` membership. |
| `dataset_card.json` | Seat/config identities, template and actual prompt hashes, effective date range, gold fingerprints, split counts, annotation timing, label coverage and missingness. |
| `manifest.json` | Contract/schema version, Alembic revision, record count, both file sizes and SHA-256 hashes, dataset ID. |

`dataset_id` is SHA-256 of the canonical manifest before adding its own ID. All JSON
uses sorted keys, compact UTF-8, UTC database timestamps and finite numbers. No export
wall clock enters the files. Identical snapshot contents, gold inputs and split policy
produce identical bytes and ID. New annotations, evaluations, document metadata, gold
versions, split fractions or schema revisions produce a new generation.

All DB reads share one `REPEATABLE READ`, `READ ONLY` transaction. Export publication
reuses `mi.db.export`'s exclusive lock, hidden staging directory, fsync and atomic
rename helpers. Readers see a complete generation; previous generations remain
unchanged. Interrupted runs leave only hidden partial directories, cleaned by the next
export under the lock. A repeat verifies existing files against freshly assembled
bytes and refuses corruption or symlinked generations/files. Retain old generations
while consumers reference their IDs; no automatic retention/deletion is performed.

## Record and provenance contract (v1)

`document` is the canonical training text and metadata. Its `annotations` list retains
every seat/config/prompt/schema attempt, including failed attempts and historical
content versions. Normalized entities retain resolved and unresolved identities,
verbatim quotes, offsets and text hashes. Each annotation includes its extraction-run
identity and provenance: provider, requested/resolved model, effort, CLI version,
template hash, actual prompt hash, input signature and immutable seat revision.

With `premium_bodies = "allow"`, each canonical document and secondary sighting includes
`license_class` and `full_text_access`. The license comes from the document's provenance or
the source registry for older rows. `premium_session` identifies text read through a stored
publisher session. A null `full_text_access` means the access method was unspecified. The
dataset card's `document_access` records the policy and counts both fields across all
exported sightings. The lower-level JSONL training export also writes both fields per row
in this mode. With `withhold`, the export uses its existing layout and excludes bodies
marked `premium_session`.

The record's `sightings` array retains other sightings and their text, metadata,
annotations and labels **as provenance, not additional training examples**. The canonical
sighting is earliest by `(split_at, document_id)`. One story creates exactly one JSONL
record. Textless sightings without triage records are omitted and counted (Q11a: see Textless
documents below); an unclustered document is its own
story. Historical annotation versions remain explicitly `current_revision=false`;
they never vote on current-text consensus. Q1a does not retain old text, so export never
pretends it can reconstruct that text.

Batch raw output and schema-validation diagnostics can contain gold documents or other
partitions. The export retains `run.raw_json_sha256` instead of copying `raw_json`.
Non-null annotation `error` and `data.error` become `error_sha256` for retained
attempts, including historical ones. Each fingerprint hashes the canonical JSON value, including
JSON string quoting for errors, so repeated diagnostics can be correlated with the
immutable DB originals.

**Per-document raw outputs (schema_version 2, Q11a).** The paid seats are teachers for a
future student model, so a retained attempt's per-document raw output is training data.
Whole-attempt discards and annotations that lost all emitted entities stay in the database
for audit. A provider failure may still carry an exportable per-document raw output.
An annotation's
`data.raw_output` (for a v1 success, the document's own item of its run's keyed batch reply,
marked `raw_output_source: "run.raw_json"`), the model text inside its `data.validation`
record, its entities' free-text `label_en`, and a triage record's `raw_output` and `reason` are
exported verbatim **only when every document the producing call saw is an exported document
of the same final split**. "The call saw" is the run's `document_ids` plus the documents the
call log references for the run's call ids (and, for a quote re-ask, its own calls), so a run
stored from part of a paid call still carries the whole call. "Final" is the split after the
outcome purge. A single-document call qualifies if its document is exportable. Calls that saw a gold,
withheld premium, textless, purged or other-partition document cross the boundary. Otherwise the raw output and the triage reason
become `*_sha256` fingerprints (the record carries `raw_output_withheld:
"producing_run_crosses_export_boundary"`), `label_en` becomes `label_en_sha256`, and the
validation record keeps an allowlist only (status, counts, drop reasons and indexes, re-anchor
methods and offsets, re-ask status, asked/fixed indexes and call ids) with one
`withheld_sha256` per part for dropped raw entities and their diagnostics, original and
re-asked quotes, and cleared surface text. Diagnostics (`error`)
and batch `raw_json` stay fingerprinted as before; an unkeyed run output (one not tied to the
document) stays a fingerprint too.

The parsed annotation of such a boundary-crossing call is model text too (Q11a Round 2: an
accepted `summary_en` copied a sentence found only in a gold batchmate). Its validated
categories, numbers, offsets and registry ids are kept (`event_type`, `is_new_information`,
`surprise`, entity `kind`, `direction`, `magnitude`, `sentiment`, `expected_horizon`,
`confidence`, `view_call`, `signal_type`, `target_masked`, `sector_code`, `resolved_target_id`, `target_id`); every model string
(the `summary_en` column and the parsed one, `label_en`, `measure`, `unresolved_text` and
`resolved_unresolved_text`, a `canonical_id` other than the registry id it resolved to, and the
`evidence_quote`, in the parsed entities and the `entities` rows) is kept only when it is the
document's own text (its title or clean text, compared case-folded under the validator's
whitespace/quote/dash normalization), else it becomes `<field>_sha256`; any other key becomes
one `withheld_sha256`. Such a record carries `model_text_withheld:
"producing_run_crosses_export_boundary"`, and the card's `distillation.model_text_withheld`
counts the records, summaries and entity-row strings withheld. A v1 entity's English rendering
of a Russian name is therefore a fingerprint in a mixed batch (schema v1 never checked
`unresolved_text` against the text); a single-partition call keeps everything.

Raw coverage is reported, not assumed: the card's `distillation.raw_outputs` counts annotation
attempts whose raw output is `included`, `withheld` (a boundary-crossing call) or
`unavailable` (`unavailable_by_reason`: `no_reply` for a provider failure that returned
nothing usable, `not_recorded` for an output nothing ties to the document), and
`triage_raw_outputs` does the same for triage decisions. The runner batches documents of
several partitions together (the split is only known at export time), so ordinary batched
calls land in `withheld`: complete raw coverage needs same-partition calls (see Open
questions in the Q11a report).

**Textless documents (Q11a).** A document without text has nothing to annotate, but its
zero-information pre-filter decision is a labelled negative for the triage student. A textless
document with triage records is exported (a record of its own, or a sighting of its story)
under the publisher/time partition the text documents set (their cutoff, and each publisher's
holdout membership exactly as `publisher_time_split` assigned it per document, before any
story is excluded: a story spanning publishers says nothing about them; an unknown publisher
is `excluded`); a textless sighting that disagrees with its story's partition is left out.
`textless_documents_with_triage` counts them; `missing_text_excluded` counts the textless
documents without triage records, which stay out.

Both `run.provenance` and `data.provenance` retain vetted metadata: seat/config/model
identities, template and prompt hashes, input signatures and document revisions,
request IDs, timing, token/attempt counts, status and batch membership. Free-form
diagnostics, options and provider extensions (including their keys and nested content)
are replaced together by `opaque_sha256` over the omitted mapping. This also applies
to successful annotations that carry shared batch provenance. Parsed per-document
payloads and evidence remain available. Database originals are unchanged; diagnosing
a failed response requires the immutable annotation/run IDs rather than exported text.

`reaction_labels` retains every stored document-revision/prospective/asset/horizon/
policy/calendar/vintage identity, return inputs, pinned policy/calendar and vintage
manifests, and complete ordered evaluation history. `evaluation` selects the latest
visible evaluation; absent evaluations stay null. Units (`fraction`/`bp`), maturity,
missing-data reasons and historical revision flags remain explicit. No missing value
is silently made zero. `outcome_end_at` comes from the pinned calendar's anchor + h
sessions, never calendar-day arithmetic.

Annotation `timing` is prospective only for current-revision, non-backfill annotations
whose annotation and run creation times precede or equal every available current
prospective label anchor. Without those anchors it is conservatively retrospective.
The card reports both strata. This export is a distillation dataset, not a predictive
grading report; retrospective teacher labels remain visible as such.

## Distillation data (schema_version 2)

The export is the training set for a future small student model (for example a LoRA on a
small open model) that learns (a) the worth-annotating triage and (b) direction and
confidence. Building that model is not part of the export. Per document:

- `triage`: every worth-annotating decision for the document (all revisions), skips included:
  the deterministic pre-filter (`stage: "prefilter"`, zero-information text) and every triage
  seat's decision (`stage: "llm"`: `worth_annotating`, `doc_class`, `reason`, `confidence`,
  the stored boilerplate/length `features`, seat and prompt identity, call ids, raw output as
  above, `current_revision`). The `role` field identifies `gate`, `audit` and `prefilter`
  decisions. `title_only` pre-filter records are labelled negatives. `awaiting_full_text`
  records a temporary hold. Train admission from the gate's current-revision triage-v4
  decisions and use audit-seat verdicts to measure agreement.
- `annotations` contains each eligible seat attempt. Prompt v2 through v4 attempts also include
  `data.validation` (entities kept, `dropped_entities` with reasons, re-anchored quotes with
  their original offsets, and the quote and target name repair outcomes), `data.raw_output`, and
  `data.selection` (the triage decisions behind the selection, `audit`, `overlap_sample`,
  `gold`, the seat's model `family`, `pair_with`: the other families present at selection,
  `via`; `recovered`/`reconstructed` when sync recovery stored it). Audit annotations are
  gate negatives selected for the 5% recall sample. V3 and v4 require a source-text name for every
  entity and encodes publication-dated views with `unspecified` horizon where appropriate.
  Entity rows export their current `target_id`, including resolutions backfilled after the
  attempt, and the parsed export reflects it as `resolved_target_id`.
- `overlap` (per document): `families` with a successful current-revision annotation,
  `cross_family` (at least two: cross-model agreement labels exist) and `sampled` (an attempt
  was selected as an overlap-sample or gold member). Computed from the stored annotations, never
  from sample membership; the card's `distillation.overlap` counts sampled documents still
  without a second family.
- `join_keys` on every annotation and triage record: `{document_id, content_version}`, which
  join to `reaction_labels` on `{document_id, document_revision}` (Q3c) to train direction and
  confidence against realised reactions. Use current-revision labels only.

Model-reported confidence is a label to be calibrated (against reactions and cross-model
agreement), not ground truth. The card's `distillation` block counts triage records by stage,
status, class and role, pre-filter reasons, annotation schema versions, annotation flags (audit, overlap, gold, validated, dropped entities),
included/withheld raw outputs and withheld model text (`model_text_withheld`), and restates the
join keys.

V4 entities carry `signal_type` and an optional `measure`. Older entities may lack
these fields. Target-keyed consumers must mask rows with `target_masked: true`, which
means the current `target_id` is null. An unresolved surface can still support
document-level analysis. Training exports and consensus exclude attempts flagged
`all_entities_dropped` and whole-attempt discards, including discards before entity
validation. Genuine empty annotations remain eligible. The card's
`distillation.annotations_excluded_all_entities_dropped` counts both exclusions.
Validation metadata includes calibration and `conflicting_calls` notes where applicable.
Triage v4 treats routine municipal utility disruptions and restorations, airport
restrictions, broker operational notices, and personality or lifestyle profiles as
negatives unless the lead establishes a material development.

## Equal-weight consensus (v1)

Consensus operates on successful annotations for the canonical sighting's current
content revision. One latest successful `(created_at, annotation_id)` annotation per
`(provider, seat)` votes, regardless of how many config/template revisions exist. Failed
attempts never displace a success. The immutable seat revision is the fallback seat
identity for legacy runs without a seat name. All attempts remain in provenance.

Categorical fields use the mode, with ties ordered lexically by string value (so False
precedes True, and -1 precedes 0/1). Surprise and numeric entity fields use arithmetic
means. Entity identity is `(kind, resolved target)` or `(kind, exact unresolved text)`.
When a v2 entity has only a model-supplied `canonical_id`, its export row keeps that ID
or its `canonical_id_sha256` under the model-text boundary above. Consensus groups those
votes by the ID's fingerprint and includes the ID if any contributing row can export it.
The annotation entity's `target_id` records whether the registry resolved the ID.
V4 consensus groups each target by signal type, measure and horizon so related calls
can retain distinct directions.
Repeated entity mentions first aggregate within each seat, then across participating
seats, so repeated mentions do not add weight. Absent entities abstain; `seat_count`
reports support. Evidence stays verbatim and attributed to annotation IDs. Summary text
comes from the first participating `(provider, seat)` in lexical order whose summary the
export kept (Q11a: a withheld summary is never selected; an entity whose surface text was
withheld groups by its fingerprint and carries `unresolved_text_sha256`). An empty panel
has null consensus. No gold accuracy or reaction outcome influences voting.

## Exclusions and split safeguards

Gold exclusion reuses `mi.eval.schema.exclude_gold_documents`, the same boundary used
by `export_training_jsonl`. Frozen document IDs, frozen story IDs and frozen-document
story IDs exclude every sighting. Gold document IDs are also joined to **current**
story clusters before filtering, covering gold frozen before clustering. Gold rows and
their story siblings are removed before split selection and before annotations/labels
are added to the export.

Publisher/time selection reuses `mi eval split`'s `publisher_time_split`: sorted source
slugs select held-out publishers; the requested fraction selects the time boundary.
`split_at = max(Q1a prospective_available_at, document.updated_at)` in UTC, so recovered
or revised content cannot enter a historical training period. Original publication,
ingestion, edit, forward and availability timestamps remain in document metadata.
The date-range field describes this effective split clock, not publication dates.

All sightings of a story must independently land in the same partition. Stories
spanning publishers/partitions or time crossovers are marked `excluded`. For training
stories, every current-revision reaction window must end strictly before UTC midnight
at the time boundary. A crossing or unknown endpoint excludes the entire story,
including sibling sightings; old-revision label provenance does not purge current
text. Missing labels create no future window. Too few publishers/dates or safeguards
leaving an empty training/test partition fail closed. There is no random fallback.

Consumers must select `split == "train"` for training, use `document` as input, and use
current-revision annotations/labels as targets. Excluded records and sighting text are
audit material. Do not concatenate provenance, reaction outcomes or holdout text into
model inputs. Label coverage/support counters describe all retained sightings and
label identities, including historical revisions; the card gives document denominators,
usable numeric counts, matured counts and independent missing-data reasons.

## Validation

The exporter reads the annotation and triage tables, including Q11b target backfills from migration 0022.
Tests assert the database revision equals the sole Alembic head. Focused acceptance tests are in
`tests/dataset/`; existing snapshot/crash, eval and guard regressions also run.

On host2 (`Macmini`), run serially at background priority. Tests use temporary guarded
roots and block external sockets; only the test Postgres connection is permitted.

```sh
export UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache
createdb -h localhost -p 55433 mi_q5_export_unique
export MI_TEST_PG_DSN="postgresql+psycopg://$USER@localhost:55433/mi_q5_export_unique"
export MI_ALLOW_ANY_DATA_ROOT=1
export MI_DATA_ROOT="$PWD/.ci-data"
nice -n 15 uv run --python 3.12 pytest tests/dataset tests/db/test_export.py \
  tests/db/test_export_crash.py tests/eval tests/core/test_guard.py
nice -n 15 uv run ruff check src/mi/dataset src/mi/db/export.py src/mi/cli.py tests/dataset
nice -n 15 uv run ruff format --check src/mi/dataset src/mi/db/export.py src/mi/cli.py tests/dataset
dropdb -h localhost -p 55433 mi_q5_export_unique
```

On host1, run only editing/git/touched-file lint locally; transfer test work to
host2/dev/host3/prod. Runtime exports remain under the guarded ARCHIVE root.
