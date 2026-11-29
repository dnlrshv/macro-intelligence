# Document extraction

`mi.extraction` uses `mi.llm` for two queue-backed passes. Triage covers every
stored document, including empty and unpublished documents. It records summary,
key points, document type, region/sector/asset tags, and `has_forecasts`.
Extraction runs only against the latest forecast-positive triage for the current
text and metadata. A positive triage can still yield zero forecasts.

```sh
export UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache
# Set MI_PG_DSN and MI_DATA_ROOT for the deployment first.
uv run mi db upgrade
uv run mi extract triage --limit 100
uv run mi extract forecasts --limit 100 --window-days 7
```

Both commands enqueue eligible documents and lease up to `--limit` jobs. They
return JSON counts for enqueued, completed, skipped and failed jobs. The exit
status is 1 when any job fails. Forecast-level evidence rejections are recorded
inside a successfully completed extraction; they do not turn the job into a
provider failure. Successful jobs contain their `extraction_result_id`.

Default routing uses Codex `gpt-6-luna` for task `triage` and `gpt-6.1-sol` for
`extraction`; override with `MI_LLM_ROUTING`. Every batch goes through
`mi.llm.complete_batched`, with preflight before each call and 5–15 documents
whenever enough work is available. Small final batches are supported. The
worker uses eight-hour leases and 200 attempts, with the queue's normal retry
backoff. Each successful batch is saved before starting the next batch.

Repeated default commands are idempotent. Changes to document text or relevant
metadata create a new input signature. Use `--reextract` to append fresh runs
with the same inputs, including when changing the hindsight policy, prompt,
model route, or registry. Re-triaging produces a new eligibility decision;
queued extraction jobs tied to an older decision are skipped.

## Evidence and policy

Forecasters have separate person, institution and role fields. The reporting
source comes from the document, and each sighting records primary-author or
third-party attribution. Registry people/institutions match exact normalized
names or aliases. An unresolved named analyst is kept distinct from the firm's
house view and other unresolved analysts. A known employer of an unresolved
analyst stays in forecaster context, so the stored key remains reproducible from
the canonical forecaster columns.

Targets resolve only by canonical registry ID or an unambiguous exact normalized
registry name. There is no fuzzy target matching, target creation, vendor-series
inference, or external lookup. Unknown and ambiguous targets retain their text;
relative forecasts apply the same policy to the comparison target.

The hindsight window defaults to seven days and is configurable with
`--window-days N`. A prospective `made_at` must be within N days on either side
of publication. Unpublished documents can be triaged, but prospective forecasts
without a publication date are rejected. Retrospective sightings can attach to
an already stored prospective key; they cannot create a first instance. A
retrospective mention without a prior instance remains in the immutable audit
with a rejection reason.

Horizonless forecasts are supported. Live documents can carry inferred horizons;
backfill documents can carry only explicit horizons or no horizon. A model's
backfill horizon inference is rejected and preserved in the raw audit. Quotes
must match the supplied document text exactly at zero-based, half-open Unicode
character offsets. Sightings also retain the text SHA-256.

The existing `mi.core.forecast_key` identifies calls by forecaster, target,
`made_at` and forecast type. Values and horizons do not change the key. An
explicit revision links to the most recent already stored earlier call by the
same forecaster on the same target, including revisions across forecast types.
Unresolved target identity uses the same case/whitespace normalization as forecast keys.
An unavailable prior call leaves the revision unresolved and ineligible for
ranking; a future call or another forecaster's call is never substituted.
The extraction worker does not rewrite earlier calls to add reverse links.

Storage accepts valid evidence more broadly than ranking eligibility. Candidate
snapshots and new canonical forecasts record `ranking_eligible` and
`ranking_exclusions`. Ranking requires resolved targets and forecasters, an
explicit horizon, sufficiently confident publication metadata, prospective
evidence, no unverified condition, and a resolved revision when applicable.
These flags are extraction eligibility decisions; this package does not change
the pure scoring library or publish a leaderboard.

## Immutable history

Migration `0005` adds `extraction_results`. Both it and `extraction_runs` reject
UPDATE, DELETE and TRUNCATE at the database layer. Each document output retains
its raw JSON, provider/model/mode, actual batch prompt SHA, schema version,
request ID, input metadata and text hash. Outputs from the same batch share
provider provenance. The LLM layer separately retains its complete raw call log.

Normalized result snapshots retain each new interpretation and validation
decision. Existing canonical forecasts and sightings are never overwritten by
re-extraction; views append per run. A changed value under an existing forecast
key is visible in the new snapshot without rewriting the first call. Repeated
sightings deduplicate by forecast, document and character span.

Each document's run, results, forecast/view/sighting inserts, and queue completion
commit together under the lease token. Edits while queued fail stale work;
edits during the model call retain its answer as a discarded audit snapshot.
Provider failures retry through the queue. Invalid triage outputs retain their
raw answers and retry. Lease loss rolls back the worker's writes, allowing the
current lease owner to save results.

## Offline verification

`tests/fixtures/extraction/documents.json` contains ten fixture documents with
field labels, including three hedged traps and a triage false positive. The
fake provider reverses batch reply order and validates responses against the
actual schemas. No live model or network-marked test is needed.

| Requirement | Tests |
| --- | --- |
| Complete triage, flagged extraction, hedged traps, batching | `test_every_document_triaged_flagged_only_extracted_and_traps_are_empty`, `test_empty_and_unpublished_documents_still_get_triage`, `test_batches_use_mi_llm_5_to_15_and_keep_earlier_success_on_later_failure` |
| Forecaster/source, views, all types/values, conditions, conviction, horizons, quote/hash | `test_fields_target_mapping_source_separation_revision_and_dedup`, `test_all_forecast_types_horizons_conditions_and_values_supported`, `test_offsets_count_unicode_characters`, `test_quotes_must_match_exact_half_open_character_offsets` |
| Unknown targets and attribution stay unresolved | `test_targets_require_exact_unique_registry_match_and_relative_leg_resolves`, `test_unknown_named_people_at_same_institution_are_distinct_from_each_other_and_house_view` |
| Hindsight, backfill, retrospective first-instance guard | `test_hindsight_guard_rejects_both_sides_of_window`, `test_hindsight_window_is_configurable_and_inclusive`, `test_invalid_quotes_dates_and_backfill_inference_are_audited_not_stored`, `test_retrospective_without_prior_never_creates_first_instance`, `test_retrospective_can_attach_to_existing_prospective_call` |
| Deterministic keys, valid revision links, deduplication | `test_fields_target_mapping_source_separation_revision_and_dedup`, `test_revisions_do_not_cross_targets_or_link_a_future_call`, `test_revision_matches_normalized_unresolved_target_identity`, `test_reextraction_preserves_runs_normalized_values_and_canonical_rows`, `test_concurrent_workers_never_process_the_same_sighting_twice` |
| Immutable raw JSON and results | `test_reextraction_preserves_runs_normalized_values_and_canonical_rows`, `test_audit_rows_refuse_update_delete_and_truncate`, `test_changed_during_call_output_is_retained_as_discarded_audit` |
| Queued CLI, limits, retries, fencing, current triage | `test_cli_runs_queue_jobs_and_honors_limit`, `test_limit_idempotency_attempts_and_progress_past_completed_documents`, `test_provider_failure_records_failed_attempts_and_allows_retry`, `test_lost_lease_rolls_back_audit_and_results_atomically`, `test_latest_triage_blocks_stale_positive_and_false_positive_jobs` |
| Stricter ranking gate | `test_low_confidence_and_horizonless_forecasts_stored_but_excluded_from_ranking`, `test_fields_target_mapping_source_separation_revision_and_dedup` |
| One Alembic head and schema compatibility | Existing `tests/db/test_migrations.py`, including schema comparison and upgrade/downgrade round trips |

These fixtures prove implementation behavior, not live-model field accuracy.
Publisher/time-held-out evaluation and model bake-off remain the separate Phase 2
operational accuracy gate described in the design documents.

## Layer 2 structured news annotation (`Q2a`)

Migration `0013` (after Q1d's `0010` disclosure scores, Telegram's `0011`, and
RSS checkpoints' `0012`) adds two append-only
tables for Layer 2 structured news annotations (`mi.annotation`, also
re-exported via `mi.extraction`):

- `annotations`: one row per document annotation attempt or successful cell,
  referencing `extraction_runs(task='annotation')` (enforced by a database
  `BEFORE INSERT` trigger). Registered in `APPEND_ONLY_TABLES` (`UPDATE`,
  `DELETE`, and `TRUNCATE` are refused by `mi_forbid_mutation()`).
- `annotation_entities`: affected entities for a successful (`ok = true`)
  annotation, referencing `annotations(id)`, `documents(id)`,
  `extraction_runs(id)`, and optional `targets(id)`. Also registered in
  `APPEND_ONLY_TABLES`.

### Annotation identity and failed-attempt separation

Each `annotations` row records full provenance identity (`AnnotationIdentity`
and `SeatConfig` in `src/mi/annotation/store.py`):

- `template_sha`: SHA-256 of the prompt template (`ANNOTATION_PROMPT_SHA`).
- `input_signature`: SHA-256 over the sanitized document text and contemporary
  metadata (including `content_version`, `template_sha`, and `schema_version`),
  reusing `mi.extraction.store.input_signature`.
- `content_version`: document revision (`>= 1`).
- `seat_revision`: immutable seat/config revision derived from `(seat, provider,
  mode, requested_model, effort, options, revision_tag)`.
- `effort`, `requested_model`, `resolved_model`, `cli_version`, `schema_version`.

Failed or schema/evidence-rejected attempts are persisted separately with
`ok = false` and `status IN ('failed', 'discarded')` so retries are never
blocked. Successful cells (`ok = true`, `status = 'ok'`) are uniquely indexed
over `(document_id, content_version, seat_revision, template_sha,
schema_version) WHERE ok`.

### Schema v1 (`AnnotationPayload` / `AnnotationEntityPayload`)

`AnnotationPayload` (schema ID `mi.extraction.annotation/1`, version `v1`)
validates:

- `event_type`: `earnings | guidance | dividend | M&A | sanctions | regulation |
  macro_release | central_bank | commodity | geopolitics | legal | management |
  rating | other`.
- `is_new_information`: `bool`.
- `surprise`: `-2..+2` (finite float).
- `summary_en`: 1–2 sentence English factual summary. The validator (`count_sentences` in
  `mi.extraction.contracts`) splits on `.`/`!`/`?` followed by whitespace and a Latin or Cyrillic
  capital, digit, quote or parenthesis; on a single `.` inside closing quotes after a plain word,
  followed by whitespace and a capital or digit (`“weak.” Investors`); and on `\n` newlines. It does
  not split after a known abbreviation (`Ltd.`, `Co.Ltd.`, `U.S.`, `bln.`, `Dr.`, `im.`) or inside a
  chain of personal-name initials (`T. G. Shevchenko`). Q9c (2026-11-18) added the initial chains,
  the lowercase Russian `im.`/`им.` (imeni), the closing-quote boundary, and reading the word before
  a period through glued dashes (`CFO—Dr. Smith`) or dots (`Co.Ltd.`). Decimals and rating notations
  (`BB+.ru`, `ruAA-`) never split. Known limits, chosen so that genuine 3-sentence summaries are not
  accepted: a lone initial (`hired T. Shevchenko.`), compact initials (`T.G. Shevchenko`), and
  initials right after a Titlecase word (`Series B. C. Smith`) or a rating preposition (`to B. B.
  Riley`, `a rating of B. J. de Vries`) still count as sentence ends. Conversely, a sentence-final
  single-letter grade right before a person's initials after any other word (`remains B. J. de
  Vries`) is read as initials, and a sentence starting with a non-ASCII capital other than Cyrillic
  (`Élan`) is not detected, as before Q9c.
- `entities`: list of `AnnotationEntityPayload` items with `kind` (`ticker |
  index | fx | rate | commodity | sector | country`), `canonical_id` or
  `unresolved_text` (aliases `target_id` / `text` accepted), `direction`
  (`-1 | 0 | 1`), `magnitude` (`0..3`), `sentiment` (`-1..+1`),
  `expected_horizon` (`intraday | days | weeks | months | long`), `confidence`
  (`0..1`), and verbatim `evidence_quote` (plus optional `char_start`,
  `char_end`).

### Evidence quotes, target resolution, and prompt anti-leakage (`v1`, EN/RU)

- **Evidence quotes**: `validate_annotation` reuses
  `mi.extraction.contracts.validate_evidence_quote` (the same validator used by
  `validate_forecast`) to verify that every entity's `evidence_quote` is an
  exact substring of `document.clean_text` and records exact character offsets
  `(char_start, char_end)` plus `text_sha256`.
- **Target resolution**: `resolve_annotation_entity_target` resolves canonical
  `Target.id` (`mi.registry.matching.resolve_target`), unambiguous normalized
  `Target.name`, and point-in-time `series_bindings.symbol` filtered by
  `(valid_from, valid_to)` at the document date, preserving verbatim unmapped or
  ambiguous surface strings in `unresolved_text`.
- **Untrusted delimiters & anti-leakage**: `render_annotation_prompt` wraps
  documents via `mi.llm.prompt.render_prompt` (`<<<BEGIN_DOCUMENT ...>>>` /
  `<<<END_DOCUMENT ...>>>` with `INJECTION_WARNING`), strips arbitrary
  `Document.meta`, and rejects any metadata/context keys containing outcomes,
  realized returns, resolutions, scores, or gold labels (`FORBIDDEN_PROMPT_KEYS`).
- **Bilingual prompt documentation (EN/RU)**: `src/mi/annotation/prompts.py`
  exports `ANNOTATION_PROMPT_V1`, `ANNOTATION_PROMPT_DOCS_EN` (English), and
  `ANNOTATION_PROMPT_DOCS_RU` (Русский).

### Annotation database tests

Run `uv run pytest tests/annotation` with `MI_TEST_PG_DSN` set to a designated
test database. Without it, database tests skip; `MI_POSTGRES_DSN` is never used
as a fallback. The test role needs `CREATEDB`: the session creates a unique
`mi_annotation_<uuid>` database, migrates only that database, and drops it at
teardown (including on migration or test failure). The supplied database's
schema and data are left intact; a database creation failure fails setup.
