# Extraction and annotation evaluation

Eval sets use YAML (`version`, `documents`) or JSONL (one document per line). Every
document has a stable `id`, `publisher`, `published_at`, source `text`, expected
`views`, and expected `forecasts`; forecast fields are target, direction, horizon in
months, forecaster, condition and verbatim quote. Empty forecasts mark a trap.

```sh
uv run mi eval split eval.yaml --out eval-heldout.yaml --test-fraction 0.2
uv run mi eval draft eval.yaml --out drafts
uv run mi eval adjudicate drafts/disagreements.json --out adjudicated.json
uv run mi eval score eval-heldout.yaml predictions.json
uv run mi eval bakeoff eval-heldout.yaml src/mi/llm/routing.yaml --out bakeoff.md
```

`eval_draft` defaults to three independent provider families. Each complete raw
reply and provenance is appended to a family JSONL file; the disagreement file
contains disagreements, and `union.json` contains distinct view and forecast
candidates across all families. The interactive adjudicator accepts a family
choice or a manually entered JSON label, and asks only about disagreements.
`eval_bakeoff` compares configured routes and writes per-field accuracy, 95%
Wilson intervals, trap false-positive rate, and a suggested route order. The
score is an extraction evaluation only and never marks a forecast ranking eligible.

The publisher/time split places only documents from held-out publishers at or
after the temporal cutoff into test, only other publishers before the cutoff into
train, and labels crossover documents `excluded`. This makes both constraints
auditable without leaking either dimension across train and test. When a split
is present, scoring and bake-off use only `test`; the report also shows the held-
out document and trap counts to make the approximate 150-document, 30%-trap mix
visible.

## Annotation quality and frozen gold sets (Q4a)

Annotation eval sets use the same `version`, `documents`, publisher, date and source text
fields, with `task: annotation` and an `annotation` object matching the existing
`mi.extraction.annotation/1` contract. Drafts, owner decisions, scores and bake-offs stay
separate from forecast extraction and do not change the forecaster scoreboard.

```sh
uv run mi eval draft "$MI_DATA_ROOT/eval/annotation-candidates.yaml" --kind annotation --out "$MI_DATA_ROOT/eval/annotation-drafts"
uv run mi eval adjudicate "$MI_DATA_ROOT/eval/annotation-drafts/disagreements.json" --out "$MI_DATA_ROOT/eval/annotation-gold-candidate.yaml"
uv run mi eval score "$MI_DATA_ROOT/eval/annotation-gold-frozen.yaml" "$MI_DATA_ROOT/eval/annotation-predictions.json"
uv run mi eval bakeoff "$MI_DATA_ROOT/eval/annotation-gold-frozen.yaml" src/mi/llm/routing.yaml --out "$MI_DATA_ROOT/eval/annotation-bakeoff.md"
```

Drafting requires two or three distinct **model families**, derived from model identity rather
than provider. This permits Claude and Gemini models hosted by `agy` while rejecting two GPT
models hosted by different providers as non-independent drafts. Annotation audit artifacts
include every disagreement and a deterministic sample of up to 50 agreements for owner review.
The annotation bake-off scores categorical fields with Cohen's kappa, numeric fields with
Pearson correlation, and reports Wilson intervals only for `is_new_information` binary
accuracy.
Entity scoring retains repeated identities, matching kind and canonical ID (or unresolved
text) at the same horizon first, then pairing remaining entries by identity. Missing and
extra entries remain in every applicable field's totals.

For the owner-blind 50-document set, first create an unlabeled subset from a source corpus with
at least 50 documents, label it without model drafts, then freeze the completed labels:

```sh
uv run mi eval blind-sample "$MI_DATA_ROOT/eval/annotation-candidates.yaml" --out "$MI_DATA_ROOT/eval/owner-blind-50.yaml"
uv run mi eval blind-adjudicate "$MI_DATA_ROOT/eval/owner-blind-50.yaml" --out "$MI_DATA_ROOT/eval/owner-blind-labeled.yaml"
uv run mi eval freeze "$MI_DATA_ROOT/eval/owner-blind-labeled.yaml" --out "$MI_DATA_ROOT/eval/gold-v1.yaml" --gold-version q4a-v1
```

Frozen gold YAML contains its document and story-cluster exclusion IDs and a SHA-256 checksum.
`mi.db.export.export_training_jsonl` is the supported training serialization boundary. It
requires frozen eval sets and filters both their document IDs and all matching story clusters
before writing JSONL. Destinations use the eval path rules: relative paths are beneath
`MI_DATA_ROOT/eval`, and absolute paths must be beneath `MI_DATA_ROOT`. Symlinked destinations
are refused. Q5 training dataset builders must pass every frozen gold set to this API
when serializing candidate rows; writing training JSONL directly bypasses the exclusion. The
nightly `mi db export` snapshot remains a full database snapshot and is not a training dataset.
Frozen outputs are write-once through the shared artifact writers, including training exports
and the draft and bake-off raw append logs; loading verifies the checksum. Keep eval
outputs beneath the guarded `MI_DATA_ROOT`. This Q4a branch does not add training dataset
tables, so no Alembic migration is needed.

The unit eval suite is network-free. Run it with the shared uv cache:

```sh
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache uv run pytest tests/eval
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache uv run ruff check src/mi/eval src/mi/db/export.py tests/eval
```

The annotation database integration suite is not needed for Q4a because eval files do not
access Postgres. If running adjacent annotation storage tests, set `MI_TEST_PG_DSN` to the
designated test server; those tests create and drop an isolated `mi_annotation_<uuid>` database.
