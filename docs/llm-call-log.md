# LLM call log (`mi.llm.call/1`)

Every LLM provider invocation that MI makes is recorded append-only (Q9b, 2026-11-18). This covers API and CLI calls and every attempt, including repair retries and failures, synchronous calls and provider Batch API requests (Q9d, [Batch records](#batch-records)). This page is the contract that the owner's agent-corpus archive (ARCHIVE `/Volumes/mi-archive/agent-corpus`, nightly `agent_corpus_daily.sh`) imports from. The corpus-side importer is a separate task.

## Where it lives

| What | Where |
|------|-------|
| Bodies (one JSON line per call) | `<MI_DATA_ROOT>/llm_calls/YYYY/MM/DD/calls.jsonl.zst` (UTC date of the call) |
| Metadata rows | Postgres `llm_calls` (one row per call, `body_path` points at the day file) |
| Money | Postgres `llm_cost_ledger` (reserve / settle / release / block / unblock) |

Files are mode 0600 under 0700 directories on the external data root. They are opened without following symlinks. Each line is its own zstd frame, appended under an exclusive lock: existing bytes are never rewritten, and a file decompresses as one JSONL stream (`zstd -dc`, or `mi.llm.rawlog.read(path)`). Calls made before Q9b are in `<MI_DATA_ROOT>/llm_logs/YYYY-MM.jsonl.zst`. Those lines have the same shape, without `schema` and the Q9b fields.

`llm_calls` rows are written whenever a database engine is bound to the call. Seat runners always bind one: `mi annotate run`, `mi eval bakeoff`, `mi annotate batches`. Paid API calls refuse to run without one. Ad-hoc CLI calls outside those runners write only the body line.

## Record schema

One JSON object per line. Values may be `null` when the provider does not report them; what each CLI reports is listed under [What providers do and do not return](#what-providers-do-and-do-not-return).

| Field | Meaning |
|-------|---------|
| `schema` | `"mi.llm.call/1"` |
| `logged_at` | ISO-8601 UTC time the line was written |
| `call_id` | UUIDv7 of this invocation; primary key of `llm_calls` |
| `request_id` | MI logical request; all attempts (repairs) of one request share it |
| `attempt` | 1-based attempt number within the request |
| `task` | MI task, e.g. `annotation`, `eval_bakeoff`, `preflight` |
| `seat` / `run_id` | Seat name and runner invocation id (bake-off seats are `bakeoff:<route>`) |
| `provider` / `mode` / `delivery` | Provider name (`openai`, `anthropic`, `deepseek`, `codex`, `claude`, …), `api` or `cli`, and `sync` or `batch` (a provider Batch API request, Q9d) |
| `model` / `resolved_model` | Requested model; model the provider reported serving (`null` when it reports none). An API reply's metadata (`resolved_model`, `provider_request_id`, `response.stop_reason`) is the provider's value when it is text, with lone surrogates replaced by U+FFFD; anything else (a JSON object, list, number or boolean, or blank text) is `null`, and `response.body` keeps the raw value. Metadata never keeps a reply from being recorded, settled or replayed: the `llm_calls` row and a ledger settlement take these values from an archived record the same way |
| `provider_request_id` | Provider id of the response or message (an API reply without a usable one: its `request-id` / `x-request-id` header, else `null`). For a CLI call, the CLI's own id of the invocation where it prints one (Claude Code and Qwen `session_id`, Codex `thread_id`). For a batch request, the provider's request id in the result envelope (OpenAI `response.request_id`) else the reply's id |
| `provider_batch_id` | Batch records only: the provider's batch id (also the `llm_calls.provider_batch_id` column, indexed); `null` for sync calls |
| `effort` | Seat effort (`low`, `medium`, `high`, `max`) |
| `reasoning_settings` | Reasoning/thinking parameters actually sent, e.g. `{"reasoning": {"effort": "high", "summary": "auto"}, "include": [...]}` or `{"thinking": {"type": "adaptive", "display": "summarized"}, "output_config.effort": "high"}`; for CLIs `{"model_reasoning_effort": "high"}` (Codex) or `{"model_effort_variant": "high"}` (agy), and `{}` when nothing is sent |
| `prompt_sha` / `schema_version` | SHA-256 of the full rendered prompt as rendered with the documents (first attempt); schema `$id` |
| `documents` | `[{"id", "content_version", "text_sha256", "block_sha256"}]`: the exact documents used, referenced rather than copied. `content_version` / `text_sha256` identify the stored version (the text is in `documents.clean_text`; present when the caller knows them, e.g. annotation and extraction). `block_sha256` is the SHA-256 of the document's exact rendered block (`mi.llm.prompt.render_documents([doc])`) |
| `request` | `{"prompt": <full rendered prompt, documents and repair referenced>, "json_schema": <exact schema>}`: instructions, schema and id list exactly as sent, with each document's block replaced by its reference line and a repair section by a reference to the attempt it repairs (see below) |
| `response` | Raw response: `text` plus the provider envelope. API: `url`, `request_body` (exact body sent, redacted, with the same document and repair references in place of the blocks and the repair section; `{"withheld": <note>}` instead if a rendered document block would remain in it), `status_code`, `body` (raw response body; a JSON body as the HTTP client decodes it from its bytes, in UTF-8, -16 or -32, redacted and re-encoded; any other body (or one Python's JSON decoder refuses: nested too deep, or an integer with more digits than it converts) as its text, decoded with replacement characters in its charset, else in UTF-8 (no or an unknown charset, or one naming a codec that cannot decode text, e.g. `rot_13` or `zlib`), redacted), `stop_reason`, `reservation_id`, `billed_at` (when the answer of a charged attempt arrived), `released` (a request that was never billed: never sent, or rejected by the provider before inference), `billing_stop` (a billing error and when it was reported) and `dispatch_error` (an error leaving the dispatch lock after the provider answered; see below). CLI: `argv`, `stdout`, `stderr`, `returncode` |
| `reasoning` | Every reasoning artifact returned, verbatim: Anthropic `thinking` blocks (summaries, with `signature`) and `redacted_thinking` blocks (encrypted `data`); OpenAI `reasoning` items (`summary`, `encrypted_content`); DeepSeek `reasoning_content`; Codex CLI `reasoning` items |
| `usage` | Tokens by kind: `input` (uncached), `cache_read`, `cache_write`, `output` (includes reasoning), `reasoning` (informational subset of output). A kind the provider does not report is `null`, never 0 (CLI calls). An API attempt records the tokens it was charged for: the reply's counters, or the reservation's estimate (`cache_write` plus the maximum `output`) when the amount billed cannot be read (no answer, a 5xx answer, a body that is not a reply, or a reply whose usage counters are missing or unusable). Usage is read apart from the reply: unusable counters (a number JSON decodes as an infinite float, e.g. `1e1000`, or with more digits than Python converts; a string, a negative or out-of-range count; counters nested in something that is not an object) never discard a reply, which is validated, recorded and replayed like any other |
| `input_tokens` / `output_tokens` | Legacy totals (all input kinds, output) the provider reported; `null` for an API reply whose usage counters are missing or unusable |
| `usd` / `price_version` | Settled USD cost of this call, and the price-table version used (`<effective_date>:<sha12>`). Written before the ledger: if the settlement cannot be written, this is the charge recovery settles (see below) |
| `latency_ms` | Wall time of the invocation |
| `status` | `OK`, `INVALID` (schema-invalid reply; a repair follows), `ERROR`, `QUOTA`, `AUTH_EXPIRED`, `BUDGET` (refused by the money guard, nothing sent), `BILLING` (provider reported exhausted credit; the provider's account blocked for the month) |
| `validation_errors` | Schema validation errors of the reply (empty on `OK`) |
| `error` | Exception text for failed calls (redacted) |

### Batch records

A provider Batch API request (`delivery: "batch"`, docs/llm-batches.md) writes one record when
its result is ingested (or when a terminal path closes it). It has the fields above, where
`request_id` is the batch request (`llm_batch_requests.id`), `attempt` is 1 (batch delivery has
no repair loop), `latency_ms` is the provider's processing time (creation to completion; else
submission to ingest, capped at 14 days), `usd` is at the batch rates and `reasoning` holds the
reply's artifacts as for sync calls, plus:

| Field | Meaning |
|-------|---------|
| `batch_job_id` | MI's job (`llm_batch_jobs.id`) |
| `provider_batch_id` | The provider's batch id |
| `custom_id` | The request line's id inside the batch (`<job id hex>-<index>`) |
| `seat_revision` | The annotation cell identity the job was submitted under |
| `request` | `{"line": <request line, documents referenced>, "line_sha256": <SHA-256 of the exact canonical line sent>, "request_lines_path": <guarded relative path of the job's exact request lines>}`. `line` is `{"custom_id", "withheld": <note>}` if a rendered document block would remain in it |
| `response` | `{"result": <the raw result line, redacted>, "kind": "succeeded" \| "errored" \| "expired" \| "canceled" \| "lost"}` |
| `usage_source` | `provider` (the result's own counters) or `reserved_estimate` (the usage could not be read: charged at the reservation) |
| `caller` | Only on a Q11a quote repair (task `annotation_quote_reask`): `{"reask_of": [<the primary annotation call id>], "reask_of_batch_job_id", "reask_of_custom_id"}`, as a sync re-ask names the call it repairs |

The exact request lines (with the documents) stay in the job's file under
`<MI_DATA_ROOT>/llm_batches/YYYY/MM/DD/<job id>.jsonl` (0600; SHA-256 on the job), which is what
the provider received; the call log references them by hash instead of copying the documents.

### Document references

Document text is never copied into the archive. Where a prompt (and an API request body) had
the documents' rendered blocks, the record has one line per document, in the same order and
layout (blocks are separated by a blank line):

```
<<<DOCUMENT_REF {"block_sha256":"…","content_version":3,"id":"…","text_sha256":"…"}>>>
```

The JSON has sorted keys and no spaces; keys without a known value are left out. The documents
are referenced before a repair section: they come first in the request, and an untrusted
document may contain a copy of the section. If a rendered document block would still remain in
an API request body afterwards (no provider lays its documents out so today), the body is
archived as `{"withheld": <note>}`, never copied; `request.prompt` still holds the prompt. To rebuild
the request that was sent, render each referenced document version with
`mi.llm.prompt.render_documents` (annotation documents through
`mi.annotation.prompts.to_llm_document`), check its SHA-256 against `block_sha256`, and put the
blocks back in place of the reference lines; the rebuilt prompt hashes to `prompt_sha`, and the
rebuilt API body (blocks redacted like everything MI sends) is the body sent. The provider's raw
response (`text`, `body`, reasoning, CLI `stdout`/`stderr`) is kept verbatim. Sync recovery replays a paid annotation result for a
document only when its current version and text hash are the referenced ones and its current
rendering hashes to `block_sha256`.

### Repair references

A repair attempt sends the base prompt plus a repair section (`mi.llm.prompt.render_repair`)
that quotes the previous reply and its validation errors, so it can quote whatever that reply
echoed, documents included. A request never archives it: the repair attempt's `request.prompt`
and `response.request_body` keep the section's header and one reference line in its place:

```
REPAIR: your previous reply did not validate against the schema.
<<<REPAIR_REF {"call_id":"…","reply_sha256":"…","sha256":"…"}>>>
```

`call_id` is the attempt whose reply is repaired (same `request_id`, previous `attempt`); that
attempt's own record keeps the full raw reply and its `validation_errors`. `reply_sha256` is the
SHA-256 of that record's `response.text` (as stored, UTF-8). `sha256` is the SHA-256 of the
section that was sent: rebuild it with `render_repair("", text, validation_errors)` from that
record, where `text` is its `response.text` normalized like the reply MI validates
(`mi.llm.validate.normalize_reply_text`), and put it back in place of the header and the
reference line.

### What providers do and do not return

- **Anthropic** (`claude-*-5-5`): `thinking` blocks carry readable *summaries* of the reasoning, requested with `thinking.display: "summarized"`. `redacted_thinking` blocks are encrypted and are stored verbatim. The raw chain of thought is never returned.
- **OpenAI** (Responses API): `reasoning` items carry `summary` text (requested with `reasoning.summary: "auto"`) and `encrypted_content` (requested with `include: ["reasoning.encrypted_content"]`, `store: false`). Both are stored verbatim. The raw chain of thought is never returned.
- **DeepSeek** (`deepseek-reasoner`): `reasoning_content` text is returned and stored.
- **CLI seats**: whatever the CLI prints (`stdout`, `stderr`) is stored verbatim, and the counts, ids and artifacts below are parsed from it. CLI calls are subscription calls with no USD. A count a CLI does not print is `null` in `usage` and NULL in the `llm_calls` token columns, never 0:

| CLI | `usage` kinds reported (others `null`) | `resolved_model` | `provider_request_id` | `reasoning_settings` | `reasoning` |
|---|---|---|---|---|---|
| Claude Code (`claude`) | `input`, `cache_read`, `cache_write`, `output` (Messages API counters; no thinking count) | the model in `modelUsage` when exactly one served the call | `session_id` | `{}`: MI sends none | none: the JSON result carries no thinking |
| Codex (`codex`, `baba`) | `input` (`input_tokens` minus `cached_input_tokens`; `input_tokens` when no cached count is printed), `cache_read`, `output`, `reasoning` (`reasoning_output_tokens`, when printed); no cache writes | not printed | `thread_id` | `{"model_reasoning_effort": …}` with a seat effort | its `reasoning` items (summaries) |
| agy, Qwen (`agy`, `qwen`) | `input` (the input count printed, no cache split), `output` | not parsed | `session_id` when printed | agy `{"model_effort_variant": …}` for a model with an effort suffix (how agy takes effort); Qwen `{}` | not parsed (kept in `stdout`) |

## Redaction

Before anything is written (body lines, `llm_calls` rows, ledger reasons, exception text), every loaded API key and every key-shaped token is replaced with `[REDACTED]`. Key-shaped tokens are `sk-…`, `sk-ant-…`, `Bearer …` and `x-api-key: …`. Header and field names `authorization`, `x-api-key` and `api_key` are blanked. JSON is redacted value by value, including JSON nested inside strings, down to 64 levels of nesting. A value nested deeper (a malformed body can decode thousands of levels deep) is redacted the same way without recursion and kept as JSON text, so redaction never fails on a call's outcome. Keys live only in `<MI_DATA_ROOT>/secrets/<provider>-api-key` (0600).

## Reading it

```python
from pathlib import Path
from mi.llm import rawlog

day = Path("/Volumes/mi-archive/market-intelligence/llm_calls/2026/11/18/calls.jsonl.zst")
for rec in rawlog.read(day):
    print(rec["call_id"], rec["provider"], rec["model"], rec["usage"], rec["usd"])
```

```sql
SELECT provider, requested_model, count(*), sum(usd), sum(cache_read_tokens)
FROM llm_calls WHERE created_at >= date_trunc('month', now()) GROUP BY 1, 2;
```

For an importer, the stable keys are `call_id` (unique) and the day file plus line order. Records are only ever appended, so an importer can remember the byte offset or the last `call_id` it read per file.

`call_id` is unique in `llm_calls`. Readers skip a damaged or partial zstd frame and continue
with the next one. After an interrupted index insert, replay finds the body by call ID and
inserts only the row.

Paid sync attempts put their call ID, their logical `request_id` and the references of their
documents (`document_refs`, the same shape as the record's `documents`) on the
`llm_cost_ledger` reservation before dispatch. The call ID's UTC start date determines the
archive day, including calls that finish after midnight. The body links back to the
reservation. Recovery uses that link to rebuild a missing index row and to settle from the
recorded usage, price version, and billing time. The annotation panel replays matching replies
per document before selecting documents for paid work; a reservation whose reply was never
archived still counts its documents against the seat's weekly cap and holds them until stale
reconciliation closes it. A paid request's documents count against the weekly cap in every ISO
week of its ledger span (reservation week to settlement week, every week while open), not in
the week their results were stored or replayed. A settlement observed in a later month or ISO
week than its reservation carries `possible_month_from` / `possible_week_from` (the
reservation's periods) and counts in every period of that span.

### A received answer survives failed bookkeeping

The answer is kept the moment the provider's HTTP response returns, and its envelope
(`status_code`, `body`, request id header) is noted next, before any ledger write; every failure
after the reservation (a billing block, settlement or release that cannot be written, an error
noting the answer or leaving the dispatch lock or the HTTP client) archives the attempt with it.
The dispatch lock only checks the account's billing block; an error after the provider answered
(e.g. a dropped connection leaving the lock) is kept as `response.dispatch_error`, and the answer
is used, logged and settled from its usage as usual. An interrupt there (the night window's
`WindowExpired`, also while the answer is being noted) is kept as `dispatch_error` too: the
answer is still noted and used, in the reserved recovery time (a reply is validated, recorded and
settled from its usage; an error answer is released, charged or stops the account as it
decides), and then the interrupt stops the worker. A reply recorded `OK` is replayed by the
seat's next run instead of being paid for again.

A charge MI decided (`usage`, `usd`, `price_version`, `response.billed_at`, and for a refusal
its reply id and reasoning) is in the record before the ledger write. A reservation whose
settlement could not be written is closed from the archived attempt at exactly that charge and
in that billing period: by the seat's next panel run (which then replays the paid result) or by
stale reconciliation. A request that was never billed is noted as `response.released` before
its ledger write: refused by the dispatch lock's billing-stop check, stopped before it was
handed to the HTTP client (`not sent: WindowExpired` for the night window closing, or another
interrupt or error, while the dispatch lock is taken), never connected, or rejected by the
provider before inference (4xx). An error answer's outcome follows its status and is noted
before its body is decoded or shown, so a malformed or deeply nested body cannot keep it from
being written. A billing error (HTTP 402, or a billing code, type or message in the JSON error
object, decoded from the response bytes like the HTTP client does, else in the body text, read
only then and best effort) is noted as `response.billing_stop` (`reason`, `at`, and `blocked`
once the account block is written), and a 5xx one with its charge (the reservation), before the
block. A reservation whose release could not be written is closed from the archived attempt as
a release, never charged, and an account block that could not be written is written then, in
the same transaction, for the month the provider reported it (unless the account was blocked
or unblocked for that month since; a stop recovered in a later month blocks nothing new, and
its block, written then, neither stops nor lifts the later month).

A provider's billing stop covers all of its routes, so this recovery is not left to the seat
that hit it. Every paid call (any seat, provider, model or route: panel seats, the bake-off,
extraction) first recovers its account: the account's open sync reservations from this or the
previous month are read from the archive and closed from it, writing an unwritten stop, and the
stop notes of its prepared batch jobs (a batch upload or create refused for billing,
docs/llm-batches.md) are written, before the call reserves; it is then refused by the block.
The dispatch lock checks, besides the account's committed block, the archives of the account's
other open reservations and those batch stop notes, so a call
that recovered or reserved before a stop was archived is refused instead of sending after it
(its reservation is released). An archive that cannot be read refuses the call (fail closed).
The seat's next panel run and stale reconciliation recover too.
