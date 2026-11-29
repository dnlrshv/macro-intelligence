# Batch API delivery for paid API seats (Q9d)

Seats with `cli_mode: api` and `delivery: batch` send annotation work through the providers'
batch endpoints, which cost about half the sync price (`batch_multiplier: 0.5` in
`mi/llm/pricing.yaml`). Code: `src/mi/llm/batch_api.py`; CLI: `mi annotate batches`.

`delivery: batch` is accepted only for a paid API seat of a provider with a Batch API adapter
(`openai`, `anthropic`; `mi.llm.delivery.BATCH_PROVIDERS`). The packaged bulk seat
(`bulk-gpt-6.1-terra`) defaults to it; every packaged paid seat ships `mode: off`. Every path
that calls a provider directly (routing files, routes and providers built in code, call
contexts, `mi eval bakeoff`) stays synchronous and refuses `delivery: batch`. Sync delivery
remains for small or urgent runs and for preflight.

Batch spend goes through the same append-only USD ledger (`llm_cost_ledger`), monthly
budgets (`etc/llm_budgets.yaml`; owner 2026-11-24: OpenAI and Anthropic USD 200/month each,
DeepSeek none), billing stops and seat weekly USD caps as sync calls (`docs/annotation.md`).
A billing stop covers the whole first-party provider: one written by any sync call refuses a
batch submission, and a billing error a batch reports stops every sync and batch route of
that provider for the month.

| Provider | Endpoint | Request line |
|---|---|---|
| OpenAI | `POST /v1/files` (purpose `batch`, JSONL) then `POST /v1/batches` (endpoint `/v1/responses`, completion window 24h, `metadata.mi_job_id`) | `{"custom_id", "method": "POST", "url": "/v1/responses", "body"}` |
| Anthropic | `POST /v1/messages/batches` | `{"custom_id", "params"}` |

`body` / `params` are the body the sync path sends for the same documents
(`APIProvider.render` + `request_body`, redacted), without OpenAI's sync-only Standard tier pin
(`service_tier`; a batch request runs in the batch tier at batch prices): the runner's current
annotation contract (Q11a: prompt v2 and schema v2, `CURRENT_ANNOTATION_CONTRACT`, with its
entity cap and quote limit) plus the batch instruction, schema
`batch_schema(contract.json_schema, ids)`, the cacheable static prefix first (OpenAI developer
item + `prompt_cache_key`; Anthropic `system` block with `cache_control`), then 5-15 documents.

## Life cycle

1. **Submit** (heavy work, night window). Only the whole request lines that fit what is left
   of the seat's weekly USD cap and the account's monthly budget are submitted (each still
   reserved atomically); the rest wait for a later run, so a backlog larger than the
   allowance still makes progress every night.
    `mi annotate batches submit --seat S [--limit N]`
   (the same path as the panel runner for `delivery: batch` seats). The runner first recovers
   the seat's prepared jobs and sends its pending quote repairs (see Restarts and step 2), then
   asks the gate for one document (the gate's weekly document count reads the ledger, see
   below), then, under the seat lock, selects missing documents within what is left of the
   weekly cap (never a document a batch job or a pending quote repair holds, a premium body, or
   one recorded as too large for the price's input ceiling; a document too large on its own is
   recorded once as a failed attempt) and submits them in requests of up to the seat's
   `batch_size` documents (at least `min(5, batch_size)`; a smaller tail waits for the next
   run, and when the weekly cap alone keeps that minimum from going the seat reports the gate's
   own block, `weekly_cap_exhausted`; a request whose upper-bound input exceeds the ceiling is
   split). Selection follows Q11a's paid teacher rule exactly as
   for a sync seat (docs/annotation.md): never a zero-information document; with
   `triage: required` (the default for paid seats, and required on `mode: auto`) only documents
   with a positive triage decision and the audit sample of negatives; cross-family pair
   completions first, and an `overlap: true` seat's extra candidates outside its sources. A
   tail below the minimum that owes cross-family coverage (Q11a: a pair completion or a gold
   document the seat's family lacks, the seat's whole remaining backlog or allowance) is sent
   at once as one request instead of waiting, down to the last document the weekly cap allows.
   The runner records the input each document was selected on (version, text hash, rendered
   block); submission reads the documents again before it renders them and leaves out one whose
   input changed meanwhile (an edit replacing a triage-approved text with a newer short or
   untriaged revision): the selection and its snapshot held for the old input only, and the next
   run selects the document again under the rule. MI writes the exact
   request lines to `<MI_DATA_ROOT>/llm_batches/YYYY/MM/DD/<job_id>.jsonl` (0600; sha256 in
   `llm_batch_jobs.request_lines_sha256`), inserts the job as `prepared` with one
   `llm_batch_requests` row per line (`custom_id` = `<job id hex>-<index>`, unique to the
   job), records the full rate card that applies now (price table version; base, cache and
   output rates; batch multiplier; input ceiling; long-context tier), the prompt template sha,
   the schema version and the item schema, the per-document validation errors the contract
   handles itself (`tolerated_errors`, Q11a schema v2) and each document's selection snapshot
   (`document_data`: the `data.selection` record a sync attempt stores: triage decisions,
   basis, audit, overlap and gold flags), writes a billing stop of the account that a failed
   ledger write left only in a sync call's archive or a prepared batch job's stop note (see
   below), reserves each request's estimated cost at
   batch prices (`delivery = 'batch'`, with the request's call id, request id and document
   references: id, content version, text hash and rendered block hash), marks the submission
   attempt and submits. If any reservation is refused the whole job is refused (`failed`),
   partial reservations are released and nothing is sent.
2. **Poll** (light, any time): `mi annotate batches poll [--job JOB]`. Run it periodically,
   e.g. hourly (see docs/ops.md); the panel runner also polls each batch seat's jobs at the
   start of every run, so `mode: auto` seats are ingested at least nightly without it.
   Recovery runs first, adoption only (it never sends a job). When a job ends, each request is ingested once, under
   the seat lock: parsed with the provider's reply parser, its text, ids and errors redacted
   (a provider echoing a key never reaches storage, the ledger or the log), validated against
   the batch schema built from the item schema recorded at submission, split per document and
   stored with `deduplicate=True` under the template sha and schema version recorded at
   submission (a prompt edit after submission cannot relabel the result), each attempt with its
   selection snapshot. Validation errors inside one document's result that the recorded
   contract handles itself (schema v2: an invalid entity, an invalid top-level field) do not
   reject the request: as on the sync path it is logged `OK` with its `validation_errors`
   (`tolerated_validation_errors: true`) and the store validates each document and entity
   (Q11a per-entity validation: the entity is dropped, or that one document is discarded with
   its raw output). A schema v2 document with a quote that neither matches nor re-anchors gets
   the spec's one bounded re-ask of the same seat before its entity drops, in a batch (see
   **Quote repairs** below): ingest stores the reply's other documents now and holds that one
   (a repair intent on the job; nothing is sent or reserved while polling). Invalid or errored
   requests store failed attempts (batch has no schema repair loop), keeping a rejected reply's
   per-document items as their raw output (Q11a teacher
   data; none from a reply that does not split by document id); expired or canceled requests
   store nothing and are picked up again later. Billed requests settle from their own usage at
   the rate card recorded at submission (a later price-table edit, even removing the model,
   does not reprice them; the long-context tier applies when the request crossed it); a
   successful result without usage, or a malformed one (e.g. `{"output": [null]}`, stored as
   an errored request with failed attempts), is charged its full reservation, never $0. Errored,
   expired and canceled requests release their reservation when the provider evidence shows
   they were unbilled. MI checkpoints each verified result file beside the request JSONL
   before downloading another file or restoring input. It publishes each paid reply to the
   call archive and index before settlement. A retry uses the stored results, request
   contract and document versions, even after the provider deletes the batch or files.
   A temporary archive or database failure leaves the affected request pending. For an
   irretrievable result, MI charges the reservation if the request may have been billed.
   Automatic selection keeps excluding the documents of such a request while they would give
   the input that was paid for under the same annotation contract: same stored version, text
   hash and rendered block, and the job's prompt template, schema version and seat revision
   still current (the contract a new request would be sent under: Q11a prompt v2). A revised
   document or a changed contract is a new cell, eligible again.
   A result checkpoint that cannot be decoded (cut short, not UTF-8, not the shape MI writes)
   counts as absent: the results are downloaded again with the job's credentials and the
   checkpoint is rewritten; if the provider no longer serves them, the requests are closed as
   if never downloaded (charged, never released).
3. **Cancel**: `mi annotate batches cancel JOB [--confirm-not-submitted | --settle-at-estimate]`.
   A submitted job is cancelled at the provider and the next poll ingests whatever finished. A
   job never sent releases its reservations. When its create reply was lost, a positively
   matched OpenAI batch can be adopted and canceled. Without a match, cancel keeps the
   documents and reservations held unless the owner explicitly resolves the job. In every
   form, cancel first writes the billing stop a prepared job's upload or create noted but could
   not write (see below): it covers the whole provider. A job that provably never reached the
   provider is released (`cancelled`) without a lookup, a confirmation or an estimate charge:
   its submission was never attempted, it noted that it was never billed (see Restarts), or the
   provider refused it for billing before anything was submitted (its upload, whatever the
   status, or its create with a 4xx other than 408/409).
   - `--confirm-not-submitted` releases reservations after you verify with the provider that
     the create never succeeded. An empty batch listing leaves the outcome unresolved.
   - `--settle-at-estimate` first ingests verified replies from local results and the call
     archive. For a known batch it then looks the batch up and downloads its results whether
     or not the local request lines survived (Anthropic keeps no input file to restore them
     from): results the provider still serves are never charged at the estimate. With the
     request lines intact the job is left for `poll`; with them lost, each paid result is
     settled from its own usage, its documents stay held for that input, and the job closes
     `ingested`. Only requests whose replies are unrecoverable are charged their full
     reservation; the job closes as `failed` when all requests are resolved.
     For a known batch, the provider must report
     that it ended or confirm its absence under the submission credentials. When the create
     reply was lost, the documents and reservations stay held through the 24-hour completion
     window, measured from the latest possible creation time based on MI's submission records
     and reconciliation grace period.
   - `--settle-at-estimate --inaccessible`: MI can no longer reach a submitted batch (key
     revoked, access lost), so neither polling nor the ordinary close can look it up. Allowed
     once the provider's execution window is over (24 h completion window plus results
     retention of 30 days for OpenAI and 29 for Anthropic, from submission). This path also
     ingests any verified local replies and charges the reservation for unrecoverable replies.
4. **Adopt**: `mi annotate batches adopt JOB PROVIDER_BATCH_ID`. For a job whose create reply
   was lost when you found its batch in the provider console. MI verifies that the provider
   batch's request custom_ids are exactly the job's (`<job id hex>-<index>`): OpenAI at once
   (from the batch's input file); Anthropic exposes them only once the batch ended, so a
   running Anthropic batch is adopted on a matching request count and verified against its
   results before anything is ingested (a mismatch ingests nothing and puts the job back to
   `prepared`). An adopted job is `submitted`; the next poll ingests it. A billing stop the
   job's create noted but could not write is written before the job is adopted.
5. **List**: `mi annotate batches list [--json]`.

### Quote repairs (Q11a)

The binding Q11a spec asks for one re-ask of the same seat (bounded, counted in the ledger)
before an entity whose evidence quote neither matches nor re-anchors is dropped. A batch seat
never calls synchronously, so the re-ask is a batch request too:

- **Intent (poll, light).** Ingesting an accepted schema v2 reply finds the documents with such
  quotes (`runner.reask_documents`, as the sync path does) and does not store them yet. In the
  ingest transaction it records a repair intent per request on the job
  (`provider_status.mi.repairs[<custom_id>]`: status `pending`, the primary reply's items for
  those documents, the primary call's provenance and the whole request's membership) and marks
  the job `repair_pending`. The reply's other documents are stored at once; every run of a
  request stored in parts records the whole request's documents (the call's membership for
  Q5). Held documents stay out of selection for the seat (sync too). Polling never reserves or
  sends anything.
- **Send (runner, heavy).** At the start of a batch seat's run, after recovery and before any
  new work, each pending repair is checked under the seat lock when the seat may run now (no
  kill switch, mode or active-window block; otherwise it waits). The seat must still be a batch
  API seat with the primary job's cell identity, account and options, and its documents must
  still give the input the primary reply answered. Then the seat's current policy (weekly
  document cap, which the repair's documents count against again as a sync re-ask's do, weekly
  USD cap, budget) is asked. An allowed repair becomes one request of the same seat (the sync
  re-ask's prompt and schema, `annotation_quote_reask`, the failing entities as data in each
  document's block) in its own batch job linked to the primary request (`repair_of`), reserved
  at batch prices and submitted exactly once: the intent is marked `dispatched` in the
  transaction that creates the job, so no retry or recovery can create a second one. The policy
  reads the seat configuration again: the primary job's identity must be that configuration's
  (a seat edited while the run polled, after the run read it, gives the repair up:
  `denied:seat_settings_changed`). A crash before submission leaves a never-sent repair job that
  recovery sends under the same policy (without re-selecting its documents; not counted against
  `--limit`), only while the configuration the policy reads has the job's identity and, on the
  rows the policy reads, its documents still match the saved input and pass current premium
  eligibility. Otherwise the job is released with the corresponding reason, including
  `seat_settings_changed`, `document_input_changed`, `premium_body_withheld` or
  `awaiting_full_text`. A repair for an owed summary waits until eligibility is reevaluated.
- **Waiting.** A night's new submission may use the week's caps before its replies' repairs
  come up, so a repair the caps or budget refuse (`waiting:<reason>`), whose upper-bound
  reservation does not fit what is left (`waiting:usd_allowance`, as a new request waits for
  USD allowance), whose reservation is refused, or whose job was released before anything
  reached the provider (nothing bought) stays pending with its documents held and the refusal
  recorded (`last_refusal`), and goes out first in a later run (after the weekly reset at the
  latest, while the budget allows).
- **Store (poll, light).** The repair job's reply, whatever its outcome, completes the held
  documents in its ingest transaction: the re-asked quotes replace the failing ones before
  validation, the stored raw output stays the primary reply's, `data.validation.reask` records
  the asked and fixed indexes and the repair's call id, and `data.provenance` keeps the primary
  call's. The repair's call record (task `annotation_quote_reask`, `delivery: batch`) references
  its documents and names the primary call in `caller.reask_of`.
- **Given up.** A repair the seat can no longer make (`unavailable:seat_settings_changed`,
  `budget_account_changed`, `provider_options_changed`, `documents_revised`, `too_large`;
  `denied:<reason>` when the seat is gone or no longer a batch seat), one the provider refuses
  (`failed:refused`), a repair request that errors, expires or is rejected, and a repair job the
  owner cancelled or that closed without its reply being ingested store the held documents from
  the primary reply: the failing entities drop, every other field and entity persists, and
  `data.validation.reask` records `status: failed` with the reason (`re-ask not made: <reason>`,
  `re-ask failed: ...`, `re-ask not completed: ...`). A repair not sent 14 days after its
  reply was ingested (refused all along, or the seat was turned off, removed or switched to
  sync delivery) is given up by polling the same way, with its last refusal, whether it is
  still pending or its repair job is known never sent (prepared, its submission never
  attempted: a worker killed between the job's reservation and its submission, then no run
  allowed to send it). Such a job is released first, under its job lock (a job another worker
  holds, such as the owner's cancel, is left for a later poll), so its reservation does not
  outlive the wait, then the documents are stored once. A repair job whose submission was
  attempted (its outcome may be unknown) or that is at the provider is never released this way:
  its ingest, adoption or the owner settles it. A document revised since the primary request is
  stored as a failed attempt, as at ingest. Under `premium_bodies = "withhold"`, a body
  marked as read through a premium session is left out of the result (`withheld` on the
  finished intent), just as in sync recovery. Schema v1 jobs keep their all-or-nothing rule and record no repair.

Job states: `prepared` -> `submitted` -> `ended` -> `ingested` (or `failed`, `expired`,
`cancelled`). Request states: `pending` -> `ingested` | `errored` | `expired` | `canceled`.
Open reservations count against the account's monthly budget and the seat's weekly USD cap
through rollover. A settlement counts in every month and ISO week from its reservation's to
the one it was billed in (`llm_cost_ledger.possible_month_from`/`possible_week_from`, as for
sync calls), narrowed by what the provider's timestamps prove: the request's own completion
time when available (then only its period), else the possible execution window from the
batch's creation to its end time or, if that is missing, the 24-hour completion window. A late
poll can publish a settlement after its billing periods. The ledger stores each charge once,
even when more than one period's budget report includes it.

A batch request counts against the seat's weekly document cap exactly like a sync call
(`mi.annotation.gate.api_seat_weekly_docs`): from its reservation's document references,
once per (request, document), in every ISO week of its ledger span: while pending, and after
ingestion in the weeks its settlement counts in (a batch reserved and completed Sunday and
ingested Monday uses Sunday's allowance only). Annotations stored from it are not counted
again. Expired or canceled (released) requests do not count. A held job's documents stay out
of selection for sync delivery too (a seat switched from batch to sync never pays for them
again).

## Provider data MI does not trust

- Every identifier a provider returns (file, batch, output/error file and result custom ids)
  must match `^[A-Za-z0-9_.:-]{1,200}$` and be unchanged by secret redaction before MI stores,
  prints or sends it back. A create reply with a malformed id takes the ambiguous-submission
  path (documents and reservations held); a result line with one is ignored.
- Anthropic results are always fetched from `{configured base}/messages/batches/{id}/results`;
  the `results_url` in a batch reply is never followed, so the API key never goes to another
  origin.
- Errors that wrap a provider or transport exception are raised without the original in the
  exception chain, so a traceback cannot print a key the transport error quoted. Every batch
  API request goes through a client that re-raises transport errors with a redacted message
  and no chain; `cancel` and `adopt` report them as provider errors, and the CLI redacts what
  it prints.
- A reply that is not JSON (an HTML page from a proxy, a truncated body) is a malformed
  provider reply: on create it is an ambiguous submission (held, reconciled later); in a
  reconciliation listing it leaves the job unresolved; in results it is a poll error retried
  next time. It never crashes the runner or a poll.
- A result that succeeded (HTTP 200) but whose usage lacks the provider's billing counters, or
  whose body is null or malformed, is charged its full reservation; it is never released. So
  is a request missing from a terminal batch's results (any outcome; e.g. an absent output
  file) unless the provider's own count of processed (billed) requests
  (`request_counts.completed` / `.succeeded`) is covered by the usable result rows, in which
  case it was not processed and is released. The count includes already-ingested requests.
  Without a provider count, a missing result is charged. OpenAI's output
  and error files are read independently: one that is gone (404/410) does not discard the
  other's rows, only the requests it held are reconciled this way. The same rule applies when
  the local request lines are lost.
- When the provider returns 404/410 under the submission identity, MI closes unrecoverable
  requests with the note "provider batch deleted" or "results expired". MI attempts to write
  an `ERROR` call record for each, including the USD charged. A paid reply stays pending
  if MI cannot publish its archive or metadata. A retry uses the original archive day and
  call ID to avoid appending a second record or settling the reservation twice.
- Authenticated HTTP billing errors and verified batch-level and per-request billing errors
  block the account. Sync sends and batch creates hold the account's spend lock from the
  block check through the send. OpenAI takes this lock after input upload. As for a sync
  call, the create's answer is kept the moment it arrives: an error or interrupt while the lock
  is left (its read-only transaction failing to commit, the night window's `WindowExpired`)
  never discards it. The answer is classified as usual (a billing refusal noted and the account
  blocked, a refused job released, an accepted batch recorded with the error noted as
  `dispatch_error`), and an interrupt waits for that bookkeeping, in the reserved recovery
  time, before it stops the worker. Whether the create was handed to the HTTP client alone
  decides whether the provider may have created and billed the batch. A submission stopped
  after its attempt was marked but before then sent nothing billable, whatever stopped it and
  wherever: reading the request lines; for OpenAI, its input upload (a read or write timeout or
  another transport error, any error status, a billing refusal, a malformed reply) or storing
  the file id; the lock and its block or billing-stop checks; the database; an interrupt. The
  job is released at $0 with its attempt cleared (`not sent: <error>`), its documents return to
  selection, and the error or interrupt still propagates (a transport error as a redacted
  provider error). A verified batch
  billing event records one block. A request completion time must fall within the verified
  batch window, bounded by 24 hours when the batch end is missing. Without a trustworthy
  completion time, MI uses the month it first observed the verified billing error.
- A billing error that refuses a job's input upload or create is noted first, durably, beside
  the request lines (`<job_id>.billing-stop.json`: reason, time, HTTP status, the stage
  refused, `upload` or `create`, and `blocked` once the account block is written), then the
  account is blocked. The note is only the fallback for a block that fails: a note that cannot
  be written, whatever the error (a full disk, or the guarded data root unmounted or read-only,
  which `check_data_root` reports as `DataRootError`), is logged and never keeps the block from
  being written or the billing error from being raised (the rejected job is then released as
  usual). An interrupt while the stop
  is noted or written finishes it in the reserved recovery time first. If that block cannot be
  written, the job stays `prepared` with its attempt marked and its reservations held, and the
  note keeps the stop: every paid call on the account (sync or batch, any seat) writes it
  before it reserves and is then refused, and the dispatch check refuses to send while such a
  note of the month is unwritten (as for a stop left in a sync call's archive, see
  docs/llm-call-log.md). Account recovery and the dispatch check find the note only while its
  job is prepared, unsubmitted and holds open reservations, so whatever moves the job on writes
  the stop first. Every release of a job whose submission was attempted takes one exit, which
  writes the noted stop before anything is released. If the stop cannot be written (the block
  fails, or the note cannot be read while the account is not already stopped for the month),
  the release is refused: the job stays `prepared` with its reservations held and its note in
  force. Recovery of the job writes it too, then releases the job (`released:billing_stop`)
  when nothing was submitted: the upload was refused (its create was never sent, whatever the
  status), or the create was refused with a 4xx other than 408/409 (otherwise the job stays
  held for adoption; a note without a stage keeps this status rule). `cancel` in every form and
  `adopt` write it too. A note that cannot be read, including while the data root is
  unavailable, refuses the call (fail closed: `BudgetExceeded`; batch recovery reports the
  job's error and keeps it held).
- Each job records the identity it was submitted under: a digest of the exact credential and
  project headers that sent the create request (never the headers themselves), plus the base
  URL and budget account. The key is read once and pinned for the upload and the create, and
  again for every reconciliation lookup (all pages) and poll (including file downloads).
  If credentials change, a listing or a 404/410 from the new identity keeps the documents
  and reservations held. Restore the original credentials to retry the lookup.
- Request and result JSON Lines are split on `\n` only, so a literal U+2028/U+2029 inside a
  document or a reply cannot cut a record. Local request lines that are not valid UTF-8 are
  treated like a checksum mismatch (restored from OpenAI's input file, else the lost-lines
  close; `--settle-at-estimate` accepts them).
- Each request records, per document, its reference: id, content version, text hash and the
  SHA-256 of its rendered block (text and prompt metadata such as title or publication time).
  If a document's input changed between submission and ingest, even with the same text and
  version, or its body was marked premium since, its result is stored as a failed attempt,
  never as a successful cell.
- OpenAI reconciliation validates listing entries and pagination cursors before it looks
  for the job's metadata ID. A listing without a match leaves the submission unresolved
  and held, even when every page was read.
- A result row is released as unbilled only when it carries a well-formed error object (or an
  HTTP error response with one), and the provider's processed count does not exceed the usable
  succeeded rows. A row with neither a usable response nor a well-formed error (e.g. both
  null), an unknown result type, or error rows contradicting the counts are charged their
  reservation.
- Batch call records' `latency_ms` is the provider's processing time (its completion minus
  creation timestamps); without them, submission to ingest, capped at 14 days.
- A create response with an ambiguous HTTP status (408, 409 or 5xx) or an unverified body
  leaves the job `prepared` with its documents and reservations held. Definite provider
  refusals release reservations.
- Error text is redacted before it is truncated, so a key straddling the cut is never left
  half-visible.

## Restarts

- Polling twice, concurrently (per-job advisory lock) or after a crash mid-ingest never
  double-writes or double-charges: settle/release close a reservation once, the call-log row is
  keyed by the request's pre-assigned `call_id`, and annotations commit together with the
  request's terminal status under a row lock.
- Documents a recovered job sends count against the run's `--limit`; a recovered job larger
  than what is left of the limit waits (`blocked:limit_reached`).
- Recovery (`resume_prepared_jobs`) runs at the start of every batch-seat run, before the
  new-work gate and before document selection, so a lack of new documents cannot strand a
  job; poll runs it too. It runs once per run: the run's new submission does not recover
  again (`submit_seat_batches(..., recover=False)`; a direct call still recovers first), so
  every lookup of a job whose submission is uncertain comes before the run checks the seat
  and its selection policy. Adopting a job that is already at the provider is always allowed.
  Sending a job is only allowed from the runner, inside the night window, under the seat
  lock, and only when the seat's current policy allows it: seat not off (and the run's trigger
  allowed by its mode), kill switch clear, inside its active window, ledger available, the
  job's documents fit the weekly document cap (counting everything else), weekly USD cap and
  account budget not exhausted. Otherwise the job waits (`blocked:<reason>`); cancel it to
  free its reservations. Poll never sends.
- A crash after reserving but before the submission attempt: when allowed, recovery releases
  the job's reservations and reserves again under today's budget, week, month, prices and the
  seat's current weekly USD cap (never the cap saved on the job), then sends it exactly once.
  The job's own reservations are excluded when the policy is checked, so a job reserving
  exactly the cap (or the whole monthly budget) does not block its own recovery; they are
  counted with the spend query's rule (an open reservation counts in its own period and every
  later one), so this still holds after a week or month boundary. Recovery reads and reserves
  on the same clock as the policy it checks. An unsent job whose cell identity, budget
  account or provider options no longer match the seat is released
  (`released:seat_settings_changed` / `budget_account_changed` / `provider_options_changed`). Documents that left the seat's source
  selector (an overlap seat's pair completions included) or that Q11a's paid teacher rule no
  longer admits (zero information; with `triage: required`, no positive decision outside the
  audit sample) release the job (`released:documents_no_longer_eligible`) and the runner
  selects again. A job prepared under another annotation contract than the runner's current
  one (say prompt v1 before the Q11a upgrade) is released too
  (`released:annotation_contract_changed`): its documents go out again under prompt v2. If the new reservation is refused, or the seat's settings
  changed, or not every request had been reserved, the job is released (`failed`) and
  nothing is sent. Before the policy is asked, each pending request's recorded inputs (stored
  version, text hash, rendered block) are compared with the stored documents: the saved lines
  would send the old input while the policy reads the current rows, so a revised or missing
  document releases the job (`released:document_input_changed`). A body withheld by the
  owner policy (`released:premium_body_withheld`) and a summary still owed a full body
  (`released:awaiting_full_text`) also release the job. The runner selects the documents again (a newly positive or longer revision goes out only when the rule admits it,
  as its own request). The policy then checks the same recorded inputs again on the very rows
  it decides on, read in the same statement as the rule it applies, so an edit committed
  between the two reads releases the job the same way instead of letting the new revision's
  eligibility admit the old lines. It also reads the seat configuration again and releases a
  job whose identity is not that configuration's (an edit while the run polled, after the run
  read the seat): only mode, kill switch, window and caps are taken as they are now. A job
  whose submission was attempted (sent, or outcome unknown) keeps its exact lines: adoption
  and recovery never re-render or replace them.
- The run builds new requests with the seat as it read it before polling. When the seat's
  configuration changed meanwhile (settings, sources, caps or mode), the run submits nothing
  new (`blocked`, `seat_config_changed`); the next run reads the edit, as between two sync
  batches. The same holds for the panel's Q11a selection policy (the `selection:` block: the
  zero-information length, the audit and overlap samples) the run selects new documents under:
  edited meanwhile, the run selects and submits nothing new under the policy it read (`blocked`,
  `selection_policy_changed`), also right after recovery released a prepared job the edit no
  longer admits (`released:documents_no_longer_eligible`) or during its lookup of an earlier
  job whose submission is uncertain (adopted when found, held otherwise). After that check the
  only provider requests are the new job's own send (OpenAI: its file upload, then the create);
  an edit landing once that send began does not stop it halfway, and the next run reads it.
- A submission that was never billed (stopped in any way before its create was handed to the
  HTTP client, its create refused by the dispatch check among them, a connection that never
  opened, or a provider refusal with a 4xx other than 408/409) is noted beside the
  request lines first (`<job_id>.unbilled.json`: reason and time, 0600 under the guarded data
  root), then released, as a sync call notes `released` in its archived attempt. When the data
  root refuses the note (unmounted, read-only, full), it is kept in the job's row instead
  (`provider_status.mi.unbilled`). If the release cannot be written, or is refused because the
  job's billing stop note cannot be written first, the job stays `prepared` with its attempt
  marked: recovery releases it from the note (`released:unbilled`) instead of holding it as
  possibly submitted, and `cancel` releases it in every form, never charging its estimate. A
  note that can be kept in neither place is logged and the release is still written; one that
  cannot be read keeps the job held (a per-job recovery error).
- A crash or lost reply after the attempt was marked leaves the job `prepared` with its
  documents and reservations held. After 15 minutes, OpenAI recovery pages through the list
  and adopts a positive `metadata.mi_job_id` match. Anthropic offers no lookup of this kind.
  Use `adopt` when you find the batch in the console. Operator cancellation requires
  `--confirm-not-submitted` with positive confirmation or `--settle-at-estimate` once the
  execution window has passed.
- Lost or corrupt local request lines (missing file or sha256 mismatch) of a terminal job:
  OpenAI's are re-downloaded from the batch's input file and restored when their sha256
  matches. Otherwise nothing is ingested (results cannot be tied to what was sent): each
  request is settled from the provider's usage when its result carries it, charged its
  reservation when it succeeded without it, released when the provider reports it unbilled,
  and marked `errored` ("request lines lost"); the job is closed with that note.
  Matched billing or quota errors in the results block the account for the month before any
  reservation is released. `cancel --settle-at-estimate` accepts unverifiable lines after
  the provider confirms the batch ended.
- `adopt` refuses a job whose reservations were already released or closed (adopting it would
  ingest a paid batch at $0), and writes the provider batch id, the status and the
  verification state in one transaction. While an adoption is unverified, `cancel` refuses
  to cancel the provider batch (it may belong to another job). An adoption not yet verified never settles, releases or ingests anything: if
  its results expire before they could be checked, the job goes back to `prepared` with
  everything held.
- Each job is polled on its own: a job whose polling fails (any error) is reported and the
  remaining jobs are still polled. Batch-level provider data (the batch object kept in
  `provider_status`) has NUL characters escaped before it is stored.
- Each request is ingested independently. Storage failures keep paid replies pending
  while other requests proceed. MI reuses their call IDs and local evidence on retry.
- The call log skips damaged or partial frames. MI records the archive day before appending
  a paid result and rebuilds a missing index row from the existing body. A temporary
  archive read or write error leaves the affected request pending.

## Call log

Every request writes one `mi.llm.call/1` record (and `llm_calls` row, whose
`provider_batch_id` column names the batch) with `delivery: "batch"`, `mode: "api"`,
`call_id`, `request_id` (the `llm_batch_requests` id), `batch_job_id`, `provider_batch_id`,
`custom_id`, seat, `seat_revision`, run id, requested and resolved model, effort and
`reasoning_settings`, `prompt_sha`, `schema_version`, `documents` (references: id, content
version, text hash, rendered block hash), `request` (see below), `response.result` (the raw
result line, redacted), `reasoning` (OpenAI reasoning items with summaries and
`encrypted_content`; Anthropic `thinking` and `redacted_thinking` blocks, verbatim), tokens by
kind, `usd` at batch prices with `price_version`, `usage_source` (`provider`, or
`reserved_estimate` when the usage was unknown and the reservation was charged),
`latency_ms` (the provider's processing time), `status` (`OK`, `INVALID`, `ERROR`, `EXPIRED`,
`CANCELED`) and `validation_errors` (with `tolerated_validation_errors: true` on an `OK` reply
whose errors are all per-document ones its contract validates itself, Q11a). Providers return
reasoning summaries or encrypted
reasoning, never raw chain of thought.

Documents are referenced, never copied (docs/llm-call-log.md): `request.line` is the request
line with each rendered document block replaced by its `<<<DOCUMENT_REF {...}>>>` reference
(a line in which a rendered block would remain is withheld instead), `request.line_sha256` is
the SHA-256 of the exact canonical line that was sent, and `request.request_lines_path` is the
guarded file holding the exact lines (0600 under `<MI_DATA_ROOT>/llm_batches/`). Batch
delivery has no schema repair loop: an invalid reply is stored as failed attempts. A Q11a quote
repair's record has task `annotation_quote_reask` and `caller.reask_of` (the primary call id;
`reask_of_batch_job_id`, `reask_of_custom_id`).
