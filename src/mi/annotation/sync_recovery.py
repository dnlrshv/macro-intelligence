"""Recover paid sync annotation results from the durable call log (Q9b).

A sync API call is settled in the USD ledger and logged (``llm_calls`` row plus the compressed
body under ``<MI_DATA_ROOT>/llm_calls/``) before the runner stores its annotations. A worker
killed in between would otherwise pay again for the same documents on the next run. Before
selecting new documents for an API sync seat, the runner replays such calls: the same seat,
task ``annotation``, status ``OK``, every call from the last :data:`RECOVERY_DAYS` days and
every older one that still has a pending document (Q11a Round 2: a document at the version the
call sent, with no stored result of the call, not done for the seat; a seat paused for longer
must not buy an archived reply again), logged under the seat's current ``seat_revision`` (a
model, effort or option change is a new cell identity) and under a known annotation contract
(Q11a: prompt v2/schema v2, or v1 for a call made before the upgrade), whose prompt and schema
it is checked and stored under. A quote re-ask (task ``annotation_quote_reask``) is replayed
with the annotation reply it repairs; triage calls (task ``annotation_triage``) are replayed by
:func:`recover_triage_calls`.

Recovery works per document. The call log keeps documents as references, never as copies
(docs/llm-call-log.md): the archived request is the prompt as sent, redacted like everything MI
sends and logs, with each rendered document block replaced by its reference (id, stored
version, text hash and the SHA-256 of the rendered block). It is validated first: it must
consist of the static prefix the current prompt and schema render to, then the references of
exactly the call's documents in order, then their id list (and, for a repair attempt, the
repair section). For each document, recovery checks for successful cells accepted by the active
contract and under the logged contract's own identity. Pending results are recovered when the
document's version, text hash and rendered block hash match the references. A deleted or revised
batchmate therefore never discards the paid results of the others, and a revised document is
never stored from the reply to its old text. The logged reply is re-validated against the group
schema, split per document and stored with ``deduplicate=True``.

Replay applies the current owner policy (``mi.core.redistribution``). A withheld document
is reported as ``premium_withheld``, and its batchmates' paid results are still stored.

A paid call whose outcome is unknown holds its documents: after the call index is repaired
from the archive, a reservation that no settlement or release has closed belongs to a call
whose reply was never archived (a crash, an append cut short) or is still in flight. The
provider may have billed it, so its documents, at the version it sent, are not selected for
another paid call until stale reconciliation closes the reservation; they count against the
weekly document cap either way (``mi.annotation.gate``). A logged call whose archive cannot be
read is held or given up by cause (Q11a Round 3): after a read error (``OSError``) the reply most
likely still exists, so its pending documents are held whatever the call's age and never given
up automatically; when the archive has no body for it the reply is gone, so its documents are
held while the call is within RECOVERY_DAYS and given up after that (they may then be bought
again: paying again is the only way to obtain the data). A logged quote re-ask of the same
documents, which may be the repair of a replayed reply, is treated the same way.

Q11a Round 2: a paid request whose replies were all rejected (``INVALID``; the repairs ran out
or the worker died before the next one) is stored as the live path stores a failed group:
failed attempts (or decisions) keeping the last reply's per-document items as raw output, with
the request's call ids; its documents are not sent again in the same run.

Q11a Round 3: an ``OK`` reply that does not split by document id (``BatchSplitError``: a
duplicated id passes the JSON schema) is stored the same way instead of being skipped: failed
attempts (or decisions) with the call id, the archived reply as the run's raw_json and no
per-document raw output (no first occurrence is salvaged from a misattributed reply); its
documents wait for the next run.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, TextClause, and_, exists, func, or_, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, aliased

from mi.annotation.prompts import (
    ANNOTATION_CONTRACTS,
    ARCHIVED_ANNOTATION_CONTRACTS,
    CURRENT_ANNOTATION_CONTRACT,
    AnnotationContract,
    done_identities,
    to_llm_document,
)
from mi.annotation.store import SeatConfig as StorageSeat
from mi.annotation.store import has_successful_annotation, store_batch_annotations
from mi.core.redistribution import redistributable_body_sql, withholds_premium_body
from mi.db.models import Document, LLMCall, LLMCostLedger
from mi.llm import rawlog
from mi.llm.batching import BATCH_INSTRUCTION, BatchSplitError, batch_schema, split
from mi.llm.prompt import (
    REPAIR_HEADER,
    block_sha256,
    document_references,
    schema_version,
    sha256_hex,
)
from mi.llm.providers.api_base import APIProvider, documents_suffix_tail, static_prefix
from mi.llm.secrets import redact
from mi.llm.spend import SpendGuard
from mi.llm.types import LLMError, LLMResult, Provenance
from mi.llm.validate import extract_json, normalize_reply_text, parse_and_validate

RECOVERY_DAYS = 8
TASK = "annotation"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DONE_IDENTITIES = done_identities(CURRENT_ANNOTATION_CONTRACT)


@dataclass
class SyncRecovery:
    documents: int = 0  # recovered documents counted as completed
    calls: list[str] = field(default_factory=list)  # "<call id>:<outcome>"
    deferred_document_ids: set[uuid.UUID] = field(default_factory=set)


def _logged_call(row: LLMCall) -> dict[str, Any] | None:
    if not row.body_path:
        return None
    when = datetime.strptime(row.body_path, f"{rawlog.LOG_DIR}/%Y/%m/%d/{rawlog.LOG_NAME}").replace(
        tzinfo=UTC
    )
    return next(
        (line for line in rawlog.read_day(when) if line.get("call_id") == str(row.id)), None
    )


# (call id, document id) pairs whose result is stored: an annotation in a run whose
# provenance lists the call id.
_PROCESSED = text(
    """
    SELECT DISTINCT c.call_id, a.document_id::text FROM extraction_runs er
    CROSS JOIN LATERAL jsonb_array_elements_text(er.provenance->'call_ids') AS c(call_id)
    JOIN annotations a ON a.extraction_run_id = er.id
    WHERE er.task = 'annotation' AND jsonb_typeof(er.provenance->'call_ids') = 'array'
      AND c.call_id = ANY(:ids)
    """
)


def _processed_pairs(session: Session, call_ids: list[str]) -> set[tuple[str, str]]:
    if not call_ids:
        return set()
    rows = session.execute(_PROCESSED, {"ids": call_ids}).all()
    return {(str(call), str(doc)) for call, doc in rows}


def _has_success(session: Session, doc: Document, storage: StorageSeat) -> bool:
    return has_successful_annotation(
        session, doc=doc, seat_config=storage, identities=_DONE_IDENTITIES
    )


def _pending_for_contract(
    session: Session,
    pending: list[tuple[int, Document]],
    storage: StorageSeat,
    identity: tuple[str, str],
) -> list[tuple[int, Document]]:
    """After matching the request, a stored archive-only cell covers that identity."""
    if identity in _DONE_IDENTITIES:
        return pending
    return [
        (index, doc)
        for index, doc in pending
        if not has_successful_annotation(
            session, doc=doc, seat_config=storage, identities=(identity,)
        )
    ]


def _tolerated(errors: list[str], pattern: str | None) -> bool:
    """Whether every validation error of a logged reply is one the contract validates per
    document itself (``AnnotationContract.tolerated_errors``), as the live call accepted it."""
    return pattern is not None and all(re.match(pattern, error) for error in errors)


# --- which logged calls to replay (Q11a Round 2) ---------------------------------------------
#
# A call within RECOVERY_DAYS is examined as before (its notes about revised, deleted or premium
# documents, and holds for an unreadable archive). An older call is examined only while it still
# has a *pending* document: one that exists at the version and text the call sent, may be
# annotated (not a premium body), has no stored result of the call and is not done for the
# seat. Its archived reply is then replayed whatever its age, so a paid result is never bought
# again because a seat paused for more than RECOVERY_DAYS (Round 2 review: an archived triage
# reply was bought again after eight days). An older call whose archive cannot be read is held
# after a read error whatever its age and given up only when its body is missing (Round 3,
# _read_archive); within RECOVERY_DAYS both hold its documents.

_UUID_RE = "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
# A stored result of the call (``llm_calls`` row of the outer query) for document ``d``.
_ANNOTATION_STORED = """
    SELECT 1 FROM annotations a JOIN extraction_runs er ON er.id = a.extraction_run_id
    WHERE a.document_id = d.id AND er.task = 'annotation'
      AND jsonb_typeof(er.provenance->'call_ids') = 'array'
      AND er.provenance->'call_ids' @> jsonb_build_array(CAST(llm_calls.id AS text))
"""
_TRIAGE_STORED = """
    SELECT 1 FROM annotation_triage t
    WHERE t.document_id = d.id AND t.stage = 'llm'
      AND jsonb_typeof(t.provenance->'call_ids') = 'array'
      AND t.provenance->'call_ids' @> jsonb_build_array(CAST(llm_calls.id AS text))
"""


def _pending_sql(stored: str, done: str, **binds: Any) -> TextClause:
    """SQL correlated to ``llm_calls``: the call sent a document that is still pending.

    The version and text hash are compared null-safely (Round 3): a document stored without a
    text hash was sent with a null reference hash, and ``NULL = NULL`` is not true, so its old
    paid call never looked pending and its archived reply was bought again."""
    refs = (
        "CASE WHEN jsonb_typeof(llm_calls.document_refs) = 'array' "
        "THEN llm_calls.document_refs ELSE '[]'::jsonb END"
    )
    return text(
        f"""EXISTS (
        SELECT 1 FROM jsonb_array_elements({refs}) AS ref(value)
        JOIN documents d ON d.id = CASE WHEN ref.value->>'id' ~ :uuid_re
                                        THEN CAST(ref.value->>'id' AS uuid) END
        WHERE d.content_version::text IS NOT DISTINCT FROM ref.value->>'content_version'
          AND d.text_sha256 IS NOT DISTINCT FROM ref.value->>'text_sha256'
          AND {redistributable_body_sql("d")}
          AND NOT EXISTS ({stored})
          AND NOT EXISTS ({done})
    )"""
    ).bindparams(uuid_re=_UUID_RE, **binds)


def _annotation_pending(storage: StorageSeat) -> TextClause:
    identities = " OR ".join(
        f"(s.template_sha = :t{i} AND s.schema_version = :v{i})"
        for i in range(len(_DONE_IDENTITIES))
    )
    done = f"""
        SELECT 1 FROM annotations s
        WHERE s.document_id = d.id AND s.content_version = d.content_version
          AND s.seat_revision = :seat_revision AND s.ok AND ({identities})
    """
    binds = {f"t{i}": sha for i, (sha, _) in enumerate(_DONE_IDENTITIES)}
    binds |= {f"v{i}": version for i, (_, version) in enumerate(_DONE_IDENTITIES)}
    return _pending_sql(_ANNOTATION_STORED, done, seat_revision=storage.seat_revision, **binds)


def _triage_pending(storage: StorageSeat, template_sha: str) -> TextClause:
    done = """
        SELECT 1 FROM annotation_triage t2
        WHERE t2.document_id = d.id AND t2.content_version = d.content_version
          AND t2.stage = 'llm' AND t2.status = 'ok'
          AND t2.seat_revision = :seat_revision AND t2.template_sha = :template_sha
    """
    return _pending_sql(
        _TRIAGE_STORED, done, seat_revision=storage.seat_revision, template_sha=template_sha
    )


def _replayable_calls(
    session: Session,
    *,
    seat_name: str,
    storage: StorageSeat,
    task: str,
    statuses: tuple[str, ...],
    pending: TextClause,
) -> list[tuple[LLMCall, bool]]:
    """``(call, recent)`` for this seat's sync calls of ``task`` with one of ``statuses``: every
    call within RECOVERY_DAYS (``recent``) and every older one with a pending document."""
    recent = LLMCall.created_at >= func.now() - timedelta(days=RECOVERY_DAYS)
    rows = session.execute(
        select(LLMCall, recent.label("recent"))
        .where(
            LLMCall.seat == seat_name,
            LLMCall.task == task,
            LLMCall.status.in_(statuses),
            LLMCall.mode == "api",
            LLMCall.delivery == "sync",
            # Belt and braces next to the logged seat_revision: the same cell settings only.
            LLMCall.provider == storage.provider,
            LLMCall.requested_model == storage.requested_model,
            LLMCall.effort == storage.effort,
            or_(recent, pending),
        )
        .order_by(LLMCall.created_at, LLMCall.id)
    ).all()
    return [(row, bool(is_recent)) for row, is_recent in rows]


def _failed_requests(
    session: Session,
    *,
    seat_name: str,
    storage: StorageSeat,
    task: str,
    pending: TextClause,
) -> list[tuple[list[LLMCall], bool]]:
    """``(attempts, recent)`` per paid request of this seat whose indexed attempts all failed
    and whose last one has a reply the provider rejected (``INVALID``: the repairs ran out, or
    the worker died before the next one). The live path stores such a group as failed attempts
    keeping that reply's per-document items (teacher data); recovery does the same when the
    worker died first (Round 2 review: recovery read only OK calls, so the rejected reply's
    available decisions were lost and the documents bought again at once)."""
    last = _replayable_calls(
        session,
        seat_name=seat_name,
        storage=storage,
        task=task,
        statuses=("INVALID",),
        pending=pending,
    )
    if not last:
        return []
    recent = {row.id: is_recent for row, is_recent in last}
    attempts: dict[str, list[LLMCall]] = {}
    for call in session.scalars(
        select(LLMCall)
        .where(
            LLMCall.seat == seat_name,
            LLMCall.task == task,
            LLMCall.request_id.in_(sorted({row.request_id for row, _ in last})),
        )
        .order_by(LLMCall.attempt, LLMCall.created_at, LLMCall.id)
    ):
        attempts.setdefault(call.request_id, []).append(call)
    out = []
    for calls in attempts.values():
        final = calls[-1]
        if final.status != "INVALID" or any(c.status == "OK" for c in calls):
            continue  # a success is replayed as an OK call; an unfinished group is held
        if final.id in recent:
            out.append((calls, recent[final.id]))
    return sorted(out, key=lambda group: (group[0][-1].created_at, str(group[0][-1].id)))


def _read_archive(
    row: LLMCall, *, recent: bool, out: SyncRecovery, pending_ids: set[uuid.UUID]
) -> dict[str, Any] | None:
    """The archived record of ``row``, or None (noted) when it cannot be read.

    A read error and a missing body are different facts (Round 3 advisor ruling). After an
    ``OSError`` (a transient I/O error, an archive being restored) the reply most likely still
    exists: the pending documents are held whatever the call's age and never given up
    automatically (``archive_error:<type>``, with ``:held_past_recovery_days`` once the call is
    older than RECOVERY_DAYS, so a hold that outlasts it is visible in the run output). With no
    archived record of the call (``read_private_bytes`` returns None for a missing file) the
    reply is gone: the documents are held while the call is within RECOVERY_DAYS and given up
    later (``body_missing:given_up``), because paying again is the only way to obtain the
    data."""
    try:
        logged = _logged_call(row)
    except OSError as exc:
        out.deferred_document_ids.update(pending_ids)
        note = f"{row.id}:archive_error:{type(exc).__name__}"
        out.calls.append(note if recent else f"{note}:held_past_recovery_days")
        return None
    if logged is not None:
        return logged
    if recent:
        out.deferred_document_ids.update(pending_ids)
    out.calls.append(f"{row.id}:body_missing" + ("" if recent else ":given_up"))
    return None


def _rejected_items(reply: str, ids: list[str]) -> dict[str, Any]:
    """Per-document results of a reply the provider rejected (``runner.failed_reply_items``
    over the logged text), keyed by ``ids``; ``{}`` when it is not JSON with a results list."""
    try:
        data = extract_json(normalize_reply_text(without_nul(reply)))
    except ValueError:
        return {}
    results = data.get("results") if isinstance(data, dict) else None
    wanted = set(ids)
    out: dict[str, Any] = {}
    for entry in results if isinstance(results, list) else []:
        if isinstance(entry, dict) and str(entry.get("doc_id")) in wanted and "result" in entry:
            out.setdefault(str(entry["doc_id"]), without_nul(entry["result"]))
    return out


def _failure_error(calls: list[LLMCall]) -> str:
    """The failed attempts' error, as the live path words it (``SchemaValidationError``)."""
    final = calls[-1]
    errors = final.validation_errors if isinstance(final.validation_errors, list) else []
    return (
        f"{final.provider}/{final.requested_model}/{final.mode}: output invalid after "
        f"{max(len(calls) - 1, 0)} repair retries: {errors[:3]} (replayed from the call log)"
    )


def _split_failure(exc: BatchSplitError) -> str:
    """The error of the failed attempts (or decisions) stored for an ``OK`` paid reply that does
    not split by document id (a duplicated, unknown or missing id), as the live path words it.

    Recovery stores such a reply as the live path stores that failed group: every current
    document a failed attempt with the call id, the archived reply as the run's raw_json and no
    per-document raw output. No first occurrence is salvaged: a duplicated id means the model
    misattributed a result, and a mislabelled teacher example is worse than a dropped one (Round
    3 advisor ruling). The documents are not sent again in this run; the next run retries them,
    as after a live failure."""
    return f"{exc} (replayed from the call log)"


def without_nul(value: Any) -> Any:
    """``value`` with every NUL (in strings nested in mappings and lists) replaced by U+FFFD."""
    if isinstance(value, str):
        return value.replace("\x00", "\ufffd") if "\x00" in value else value
    if isinstance(value, dict):
        return {without_nul(k): without_nul(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [without_nul(v) for v in value]
    return value


def run_call_ids(session: Session, *, seat_name: str, run_id: str) -> dict[str, bool]:
    """This seat's paid calls in ``run_id`` (from their reservations, which exist before
    dispatch), each mapped to whether the provider may have billed it: True unless the
    reservation was released (never sent, or rejected before inference)."""
    released = aliased(LLMCostLedger)
    rows = session.execute(
        select(
            LLMCostLedger.call_id,
            exists().where(
                released.reservation_id == LLMCostLedger.id, released.entry == "release"
            ),
        ).where(
            LLMCostLedger.entry == "reserve",
            LLMCostLedger.seat == seat_name,
            LLMCostLedger.run_id == run_id,
            LLMCostLedger.call_id.is_not(None),
        )
    ).all()
    return {str(call_id): not was_released for call_id, was_released in rows}


def _sent_block_hashes(
    logged: dict[str, Any],
    prompt: str,
    schema: dict[str, Any],
    refs: list[dict[str, Any]],
    task: str = TASK,
) -> list[str] | str:
    """The SHA-256 of the block sent for each of the call's documents (``refs``, in order), as
    referenced by the archived request, or why the archived request cannot be matched to the
    current contract (``contract_changed`` / ``request_unverified``).

    The archived prompt is the prompt as sent with each block replaced by its reference, redacted
    like everything MI logs, so the prefix, the references and the id list are compared
    redacted."""
    request = logged.get("request")
    sent = request.get("prompt") if isinstance(request, dict) else None
    if not isinstance(sent, str):
        return "request_unverified"
    prefix = redact(static_prefix(task, prompt, schema))
    if not sent.startswith(prefix):
        return "contract_changed"
    hashes = [ref.get("block_sha256") for ref in refs]
    if not all(isinstance(digest, str) and _SHA256.fullmatch(digest) for digest in hashes):
        return "request_unverified"
    ids = [str(ref["id"]) for ref in refs]
    expected = (
        prefix + redact(document_references(refs)) + redact(documents_suffix_tail(schema, ids))
    )
    rest = sent[len(expected) :]
    if not sent.startswith(expected) or (rest and not rest.startswith(REPAIR_HEADER)):
        return "request_unverified"
    return [str(digest) for digest in hashes]


def _archived_annotation_request(
    schema_id: str | None, logged: dict[str, Any], refs: list[dict[str, Any]]
) -> tuple[AnnotationContract, dict[str, Any], list[str]] | str:
    """Match both the log's schema ID and its rendered request fingerprint."""
    ids = [str(ref["id"]) for ref in refs]
    for contract in (*ANNOTATION_CONTRACTS, *ARCHIVED_ANNOTATION_CONTRACTS):
        schema = batch_schema(contract.json_schema, ids)
        if schema_version(schema) != schema_id:
            continue
        prompt = f"{contract.prompt.strip()}\n\n{BATCH_INSTRUCTION}"
        hashes = _sent_block_hashes(logged, prompt, schema, refs)
        if hashes == "contract_changed":
            continue
        return hashes if isinstance(hashes, str) else (contract, schema, hashes)
    return "contract_changed"


SelectionFor = Callable[[list[Document]], dict[str, dict[str, Any]]]
ReaskNow = Callable[[list[Document], dict[str, Any], str], dict[str, dict[str, Any]] | None]


def recover_sync_calls(
    session: Session,
    *,
    seat_name: str,
    storage: StorageSeat,
    provider: APIProvider,
    selection_for: SelectionFor | None = None,
    reask_now: ReaskNow | None = None,
) -> SyncRecovery:
    """Store the results of this seat's paid sync calls that never reached storage.

    Q11a: a replayed annotation is stored like the live path stores it: with the selection
    snapshot archived with its call (``caller.selection``; ``selection_for`` recomputes it,
    marked ``reconstructed``, for a call archived without one), with the outcome of the paid
    quote re-ask the call's reply led to (replayed from the re-ask's own logged reply, or made
    now through ``reask_now`` when the worker died before making it and the contract still
    counts toward completion), and under the call's full document membership
    (``call_document_ids``). Archive-only results are recorded in ``calls``.

    Q11a Round 2: a call older than RECOVERY_DAYS is replayed while it has a pending document
    (see ``_replayable_calls``), and a paid request whose replies were all rejected is stored
    as failed attempts with its last reply's per-document items, like the live path stores it
    (``_recover_failed_annotations``)."""
    out = SyncRecovery()
    _repair_call_index(session, seat_name, storage)
    held, unresolved = _unresolved_holds(session, seat_name)
    out.deferred_document_ids.update(held)
    out.calls.extend(unresolved)
    pending_sql = _annotation_pending(storage)
    calls = _replayable_calls(
        session,
        seat_name=seat_name,
        storage=storage,
        task=TASK,
        statuses=("OK",),
        pending=pending_sql,
    )
    processed = _processed_pairs(session, [str(row.id) for row, _ in calls])
    for row, recent in calls:
        call_id = str(row.id)
        refs = [r for r in row.document_refs or [] if isinstance(r, dict) and r.get("id")]
        if not refs:
            continue
        ids = [str(r["id"]) for r in refs]
        try:
            docs = [session.get(Document, uuid.UUID(i)) for i in ids]
        except ValueError:
            continue
        # Recheck the owner policy on replay. Withheld documents' batchmates stay recoverable.
        withheld = sum(
            doc is not None
            and withholds_premium_body(doc.meta)
            and (call_id, str(doc.id)) not in processed
            for doc in docs
        )
        if withheld:
            out.calls.append(f"{call_id}:premium_withheld={withheld}")
        # These documents still exist and lack this call's result and a success accepted
        # by the active contract. Older attempts of other calls (e.g. a discarded one) do
        # not hide a newer paid result; a deleted batchmate leaves the others recoverable.
        pending = [
            (index, doc)
            for index, doc in enumerate(docs)
            if doc is not None
            and not withholds_premium_body(doc.meta)
            and (call_id, str(doc.id)) not in processed
            and not _has_success(session, doc, storage)
        ]
        if not pending:
            continue
        logged = _read_archive(
            row, recent=recent, out=out, pending_ids={doc.id for _, doc in pending}
        )
        if logged is None:
            continue
        # The same cell identity only: a model/effort/options change is a new seat revision,
        # and calls logged before the revision was recorded are never replayed.
        if logged.get("seat_revision") != storage.seat_revision:
            out.calls.append(f"{call_id}:seat_revision_changed")
            continue
        request = _archived_annotation_request(row.schema_version, logged, refs)
        if isinstance(request, str):
            out.calls.append(f"{call_id}:{request}")
            continue
        contract, schema, hashes = request
        identity = (contract.template_sha, contract.schema_version)
        counts_as_done = identity in _DONE_IDENTITIES
        pending = _pending_for_contract(session, pending, storage, identity)
        # Per document: only an input that still renders exactly as it was sent.
        current = [
            doc
            for index, doc in pending
            if doc.content_version == refs[index].get("content_version")
            and doc.text_sha256 == refs[index].get("text_sha256")
            and block_sha256(to_llm_document(doc)) == hashes[index]
        ]
        changed = len(pending) - len(current)
        if changed:
            out.calls.append(f"{call_id}:documents_changed={changed}")
        deleted = sum(doc is None for doc in docs)
        if deleted:
            out.calls.append(f"{call_id}:documents_deleted={deleted}")
        if not current:
            continue
        pending_ids = {doc.id for _, doc in pending}
        response = logged.get("response") or {}
        text = response.get("text") if isinstance(response, dict) else None
        if not isinstance(text, str):
            if recent:
                out.deferred_document_ids.update(pending_ids)
            out.calls.append(f"{call_id}:body_missing" + ("" if recent else ":given_up"))
            continue
        # Sanitize raw NULs before parsing and JSON-escaped NULs after decoding.
        text = normalize_reply_text(without_nul(text))
        try:
            data, errors = parse_and_validate(text, schema)
        except (LLMError, ValueError) as exc:
            out.calls.append(f"{call_id}:invalid:{type(exc).__name__}")
            continue
        if errors and not _tolerated(errors, contract.tolerated_errors):
            out.calls.append(f"{call_id}:invalid")
            continue
        data = without_nul(data)
        provenance = Provenance(
            task=TASK,
            provider=row.provider,
            mode=row.mode,
            model=row.requested_model,
            prompt_sha=row.prompt_sha or "",
            schema_version=row.schema_version or "",
            latency_ms=int(row.latency_ms or 0),
            request_id=row.request_id,
            created_at=row.created_at.isoformat(),
            attempts=int(row.attempt or 1),
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            usage=logged.get("usage"),
            usd=str(row.usd) if row.usd is not None else None,
            price_version=row.price_version,
            resolved_model=row.resolved_model,
            call_ids=(call_id,),
        )
        recoverable = {str(doc.id) for doc in current}
        try:
            items = split(LLMResult(data=data, text=text, provenance=provenance), ids)
        except BatchSplitError as exc:
            # Round 3: the reply does not map one-to-one onto the call's documents (a duplicated
            # id passes the JSON schema). Stored as the live path stores that failed group (see
            # _split_failure), not skipped: the documents were bought again at once.
            try:
                store_batch_annotations(
                    session,
                    docs=current,
                    seat_config=storage,
                    errors_by_doc_id=dict.fromkeys(recoverable, _split_failure(exc)),
                    batch_result=LLMResult(data=data, text=text, provenance=provenance),
                    provenance=provenance,
                    prompt=contract.prompt,
                    schema_version=contract.schema_version,
                    extra_data_by_doc_id=_selection_snapshot(logged, current, selection_for),
                    call_document_ids=[uuid.UUID(i) for i in ids],
                )
                session.commit()
            except (LLMError, ValueError) as error:
                session.rollback()
                out.calls.append(f"{call_id}:invalid:{type(error).__name__}")
                continue
            except SQLAlchemyError as error:
                session.rollback()
                out.deferred_document_ids.update(pending_ids)
                out.calls.append(f"{call_id}:storage_error:{type(error).__name__}")
                continue
            out.deferred_document_ids.update(doc.id for doc in current)
            out.calls.append(f"{call_id}:recovered_failed={len(current)}:{type(exc).__name__}")
            continue
        try:
            kept = {k: v for k, v in items.items() if k in recoverable}
            extras = _selection_snapshot(logged, current, selection_for)
            reasks: dict[str, dict[str, Any]] = {}
            summaries: dict[str, dict[str, Any]] = {}
            if contract.tolerated_errors is not None:  # schema v2: per-entity validation
                summaries, held_summary = _recover_reask(
                    session,
                    row,
                    logged,
                    current,
                    kept,
                    held=out.deferred_document_ids,
                    reask_now=reask_now if counts_as_done else None,
                    schema_version=contract.schema_version,
                    summary=True,
                )
                if held_summary:
                    out.deferred_document_ids.update(pending_ids)
                    out.calls.append(f"{call_id}:summary_reask_unresolved")
                    continue
                from dataclasses import replace

                from mi.annotation.store import _with_reasked_quotes
                from mi.llm.batching import BatchItem

                repaired = {
                    key: (
                        replace(
                            item,
                            data=_with_reasked_quotes(
                                item.data, summaries.get(key), mask_truncated=True
                            ),
                        )
                        if isinstance(item, BatchItem)
                        else _with_reasked_quotes(item, summaries.get(key), mask_truncated=True)
                    )
                    for key, item in kept.items()
                }
                reasks, held_reask = _recover_reask(
                    session,
                    row,
                    logged,
                    current,
                    repaired,
                    held=out.deferred_document_ids,
                    reask_now=reask_now if counts_as_done else None,
                    schema_version=contract.schema_version,
                    allow_pre_q11l=contract.version in {"v2", "v3", "v4", "v5", "v5.1"},
                )
                if held_reask:
                    # The re-ask this reply led to may have been billed and is still open:
                    # store these documents once its outcome is known.
                    out.deferred_document_ids.update(pending_ids)
                    out.calls.append(f"{call_id}:reask_unresolved")
                    continue
            for key, record in summaries.items():
                reasks.setdefault(key, {}).update(record)
            written = store_batch_annotations(
                session,
                docs=current,
                seat_config=storage,
                items_by_doc_id=kept,
                deduplicate=True,
                prompt=contract.prompt,
                schema_version=contract.schema_version,
                extra_data_by_doc_id=extras,
                reask_by_doc_id=reasks,
                # Every document the paid call saw, not only those stored now (Q5 reads the
                # run's document_ids as the call's membership).
                call_document_ids=[uuid.UUID(i) for i in ids],
            )
            session.commit()
        except (LLMError, ValueError) as exc:
            session.rollback()
            out.calls.append(f"{call_id}:invalid:{type(exc).__name__}")
            continue
        except SQLAlchemyError as exc:
            session.rollback()
            # A storage failure leaves the paid result available for replay on the next run.
            out.deferred_document_ids.update(pending_ids)
            out.calls.append(f"{call_id}:storage_error:{type(exc).__name__}")
            continue
        current_ids = {doc.id for doc in current}
        recovered = sum(1 for a in written if a.ok and a.document_id in current_ids)
        if counts_as_done:
            out.documents += recovered
        outcome = "recovered" if counts_as_done else "recovered_archived"
        out.calls.append(f"{call_id}:{outcome}={recovered}")
    for attempts, recent in _failed_requests(
        session, seat_name=seat_name, storage=storage, task=TASK, pending=pending_sql
    ):
        _recover_failed_annotations(
            session, out, attempts, recent=recent, storage=storage, selection_for=selection_for
        )
    return out


def _recover_failed_annotations(
    session: Session,
    out: SyncRecovery,
    attempts: list[LLMCall],
    *,
    recent: bool,
    storage: StorageSeat,
    selection_for: SelectionFor | None,
) -> None:
    """Store a paid annotation request whose replies were all rejected (``_failed_requests``)
    as the live path stores it: every current document a failed attempt, with the last
    reply's per-document item as its raw output, the request's call ids and its selection
    snapshot. Its documents are not sent again in this run (``deferred_document_ids``)."""
    final = attempts[-1]
    note = str(final.id)
    call_ids = [str(call.id) for call in attempts]
    refs = [r for r in final.document_refs or [] if isinstance(r, dict) and r.get("id")]
    ids = [str(r["id"]) for r in refs]
    try:
        docs = [session.get(Document, uuid.UUID(i)) for i in ids]
    except ValueError:
        return
    processed = _processed_pairs(session, call_ids)
    pending = [
        (index, doc)
        for index, doc in enumerate(docs)
        if doc is not None
        and not withholds_premium_body(doc.meta)
        and doc.id not in out.deferred_document_ids
        and not any((call, str(doc.id)) in processed for call in call_ids)
        and not _has_success(session, doc, storage)
    ]
    if not pending:
        return
    logged = _read_archive(
        final, recent=recent, out=out, pending_ids={doc.id for _, doc in pending}
    )
    if logged is None:
        return
    if logged.get("seat_revision") != storage.seat_revision:
        out.calls.append(f"{note}:seat_revision_changed")
        return
    request = _archived_annotation_request(final.schema_version, logged, refs)
    if isinstance(request, str):
        out.calls.append(f"{note}:{request}")
        return
    contract, _, hashes = request
    pending = _pending_for_contract(
        session, pending, storage, (contract.template_sha, contract.schema_version)
    )
    current = [
        doc
        for index, doc in pending
        if doc.content_version == refs[index].get("content_version")
        and doc.text_sha256 == refs[index].get("text_sha256")
        and block_sha256(to_llm_document(doc)) == hashes[index]
    ]
    if len(current) < len(pending):
        out.calls.append(f"{note}:documents_changed={len(pending) - len(current)}")
    if not current:
        return
    pending_ids = {doc.id for _, doc in pending}
    response = logged.get("response") or {}
    reply = response.get("text") if isinstance(response, dict) else None
    keys = [str(doc.id) for doc in current]
    error = _failure_error(attempts)
    try:
        store_batch_annotations(
            session,
            docs=current,
            seat_config=storage,
            errors_by_doc_id=dict.fromkeys(keys, error),
            raw_by_doc_id=_rejected_items(reply, keys) if isinstance(reply, str) else {},
            resolved_model=storage.requested_model,
            prompt=contract.prompt,
            schema_version=contract.schema_version,
            provenance={"call_ids": call_ids},
            extra_data_by_doc_id=_selection_snapshot(logged, current, selection_for),
            call_document_ids=[uuid.UUID(i) for i in ids],
        )
        session.commit()
    except (LLMError, ValueError) as exc:
        session.rollback()
        out.calls.append(f"{note}:invalid:{type(exc).__name__}")
        return
    except SQLAlchemyError as exc:
        session.rollback()
        out.deferred_document_ids.update(pending_ids)
        out.calls.append(f"{note}:storage_error:{type(exc).__name__}")
        return
    # The live path never retries a failed group in the same invocation.
    out.deferred_document_ids.update(doc.id for doc in current)
    out.calls.append(f"{note}:recovered_failed={len(current)}")


# (call id, document id) pairs whose triage decision is stored: a decision whose provenance
# lists the call id.
_TRIAGE_PROCESSED = text(
    """
    SELECT DISTINCT c.call_id, t.document_id::text FROM annotation_triage t
    CROSS JOIN LATERAL jsonb_array_elements_text(t.provenance->'call_ids') AS c(call_id)
    WHERE t.stage = 'llm' AND jsonb_typeof(t.provenance->'call_ids') = 'array'
      AND c.call_id = ANY(:ids)
    """
)


def recover_triage_calls(
    session: Session,
    *,
    seat_name: str,
    storage: StorageSeat,
    provider: APIProvider,
    policy: Any,
) -> SyncRecovery:
    """Store the decisions of this triage seat's paid sync calls that never reached storage
    (Q11a: a paid triage decision is never lost and bought again).

    The same checks as for annotation calls: the seat's own OK sync calls of task
    ``annotation_triage`` under its current seat revision, an archived request that matches the
    triage prompt and schema, and per document an input that still renders (lead excerpt and
    metadata, ``triage_document``) to the block that was sent. Documents of calls whose outcome
    is unknown are held. Stored with the call's full membership.

    Q11a Round 2: the input is rendered under the selection policy archived with the call
    (``caller.triage_policy``: a later ``lead_chars`` change is not a changed document), a call
    older than RECOVERY_DAYS is replayed while it has a pending document, and a request whose
    replies were all rejected is stored as failed decisions with its last reply's items."""
    from mi.annotation.triage import TRIAGE_TASK, TRIAGE_TEMPLATE_SHA

    out = SyncRecovery()
    _repair_call_index(session, seat_name, storage)
    held, unresolved = _unresolved_holds(session, seat_name)
    out.deferred_document_ids.update(held)
    out.calls.extend(unresolved)
    pending_sql = _triage_pending(storage, TRIAGE_TEMPLATE_SHA)
    calls = _replayable_calls(
        session,
        seat_name=seat_name,
        storage=storage,
        task=TRIAGE_TASK,
        statuses=("OK",),
        pending=pending_sql,
    )
    for row, recent in calls:
        _replay_triage(session, out, [row], recent=recent, storage=storage, policy=policy)
    for attempts, recent in _failed_requests(
        session, seat_name=seat_name, storage=storage, task=TRIAGE_TASK, pending=pending_sql
    ):
        _replay_triage(session, out, attempts, recent=recent, storage=storage, policy=policy)
    return out


def _call_policy(logged: dict[str, Any], policy: Any) -> Any:
    """The selection policy a triage call rendered its inputs under (archived with the call as
    ``caller.triage_policy``); ``policy`` for a call archived without one."""
    from mi.annotation.selection import SelectionPolicy, SelectionPolicyError

    caller = logged.get("caller")
    archived = caller.get("triage_policy") if isinstance(caller, dict) else None
    if isinstance(archived, dict):
        try:
            return SelectionPolicy.from_mapping(archived)
        except (SelectionPolicyError, TypeError):
            pass
    return policy


def _replay_triage(
    session: Session,
    out: SyncRecovery,
    attempts: list[LLMCall],
    *,
    recent: bool,
    storage: StorageSeat,
    policy: Any,
) -> None:
    """Store one paid triage request from the call log: an OK call's decisions, or (several
    rejected attempts) failed decisions keeping the last reply's per-document items, as the
    live path stores a failed group; those documents are not sent again in this run."""
    from mi.annotation.prompts import PER_RESULT_ERRORS
    from mi.annotation.triage import (
        TRIAGE_PROMPT,
        TRIAGE_PROMPT_V1,
        TRIAGE_PROMPT_V2,
        TRIAGE_PROMPT_V3,
        TRIAGE_PROMPT_V4,
        TRIAGE_PROMPT_V5,
        TRIAGE_PROMPT_V6,
        TRIAGE_PROMPT_V7,
        TRIAGE_PROMPT_VERSION,
        TRIAGE_SCHEMA,
        TRIAGE_TASK,
        TRIAGE_TEMPLATE_SHA,
        _source_slugs,
        store_triage_results,
        triage_document,
    )
    from mi.db.models import AnnotationTriage

    final = attempts[-1]
    failed = final.status != "OK"
    call_id = str(final.id)
    call_ids = [str(call.id) for call in attempts]
    refs = [r for r in final.document_refs or [] if isinstance(r, dict) and r.get("id")]
    if not refs:
        return
    ids = [str(r["id"]) for r in refs]
    try:
        docs = [session.get(Document, uuid.UUID(i)) for i in ids]
    except ValueError:
        return
    processed = {
        (str(c), str(d)) for c, d in session.execute(_TRIAGE_PROCESSED, {"ids": call_ids}).all()
    }

    def decided(doc: Document) -> bool:
        return (
            session.scalar(
                select(AnnotationTriage.id)
                .where(
                    AnnotationTriage.document_id == doc.id,
                    AnnotationTriage.content_version == doc.content_version,
                    AnnotationTriage.stage == "llm",
                    AnnotationTriage.status == "ok",
                    AnnotationTriage.seat_revision == storage.seat_revision,
                    AnnotationTriage.template_sha == TRIAGE_TEMPLATE_SHA,
                )
                .limit(1)
            )
            is not None
        )

    pending = [
        (index, doc)
        for index, doc in enumerate(docs)
        if doc is not None
        and not withholds_premium_body(doc.meta)
        and not any((call, str(doc.id)) in processed for call in call_ids)
        # A failed request's documents are stored only once no other call holds them.
        and not (failed and doc.id in out.deferred_document_ids)
        and not decided(doc)
    ]
    if not pending:
        return
    pending_ids = {doc.id for _, doc in pending}
    schema = batch_schema(TRIAGE_SCHEMA, ids)
    if schema_version(schema) != final.schema_version:
        out.calls.append(f"{call_id}:contract_changed")
        return
    logged = _read_archive(final, recent=recent, out=out, pending_ids=pending_ids)
    if logged is None:
        return
    if logged.get("seat_revision") != storage.seat_revision:
        out.calls.append(f"{call_id}:seat_revision_changed")
        return
    for version, template in (
        (TRIAGE_PROMPT_VERSION, TRIAGE_PROMPT),
        ("triage-v7", TRIAGE_PROMPT_V7),
        ("triage-v6", TRIAGE_PROMPT_V6),
        ("triage-v5", TRIAGE_PROMPT_V5),
        ("triage-v4", TRIAGE_PROMPT_V4),
        ("triage-v3", TRIAGE_PROMPT_V3),
        ("triage-v2", TRIAGE_PROMPT_V2),
        ("triage-v1", TRIAGE_PROMPT_V1),
    ):
        prompt = f"{template.strip()}\n\n{BATCH_INSTRUCTION}"
        template_sha = sha256_hex(template.strip())
        hashes = _sent_block_hashes(logged, prompt, schema, refs, task=TRIAGE_TASK)
        if not isinstance(hashes, str):
            template_version = version
            break
    if isinstance(hashes, str):
        out.calls.append(f"{call_id}:{hashes}")
        return
    # The inputs as the call rendered them: its own lead excerpt length (Round 2 review: a
    # lead_chars change made unchanged documents look changed, so they were bought again).
    call_policy = _call_policy(logged, policy)
    slugs = _source_slugs(session, [doc for _, doc in pending])
    llm_docs = {}
    current = []
    # Each v5 detector must match the exact input that was sent under the archived policy.
    renderers = (
        ({},)
        if template_version in ("triage-v7", "triage-v8")
        else ({"v6_q11m": True},)
        if template_version == "triage-v6"
        else (
            {"v5_q11k": True},
            {"previous_v5": True},
            {"expanded_v5": True},
            {"original_v5": True},
        )
        if template_version == "triage-v5"
        else ({"legacy": True},)
    )
    for index, doc in pending:
        ref = refs[index]
        if (
            ref.get("content_version") != doc.content_version
            or ref.get("text_sha256") != doc.text_sha256
        ):
            continue
        for renderer in renderers:
            llm_doc = triage_document(
                doc, source_slug=slugs.get(doc.source_id), policy=call_policy, **renderer
            )
            if block_sha256(llm_doc) == hashes[index]:
                current.append(doc)
                llm_docs[str(doc.id)] = llm_doc
                break
    if len(current) < len(pending):
        out.calls.append(f"{call_id}:documents_changed={len(pending) - len(current)}")
    if not current:
        return
    response = logged.get("response") or {}
    reply = response.get("text") if isinstance(response, dict) else None
    keys = [str(doc.id) for doc in current]
    store: dict[str, Any] = {
        "docs": current,
        "llm_docs": llm_docs,
        "seat": final.seat,
        "seat_revision": storage.seat_revision,
        "provider": storage.provider,
        "mode": storage.mode,
        "model": final.requested_model,
        "policy": call_policy,
        "call_document_ids": ids,
        "prompt_version": template_version,
        "template_sha": template_sha,
    }
    if failed:
        # The live path's failed group: every document failed, the last reply's items kept.
        try:
            store_triage_results(
                session,
                errors=dict.fromkeys(keys, _failure_error(attempts)),
                raw_by_doc_id=_rejected_items(reply, keys) if isinstance(reply, str) else {},
                provenance={"call_ids": call_ids},
                **store,
            )
            session.commit()
        except (LLMError, ValueError) as exc:
            session.rollback()
            out.calls.append(f"{call_id}:invalid:{type(exc).__name__}")
            return
        except SQLAlchemyError as exc:
            session.rollback()
            out.deferred_document_ids.update(pending_ids)
            out.calls.append(f"{call_id}:storage_error:{type(exc).__name__}")
            return
        out.deferred_document_ids.update(doc.id for doc in current)
        out.calls.append(f"{call_id}:recovered_failed={len(current)}")
        return
    if not isinstance(reply, str):
        if recent:
            out.deferred_document_ids.update(pending_ids)
        out.calls.append(f"{call_id}:body_missing" + ("" if recent else ":given_up"))
        return
    reply = normalize_reply_text(without_nul(reply))
    try:
        data, errors = parse_and_validate(reply, schema)
    except (LLMError, ValueError) as exc:
        out.calls.append(f"{call_id}:invalid:{type(exc).__name__}")
        return
    if errors and not _tolerated(errors, PER_RESULT_ERRORS):
        out.calls.append(f"{call_id}:invalid")
        return
    provenance = Provenance(
        task=TRIAGE_TASK,
        provider=final.provider,
        mode=final.mode,
        model=final.requested_model,
        prompt_sha=final.prompt_sha or "",
        schema_version=final.schema_version or "",
        latency_ms=int(final.latency_ms or 0),
        request_id=final.request_id,
        created_at=final.created_at.isoformat(),
        attempts=int(final.attempt or 1),
        input_tokens=final.input_tokens,
        output_tokens=final.output_tokens,
        usage=logged.get("usage"),
        usd=str(final.usd) if final.usd is not None else None,
        price_version=final.price_version,
        resolved_model=final.resolved_model,
        call_ids=(call_id,),
    )
    data = without_nul(data)
    try:
        items = split(LLMResult(data=data, text=reply, provenance=provenance), ids)
    except BatchSplitError as exc:
        # Round 3: an OK reply with a duplicated (or unknown, or missing) document id is stored
        # as the live path stores that failed group (see _split_failure), never skipped and
        # bought again at once.
        try:
            store_triage_results(
                session,
                errors=dict.fromkeys(keys, _split_failure(exc)),
                raw_batch=data,
                provenance=provenance,
                **store,
            )
            session.commit()
        except (LLMError, ValueError) as error:
            session.rollback()
            out.calls.append(f"{call_id}:invalid:{type(error).__name__}")
            return
        except SQLAlchemyError as error:
            session.rollback()
            out.deferred_document_ids.update(pending_ids)
            out.calls.append(f"{call_id}:storage_error:{type(error).__name__}")
            return
        out.deferred_document_ids.update(doc.id for doc in current)
        out.calls.append(f"{call_id}:recovered_failed={len(current)}:{type(exc).__name__}")
        return
    try:
        stored = store_triage_results(
            session,
            items={k: v for k, v in items.items() if k in set(keys)},
            provenance=provenance,
            **store,
        )
        session.commit()
    except (LLMError, ValueError) as exc:
        session.rollback()
        out.calls.append(f"{call_id}:invalid:{type(exc).__name__}")
        return
    except SQLAlchemyError as exc:
        session.rollback()
        out.deferred_document_ids.update(pending_ids)
        out.calls.append(f"{call_id}:storage_error:{type(exc).__name__}")
        return
    recovered = sum(r.status == "ok" for r in stored)
    out.documents += recovered
    out.calls.append(f"{call_id}:recovered={recovered}")


def _selection_snapshot(
    logged: dict[str, Any], docs: list[Document], selection_for: SelectionFor | None
) -> dict[str, dict[str, Any]]:
    """The per-document ``data["selection"]`` the live run computed for this call (archived
    with it as ``caller.selection``); recomputed through ``selection_for`` (and marked
    ``reconstructed``) for documents the archive has none for."""
    caller = logged.get("caller")
    snapshot = caller.get("selection") if isinstance(caller, dict) else None
    out: dict[str, dict[str, Any]] = {}
    missing = []
    for doc in docs:
        flags = snapshot.get(str(doc.id)) if isinstance(snapshot, dict) else None
        if isinstance(flags, dict) and isinstance(flags.get("selection"), dict):
            out[str(doc.id)] = {"selection": {**flags["selection"], "recovered": True}}
        else:
            missing.append(doc)
    if missing and selection_for is not None:
        for key, flags in selection_for(missing).items():
            selection = flags.get("selection") if isinstance(flags, dict) else None
            if isinstance(selection, dict):
                out[key] = {"selection": {**selection, "recovered": True, "reconstructed": True}}
    return out


def _linked_reask_calls(
    session: Session, row: LLMCall, document_ids: list[str], *, task: str | None = None
) -> tuple[list[tuple[LLMCall, dict[str, Any]]], bool]:
    """``(linked, unknown)``: the logged quote re-ask calls of this seat that name ``row`` in
    ``caller.reask_of``, and whether a re-ask of the same documents (``document_ids``) made
    since ``row`` could not be read. The link lives only in the archive, so an unreadable
    candidate may be this reply's paid repair (Round 2 review: a transient read error made
    recovery treat a settled re-ask as absent and buy it again). As in ``_read_archive``
    (Round 3): a read error leaves it unknown whatever its age; a missing body only within
    RECOVERY_DAYS (after that the repair is gone and is made again)."""
    from mi.annotation.runner import REASK_TASK

    if not document_ids:
        return [], False
    recent = LLMCall.created_at >= func.now() - timedelta(days=RECOVERY_DAYS)
    candidates = session.execute(
        select(LLMCall, recent.label("recent"))
        .where(
            LLMCall.seat == row.seat,
            LLMCall.task == (task or REASK_TASK),
            LLMCall.mode == "api",
            LLMCall.delivery == "sync",
            LLMCall.created_at >= row.created_at,
            # A re-ask sends the documents whose quotes it repairs (no age limit: an old paid
            # reply's re-ask is found as long as the reply is replayed).
            or_(*(LLMCall.document_refs.contains([{"id": i}]) for i in document_ids)),
        )
        .order_by(LLMCall.created_at, LLMCall.id)
    ).all()
    linked = []
    unknown = False
    for candidate, is_recent in candidates:
        try:
            logged = _logged_call(candidate)
        except OSError:
            unknown = True  # its reply most likely still exists, whatever its age
            continue
        if logged is None:  # no archived body: it may still be written within RECOVERY_DAYS
            unknown = unknown or bool(is_recent)
            continue
        caller = logged.get("caller")
        parents = caller.get("reask_of") if isinstance(caller, dict) else None
        if isinstance(parents, list) and str(row.id) in parents:
            linked.append((candidate, logged))
    return linked, unknown


def _charged_allocation_reask(session: Session, row: LLMCall) -> bool:
    """A reservation survived even though the continuation's archive could not be found."""
    from mi.annotation.runner import ALLOCATION_REASK_LINK

    closed = aliased(LLMCostLedger)
    return bool(
        session.scalar(
            select(LLMCostLedger.id)
            .where(
                LLMCostLedger.seat == row.seat,
                LLMCostLedger.entry == "reserve",
                LLMCostLedger.delivery == "sync",
                LLMCostLedger.document_refs.contains([{ALLOCATION_REASK_LINK: [str(row.id)]}]),
                ~exists().where(
                    closed.reservation_id == LLMCostLedger.id,
                    closed.entry == "release",
                ),
            )
            .limit(1)
        )
    )


def _recover_reask(
    session: Session,
    row: LLMCall,
    logged: dict[str, Any],
    docs: list[Document],
    items: dict[str, Any],
    *,
    held: set[uuid.UUID],
    reask_now: ReaskNow | None,
    schema_version: str,
    summary: bool = False,
    allow_pre_q11l: bool = True,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """``(re-ask records, held)`` for a replayed v2 annotation reply.

    The re-ask a live run makes for this reply is deterministic in (documents, reply)
    (``runner.reask_documents``). A logged re-ask call naming this call is replayed from its
    own archived reply after verifying the request under the contract used at dispatch and
    validating its reply. A logged re-ask whose archive cannot be read (a read error whatever
    its age, a missing body within RECOVERY_DAYS) holds them, since it may be that repair; a
    re-ask whose calls all failed is recorded as
    failed; a re-ask still open in the ledger holds the documents; with none at all (the
    worker died first) it is made now."""
    from mi.annotation.prompts import PER_RESULT_ERRORS
    from mi.annotation.runner import (
        SUMMARY_REASK_PROMPT,
        SUMMARY_REASK_SCHEMA,
        SUMMARY_REASK_TASK,
        quote_reask_contract,
        reask_documents,
        reask_records,
        summary_reask_documents,
        summary_reask_records,
    )

    asked = (
        summary_reask_documents(docs, items)
        if summary
        else reask_documents(docs, items, schema_version=schema_version, include_summaries=False)
    )
    by_id = {str(doc.id): (doc, llm_doc) for doc, llm_doc in asked}
    pre_q11l = (
        reask_documents(
            docs, items, schema_version=schema_version, include_summaries=False, pre_q11l=True
        )
        if allow_pre_q11l and not summary
        else []
    )
    legacy_by_id = {str(doc.id): (doc, llm_doc) for doc, llm_doc in pre_q11l}
    all_asked = legacy_by_id | by_id

    def records_for(asked_, replies_, *, error=None):
        return (
            summary_reask_records(asked_, replies_, error=error)
            if summary
            else reask_records(asked_, replies_, error=error)
        )

    if not all_asked:
        return {}, False
    linked, unknown = _linked_reask_calls(
        session,
        row,
        list(all_asked),
        task=SUMMARY_REASK_TASK if summary else None,
    )
    repair_contracts = (
        [((SUMMARY_REASK_PROMPT, SUMMARY_REASK_SCHEMA), by_id)]
        if summary
        else [
            (quote_reask_contract(schema_version), by_id),
            (quote_reask_contract(schema_version, include_allocations=True), by_id),
            (
                quote_reask_contract(
                    schema_version, include_allocations=True, legacy_allocations=True
                ),
                by_id,
            ),
        ]
    )
    if legacy_by_id:
        repair_contracts.append((quote_reask_contract(schema_version, pre_q11l=True), legacy_by_id))
    for call, record in linked:
        if call.status != "OK":
            continue
        refs = [r for r in call.document_refs or [] if isinstance(r, dict) and r.get("id")]
        ref_ids = [str(r["id"]) for r in refs]
        schema = None
        verified = []
        for (repair_prompt, repair_schema), rendered in repair_contracts:
            if not rendered:
                continue
            prompt = f"{repair_prompt.strip()}\n\n{BATCH_INSTRUCTION}"
            candidate_schema = batch_schema(repair_schema, ref_ids)
            hashes = _sent_block_hashes(record, prompt, candidate_schema, refs, task=call.task)
            if isinstance(hashes, str):
                continue
            # V2 used the same prompt before Q11l. Try both block renderings even
            # when the request envelope already matches.
            schema = candidate_schema
            for doc_id, ref, digest in zip(ref_ids, refs, hashes, strict=True):
                if doc_id not in rendered:
                    continue
                doc, llm_doc = rendered[doc_id]
                if (
                    ref.get("content_version") in (None, doc.content_version)
                    and ref.get("text_sha256") in (None, doc.text_sha256)
                    and block_sha256(llm_doc) == digest
                ):
                    verified.append((doc, llm_doc))
            if verified:
                break
        response = record.get("response") or {}
        text = response.get("text") if isinstance(response, dict) else None
        if schema is None or not isinstance(text, str):
            continue
        text = normalize_reply_text(without_nul(text))
        try:
            data, errors = parse_and_validate(text, schema)
            if errors and not _tolerated(errors, PER_RESULT_ERRORS):
                continue
            provenance = Provenance(
                task=call.task,
                provider=call.provider,
                mode=call.mode,
                model=call.requested_model,
                prompt_sha=call.prompt_sha or "",
                schema_version=call.schema_version or "",
                latency_ms=int(call.latency_ms or 0),
                request_id=call.request_id,
                created_at=call.created_at.isoformat(),
                attempts=int(call.attempt or 1),
                call_ids=(str(call.id),),
            )
            replies = split(
                LLMResult(data=without_nul(data), text=text, provenance=provenance), ref_ids
            )
        except (LLMError, ValueError):
            continue
        records = records_for(verified, replies)
        for doc_id, repair_input in all_asked.items():
            if doc_id not in records:
                records.update(records_for([repair_input], {}, error="re-ask reply not replayable"))
        for record_ in records.values():
            record_["recovered"] = True
        return records, False
    if unknown:
        # A re-ask of these documents is logged but cannot be read now: it may be this
        # reply's paid repair. Hold (the documents wait) rather than buy it again.
        return {}, True
    if linked:  # the re-ask was made and failed: its entities drop as on the live path
        details = [str(call.error) for call, _ in linked if getattr(call, "error", None)]
        error = (
            redact("; ".join(details)) if details else "re-ask call failed before the interruption"
        )
        records = records_for(list(all_asked.values()), {}, error=error)
        return records, False
    if not asked:  # Historical repair discovery is only for replay.
        return {}, False
    if any(doc.id in held for doc, _ in asked):
        return {}, True
    if any("allocation_remaining" in doc.meta for _, doc in asked) and _charged_allocation_reask(
        session, row
    ):
        return records_for(asked, {}, error="paid allocation continuation reply unavailable"), False
    if reask_now is None:
        return records_for(asked, {}, error="re-ask not made before the interruption"), False
    records = reask_now([doc for doc, _ in asked], items, "summary" if summary else schema_version)
    return (records, False) if records is not None else ({}, True)


def _unresolved_holds(session: Session, seat_name: str) -> tuple[set[uuid.UUID], list[str]]:
    """Documents (at the version that was sent) of this seat's paid calls whose outcome is
    unknown, and an ``<id>:unresolved`` note per such call.

    Called after :func:`_repair_call_index`: a reservation still open then has no archived
    reply. Stale reconciliation (each run, after ``runner.STALE_SYNC_AFTER``, or ``mi annotate
    budget --reconcile-stale-hours``) settles it at its estimate; its documents are then
    eligible again, so a lost result is paid for (and counted) once more, never silently."""
    closed = aliased(LLMCostLedger)
    rows = session.execute(
        select(LLMCostLedger.id, LLMCostLedger.call_id, LLMCostLedger.document_refs)
        .where(
            LLMCostLedger.entry == "reserve",
            LLMCostLedger.seat == seat_name,
            # A batch request's open reservation belongs to its job, which holds its documents
            # itself (mi.llm.batch_api.pending_document_ids) and is never reconciled as stale.
            LLMCostLedger.delivery == "sync",
            ~exists().where(
                closed.reservation_id == LLMCostLedger.id,
                closed.entry.in_(("settle", "release")),
            ),
        )
        .order_by(LLMCostLedger.created_at, LLMCostLedger.id)
    ).all()
    sent: dict[uuid.UUID, set[tuple[Any, Any]]] = {}
    notes = []
    for reservation_id, call_id, refs in rows:
        notes.append(f"{call_id or reservation_id}:unresolved")
        for ref in refs if isinstance(refs, list) else ():
            try:
                doc_id = uuid.UUID(str(ref["id"]))
            except (KeyError, TypeError, ValueError):
                continue
            sent.setdefault(doc_id, set()).add((ref.get("content_version"), ref.get("text_sha256")))
    if not sent:
        return set(), notes
    current = session.execute(
        select(Document.id, Document.content_version, Document.text_sha256).where(
            Document.id.in_(sent)
        )
    ).all()
    # A revised document is not held: no unresolved call sent its current version.
    return {doc_id for doc_id, version, sha in current if (version, sha) in sent[doc_id]}, notes


# How ``mi.llm.spend`` closes a reservation from the archived reply of its call (stale
# reconciliation, or an account recovery): the reply is in the archive.
_SETTLED_FROM_ARCHIVE = "stale sync reservation reconciled from its archive"


def _repair_call_index(session: Session, seat_name: str, storage: StorageSeat) -> None:
    """The reservation survives an append followed by a failed call-index insert.

    Within RECOVERY_DAYS every unindexed or still open reservation of the seat is looked up in
    the archive. An older one is looked up when it is unindexed and was settled from its
    archived reply (Q11a Round 2: no age limit for an archived reply; a reservation settled at
    its estimate has no reply to index, so it is not read on every run)."""
    engine = session.get_bind()
    assert isinstance(engine, Engine)
    closed = aliased(LLMCostLedger)
    from_archive = aliased(LLMCostLedger)
    indexed = exists().where(LLMCall.id == LLMCostLedger.call_id)
    rows = session.execute(
        select(LLMCostLedger, indexed).where(
            LLMCostLedger.entry == "reserve",
            LLMCostLedger.delivery == "sync",
            LLMCostLedger.seat == seat_name,
            LLMCostLedger.provider == storage.provider,
            LLMCostLedger.model == storage.requested_model,
            LLMCostLedger.call_id.is_not(None),
            or_(
                and_(
                    LLMCostLedger.created_at >= func.now() - timedelta(days=RECOVERY_DAYS),
                    or_(
                        ~indexed,
                        ~exists().where(
                            closed.reservation_id == LLMCostLedger.id,
                            closed.entry.in_(("settle", "release")),
                        ),
                    ),
                ),
                and_(
                    ~indexed,
                    exists().where(
                        from_archive.reservation_id == LLMCostLedger.id,
                        from_archive.entry == "settle",
                        from_archive.reason == _SETTLED_FROM_ARCHIVE,
                    ),
                ),
            ),
        )
    ).all()
    already_indexed = {reserve.id for reserve, has_index in rows if has_index}
    guard = SpendGuard(engine)
    for reservation, record in rawlog.read_sync_calls(reserve for reserve, _ in rows):
        assert reservation.call_id is not None
        if reservation.id not in already_indexed:
            rawlog.record(
                record, engine=engine, when=rawlog.call_time(reservation.call_id), append_body=False
            )
        guard.reconcile_sync_reply(reservation.id, record)
