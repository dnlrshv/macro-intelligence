"""Batch API delivery for paid annotation seats (Q9d, owner addition 8): about 50% cheaper.

Providers: the OpenAI Batch API (JSONL file upload, ``/v1/responses`` lines, 24 h window) and
Anthropic Message Batches. Each request line carries exactly the body the sync path would send
(:meth:`APIProvider.render` + :meth:`APIProvider.request_body`: cache-friendly static prefix
first), and results are parsed with the same :meth:`APIProvider.parse_reply`.

Life cycle of one job (``llm_batch_jobs`` + one ``llm_batch_requests`` row per request line):

1. :func:`submit_seat_batches` (heavy work: night window) packs 5-15 documents per request,
   writes the exact request lines to ``<MI_DATA_ROOT>/llm_batches/YYYY/MM/DD/<job>.jsonl``
   (0600, sha256 on the job), inserts the job as ``prepared``, reserves every request's
   estimated cost at batch prices in the shared USD ledger (``mi.llm.spend``: the same monthly
   budget, billing stop and seat weekly USD cap as sync calls; the reservation carries the
   request's document references, so the weekly document cap and selection holds see it),
   refusing the whole job, and releasing partial reservations, when any reservation fails;
   marks the submission attempt, then submits and records the provider batch id
   (``submitted``).
2. :func:`poll_batches` (light, network-only, allowed outside the night window) polls open
   jobs and, once a job ended, ingests every request exactly once: parse, validate against the
   exact batch schema, split per document, store annotations with ``deduplicate=True`` (failed
   attempts for invalid/errored requests; no schema repair loop), settle each reservation from
   the request's own usage at batch prices (or release it when the provider did not bill), and
   write one call-log record (``delivery="batch"``, with the provider batch id) per request.
   The record references the request's documents instead of copying them
   (docs/llm-call-log.md): the exact line stays in the job's request-lines file. A document
   whose quote neither matches nor re-anchors (Q11a) is held for one same-seat quote repair,
   which the runner sends as its own batch job (:func:`dispatch_repairs`); poll never sends it.
3. :func:`cancel_batch` cancels a job at the provider (results of finished requests are still
   ingested by the next poll) or, before submission, releases its reservations locally.

Restart safety: settle/release close a reservation at most once; the call-log row is keyed by
the request's pre-assigned ``call_id``; annotations and the request's terminal status commit in
one transaction guarded by a row lock, so polling twice (or after a crash mid-ingest) never
double-writes or double-charges. A crash after the submission attempt was marked but before the
provider batch id was stored is reconciled by :func:`resume_prepared_jobs` (run by the runner's
batch-seat path and by every poll): OpenAI batches carry ``metadata.mi_job_id`` and are adopted
when found on any page of the batch list. Without a match or a provider lookup, the job stays
``prepared`` with its documents in flight and its reservations held. The owner attaches the batch found
in the console with :func:`adopt_batch` (verified against the job-unique custom_ids) or closes
the job with ``cancel --confirm-not-submitted`` / ``--settle-at-estimate``. Recovery adopts at
any time but sends a job only with the caller's current seat policy (see
:func:`resume_prepared_jobs`); polling never sends.
"""

from __future__ import annotations

import abc
import contextlib
import functools
import json
import logging
import re
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, ClassVar, cast

import httpx
import zstandard
from sqlalchemy import Engine, exists, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from mi.core.ids import sha256_text, uuid7
from mi.db.models import Document as StoredDocument
from mi.db.models import LLMBatchJob, LLMBatchRequest, LLMCall, LLMCostLedger
from mi.llm import rawlog
from mi.llm.batching import (
    BATCH_INSTRUCTION,
    MAX_BATCH,
    MIN_BATCH,
    BatchItem,
    BatchSplitError,
    batch_schema,
)
from mi.llm.batching import pack as pack_documents
from mi.llm.batching import split as split_batch
from mi.llm.failures import failure_error
from mi.llm.pricing import LongContextPrice, ModelPrice
from mi.llm.prompt import (
    block_sha256,
    canonical_json,
    document_blocks,
    document_references,
    sha256_hex,
)
from mi.llm.prompt import schema_version as schema_version_of
from mi.llm.providers import REGISTRY
from mi.llm.providers.anthropic_api import AnthropicAPI
from mi.llm.providers.api_base import (
    APIProvider,
    ParsedReply,
    _body_text,
    _error_payload,
    _redacted,
)
from mi.llm.providers.openai_api import OpenAIAPI
from mi.llm.sandbox import data_root, read_private, write_private
from mi.llm.secrets import redact
from mi.llm.spend import (
    BATCH_NOTE_READ_ERRORS,
    SpendGuard,
    note_batch_stop,
    read_batch_stop_note,
)
from mi.llm.types import (
    AuthExpired,
    BillingExhausted,
    BudgetExceeded,
    LLMError,
    LLMResult,
    NotConfigured,
    Provenance,
    ProviderError,
    QuotaExceeded,
)
from mi.llm.usage import TokenUsage, billing_usage, has_billing_usage
from mi.llm.validate import normalize_reply_text, parse_and_validate

TASK = "annotation"
_LOG = logging.getLogger(__name__)
LINES_DIR = "llm_batches"
OPEN_JOB_STATES = ("prepared", "submitted", "ended")
HTTP_TIMEOUT_S = 300.0
COMPLETION_WINDOW = "24h"
BATCH_RUNTIME = timedelta(hours=24)
# Give a slow create time to appear before polling for a positive match.
RECONCILE_GRACE = timedelta(minutes=15)
RECONCILE_MARGIN = timedelta(hours=1)
MAX_LIST_PAGES = 200
# Results of a terminal batch are past retention or deleted.
RESULTS_GONE = frozenset({404, 410})


class BatchSubmissionUnknown(ProviderError):
    """The submit request may or may not have created a provider batch (timeout/5xx)."""


class MalformedProviderReply(ProviderError):
    """A provider reply carried an identifier MI will not use, store or send back."""


class BatchArchiveRetry(ProviderError):
    """A batch call's archive or metadata could not be accessed or published."""


def _results_gone(exc: LLMError) -> bool:
    return (
        not isinstance(exc, BillingExhausted) and getattr(exc, "status_code", None) in RESULTS_GONE
    )


# Provider identifiers MI stores, prints or sends back (file, batch and custom ids).
_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,200}$")


def valid_id(value: Any) -> bool:
    """True for a plain identifier that redaction would leave unchanged (never a key echo)."""
    return isinstance(value, str) and bool(_ID_RE.fullmatch(value)) and redact(value) == value


def checked_id(value: Any, what: str) -> str:
    """``value`` when it is a usable identifier; else :class:`MalformedProviderReply` (the
    value itself is never repeated: it may be an echoed secret)."""
    if not valid_id(value):
        raise MalformedProviderReply(f"provider returned a malformed {what}; not used")
    return str(value)


def _optional_id(value: Any, what: str) -> str | None:
    return None if value in (None, "") else checked_id(value, what)


# --- provider adapters ----------------------------------------------------------------------


@dataclass(frozen=True)
class ProviderBatch:
    """A provider batch object, normalized. ``outcome`` is ``running`` until it ended."""

    id: str
    status: str
    outcome: str  # running, ended, completed, failed, expired, cancelled
    raw: Mapping[str, Any]
    output_file_id: str | None = None
    error_file_id: str | None = None
    results_url: str | None = None
    input_file_id: str | None = None
    request_total: int | None = None  # requests in the batch, when the provider says

    @property
    def ended(self) -> bool:
        return self.outcome != "running"


@dataclass(frozen=True)
class ResultLine:
    """One request's result: ``kind`` is succeeded, errored, expired or canceled."""

    custom_id: str
    kind: str
    body: Any  # the reply body (a mapping when well-formed)
    error: Any
    status_code: int | None
    raw: Mapping[str, Any]
    observed_at: datetime | None = None


@dataclass
class CreateAttempt:
    """How far one job's submission got (``BatchAdapter.submit``), for its bookkeeping when it
    stops: ``began`` once the paid create is handed to the HTTP client (from then on the provider
    may have created, and may bill, the batch; before it nothing billable was sent), ``answer``
    the provider's answer, kept the moment ``post()`` returns."""

    began: bool = False
    answer: httpx.Response | None = None


@dataclass(frozen=True)
class BatchResultFiles:
    """Guarded, batch-scoped snapshots of immutable result files, written before the next GET."""

    job: LLMBatchJob
    expected_ids: frozenset[str] | None = None  # tentative Anthropic adoption

    def path(self, batch_id: str, file_id: str) -> str:
        key = sha256_hex(f"{batch_id}/{file_id}")
        return f"{self.job.request_lines_path}.result-{key}.json"

    def read(
        self, adapter: BatchAdapter, batch_id: str, file_id: str
    ) -> dict[str, ResultLine] | None:
        """The saved results, or None when there is no usable checkpoint.

        A checkpoint that cannot be decoded (cut short, not UTF-8, not the shape :meth:`save`
        writes) is never trusted and never blocks the job: it counts as absent, so polling
        downloads the results again with the job's credentials and rewrites it; where the
        provider no longer serves them, the job is closed as if they were never downloaded
        (charged, never released)."""
        relpath = self.path(batch_id, file_id)
        try:
            saved = read_private(data_root(), relpath)
            if saved is None:
                return None
            payload = json.loads(saved)
            observed = datetime.fromisoformat(payload["observed_at"])
            raw_rows = payload["rows"]
            if observed.tzinfo is None or not isinstance(raw_rows, Mapping):
                raise ValueError("unexpected checkpoint shape")
            rows = {
                cid: replace(adapter._result(cid, raw), observed_at=observed)
                for cid, raw in raw_rows.items()
                if valid_id(cid) and isinstance(raw, Mapping)
            }
        except (ValueError, KeyError, TypeError, AttributeError):  # UnicodeDecodeError too
            _LOG.warning("batch result checkpoint %s is unreadable; downloading again", relpath)
            return None
        if self.expected_ids is not None and rows.keys() != self.expected_ids:
            raise BatchArchiveRetry("saved adoption results do not match the job")
        return rows

    def save(
        self, batch_id: str, file_id: str, rows: Mapping[str, ResultLine], now: datetime
    ) -> None:
        if self.expected_ids is not None and rows.keys() != self.expected_ids:
            return  # a tentative adoption must match the entire job
        payload = {"observed_at": now.isoformat(), "rows": {cid: r.raw for cid, r in rows.items()}}
        write_private(
            data_root(), self.path(batch_id, file_id), json.dumps(redact(payload)), durable=True
        )

    def available(self, adapter: BatchAdapter, batch: ProviderBatch) -> dict[str, ResultLine]:
        results: dict[str, ResultLine] = {}
        for file_id in adapter.result_urls(batch):
            _merge_results(results, self.read(adapter, batch.id, file_id) or {})
        return results


def sanitized_http_error(exc: httpx.HTTPError) -> httpx.HTTPError:
    """``exc`` rebuilt with a redacted message and no request/response attached, of the same
    type where possible (callers distinguish ``ConnectError`` from ambiguous failures)."""
    message = redact(str(exc))
    try:
        clean: httpx.HTTPError = type(exc)(message)  # type: ignore[call-arg]
    except TypeError:
        clean = httpx.TransportError(message)
    return clean


class _SanitizingClient(httpx.Client):
    """Every batch API request raises only sanitized transport errors, never chained to the
    original (whose text or traceback may quote a key)."""

    def request(self, *args: Any, **kwargs: Any) -> httpx.Response:  # type: ignore[override]
        try:
            return super().request(*args, **kwargs)
        except httpx.HTTPError as exc:
            raise sanitized_http_error(exc) from None


class BatchAdapter(abc.ABC):
    """Batch endpoints of one APIProvider (same key, headers, base URL and transport)."""

    can_find_submitted: ClassVar[bool] = False
    # How long after submission the provider may still run a batch and serve its results:
    # the 24 h completion window plus results retention. After it, an inaccessible batch can
    # be closed conservatively (``cancel --settle-at-estimate --inaccessible``).
    execution_window: ClassVar[timedelta] = BATCH_RUNTIME + timedelta(days=30)

    def __init__(self, provider: APIProvider) -> None:
        self.provider = provider

    @property
    def base(self) -> str:
        return self.provider.base_url

    def client(self) -> httpx.Client:
        transport = self.provider.options.get("transport")
        return _SanitizingClient(timeout=HTTP_TIMEOUT_S, transport=transport, trust_env=False)

    _pinned: dict[str, str] | None = None

    @contextlib.contextmanager
    def pinned(self) -> Iterator[str]:
        """Read the key once and send every request inside the block with exactly these
        credential headers (pagination included); yields the identity of those headers, so a
        key rotated mid-lookup can never make one key's answer pass for another's."""
        headers = self.provider.headers(self.provider.api_key())
        previous, self._pinned = self._pinned, headers
        try:
            yield identity_from_headers(headers, self.provider)
        finally:
            self._pinned = previous

    def headers(self, *, json_body: bool = True) -> dict[str, str]:
        if self._pinned is not None:
            headers = dict(self._pinned)
        else:
            headers = self.provider.headers(self.provider.api_key())
        if not json_body:
            headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
        return headers

    def check(
        self,
        resp: httpx.Response,
        guard: SpendGuard,
        *,
        provider_batch_id: str | None = None,
        stop_note: str | None = None,
        stage: str | None = None,
    ) -> None:
        """Raise the classified error of an error status: a billing or insufficient-quota error
        stops the whole provider account for the month (every route and seat of it, sync or
        batch; once per provider batch when the batch is known), 429 is a quota error and
        401/403 an auth error. The body is shown redacted and cut, never chained.

        ``stop_note`` (a job's request lines path, for its upload and create) notes a billing
        stop durably beside the lines before the block is written, with the ``stage`` refused
        (``upload``: the create was never sent; ``create``): a failed block leaves the
        job prepared, and the note is what account recovery and the dispatch check write and
        refuse by (``spend.note_batch_stop``), and batch recovery releases the job by. The note
        is only that fallback: one that cannot be written, whatever the error (the guarded data
        root unmounted or read-only, a full disk), never keeps the block from being written,
        nor the classified error from being raised once it is. An interrupt (the night window's
        WindowExpired) while the stop is noted or written does not cut it short: it is finished
        in the reserved recovery time, then the interrupt stops the worker."""
        if resp.status_code < 400:
            return
        status = resp.status_code
        api = self.provider
        detail = f"HTTP {status}: {normalize_reply_text(redact(_body_text(resp)))[:500]}"
        error: LLMError
        if api.is_billing_error(status, _error_payload(resp), lambda: _body_text(resp)):
            stop = _AccountStop(
                guard,
                api.billing_account,
                f"{api.name}: batch API {detail}",
                guard.now(),
                status,
                provider_batch_id,
                stop_note,
                stage,
            )
            _finish_interrupted(stop.write)
            error = BillingExhausted(
                f"{api.name}: billing/quota exhausted; account {api.billing_account!r} is "
                f"stopped for this month: {detail}"
            )
        elif status == 429:
            error = QuotaExceeded(f"{api.name}: {detail}")
        elif status in (401, 403):
            error = AuthExpired(f"{api.name}: {detail}")
        else:
            error = failure_error(api.name, detail)
        setattr(error, "status_code", status)  # noqa: B010  (read back by _results_gone)
        raise error

    @staticmethod
    def json(resp: httpx.Response) -> dict[str, Any]:
        try:
            payload = resp.json()
        except ValueError:  # JSONDecodeError keeps the raw body in .doc: never chain it
            raise MalformedProviderReply("batch API returned a body that is not JSON") from None
        if not isinstance(payload, dict):
            raise MalformedProviderReply("batch API returned a non-object JSON body")
        return payload

    @abc.abstractmethod
    def request_line(self, custom_id: str, body: Mapping[str, Any]) -> dict[str, Any]: ...

    @abc.abstractmethod
    def _batch(self, payload: Mapping[str, Any]) -> ProviderBatch: ...

    @abc.abstractmethod
    def submit(
        self,
        client: httpx.Client,
        content: str,
        lines: Sequence[Mapping[str, Any]],
        job: LLMBatchJob,
        guard: SpendGuard,
        on_input_file: Callable[[str], None],
        attempt: CreateAttempt,
    ) -> None:
        """Upload what the create needs (OpenAI: the input file), then send the paid create
        (:meth:`_send_create`). Its answer is kept in ``attempt``; :meth:`created` classifies
        it."""

    @abc.abstractmethod
    def created(self, resp: httpx.Response, job: LLMBatchJob, guard: SpendGuard) -> ProviderBatch:
        """The batch a create answer reports: an error status classified (``check``: a billing
        refusal is noted beside the job's request lines and stops the account), the body
        verified to identify the job's batch."""

    def _send_create(
        self,
        client: httpx.Client,
        job: LLMBatchJob,
        guard: SpendGuard,
        attempt: CreateAttempt,
        url: str,
        body: Mapping[str, Any],
    ) -> None:
        """POST the paid create while holding the account's dispatch lock, whose block and
        billing-stop checks cover the send (as a sync call's ``APIProvider._send``).

        ``attempt.began`` is set as the request is handed to the HTTP client: an error or
        interrupt before it (taking the lock, its checks) leaves a create that was never sent.
        The answer is kept in ``attempt`` the moment ``post()`` returns, so an error or interrupt
        while leaving the lock (its read-only transaction failing to commit, the night window's
        WindowExpired) cannot discard it."""
        with guard.paid_dispatch(job.account):
            headers = self.headers()
            attempt.began = True  # from here the create may reach the provider
            attempt.answer = client.post(url, headers=headers, json=dict(body))

    def find_submitted(
        self, client: httpx.Client, job_id: uuid.UUID, guard: SpendGuard, *, since: datetime
    ) -> ProviderBatch | None:
        """The provider batch MI created for ``job_id`` (created at or after ``since``), or
        ``None`` when the provider shows none. Only adapters with ``can_find_submitted``."""
        return None

    @abc.abstractmethod
    def retrieve(self, client: httpx.Client, batch_id: str, guard: SpendGuard) -> ProviderBatch: ...

    def request_custom_ids(
        self,
        client: httpx.Client,
        batch: ProviderBatch,
        guard: SpendGuard,
        *,
        saved: BatchResultFiles | None = None,
    ) -> set[str] | None:
        """The batch's request custom_ids, or ``None`` when the provider cannot show them yet."""
        return None

    def input_content(
        self,
        client: httpx.Client,
        batch: ProviderBatch,
        job: LLMBatchJob,
        guard: SpendGuard,
        *,
        allow_missing: bool,
    ) -> str | None:
        """The exact request lines as the provider holds them, when it keeps them."""
        return None

    @abc.abstractmethod
    def result_urls(self, batch: ProviderBatch) -> dict[str, str]: ...

    def results(
        self,
        client: httpx.Client,
        batch: ProviderBatch,
        guard: SpendGuard,
        *,
        allow_missing: bool = True,
        saved: BatchResultFiles | None = None,
    ) -> dict[str, ResultLine]:
        out: dict[str, ResultLine] = {}
        sources = self.result_urls(batch)
        gone: list[LLMError] = []
        for file_id, url in sources.items():
            rows = saved.read(self, batch.id, file_id) if saved else None
            if rows is None:
                resp = client.get(url, headers=self.headers())
                try:
                    self.check(resp, guard, provider_batch_id=batch.id)
                except LLMError as exc:
                    if not allow_missing or not _results_gone(exc):
                        raise
                    gone.append(exc)
                    continue
                observed = guard.now()
                rows = {
                    cid: replace(self._result(cid, line), observed_at=observed)
                    for line in _jsonl(resp.text)
                    if isinstance(cid := line.get("custom_id"), str) and valid_id(cid)
                }
                if saved:
                    saved.save(batch.id, file_id, rows, observed)
            _merge_results(out, rows)
        if sources and len(gone) == len(sources):
            raise gone[0]
        return out

    @staticmethod
    @abc.abstractmethod
    def _result(cid: str, line: Mapping[str, Any]) -> ResultLine: ...

    @abc.abstractmethod
    def cancel(self, client: httpx.Client, batch_id: str, guard: SpendGuard) -> ProviderBatch: ...


def _noted_stop(
    lines_path: str,
    reason: str,
    at: datetime,
    status: int,
    stage: str | None,
    *,
    blocked: bool = False,
) -> bool:
    """Note a job's billing stop beside its request lines (``spend.note_batch_stop``); whether
    it was written. Any error is logged, never raised: the data root is guarded separately
    from the ledger (``mi.core.guard.check_data_root`` raises ``DataRootError``, not
    ``OSError``, for an unmounted or read-only volume), and the account block must still be
    written to the ledger."""
    try:
        note_batch_stop(lines_path, reason, at, status, blocked=blocked, stage=stage)
    except Exception as exc:
        _LOG.warning(
            "billing stop note %s not written: %s",
            lines_path,
            redact(f"{type(exc).__name__}: {exc}"),
        )
        return False
    return True


@dataclass
class _AccountStop:
    """The billing stop one provider answer reports (``BatchAdapter.check``): noted beside the
    job's request lines when it has them (``note``: the fallback for a block that fails), written
    as the account block, then the note marked written. Each step runs at most once, so a stop
    an interrupt cut short is finished by running :meth:`write` again."""

    guard: SpendGuard
    account: str
    reason: str
    at: datetime
    status: int
    provider_batch_id: str | None
    note: str | None
    stage: str | None = None  # what was refused: upload (the create never sent) or create
    noted: bool | None = None  # None: not tried yet
    blocked: bool = False
    marked: bool = False

    def write(self) -> None:
        if self.note is not None and self.noted is None:
            self.noted = _noted_stop(self.note, self.reason, self.at, self.status, self.stage)
        if not self.blocked:
            self.guard.block(
                self.account, self.reason, at=self.at, provider_batch_id=self.provider_batch_id
            )
            self.blocked = True
        if self.noted and self.note is not None and not self.marked:
            self.marked = True  # best effort: with the block written, the note is spent anyway
            _noted_stop(self.note, self.reason, self.at, self.status, self.stage, blocked=True)


def _finish_interrupted(work: Callable[[], None]) -> None:
    """Run ``work``, bookkeeping that must not be lost (a billing stop). When an interrupt (the
    night window's WindowExpired, a KeyboardInterrupt) cuts it short, finish it in the reserved
    recovery time (``checkpoint_work``), then let the interrupt stop the worker (raised from what
    failed then, if anything). ``work`` must be safe to run again."""
    try:
        work()
    except Exception:
        raise
    except BaseException as interrupt:
        from mi.ops.window import checkpoint_work

        with checkpoint_work():
            try:
                work()
            except Exception as error:
                raise interrupt from error
        raise


def _merge_results(out: dict[str, ResultLine], rows: Mapping[str, ResultLine]) -> None:
    # A duplicate error row cannot displace a verified success with the same custom ID.
    for cid, row in rows.items():
        if cid not in out or out[cid].kind != "succeeded":
            out[cid] = row


def _well_formed_error(error: Any) -> bool:
    """A provider error object: a mapping naming the error (``code``/``type``/``message``, or
    Anthropic's nested ``error``). Only such an object can establish that a request was not
    billed."""
    if not isinstance(error, Mapping):
        return False
    if any(isinstance(error.get(k), str) and error.get(k) for k in ("code", "type", "message")):
        return True
    return _well_formed_error(error.get("error"))


def _valid_batch_entry(item: Any) -> bool:
    """A listed OpenAI Batch object MI can reason about: a usable id, an integer
    ``created_at`` and ``metadata`` that is an object (or null: no metadata at all)."""
    if not isinstance(item, Mapping):
        return False
    created = item.get("created_at")
    metadata = item.get("metadata")
    return (
        valid_id(item.get("id"))
        and isinstance(created, int)
        and not isinstance(created, bool)
        and (metadata is None or isinstance(metadata, Mapping))
    )


# Request headers that decide whose account a call reaches.
_CREDENTIAL_HEADERS = frozenset(
    {"authorization", "x-api-key", "openai-project", "openai-organization", "anthropic-workspace"}
)


def identity_from_headers(headers: Mapping[str, str], api: APIProvider) -> str:
    """A digest naming where requests carrying ``headers`` go: their credential and project
    headers (never stored themselves), the base URL and the budget account. Reconciliation
    only trusts a listing sent under the identity the batch was created under."""
    creds = sorted((k.lower(), v) for k, v in headers.items() if k.lower() in _CREDENTIAL_HEADERS)
    return sha256_hex(json.dumps([creds, api.base_url, api.billing_account]))[:32]


def submission_identity(api: APIProvider) -> str:
    """:func:`identity_from_headers` for the key as it reads now."""
    return identity_from_headers(api.headers(api.api_key()), api)


def same_identity(job: LLMBatchJob, identity: str) -> bool:
    saved = _job_meta(job).get("submission_identity")
    return bool(saved) and saved == identity


def _require_submission_identity(job: LLMBatchJob, identity: str) -> None:
    if not same_identity(job, identity):
        raise ValueError(
            f"batch job {job.id}: the lookup credentials could not be verified against the "
            "submission identity; the documents and reservations stay held"
        )


def _jsonl(text_: str) -> Iterator[dict[str, Any]]:
    # Records end at "\n" only: str.splitlines() would also split at U+2028/U+2029 and other
    # separators that may legitimately appear inside a JSON string (ensure_ascii=False).
    for line in text_.split("\n"):
        if line.strip():
            try:
                value = json.loads(line)
            except ValueError:  # never chain the decode error: it carries the raw line
                raise MalformedProviderReply(
                    "a JSON Lines body has a line that is not JSON"
                ) from None
            if isinstance(value, dict):
                yield value


class OpenAIBatchAdapter(BatchAdapter):
    """OpenAI Batch API over ``/v1/responses`` (lines identical to sync Responses bodies)."""

    endpoint = "/v1/responses"
    can_find_submitted = True
    _OUTCOMES: ClassVar[dict[str, str]] = {
        "validating": "running",
        "in_progress": "running",
        "finalizing": "running",
        "cancelling": "running",
        "completed": "completed",
        "failed": "failed",
        "expired": "expired",
        "cancelled": "cancelled",
    }

    def request_line(self, custom_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
        # The sync body pins the Standard processing tier (``service_tier``); a Batch API
        # request runs in the batch tier at batch prices, so the pin is not sent there.
        line_body = {k: v for k, v in body.items() if k != "service_tier"}
        return {"custom_id": custom_id, "method": "POST", "url": self.endpoint, "body": line_body}

    def _batch(self, payload: Mapping[str, Any]) -> ProviderBatch:
        status = str(payload.get("status") or "")
        return ProviderBatch(
            id=checked_id(payload.get("id"), "batch id"),
            status=status if valid_id(status) else "unknown",
            outcome=self._OUTCOMES.get(status, "running"),
            raw=nul_free(redact(dict(payload))),  # stored as JSONB: no NUL
            output_file_id=_optional_id(payload.get("output_file_id"), "output file id"),
            error_file_id=_optional_id(payload.get("error_file_id"), "error file id"),
            input_file_id=_optional_id(payload.get("input_file_id"), "input file id"),
            request_total=(payload.get("request_counts") or {}).get("total"),
        )

    def input_content(
        self,
        client: httpx.Client,
        batch: ProviderBatch,
        job: LLMBatchJob,
        guard: SpendGuard,
        *,
        allow_missing: bool,
    ) -> str | None:
        file_id = job.input_file_id or batch.input_file_id
        if not valid_id(file_id):
            return None
        resp = client.get(f"{self.base}/files/{file_id}/content", headers=self.headers())
        try:
            self.check(resp, guard, provider_batch_id=batch.id)
        except LLMError as exc:
            if allow_missing and _results_gone(exc):
                return None
            raise
        if not resp.is_success:
            raise MalformedProviderReply(f"input file download returned HTTP {resp.status_code}")
        return resp.text

    def request_custom_ids(
        self,
        client: httpx.Client,
        batch: ProviderBatch,
        guard: SpendGuard,
        *,
        saved: BatchResultFiles | None = None,
    ) -> set[str] | None:
        """The custom_ids of the batch's input file (exact, at any time)."""
        if not batch.input_file_id:
            return None
        resp = client.get(
            f"{self.base}/files/{batch.input_file_id}/content", headers=self.headers()
        )
        self.check(resp, guard, provider_batch_id=batch.id)
        return {
            str(line.get("custom_id"))
            for line in _jsonl(resp.text)
            if valid_id(line.get("custom_id"))
        }

    def submit(
        self,
        client: httpx.Client,
        content: str,
        lines: Sequence[Mapping[str, Any]],
        job: LLMBatchJob,
        guard: SpendGuard,
        on_input_file: Callable[[str], None],
        attempt: CreateAttempt,
    ) -> None:
        file_id = job.input_file_id
        if not file_id:
            resp = client.post(
                f"{self.base}/files",
                headers=self.headers(json_body=False),
                data={"purpose": "batch"},
                files={"file": (f"mi-batch-{job.id}.jsonl", content.encode(), "application/jsonl")},
            )
            self.check(resp, guard, stop_note=job.request_lines_path, stage="upload")
            file_id = checked_id(self.json(resp).get("id"), "file id")
            on_input_file(file_id)
        self._send_create(
            client,
            job,
            guard,
            attempt,
            f"{self.base}/batches",
            {
                "input_file_id": file_id,
                "endpoint": self.endpoint,
                "completion_window": COMPLETION_WINDOW,
                "metadata": {"mi_job_id": str(job.id)},
            },
        )

    def created(self, resp: httpx.Response, job: LLMBatchJob, guard: SpendGuard) -> ProviderBatch:
        self.check(resp, guard, stop_note=job.request_lines_path, stage="create")
        payload = self.json(resp)
        metadata = payload.get("metadata")
        status = payload.get("status")
        if (
            not isinstance(status, str)
            or status not in self._OUTCOMES
            or payload.get("input_file_id") != job.input_file_id
            or payload.get("endpoint") != self.endpoint
            or not isinstance(metadata, Mapping)
            or metadata.get("mi_job_id") != str(job.id)
        ):
            raise MalformedProviderReply(
                "OpenAI create response did not identify the submitted job"
            )
        return self._batch(payload)

    def find_submitted(
        self, client: httpx.Client, job_id: uuid.UUID, guard: SpendGuard, *, since: datetime
    ) -> ProviderBatch | None:
        """Page through ``GET /batches`` (newest first) until the batch carrying
        ``metadata.mi_job_id`` is found, the list ends, or batches are older than ``since``
        minus a margin (the job's batch cannot be older than the job)."""
        cutoff = (since - RECONCILE_MARGIN).timestamp()
        params: dict[str, Any] = {"limit": 100}
        seen_cursors: set[str] = set()

        def unresolved(why: str) -> BatchSubmissionUnknown:
            # A malformed listing cannot establish a positive match.
            return BatchSubmissionUnknown(f"openai: batch list {why}; job {job_id} unresolved")

        for _page in range(MAX_LIST_PAGES):
            resp = client.get(f"{self.base}/batches", headers=self.headers(), params=params)
            self.check(resp, guard)
            payload = self.json(resp)
            data, has_more = payload.get("data"), payload.get("has_more")
            if not isinstance(data, list) or not isinstance(has_more, bool):
                raise unresolved("response is malformed (no data list / boolean has_more)")
            if not all(_valid_batch_entry(item) for item in data):
                # e.g. {"data": [{}], "has_more": false}: an entry that is not a Batch object
                # could be ours; absence cannot be concluded from such a page.
                raise unresolved("response has malformed entries")
            for item in data:
                metadata = item.get("metadata")
                if isinstance(metadata, Mapping) and metadata.get("mi_job_id") == str(job_id):
                    return self._batch(item)
            if not has_more:
                return None  # the whole list was seen
            created = [int(item["created_at"]) for item in data]
            if created and min(created) < cutoff:
                return None  # paged back past the job: its batch cannot be older
            if not data:
                raise unresolved("says it has more but returned an empty page")
            cursor = payload.get("last_id") or data[-1].get("id")
            if not valid_id(cursor):  # never sent back: it may be an echoed secret
                raise unresolved("returned a malformed cursor")
            if cursor in seen_cursors:
                raise unresolved("cursor does not advance")
            seen_cursors.add(cursor)
            params = {"limit": 100, "after": checked_id(cursor, "list cursor")}
        raise BatchSubmissionUnknown(
            f"openai: batch list longer than {MAX_LIST_PAGES} pages; cannot confirm job {job_id}"
        )

    def retrieve(self, client: httpx.Client, batch_id: str, guard: SpendGuard) -> ProviderBatch:
        resp = client.get(f"{self.base}/batches/{batch_id}", headers=self.headers())
        self.check(resp, guard, provider_batch_id=batch_id)
        return self._batch(self.json(resp))

    def result_urls(self, batch: ProviderBatch) -> dict[str, str]:
        return {
            file_id: f"{self.base}/files/{file_id}/content"
            for file_id in (batch.output_file_id, batch.error_file_id)
            if file_id
        }

    @staticmethod
    def _result(cid: str, line: Mapping[str, Any]) -> ResultLine:
        raw_response = line.get("response")
        response: Mapping[str, Any] = raw_response if isinstance(raw_response, Mapping) else {}
        error = line.get("error")
        status_code = response.get("status_code")
        body = response.get("body")
        code_int: int | None = (
            status_code
            if isinstance(status_code, int) and not isinstance(status_code, bool)
            else None
        )
        if not error and code_int is not None and code_int < 400:
            # Billed. A null or non-object body is a malformed success that ingest charges at
            # the reservation; it is never released as an unbilled error.
            return ResultLine(cid, "succeeded", body, None, code_int, line)
        if _well_formed_error(error):  # the batch-level error object (error file)
            code = str(cast(Mapping[str, Any], error).get("code") or "")
            kind = {"batch_expired": "expired", "batch_cancelled": "canceled"}.get(code, "errored")
            return ResultLine(cid, kind, None, error, code_int, line)
        body_error = body.get("error") if isinstance(body, Mapping) else None
        if (
            not error
            and code_int is not None
            and code_int >= 400
            and _well_formed_error(body_error)
        ):
            return ResultLine(cid, "errored", None, body_error, code_int, line)  # HTTP error
        # Neither a usable response nor a well-formed error (e.g. both null): it may have been
        # billed, so it is charged at its reservation, never released.
        return ResultLine(cid, "lost", None, {"message": "malformed result row"}, None, line)

    def cancel(self, client: httpx.Client, batch_id: str, guard: SpendGuard) -> ProviderBatch:
        resp = client.post(f"{self.base}/batches/{batch_id}/cancel", headers=self.headers())
        self.check(resp, guard, provider_batch_id=batch_id)
        return self._batch(self.json(resp))


class AnthropicBatchAdapter(BatchAdapter):
    """Anthropic Message Batches (``params`` identical to sync Messages bodies)."""

    execution_window = BATCH_RUNTIME + timedelta(days=29)  # results kept 29 days

    def request_line(self, custom_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
        return {"custom_id": custom_id, "params": dict(body)}

    def _batch(self, payload: Mapping[str, Any]) -> ProviderBatch:
        status = str(payload.get("processing_status") or "")
        return ProviderBatch(
            id=checked_id(payload.get("id"), "batch id"),
            status=status if valid_id(status) else "unknown",
            outcome="ended" if status == "ended" else "running",
            raw=nul_free(redact(dict(payload))),  # stored as JSONB: no NUL
            # results_url is ignored: the key is only ever sent to the configured origin.
            request_total=sum(
                int(v) for v in (payload.get("request_counts") or {}).values() if isinstance(v, int)
            )
            or None,
        )

    def request_custom_ids(
        self,
        client: httpx.Client,
        batch: ProviderBatch,
        guard: SpendGuard,
        *,
        saved: BatchResultFiles | None = None,
    ) -> set[str] | None:
        """The custom_ids of an ended batch (from its results); ``None`` while it runs, since
        Message Batches expose request ids only in the results."""
        if not batch.ended:
            return None
        return set(self.results(client, batch, guard, saved=saved))

    def submit(
        self,
        client: httpx.Client,
        content: str,
        lines: Sequence[Mapping[str, Any]],
        job: LLMBatchJob,
        guard: SpendGuard,
        on_input_file: Callable[[str], None],
        attempt: CreateAttempt,
    ) -> None:
        self._send_create(
            client,
            job,
            guard,
            attempt,
            f"{self.base}/messages/batches",
            {"requests": [dict(line) for line in lines]},
        )

    def created(self, resp: httpx.Response, job: LLMBatchJob, guard: SpendGuard) -> ProviderBatch:
        self.check(resp, guard, stop_note=job.request_lines_path, stage="create")
        payload = self.json(resp)
        if payload.get("type") != "message_batch" or payload.get("processing_status") not in (
            "in_progress",
            "canceling",
            "ended",
        ):
            raise MalformedProviderReply("Anthropic create response did not identify a batch")
        return self._batch(payload)

    def retrieve(self, client: httpx.Client, batch_id: str, guard: SpendGuard) -> ProviderBatch:
        resp = client.get(f"{self.base}/messages/batches/{batch_id}", headers=self.headers())
        self.check(resp, guard, provider_batch_id=batch_id)
        return self._batch(self.json(resp))

    def result_urls(self, batch: ProviderBatch) -> dict[str, str]:
        # Built from the configured base and validated ID, independent of results_url.
        batch_id = checked_id(batch.id, "batch id")
        return {"results": f"{self.base}/messages/batches/{batch_id}/results"}

    @staticmethod
    def _result(cid: str, line: Mapping[str, Any]) -> ResultLine:
        raw_result = line.get("result")
        result: Mapping[str, Any] = raw_result if isinstance(raw_result, Mapping) else {}
        kind = str(result.get("type") or "")
        if kind == "errored" and not _well_formed_error(result.get("error")):
            kind = "lost"  # an "errored" row without an error object proves nothing
        if kind not in ("succeeded", "errored", "expired", "canceled"):
            kind = "lost"  # malformed or unknown: possibly billed, charged at reservation
        body = result.get("message") if kind == "succeeded" else None
        return ResultLine(cid, kind, body, result.get("error"), None, line)

    def cancel(self, client: httpx.Client, batch_id: str, guard: SpendGuard) -> ProviderBatch:
        resp = client.post(
            f"{self.base}/messages/batches/{batch_id}/cancel", headers=self.headers()
        )
        self.check(resp, guard, provider_batch_id=batch_id)
        return self._batch(self.json(resp))


def adapter_for(provider: APIProvider) -> BatchAdapter:
    if isinstance(provider, OpenAIAPI):
        return OpenAIBatchAdapter(provider)
    if isinstance(provider, AnthropicAPI):
        return AnthropicBatchAdapter(provider)
    raise NotConfigured(
        f"{provider.name}: no Batch API adapter (batch delivery supports openai and anthropic)"
    )


def build_provider(
    provider: str,
    model: str,
    *,
    effort: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> APIProvider:
    """The seat's API provider, configured exactly as for sync delivery."""
    cls = REGISTRY.get(provider)
    if cls is None or not issubclass(cls, APIProvider):
        raise NotConfigured(f"{provider!r} is not a paid API provider; batch delivery needs one")
    opts = dict(options or {})
    if effort:
        opts["effort"] = effort
    instance = cls(model, "api", **opts)
    adapter_for(instance)  # refuse providers without a batch adapter up front
    return instance


# --- reports --------------------------------------------------------------------------------


@dataclass(frozen=True)
class SubmitReport:
    status: str  # submitted, idle
    job_id: uuid.UUID | None = None
    provider_batch_id: str | None = None
    requests: int = 0
    documents: int = 0
    reserved_usd: Decimal = Decimal(0)
    skipped_in_flight: int = 0
    reason: str = ""
    resumed: tuple[str, ...] = ()
    # Documents whose stored input changed after the caller selected them (left out).
    skipped_changed: int = 0


@dataclass
class PollReport:
    job_id: uuid.UUID
    provider_batch_id: str | None
    status: str
    provider_status: str = ""
    succeeded: int = 0
    invalid: int = 0
    errored: int = 0
    expired: int = 0
    canceled: int = 0
    usd: Decimal = Decimal(0)
    error: str = ""


@dataclass(frozen=True)
class BatchJobSummary:
    job_id: uuid.UUID
    seat: str | None
    provider: str
    model: str
    status: str
    provider_batch_id: str | None
    provider_status: str
    request_count: int
    reserved_usd: Decimal
    settled_usd: Decimal
    created_at: datetime | None
    submitted_at: datetime | None
    ingested_at: datetime | None
    requests_by_status: Mapping[str, int] = field(default_factory=dict)


# --- helpers --------------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(UTC)


def current_contract() -> Any:
    """The annotation contract new requests are built under: the runner's current one (Q11a:
    prompt v2, schema v2, ``mi.annotation.prompts.CURRENT_ANNOTATION_CONTRACT``), so a batch
    seat follows the same prompt, entity and quote limits as a sync seat."""
    from mi.annotation import prompts

    return prompts.CURRENT_ANNOTATION_CONTRACT


def batch_prompt(contract: Any = None) -> str:
    """The request prompt of ``contract`` (default :func:`current_contract`) as sync delivery
    sends it: the template plus the batch instruction."""
    contract = contract or current_contract()
    return f"{contract.prompt.strip()}\n\n{BATCH_INSTRUCTION}"


def default_storage_seat(seat: str, provider: str, model: str, effort: str) -> Any:
    """The annotation cell identity of an API seat, as the runner builds it (cli_version
    ``api``; ``seat_revision`` hashes seat/provider/mode/model/effort, not cli_version)."""
    from mi.annotation.store import SeatConfig as StorageSeat

    return StorageSeat(
        seat=seat,
        provider=provider,
        mode="api",
        requested_model=model,
        effort=effort,
        cli_version="api",
    )


def _storage_seat_dict(storage: Any) -> dict[str, Any]:
    return {
        "seat": storage.seat,
        "provider": storage.provider,
        "mode": storage.mode,
        "requested_model": storage.requested_model,
        "effort": storage.effort,
        "cli_version": storage.cli_version,
        "options": dict(storage.options),
        "revision_tag": storage.revision_tag,
        "explicit_seat_revision": storage.explicit_seat_revision,
    }


def _storage_seat(data: Mapping[str, Any]) -> Any:
    from mi.annotation.store import SeatConfig as StorageSeat

    return StorageSeat(**data)


def _persistable_options(options: Mapping[str, Any]) -> dict[str, Any]:
    kept = {k: v for k, v in options.items() if k != "transport"}
    return json.loads(json.dumps(redact(kept), default=str))


def _doc_ref(doc: StoredDocument) -> dict[str, Any]:
    """The reference of the exact input a document gave the model, with the call log's
    document-reference fields (``mi.llm.prompt.DOCUMENT_REF_FIELDS``): its id, stored version,
    text hash and the SHA-256 of its rendered block (``to_llm_document``: text plus prompt
    metadata such as title or publication time, which can change without a new version)."""
    from mi.annotation.prompts import to_llm_document

    body = doc.clean_text or ""
    return {
        "id": str(doc.id),
        "content_version": int(doc.content_version or 1),
        "text_sha256": doc.text_sha256 or (sha256_text(body) if body else None),
        "block_sha256": block_sha256(to_llm_document(doc)),
    }


def document_ref(doc: StoredDocument) -> dict[str, Any]:
    """The input identity of ``doc`` as it is now (:func:`_doc_ref`): what a caller records when
    it selects documents, so :func:`submit_seat_batches` sends exactly the input it selected."""
    return _doc_ref(doc)


REVISED = "document revised after batch submission (its input changed)"


def _drift(ref: Mapping[str, Any], doc: StoredDocument) -> str | None:
    """Why ``doc`` no longer gives the input recorded in ``ref`` (keys ``ref`` has), or None.
    Recheck the owner policy against the current document before using a model reply."""
    from mi.core.redistribution import WITHHELD, withholds_premium_body

    if withholds_premium_body(doc.meta):
        return WITHHELD
    current = _doc_ref(doc)
    return REVISED if any(current.get(key) != value for key, value in ref.items()) else None


def _job_meta(job: LLMBatchJob) -> dict[str, Any]:
    return dict((job.provider_status or {}).get("mi") or {})


def _set_meta(job: LLMBatchJob, **changes: Any) -> None:
    status = dict(job.provider_status or {})
    status["mi"] = {**dict(status.get("mi") or {}), **changes}
    job.provider_status = status


def _set_provider_status(job: LLMBatchJob, batch: ProviderBatch) -> None:
    status = dict(job.provider_status or {})
    status["provider"] = nul_free(redact(dict(batch.raw)))  # provider data: no NUL in JSONB
    job.provider_status = status
    job.output_file_id = batch.output_file_id or job.output_file_id
    job.error_file_id = batch.error_file_id or job.error_file_id


def _verified_batch_id(job: LLMBatchJob) -> str | None:
    return None if _job_meta(job).get("adoption_unverified") else job.provider_batch_id


def _lock_key(job_id: uuid.UUID) -> int:
    return int.from_bytes(job_id.bytes[:8], "big", signed=True)


@contextlib.contextmanager
def _job_lock(engine: Engine, job_id: uuid.UUID) -> Iterator[bool]:
    """A session-level advisory lock per job: concurrent submitters/pollers skip the job."""
    key = _lock_key(job_id)
    with engine.connect() as conn:
        got = bool(conn.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": key}))
        conn.commit()
        try:
            yield got
        finally:
            if got:
                conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
                conn.commit()


def provider_for_job(job: LLMBatchJob, *, transport: Any = None) -> APIProvider:
    options = dict(_job_meta(job).get("provider_options") or {})
    if transport is not None:
        options["transport"] = transport
    return build_provider(job.provider, job.model, options=options)


def _read_lines(job: LLMBatchJob) -> tuple[str, list[dict[str, Any]]]:
    try:
        content = read_private(data_root(), job.request_lines_path)
    except UnicodeDecodeError:  # corrupt bytes: the same recovery as a sha256 mismatch
        raise ProviderError(
            f"batch job {job.id}: request lines {job.request_lines_path} are not valid UTF-8"
        ) from None
    if content is None:
        raise ProviderError(f"batch job {job.id}: request lines {job.request_lines_path} missing")
    if sha256_hex(content) != job.request_lines_sha256:
        raise ProviderError(f"batch job {job.id}: request lines changed since they were written")
    return content, list(_jsonl(content))


def _reserve_rows(session: Session, job_id: uuid.UUID) -> list[tuple[uuid.UUID, uuid.UUID]]:
    """``(batch_request_id, reservation id)`` of every reserve row of the job, oldest first
    (ids are UUIDv7). A request re-reserved before a delayed send has several."""
    rows = session.execute(
        select(LLMCostLedger.batch_request_id, LLMCostLedger.id)
        .where(
            LLMCostLedger.entry == "reserve",
            LLMCostLedger.batch_request_id.in_(
                select(LLMBatchRequest.id).where(LLMBatchRequest.job_id == job_id)
            ),
        )
        .order_by(LLMCostLedger.id)
    ).all()
    return [(req_id, res_id) for req_id, res_id in rows if req_id is not None]


def _reserve_ids(session: Session, job_id: uuid.UUID) -> dict[uuid.UUID, uuid.UUID]:
    """batch_request_id -> its latest reservation id, from the ledger (robust to a crash before
    the request row was linked)."""
    return dict(_reserve_rows(session, job_id))


_RATE_KINDS = ("input", "cache_read", "cache_write", "output")


def _rates_meta(price: ModelPrice, version: str) -> dict[str, Any]:
    """The full rate card of ``price`` as JSON: base and batch rates, the input ceiling and the
    long-context tier, so settlement reproduces exactly what applied at submission."""
    card: dict[str, Any] = {
        "provider": price.provider,
        "model": price.model,
        **{k: str(getattr(price, k)) for k in (*_RATE_KINDS, "batch_multiplier")},
        "max_input_tokens": price.max_input_tokens,
        "long_context": None,
    }
    if price.long_context is not None:
        card["long_context"] = {
            "threshold_tokens": price.long_context.threshold_tokens,
            **{k: str(getattr(price.long_context, k)) for k in _RATE_KINDS},
        }
    return {"price_version": version, "price": card}


def _rates(meta: Mapping[str, Any]) -> tuple[ModelPrice | None, str | None]:
    """The rate card persisted at submission (``None`` for jobs from before it was persisted)."""
    raw = meta.get("price")
    if not isinstance(raw, Mapping):
        return None, None
    long_raw = raw.get("long_context")
    long_context = (
        LongContextPrice(
            threshold_tokens=int(long_raw["threshold_tokens"]),
            **{k: Decimal(str(long_raw[k])) for k in _RATE_KINDS},
        )
        if isinstance(long_raw, Mapping)
        else None
    )
    max_input = raw.get("max_input_tokens")
    price = ModelPrice(
        provider=str(raw["provider"]),
        model=str(raw["model"]),
        **{k: Decimal(str(raw[k])) for k in (*_RATE_KINDS, "batch_multiplier")},
        max_input_tokens=int(max_input) if max_input is not None else None,
        long_context=long_context,
    )
    return price, meta.get("price_version")


def _seat_lock_key(seat: str) -> int:
    digest = sha256_hex(f"mi.llm.batch.seat:{seat}")
    return int.from_bytes(bytes.fromhex(digest[:16]), "big", signed=True)


@contextlib.contextmanager
def seat_lock(engine: Engine, seat: str) -> Iterator[None]:
    """Blocking session-level advisory lock per seat. Ingest (which turns pending batch
    documents into annotations) and the runner's count-select-submit for a batch seat take it,
    so the documents held for a seat cannot change between selecting and submitting.

    The weekly document cap counts batch requests like sync calls, from the ledger
    (``mi.annotation.gate.api_seat_weekly_docs``): each request's reservation holds its
    document references from before submission, so a pending, settled or lost request counts
    in the weeks of its ledger span, and an expired or canceled (released) one does not."""
    key = _seat_lock_key(seat)
    with engine.connect() as conn:
        conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": key})
        conn.commit()
        try:
            yield
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
            conn.commit()


def _group_documents(
    documents: Sequence[StoredDocument], min_size: int, max_size: int
) -> list[list[StoredDocument]]:
    """Requests of ``min_size``..``max_size`` documents. When ``max_size`` is too small for the
    even packer (``< 2 * min_size - 1``), consecutive groups of ``max_size``; a tail smaller
    than ``min_size`` is left for a later run rather than sent undersized."""
    docs = list(documents)
    if max_size >= 2 * min_size - 1:
        # pack() is generic in practice; it only slices the sequence it is given.
        return cast(list[list[StoredDocument]], pack_documents(cast(Any, docs), min_size, max_size))
    groups = [docs[i : i + max_size] for i in range(0, len(docs), max_size)]
    return [g for g in groups if len(g) >= min_size]


def _release_job(
    engine: Engine,
    job_id: uuid.UUID,
    guard: SpendGuard,
    reason: str,
    *,
    status: str,
    clear_submit_attempt: bool = False,
) -> None:
    """Release every reservation of the job (idempotent) and close it with ``status``.

    Every release takes this exit, so it keeps the job's stop evidence. An attempted job's
    upload or create may have noted a billing stop beside its request lines whose account block
    was not written (``BatchAdapter.check``); account recovery and the dispatch check find that
    note only while the job is prepared with open reservations. The noted stop is written first
    (:func:`_write_stop_before_release`). When it cannot be, nothing is released and the error
    propagates: the job stays as it is, with its note still in force (as recovery keeps a job
    whose note cannot be read). A job whose submission was never attempted sent nothing, so its
    note is not looked for."""
    with Session(engine, expire_on_commit=False) as session:
        job = session.get(LLMBatchJob, job_id)
        if job is None:
            return
        session.expunge(job)
        reservations = [res_id for _req, res_id in _reserve_rows(session, job_id)]
    if _job_meta(job).get("submit_attempted_at"):
        _write_stop_before_release(job, guard)
    for reservation in reservations:
        guard.release(reservation, reason)
    with Session(engine) as session, session.begin():
        job = session.get(LLMBatchJob, job_id, with_for_update=True)
        if job is None:
            return
        job.status = status
        job.error = redact(reason)[:4000]
        if clear_submit_attempt:
            _set_meta(job, submit_attempted_at=None, submission_unknown=False)
        if status == "cancelled":
            for req in session.scalars(
                select(LLMBatchRequest).where(
                    LLMBatchRequest.job_id == job_id, LLMBatchRequest.status == "pending"
                )
            ):
                req.status = "canceled"
                req.error = "cancelled before submission"
                req.ingested_at = _now()


def _write_stop_before_release(job: LLMBatchJob, guard: SpendGuard) -> None:
    """Write the billing stop an attempted job noted (:func:`_recover_noted_stop`) before the job
    is released. The block failing raises, so nothing is released. A note that cannot be read
    (``ProviderError``; e.g. the guarded data root is unavailable) can only hide a stop of this
    month or an earlier one. When the account is already stopped for this month, the release goes
    ahead: such a stop is in force, or its month is over (only the current month's stop gates a
    call). Otherwise the release is refused."""
    try:
        _recover_noted_stop(job, guard)
    except ProviderError:
        if not guard.blocked(job.account):
            raise


def unbilled_note_path(lines_path: str) -> str:
    """Where a job's submission notes that it was never billed: beside its request lines."""
    return f"{lines_path.removesuffix('.jsonl')}.unbilled.json"


def _note_unbilled(engine: Engine, job: LLMBatchJob, reason: str) -> None:
    """Note durably, before its release is written, that the job's submission was never billed:
    its create was never sent (stopped before it was handed to the HTTP client, the dispatch
    check's refusal included; never connected) or the provider refused it before inference (a
    4xx other than 408/409). As a sync call notes ``released`` in its archived attempt: a release
    that cannot be written, or is refused (the job's billing stop note cannot be written first,
    :func:`_release_job`), leaves the job prepared with its attempt marked, and recovery and
    ``cancel`` release it from this note instead of holding it as possibly submitted (and
    charging its estimate).

    The note goes beside the job's request lines; when the guarded data root refuses it (any
    error: unmounted, read-only, full), it is kept in the job's row (``unbilled``) instead, the
    store a refused release still reaches. Best effort: a note that neither keeps is logged and
    the release is still written."""
    note = {"reason": redact(reason)[:2000], "at": _now().isoformat()}
    try:
        write_private(
            data_root(), unbilled_note_path(job.request_lines_path), json.dumps(note), durable=True
        )
        return
    except Exception as exc:
        _LOG.warning(
            "unbilled note of batch job %s not written: %s; kept in its row",
            job.id,
            redact(f"{type(exc).__name__}: {exc}"),
        )
    try:
        with Session(engine) as session, session.begin():
            row = session.get(LLMBatchJob, job.id, with_for_update=True)
            if row is not None:
                _set_meta(row, unbilled=nul_free(note))
    except Exception as exc:
        _LOG.warning(
            "unbilled note of batch job %s not kept in its row either: %s",
            job.id,
            redact(f"{type(exc).__name__}: {exc}"),
        )


def _noted_unbilled(job: LLMBatchJob) -> str | None:
    """Why the job's submission noted that it was never billed (:func:`_note_unbilled`: in the
    job's row, else beside its request lines), or None. A note that is not the object
    :func:`_note_unbilled` writes releases nothing (it is ignored: the job stays held), and one
    that cannot be read keeps the job as it is (``ProviderError``)."""
    kept = _job_meta(job).get("unbilled")
    if isinstance(kept, Mapping) and isinstance(kept.get("reason"), str) and kept["reason"]:
        return str(kept["reason"])
    try:
        text_ = read_private(data_root(), unbilled_note_path(job.request_lines_path))
    except BATCH_NOTE_READ_ERRORS as exc:
        raise ProviderError(
            f"batch job {job.id}: its unbilled note cannot be read ({type(exc).__name__})"
        ) from None
    if text_ is None:
        return None
    try:
        note = json.loads(text_)
    except ValueError:
        note = None
    reason = note.get("reason") if isinstance(note, dict) else None
    if not isinstance(reason, str) or not reason:
        _LOG.warning("unbilled note of batch job %s is malformed; ignored", job.id)
        return None
    return reason


def _release_unbilled(
    engine: Engine,
    job: LLMBatchJob,
    guard: SpendGuard,
    reason: str,
    *,
    clear_submit_attempt: bool = False,
) -> None:
    """Release (``failed``) a job whose submission was never billed, noted first
    (:func:`_note_unbilled`) so a release that cannot be written, or is refused, is recovered as
    a release."""
    _note_unbilled(engine, job, reason)
    _release_job(
        engine,
        job.id,
        guard,
        reason,
        status="failed",
        clear_submit_attempt=clear_submit_attempt,
    )


def pending_document_ids(
    engine: Engine, *, seat: str, storage_seat: Any = None, contract: Any = None
) -> set[uuid.UUID]:
    """Documents ``seat``'s batch jobs hold from selection for another paid request:

    - every document of an open request (its job prepared, submitted or ended): its result
      may still arrive;
    - a document of a request an automatic path closed after its paid result was lost
      (errored and charged, not settled at estimate by the owner), only while it would give
      the same input under the same annotation contract: its stored version, text hash and
      rendered block are the ones submitted, and the job's prompt template and schema version
      are those of ``contract`` (default :func:`current_contract`: what a new request would
      be sent under), as is its cell identity when ``storage_seat`` (the seat's current
      ``mi.annotation.store.SeatConfig``) is given. A revised document or a changed contract
      is a new annotation cell, eligible again (#258);
    - every document a Q11a quote repair holds (pending or dispatched, whatever the job's state):
      its paid reply is stored once the repair is made or given up."""
    contract = contract or current_contract()
    with Session(engine) as session:
        held: set[uuid.UUID] = {
            doc_id
            for ids in session.scalars(
                select(LLMBatchRequest.document_ids)
                .join(LLMBatchJob, LLMBatchJob.id == LLMBatchRequest.job_id)
                .where(
                    LLMBatchJob.seat == seat,
                    LLMBatchJob.status.in_(OPEN_JOB_STATES),
                    LLMBatchRequest.status == "pending",
                )
            )
            for doc_id in (ids or ())
        }
        for status in session.scalars(
            select(LLMBatchJob.provider_status).where(
                LLMBatchJob.seat == seat,
                LLMBatchJob.provider_status.contains({"mi": {"repair_pending": True}}),
            )
        ):
            for intent in (((status or {}).get("mi") or {}).get("repairs") or {}).values():
                if isinstance(intent, Mapping) and intent.get("status") in _REPAIR_OPEN:
                    held.update(uuid.UUID(str(d)) for d in intent.get("documents") or ())
        lost = session.execute(
            select(LLMBatchRequest.custom_id, LLMBatchRequest.document_ids, LLMBatchJob)
            .join(LLMBatchJob, LLMBatchJob.id == LLMBatchRequest.job_id)
            .where(
                LLMBatchJob.seat == seat,
                LLMBatchRequest.status == "errored",
                ~LLMBatchJob.provider_status.contains({"mi": {"operator_estimate": True}}),
                exists().where(
                    LLMCostLedger.batch_request_id == LLMBatchRequest.id,
                    LLMCostLedger.entry == "settle",
                ),
            )
        ).all()
        submitted: dict[uuid.UUID, list[Mapping[str, Any]]] = {}
        for custom_id, doc_ids, job in lost:
            meta = _job_meta(job)
            if (meta.get("template_sha") or job.prompt_sha) != contract.template_sha or (
                meta.get("schema_version") or job.schema_version
            ) != contract.schema_version:
                continue
            if storage_seat is not None and _seat_revision(meta) != storage_seat.seat_revision:
                continue
            refs = {
                str(ref.get("id")): ref
                for ref in ((meta.get("requests") or {}).get(custom_id) or {}).get("documents")
                or ()
            }
            for doc_id in doc_ids or ():
                submitted.setdefault(doc_id, []).append(refs.get(str(doc_id)) or {})
        if submitted:
            for doc in session.scalars(
                select(StoredDocument).where(StoredDocument.id.in_(list(submitted)))
            ):
                # Without a recorded reference nothing proves the input changed: held.
                if any(not ref or _drift(ref, doc) is None for ref in submitted[doc.id]):
                    held.add(doc.id)
    return held


@dataclass(frozen=True)
class BatchRequestPlan:
    """One request line before submission: its documents, exact body and cost estimate."""

    custom_id: str
    documents: tuple[StoredDocument, ...]
    body: Mapping[str, Any]
    estimate: TokenUsage
    meta: Mapping[str, Any]


def build_requests(
    api: APIProvider,
    documents: Sequence[StoredDocument],
    *,
    min_size: int = MIN_BATCH,
    max_size: int = MAX_BATCH,
    job_id: uuid.UUID | None = None,
    max_input_tokens: int | None = None,
    contract: Any = None,
) -> list[BatchRequestPlan]:
    """Pack documents ``min_size``..``max_size`` per request (the seat's ``batch_size``) and
    build each request's body exactly as sync delivery would (the annotation ``contract``'s
    prompt + batch instruction, ``batch_schema(contract.json_schema, ids)``, cache-friendly
    static prefix first; default :func:`current_contract`, Q11a prompt v2).

    A request whose upper-bound input estimate exceeds the price's ``max_input_tokens`` is
    split in halves (below ``min_size`` if it must, like sync delivery); a single document
    that alone exceeds it is left out (the runner records such documents as too large before
    submitting). ``custom_id`` is ``<job id hex>-<index>``: unique to the job, so a provider
    batch found by an operator can be verified against exactly this job's requests."""
    from mi.annotation.prompts import to_llm_document

    contract = contract or current_contract()
    prompt = batch_prompt(contract)
    adapter = adapter_for(api)
    plans: list[BatchRequestPlan] = []

    def plan(group: Sequence[StoredDocument]) -> None:
        llm_docs = [to_llm_document(d) for d in group]
        schema = batch_schema(contract.json_schema, [d.id for d in llm_docs])
        rendered = api.render(TASK, prompt, schema, llm_docs)
        # Exactly what sync delivery sends (redacted), as the batch line carries it (without
        # sync-only fields): the estimate is the one the reservation is made from.
        body = _request_body(adapter.request_line("", api.request_body(rendered, schema)))
        estimate = api.estimate(body)
        if max_input_tokens is not None and estimate.total_input > max_input_tokens:
            if len(group) > 1:
                half = (len(group) + 1) // 2
                plan(group[:half])
                plan(group[half:])
            return
        plans.append(
            BatchRequestPlan(
                custom_id=f"{(job_id.hex if job_id else 'mi')}-{len(plans):04d}",
                documents=tuple(group),
                body=body,
                estimate=estimate,
                meta={
                    "prompt_sha": sha256_hex(rendered),
                    "schema_version": schema_version_of(schema),
                    "documents": [_doc_ref(d) for d in group],
                },
            )
        )

    for group in _group_documents(documents, min_size, max_size):
        plan(group)
    return plans


def _reload_documents(engine: Engine, docs: Sequence[StoredDocument]) -> list[StoredDocument]:
    """The selected inputs still present and eligible for paid annotation, in order."""
    from mi.collectors.premium import awaiting_premium_full_text

    if not docs:
        return []
    ids = [doc.id for doc in docs]
    with Session(engine, expire_on_commit=False) as session:
        rows = {
            d.id: d
            for d in session.scalars(
                select(StoredDocument).where(
                    StoredDocument.id.in_(ids),
                    ~awaiting_premium_full_text(session, document_ids=ids),
                )
            )
        }
        session.expunge_all()
    return [rows[d.id] for d in docs if d.id in rows]


def _usd_left(
    api: APIProvider, guard: SpendGuard, *, seat: str, seat_weekly_usd_cap: Decimal | None
) -> Decimal:
    """What is left of the account's monthly budget and the seat's weekly USD cap now."""
    month = f"{guard.now():%Y-%m}"
    account = next(
        (a for a in guard.summary(month).accounts if a.account == api.billing_account), None
    )
    left = (account.budget_usd - account.spent_usd) if account is not None else Decimal(0)
    if seat_weekly_usd_cap is not None:
        left = min(left, seat_weekly_usd_cap - guard.seat_week_spent(seat))
    return left


def fit_to_allowance(
    plans: Sequence[BatchRequestPlan],
    api: APIProvider,
    guard: SpendGuard,
    *,
    seat: str,
    seat_weekly_usd_cap: Decimal | None,
) -> list[BatchRequestPlan]:
    """The longest prefix of ``plans`` whose reservations (upper bound at batch prices, as
    :meth:`SpendGuard.reserve` prices them) fit what is left of the seat's weekly USD cap and
    the account's monthly budget. When not even the first fits, it is returned alone so the
    reservation refuses it with the guard's exact reason (and nothing is sent)."""
    if not plans:
        return []
    price = guard.price(api.billing_account, api.model)
    left = _usd_left(api, guard, seat=seat, seat_weekly_usd_cap=seat_weekly_usd_cap)
    fitted: list[BatchRequestPlan] = []
    for plan in plans:
        usd = price.upper_bound_cost(plan.estimate, delivery="batch")
        if usd > left:
            break
        left -= usd
        fitted.append(plan)
    return fitted or list(plans[:1])


# --- submission -----------------------------------------------------------------------------


def submit_seat_batches(
    engine: Engine,
    *,
    seat: str,
    provider: str,
    model: str,
    effort: str,
    documents: Sequence[StoredDocument],
    options: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    seat_weekly_usd_cap: Decimal | str | float | None = None,
    storage_seat: Any = None,
    min_size: int = MIN_BATCH,
    max_size: int = MAX_BATCH,
    guard: SpendGuard | None = None,
    contract: Any = None,
    document_data: Mapping[str, Mapping[str, Any]] | None = None,
    document_refs: Mapping[str, Mapping[str, Any]] | None = None,
    recover: bool = True,
) -> SubmitReport:
    """Submit ``documents`` for one API seat as a single provider batch job.

    ``documents`` are stored ``mi.db.models.Document`` rows the caller selected (missing
    annotation cells). Documents already in an open job of this seat are skipped; fewer than
    ``min_size`` remaining documents submit nothing (``status="idle"``). ``max_size`` is the
    seat's ``batch_size`` (documents per request). Prepared jobs of this seat left by a crash
    are resumed first (callers should also call :func:`resume_prepared_jobs` before selecting
    documents, so recovery never depends on finding new work). With ``recover=False`` they are
    not: the caller recovered them itself, under the seat lock, before it checked its policy and
    selected ``documents`` (the runner: ``mi.annotation.runner._recover_batch_seat``). A second
    pass there would look up every job whose submission is uncertain again (OpenAI's batch list,
    page by page) between the caller's check and this job's own send, so a policy edit landing
    during it would go unseen. A prepared job keeps its documents in flight and its
    reservations open until a later recovery (the next run's, or a poll's) decides it. Raises
    ``BudgetExceeded``
    (nothing sent) when any request's reservation is refused, ``WindowClosed`` outside the
    night window, and the provider's error for a definite submission failure (reservations
    released).

    ``storage_seat`` is the ``mi.annotation.store.SeatConfig`` the results are stored under;
    by default :func:`default_storage_seat`. ``options`` are the API route options (key_file,
    base_url, account, max_output_tokens, structured_output; ``transport`` for tests).
    The rates, prompt template sha, schema version and item schema that apply now are
    persisted on the job: settlement, validation and storage use them, not later edits.

    ``contract`` is the annotation contract the requests are built and stored under (default
    :func:`current_contract`); its per-document validation errors (``tolerated_errors``, Q11a
    schema v2) are persisted too, so ingest stores each document's result on its own, as sync
    delivery does. ``document_data`` (document id -> data, the runner's Q11a selection
    snapshot) is persisted for the submitted documents and stored with each of their attempts.

    ``document_refs`` (document id -> :func:`document_ref` taken when the caller selected the
    document) pins each document to the input it was selected on: the documents are read again
    before they are rendered, and one whose stored input changed meanwhile (another version,
    text or rendered block, e.g. an edit replacing a triage-approved text with a newer short or
    untriaged revision) is left out (``skipped_changed``), as is one without a selected
    reference. Its selection, and the snapshot recorded for it, held for the old input only; the
    next run selects it again under the rule. A premium body is left out either way.
    """
    from mi.ops.window import WindowClosed, allowed

    if not allowed():
        raise WindowClosed("batch submission is heavy work and waits for the night window")
    if not 1 <= min_size <= max_size <= MAX_BATCH:
        raise ValueError(f"need 1 <= min_size <= max_size <= {MAX_BATCH}")
    opts = dict(options or {})
    api = build_provider(provider, model, effort=effort, options=opts)
    adapter = adapter_for(api)
    api.api_key()  # NotConfigured before any work when the key file is missing or unsafe
    rawlog.check_writable()
    guard = guard or SpendGuard(engine)
    storage = storage_seat or default_storage_seat(seat, provider, model, effort)
    cap = Decimal(str(seat_weekly_usd_cap)) if seat_weekly_usd_cap is not None else None
    contract = contract or current_contract()

    resumed = (
        resume_prepared_jobs(
            engine,
            seat=seat,
            transport=opts.get("transport"),
            guard=guard,
            expected_storage_seat=storage,
        )
        if recover
        else ()
    )

    in_flight = pending_document_ids(engine, seat=seat, storage_seat=storage, contract=contract)
    seen: set[uuid.UUID] = set()
    docs: list[StoredDocument] = []
    skipped = 0
    for doc in documents:
        if doc.id in seen or not (doc.clean_text or "").strip():
            continue
        seen.add(doc.id)
        if doc.id in in_flight:
            skipped += 1
            continue
        docs.append(doc)
    job_id = uuid7()
    # Render from the documents as stored (server defaults included): the digest of each
    # rendered input is compared at ingest to detect metadata drift. Recheck the owner
    # policy and the caller's selected references before rendering or sending any request.
    from mi.core.redistribution import withholds_premium_body

    changed = 0
    current: list[StoredDocument] = []
    for doc in _reload_documents(engine, docs):
        if withholds_premium_body(doc.meta):
            continue
        if document_refs is not None and document_refs.get(str(doc.id)) != _doc_ref(doc):
            changed += 1
            continue
        current.append(doc)
    docs = current
    if changed:
        _LOG.info(
            "seat %s: %d selected document(s) changed before submission; left out", seat, changed
        )
    price = guard.price(api.billing_account, model)  # BudgetExceeded when it has none
    planned = build_requests(
        api,
        docs,
        min_size=min_size,
        max_size=max_size,
        job_id=job_id,
        max_input_tokens=price.max_input_tokens,
        contract=contract,
    )
    # Only the whole request lines that fit what is left of the seat's weekly USD cap and the
    # account's monthly budget; the rest wait for a later run (each request is still reserved
    # atomically below, so a concurrent spend can only refuse, never overspend).
    requests = fit_to_allowance(planned, api, guard, seat=seat, seat_weekly_usd_cap=cap)
    dropped = len(planned) - len(requests)
    if not requests:
        return SubmitReport(
            "idle",
            skipped_in_flight=skipped,
            reason=f"fewer_than_{min_size}_documents",
            resumed=resumed,
            skipped_changed=changed,
        )
    rates = _rates_meta(price, guard.prices.version)

    created = _now()
    lines = [adapter.request_line(r.custom_id, r.body) for r in requests]
    # What is persisted is exactly what is sent (redaction applies to both, never one).
    lines = redact(lines)
    request_meta = {
        req.custom_id: {**req.meta, "line_sha256": sha256_hex(canonical_json(line))}
        for req, line in zip(requests, lines, strict=True)
    }
    content = "".join(
        json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n" for line in lines
    )
    relpath = f"{LINES_DIR}/{created:%Y/%m/%d}/{job_id}.jsonl"

    with _job_lock(engine, job_id):
        write_private(data_root(), relpath, content)
        request_ids: dict[str, uuid.UUID] = {}
        with Session(engine) as session, session.begin():
            session.add(
                LLMBatchJob(
                    id=job_id,
                    provider=api.name,
                    account=api.billing_account,
                    model=model,
                    seat=seat,
                    task=TASK,
                    prompt_sha=contract.template_sha,
                    schema_version=contract.schema_version,
                    status="prepared",
                    request_lines_path=relpath,
                    request_lines_sha256=sha256_hex(content),
                    request_count=len(requests),
                    provider_status={
                        "mi": {
                            "run_id": run_id,
                            "effort": effort,
                            "seat_weekly_usd_cap": str(cap) if cap is not None else None,
                            "provider_options": _persistable_options(api.options),
                            "storage_seat": _storage_seat_dict(storage),
                            "submission_identity": submission_identity(api),
                            "template_sha": contract.template_sha,
                            "schema_version": contract.schema_version,
                            "item_schema": dict(contract.json_schema),
                            "tolerated_errors": contract.tolerated_errors,
                            "document_data": {
                                str(d.id): dict(data)
                                for r in requests
                                for d in r.documents
                                if (data := (document_data or {}).get(str(d.id)))
                            },
                            **rates,
                            "requests": request_meta,
                        }
                    },
                )
            )
            session.flush()
            for r in requests:
                request_ids[r.custom_id] = uuid7()
                session.add(
                    LLMBatchRequest(
                        id=request_ids[r.custom_id],
                        job_id=job_id,
                        custom_id=r.custom_id,
                        document_ids=[d.id for d in r.documents],
                        status="pending",
                        call_id=uuid7(),
                    )
                )

        # Reserve every request at batch prices before anything is sent; all or nothing.
        try:
            total = _reserve_job(engine, job_id, api, guard)
        except BaseException as exc:
            _release_job(
                engine,
                job_id,
                guard,
                f"reservation refused, nothing submitted: {type(exc).__name__}: {exc}",
                status="failed",
            )
            raise
        batch = _submit_job(engine, job_id, api, adapter, guard)

    return SubmitReport(
        "submitted",
        job_id=job_id,
        provider_batch_id=batch.id if batch else None,
        requests=len(requests),
        documents=sum(len(r.documents) for r in requests),
        reserved_usd=total,
        skipped_in_flight=skipped,
        reason=f"{dropped} request(s) wait for USD allowance" if dropped else "",
        resumed=resumed,
        skipped_changed=changed,
    )


_SAVED_CAP: Any = object()  # sentinel: the seat cap saved on the job at submission


def _reserve_job(
    engine: Engine,
    job_id: uuid.UUID,
    api: APIProvider,
    guard: SpendGuard,
    *,
    seat_weekly_usd_cap: Decimal | None = _SAVED_CAP,
) -> Decimal:
    """Reserve every request of the job at the current batch price, against the current
    month, week, budget and the seat's weekly USD cap (``seat_weekly_usd_cap``; at submission
    the cap saved moments earlier, at recovery the seat's current cap, which is then saved);
    link each reservation and record the rates used. Raises on the first refusal (the caller
    releases the job)."""
    with Session(engine, expire_on_commit=False) as session:
        job = session.get(LLMBatchJob, job_id)
        assert job is not None
        requests = list(
            session.scalars(
                select(LLMBatchRequest)
                .where(LLMBatchRequest.job_id == job_id)
                .order_by(LLMBatchRequest.custom_id)
            )
        )
        session.expunge_all()
    meta = _job_meta(job)
    if seat_weekly_usd_cap is _SAVED_CAP:
        cap_raw = meta.get("seat_weekly_usd_cap")
        cap = Decimal(str(cap_raw)) if cap_raw is not None else None
    else:
        cap = seat_weekly_usd_cap
    _content, lines = _read_lines(job)
    bodies = {str(line.get("custom_id")): _request_body(line) for line in lines}
    price = guard.price(job.account, job.model)
    # The provider's billing stop covers every route of its account: one a failed ledger write
    # left only in a sync call's archive is written before this job reserves.
    guard.recover_account(job.account)
    request_meta = meta.get("requests") or {}
    total = Decimal(0)
    for req in requests:
        reservation = guard.reserve(
            account=job.account,
            provider=job.provider,
            model=job.model,
            estimate=api.estimate(bodies[req.custom_id]),
            delivery="batch",
            seat=job.seat,
            run_id=meta.get("run_id"),
            seat_weekly_usd_cap=cap,
            call_id=req.call_id,
            request_id=str(req.id),
            # Before submission: the weekly document cap and the selection holds see them.
            documents=(request_meta.get(req.custom_id) or {}).get("documents") or (),
            batch_request_id=req.id,
        )
        total += reservation.usd
        with Session(engine) as session, session.begin():
            row = session.get(LLMBatchRequest, req.id)
            assert row is not None
            row.reservation_id = reservation.id
    with Session(engine) as session, session.begin():
        row_job = session.get(LLMBatchJob, job_id, with_for_update=True)
        assert row_job is not None
        row_job.reserved_usd = total
        _set_meta(
            row_job,
            seat_weekly_usd_cap=str(cap) if cap is not None else None,
            **_rates_meta(price, guard.prices.version),
        )
    return total


def _rereserve(
    engine: Engine,
    job_id: uuid.UUID,
    api: APIProvider,
    guard: SpendGuard,
    seat_weekly_usd_cap: Decimal | None,
) -> bool:
    """Before sending a previously unsent job: release its reservations (made in another
    period, perhaps at other prices or under another cap) and reserve again under today's
    budget, week, month, rates and the seat's CURRENT weekly USD cap (never the saved one). On
    refusal the job is released and failed; nothing is sent."""
    with Session(engine) as session:
        old = [res_id for _req, res_id in _reserve_rows(session, job_id)]
    for reservation in old:
        guard.release(reservation, "re-reserved before sending a previously unsent batch job")
    try:
        _reserve_job(engine, job_id, api, guard, seat_weekly_usd_cap=seat_weekly_usd_cap)
    except LLMError as exc:
        _release_job(
            engine,
            job_id,
            guard,
            f"re-reservation refused, nothing submitted: {type(exc).__name__}: {exc}",
            status="failed",
        )
        return False
    return True


def _record_submitted(engine: Engine, job_id: uuid.UUID, batch: ProviderBatch, **meta: Any) -> None:
    """Provider batch id, status and any verification state (``meta``) in one transaction."""
    with Session(engine) as session, session.begin():
        job = session.get(LLMBatchJob, job_id, with_for_update=True)
        assert job is not None
        job.provider_batch_id = batch.id
        job.submitted_at = job.submitted_at or _now()
        job.status = "submitted"
        job.error = None
        _set_meta(job, submission_unknown=False, **meta)
        _set_provider_status(job, batch)


def _submit_job(
    engine: Engine,
    job_id: uuid.UUID,
    api: APIProvider,
    adapter: BatchAdapter,
    guard: SpendGuard,
) -> ProviderBatch | None:
    """Send a prepared job exactly once. Call with the job lock held.

    The credential is read once and pinned for the upload and the create POST; the identity
    of exactly those headers is saved with the attempt, so reconciliation compares against
    the credentials that really sent the batch."""
    with adapter.pinned() as identity:
        return _submit_pinned(engine, job_id, api, adapter, guard, identity)


def _submit_pinned(
    engine: Engine,
    job_id: uuid.UUID,
    api: APIProvider,
    adapter: BatchAdapter,
    guard: SpendGuard,
    identity: str,
) -> ProviderBatch | None:
    """Mark the submission attempt, then submit. Everything after the mark is one control flow:
    whatever stops it before the provider answers (reading the request lines included) is
    decided by :func:`_unanswered`, so the ``try`` starts right at the mark. The job is read
    before the mark (the caller holds its lock): no I/O sits between the mark and the ``try``."""
    with Session(engine, expire_on_commit=False) as session:
        job = session.get(LLMBatchJob, job_id)
        if job is None:
            return None
        session.expunge(job)

    def on_input_file(file_id: str) -> None:
        with Session(engine) as session, session.begin():
            row = session.get(LLMBatchJob, job_id, with_for_update=True)
            assert row is not None
            row.input_file_id = file_id
        job.input_file_id = file_id

    attempt = CreateAttempt()
    exit_error: BaseException | None = None
    with Session(engine) as session, session.begin():
        row = session.get(LLMBatchJob, job_id, with_for_update=True)
        if row is None or row.status != "prepared" or row.provider_batch_id:
            return None
        if _job_meta(row).get("submit_attempted_at"):
            raise BatchSubmissionUnknown(f"batch job {job_id}: a submission was already attempted")
        _set_meta(row, submit_attempted_at=_now().isoformat(), submission_identity=identity)
    try:
        content, lines = _read_lines(job)
        with adapter.client() as client:
            adapter.submit(client, content, lines, job, guard, on_input_file, attempt)
    except BaseException as exc:
        if attempt.answer is None:
            if (replacement := _unanswered(engine, job, api, guard, attempt, exc)) is not None:
                raise replacement from None  # never chain a transport error: it may quote the key
            raise
        exit_error = exc  # after the answer arrived: the answer stands
    assert attempt.answer is not None
    return _answered(engine, job, api, adapter, guard, attempt.answer, exit_error)


def _unanswered(
    engine: Engine,
    job: LLMBatchJob,
    api: APIProvider,
    guard: SpendGuard,
    attempt: CreateAttempt,
    exc: BaseException,
) -> LLMError | None:
    """The bookkeeping of a submission stopped by ``exc`` after its attempt was marked, before the
    provider answered the create; returns the error to raise instead (``None``: ``exc`` itself).

    Whether the create was handed to the HTTP client (``attempt.began``) alone decides whether
    the provider may have created, and may bill, the batch. Before that, nothing billable was
    sent, whatever stopped the submission and wherever: reading the request lines; OpenAI's
    input upload (a timeout or another transport error, an error status, a billing refusal, a
    malformed reply) or storing its file id; the account's dispatch lock and its block and
    billing-stop checks; the database; the night window's WindowExpired. The job is released at
    $0 with its attempt cleared (:func:`_release_unsent`; the release writes a billing stop the
    upload noted first, or is refused, :func:`_release_job`), in the reserved recovery time for
    an interrupt, which then still stops the worker (as an unsent sync call). The error still
    propagates, a transport error as a redacted ``ProviderError``.

    After the create was handed to the client, a transport error that never connected releases
    the job too. Another transport error may have reached the provider: the job is held, flagged
    unknown, until it is reconciled. Anything else (an interrupt mid-send) leaves it held for
    recovery."""
    if not attempt.began:
        _release_unsent(engine, job, guard, exc)
        if isinstance(exc, httpx.HTTPError):  # sanitized; replaced, never chained
            return ProviderError(
                redact(
                    f"{api.name}: batch submission stopped before its create was sent (nothing "
                    f"was submitted): {type(exc).__name__}: {exc}"
                )
            )
        return None
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):  # nothing reached the provider
        reason = redact(f"{api.name}: batch submission failed: {type(exc).__name__}: {exc}")
        _release_unbilled(engine, job, guard, reason)
        return ProviderError(reason)
    if isinstance(exc, httpx.HTTPError):
        _mark_unknown(engine, job.id, f"{type(exc).__name__}: {exc}")
        return BatchSubmissionUnknown(
            redact(
                f"{api.name}: batch submission outcome unknown ({type(exc).__name__}); job "
                f"{job.id} stays prepared with its documents and reservations held until it "
                "is reconciled"
            )
        )
    return None


def _release_unsent(
    engine: Engine, job: LLMBatchJob, guard: SpendGuard, exc: BaseException
) -> None:
    """Release a job whose create was never sent: at $0, with its attempt cleared, noted unbilled
    first (:func:`_release_unbilled`). For an interrupt this runs in the reserved recovery time
    (``checkpoint_work``), and the interrupt still stops the worker, raised from a release that
    fails. An error's own release failure (or refusal) is raised instead."""
    from mi.ops.window import checkpoint_work

    reason = (
        str(exc)
        if isinstance(exc, BudgetExceeded)
        else redact(f"not sent: {type(exc).__name__}: {exc}".removesuffix(": "))
    )
    if isinstance(exc, Exception):
        _release_unbilled(engine, job, guard, reason, clear_submit_attempt=True)
        return
    with checkpoint_work():
        try:
            _release_unbilled(engine, job, guard, reason, clear_submit_attempt=True)
        except Exception as error:
            raise exc from error


def _refused(
    engine: Engine, job: LLMBatchJob, api: APIProvider, guard: SpendGuard, exc: LLMError
) -> LLMError | None:
    """The bookkeeping of a create the provider answered with a classified error (its status, or
    a reply that does not identify the batch); returns the error to raise instead (``None``:
    ``exc``). A 4xx other than 408/409 refused the request before anything was created: the job
    is released (a billing refusal's block is written by then). Otherwise the provider may have
    created the batch: the job is held, flagged unknown."""
    status_code = getattr(exc, "status_code", None)
    if status_code is not None and 400 <= status_code < 500 and status_code not in (408, 409):
        _release_unbilled(engine, job, guard, str(exc), clear_submit_attempt=True)
        return None
    _mark_unknown(engine, job.id, str(exc))
    return BatchSubmissionUnknown(redact(f"{api.name}: batch submission outcome unknown: {exc}"))


def _answered(
    engine: Engine,
    job: LLMBatchJob,
    api: APIProvider,
    adapter: BatchAdapter,
    guard: SpendGuard,
    resp: httpx.Response,
    exit_error: BaseException | None,
) -> ProviderBatch:
    """The bookkeeping of a create the provider answered: the answer is classified
    (:meth:`BatchAdapter.created`: a billing refusal is noted and stops the account) and the job
    recorded as submitted, released or held as the answer decides.

    An error or interrupt after the answer arrived (``exit_error``: leaving the dispatch lock,
    e.g. its read-only transaction failing to commit, or closing the HTTP client) never
    replaces the answer, as in a sync call (``APIProvider._exchange``): an error is logged, and
    an interrupt (the night window's WindowExpired) waits for this bookkeeping, done in the
    reserved recovery time, then stops the worker (raised from the answer's error, if any)."""
    from mi.ops.window import checkpoint_work

    meta: dict[str, Any] = {}
    if exit_error is not None:
        meta["dispatch_error"] = redact(f"{type(exit_error).__name__}: {exit_error}")[:2000]
        _LOG.warning(
            "batch job %s: the provider answered the create (HTTP %s), then %s; the answer stands",
            job.id,
            resp.status_code,
            meta["dispatch_error"],
        )

    def bookkeeping() -> ProviderBatch:
        try:
            batch = adapter.created(resp, job, guard)
        except LLMError as exc:
            if (replacement := _refused(engine, job, api, guard, exc)) is not None:
                raise replacement from None
            raise
        _record_submitted(engine, job.id, batch, **meta)
        return batch

    if exit_error is None or isinstance(exit_error, Exception):
        return bookkeeping()
    with checkpoint_work():
        try:
            bookkeeping()
        except Exception as error:
            raise exit_error from error
    raise exit_error


def _mark_unknown(engine: Engine, job_id: uuid.UUID, detail: str) -> None:
    """The job stays ``prepared`` (documents in flight, reservations held), flagged unknown."""
    with Session(engine) as session, session.begin():
        row = session.get(LLMBatchJob, job_id, with_for_update=True)
        assert row is not None
        _set_meta(row, submission_unknown=True, submission_unknown_at=_now().isoformat())
        row.error = redact(f"submission outcome unknown: {detail}")[:4000]


@dataclass(frozen=True)
class SendRequest:
    """What recovery asks the caller's policy before sending a never-sent prepared job.

    ``own_month_usd`` / ``own_week_usd`` are the job's own open reservations charged to the
    current month / ISO week: they are about to be released and reserved again, so a policy
    must not count them against the job (a job reserving exactly the cap must not block its
    own recovery).

    ``document_refs`` (document id -> :func:`document_ref` recorded when the saved request lines
    were rendered, ``{}`` when none was; :func:`request_inputs`) is the input those lines send.
    A policy that decides on the stored documents (their triage, text, sources, premium status)
    checks these references against the very rows it decides on, read in the same statement
    (:func:`input_drift`), and refuses with ``release`` on a mismatch: a row read in another
    snapshot (another revision committed in between) would admit the old lines under the new
    revision's eligibility."""

    job: LLMBatchJob
    document_ids: tuple[uuid.UUID, ...]
    own_month_usd: Decimal
    own_week_usd: Decimal
    document_refs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def documents(self) -> int:
        return len(self.document_ids)

    def saved_inputs(self) -> dict[str, Mapping[str, Any]]:
        """Every document of the request -> its recorded input (``{}``: none, never a match)."""
        return {str(d): self.document_refs.get(str(d)) or {} for d in self.document_ids}


@dataclass(frozen=True)
class SendDecision:
    """The caller's current seat policy for one :class:`SendRequest`.

    ``allowed``: send, re-reserving under ``seat_weekly_usd_cap`` (the seat's CURRENT cap).
    Otherwise the job waits (``blocked:<reason>``), or, with ``release`` (e.g. its documents
    are no longer eligible for the seat's source selector), it is released so the runner can
    select again."""

    allowed: bool
    reason: str = "ok"
    release: bool = False
    seat_weekly_usd_cap: Decimal | None = None


# Called under the seat lock, only inside the night window.
Authorizer = Callable[[SendRequest], SendDecision]


def resume_prepared_jobs(
    engine: Engine,
    *,
    seat: str | None = None,
    job_id: uuid.UUID | None = None,
    transport: Any = None,
    guard: SpendGuard | None = None,
    authorize: Authorizer | None = None,
    expected_storage_seat: Any = None,
    expected_account: str | None = None,
    expected_options: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Recover jobs a crash or a lost reply left ``prepared``; returns ``"<job>:<outcome>"``.

    Two separate things happen here:

    - **Adoption** of jobs that may already be at the provider (light work, always allowed):
      within :data:`RECONCILE_GRACE` of the attempt nothing is decided (``unknown``); OpenAI is
      looked up by ``metadata.mi_job_id`` through every page (found -> ``adopted``); Anthropic
      has no lookup, so the job stays ``prepared`` with its documents in flight and its
      reservations held (``unknown``) until the owner runs ``mi annotate batches adopt`` or
      ``cancel --confirm-not-submitted`` / ``--settle-at-estimate``.
    - **Sending** a job never attempted: only inside the night window and only when
      ``authorize(SendRequest)`` allows it. A listing without a match leaves the job held.
      ``authorize`` is the caller's current seat policy (mode, kill switch, active window,
      source eligibility, weekly doc and USD caps, budget; the job's own reservations
      excluded), evaluated under the seat lock; without it nothing is sent (``waiting``). A
      refusal leaves the job waiting (``blocked:<reason>``) or, with ``release``, releases it
      (``released:<reason>``). An allowed job is re-reserved under today's
      budget/week/month/rates and the seat's current USD cap (``released`` if refused) and
      sent once (``submitted``). Jobs with incomplete reservations are released
      (``released``), as is a job whose saved cell identity
      (``expected_storage_seat``), budget account (``expected_account``) or provider options
      (``expected_options``) no longer match the seat (``released:<what changed>``), and,
      before ``authorize`` is asked, one whose saved request lines would send an input changed
      since it was prepared (a document revised or gone: ``released:document_input_changed``;
      a body read through a premium session since: ``released:premium_body_withheld``; the
      runner selects the documents again). That early check reads the rows once; ``authorize``
      gets the saved references (``SendRequest.document_refs``) and checks them again on the
      rows it decides on, and validates the job's identity against the configuration it reads,
      so an edit committed in between never sends the old lines. Jobs whose submission was
      attempted (sent or uncertain) keep their exact request lines: adoption and recovery never
      re-render or replace them.
    """
    guard = guard or SpendGuard(engine)
    with Session(engine) as session:
        query = select(LLMBatchJob.id).where(LLMBatchJob.status == "prepared")
        if seat is not None:
            query = query.where(LLMBatchJob.seat == seat)
        if job_id is not None:
            query = query.where(LLMBatchJob.id == job_id)
        job_ids = list(session.scalars(query.order_by(LLMBatchJob.created_at)))
    outcomes: list[str] = []
    for jid in job_ids:
        with _job_lock(engine, jid) as locked:
            if not locked:
                continue
            try:
                outcome = _resume_one(
                    engine,
                    jid,
                    transport,
                    guard,
                    authorize,
                    expected_storage_seat,
                    expected_account,
                    expected_options,
                )
            except (LLMError, httpx.HTTPError) as exc:  # one job's trouble never blocks others
                outcome = "error:" + redact(f"{type(exc).__name__}: {exc}")
            outcomes.append(f"{jid}:{outcome}")
    return tuple(outcomes)


def _all_reservations_open(engine: Engine, job_id: uuid.UUID) -> bool:
    """Whether every request of the job holds an open (unsettled, unreleased) reservation."""
    with Session(engine) as session:
        latest = _reserve_ids(session, job_id)
        request_ids = set(
            session.scalars(select(LLMBatchRequest.id).where(LLMBatchRequest.job_id == job_id))
        )
        if not request_ids or set(latest) != request_ids:
            return False
        closed = set(
            session.scalars(
                select(LLMCostLedger.reservation_id).where(
                    LLMCostLedger.reservation_id.in_(list(latest.values())),
                    LLMCostLedger.entry.in_(("settle", "release")),
                )
            )
        )
        return not closed


def _own_open_usd(engine: Engine, job_id: uuid.UUID, guard: SpendGuard) -> tuple[Decimal, Decimal]:
    """USD of the job's open reservations that count in the current month and ISO week: with
    the spend query's rule, an open reservation counts in its own period and every later one
    until it is settled or released (so after month-end the job still finds its own)."""
    from mi.llm.spend import period_month, period_week

    moment = guard.now()
    month, week = period_month(moment), period_week(moment)
    with Session(engine) as session:
        ids = [res_id for _req, res_id in _reserve_rows(session, job_id)]
        if not ids:
            return Decimal(0), Decimal(0)
        closed = set(
            session.scalars(
                select(LLMCostLedger.reservation_id).where(
                    LLMCostLedger.reservation_id.in_(ids),
                    LLMCostLedger.entry.in_(("settle", "release")),
                )
            )
        )
        rows = session.scalars(select(LLMCostLedger).where(LLMCostLedger.id.in_(ids))).all()
        open_rows = [r for r in rows if r.id not in closed]
        return (
            sum((Decimal(r.usd) for r in open_rows if r.period_month <= month), Decimal(0)),
            sum((Decimal(r.usd) for r in open_rows if r.period_week <= week), Decimal(0)),
        )


def _resume_one(
    engine: Engine,
    job_id: uuid.UUID,
    transport: Any,
    guard: SpendGuard,
    authorize: Authorizer | None,
    expected_storage_seat: Any,
    expected_account: str | None = None,
    expected_options: Mapping[str, Any] | None = None,
) -> str:
    from mi.ops.window import allowed

    with Session(engine, expire_on_commit=False) as session:
        job = session.get(LLMBatchJob, job_id)
        if job is None or job.status != "prepared":
            return "skipped"
        session.expunge(job)
        reservations = _reserve_ids(session, job_id)
        requests = list(
            session.scalars(select(LLMBatchRequest).where(LLMBatchRequest.job_id == job_id))
        )
        request_ids = {r.id for r in requests}
        doc_ids = tuple(
            d for r in requests if r.status == "pending" for d in (r.document_ids or ())
        )

    decision = SendDecision(False, "waiting")

    def refusal() -> str | None:
        """Why this job may not be sent now (``None``: send, under ``decision``'s cap)."""
        nonlocal decision
        if authorize is None or not allowed():
            return "waiting"
        changed = identity_drift(
            job,
            storage_seat=expected_storage_seat,
            account=expected_account,
            options=expected_options,
        )
        if changed is not None:
            _release_job(
                engine,
                job_id,
                guard,
                f"not sent: {changed}; nothing was submitted",
                status="failed",
            )
            return f"released:{changed}"
        if (revised := _inputs_changed(engine, job, requests)) is not None:
            # The saved lines would send an old input (or a premium body): never send them.
            # The runner selects the documents again.
            _release_job(
                engine,
                job_id,
                guard,
                f"not sent: {revised}; the documents return to selection",
                status="failed",
            )
            return f"released:{revised}"
        own_month, own_week = _own_open_usd(engine, job_id, guard)
        # The policy reads the rows (and the seat) again: it checks the saved inputs and the
        # job's identity on what it reads, so an edit committed since the checks above cannot
        # admit these lines.
        decision = authorize(
            SendRequest(job, doc_ids, own_month, own_week, request_inputs(job, requests))
        )
        if decision.allowed:
            return None
        if decision.release:
            _release_job(
                engine,
                job_id,
                guard,
                f"not sent: {decision.reason}; the documents return to selection",
                status="failed",
            )
            return f"released:{decision.reason}"
        return f"blocked:{decision.reason}"

    meta = _job_meta(job)
    attempted_at = meta.get("submit_attempted_at")
    api = provider_for_job(job, transport=transport)
    adapter = adapter_for(api)
    if not attempted_at:
        # Every request must still hold an OPEN reservation (an interrupted re-reservation
        # can leave some released): otherwise release the job rather than leave it waiting.
        if set(reservations) != request_ids or not _all_reservations_open(engine, job_id):
            _release_job(
                engine,
                job_id,
                guard,
                "interrupted before every request was reserved; nothing was submitted",
                status="failed",
            )
            return "released"
        if (refused := refusal()) is not None:
            return refused
        if not _rereserve(engine, job_id, api, guard, decision.seat_weekly_usd_cap):
            return "released"
        _submit_job(engine, job_id, api, adapter, guard)
        return "submitted"
    if (refused := _refused_for_billing(engine, job, guard)) is not None:
        return refused
    if (unbilled := _noted_unbilled(job)) is not None:
        # The submission was never billed and only its release failed to be written.
        _release_job(
            engine,
            job_id,
            guard,
            f"{unbilled} (released by recovery from its unbilled note)",
            status="failed",
            clear_submit_attempt=True,
        )
        return "released:unbilled"
    if _now() - datetime.fromisoformat(str(attempted_at)) < RECONCILE_GRACE:
        return "unknown"
    if not adapter.can_find_submitted:
        with Session(engine) as session, session.begin():
            row = session.get(LLMBatchJob, job_id, with_for_update=True)
            assert row is not None
            _set_meta(row, submission_unknown=True)
            row.error = (
                f"{row.provider}: submission outcome unknown and the provider offers no lookup; "
                "the documents stay in flight and the reservations are kept (fail closed). "
                "Check the provider console; if no batch was created, run "
                f"`mi annotate batches cancel {job_id} --confirm-not-submitted`."
            )
        return "unknown"
    with adapter.pinned() as lookup_identity, adapter.client() as client:
        found = adapter.find_submitted(client, job_id, guard, since=job.created_at or _now())
    if found is not None:
        _record_submitted(engine, job_id, found)
        return "adopted"
    if not same_identity(job, lookup_identity):
        # The list came from another key/project/endpoint: its silence proves nothing about
        # the project the batch was sent to. Keep everything held.
        return "unknown:credentials_changed"
    return "unknown"


INPUT_CHANGED = "document_input_changed"


def request_inputs(
    job: LLMBatchJob, requests: Sequence[LLMBatchRequest]
) -> dict[str, dict[str, Any]]:
    """Document id -> the input reference (:func:`document_ref`: id, stored version, text hash,
    rendered block) recorded for it when the job's pending request lines were rendered, ``{}``
    when none was recorded. Those lines send exactly that input, whatever is stored now."""
    request_meta = _job_meta(job).get("requests") or {}
    out: dict[str, dict[str, Any]] = {}
    for req in requests:
        if req.status != "pending":
            continue
        refs = {
            str(ref.get("id")): ref
            for ref in (request_meta.get(req.custom_id) or {}).get("documents") or ()
            if isinstance(ref, Mapping)
        }
        for doc_id in req.document_ids or ():
            out[str(doc_id)] = dict(refs.get(str(doc_id)) or {})
    return out


def input_drift(
    refs: Mapping[str, Mapping[str, Any]], docs: Iterable[StoredDocument]
) -> str | None:
    """Why saved request lines that send the inputs ``refs`` records (document id -> reference,
    :func:`request_inputs`) may not be sent with the stored rows ``docs`` as they are: a body
    read through a premium session since (``premium_body_withheld``: never sent to a model
    provider), or a document revised, gone or without a recorded reference
    (:data:`INPUT_CHANGED`: a decision on the current rows would admit the old input under the
    new revision's eligibility). ``None`` when every document still gives its recorded input.

    A caller that decides on the rows (triage, text, sources) passes the rows it decides on, read
    in the same statement, so the decision and this check see one snapshot."""
    stored = {str(d.id): d for d in docs}
    for doc_id in sorted(refs):
        ref, doc = refs[doc_id], stored.get(doc_id)
        if not ref or doc is None:
            return INPUT_CHANGED
        if (why := _drift(ref, doc)) is not None:
            return INPUT_CHANGED if why == REVISED else why
    return None


def _inputs_changed(
    engine: Engine, job: LLMBatchJob, requests: Sequence[LLMBatchRequest]
) -> str | None:
    """Why a never-sent job's pending request lines may no longer be sent (:func:`input_drift`
    on the stored rows: a premium body, or a document revised, gone or without a recorded
    reference), or ``None``. An early check before the send policy is asked; the policy checks
    the same references again on the rows it decides on (``SendRequest.document_refs``)."""
    from mi.annotation.selection import REASON_AWAITING_FULL_TEXT
    from mi.collectors.premium import awaiting_premium_full_text

    refs = request_inputs(job, requests)
    ids = [uuid.UUID(doc_id) for doc_id in refs]
    with Session(engine) as session:
        awaiting = awaiting_premium_full_text(session, document_ids=ids)
        rows = session.execute(
            select(StoredDocument, awaiting.label("held")).where(StoredDocument.id.in_(ids))
        ).all()
        drift = input_drift(refs, [doc for doc, _ in rows])
        return drift or (REASON_AWAITING_FULL_TEXT if any(held for _, held in rows) else None)


def identity_drift(
    job: LLMBatchJob,
    *,
    storage_seat: Any = None,
    account: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> str | None:
    """Why a job saved with its seat's inference identity may not be sent (or repaired) by a seat
    configured as given now: its cell identity (``storage_seat``: the seat revision hashes the
    provider, mode, model, effort and the effective API options) changed
    (``seat_settings_changed``), its budget account (``budget_account_changed``) or its provider
    options (``options``, the route options; ``provider_options_changed``). ``None`` when they
    match; an expectation left ``None`` is not checked. A job without a saved identity matches
    none."""
    meta = _job_meta(job)
    if storage_seat is not None and _seat_revision(meta) != storage_seat.seat_revision:
        return "seat_settings_changed"
    if account is not None and job.account != account:
        return "budget_account_changed"
    if options is not None and _persistable_options(options) != (
        meta.get("provider_options") or {}
    ):
        return "provider_options_changed"
    return None


def _refused_for_billing(engine: Engine, job: LLMBatchJob, guard: SpendGuard) -> str | None:
    """A job whose upload or create the provider refused with a billing error but whose account
    block was not written (the job stayed prepared, its attempt marked): write the stop it noted
    (:func:`_recover_noted_stop`), then release the job as the create path would have when the
    refusal shows that nothing was submitted (:func:`_refused_request`: a refused upload, whose
    create was never sent, or a 4xx other than 408/409); otherwise the outcome is unknown and
    the job stays held for adoption (``None``)."""
    note = _recover_noted_stop(job, guard)
    if not _refused_request(note):
        return None
    _release_job(
        engine,
        job.id,
        guard,
        f"{(note or {}).get('reason') or 'billing stop'}; the provider refused the batch, nothing "
        "was submitted (released by recovery)",
        status="failed",
        clear_submit_attempt=True,
    )
    return "released:billing_stop"


def _recover_noted_stop(job: LLMBatchJob, guard: SpendGuard) -> dict[str, Any] | None:
    """Write the billing stop that the job's upload or create noted beside its request lines but
    could not write (``spend.note_batch_stop``); returns the note. Whatever decides a prepared
    job's fate runs this first: every release of an attempted job (:func:`_release_job`),
    recovery, ``cancel`` in any form and ``adopt``. Account recovery and the dispatch check only
    find the notes of prepared, unsubmitted jobs with open reservations, so once the job is
    released, settled or adopted its stop would be lost. A note that cannot be read keeps the
    job as it is (``ProviderError``)."""
    try:
        note = read_batch_stop_note(job.request_lines_path)
    except BATCH_NOTE_READ_ERRORS as exc:
        raise ProviderError(
            f"batch job {job.id}: its billing stop note cannot be read ({type(exc).__name__})"
        ) from None
    if note is not None:
        guard.recover_batch_stop(job.account, job.request_lines_path, job.created_at or _now())
    return note


def _refused_request(note: Mapping[str, Any] | None) -> bool:
    """Whether a billing stop note records a refusal after which nothing was submitted: of the
    input upload (``stage`` ``upload``: the create was never sent, whatever the status), or of
    the request itself (a 4xx other than 408/409). Otherwise (a create's 5xx, 408 or 409; a note
    from before the stage was recorded keeps this status rule) the batch may have been
    created."""
    if (note or {}).get("stage") == "upload":
        return True
    status = (note or {}).get("status")
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 409)


def _never_billed(job: LLMBatchJob, guard: SpendGuard) -> str | None:
    """Why a prepared, unsubmitted job provably was never billed, after the billing stop its
    attempt noted is written (:func:`_recover_noted_stop`); None when the provider may have
    created its batch. Never billed: a job whose submission was never attempted (nothing is
    sent before the attempt is marked), one whose attempt noted that it was never billed (a
    release that could not be written, :func:`_note_unbilled`), or one the provider refused for
    billing before anything was submitted (:func:`_refused_request`: its upload, or its create
    with a 4xx other than 408/409)."""
    if not _job_meta(job).get("submit_attempted_at"):
        return "never submitted"
    stop = _recover_noted_stop(job, guard)
    if (unbilled := _noted_unbilled(job)) is not None:
        return f"{unbilled}; never billed"
    if _refused_request(stop):
        return (
            f"{(stop or {}).get('reason') or 'billing stop'}; the provider refused the batch, "
            "nothing was submitted"
        )
    return None


# --- polling and ingestion ------------------------------------------------------------------


def poll_batches(
    engine: Engine,
    *,
    job_id: uuid.UUID | None = None,
    seat: str | None = None,
    transport: Any = None,
    guard: SpendGuard | None = None,
    recover: bool = True,
) -> list[PollReport]:
    """Recover prepared jobs, poll submitted jobs and ingest ended ones.

    Polling is light, network-only work. Recovery (:func:`resume_prepared_jobs`) runs first,
    for every prepared job (or just ``job_id``), adoption only: it adopts batches whose create
    reply was lost, but never sends a job (sending needs the seat's current policy, which only
    the runner evaluates). Each recovery outcome is reported as
    ``PollReport(status="recovery:<outcome>")``.

    Safe to run any number of times, concurrently or after a crash: a job another process is
    polling is skipped, and every request is ingested, settled and logged at most once.
    Ingest holds the job's :func:`seat_lock`.

    Q11a quote repairs: ingest records a repair intent for a reply's failing quotes and never
    sends anything (the runner sends repairs, :func:`dispatch_repairs`); a repair job's reply
    stores the documents it repairs. Polling then gives up repairs that can no longer complete
    (:func:`settle_repairs`), storing their documents from the primary reply; a repair job known
    never sent is released with it once the repair has waited :data:`REPAIR_WAIT`.
    """
    guard = guard or SpendGuard(engine)
    reports: list[PollReport] = []
    if recover:
        for line in resume_prepared_jobs(
            engine, job_id=job_id, seat=seat, transport=transport, guard=guard
        ):
            recovered_id, outcome = line.split(":", 1)
            failed = outcome.startswith("error:")
            reports.append(
                PollReport(
                    uuid.UUID(recovered_id),
                    None,
                    "recovery:error" if failed else f"recovery:{outcome}",
                    error=outcome[len("error:") :] if failed else "",
                )
            )
    with Session(engine) as session:
        query = select(LLMBatchJob.id).where(LLMBatchJob.status.in_(("submitted", "ended")))
        if job_id is not None:
            query = select(LLMBatchJob.id).where(LLMBatchJob.id == job_id)
        if seat is not None:
            query = query.where(LLMBatchJob.seat == seat)
        job_ids = list(session.scalars(query.order_by(LLMBatchJob.created_at)))
    for jid in job_ids:
        with _job_lock(engine, jid) as locked:
            if not locked:
                reports.append(PollReport(jid, None, "busy"))
                continue
            try:
                reports.append(_poll_one(engine, jid, transport, guard))
            except Exception as exc:  # one job's failure never stops polling the next ones
                _LOG.warning("polling batch job %s failed: %s", jid, redact(str(exc)))
                reports.append(
                    PollReport(jid, None, "error", error=redact(f"{type(exc).__name__}: {exc}"))
                )
    try:
        for line in settle_repairs(engine, seat=seat, guard=guard):
            _LOG.info("quote repair %s", line)
    except Exception as exc:  # retried by the next poll; never fails this one
        _LOG.warning("settling quote repairs failed: %s", redact(f"{type(exc).__name__}: {exc}"))
    return reports


def _poll_one(engine: Engine, job_id: uuid.UUID, transport: Any, guard: SpendGuard) -> PollReport:
    with Session(engine, expire_on_commit=False) as session:
        job = session.get(LLMBatchJob, job_id)
        assert job is not None
        session.expunge(job)
    report = PollReport(job_id, job.provider_batch_id, job.status)
    if job.status not in ("submitted", "ended") or not job.provider_batch_id:
        return report
    api = provider_for_job(job, transport=transport)
    adapter = adapter_for(api)
    if batch := _saved_terminal_batch(job, adapter):
        _block_batch_error(job, batch, api, guard)
    archived: dict[str, ResultLine] = {}
    deferred: set[uuid.UUID] = set()
    if _job_meta(job).get("log_days"):
        with seat_lock(engine, job.seat or ""):
            archived, deferred = _replay_archived(engine, job, adapter, guard, report)
        if report.status != job.status:
            return report
    expected_ids = None
    if _job_meta(job).get("adoption_unverified"):
        with Session(engine) as session:
            expected_ids = frozenset(
                session.scalars(
                    select(LLMBatchRequest.custom_id).where(LLMBatchRequest.job_id == job.id)
                )
            )
    saved = BatchResultFiles(job, expected_ids)
    try:
        if _verified_batch_id(job) and (batch := _saved_terminal_batch(job, adapter)):
            _replay_downloaded(engine, job, adapter, guard, batch, report, deferred)
            if report.status != job.status:
                return report
        with adapter.pinned() as identity, adapter.client() as client:
            same_credentials = same_identity(job, identity)
            try:
                batch = adapter.retrieve(client, job.provider_batch_id, guard)
            except LLMError as exc:
                if not _results_gone(exc):
                    raise
                _require_submission_identity(job, identity)
                if batch := _saved_terminal_batch(job, adapter):
                    cached = saved.available(adapter, batch)
                    verified = _verified_batch_id(job)
                    if cached or (verified and (archived or _billed_count(batch) is not None)):
                        report.provider_status = batch.status
                        matched = _verified_results(engine, job, api, guard, cached, report)
                        _block_batch_error(job, batch, api, guard)
                        _ingest_terminal_results(
                            engine, job, api, guard, batch, matched | archived, report, deferred
                        )
                        return report
                _close_deleted_batch(engine, job, guard, report, str(exc), api, deferred)
                return report
            if batch.id != job.provider_batch_id:
                raise MalformedProviderReply("the provider returned a different batch id")
            with Session(engine, expire_on_commit=False) as session, session.begin():
                row = session.get(LLMBatchJob, job_id, with_for_update=True)
                assert row is not None
                _set_provider_status(row, batch)
                row.last_polled_at = _now()
                if batch.ended and row.status == "submitted":
                    row.status = "ended"
                    row.ended_at = guard.now()
                report.status = row.status
                job = row
            report.provider_status = batch.status
            if not batch.ended:
                return report
            batch = _with_saved_file_ids(job, batch)
            _block_batch_error(job, batch, api, guard)
            try:
                results = adapter.results(
                    client, batch, guard, allow_missing=same_credentials, saved=saved
                )
            except (httpx.HTTPError, LLMError, ValueError) as exc:
                if not isinstance(exc, LLMError) or not _results_gone(exc):
                    if _verified_batch_id(job):
                        _replay_downloaded(engine, job, adapter, guard, batch, report, deferred)
                    raise
                _require_submission_identity(job, identity)
                if _job_meta(job).get("adoption_unverified"):
                    _reject_adoption(engine, job_id)
                    report.status = "prepared"
                    report.error = "adopted batch's results expired before it could be verified"
                    return report
                if not archived and _billed_count(batch) is None:
                    note = redact(
                        f"results expired: the provider no longer serves this batch's results ({exc})"
                    )
                    with seat_lock(engine, job.seat or ""):
                        _settle_pending_at_estimate(
                            engine,
                            job_id,
                            guard,
                            note,
                            report,
                            deferred,
                            job_status="ingested",
                            api=api,
                        )
                    return report
                results = {}
            results = _verified_results(engine, job, api, guard, results, report)
            _block_batch_error(job, batch, api, guard)
            if not _lines_ok(job):
                _restore_lines(job, adapter, client, batch, guard, identity=identity)
        _ingest_terminal_results(
            engine, job, api, guard, batch, results | archived, report, deferred
        )
    except (httpx.HTTPError, LLMError, OSError, ValueError) as exc:
        _add_poll_error(report, redact(f"{type(exc).__name__}: {exc}"))
    return report


def _with_saved_file_ids(job: LLMBatchJob, batch: ProviderBatch) -> ProviderBatch:
    return replace(
        batch,
        output_file_id=batch.output_file_id or job.output_file_id,
        error_file_id=batch.error_file_id or job.error_file_id,
    )


def _saved_terminal_batch(job: LLMBatchJob, adapter: BatchAdapter) -> ProviderBatch | None:
    raw = (job.provider_status or {}).get("provider")
    if raw:
        batch = adapter._batch(raw)
        if batch.ended and batch.id == job.provider_batch_id:
            return _with_saved_file_ids(job, batch)
    return None


def _ingest_terminal_results(
    engine: Engine,
    job: LLMBatchJob,
    api: APIProvider,
    guard: SpendGuard,
    batch: ProviderBatch,
    results: Mapping[str, ResultLine],
    report: PollReport,
    deferred: set[uuid.UUID],
    *,
    paid_only: bool = False,
) -> None:
    # Keep weekly document accounting and paid selection consistent with ingest.
    with seat_lock(engine, job.seat or ""):
        _ingest_job(
            engine,
            job.id,
            api,
            guard,
            batch,
            reconcile_results(batch, results),
            report,
            deferred,
            paid_only=paid_only,
        )


def _replay_downloaded(
    engine: Engine,
    job: LLMBatchJob,
    adapter: BatchAdapter,
    guard: SpendGuard,
    batch: ProviderBatch,
    report: PollReport,
    deferred: set[uuid.UUID],
) -> None:
    cached = BatchResultFiles(job).available(adapter, batch)
    if cached:
        api = adapter.provider
        matched = _verified_results(engine, job, api, guard, cached, report)
        if any(result.kind == "succeeded" for result in matched.values()):
            report.provider_status = batch.status
            _ingest_terminal_results(
                engine, job, api, guard, batch, matched, report, deferred, paid_only=True
            )


def _add_poll_error(report: PollReport, detail: str) -> None:
    report.error = ", ".join(filter(None, (report.error, detail)))


def _pending_requests(session: Session, job_id: uuid.UUID) -> list[LLMBatchRequest]:
    return list(
        session.scalars(
            select(LLMBatchRequest)
            .where(LLMBatchRequest.job_id == job_id, LLMBatchRequest.status == "pending")
            .order_by(LLMBatchRequest.custom_id)
        )
    )


def _replay_archived(
    engine: Engine, job: LLMBatchJob, adapter: BatchAdapter, guard: SpendGuard, report: PollReport
) -> tuple[dict[str, ResultLine], set[uuid.UUID]]:
    """Replay paid results first. Return verified results and requests to defer this poll."""
    meta = _job_meta(job)
    days = meta.get("log_days") or {}
    if not days or _verified_batch_id(job) is None:
        return {}, set()
    with Session(engine, expire_on_commit=False) as session:
        requests = list(
            session.scalars(
                select(LLMBatchRequest)
                .where(LLMBatchRequest.job_id == job.id)
                .order_by(LLMBatchRequest.custom_id)
            )
        )
        pending = [req for req in requests if req.status == "pending"]
        already_ingested = not pending and any(req.status == "ingested" for req in requests)
        reservations = _reserve_ids(session, job.id)
        indexed = dict(
            session.execute(
                select(LLMCall.id, LLMCall.body_path).where(
                    LLMCall.id.in_([r.call_id for r in pending])
                )
            ).all()
        )
        session.expunge_all()
    deferred: set[uuid.UUID] = set()
    archived = {
        req.custom_id: ResultLine(req.custom_id, "succeeded", None, None, None, {})
        for req in requests
        if req.status == "ingested"
    }
    by_day: dict[str, dict[str, dict[str, Any]] | None] = {}
    wanted = {str(req.call_id) for req in requests}
    for req in requests:
        if req.custom_id in archived:
            continue  # the terminal DB state itself proves this request matched a paid result
        if not req.call_id or not (day := days.get(req.custom_id)):
            continue
        try:
            when = datetime.fromisoformat(day)
            path = rawlog.log_relpath(when)
            if req.call_id in indexed and indexed[req.call_id] != path:
                raise BatchArchiveRetry("archive index and recorded day disagree")
            if path not in by_day:
                try:
                    by_day[path] = {
                        rec["call_id"]: rec
                        for rec in rawlog.read_day(when)
                        if isinstance(rec.get("call_id"), str) and rec["call_id"] in wanted
                    }
                except (OSError, LLMError, zstandard.ZstdError):
                    by_day[path] = None
            records = by_day[path]
            if records is None:
                raise BatchArchiveRetry("archive day could not be read")
            record = records.get(str(req.call_id))
            if record is None or not (evidence := _archived_result(job, req, adapter, record)):
                continue
            result, line = evidence
            archived[req.custom_id] = result
            if req.status != "pending":
                continue  # e.g. an already closed paid success with a malformed response body
            if req.call_id not in indexed:
                rawlog.record(record, engine=engine, when=when, append_body=False)
            if not _ingest_one(
                engine,
                job,
                req,
                result,
                line,
                req.reservation_id or reservations.get(req.id),
                adapter.provider,
                guard,
                report,
            ):
                deferred.add(req.id)
        except (BatchArchiveRetry, SQLAlchemyError, OSError, ValueError) as exc:
            detail = str(exc) if isinstance(exc, BatchArchiveRetry) else type(exc).__name__
            if req.status == "pending":
                _add_poll_error(report, f"{req.custom_id}: retrying archive after {detail}")
                deferred.add(req.id)

    if archived or already_ingested:
        batch = adapter._batch(job.provider_status["provider"])
        if batch.ended:
            report.provider_status = batch.status
            _finish_ingest(engine, job.id, batch, report)
    return archived, deferred


def _archived_result(
    job: LLMBatchJob, req: LLMBatchRequest, adapter: BatchAdapter, record: Mapping[str, Any]
) -> tuple[ResultLine, Mapping[str, Any]] | None:
    """Tie the archived provider envelope and request line to the submitted contract."""
    meta = _job_meta(job)
    req_meta = (meta.get("requests") or {}).get(req.custom_id) or {}
    refs = req_meta.get("documents") or []
    expected = {
        "schema": rawlog.SCHEMA,
        "call_id": str(req.call_id),
        "request_id": str(req.id),
        "delivery": "batch",
        "batch_job_id": str(job.id),
        "provider_batch_id": job.provider_batch_id,
        "provider": job.provider,
        "model": job.model,
        "custom_id": req.custom_id,
        "prompt_sha": req_meta.get("prompt_sha"),
        "schema_version": req_meta.get("schema_version"),
        "documents": refs,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        return None
    ids = [str(doc_id) for doc_id in req.document_ids]
    if [ref.get("id") for ref in refs] != ids or not meta.get("item_schema"):
        return None
    schema = batch_schema(meta["item_schema"], ids)
    if schema_version_of(schema) != req_meta.get("schema_version"):
        return None
    request, response = record.get("request"), record.get("response")
    if not isinstance(request, Mapping) or not isinstance(response, Mapping):
        return None
    archived_line, raw = request.get("line"), response.get("result")
    digest = req_meta.get("line_sha256")
    if (
        not digest
        or request.get("line_sha256") != digest
        or (isinstance(archived_line, Mapping) and archived_line.get("custom_id") != req.custom_id)
        or not isinstance(raw, Mapping)
        or raw.get("custom_id") != req.custom_id
        or response.get("kind") != "succeeded"
    ):
        return None
    result = adapter._result(req.custom_id, raw)
    return (result, _exact_line(job, req.custom_id, digest)) if result.kind == "succeeded" else None


def _exact_line(job: LLMBatchJob, custom_id: str, digest: str) -> Mapping[str, Any]:
    """The exact request line ``custom_id`` sent (hash ``digest``) from the job's request-lines
    file, or ``{}`` when that file is unavailable (only a usage fallback needs it)."""
    try:
        _, lines = _read_lines(job)
    except ProviderError:
        return {}
    for line in lines:
        if line.get("custom_id") == custom_id and sha256_hex(canonical_json(line)) == digest:
            return line
    return {}


def _verified_results(
    engine: Engine,
    job: LLMBatchJob,
    api: APIProvider,
    guard: SpendGuard,
    results: Mapping[str, ResultLine],
    report: PollReport,
) -> dict[str, ResultLine]:
    """Match result rows to DB requests and persist any billing block before closing spend."""
    with Session(engine) as session:
        expected = dict(
            session.execute(
                select(LLMBatchRequest.custom_id, LLMBatchRequest).where(
                    LLMBatchRequest.job_id == job.id
                )
            ).all()
        )
    if _job_meta(job).get("adoption_unverified"):
        if results.keys() != expected.keys():
            _reject_adoption(engine, job.id)
            report.status = "prepared"
            raise ProviderError(
                f"batch job {job.id}: the adopted provider batch's request custom_ids do not "
                "match the job; the job is back to prepared"
            )
        # Ingest reloads the job. Commit verification before using provider timing or billing
        # errors so a crash can only leave either a tentative adoption or proven evidence.
        with Session(engine) as session, session.begin():
            row = session.get(LLMBatchJob, job.id, with_for_update=True)
            assert row is not None
            _set_meta(row, adoption_unverified=False)
        _set_meta(job, adoption_unverified=False)
    matched = {cid: result for cid, result in results.items() if cid in expected}
    observed = guard.now()
    current = None
    for cid, result in matched.items():
        req = expected[cid]
        if req.status == "pending" and result.kind == "errored":
            error = json.dumps(result.error, default=str)
            payload = result.error if isinstance(result.error, Mapping) else {}
            if api.is_billing_error(result.status_code or 0, payload, _text_of(error)):
                # OpenAI HTTP error rows can carry a response body. Only a completion
                # timestamp inside the verified batch window overrides first observation.
                response = result.raw.get("response")
                body = response.get("body") if isinstance(response, Mapping) else None
                period_at = result.observed_at or observed
                if isinstance(body, Mapping) and "completed_at" in body:
                    if current is None:
                        with Session(engine) as session:
                            current = session.get(LLMBatchJob, job.id)
                            assert current is not None
                    billed_at, window_start = _billing_window(current, period_at, body)
                    if window_start is None:
                        period_at = billed_at
                detail = redact(error)[:2000]
                guard.block(
                    job.account,
                    f"{api.name}: batch request billing error: {detail}",
                    batch_request_id=req.id,
                    at=period_at,
                )
    return matched


def _text_of(text: str) -> Callable[[], str]:
    """``APIProvider.is_billing_error``'s lazy body text, for an error MI already holds."""
    return lambda: text


def _block_batch_error(
    job: LLMBatchJob, batch: ProviderBatch, api: APIProvider, guard: SpendGuard
) -> None:
    if _verified_batch_id(job) != batch.id:
        return
    errors = batch.raw.get("errors")
    rows = errors.get("data") if isinstance(errors, Mapping) else None
    if not isinstance(rows, list):
        return
    billing = [
        json.dumps(row, default=str)
        for row in rows
        if _well_formed_error(row)
        and api.is_billing_error(0, row, _text_of(json.dumps(row, default=str)))
    ]
    if billing:
        guard.block(
            job.account,
            f"{api.name}: batch billing error: {redact(billing[0])[:1800]}",
            provider_batch_id=batch.id,
            at=job.ended_at or guard.now(),
        )


def _ingest_job(
    engine: Engine,
    job_id: uuid.UUID,
    api: APIProvider,
    guard: SpendGuard,
    batch: ProviderBatch,
    results: Mapping[str, ResultLine],
    report: PollReport,
    deferred: set[uuid.UUID],
    *,
    paid_only: bool = False,
) -> None:
    with Session(engine, expire_on_commit=False) as session:
        job = session.get(LLMBatchJob, job_id)
        assert job is not None
        pending = _pending_requests(session, job_id)
        reservations = _reserve_ids(session, job_id)
        session.expunge_all()
    try:
        _content, lines = _read_lines(job)
    except ProviderError as exc:  # lost or corrupt, and not recoverable from the provider
        if not paid_only:
            _close_without_lines(
                engine, job, api, guard, batch, results, report, str(exc), deferred
            )
        return
    line_by_id = {str(line.get("custom_id")): line for line in lines}
    for req in pending:
        if req.id in deferred:
            continue
        result = results.get(req.custom_id)
        if paid_only and (result is None or result.kind != "succeeded"):
            continue
        if result is None:
            kind = missing_result_kind(batch, results)
            result = ResultLine(req.custom_id, kind, None, {"message": "no result line"}, None, {})
        if not _ingest_one(
            engine,
            job,
            req,
            result,
            line_by_id.get(req.custom_id, {}),
            req.reservation_id or reservations.get(req.id),
            api,
            guard,
            report,
        ):
            deferred.add(req.id)
    _finish_ingest(engine, job_id, batch, report)


def _ingest_one(
    engine: Engine,
    job: LLMBatchJob,
    req: LLMBatchRequest,
    result: ResultLine,
    line: Mapping[str, Any],
    reservation: uuid.UUID | None,
    api: APIProvider,
    guard: SpendGuard,
    report: PollReport,
) -> bool:
    try:
        try:
            outcome, usd = _ingest_request(engine, job, req, result, line, reservation, api, guard)
        except (SQLAlchemyError, BatchArchiveRetry):
            raise
        except Exception as exc:  # one malformed result never strands the rest of the job
            if result.kind == "succeeded":
                # A verified paid reply is still replayable after an unexpected local failure.
                raise BatchArchiveRetry(
                    f"paid result ingest failed ({type(exc).__name__})"
                ) from None
            outcome, usd = _close_request_failed(
                engine,
                job,
                req,
                reservation,
                guard,
                api,
                redact(f"ingest failed ({type(exc).__name__}: {exc})"),
                line=line,
            )
    except (SQLAlchemyError, BatchArchiveRetry) as exc:
        _retry_storage(report, req, exc)
        return False
    report.usd += usd
    setattr(report, outcome, getattr(report, outcome) + 1)
    return True


def _retry_storage(
    report: PollReport, req: LLMBatchRequest, exc: SQLAlchemyError | BatchArchiveRetry
) -> None:
    detail = str(exc) if isinstance(exc, BatchArchiveRetry) else type(exc).__name__
    _add_poll_error(report, f"{req.custom_id}: retrying storage after {detail}")


def _finish_ingest(
    engine: Engine, job_id: uuid.UUID, batch: ProviderBatch, report: PollReport
) -> None:
    with Session(engine) as session, session.begin():
        row = session.get(LLMBatchJob, job_id, with_for_update=True)
        assert row is not None
        statuses = list(
            session.scalars(select(LLMBatchRequest.status).where(LLMBatchRequest.job_id == job_id))
        )
        if "pending" in statuses:
            report.status = row.status
            return
        if batch.outcome == "failed":
            row.status = "failed"
        elif statuses and all(s == "expired" for s in statuses):
            row.status = "expired"
        elif statuses and all(s in ("canceled", "expired") for s in statuses):
            row.status = "cancelled"
        else:
            row.status = "ingested"
        row.ingested_at = _now()
        report.status = row.status


def _settle_pending_at_estimate(
    engine: Engine,
    job_id: uuid.UUID,
    guard: SpendGuard,
    note: str,
    report: PollReport,
    deferred: set[uuid.UUID],
    *,
    job_status: str,
    api: APIProvider,
) -> None:
    """Close pending requests for which neither the archive nor provider can supply results."""
    with Session(engine, expire_on_commit=False) as session:
        job = session.get(LLMBatchJob, job_id)
        assert job is not None
        pending = _pending_requests(session, job_id)
        reservations = _reserve_ids(session, job_id)
        session.expunge_all()
    try:
        _, lines = _read_lines(job)
    except ProviderError:
        lines = []
    line_by_id = {line.get("custom_id"): line for line in lines}
    for req in pending:
        if req.id in deferred:
            continue
        try:
            _, usd = _close_request_failed(
                engine,
                job,
                req,
                req.reservation_id or reservations.get(req.id),
                guard,
                api,
                note,
                line=line_by_id.get(req.custom_id),
            )
        except (SQLAlchemyError, BatchArchiveRetry) as exc:
            _retry_storage(report, req, exc)
            deferred.add(req.id)
            continue
        report.errored += 1
        report.usd += usd
    if deferred:
        return
    with Session(engine) as session, session.begin():
        row_job = session.get(LLMBatchJob, job_id, with_for_update=True)
        assert row_job is not None
        row_job.status = job_status
        row_job.ingested_at = _now()
        row_job.error = note[:4000]
        _set_meta(
            row_job,
            settled_at_estimate=True,
            submission_unknown=False,
            operator_estimate=job_status == "failed",
        )
    report.status = job_status


def _lines_ok(job: LLMBatchJob) -> bool:
    try:
        _read_lines(job)
    except ProviderError:
        return False
    return True


def _restore_lines(
    job: LLMBatchJob,
    adapter: BatchAdapter,
    client: httpx.Client,
    batch: ProviderBatch,
    guard: SpendGuard,
    *,
    identity: str,
) -> bool:
    """Re-download the request lines (OpenAI keeps the uploaded input file) and restore the
    local copy when its sha256 matches the one recorded at submission."""
    try:
        content = adapter.input_content(
            client, batch, job, guard, allow_missing=same_identity(job, identity)
        )
    except LLMError as exc:
        if _results_gone(exc):
            _require_submission_identity(job, identity)
        raise
    if content is None or sha256_hex(content) != job.request_lines_sha256:
        return False
    write_private(data_root(), job.request_lines_path, content)
    return True


def _close_without_lines(
    engine: Engine,
    job: LLMBatchJob,
    api: APIProvider,
    guard: SpendGuard,
    batch: ProviderBatch,
    results: Mapping[str, ResultLine],
    report: PollReport,
    detail: str,
    deferred: set[uuid.UUID],
) -> None:
    """A terminal job whose exact request lines are lost or corrupt (and could not be restored
    from the provider): its results cannot be tied to what was sent, so nothing is ingested.
    Each pending request is closed durably as ``errored``: settled from the provider's usage
    when the result carries billable usage, charged its reservation when it succeeded without
    it, released when the provider reports it unbilled (an errored, expired or canceled result
    line, or a missing one the batch's own counts prove unbilled: :func:`missing_result_kind`);
    a missing result of a completed batch is charged its reservation.
    The job is closed (``ingested``) with the note."""
    note = redact(f"request lines lost: results not ingested ({detail})")
    with Session(engine, expire_on_commit=False) as session:
        pending = _pending_requests(session, job.id)
        reservations = _reserve_ids(session, job.id)
        session.expunge_all()
    rates, rates_version = _rates(_job_meta(job))
    for req in pending:
        if req.id in deferred:
            continue
        try:
            reservation = req.reservation_id or reservations.get(req.id)
            result = results.get(req.custom_id)
            usd = Decimal(0)
            kind = result.kind if result is not None else missing_result_kind(batch, results)
            if result is not None and kind == "succeeded":
                usd = _close_paid_without_lines(
                    engine, job, req, result, reservation, api, guard, note
                )
            else:
                if reservation is not None:
                    if kind == "lost":
                        billed_at, since = _billing_window(job, guard.now())
                        usd = guard.settle(
                            reservation,
                            _reserved_usage(engine, reservation) or TokenUsage(),
                            call_id=req.call_id,
                            price=rates,
                            price_version=rates_version,
                            at_reserved=True,
                            billed_at=billed_at,
                            provider_batch_id=_verified_batch_id(job),
                            possibly_billed_since=since or billed_at,
                        )
                    else:
                        guard.release(
                            reservation, "request lines lost; provider reports it unbilled"
                        )
                _log_closed_request(engine, api, job, req, note, usd, guard, rates_version, result)
            with Session(engine) as session, session.begin():
                row = session.get(LLMBatchRequest, req.id, with_for_update=True)
                assert row is not None
                if row.status != "pending":
                    continue
                row.status, row.usd, row.error, row.ingested_at = (
                    "errored",
                    usd,
                    note[:4000],
                    _now(),
                )
        except (SQLAlchemyError, BatchArchiveRetry) as exc:
            _retry_storage(report, req, exc)
            deferred.add(req.id)
            continue
        report.errored += 1
        report.usd += usd
    if deferred:
        return
    with Session(engine) as session, session.begin():
        row_job = session.get(LLMBatchJob, job.id, with_for_update=True)
        assert row_job is not None
        row_job.status = "ingested"
        row_job.ingested_at = _now()
        row_job.error = note[:4000]
        _set_meta(row_job, lines_lost=True)
    report.status = "ingested"


def _close_paid_without_lines(
    engine: Engine,
    job: LLMBatchJob,
    req: LLMBatchRequest,
    result: ResultLine,
    reservation: uuid.UUID | None,
    api: APIProvider,
    guard: SpendGuard,
    note: str,
) -> Decimal:
    """Publish the verified paid envelope before closing a request with no exact input."""
    body = result.body if isinstance(result.body, Mapping) else {}
    parsed = None
    billed = billing_usage(api.usage_kind, body.get("usage"))
    if billed is not None:
        with contextlib.suppress(AttributeError, KeyError, IndexError, TypeError, ValueError):
            parsed = _redacted_reply(api.parse_reply(body))
    at_reserved = parsed is None or billed is None
    usage = (
        billed
        if billed is not None and not at_reserved
        else _reserved_usage(engine, reservation) or TokenUsage()
    )
    meta = _job_meta(job)
    rates, version = _rates(meta)
    usd = (
        guard.settlement_amount(reservation, usage, price=rates, at_reserved=at_reserved)
        if reservation is not None
        else Decimal(0)
    )
    _log_request(
        engine,
        api,
        job,
        req,
        result,
        {},
        parsed,
        "ERROR",
        [],
        note,
        usd,
        version or guard.prices.version,
        meta,
        usage=usage,
        usage_source="reserved_estimate" if at_reserved else "provider",
    )
    if reservation is None:
        return usd
    billed_at, since = _billing_window(job, guard.now(), body)
    return guard.settle(
        reservation,
        usage,
        call_id=req.call_id,
        provider_request_id=_provider_request_id(result, parsed),
        price=rates,
        price_version=version,
        at_reserved=at_reserved,
        billed_at=billed_at,
        provider_batch_id=_verified_batch_id(job),
        possibly_billed_since=since or billed_at,
    )


def _reject_adoption(engine: Engine, job_id: uuid.UUID) -> None:
    with Session(engine) as session, session.begin():
        row = session.get(LLMBatchJob, job_id, with_for_update=True)
        assert row is not None
        row.status = "prepared"
        row.provider_batch_id = None
        row.output_file_id = None
        row.error_file_id = None
        row.submitted_at = None
        row.ended_at = None
        row.error = "the adopted provider batch did not match this job's requests"
        status = dict(row.provider_status or {})
        status.pop("provider", None)
        row.provider_status = status
        _set_meta(row, adoption_unverified=False, submission_unknown=True, adoption_rejected=True)


def _billed_count(batch: ProviderBatch) -> int | None:
    """Requests the provider reports as processed (billed): OpenAI ``request_counts.completed``,
    Anthropic ``request_counts.succeeded``; ``None`` when it does not say."""
    counts = batch.raw.get("request_counts")
    if not isinstance(counts, Mapping):
        return None
    value = counts.get("completed" if "completed" in counts else "succeeded")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def reconcile_results(
    batch: ProviderBatch, results: Mapping[str, ResultLine]
) -> dict[str, ResultLine]:
    """Check result rows against the provider's counts: when it reports more processed
    (billed) requests than there are usable succeeded rows, the rows claiming errors, expiry
    or cancellation cannot all be unbilled and none of them can be told apart, so every
    non-succeeded row is treated as ``lost`` (charged at its reservation)."""
    billed = _billed_count(batch)
    usable = sum(1 for r in results.values() if r.kind == "succeeded")
    if billed is None or billed <= usable:
        return dict(results)
    return {
        cid: (r if r.kind == "succeeded" else replace(r, kind="lost")) for cid, r in results.items()
    }


def missing_result_kind(batch: ProviderBatch, results: Mapping[str, ResultLine]) -> str:
    """How to close a request that has no result row in a terminal batch.

    Unbilled (released) only when the provider's own count of processed (billed) requests
    is covered by the usable succeeded rows we have: then every billed request is accounted
    for and the missing one was not processed (expired, cancelled, failed or errored).
    Otherwise (a billed count above the usable rows, or no count at all) it may have been
    billed and is charged its reservation (``lost``). This holds for every outcome, so a
    result file that is gone while the other is readable only affects the requests it held.
    """
    billed = _billed_count(batch)
    usable = sum(1 for r in results.values() if r.kind == "succeeded")
    if billed is not None and billed <= usable:
        return {"expired": "expired", "cancelled": "canceled"}.get(batch.outcome, "errored")
    return "lost"


def _close_deleted_batch(
    engine: Engine,
    job: LLMBatchJob,
    guard: SpendGuard,
    report: PollReport,
    detail: str,
    api: APIProvider,
    deferred: set[uuid.UUID],
) -> None:
    """The provider no longer knows the job's batch (404/410 on retrieval: deleted). What ran
    and was billed is unknowable, so every pending request is charged its reservation and the
    job is closed with a note, like expired results. An adoption not yet verified is not this
    job's provably: it is un-adopted with everything held instead."""
    if _job_meta(job).get("adoption_unverified"):
        _reject_adoption(engine, job.id)
        report.status = "prepared"
        report.error = "adopted batch was deleted before it could be verified"
        return
    note = redact(f"provider batch deleted: its results can never be retrieved ({detail})")
    with seat_lock(engine, job.seat or ""):
        _settle_pending_at_estimate(
            engine, job.id, guard, note, report, deferred, job_status="ingested", api=api
        )


def _check_estimate_settlement(
    engine: Engine, job: LLMBatchJob, adapter: BatchAdapter, guard: SpendGuard
) -> ProviderBatch | None:
    """Require liveness evidence independent of the availability of saved request lines.

    Returns the terminal batch when the provider still serves its results but the exact
    request lines are lost (and cannot be restored, e.g. Anthropic keeps no input file): the
    results were downloaded into the job's result checkpoint, and the caller closes the job
    from them (verified usage settled, no estimate). Raises when the job is still running, or
    when its results and request lines are both available (it is ingested by polling). Returns
    None when nothing is retrievable (the estimate applies)."""
    if not job.provider_batch_id:
        latest_create = _latest_unidentified_creation(job)
        if latest_create is not None and _now() < (open_until := latest_create + BATCH_RUNTIME):
            raise ValueError(
                f"batch job {job.id} may still run until {open_until:%Y-%m-%d %H:%M} UTC; "
                "adopt it if found, or wait"
            )
        return None
    if _job_meta(job).get("adoption_unverified"):
        raise ValueError(f"batch job {job.id}: adopted batch is not verified yet; poll it")
    with adapter.pinned() as identity, adapter.client() as client:
        try:
            batch = adapter.retrieve(client, job.provider_batch_id, guard)
        except LLMError as exc:
            if not _results_gone(exc):
                raise
            _require_submission_identity(job, identity)
            return None
        if batch.id != job.provider_batch_id:
            raise MalformedProviderReply("the provider returned a different batch id")
        if not batch.ended:
            raise ValueError(
                f"batch job {job.id} is still running at the provider; cancel it, or wait and poll"
            )
        # Persist verified terminal state before downloads and account blocks.
        with Session(engine, expire_on_commit=False) as session, session.begin():
            row = session.get(LLMBatchJob, job.id, with_for_update=True)
            assert row is not None
            _set_provider_status(row, batch)
            row.ended_at = row.ended_at or guard.now()
            row.status = "ended"
            job = row
        _block_batch_error(job, batch, adapter.provider, guard)
        same_credentials = same_identity(job, identity)
        lines_ok = _lines_ok(job) or _restore_lines(
            job, adapter, client, batch, guard, identity=identity
        )
        # The results are fetched whether or not the request lines survived: paid results the
        # provider still serves are never charged at the estimate (#258).
        try:
            results = adapter.results(
                client,
                batch,
                guard,
                allow_missing=same_credentials,
                saved=BatchResultFiles(job),
            )
        except LLMError as exc:
            if not _results_gone(exc):
                raise
            _require_submission_identity(job, identity)
            return None
        _verified_results(
            engine,
            job,
            adapter.provider,
            guard,
            results,
            PollReport(job.id, batch.id, job.status),
        )
        if lines_ok:
            raise ValueError(
                f"batch job {job.id} is identified ({job.provider_batch_id}) and its "
                "results are retrievable; poll it"
            )
        return _with_saved_file_ids(job, batch)


def _log_closed_request(
    engine: Engine,
    api: APIProvider,
    job: LLMBatchJob,
    req: LLMBatchRequest,
    note: str,
    usd: Decimal,
    guard: SpendGuard,
    price_version: str | None,
    result: ResultLine | None = None,
    *,
    line: Mapping[str, Any] | None = None,
) -> None:
    """The ``llm_calls`` audit record (status ``ERROR``) of a request a terminal path closed
    without ingesting it; published once, like every batch call record."""
    _log_request(
        engine,
        api,
        job,
        req,
        result or ResultLine(req.custom_id, "lost", None, {"message": note}, None, {}),
        line or {},
        None,
        "ERROR",
        [],
        note,
        usd,
        price_version or guard.prices.version,
        _job_meta(job),
        usage=_reserved_usage(engine, req.reservation_id) if usd else None,
        usage_source="reserved_estimate" if usd else None,
    )


def _close_request_failed(
    engine: Engine,
    job: LLMBatchJob,
    req: LLMBatchRequest,
    reservation: uuid.UUID | None,
    guard: SpendGuard,
    api: APIProvider,
    note: str,
    *,
    line: Mapping[str, Any] | None = None,
) -> tuple[str, Decimal]:
    """Close one request whose ingest raised: it is charged its reservation (``at_reserved``;
    a settlement already made from its usage stands), marked ``errored`` with the note, and
    audited when possible."""
    note = nul_free(note)[:4000]
    rates, rates_version = _rates(_job_meta(job))
    usd = Decimal(0)
    if reservation is not None:
        billed_at, since = _billing_window(job, guard.now())
        usd = guard.settle(
            reservation,
            _reserved_usage(engine, reservation) or TokenUsage(),
            call_id=req.call_id,
            price=rates,
            price_version=rates_version,
            at_reserved=True,
            billed_at=billed_at,
            provider_batch_id=_verified_batch_id(job),
            possibly_billed_since=since or billed_at,
        )
    _log_closed_request(engine, api, job, req, note, usd, guard, rates_version, line=line)
    with Session(engine) as session, session.begin():
        row = session.get(LLMBatchRequest, req.id, with_for_update=True)
        assert row is not None
        if row.status == "pending":
            row.status, row.usd, row.error, row.ingested_at = "errored", usd, note, _now()
    return "errored", usd


def _request_body(line: Mapping[str, Any]) -> Mapping[str, Any]:
    body = line.get("body") if "body" in line else line.get("params")
    return body if isinstance(body, Mapping) else {}


def _provider_request_id(result: ResultLine, parsed: ParsedReply | None) -> str | None:
    response = result.raw.get("response")
    request_id = response.get("request_id") if isinstance(response, Mapping) else None
    if isinstance(request_id, str) and request_id:
        return nul_free(redact(request_id))
    return parsed.provider_request_id if parsed else None


def _ingest_request(
    engine: Engine,
    job: LLMBatchJob,
    req: LLMBatchRequest,
    result: ResultLine,
    line: Mapping[str, Any],
    reservation_id: uuid.UUID | None,
    api: APIProvider,
    guard: SpendGuard,
) -> tuple[str, Decimal]:
    """Publish, settle/release and store one request. Returns (report bucket, usd).

    Everything is judged by what applied at submission: the persisted rates settle the cost,
    the persisted item schema validates the reply, and the job's template sha / schema
    version are the stored cells' identity (a later prompt or price edit changes neither).

    Q11a: validation errors inside one document's result that the job's contract validates
    itself (its persisted ``tolerated_errors``, schema v2) do not reject the request: as on the
    sync path, the reply is accepted (logged ``OK`` with its ``validation_errors``) and the
    store drops that entity or discards that document with its raw output. A rejected reply
    keeps its per-document items as the failed attempts' raw output. The job's per-document
    ``document_data`` (the selection snapshot) is stored with every attempt.

    Q11a quote repair: a document of an accepted schema v2 reply with a quote that neither
    matches nor re-anchors is not stored yet. Its item waits in a repair intent on the job
    (:func:`_record_repair`, in this transaction) for one same-seat repair request the runner
    sends later; the reply's other documents are stored now, each run recording the whole
    request's membership. A repair job's reply (any outcome) stores the documents its primary
    request holds (:func:`_finish_repair`), never anything under the repair job itself."""
    from mi.annotation.prompts import ANNOTATION_PROMPT_V1
    from mi.annotation.store import store_batch_annotations
    from mi.extraction.contracts import ANNOTATION_SCHEMA

    meta = _job_meta(job)
    req_meta = (meta.get("requests") or {}).get(req.custom_id) or {}
    doc_refs = list(req_meta.get("documents") or [])
    ids = [str(d) for d in req.document_ids]
    schema = batch_schema(meta.get("item_schema") or ANNOTATION_SCHEMA, ids)
    tolerated_pattern = meta.get("tolerated_errors")  # None for jobs submitted before Q11a
    rates, rates_version = _rates(meta)
    price_version = rates_version or guard.prices.version
    usd = Decimal(0)
    parsed: ParsedReply | None = None
    errors: list[str] = []
    tolerated: list[str] = []  # validation errors the contract handles per document
    split_failed = False  # a reply that does not split by document id (e.g. a duplicated id)
    items: dict[str, Any] = {}
    error: str | None = None
    data: Any = None
    provenance: Provenance | None = None
    settled_usage: TokenUsage | None = None
    usage_source: str | None = None

    if result.kind == "succeeded":
        try:
            # Provider-echoed text (a loaded key in summary_en, in an enum value, in an id)
            # must never reach storage, settlement, errors or logs: sanitize at the boundary.
            if not isinstance(result.body, Mapping):
                raise TypeError("result body is not a JSON object")
            parsed = _redacted_reply(api.parse_reply(result.body))
        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
            # A malformed 200 body (e.g. {"output": [null]}): billed, unusable. Settled at the
            # reservation below and stored as failed attempts; never crashes the poll.
            error = redact(f"unexpected result body: {type(exc).__name__}: {exc}")
        body = result.body if isinstance(result.body, Mapping) else {}
        billed = billing_usage(api.usage_kind, body.get("usage"))
        if parsed is not None and billed is not None:
            usage, usage_source = billed, "provider"
        else:  # billed, but the usage is unknown: settle at what was reserved, never at $0
            usage = _reserved_usage(engine, reservation_id) or api.estimate(_request_body(line))
            usage_source = "reserved_estimate"
        settled_usage = usage
        if reservation_id is not None:
            usd = guard.settlement_amount(
                reservation_id,
                usage,
                price=rates,
                at_reserved=usage_source == "reserved_estimate",
            )
        if parsed is not None:
            if parsed.stop_reason == "refusal":
                error = "the model refused the request"
            else:
                data, errors = parse_and_validate(parsed.text, schema)
                data, errors = nul_free(redact(data)), [nul_free(redact(e)) for e in errors]
                if (
                    errors
                    and tolerated_pattern
                    and all(re.match(tolerated_pattern, e) for e in errors)
                ):
                    tolerated, errors = errors, []
        if parsed is not None and error is None and not errors:
            provenance = _provenance(
                job, req, req_meta, schema, parsed, settled_usage, usd, price_version
            )
            try:
                items = dict(split_batch(LLMResult(data, parsed.text, provenance), ids))
            except BatchSplitError as exc:
                errors, tolerated, split_failed = [str(exc), *tolerated], [], True
        status = (
            "OK"
            if (parsed is not None and error is None and not errors)
            else ("INVALID" if errors else "ERROR")
        )
        bucket = "succeeded" if status == "OK" else ("invalid" if parsed is not None else "errored")
    elif result.kind == "lost":
        if reservation_id is not None:
            billed_at, since = _billing_window(job, guard.now())
            usd = guard.settle(
                reservation_id,
                _reserved_usage(engine, reservation_id) or TokenUsage(),
                call_id=req.call_id,
                price=rates,
                price_version=rates_version,
                at_reserved=True,
                billed_at=billed_at,
                provider_batch_id=_verified_batch_id(job),
                possibly_billed_since=since or billed_at,
            )
        error = (
            "result missing from the batch, malformed, or not provably unbilled: charged at "
            "its reservation"
        )
        status, bucket = "ERROR", "errored"
    else:
        if reservation_id is not None:  # errored / expired / canceled requests are not billed
            guard.release(reservation_id, f"batch request {result.kind}")
        error = redact(json.dumps(result.error, default=str))[:2000] if result.error else None
        status = {"expired": "EXPIRED", "canceled": "CANCELED"}.get(result.kind, "ERROR")
        bucket = {"expired": "expired", "canceled": "canceled"}.get(result.kind, "errored")

    _log_request(
        engine,
        api,
        job,
        req,
        result,
        line,
        parsed,
        status,
        errors,
        error,
        usd,
        price_version,
        meta,
        usage=settled_usage,
        usage_source=usage_source,
        tolerated=tolerated,
    )
    if result.kind == "succeeded" and reservation_id is not None:
        assert settled_usage is not None
        reply_body = result.body if isinstance(result.body, Mapping) else None
        billed_at, since = _billing_window(job, guard.now(), reply_body)
        usd = guard.settle(
            reservation_id,
            settled_usage,
            provider_request_id=_provider_request_id(result, parsed),
            call_id=req.call_id,
            price=rates,
            price_version=rates_version,
            at_reserved=usage_source == "reserved_estimate",
            billed_at=billed_at,
            provider_batch_id=_verified_batch_id(job),
            possibly_billed_since=since or billed_at,
        )

    storage = _storage_seat(meta["storage_seat"])
    with Session(engine) as session, session.begin():
        row = session.get(LLMBatchRequest, req.id, with_for_update=True)
        assert row is not None
        if row.status != "pending":  # another poll (or a run before a crash) finished it
            return bucket, Decimal(0)
        stored = {
            d.id: d
            for d in session.scalars(
                select(StoredDocument).where(StoredDocument.id.in_(req.document_ids))
            )
        }
        docs = [stored[d] for d in req.document_ids if d in stored]
        # A document revised (or marked premium) since submission is never stored from the
        # reply to its old input: it gets a failed attempt with the reason instead.
        stale = {
            ref["id"]: why
            for ref in doc_refs
            if ref["id"] in {str(d.id) for d in docs}
            and (why := _drift(ref, stored[uuid.UUID(ref["id"])])) is not None
        }
        if _is_repair(meta):
            # A quote repair's reply, whatever its outcome, completes the documents its primary
            # request holds; nothing is stored under the repair job itself.
            _store_repair_reply(
                session,
                job,
                meta["repair_of"],
                items if status == "OK" else None,
                redact(error or "; ".join(errors[:5]) or f"repair request {result.kind}"),
            )
        elif docs and result.kind in ("succeeded", "errored"):
            common: dict[str, Any] = {
                "seat_config": storage,
                "resolved_model": api.model,
                "prompt": ANNOTATION_PROMPT_V1,  # unused: template_sha is the identity
                "template_sha": meta.get("template_sha") or job.prompt_sha,
                "schema_version": meta.get("schema_version") or job.schema_version,
                # Q11a: the selection snapshot taken when the documents were submitted.
                "extra_data_by_doc_id": {
                    k: v for k, v in (meta.get("document_data") or {}).items() if k in ids
                },
            }
            if status == "OK":
                kept = {k: v for k, v in items.items() if k not in stale}
                batch_prov = (provenance.as_dict() if provenance else {}) | _batch_provenance(
                    job, req, parsed
                )
                # Q11a: documents with a quote that neither matches nor re-anchors wait for one
                # same-seat repair (sent by the runner, never from here) before any entity drops.
                held = {str(doc.id) for doc, _ in _repair_documents(job, meta, docs, kept)}
                store_batch_annotations(
                    session,
                    docs=[d for d in docs if str(d.id) not in held],
                    items_by_doc_id={k: v for k, v in kept.items() if k not in held},
                    errors_by_doc_id=stale,
                    provenance=batch_prov,
                    deduplicate=True,
                    # Stored in parts, each run still records every document the call saw.
                    call_document_ids=req.document_ids if held else None,
                    **common,
                )
                if held:
                    _record_repair(
                        session,
                        job.id,
                        req,
                        {k: v for k, v in kept.items() if k in held},
                        batch_prov,
                    )
            else:
                reason = redact(error or "; ".join(errors[:5]) or "batch request failed")
                store_batch_annotations(
                    session,
                    docs=docs,
                    errors_by_doc_id={str(d.id): f"batch {status}: {reason}" for d in docs},
                    provenance=_batch_provenance(job, req, parsed),
                    # Q11a teacher data: the rejected reply's per-document items (never from
                    # a reply that does not split by document id, nor for a revised document).
                    raw_by_doc_id=(
                        {}
                        if split_failed
                        else {k: v for k, v in _reply_items(data, ids).items() if k not in stale}
                    ),
                    **common,
                )
        if result.kind == "lost":
            row.status = "errored"
        elif result.kind != "succeeded":
            row.status = result.kind
        else:  # a malformed (unparseable) success body is an errored request
            row.status = "ingested" if parsed is not None else "errored"
        row.usd = usd
        row.error = redact(error or "; ".join(errors[:5]) or None) if status != "OK" else None
        row.ingested_at = _now()
    return bucket, usd


# --- Q11a quote repairs of batch replies --------------------------------------------------------

# Q11a (second review addendum): a quote that neither matches nor re-anchors is first re-asked
# of the same seat once (bounded, in the ledger), then its entity drops. A batch seat re-asks in
# a batch, never synchronously. Ingest (light work, any time) records a durable repair intent on
# the job and holds the affected documents without storing them; the runner (heavy work, night
# window, the seat's current policy) sends one linked request of the same seat as its own batch
# job (task ``annotation_quote_reask``, :func:`dispatch_repairs`); ingesting that request stores
# the held documents from the primary reply with the re-asked quotes applied. A repair that
# cannot be made, fails, or waits too long stores them from the primary reply with the reason:
# the failing entities drop, the other fields and entities persist.
REPAIR_PENDING = "pending"  # recorded at ingest: documents held, not stored yet
REPAIR_DISPATCHED = "dispatched"  # its repair job exists (``repair_job_id``)
REPAIR_DONE = "done"  # the documents are stored
_REPAIR_OPEN = (REPAIR_PENDING, REPAIR_DISPATCHED)
# How long a repair waits for a run that may send it (the seat's caps or budget refused it, or
# the seat was turned off, removed or switched to sync delivery) before polling gives it up: two
# weekly cap cycles, since each run sends waiting repairs before any new work. It counts from the
# intent's recording, for a pending repair and for one whose repair job is known never sent.
REPAIR_WAIT = timedelta(days=14)


def repair_not_made(reason: str) -> str:
    """The re-ask record's error of a repair that was never sent."""
    return f"re-ask not made: {reason}"


def _is_repair(meta: Mapping[str, Any]) -> bool:
    return isinstance(meta.get("repair_of"), Mapping)


def _jsonable(value: Any) -> Any:
    return nul_free(json.loads(json.dumps(value, default=str)))


def _repair_documents(
    job: LLMBatchJob,
    meta: Mapping[str, Any],
    docs: Sequence[StoredDocument],
    items: Mapping[str, Any],
) -> list[tuple[StoredDocument, Any]]:
    """Return accepted documents whose quote or target name needs one repair.

    The result is deterministic in documents and reply. A repair job itself and the
    all-or-nothing v1 contract have no repair stage.
    """
    if _is_repair(meta) or not items:
        return []
    schema_version = meta.get("schema_version") or job.schema_version
    if schema_version not in {"v2", "v3", "v4"}:
        return []
    from mi.annotation.runner import reask_documents

    return reask_documents(
        [d for d in docs if str(d.id) in items], items, schema_version=schema_version
    )


def _record_repair(
    session: Session,
    job_id: uuid.UUID,
    req: LLMBatchRequest,
    items: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> None:
    """Record, in the ingest transaction, the repair intent of ``req``'s documents in ``items``:
    the primary reply's items (stored later, the raw output staying the model's own), the
    provenance and the whole request's membership. One intent per request, never replaced."""
    row = session.get(LLMBatchJob, job_id, with_for_update=True)
    assert row is not None
    repairs = dict(_job_meta(row).get("repairs") or {})
    if req.custom_id in repairs:
        return
    repairs[req.custom_id] = {
        "status": REPAIR_PENDING,
        "recorded_at": _now().isoformat(),
        "documents": [str(d) for d in req.document_ids if str(d) in items],
        "items": _jsonable(
            {k: (v.data if isinstance(v, BatchItem) else v) for k, v in items.items()}
        ),
        "provenance": _jsonable(provenance),
        "call_document_ids": [str(d) for d in req.document_ids],
    }
    _set_meta(row, repairs=repairs, repair_pending=True)


def _finish_repair(
    session: Session,
    primary: LLMBatchJob,
    custom_id: str,
    *,
    replies: Mapping[str, Any] | None = None,
    error: str | None = None,
    repair_job_id: uuid.UUID | None = None,
) -> bool:
    """Store the documents a repair intent holds (call with ``primary``'s row locked), once.

    From the primary reply's items, with the re-asked quotes of ``replies`` (document id ->
    repair reply item) applied before validation (the stored raw output stays the primary
    reply's); without ``replies`` the re-ask is recorded as failed with ``error`` and the
    failing entities drop. Each attempt keeps the primary call's provenance, the request's
    membership and its selection snapshot; its ``data.validation.reask`` names the repair's
    calls. A document revised since the primary request gets a failed attempt, as at ingest.
    A body read through a premium session since is never stored from a model's reply, nor can
    an attempt record its input: it is left out (``withheld`` on the finished intent), as sync
    recovery leaves it out of a replay. False (nothing stored) when the intent is gone or done,
    or is linked to another repair job than ``repair_job_id``."""
    from mi.annotation.prompts import ANNOTATION_PROMPT_V1
    from mi.annotation.runner import reask_records
    from mi.annotation.store import store_batch_annotations
    from mi.core.redistribution import WITHHELD

    meta = _job_meta(primary)
    repairs = dict(meta.get("repairs") or {})
    intent = repairs.get(custom_id)
    if not isinstance(intent, Mapping) or intent.get("status") not in _REPAIR_OPEN:
        return False
    if repair_job_id is not None and intent.get("repair_job_id") != str(repair_job_id):
        return False
    ids = [uuid.UUID(str(d)) for d in intent.get("documents") or ()]
    stored = {
        d.id: d for d in session.scalars(select(StoredDocument).where(StoredDocument.id.in_(ids)))
    }
    docs = [stored[i] for i in ids if i in stored]
    refs = {
        str(ref.get("id")): ref
        for ref in ((meta.get("requests") or {}).get(custom_id) or {}).get("documents") or ()
        if isinstance(ref, Mapping)
    }
    stale = {
        str(d.id): why for d in docs if (why := _drift(refs.get(str(d.id)) or {}, d)) is not None
    }
    items = {k: v for k, v in (intent.get("items") or {}).items() if k not in stale}
    asked = _repair_documents(primary, meta, docs, items)
    records = (
        reask_records(asked, replies)
        if replies is not None
        else reask_records(asked, {}, error=error or repair_not_made("no reply"))
    )
    wanted = {str(i) for i in ids}
    withheld = sorted(k for k, why in stale.items() if why == WITHHELD)
    docs = [d for d in docs if str(d.id) not in withheld]
    if docs:
        store_batch_annotations(
            session,
            docs=docs,
            seat_config=_storage_seat(meta["storage_seat"]),
            items_by_doc_id=items,
            errors_by_doc_id={k: why for k, why in stale.items() if k not in withheld},
            provenance=intent.get("provenance") or None,
            resolved_model=primary.model,
            prompt=ANNOTATION_PROMPT_V1,  # unused: template_sha is the identity
            template_sha=meta.get("template_sha") or primary.prompt_sha,
            schema_version=meta.get("schema_version") or primary.schema_version,
            deduplicate=True,
            extra_data_by_doc_id={
                k: v for k, v in (meta.get("document_data") or {}).items() if k in wanted
            },
            reask_by_doc_id=records,
            call_document_ids=intent.get("call_document_ids") or None,
        )
    finished = {k: v for k, v in intent.items() if k != "items"}  # stored now, with the run
    finished.update(
        status=REPAIR_DONE,
        finished_at=_now().isoformat(),
        outcome="repaired" if replies is not None else "not_repaired",
    )
    if replies is None:
        finished["error"] = redact(error or repair_not_made("no reply"))[:2000]
    if withheld:
        finished["withheld"] = withheld  # premium bodies: nothing stored for them
    repairs[custom_id] = finished
    _set_meta(
        primary,
        repairs=repairs,
        repair_pending=any(
            isinstance(i, Mapping) and i.get("status") in _REPAIR_OPEN for i in repairs.values()
        ),
    )
    return True


def _store_repair_reply(
    session: Session,
    repair_job: LLMBatchJob,
    link: Mapping[str, Any],
    replies: Mapping[str, Any] | None,
    reason: str,
) -> None:
    """A repair job's reply completes its primary request's held documents (in the repair
    request's ingest transaction): with the re-asked quotes when the reply was accepted, else
    with the re-ask recorded as failed (the repair was made and failed: its entities drop)."""
    try:
        primary_id = uuid.UUID(str(link.get("job_id")))
    except ValueError:
        return
    primary = session.get(LLMBatchJob, primary_id, with_for_update=True)
    if primary is None:
        return
    _finish_repair(
        session,
        primary,
        str(link.get("custom_id")),
        replies=replies,
        error=None if replies is not None else f"re-ask failed: {reason}",
        repair_job_id=repair_job.id,
    )


def _give_up_repair(
    engine: Engine,
    primary_id: uuid.UUID,
    custom_id: str,
    error: str,
    *,
    repair_job_id: uuid.UUID | None = None,
) -> bool:
    with Session(engine) as session, session.begin():
        primary = session.get(LLMBatchJob, primary_id, with_for_update=True)
        if primary is None:
            return False
        return _finish_repair(session, primary, custom_id, error=error, repair_job_id=repair_job_id)


def _wait_repair(
    session: Session,
    primary: LLMBatchJob,
    custom_id: str,
    reason: str,
    *,
    repair_job_id: uuid.UUID | None = None,
) -> bool:
    """Keep (or put back) a repair pending, its documents still held, with why it was not sent
    (``last_refusal``). Only a repair still pending, or dispatched to ``repair_job_id`` (a job
    released before anything reached the provider: nothing was bought), is touched."""
    repairs = dict(_job_meta(primary).get("repairs") or {})
    intent = repairs.get(custom_id)
    if not isinstance(intent, Mapping):
        return False
    if intent.get("status") == REPAIR_DISPATCHED:
        if repair_job_id is None or intent.get("repair_job_id") != str(repair_job_id):
            return False
    elif intent.get("status") != REPAIR_PENDING:
        return False
    waiting = {k: v for k, v in intent.items() if k not in ("repair_job_id", "dispatched_at")}
    waiting.update(
        status=REPAIR_PENDING,
        last_refusal=redact(reason)[:500],
        last_refused_at=_now().isoformat(),
    )
    repairs[custom_id] = waiting
    _set_meta(primary, repairs=repairs)
    return True


def _keep_waiting(
    engine: Engine,
    primary_id: uuid.UUID,
    custom_id: str,
    reason: str,
    *,
    repair_job_id: uuid.UUID | None = None,
) -> bool:
    with Session(engine) as session, session.begin():
        primary = session.get(LLMBatchJob, primary_id, with_for_update=True)
        if primary is None:
            return False
        return _wait_repair(session, primary, custom_id, reason, repair_job_id=repair_job_id)


def _never_sent(repair: LLMBatchJob) -> bool:
    """Whether a closed repair job was released before anything reached the provider (no
    provider batch, its submission never attempted or cleared as unsent): nothing was bought,
    so the repair may wait for another run. A job the owner cancelled is never re-sent."""
    return (
        repair.status == "failed"
        and not repair.provider_batch_id
        and not _job_meta(repair).get("submit_attempted_at")
    )


def _open_repairs(
    engine: Engine, *, seat: str | None, statuses: Sequence[str] = _REPAIR_OPEN
) -> list[tuple[uuid.UUID, str, str]]:
    """``(primary job id, custom_id, seat)`` of the repair intents in ``statuses``, oldest job
    first."""
    with Session(engine) as session:
        query = select(LLMBatchJob.id, LLMBatchJob.seat, LLMBatchJob.provider_status).where(
            LLMBatchJob.provider_status.contains({"mi": {"repair_pending": True}})
        )
        if seat is not None:
            query = query.where(LLMBatchJob.seat == seat)
        rows = session.execute(query.order_by(LLMBatchJob.created_at, LLMBatchJob.id)).all()
    out = []
    for job_id, job_seat, status in rows:
        repairs = ((status or {}).get("mi") or {}).get("repairs") or {}
        for custom_id in sorted(repairs):
            intent = repairs[custom_id]
            if isinstance(intent, Mapping) and intent.get("status") in statuses:
                out.append((job_id, custom_id, job_seat or ""))
    return out


@dataclass(frozen=True)
class RepairRequest:
    """What :func:`dispatch_repairs` asks the caller's policy before it sends a quote repair:
    the primary job, its request and the documents the repair would send."""

    job: LLMBatchJob
    custom_id: str
    document_ids: tuple[uuid.UUID, ...]

    @property
    def documents(self) -> int:
        return len(self.document_ids)


# Called under the seat lock, only inside the night window.
RepairAuthorizer = Callable[[RepairRequest], SendDecision]


def dispatch_repairs(
    engine: Engine,
    *,
    seat: str,
    authorize: RepairAuthorizer,
    transport: Any = None,
    guard: SpendGuard | None = None,
    expected_storage_seat: Any = None,
    expected_account: str | None = None,
    expected_options: Mapping[str, Any] | None = None,
    run_id: str | None = None,
) -> tuple[str, ...]:
    """Send ``seat``'s pending quote repairs; returns ``"<job>:<custom_id>:<outcome>"`` each.

    Heavy work: only inside the night window (``WindowClosed`` otherwise), under the seat lock
    (the caller holds it). A repair is one request of the same seat (the primary job's provider,
    model, options and cell identity) with the documents' failing entities as data, in its own
    batch job linked to the primary request, reserved in the ledger at batch prices and
    submitted exactly once (``dispatched``): the intent is marked dispatched in the transaction
    that creates the job, so no retry or recovery can create a second one. Its documents count
    again against the weekly document cap, as a sync re-ask's do.

    A repair ``authorize`` refuses for now (the weekly document or USD cap, the budget, a
    billing stop: ``waiting:<reason>``), or whose reservation is refused or whose submission is
    released unsent (nothing bought), stays pending with its documents held and goes out first
    in a later run; polling gives it up after :data:`REPAIR_WAIT`. It is given up at once, its
    documents stored from the primary reply with the reason, when the seat can no longer make it
    (``unavailable:<what changed>``: cell identity, account, options; its documents revised; too
    large for the input ceiling; ``denied:<reason>`` when ``authorize`` releases it, e.g. the
    seat is no longer a batch seat, or the seat configuration it reads no longer has the primary
    job's identity: ``denied:seat_settings_changed``, as :func:`identity_drift` names it) or the
    provider refuses the request (``failed:refused``). A submission whose outcome is unknown
    stays held like any batch job (``unknown``).

    ``expected_*`` are the seat's settings as the caller read them before polling (an early
    check); ``authorize`` reads the configuration again and validates the primary job's identity
    against it (``RepairRequest.job``), so an edit landing meanwhile never sends a repair built
    with the old settings."""
    from mi.ops.window import WindowClosed, allowed

    if not allowed():
        raise WindowClosed(
            "a quote repair is a paid batch submission and waits for the night window"
        )
    guard = guard or SpendGuard(engine)
    outcomes: list[str] = []
    for job_id, custom_id, _seat in _open_repairs(engine, seat=seat, statuses=(REPAIR_PENDING,)):
        try:
            outcome = _dispatch_repair(
                engine,
                job_id,
                custom_id,
                authorize=authorize,
                transport=transport,
                guard=guard,
                expected_storage_seat=expected_storage_seat,
                expected_account=expected_account,
                expected_options=expected_options,
                run_id=run_id,
            )
        except (LLMError, httpx.HTTPError) as exc:  # one repair's trouble never blocks others
            outcome = "error:" + redact(f"{type(exc).__name__}: {exc}")
        outcomes.append(f"{job_id}:{custom_id}:{outcome}")
    return tuple(outcomes)


def _dispatch_repair(
    engine: Engine,
    primary_id: uuid.UUID,
    custom_id: str,
    *,
    authorize: RepairAuthorizer,
    transport: Any,
    guard: SpendGuard,
    expected_storage_seat: Any,
    expected_account: str | None,
    expected_options: Mapping[str, Any] | None,
    run_id: str | None,
) -> str:
    with Session(engine, expire_on_commit=False) as session:
        job = session.get(LLMBatchJob, primary_id)
        if job is None:
            return "skipped"
        session.expunge(job)
    meta = _job_meta(job)
    intent = (meta.get("repairs") or {}).get(custom_id)
    if not isinstance(intent, Mapping) or intent.get("status") != REPAIR_PENDING:
        return "skipped"
    unavailable = identity_drift(
        job,
        storage_seat=expected_storage_seat,
        account=expected_account,
        options=expected_options,
    )
    if unavailable is not None:
        _give_up_repair(engine, primary_id, custom_id, repair_not_made(unavailable))
        return f"unavailable:{unavailable}"
    ids = [uuid.UUID(str(d)) for d in intent.get("documents") or ()]
    refs = {
        str(ref.get("id")): ref
        for ref in ((meta.get("requests") or {}).get(custom_id) or {}).get("documents") or ()
        if isinstance(ref, Mapping)
    }
    from mi.annotation.selection import REASON_AWAITING_FULL_TEXT
    from mi.collectors.premium import awaiting_premium_full_text

    with Session(engine, expire_on_commit=False) as session:
        awaiting = awaiting_premium_full_text(session, document_ids=ids)
        rows = session.execute(
            select(StoredDocument, awaiting.label("held")).where(StoredDocument.id.in_(ids))
        ).all()
        # Only inputs that still match the primary reply can be repaired.
        current = {
            doc.id: (doc, held)
            for doc, held in rows
            if _drift(refs.get(str(doc.id)) or {}, doc) is None
        }
        waiting = any(held for _, held in current.values())
        asked = _repair_documents(
            job, meta, [current[i][0] for i in ids if i in current], intent.get("items") or {}
        )
        asked_refs = [_doc_ref(doc) for doc, _ in asked]
        session.expunge_all()
    if waiting:
        _keep_waiting(engine, primary_id, custom_id, REASON_AWAITING_FULL_TEXT)
        return f"waiting:{REASON_AWAITING_FULL_TEXT}"
    if not asked:
        _give_up_repair(engine, primary_id, custom_id, repair_not_made("documents_revised"))
        return "unavailable:documents_revised"
    decision = authorize(RepairRequest(job, custom_id, tuple(doc.id for doc, _ in asked)))
    if not decision.allowed:
        if decision.release:  # the seat can no longer make this repair
            _give_up_repair(engine, primary_id, custom_id, repair_not_made(decision.reason))
            return f"denied:{decision.reason}"
        # The seat's caps or budget refuse it now: it waits, first in line for a later run.
        _keep_waiting(engine, primary_id, custom_id, decision.reason)
        return f"waiting:{decision.reason}"
    return _send_repair(
        engine,
        job,
        custom_id,
        intent,
        [llm_doc for _, llm_doc in asked],
        asked_refs,
        transport=transport,
        guard=guard,
        cap=decision.seat_weekly_usd_cap,
        run_id=run_id,
    )


def _send_repair(
    engine: Engine,
    job: LLMBatchJob,
    custom_id: str,
    intent: Mapping[str, Any],
    llm_docs: Sequence[Any],
    refs: Sequence[Mapping[str, Any]],
    *,
    transport: Any,
    guard: SpendGuard,
    cap: Decimal | None,
    run_id: str | None,
) -> str:
    """Build, record, reserve and submit one repair job (see :func:`dispatch_repairs`). Its
    request is the sync re-ask's (``runner.REASK_PROMPT`` + the batch instruction,
    ``batch_schema(REASK_SCHEMA, ids)``, ``meta.quote_fixes`` per document) as the job's
    provider would send it, persisted with the per-document validation it tolerates."""
    from mi.annotation.prompts import PER_RESULT_ERRORS
    from mi.annotation.runner import REASK_TASK, reask_contract

    meta = _job_meta(job)
    repair_prompt, repair_schema = reask_contract(meta.get("schema_version") or job.schema_version)
    api = provider_for_job(job, transport=transport)
    adapter = adapter_for(api)
    api.api_key()  # NotConfigured before any work when the key file is missing or unsafe
    rawlog.check_writable()
    price = guard.price(job.account, job.model)  # BudgetExceeded when it has none
    ids = [d.id for d in llm_docs]
    prompt = f"{repair_prompt.strip()}\n\n{BATCH_INSTRUCTION}"
    schema = batch_schema(repair_schema, ids)
    rendered = api.render(REASK_TASK, prompt, schema, list(llm_docs))
    body = _request_body(adapter.request_line("", api.request_body(rendered, schema)))
    estimate = api.estimate(body)
    if price.max_input_tokens is not None and estimate.total_input > price.max_input_tokens:
        _give_up_repair(engine, job.id, custom_id, repair_not_made("too_large"))
        return "unavailable:too_large"
    # As a new request waits for USD allowance (fit_to_allowance), so does a repair whose
    # upper-bound reservation does not fit what is left (the reservation stays the final check).
    left = _usd_left(api, guard, seat=job.seat or "", seat_weekly_usd_cap=cap)
    if price.upper_bound_cost(estimate, delivery="batch") > left:
        _keep_waiting(engine, job.id, custom_id, "usd_allowance")
        return "waiting:usd_allowance"
    repair_id = uuid7()
    repair_custom_id = f"{repair_id.hex}-0000"
    line = redact(adapter.request_line(repair_custom_id, body))
    content = json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n"
    relpath = f"{LINES_DIR}/{_now():%Y/%m/%d}/{repair_id}.jsonl"
    provenance = intent.get("provenance") or {}
    with _job_lock(engine, repair_id):
        write_private(data_root(), relpath, content)
        with Session(engine) as session, session.begin():
            primary = session.get(LLMBatchJob, job.id, with_for_update=True)
            assert primary is not None
            repairs = dict(_job_meta(primary).get("repairs") or {})
            current = repairs.get(custom_id)
            if not isinstance(current, Mapping) or current.get("status") != REPAIR_PENDING:
                return "skipped"  # taken meanwhile: no repair job was created
            session.add(
                LLMBatchJob(
                    id=repair_id,
                    provider=api.name,
                    account=api.billing_account,
                    model=job.model,
                    seat=job.seat,
                    task=REASK_TASK,
                    prompt_sha=sha256_hex(repair_prompt.strip()),
                    schema_version=schema_version_of(repair_schema),
                    status="prepared",
                    request_lines_path=relpath,
                    request_lines_sha256=sha256_hex(content),
                    request_count=1,
                    provider_status={
                        "mi": {
                            "run_id": run_id,
                            "effort": meta.get("effort"),
                            "seat_weekly_usd_cap": str(cap) if cap is not None else None,
                            "provider_options": meta.get("provider_options") or {},
                            "storage_seat": meta["storage_seat"],
                            "submission_identity": submission_identity(api),
                            "template_sha": sha256_hex(repair_prompt.strip()),
                            "schema_version": schema_version_of(repair_schema),
                            "item_schema": dict(repair_schema),
                            "tolerated_errors": PER_RESULT_ERRORS,
                            **_rates_meta(price, guard.prices.version),
                            "requests": {
                                repair_custom_id: {
                                    "prompt_sha": sha256_hex(rendered),
                                    "schema_version": schema_version_of(schema),
                                    "documents": [dict(r) for r in refs],
                                    "line_sha256": sha256_hex(canonical_json(line)),
                                }
                            },
                            # The primary request this repair completes.
                            "repair_of": {
                                "job_id": str(job.id),
                                "custom_id": custom_id,
                                "call_ids": list(provenance.get("call_ids") or ()),
                            },
                        }
                    },
                )
            )
            session.flush()
            session.add(
                LLMBatchRequest(
                    id=uuid7(),
                    job_id=repair_id,
                    custom_id=repair_custom_id,
                    document_ids=list(ids),
                    status="pending",
                    call_id=uuid7(),
                )
            )
            repairs[custom_id] = {
                **current,
                "status": REPAIR_DISPATCHED,
                "repair_job_id": str(repair_id),
                "dispatched_at": _now().isoformat(),
            }
            _set_meta(primary, repairs=repairs)
        try:
            _reserve_job(engine, repair_id, api, guard)
        except BaseException as exc:
            reason = f"reservation refused, nothing submitted: {type(exc).__name__}: {exc}"
            _release_job(engine, repair_id, guard, reason, status="failed")
            if not isinstance(exc, Exception):
                raise  # an interrupt: settle_repairs puts the unsent repair back to wait
            # Nothing was sent or bought: the repair waits for a run with room for it.
            _keep_waiting(engine, job.id, custom_id, redact(reason), repair_job_id=repair_id)
            return "waiting:reservation_refused"
        try:
            _submit_job(engine, repair_id, api, adapter, guard)
        except LLMError as exc:
            with Session(engine) as session:
                status = session.scalar(
                    select(LLMBatchJob.status).where(LLMBatchJob.id == repair_id)
                )
            if status == "prepared":
                return "unknown"  # held until it is reconciled; its ingest stores the documents
            # Released: _submit_job releases only submissions that were never billed.
            detail = redact(f"{type(exc).__name__}: {exc}")
            status_code = getattr(exc, "status_code", None)
            transient = isinstance(
                exc, (BudgetExceeded, BillingExhausted, QuotaExceeded, AuthExpired)
            )  # money, rate limits and credentials pass; the request itself is fine
            if not transient and isinstance(status_code, int) and 400 <= status_code < 500:
                _give_up_repair(  # the provider refused this request: sending it again won't do
                    engine,
                    job.id,
                    custom_id,
                    repair_not_made(f"refused by the provider: {detail}"),
                    repair_job_id=repair_id,
                )
                return "failed:refused"
            _keep_waiting(engine, job.id, custom_id, f"not sent: {detail}", repair_job_id=repair_id)
            return "waiting:not_sent"
    return "dispatched"


def settle_repairs(
    engine: Engine, *, seat: str | None = None, guard: SpendGuard | None = None
) -> tuple[str, ...]:
    """Settle quote repairs that cannot complete as they are; returns
    ``"<job>:<custom_id>:<outcome>"`` each. Light work, no spend (poll runs it), each seat's
    under its seat lock. A dispatched repair whose job was released before anything reached the
    provider waits again (``waiting:not_sent``: nothing was bought). One whose job closed
    otherwise without its reply being stored (cancelled by the owner, or closed without
    ingesting a reply) is given up (``given_up:closed``), as is one no run sent within
    :data:`REPAIR_WAIT` of being recorded (``given_up:not_sent``, with its last refusal): their
    documents are stored from the primary reply with the reason.

    A repair not sent within the wait is given up whether it is still pending or its repair job
    is known never sent: prepared, its submission never attempted and no provider batch (a
    worker killed between the job's reservation and its submission, then no run allowed to send
    it, e.g. the seat turned off). Such a job is released first, under its job lock (with
    ``guard``; a job another worker holds, such as the owner's cancel or recovery, is left for a
    later poll), so its reservation does not outlive the wait either. A repair job whose
    submission was attempted (it may be at the provider) or that was submitted is never released
    here: its ingest, adoption or the owner settles it."""
    by_seat: dict[str, list[tuple[uuid.UUID, str]]] = {}
    for job_id, custom_id, job_seat in _open_repairs(engine, seat=seat):
        by_seat.setdefault(job_seat, []).append((job_id, custom_id))
    outcomes: list[str] = []
    for job_seat, entries in by_seat.items():
        with seat_lock(engine, job_seat):
            for job_id, custom_id in entries:
                if (outcome := _settle_repair(engine, job_id, custom_id, guard)) is not None:
                    outcomes.append(f"{job_id}:{custom_id}:{outcome}")
    return tuple(outcomes)


def _waited_out(intent: Mapping[str, Any]) -> bool:
    """Whether a repair intent was recorded :data:`REPAIR_WAIT` ago or more (one without a
    readable time counts as waited out: a repair is never held for good)."""
    try:
        recorded = datetime.fromisoformat(str(intent.get("recorded_at")))
    except ValueError:
        return True
    return _now() - recorded >= REPAIR_WAIT


def _not_sent_reason(intent: Mapping[str, Any], last: str | None = None) -> str:
    last = last or intent.get("last_refusal")
    return repair_not_made(
        f"not sent within {REPAIR_WAIT.days} days" + (f" (last refusal: {last})" if last else "")
    )


def _known_unsent(repair: LLMBatchJob) -> bool:
    """Whether an open repair job provably sent nothing: prepared, without a provider batch, its
    submission never attempted (the attempt is marked before anything is uploaded or created)."""
    return (
        repair.status == "prepared"
        and not repair.provider_batch_id
        and not _job_meta(repair).get("submit_attempted_at")
    )


def _settle_repair(
    engine: Engine, primary_id: uuid.UUID, custom_id: str, guard: SpendGuard | None = None
) -> str | None:
    expired: uuid.UUID | None = None
    with Session(engine) as session, session.begin():
        primary = session.get(LLMBatchJob, primary_id, with_for_update=True)
        if primary is None:
            return None
        intent = (_job_meta(primary).get("repairs") or {}).get(custom_id)
        if not isinstance(intent, Mapping):
            return None
        if intent.get("status") == REPAIR_PENDING:
            if not _waited_out(intent):
                return None
            _finish_repair(session, primary, custom_id, error=_not_sent_reason(intent))
            return "given_up:not_sent"
        if intent.get("status") != REPAIR_DISPATCHED:
            return None
        try:
            repair_id: uuid.UUID | None = uuid.UUID(str(intent.get("repair_job_id")))
        except ValueError:
            repair_id = None
        repair = session.get(LLMBatchJob, repair_id) if repair_id is not None else None
        if repair is not None and repair.status in OPEN_JOB_STATES:
            if not (_waited_out(intent) and _known_unsent(repair)):
                return None  # its ingest (or adoption, or the owner) stores the documents
            expired = repair.id  # released below, outside this transaction
        else:
            why = (repair.error if repair is not None else None) or (
                f"repair job {repair.status}" if repair is not None else "repair job missing"
            )
            if repair is not None and _never_sent(repair):
                # Released before anything reached the provider (an interrupt, a crash before
                # its reservations, a refused re-reservation): nothing was bought, so it waits
                # again, unless it has waited long enough.
                if _waited_out(intent):
                    _finish_repair(
                        session,
                        primary,
                        custom_id,
                        error=_not_sent_reason(intent, redact(why)[:500]),
                        repair_job_id=repair.id,
                    )
                    return "given_up:not_sent"
                _wait_repair(session, primary, custom_id, why, repair_job_id=repair.id)
                return "waiting:not_sent"
            _finish_repair(
                session,
                primary,
                custom_id,
                error=f"re-ask not completed: {redact(why)[:1000]}",
                repair_job_id=repair_id,
            )
            return "given_up:closed"
    if expired is None:
        return None
    return _expire_unsent_repair(engine, primary_id, custom_id, expired, guard)


def _expire_unsent_repair(
    engine: Engine,
    primary_id: uuid.UUID,
    custom_id: str,
    repair_id: uuid.UUID,
    guard: SpendGuard | None,
) -> str | None:
    """Give up a repair whose prepared job is known never sent after :data:`REPAIR_WAIT` (call
    under the seat lock, with no row lock held): under the job's lock, release its reservations
    and close it as failed, then store the held documents from the primary reply, once.

    The job lock is the one recovery, cancel and adoption take: a job another worker holds is
    left alone (``None``; a later poll tries again), and the job is read again under it, so a
    job sent, cancelled or released meanwhile is never released here. The release comes first:
    a crash before the documents are stored leaves the job closed and never sent, which the next
    poll gives up (:func:`_settle_repair`), whereas the reverse order could leave a prepared job
    whose repair is no longer owed for recovery to send."""
    with _job_lock(engine, repair_id) as locked:
        if not locked:
            return None
        with Session(engine) as session:
            repair = session.get(LLMBatchJob, repair_id)
            if repair is None or not _known_unsent(repair):
                return None
        _release_job(
            engine,
            repair_id,
            guard or SpendGuard(engine),
            f"quote repair not sent within {REPAIR_WAIT.days} days of being recorded; "
            "released, nothing was submitted",
            status="failed",
        )
    with Session(engine) as session, session.begin():
        primary = session.get(LLMBatchJob, primary_id, with_for_update=True)
        if primary is None:
            return None
        intent = (_job_meta(primary).get("repairs") or {}).get(custom_id)
        if not isinstance(intent, Mapping):
            return None
        stored = _finish_repair(
            session, primary, custom_id, error=_not_sent_reason(intent), repair_job_id=repair_id
        )
    return "given_up:not_sent" if stored else None


def _reply_items(data: Any, ids: Sequence[str]) -> dict[str, Any]:
    """The per-document ``result`` items of a parsed batch reply, keyed by document id (first
    occurrence; unknown ids skipped), as the runner keeps them from a rejected sync reply."""
    results = data.get("results") if isinstance(data, Mapping) else None
    wanted = set(ids)
    out: dict[str, Any] = {}
    for entry in results if isinstance(results, list) else []:
        if isinstance(entry, Mapping) and str(entry.get("doc_id")) in wanted and "result" in entry:
            out.setdefault(str(entry["doc_id"]), entry["result"])
    return out


def billing_usage_ok(api: APIProvider, usage: Any) -> bool:
    """Whether a result's ``usage`` carries the counters the provider bills by
    (``mi.llm.usage.has_billing_usage`` for ``api.usage_kind``). Otherwise (missing,
    ``{"total_tokens": 321}``, non-numeric) the billed amount is unknown and the request is
    charged its reservation."""
    return has_billing_usage(api.usage_kind, usage)


def nul_free(value: Any) -> Any:
    """``value`` with NUL characters (which PostgreSQL rejects in text and JSON) escaped as the
    six characters ``\\u0000``, in strings nested anywhere in mappings and lists."""
    if isinstance(value, str):
        return value.replace("\x00", "\\u0000") if "\x00" in value else value
    if isinstance(value, Mapping):
        return {nul_free(k): nul_free(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [nul_free(v) for v in value]
    return value


def _redacted_reply(reply: ParsedReply) -> ParsedReply:
    """``reply`` as the sync path keeps it (``api_base._redacted``: secrets scrubbed, metadata
    kept only as usable text) and made storable (no NUL): nothing a provider returns reaches
    SQL unchecked."""
    clean = _redacted(reply)
    return replace(
        clean,
        text=nul_free(normalize_reply_text(clean.text)),
        provider_request_id=nul_free(clean.provider_request_id),
        resolved_model=nul_free(clean.resolved_model),
        stop_reason=nul_free(clean.stop_reason),
        extra=nul_free(dict(clean.extra)),
        reasoning=tuple(nul_free([dict(r) for r in clean.reasoning])),
    )


def _reserved_usage(engine: Engine, reservation_id: uuid.UUID | None) -> TokenUsage | None:
    """The token estimate a reservation was made for (its ledger token columns)."""
    if reservation_id is None:
        return None
    with Session(engine) as session:
        row = session.get(LLMCostLedger, reservation_id)
        if row is None or row.entry != "reserve":
            return None
        return TokenUsage(
            input=int(row.input_tokens or 0),
            cache_read=int(row.cache_read_tokens or 0),
            cache_write=int(row.cache_write_tokens or 0),
            output=int(row.output_tokens or 0),
            reasoning=int(row.reasoning_tokens or 0),
        )


# Batch "latency" is the provider's processing time; a fallback from MI's own clock (late
# polling, missing timestamps) is capped so it always fits llm_calls.latency_ms.
MAX_BATCH_LATENCY_MS = 14 * 24 * 3600 * 1000
_END_FIELDS = ("completed_at", "ended_at", "failed_at", "expired_at", "cancelled_at")


def _provider_time(value: Any) -> datetime | None:
    """A provider timestamp: Unix seconds (OpenAI) or ISO 8601 (Anthropic)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        try:
            return datetime.fromtimestamp(value, UTC)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


def _latest_unidentified_creation(job: LLMBatchJob) -> datetime | None:
    meta = _job_meta(job)
    attempted = _provider_time(meta.get("submit_attempted_at"))
    if attempted is None:
        return None
    # The provider can accept a slow create after MI records the start of the attempt.
    observed = _provider_time(meta.get("submission_unknown_at"))
    return max(attempted + RECONCILE_GRACE, observed or attempted)


def _billing_window(
    job: LLMBatchJob, now: datetime, body: Mapping[str, Any] | None = None
) -> tuple[datetime, datetime | None]:
    """Return a request's completion time, or the bounds of its possible execution."""
    verified = _verified_batch_id(job) is not None
    raw = ((job.provider_status or {}).get("provider") or {}) if verified else {}
    start = _provider_time(raw.get("created_at"))
    if start is not None and datetime(1970, 1, 1, tzinfo=UTC) < start <= now:
        latest_create = start
    else:
        attempted_at = _provider_time(_job_meta(job).get("submit_attempted_at"))
        submitted_at = job.submitted_at if verified else None
        start = min(attempted_at or submitted_at or job.created_at or now, now)
        latest_create = (submitted_at if verified else _latest_unidentified_creation(job)) or start
    ends = [
        end
        for field in _END_FIELDS
        if (end := _provider_time(raw.get(field))) is not None and start <= end <= now
    ]
    latest = min(ends) if ends else min(now, latest_create + BATCH_RUNTIME)
    if verified and body:
        completed = _provider_time(body.get("completed_at"))
        if completed is not None and start <= completed <= latest:
            return completed, None
        created = _provider_time(body.get("created_at"))
        if created is not None and start <= created <= latest:
            start = created
    return latest, start


def batch_latency_ms(job: LLMBatchJob) -> int | None:
    """Milliseconds from the provider's batch creation to its completion (from the last batch
    object polled); else from submission to now. Never negative, capped at
    :data:`MAX_BATCH_LATENCY_MS`."""
    if _verified_batch_id(job) is None:
        return None
    raw = (job.provider_status or {}).get("provider") or {}
    start = _provider_time(raw.get("created_at"))
    ends = [t for t in (_provider_time(raw.get(k)) for k in _END_FIELDS) if t is not None]
    if start is not None and ends:
        latency = (min(ends) - start).total_seconds() * 1000
    elif job.submitted_at is not None:
        latency = (_now() - job.submitted_at).total_seconds() * 1000
    else:
        return None
    return int(min(max(0.0, latency), MAX_BATCH_LATENCY_MS))


def _batch_provenance(
    job: LLMBatchJob, req: LLMBatchRequest, parsed: ParsedReply | None
) -> dict[str, Any]:
    return {
        "delivery": "batch",
        "provider_batch_id": _verified_batch_id(job),
        "batch_job_id": str(job.id),
        "custom_id": req.custom_id,
        "call_ids": [str(req.call_id)] if req.call_id else [],
        "resolved_model": parsed.resolved_model if parsed else None,
    }


def _provenance(
    job: LLMBatchJob,
    req: LLMBatchRequest,
    req_meta: Mapping[str, Any],
    schema: Mapping[str, Any],
    parsed: ParsedReply | None,
    usage: TokenUsage | None,
    usd: Decimal,
    price_version: str,
) -> Provenance:
    usage = usage or TokenUsage()
    latency = batch_latency_ms(job) or 0
    return Provenance(
        task=job.task or TASK,
        provider=job.provider,
        mode="api",
        model=job.model,
        prompt_sha=str(req_meta.get("prompt_sha") or ""),
        schema_version=schema_version_of(schema),
        latency_ms=max(0, latency),
        request_id=str(req.id),
        created_at=_now().isoformat(),
        attempts=1,
        input_tokens=usage.total_input,
        output_tokens=usage.output,
        usage=usage.as_dict(),
        usd=str(usd),
        price_version=price_version,
        resolved_model=parsed.resolved_model if parsed else None,
        call_ids=(str(req.call_id),) if req.call_id else (),
    )


# The archived ``line`` of a request whose line still held a rendered document after its
# references were put in (never expected: every provider lays documents out with
# ``render_documents``).
WITHHELD_LINE = (
    "a rendered document remained in the request line after its references were put in, so the "
    "line is not archived; the exact line is in the job's request-lines file (line_sha256)"
)
_BEGIN_DOCUMENT = "<<<BEGIN_DOCUMENT id="


def referenced_line(line: Mapping[str, Any], refs: Sequence[Mapping[str, Any]]) -> Any:
    """``line`` as the call log keeps it (docs/llm-call-log.md): each run of the request's
    rendered document blocks replaced by their references (``mi.llm.prompt.document_reference``:
    id, stored version, text hash and the SHA-256 of the block as sent). A line that still holds
    a rendered document block afterwards is withheld, never copied."""
    ids = [str(ref.get("id")) for ref in refs]
    if not ids:
        return redact(dict(line))
    head = f"<<<BEGIN_DOCUMENT id={json.dumps(ids[0])} nonce="

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            at = value.find(head)
            found = document_blocks(value, ids, at) if at >= 0 else None
            if found is None:
                return value
            blocks, end = found
            references = document_references(
                [
                    {**dict(ref), "block_sha256": sha256_hex(block)}
                    for ref, block in zip(refs, blocks, strict=True)
                ]
            )
            return value[:at] + references + value[end:]
        if isinstance(value, Mapping):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value

    archived = walk(dict(line))
    if _BEGIN_DOCUMENT in json.dumps(archived, ensure_ascii=False):
        return {"custom_id": line.get("custom_id"), "withheld": WITHHELD_LINE}
    return redact(archived)


def _seat_revision(meta: Mapping[str, Any]) -> str | None:
    storage = meta.get("storage_seat")
    if not isinstance(storage, Mapping):
        return None
    try:
        return str(_storage_seat(storage).seat_revision)
    except (TypeError, ValueError):
        return None


def _log_request(
    engine: Engine,
    api: APIProvider,
    job: LLMBatchJob,
    req: LLMBatchRequest,
    result: ResultLine,
    line: Mapping[str, Any],
    parsed: ParsedReply | None,
    status: str,
    errors: Sequence[str],
    error: str | None,
    usd: Decimal,
    price_version: str,
    meta: Mapping[str, Any],
    usage: TokenUsage | None = None,
    usage_source: str | None = None,
    tolerated: Sequence[str] = (),
) -> None:
    """One ``mi.llm.call/1`` record per batch request, published exactly once by call id.

    ``tolerated``: validation errors of an accepted (``OK``) reply that its contract validates
    per document (Q11a), logged as the sync path logs them (``tolerated_validation_errors``).

    The row is skipped when it exists. The body's day is persisted on the job before the body
    is appended; a retry after a crash between the append and the row insert finds the body in
    that day's file and inserts only the row."""
    call_id = req.call_id or uuid7()
    with Session(engine) as session:
        if session.get(LLMCall, call_id) is not None:
            return  # logged before a crash
    log_day = (meta.get("log_days") or {}).get(req.custom_id)
    when = datetime.fromisoformat(log_day) if log_day else _now()
    if not log_day:
        with Session(engine) as session, session.begin():
            row = session.get(LLMBatchJob, job.id, with_for_update=True)
            assert row is not None
            days = dict(_job_meta(row).get("log_days") or {})
            days[req.custom_id] = when.isoformat()
            _set_meta(row, log_days=days)
    req_meta = (meta.get("requests") or {}).get(req.custom_id) or {}
    api_options = meta.get("provider_options") or {}
    refs = list(req_meta.get("documents") or [])
    latency = batch_latency_ms(job)
    # A Q11a quote repair names the annotation call it repairs, as a sync re-ask does.
    link = meta.get("repair_of") if _is_repair(meta) else None
    caller = (
        {
            "reask_of": list(link.get("call_ids") or ()),
            "reask_of_batch_job_id": link.get("job_id"),
            "reask_of_custom_id": link.get("custom_id"),
        }
        if link is not None
        else None
    )
    try:
        append_body = not log_day or not any(
            saved.get("call_id") == str(call_id) for saved in rawlog.read_day(when)
        )
        rawlog.record(
            {
                "call_id": str(call_id),
                "request_id": str(req.id),
                "attempt": 1,
                "task": job.task or TASK,
                **({"caller": caller} if caller is not None else {}),
                "seat": job.seat,
                "seat_revision": _seat_revision(meta),
                "run_id": meta.get("run_id"),
                "provider": job.provider,
                "model": job.model,
                "mode": "api",
                "delivery": "batch",
                "effort": meta.get("effort") or api_options.get("effort"),
                "batch_job_id": str(job.id),
                "provider_batch_id": _verified_batch_id(job),
                "custom_id": req.custom_id,
                "prompt_sha": req_meta.get("prompt_sha"),
                "schema_version": req_meta.get("schema_version"),
                "documents": refs,
                # Documents are referenced, never copied: the exact line (with the documents)
                # is the job's request-lines file, identified by ``line_sha256``.
                "request": {
                    "line": referenced_line(line, refs) if line else None,
                    "line_sha256": req_meta.get("line_sha256"),
                    "request_lines_path": job.request_lines_path,
                },
                "response": {"result": redact(dict(result.raw)), "kind": result.kind},
                "resolved_model": parsed.resolved_model if parsed else None,
                "provider_request_id": _provider_request_id(result, parsed),
                "reasoning_settings": api.reasoning_settings(),
                "reasoning": [dict(r) for r in parsed.reasoning] if parsed else [],
                "stop_reason": parsed.stop_reason if parsed else None,
                "usage": usage.as_dict() if usage is not None else None,
                "usage_source": usage_source,
                "usd": str(usd),
                "price_version": price_version,
                "latency_ms": latency,
                "status": status,
                "validation_errors": list(errors) or list(tolerated),
                **({"tolerated_validation_errors": True} if tolerated else {}),
                "error": error,
            },
            engine=engine,
            when=when,
            append_body=append_body,
        )
    except (OSError, LLMError, zstandard.ZstdError) as exc:
        if result.kind == "succeeded":
            raise BatchArchiveRetry(f"archive publication failed ({type(exc).__name__})") from None
        # Terminal rows with no recoverable paid reply retain their best-effort audit.
        _LOG.warning("batch call record %s not written: %s", call_id, redact(str(exc)))


# --- cancel / list --------------------------------------------------------------------------


def _http_errors_as_provider_errors[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Operator commands surface transport failures as redacted ``ProviderError``s (an
    ``LLMError`` the CLI reports), never the raw ``httpx`` exception or its chain."""

    @functools.wraps(fn)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderError(redact(f"{type(exc).__name__}: {exc}")) from None

    return wrapped


@_http_errors_as_provider_errors
def cancel_batch(
    engine: Engine,
    job_id: uuid.UUID,
    *,
    transport: Any = None,
    guard: SpendGuard | None = None,
    confirm_not_submitted: bool = False,
    settle_at_estimate: bool = False,
    inaccessible: bool = False,
) -> str:
    """Cancel a job. Returns the resulting status.

    - Submitted jobs are cancelled at the provider; the next poll ingests the requests that
      finished and releases the rest.
    - Jobs never sent release their reservations here.
    - Jobs whose submission outcome is unknown: a matching OpenAI batch can be adopted and
      cancelled at the provider. Local release requires ``--confirm-not-submitted`` after the
      owner verifies the outcome with the provider.
    - Estimate settlement closes a batch with unusable results after a terminal lookup, or
      an unidentified submission after its completion window. Its reservations are charged
      at their estimates, its requests marked errored and its documents become eligible again.
    - Before any of these, a prepared job whose upload or create the provider refused for
      billing writes the billing stop it noted but could not write (it covers the whole
      provider account; :func:`_recover_noted_stop`). A job that provably never reached the
      provider or was refused before inference (:func:`_never_billed`) is released
      (``cancelled``), never looked up, confirmed or charged at its estimate.
    """
    if confirm_not_submitted and settle_at_estimate:
        raise ValueError("--confirm-not-submitted and --settle-at-estimate exclude each other")
    if inaccessible and not settle_at_estimate:
        raise ValueError("--inaccessible only qualifies --settle-at-estimate")
    guard = guard or SpendGuard(engine)
    with _job_lock(engine, job_id) as locked:
        if not locked:
            return "busy"
        with Session(engine, expire_on_commit=False) as session:
            job = session.get(LLMBatchJob, job_id)
            if job is None:
                raise KeyError(f"no batch job {job_id}")
            session.expunge(job)
        if job.status in ("ingested", "cancelled", "expired") or (
            job.status == "failed" and job.provider_batch_id
        ):
            return job.status
        api = provider_for_job(job, transport=transport)
        adapter = adapter_for(api)
        if (
            job.status == "prepared"
            and not job.provider_batch_id
            and (unbilled := _never_billed(job, guard)) is not None
        ):
            _release_job(
                engine,
                job_id,
                guard,
                f"cancelled by the owner: {unbilled}",
                status="cancelled",
                clear_submit_attempt=True,
            )
            return "cancelled"
        if settle_at_estimate:
            report = PollReport(job_id, job.provider_batch_id, job.status)
            batch = _saved_terminal_batch(job, adapter) if _verified_batch_id(job) else None
            if batch:
                _block_batch_error(job, batch, api, guard)
            with seat_lock(engine, job.seat or ""):
                _, deferred = _replay_archived(engine, job, adapter, guard, report)
            if batch and report.status == job.status:
                _replay_downloaded(engine, job, adapter, guard, batch, report, deferred)
            if report.status != job.status:
                return report.status
            if inaccessible and job.provider_batch_id:
                started = job.submitted_at or job.created_at or _now()
                open_until = started + adapter.execution_window
                if _now() < open_until:
                    raise ValueError(
                        f"batch job {job_id} may still run or serve results until "
                        f"{open_until:%Y-%m-%d %H:%M} UTC; --inaccessible is allowed after that"
                    )
                note = (
                    "settled at estimate by the owner: the provider batch is inaccessible to MI "
                    "(credentials revoked or access lost) and its execution window is over; "
                    "charged as if it ran, results not ingested"
                )
            else:
                if (
                    terminal := _check_estimate_settlement(engine, job, adapter, guard)
                ) is not None:
                    batch = terminal  # its results were just downloaded into the checkpoint
                note = (
                    "settled at estimate by the owner: the provider batch or request lines "
                    "could not be recovered "
                    "(charged as if it ran; results, if any, are not ingested)"
                )
            if (
                batch
                and not _lines_ok(job)
                and (cached := BatchResultFiles(job).available(adapter, batch))
            ):
                matched = _verified_results(engine, job, api, guard, cached, report)
                _ingest_terminal_results(engine, job, api, guard, batch, matched, report, deferred)
                if deferred:
                    raise BatchArchiveRetry(report.error)
                return report.status
            with seat_lock(engine, job.seat or ""):
                _settle_pending_at_estimate(
                    engine, job_id, guard, note, report, deferred, job_status="failed", api=api
                )
            if deferred:
                raise BatchArchiveRetry(report.error)
            return "settled_at_estimate"
        if not job.provider_batch_id and job.status in ("prepared", "failed"):
            attempted_at = _job_meta(job).get("submit_attempted_at")
            if attempted_at and adapter.can_find_submitted and not confirm_not_submitted:
                with adapter.pinned() as lookup_identity, adapter.client() as client:
                    found = adapter.find_submitted(
                        client, job_id, guard, since=job.created_at or _now()
                    )
                if found is not None:
                    _record_submitted(engine, job_id, found)
                    job.provider_batch_id = found.id
                    job.status = "submitted"
                elif not same_identity(job, lookup_identity):
                    raise BatchSubmissionUnknown(
                        f"batch job {job_id}: the batch list was read with other credentials "
                        "(key, project or endpoint) than the submission used, so its absence "
                        "proves nothing; the reservations stay held. Restore the original key, "
                        "or check that project's console and pass --confirm-not-submitted"
                    )
            if not job.provider_batch_id and attempted_at and not confirm_not_submitted:
                raise BatchSubmissionUnknown(
                    f"batch job {job_id}: {job.provider} may have accepted this submission (its "
                    "reply was lost); the reservations stay held. Verify the outcome with "
                    "the provider. If it was never created, run `mi annotate "
                    f"batches cancel {job_id} --confirm-not-submitted`"
                )
            if not job.provider_batch_id:
                reason = "cancelled by the owner" + (
                    " (owner confirmed it was never submitted)" if confirm_not_submitted else ""
                )
                _release_job(engine, job_id, guard, reason, status="cancelled")
                return "cancelled"
        if job.status == "ended":
            return "ended"
        assert job.provider_batch_id is not None
        if _job_meta(job).get("adoption_unverified"):
            # The adopted batch may be another job's (only its request count matched so far):
            # never send a cancellation for it before its custom_ids are verified.
            raise ValueError(
                f"batch job {job_id}: adopted batch {job.provider_batch_id} is not verified yet; "
                f"provider-side cancel refused. Wait for it to end, then run "
                f"`mi annotate batches poll --job {job_id}` to verify it"
            )
        with adapter.client() as client:
            batch = adapter.cancel(client, job.provider_batch_id, guard)
        with Session(engine) as session, session.begin():
            row = session.get(LLMBatchJob, job_id, with_for_update=True)
            assert row is not None
            _set_provider_status(row, batch)
            _set_meta(row, cancel_requested_at=_now().isoformat())
        return f"cancelling ({batch.status})"


@_http_errors_as_provider_errors
def adopt_batch(
    engine: Engine,
    job_id: uuid.UUID,
    provider_batch_id: str,
    *,
    transport: Any = None,
    guard: SpendGuard | None = None,
) -> str:
    """Attach a provider batch the owner found (e.g. in the Anthropic console) to a job whose
    create reply was lost, then let polling resume. The batch must be this job's: its request
    custom_ids (job-unique: ``<job id hex>-<index>``) must equal the job's exactly. OpenAI
    shows them at any time (input file); Anthropic only once the batch ended, so a running
    Anthropic batch is adopted on a matching request count and verified, before anything is
    ingested, when its results arrive (a mismatch puts the job back to ``prepared``)."""
    guard = guard or SpendGuard(engine)
    provider_batch_id = checked_id(provider_batch_id, "provider batch id")
    with _job_lock(engine, job_id) as locked:
        if not locked:
            return "busy"
        with Session(engine, expire_on_commit=False) as session:
            job = session.get(LLMBatchJob, job_id)
            if job is None:
                raise KeyError(f"no batch job {job_id}")
            session.expunge(job)
            expected = set(
                session.scalars(
                    select(LLMBatchRequest.custom_id).where(LLMBatchRequest.job_id == job_id)
                )
            )
            taken = session.scalar(
                select(LLMBatchJob.id).where(LLMBatchJob.provider_batch_id == provider_batch_id)
            )
        if job.provider_batch_id:
            raise ValueError(
                f"batch job {job_id} already has provider batch {job.provider_batch_id}"
            )
        if job.status not in ("prepared", "failed") or _job_meta(job).get("settled_at_estimate"):
            raise ValueError(f"batch job {job_id} is {job.status}; only unsent jobs can adopt")
        if taken is not None:
            raise ValueError(f"provider batch {provider_batch_id} belongs to job {taken}")
        if not _all_reservations_open(engine, job_id):
            raise ValueError(
                f"batch job {job_id}: its reservations were already released or closed; adopting "
                "it would ingest a paid batch at $0"
            )
        api = provider_for_job(job, transport=transport)
        adapter = adapter_for(api)
        # Once adopted (submitted), the job's billing stop note is no longer found by account
        # recovery: a stop its create noted but could not write is written first.
        _recover_noted_stop(job, guard)
        with adapter.pinned(), adapter.client() as client:
            batch = adapter.retrieve(client, provider_batch_id, guard)
            if batch.id != provider_batch_id:
                raise MalformedProviderReply("the provider returned a different batch id")
            found = adapter.request_custom_ids(
                client, batch, guard, saved=BatchResultFiles(job, frozenset(expected))
            )
        if found is not None:
            if found != expected:
                raise ProviderError(
                    f"provider batch {provider_batch_id} is not job {job_id}: its request "
                    f"custom_ids do not match ({len(found)} vs {len(expected)} expected)"
                )
            verified = True
        else:
            if batch.request_total is not None and batch.request_total != len(expected):
                raise ProviderError(
                    f"provider batch {provider_batch_id} has {batch.request_total} requests; "
                    f"job {job_id} has {len(expected)}"
                )
            verified = False
        # One transaction: a crash can never leave an adopted job without its verification
        # state (an unverified adoption must be checked before anything is ingested or released).
        _record_submitted(
            engine, job_id, batch, adopted_by_owner=True, adoption_unverified=not verified
        )
        return "adopted" if verified else "adopted (verified when the batch ends)"


def list_batches(engine: Engine, *, limit: int = 50) -> list[BatchJobSummary]:
    with Session(engine) as session:
        jobs = list(
            session.scalars(
                select(LLMBatchJob).order_by(LLMBatchJob.created_at.desc()).limit(limit)
            )
        )
        out = []
        for job in jobs:
            counts: dict[str, int] = {}
            settled = Decimal(0)
            for req in session.scalars(
                select(LLMBatchRequest).where(LLMBatchRequest.job_id == job.id)
            ):
                counts[req.status] = counts.get(req.status, 0) + 1
                settled += Decimal(req.usd or 0)
            out.append(
                BatchJobSummary(
                    job_id=job.id,
                    seat=job.seat,
                    provider=job.provider,
                    model=job.model,
                    status=job.status,
                    provider_batch_id=job.provider_batch_id,
                    provider_status=str(
                        ((job.provider_status or {}).get("provider") or {}).get("status")
                        or ((job.provider_status or {}).get("provider") or {}).get(
                            "processing_status"
                        )
                        or ""
                    ),
                    request_count=job.request_count,
                    reserved_usd=Decimal(job.reserved_usd or 0),
                    settled_usd=settled,
                    created_at=job.created_at,
                    submitted_at=job.submitted_at,
                    ingested_at=job.ingested_at,
                    requests_by_status=counts,
                )
            )
        return out
