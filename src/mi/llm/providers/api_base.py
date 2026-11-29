"""Shared machinery for paid HTTP API providers (Q9b).

Every API call is:

1. rendered cache-first: a static prefix (task, instructions, output contract with the
   document-group schema generalized to drop per-group document ids, injection notice)
   followed by the documents, so providers can reuse the cached prefix across groups;
2. reserved in the USD ledger (fail closed: no price, no budget, blocked account or a seat
   cap refuses the call before any network I/O);
3. sent with the API key from ``<MI_DATA_ROOT>/secrets/<key_file>`` (never logged);
4. settled from the provider's usage (or released when the provider did not bill), with every
   reasoning/thinking artifact the provider returned kept verbatim for the call log. Usage is
   read independently of the reply: a reply whose usage counters are missing or unusable is
   used all the same, and charged its full reservation. A reply's metadata (the model that
   served it, its id, why it stopped) is kept only as text MI can store: anything else is
   unknown, so it can never stop the reply from being recorded, settled or replayed.

An answer is kept the moment it arrives, before any bookkeeping can fail, and every failure
after the reservation is archived with it: a charge MI decided, a release of a request that was
never sent or that the provider rejected, and a billing stop are noted in the archived attempt
before the ledger write, so a settlement, release or block that cannot be written is recovered
from that record. A request is sent once it is handed to the HTTP client: an interrupt or error
before that (e.g. while the dispatch lock is taken) releases it. An error answer's outcome
follows its status and is noted before its body is decoded (as the HTTP client parses JSON) or
redacted for display, so no body can keep it from being written. A billing stop is classified
from the status and the error object before the body's text, which is read best effort (as
UTF-8 when the answer's charset names a codec that cannot decode it). Every paid call recovers
its account that way before it reserves, and the dispatch lock refuses to send while another
attempt's archived billing stop is unwritten, so a provider's billing stop covers all of its
routes even when its block could not be written. An interrupt arriving with the answer (the
night window's ``WindowExpired`` as the dispatch lock closes) stops the worker only after the
answer is settled from its usage and recorded for replay.

Subclasses implement :meth:`build_body`, :meth:`parse_reply` and the error classification.
Calls here are synchronous. Provider Batch API delivery (``mi.llm.batch_api``, Q9d) sends the
same request bodies as batch request lines and parses their results with :meth:`parse_reply`.
"""

from __future__ import annotations

import abc
import copy
import dataclasses
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, ClassVar

import httpx

from mi.llm import context as call_context
from mi.llm.billing import billing_account
from mi.llm.endpoints import validate_base_url
from mi.llm.failures import failure_error
from mi.llm.pricing import RESERVE_OVERHEAD_TOKENS, estimate_input_tokens
from mi.llm.prompt import INJECTION_WARNING, canonical_json, render_documents
from mi.llm.providers.base import Provider
from mi.llm.secrets import load_api_key, redact, safe_metadata
from mi.llm.spend import Reservation, SpendGuard
from mi.llm.types import (
    AuthExpired,
    BillingExhausted,
    BudgetExceeded,
    Document,
    LLMError,
    LLMTimeout,
    NotConfigured,
    ProviderError,
    QuotaExceeded,
    RawResponse,
    error_text,
)
from mi.llm.usage import TokenUsage, billing_usage
from mi.llm.validate import normalize_reply_text

DEFAULT_MAX_OUTPUT_TOKENS = 16000
# A billing or insufficient-quota error stops the provider for the month (also on HTTP 402).
_BILLING_MARKERS = (
    "insufficient_quota",
    "billing_error",
    "credit balance is too low",
    "exceeded your current quota",
    "insufficient balance",
)
OUTPUT_CONTRACT = (
    "OUTPUT: reply with exactly one JSON value that validates against the JSON Schema below. "
    "No prose, no Markdown code fences."
)
_BATCH_ID_PREFIX = "mi.llm.batch/1:"
# JSON Schema keywords structured-output APIs reject; MI still validates them client-side.
_UNSUPPORTED_KEYWORDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minProperties",
        "maxProperties",
        "$id",
        "$schema",
        "title",
        "default",
        "examples",
    }
)


def static_schema(json_schema: Mapping[str, Any]) -> dict[str, Any]:
    """The schema shown in the cacheable prefix: a batch schema without its per-batch document
    ids and result count (MI still validates the exact batch schema client-side)."""
    schema = copy.deepcopy(dict(json_schema))
    if str(schema.get("$id", "")).startswith(_BATCH_ID_PREFIX):
        results = schema.get("properties", {}).get("results", {})
        results.pop("minItems", None)
        results.pop("maxItems", None)
        doc_id = results.get("items", {}).get("properties", {}).get("doc_id", {})
        doc_id.pop("enum", None)
    return schema


def structured_output_schema(json_schema: Mapping[str, Any]) -> dict[str, Any]:
    """``static_schema`` stripped of keywords that provider structured outputs reject, with
    ``additionalProperties: false`` on every object (required by both APIs)."""

    def walk(node: Any, *, in_map: bool = False) -> Any:
        if isinstance(node, Mapping):
            if in_map:  # property names map to subschemas
                return {k: walk(v) for k, v in node.items()}
            out: dict[str, Any] = {}
            for key, value in node.items():
                if key in _UNSUPPORTED_KEYWORDS:
                    continue
                if key in ("properties", "$defs", "definitions", "patternProperties"):
                    out[key] = walk(value, in_map=True)
                elif key in ("enum", "const"):
                    out[key] = value
                else:
                    out[key] = walk(value)
            if out.get("type") == "object" or "properties" in out:
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(static_schema(json_schema))


def static_prefix(
    task: str, prompt: str, json_schema: Mapping[str, Any], *, documents: bool = True
) -> str:
    """The cacheable part of a request: identical for every document group of a (task, prompt,
    schema); with ``documents``, it ends with the injection notice."""
    prefix_parts = [
        f"TASK: {task}",
        "",
        "INSTRUCTIONS:",
        prompt.strip(),
        "",
        OUTPUT_CONTRACT,
        "<json_schema>",
        canonical_json(static_schema(json_schema)),
        "</json_schema>",
    ]
    if documents:
        prefix_parts += ["", INJECTION_WARNING]
    return "\n".join(prefix_parts) + "\n\n"


def documents_suffix_tail(json_schema: Mapping[str, Any], ids: Sequence[str]) -> str:
    """What follows the rendered documents: a group schema lists the request's document ids."""
    tail = ""
    if str(json_schema.get("$id", "")).startswith(_BATCH_ID_PREFIX):
        tail = (
            f"\n\nDOCUMENT IDS IN THIS REQUEST: {json.dumps(list(ids), ensure_ascii=False)}. "
            "Return exactly one result per document id listed here."
        )
    return tail + "\n"


def render_cacheable(
    task: str, prompt: str, json_schema: Mapping[str, Any], documents: Sequence[Document]
) -> tuple[str, str]:
    """``(static_prefix, documents_suffix)``: everything that is identical for every group of a
    (task, prompt, schema) first, then the documents and their ids."""
    prefix = static_prefix(task, prompt, json_schema, documents=bool(documents))
    if not documents:
        return prefix, ""
    suffix = render_documents(documents)
    return prefix, suffix + documents_suffix_tail(json_schema, [d.id for d in documents])


@dataclass(frozen=True)
class ParsedReply:
    """A provider reply body, normalized. Its usage is read separately
    (``mi.llm.usage.billing_usage``): counters that cannot be read never make a reply
    unusable. An adapter passes ``resolved_model``, ``provider_request_id`` and ``stop_reason``
    as the reply has them; :func:`_redacted` keeps each only as usable text
    (``mi.llm.secrets.safe_metadata``), so metadata that is not text never makes a reply
    unusable either."""

    text: str
    resolved_model: str | None = None
    provider_request_id: str | None = None
    reasoning: tuple[Mapping[str, Any], ...] = ()
    stop_reason: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class _Dispatch:
    """Whether a call's request has been handed to the HTTP client. Until then nothing can reach
    the provider: a call stopped before it is a request that was never sent (released, never
    charged); one stopped after it may have been billed."""

    began: bool = False


class APIProvider(Provider):
    """A paid HTTP API behind the USD money guard, billed to one budget ``account``.

    A first-party provider (``first_party``) is one billing identity: every route of it bills to
    its own account at its priced endpoint (``mi.llm.billing``). The generic ``openai_compat``
    route bills to the account it names."""

    modes: ClassVar[tuple[str, ...]] = ("api",)
    account: ClassVar[str]
    default_key_file: ClassVar[str]
    default_base_url: ClassVar[str]

    _static_prefix: str = ""
    usage_kind: ClassVar[str] = "chat"  # which usage counters prove a reply was billed
    # One billing identity, its own account, priced at its default endpoint (False: generic).
    first_party: ClassVar[bool] = True

    def __init__(self, model: str, mode: str | None = None, **kwargs: Any) -> None:
        super().__init__(model, mode, **kwargs)
        billing_account(type(self), self.options, self.label)  # refuses a split billing identity

    # --- configuration ---------------------------------------------------------------------

    @property
    def key_file(self) -> str:
        return str(self.options.get("key_file") or self.default_key_file)

    @property
    def base_url(self) -> str:
        return str(self.options.get("base_url") or self.default_base_url).strip().rstrip("/")

    @property
    def billing_account(self) -> str:
        """The budget account this route bills to (``mi.llm.billing.billing_account``)."""
        return billing_account(type(self), self.options, self.label)

    @property
    def effort(self) -> str | None:
        value = self.options.get("effort")
        return str(value) if value else None

    @property
    def max_output_tokens(self) -> int:
        value = int(self.options.get("max_output_tokens") or DEFAULT_MAX_OUTPUT_TOKENS)
        if value <= 0:
            raise ValueError("max_output_tokens must be > 0")
        return value

    @property
    def structured_output(self) -> bool:
        return bool(self.options.get("structured_output", True))

    @property
    def backend(self) -> tuple[str, ...]:
        return (*super().backend, self.base_url, self.key_file)

    def api_key(self) -> str:
        """The key, after checking the billing identity (again: options may have changed since
        construction) and endpoint security."""
        billing_account(type(self), self.options, self.label)
        if not self.base_url:
            raise NotConfigured(f"{self.name}: no base_url (a generic route names its endpoint)")
        try:
            validate_base_url(self.base_url)
        except ValueError as exc:
            raise NotConfigured(f"{self.name}: {exc}") from None
        return load_api_key(self.key_file)

    def check_configured(self) -> None:
        self.api_key()
        if not call_context.current().paid:
            raise NotConfigured(f"{self.name}: paid API calls are not allowed on this path")
        if call_context.current().engine is None:
            raise NotConfigured(
                f"{self.name}: paid API calls need the cost ledger; run them through a seat "
                "runner (mi annotate run / mi eval bakeoff) with MI_PG_DSN set"
            )

    def probe(self) -> str:
        """Preflight. Inside a seat runner (ledger bound, paid calls allowed) this is the usual
        tiny real call, reserved and settled like any other. Elsewhere (``mi llm preflight``,
        interactive paths) it is a local readiness check that sends nothing: key file, a price
        and a non-zero budget; auth problems then surface on the first real call, which fails
        over."""
        ctx = call_context.current()
        if ctx.engine is not None and ctx.paid:
            return super().probe()
        from mi.llm.pricing import PricingError, load_price_table
        from mi.llm.spend import BudgetConfigError, load_budgets

        try:
            self.api_key()
            load_price_table().price(self.billing_account, self.model)
            if load_budgets().monthly(self.billing_account) <= 0:
                return "NOT_CONFIGURED"
        except (NotConfigured, PricingError, BudgetConfigError):
            return "NOT_CONFIGURED"
        return "OK"

    # --- prompt layout ---------------------------------------------------------------------

    def render(
        self, task: str, prompt: str, json_schema: Mapping[str, Any], docs: Sequence[Document]
    ) -> str:
        prefix, suffix = render_cacheable(task, prompt, json_schema, docs)
        self._static_prefix = prefix
        return prefix + suffix

    def split_prompt(self, prompt_text: str) -> tuple[str, str]:
        """``(cacheable prefix, rest)`` of a rendered (possibly repair-extended) prompt."""
        prefix = self._static_prefix
        if prefix and prompt_text.startswith(prefix):
            return prefix, prompt_text[len(prefix) :]
        return "", prompt_text

    def cache_key(self, prefix: str, json_schema: Mapping[str, Any]) -> str:
        """Stable per (task prompt prefix, schema version): ``mi:<sha16 of prefix>:<schema>``."""
        from mi.llm.prompt import schema_version

        digest = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]
        return f"mi:{digest}:{schema_version(static_schema(json_schema))}"[:64]

    # --- provider specifics ----------------------------------------------------------------

    @abc.abstractmethod
    def sync_url(self) -> str: ...

    @abc.abstractmethod
    def headers(self, api_key: str) -> dict[str, str]: ...

    @abc.abstractmethod
    def build_body(self, prompt_text: str, json_schema: Mapping[str, Any]) -> dict[str, Any]:
        """The request body for ``prompt_text`` (before redaction, see :meth:`request_body`)."""

    @abc.abstractmethod
    def reasoning_settings(self) -> dict[str, Any]:
        """The reasoning/thinking/effort parameters this provider sends (for the call log)."""

    @abc.abstractmethod
    def parse_reply(self, payload: Mapping[str, Any]) -> ParsedReply:
        """Normalize a successful reply body."""

    def is_billing_error(
        self, status_code: int, payload: Mapping[str, Any], text: Callable[[], str]
    ) -> bool:
        """True for insufficient-quota / billing errors that stop the account for the period: an
        HTTP 402, or a billing code, type or message in the error object (``payload``, decoded
        from the response bytes as the HTTP client parses JSON, whatever its Unicode encoding),
        else in the body text. The text is read (``text()``) only when the status and the error
        object do not classify the error, so a body whose text does not decode never hides a
        structured billing stop."""
        if status_code == 402:
            return True
        fields = _error_fields(payload)
        if any(marker in fields for marker in _BILLING_MARKERS):
            return True
        body = text().lower()
        return any(marker in body for marker in _BILLING_MARKERS)

    # --- the call --------------------------------------------------------------------------

    def _client(self) -> httpx.Client:
        transport = self.options.get("transport")  # tests inject httpx.MockTransport
        return httpx.Client(timeout=self.timeout_s, transport=transport, trust_env=False)

    def estimate(self, body: Mapping[str, Any]) -> TokenUsage:
        """Upper-bound pre-call estimate: one token per byte of the serialized body, all priced
        as cache writes (the most expensive input kind), plus the maximum output."""
        return TokenUsage(
            cache_write=estimate_input_tokens(json.dumps(body, ensure_ascii=False))
            + RESERVE_OVERHEAD_TOKENS,  # text the provider adds (e.g. structured-output prompt)
            output=self.max_output_tokens,
        )

    def request_body(self, prompt_text: str, json_schema: Mapping[str, Any]) -> Mapping[str, Any]:
        """The exact body sent (and logged) for one call."""
        return redact(self.build_body(prompt_text, json_schema))

    def _call(self, prompt_text: str, json_schema: Mapping[str, Any]) -> RawResponse:
        ctx = call_context.current()
        if ctx.engine is None:  # check_configured ran, but never spend without a ledger
            raise NotConfigured(f"{self.name}: no database engine bound for the cost ledger")
        key = self.api_key()
        # Redacted before sending: a key-shaped string (e.g. echoed back by a provider into a
        # repair prompt) never leaves MI, and what is logged is exactly what was sent.
        body = self.request_body(prompt_text, json_schema)
        settings = self.reasoning_settings()
        url = self.sync_url()
        raw: dict[str, Any] = {
            "url": url,
            "request_body": redact(body),
            "reasoning_settings": settings,
        }
        guard = SpendGuard(ctx.engine)
        # The provider's billing stop covers every route of its account: one that a failed ledger
        # write left only in the call log is written now, before this route reserves (outside any
        # transaction: writing it takes the account's exclusive lock). The dispatch lock re-checks
        # the archive, for a stop archived after this point.
        guard.recover_account(self.billing_account)
        reservation = guard.reserve(
            account=self.billing_account,
            provider=self.name,
            model=self.model,
            estimate=self.estimate(body),
            seat=ctx.seat,
            run_id=ctx.run_id,
            seat_weekly_usd_cap=ctx.seat_weekly_usd_cap,
            call_id=ctx.call_id,
            request_id=ctx.request_id,
            documents=ctx.request_documents,
        )
        raw["reservation_id"] = str(reservation.id)
        try:
            return self._exchange(guard, reservation, key, url, body, settings, raw)
        except BaseException as exc:
            # Whatever fails once the call is reserved, bookkeeping included (a billing block, a
            # settlement or a release that cannot be written), the attempt is archived with what
            # was sent and received; recovery settles the reservation from that record.
            _with_raw(exc, raw)
            raise

    def _exchange(
        self,
        guard: SpendGuard,
        reservation: Reservation,
        key: str,
        url: str,
        body: Mapping[str, Any],
        settings: Mapping[str, Any],
        raw: dict[str, Any],
    ) -> RawResponse:
        """Send the reserved request and turn the provider's answer into a RawResponse.

        A request that was never sent is released, and noted as ``released`` before the ledger
        write, so recovery releases it (never charges it) when that write fails. It is sent once
        it is handed to the HTTP client (``_Dispatch``): one stopped before that, e.g. while the
        dispatch lock is taken, was never sent."""
        dispatch = _Dispatch()
        try:
            resp, billed_at, exit_error = self._send(
                guard, reservation, url, body, key, raw, dispatch
            )
        except BudgetExceeded as exc:
            # Refused by the dispatch lock's billing-stop check: nothing was sent.
            raw["released"] = "billing stop before dispatch"
            guard.release(reservation, raw["released"])
            _with_raw(exc, raw)
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            # Never connected: nothing reached the provider, nothing can be billed.
            raw["released"] = f"not sent: {type(exc).__name__}"
            guard.release(reservation, raw["released"])
            raise _with_raw(ProviderError(redact(f"{self.name}: {exc}")), raw) from None
        except httpx.TimeoutException:
            # The provider may have billed a call we never saw: charge the estimate (fail closed).
            _settled(raw, guard, reservation, self.estimate(body), ambiguous=True)
            raise _with_raw(
                LLMTimeout(f"{self.name}: timed out after {self.timeout_s:g}s"), raw
            ) from None
        except httpx.HTTPError as exc:
            # Failed after the request may have been sent (read/write/protocol error): the
            # provider may have billed it, so charge the estimate (fail closed).
            _settled(raw, guard, reservation, self.estimate(body), ambiguous=True)
            raise _with_raw(ProviderError(redact(f"{self.name}: {exc}")), raw) from None
        except BaseException as exc:
            # Stopped without an answer (e.g. the night window's WindowExpired, a
            # KeyboardInterrupt, or the database failing as the dispatch lock is taken), in the
            # reserved recovery time. Before the request was handed to the HTTP client nothing
            # was sent, so it is released; after that the provider may have billed it, so it is
            # charged its reservation. Either is noted before its ledger write, which recovery
            # redoes from the archived attempt if it fails; the original exception propagates.
            from mi.ops.window import checkpoint_work

            with checkpoint_work():
                try:
                    if dispatch.began:
                        _settled(raw, guard, reservation, self.estimate(body), ambiguous=True)
                    else:
                        raw["released"] = f"not sent: {type(exc).__name__}"
                        guard.release(reservation, raw["released"])
                except Exception as error:
                    raise _with_raw(exc, raw) from error
            _with_raw(exc, raw)
            raise
        if exit_error is not None:
            # The provider answered before noting the answer, leaving the dispatch lock or the
            # HTTP client failed (e.g. the lock's read-only transaction could not commit): the
            # answer stands.
            raw["dispatch_error"] = redact(
                f"{type(exit_error).__name__}: {error_text(exit_error)}"
            )[:2000]
            if not isinstance(exit_error, Exception):
                # An interrupt (e.g. the night window's WindowExpired) as the answer arrived: the
                # answer is noted and used like any other, in the reserved recovery time. An
                # answer that completes the call goes back with the interrupt, which
                # Provider.complete raises once the call is recorded (replayable) and settled
                # from its usage; otherwise the interrupt stops the worker as soon as the
                # answer's bookkeeping is done.
                from mi.ops.window import checkpoint_work

                with checkpoint_work():
                    try:
                        billed_at = _captured(guard, resp, billed_at, raw)
                        answered = self._answered(
                            guard, reservation, resp, billed_at, body, settings, raw
                        )
                    except Exception as exc:
                        raise _with_raw(exit_error, raw) from exc
                return dataclasses.replace(answered, interrupt=exit_error)
        billed_at = _captured(guard, resp, billed_at, raw)
        return self._answered(guard, reservation, resp, billed_at, body, settings, raw)

    def _answered(
        self,
        guard: SpendGuard,
        reservation: Reservation,
        resp: httpx.Response,
        billed_at: datetime,
        body: Mapping[str, Any],
        settings: Mapping[str, Any],
        raw: dict[str, Any],
    ) -> RawResponse:
        """Turn the provider's answer into a RawResponse (or raise its error), with its ledger
        bookkeeping."""
        header_id = raw.get("provider_request_id")
        if resp.status_code >= 400:
            raise self._http_error(resp, raw, guard, reservation, body, billed_at)
        try:
            payload = resp.json(parse_int=_json_int)
            if not isinstance(payload, Mapping):
                raise TypeError("reply body is not a JSON object")
            reply = _redacted(self.parse_reply(payload))
        except (
            json.JSONDecodeError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            AttributeError,
            RecursionError,  # nested too deep for the decoder
        ):
            _settled(
                raw, guard, reservation, self.estimate(body), ambiguous=True, billed_at=billed_at
            )
            raise _with_raw(ProviderError(f"{self.name}: unexpected response body"), raw) from None
        request_id = reply.provider_request_id or header_id
        safe_request_id = redact(request_id) if request_id else None
        # Usage is read on its own, never as part of the reply: counters that are missing or
        # unusable (e.g. 1e1000, which JSON decodes as an infinite float) are unavailable
        # telemetry. The provider still billed the call: the reply is used all the same and
        # charged the full reservation.
        usage = billing_usage(self.usage_kind, payload.get("usage"))
        ambiguous = usage is None
        billed = self.estimate(body) if usage is None else usage
        if reply.stop_reason == "refusal":  # billed, and never repaired
            # Noted before the settlement, which can fail: the archived attempt keeps the reply.
            raw.update(
                stop_reason=reply.stop_reason,
                resolved_model=reply.resolved_model,
                provider_request_id=request_id,
                reasoning=list(reply.reasoning),
                **dict(reply.extra),
            )
            _settled(
                raw,
                guard,
                reservation,
                billed,
                provider_request_id=safe_request_id,
                ambiguous=ambiguous,
                billed_at=billed_at,
            )
            raise _with_raw(ProviderError(f"{self.name}: the model refused the request"), raw)
        # Settled only after the call record (with the reply) is written: a crash in between
        # leaves a recoverable reply and an open reservation (closed conservatively later),
        # never a paid reply that nobody recorded.
        price = guard.price(reservation.account, reservation.model)
        usd = reservation.usd if ambiguous else price.cost(billed)
        raw["billed_at"] = billed_at.isoformat()

        def finalize() -> None:
            guard.settle(
                reservation,
                billed,
                provider_request_id=safe_request_id,
                at_reserved=ambiguous,
                price=price,
                price_version=reservation.price_version,
                billed_at=billed_at,
            )

        return RawResponse(
            text=reply.text,
            # The totals the provider reported; unknown (never 0) without usable counters.
            input_tokens=None if usage is None else usage.total_input,
            output_tokens=None if usage is None else usage.output,
            raw={**raw, "stop_reason": reply.stop_reason, **dict(reply.extra)},
            usage=billed,
            resolved_model=reply.resolved_model,
            provider_request_id=request_id,
            reasoning_settings=settings,
            reasoning=reply.reasoning,
            usd=str(usd),
            price_version=guard.prices.version,
            finalize=finalize,
        )

    def _send(
        self,
        guard: SpendGuard,
        reservation: Reservation,
        url: str,
        body: Mapping[str, Any],
        key: str,
        raw: dict[str, Any],
        dispatch: _Dispatch,
    ) -> tuple[httpx.Response, datetime | None, BaseException | None]:
        """POST ``body`` while holding the account's dispatch lock, whose billing-stop check
        covers stops archived by other calls since this one reserved.

        ``dispatch.began`` is set as the request is handed to the HTTP client: an error or
        interrupt before that (opening the client, taking the lock, its checks) leaves a request
        that was never sent. The provider's answer is kept the moment ``post()`` returns, then its
        arrival time (``billed_at``) and what arrived are noted in ``raw``. An error or interrupt
        after that (while noting it, leaving the lock or closing the client) is returned with the
        answer, never raised in its place: the provider answered, and may have billed it. The
        caller finishes noting an answer that was cut short (``_captured``). Errors before an
        answer propagate."""
        resp: httpx.Response | None = None
        billed_at: datetime | None = None
        try:
            with (
                self._client() as client,
                guard.paid_dispatch(self.billing_account, reservation.id),
            ):
                dispatch.began = True  # from here the request may reach the provider
                resp = client.post(url, json=body, headers=self.headers(key))
                billed_at = guard.now()
                raw.update(_received(resp))
        except BaseException as exc:
            if resp is None:
                raise
            return resp, billed_at, exc
        assert resp is not None
        return resp, billed_at, None

    def _http_error(
        self,
        resp: httpx.Response,
        raw: dict[str, Any],
        guard: SpendGuard,
        reservation: Reservation,
        body: Mapping[str, Any],
        billed_at: datetime,
    ) -> LLMError:
        """The error for an error status, after its ledger bookkeeping: a billing stop blocks the
        account, a 5xx is charged its reservation and a 4xx (rejected before inference) is
        released. The outcome follows the status and is noted in ``raw`` first, before the body
        is decoded or shown (which only adds the billing stop and explains the error) and
        before any ledger write, so the archived attempt is the record recovery writes it from
        when the write fails (the next paid call on the account,
        ``SpendGuard.recover_account``, or ``reconcile_stale``): never charged, never left
        unblocked."""
        status = resp.status_code
        estimate = self.estimate(body)
        if status < 500:  # rejected before inference (invalid, unauthorized, limited)
            raw["released"] = f"HTTP {status}"  # never billed: noted before any write
        else:
            # A gateway can answer 5xx after the upstream finished (and billed) the request: its
            # reservation is charged, noted before any write (a billing stop's included).
            _noted_charge(raw, guard, reservation, estimate, ambiguous=True, billed_at=billed_at)
        # Shown as archived (``_received``: decoded as the HTTP client reads it, redacted), cut.
        # Re-encoding exposes an escaped lone surrogate, which the ledger and the call row cannot
        # store: it is replaced (U+FFFD), as in a reply's text.
        detail = f"HTTP {status}: {normalize_reply_text(str(raw.get('body') or ''))[:500]}"
        error: LLMError
        # The status and the error object first; the text only if they do not classify it.
        if self.is_billing_error(status, _error_payload(resp), lambda: _body_text(resp)):
            reason = f"{self.name}: {detail}"
            raw["billing_stop"] = {"reason": reason, "at": billed_at.isoformat()}
            # Committed while the reservation still holds capacity. If this fails or the worker
            # stops here, the reservation remains held until recovery writes both.
            guard.block(self.billing_account, reason, at=billed_at)
            raw["billing_stop"]["blocked"] = True
            error = BillingExhausted(
                f"{self.name}: billing/quota exhausted; account {self.billing_account!r} is "
                f"stopped for this month: {detail}"
            )
        elif status == 429:
            error = QuotaExceeded(f"{self.name}: {detail}")
        elif status in (401, 403):
            error = AuthExpired(f"{self.name}: {detail}")
        else:
            error = failure_error(self.name, detail)
        _with_raw(error, raw)
        if status >= 500:
            _settled(raw, guard, reservation, estimate, ambiguous=True, billed_at=billed_at)
        else:
            guard.release(reservation, raw["released"])
        return error


def _settled(
    raw: dict[str, Any],
    guard: SpendGuard,
    reservation: Reservation,
    usage: TokenUsage,
    *,
    provider_request_id: str | None = None,
    ambiguous: bool = False,
    billed_at: datetime | None = None,
) -> Decimal:
    """Settle ``reservation`` and note what was charged in ``raw`` (the call log lifts
    ``usage``/``usd``/``price_version`` from a failed attempt's ``raw`` too). An ``ambiguous``
    outcome (the provider may have billed an unknown amount) is charged its full reservation.

    The charge (with ``billed_at``, when the answer arrived) is noted before the ledger write:
    if the settlement cannot be written, the archived attempt is the settlement record that
    recovery closes the reservation from (``SpendGuard.reconcile_sync_reply`` and
    ``reconcile_stale``), at this charge and in this billing period."""
    _noted_charge(raw, guard, reservation, usage, ambiguous=ambiguous, billed_at=billed_at)
    usd = guard.settle(
        reservation,
        usage,
        provider_request_id=provider_request_id,
        at_reserved=ambiguous,
        billed_at=billed_at,
    )
    raw["usd"] = str(usd)  # as recorded (a concurrent close may have closed it first)
    return usd


def _noted_charge(
    raw: dict[str, Any],
    guard: SpendGuard,
    reservation: Reservation,
    usage: TokenUsage,
    *,
    ambiguous: bool,
    billed_at: datetime | None,
) -> None:
    """Note in ``raw`` the charge :func:`_settled` writes (``usage``, ``usd``, ``price_version``
    and ``billed_at``), before any ledger write it depends on."""
    charge = (
        reservation.usd
        if ambiguous
        else guard.price(reservation.account, reservation.model).cost(usage)
    )
    raw.update(usage=usage.as_dict(), usd=str(charge), price_version=guard.prices.version)
    if billed_at is not None:
        raw["billed_at"] = billed_at.isoformat()


def _captured(
    guard: SpendGuard, resp: httpx.Response, billed_at: datetime | None, raw: dict[str, Any]
) -> datetime:
    """Finish noting an answer whose noting an error or interrupt cut short (``_send`` keeps the
    answer the moment ``post()`` returns): what arrived (``_received``), and when it arrived,
    else now. Returns ``billed_at``."""
    if "status_code" not in raw:
        raw.update(_received(resp))
    return billed_at if billed_at is not None else guard.now()


def _received(resp: httpx.Response) -> dict[str, Any]:
    """What the call log keeps of a provider's answer as it arrived: status, the raw body and
    the request id header (redacted)."""
    header_id = redact(resp.headers.get("request-id") or resp.headers.get("x-request-id") or "")
    return {
        "status_code": resp.status_code,
        "body": _archived_body(resp),
        "provider_request_id": header_id or None,
    }


def _archived_body(resp: httpx.Response) -> str:
    """The raw reply body for the call log. A JSON body is decoded as the HTTP client parses it
    (``_json_body``), redacted value by value and re-encoded, so a secret cannot survive behind
    JSON escapes or another Unicode encoding; any other body is its text (``_body_text``),
    redacted. Redaction is bounded however deep a body nests (``mi.llm.secrets.redact``), so this
    never raises: the answer is kept whatever its body."""
    payload = _json_body(resp)
    if payload is _NOT_JSON:
        return redact(_body_text(resp))
    return json.dumps(redact(payload), ensure_ascii=False)


def _body_text(resp: httpx.Response) -> str:
    """``resp``'s body as text: as the HTTP client decodes it (``Response.text``: its charset,
    else UTF-8, with replacement characters), else as UTF-8 with replacement characters. A
    charset may name any codec Python knows, and one that does not decode bytes to text
    (``rot_13``, ``zlib``, ``base64``...) raises whatever its error handler: this never does."""
    try:
        return resp.text
    except Exception:  # the charset's codec cannot decode this body to text
        return resp.content.decode("utf-8", errors="replace")


_NOT_JSON = object()


def _json_int(digits: str) -> int | str:
    """A reply body's JSON integer, as an int. One with more digits than Python converts from
    text (``sys.get_int_max_str_digits``) is still valid JSON: it is kept as its digits, so the
    reply decodes and only the field holding it is unusable (a usage counter is then charged
    its reservation). The archived body keeps it verbatim (``_archived_body``)."""
    try:
        return int(digits)
    except ValueError:
        return digits


def _json_body(resp: httpx.Response) -> Any:
    """``resp``'s body decoded as JSON from its bytes, as ``Response.json()`` decodes a reply
    (UTF-8, -16 or -32), or ``_NOT_JSON`` for a body that is not JSON, does not decode or is
    nested too deep to decode."""
    try:
        return json.loads(resp.content)
    except (ValueError, RecursionError):  # UnicodeDecodeError is a ValueError
        return _NOT_JSON


def _error_payload(resp: httpx.Response) -> dict[str, Any]:
    """An error reply's JSON object, best effort (``_json_body``). A body that is not one (an
    HTML or binary error page, bytes that do not decode, nesting too deep to decode) is
    classified from its status and text alone: parsing it never stops the outcome (the release,
    the 5xx charge, the billing stop) from being noted and written."""
    payload = _json_body(resp)
    return payload if isinstance(payload, dict) else {}


def _error_fields(payload: Mapping[str, Any]) -> str:
    """The code, type and message of an error object, lower-cased: OpenAI and DeepSeek
    ``{"error": {"code", "type", "message"}}``, Anthropic ``{"type": "error", "error": {"type",
    "message"}}``, or an ``error`` string."""
    fields: list[str] = []
    for part in (payload, payload.get("error")):
        if isinstance(part, str):
            fields.append(part)
        elif isinstance(part, Mapping):
            fields += [v for k in ("code", "type", "message") if isinstance(v := part.get(k), str)]
    return "\n".join(fields).lower()


def _redacted(reply: ParsedReply) -> ParsedReply:
    """Everything a provider returned is untrusted: its metadata is kept only as usable text
    (``mi.llm.secrets.safe_metadata``: a JSON object, list, number or boolean is unknown, like
    metadata the provider did not send, and the raw body in the call log keeps it) and secrets
    are scrubbed before it reaches provenance, append-only tables, settlement or exceptions."""
    return dataclasses.replace(
        reply,
        text=redact(reply.text),
        resolved_model=safe_metadata(reply.resolved_model),
        provider_request_id=safe_metadata(reply.provider_request_id),
        stop_reason=safe_metadata(reply.stop_reason),
        reasoning=tuple(redact(dict(r)) for r in reply.reasoning),
        extra=redact(dict(reply.extra)),
    )


def _with_raw[E: BaseException](error: E, raw: dict[str, Any]) -> E:
    """Attach what was sent and received, for the call log of the failed attempt."""
    error.raw = raw  # type: ignore[attr-defined]
    return error
