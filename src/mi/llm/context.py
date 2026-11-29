"""Per-call context for paid seats: who is spending, under which run, against which caps (Q9b).

Callers that run seats (the annotation panel runner, ``mi eval bakeoff``) wrap their
provider calls in :func:`call_context`. API providers refuse to spend without a
bound database engine (the cost ledger is mandatory); CLI calls use the engine, when bound,
only to add call-log metadata rows.
"""

from __future__ import annotations

import contextlib
import re
import uuid
from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any

from sqlalchemy import Engine

from mi.llm.delivery import check_delivery


@dataclass(frozen=True)
class CallContext:
    engine: Engine | None = None
    seat: str | None = None
    # The storage seat revision (cell identity) the caller will store results under.
    seat_revision: str | None = None
    run_id: str | None = None
    # The invocation's call ID, bound by Provider.complete before any paid dispatch.
    call_id: uuid.UUID | None = None
    # Bound with call_id: the logical request (shared by repair attempts) and the references
    # of exactly its documents, which the cost reservation records before dispatch.
    request_id: str | None = None
    request_documents: tuple[Mapping[str, Any], ...] = ()
    delivery: str = "sync"
    # Per-seat weekly USD cap; None = no seat-level USD cap (provider budgets still apply).
    seat_weekly_usd_cap: Decimal | None = None
    # Exact stored documents behind a call: {doc id -> {"content_version", "text_sha256"}}.
    document_refs: dict[str, dict[str, Any]] | None = None
    # False on interactive paths (briefs, Telegram): CLI calls are logged, paid API calls are
    # refused (paid seats are heavy work that runs in the night window).
    paid: bool = True
    # Q11a. A cap on schema repairs for the calls made inside the block (the provider's own
    # ``max_repairs`` when None; never raised above it): a bounded follow-up call such as the
    # annotation quote re-ask is one paid request, never three.
    max_repairs: int | None = None
    # Q11a. A regular expression over validation errors (``"<path>: <message>"``) that a caller
    # validates itself, per item: when every error of a reply matches, the reply is accepted as
    # is (logged ``OK`` with its ``validation_errors`` and ``tolerated_validation_errors``)
    # instead of being repaired. The annotation runner uses it for per-document results, which
    # its per-entity validator salvages or discards one document at a time.
    tolerated_errors: str | None = None
    # Q11a. Caller data archived with every call record of the block (``caller``), e.g. the
    # selection snapshot sync recovery restores with a replayed annotation.
    caller_metadata: Mapping[str, Any] | None = None


_current: ContextVar[CallContext] = ContextVar("mi_llm_call_context", default=CallContext())  # noqa: B039


def current() -> CallContext:
    return _current.get()


@contextlib.contextmanager
def call_context(**changes: Any) -> Iterator[CallContext]:
    """Bind fields of :class:`CallContext` for the calls made inside the block."""
    if "delivery" in changes:  # direct calls are synchronous (batch runs via panel seats)
        check_delivery(changes["delivery"], "call context")
    if "seat_weekly_usd_cap" in changes and changes["seat_weekly_usd_cap"] is not None:
        changes["seat_weekly_usd_cap"] = Decimal(str(changes["seat_weekly_usd_cap"]))
    repairs = changes.get("max_repairs")
    if repairs is not None and (
        isinstance(repairs, bool) or not isinstance(repairs, int) or repairs < 0
    ):
        raise ValueError("max_repairs must be an integer >= 0")
    if changes.get("tolerated_errors") is not None:
        re.compile(changes["tolerated_errors"])  # fail before any call, not inside one
    ctx = replace(_current.get(), **changes)
    token = _current.set(ctx)
    try:
        yield ctx
    finally:
        _current.reset(token)
