"""Result, provenance, document and error types shared by every provider."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from mi.llm.usage import CLIUsage, TokenUsage


class LLMError(Exception):
    """Base class for every error raised by `mi.llm`."""


class NotConfigured(LLMError):
    """The provider is not usable here (missing CLI, missing key, stub adapter)."""


class ProviderUnavailable(LLMError):
    """A provider failed in a way that should move the router to the next provider."""

    status = "ERROR"


class QuotaExceeded(ProviderUnavailable):
    """Usage limit, rate limit, HTTP 429 or a "resets in ..." message."""

    status = "QUOTA"


class BudgetExceeded(QuotaExceeded):
    """A USD budget, a seat cap or a missing price refuses the call before it is sent (Q9b)."""

    status = "BUDGET"


class BillingExhausted(QuotaExceeded):
    """The provider reported insufficient quota / billing; the account stops for the period."""

    status = "BILLING"


class AuthExpired(ProviderUnavailable):
    """Login missing or expired, or the API key was rejected."""

    status = "AUTH_EXPIRED"


class ProviderError(LLMError):
    """The provider call failed for another reason (crash, bad output envelope)."""


class LLMTimeout(ProviderError):
    """The provider subprocess or HTTP call exceeded its timeout."""


class SandboxError(ProviderError):
    """A CLI's confinement could not be set up or torn down safely (a symlink planted in its
    state, a workspace that could not be removed, processes that could not be stopped)."""


class SchemaValidationError(LLMError):
    """The output still failed JSON-schema validation after every repair retry."""

    def __init__(self, message: str, *, errors: list[str], last_text: str) -> None:
        super().__init__(message)
        self.errors = errors
        self.last_text = last_text


def error_text(exc: BaseException) -> str:
    """The message of `exc` and its notes, such as a workspace that could not be removed."""
    return "\n".join([str(exc), *getattr(exc, "__notes__", ())])


class AllProvidersFailed(LLMError):
    """Every route entry for a task was skipped or failed over."""

    def __init__(self, task: str, failures: list[tuple[str, str]]) -> None:
        detail = "; ".join(f"{who}: {why}" for who, why in failures)
        super().__init__(f"all providers failed for task {task!r}: {detail}")
        self.task = task
        self.failures = failures


@dataclass(frozen=True)
class Document:
    """A document handed to the model as data. `id` must be unique within a call."""

    id: str
    text: str
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.id).strip():
            raise ValueError("document id must be non-empty")
        object.__setattr__(self, "id", str(self.id))
        object.__setattr__(self, "meta", MappingProxyType(dict(self.meta)))

    @classmethod
    def coerce(cls, value: Document | Mapping[str, Any]) -> Document:
        if isinstance(value, Document):
            return value
        meta = {k: v for k, v in value.items() if k not in ("id", "text", "meta")}
        meta.update(value.get("meta") or {})
        return cls(id=value["id"], text=value["text"], meta=meta)


@dataclass(frozen=True)
class Provenance:
    """Immutable record of where an output came from."""

    task: str
    provider: str
    mode: str
    model: str
    prompt_sha: str
    schema_version: str
    latency_ms: int
    request_id: str
    created_at: str
    attempts: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Q9b: per-kind usage, USD cost and call-log ids (all attempts of this request). A kind a
    # CLI does not report is None.
    usage: Mapping[str, int | None] | None = None
    usd: str | None = None
    price_version: str | None = None
    resolved_model: str | None = None
    call_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class LLMResult:
    """Schema-valid output plus its provenance."""

    data: Any
    text: str
    provenance: Provenance


@dataclass(frozen=True)
class RawResponse:
    """What one provider invocation returned, before schema validation.

    Q9b fields (all optional): ``usage`` by token kind (an API provider's billed
    :class:`TokenUsage`, or the :class:`CLIUsage` counts a CLI printed), ``resolved_model``
    as reported by the provider, the provider's ``provider_request_id`` (a CLI's id of the
    invocation), the reasoning/thinking settings actually sent, every reasoning artifact the
    provider returned (verbatim, including encrypted/redacted blocks), and the USD cost
    already settled for this call by the API provider.
    """

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)
    usage: TokenUsage | CLIUsage | None = None
    resolved_model: str | None = None
    provider_request_id: str | None = None
    reasoning_settings: Mapping[str, Any] = field(default_factory=dict)
    reasoning: tuple[Mapping[str, Any], ...] = ()
    usd: str | None = None
    price_version: str | None = None
    # Q9b: called by Provider.complete once the call record is written (API settlement).
    finalize: Callable[[], Any] | None = field(default=None, compare=False, repr=False)
    # Q9b: an interrupt (the night window's WindowExpired) that arrived with this answer.
    # Provider.complete records and settles the answer first, then raises it.
    interrupt: BaseException | None = field(default=None, compare=False, repr=False)
