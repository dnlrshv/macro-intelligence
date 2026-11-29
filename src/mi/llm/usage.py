"""Token usage by kind, as providers bill it (Q9b)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

TOKEN_KINDS = ("input", "cache_read", "cache_write", "output", "reasoning")


@dataclass(frozen=True)
class TokenUsage:
    """Billable tokens of one call.

    ``input`` counts only uncached input tokens. ``cache_read`` and ``cache_write`` are the
    cached-prefix tokens read from or written to the provider's prompt cache. ``output``
    includes ``reasoning`` (both OpenAI and Anthropic bill reasoning/thinking as output);
    ``reasoning`` is recorded separately for analysis only and never priced twice.
    """

    input: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0
    reasoning: int = 0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"token count {f.name} must be a non-negative int, got {value!r}")

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(**{k: getattr(self, k) + getattr(other, k) for k in TOKEN_KINDS})

    @property
    def total_input(self) -> int:
        return self.input + self.cache_read + self.cache_write

    def as_dict(self) -> dict[str, int]:
        return {k: getattr(self, k) for k in TOKEN_KINDS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> TokenUsage:
        data = data or {}
        return cls(**{k: int(data.get(k) or 0) for k in TOKEN_KINDS})


@dataclass(frozen=True)
class CLIUsage:
    """Token counts by kind as a subscription CLI printed them, for the call log.

    A kind the CLI does not print is ``None``, never 0 (Codex prints no cache writes, Claude
    Code no reasoning tokens). ``input`` is the uncached input where the CLI splits its input
    from the cached prefix; a CLI that prints no split reports its input count as ``input``,
    with both cache kinds ``None``. CLI calls are subscription calls: never priced.
    """

    input: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    output: int | None = None
    reasoning: int | None = None

    @classmethod
    def of(cls, **counts: Any) -> CLIUsage | None:
        """The counts that are token counts (anything else is not reported); None for none."""
        kept = {kind: value for kind, value in counts.items() if _count(value) is not None}
        return cls(**kept) if kept else None

    def __add__(self, other: TokenUsage | CLIUsage) -> CLIUsage:
        """A kind's sum is known only when every part reported it."""
        return CLIUsage(**{k: _known_sum(getattr(self, k), getattr(other, k)) for k in TOKEN_KINDS})

    def as_dict(self) -> dict[str, int | None]:
        return {k: getattr(self, k) for k in TOKEN_KINDS}


def _known_sum(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else a + b


def _int(value: Any) -> int:
    """A counter as a non-negative int, best effort (0 for anything else). Never raises: JSON
    decodes ``1e1000`` or ``Infinity`` as an infinite float, which ``int()`` cannot convert."""
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def _mapping(value: Any) -> Mapping[str, Any]:
    """``value`` when it is a JSON object, else an empty one: counters nested in anything else
    (a list, a string, a number) report nothing."""
    return value if isinstance(value, Mapping) else {}


def anthropic_usage(usage: Mapping[str, Any] | None) -> TokenUsage:
    """Messages API ``usage``: ``input_tokens`` already excludes cache reads/writes."""
    usage = _mapping(usage)
    return TokenUsage(
        input=_int(usage.get("input_tokens")),
        cache_read=_int(usage.get("cache_read_input_tokens")),
        cache_write=_int(usage.get("cache_creation_input_tokens")),
        output=_int(usage.get("output_tokens")),
        # Thinking is billed inside output_tokens; recorded separately, never charged twice.
        reasoning=_int(_mapping(usage.get("output_tokens_details")).get("thinking_tokens")),
    )


def openai_responses_usage(usage: Mapping[str, Any] | None) -> TokenUsage:
    """Responses API ``usage``: ``input_tokens`` includes the cache reads
    (``input_tokens_details.cached_tokens``) and cache writes (``...cache_write_tokens``),
    which are billed at their own rates."""
    usage = _mapping(usage)
    details = _mapping(usage.get("input_tokens_details"))
    total_in = _int(usage.get("input_tokens"))
    cached = min(_int(details.get("cached_tokens")), total_in)
    written = min(_int(details.get("cache_write_tokens")), total_in - cached)
    return TokenUsage(
        input=total_in - cached - written,
        cache_read=cached,
        cache_write=written,
        output=_int(usage.get("output_tokens")),
        reasoning=_int(_mapping(usage.get("output_tokens_details")).get("reasoning_tokens")),
    )


def chat_completions_usage(usage: Mapping[str, Any] | None) -> TokenUsage:
    """Chat-completions ``usage`` (OpenAI, DeepSeek and other compatible servers).

    ``prompt_tokens`` includes the cache reads, reported as ``prompt_tokens_details.cached_tokens``
    (OpenAI) or ``prompt_cache_hit_tokens`` (DeepSeek), and the cache writes a server reports as
    ``prompt_tokens_details.cache_write_tokens``; each is billed at its own rate.
    """
    usage = _mapping(usage)
    details = _mapping(usage.get("prompt_tokens_details"))
    total_in = _int(usage.get("prompt_tokens"))
    cached = min(_chat_cache_reads(usage), total_in)
    written = min(_int(details.get("cache_write_tokens")), total_in - cached)
    return TokenUsage(
        input=total_in - cached - written,
        cache_read=cached,
        cache_write=written,
        output=_int(usage.get("completion_tokens")),
        reasoning=_int(_mapping(usage.get("completion_tokens_details")).get("reasoning_tokens")),
    )


def _chat_cache_reads(usage: Mapping[str, Any]) -> int:
    """The cache reads of a chat-completions reply: OpenAI's detail counter, else DeepSeek's."""
    details = _mapping(usage.get("prompt_tokens_details"))
    return _int(details.get("cached_tokens")) or _int(usage.get("prompt_cache_hit_tokens"))


_REQUIRED_COUNTERS = {
    "anthropic": ("input_tokens", "output_tokens"),
    "responses": ("input_tokens", "output_tokens"),
    "chat": ("prompt_tokens", "completion_tokens"),
}


def _count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2**31 - 1:
        return None
    return value


def _optional(mapping: Mapping[str, Any], key: str) -> int | None:
    """An optional cache counter: absent or JSON null means 0."""
    value = mapping.get(key)
    return 0 if value is None else _count(value)


def has_billing_usage(kind: str, usage: Any) -> bool:
    """True when ``usage`` carries consistent counters a provider bills by (``kind``:
    ``anthropic``, ``responses`` or ``chat``). Anything else cannot be priced, and the call is
    charged its reservation:

    - a required counter missing or outside the storage range (``{"total_tokens": 321}``);
    - no input or no output at all (a billed reply always has both);
    - cache reads and cache writes that together exceed the input they are part of;
    - a ``total_tokens`` that disagrees with input + output.
    """
    if not isinstance(usage, Mapping):
        return False
    counts = [_count(usage.get(key)) for key in _REQUIRED_COUNTERS[kind]]
    if any(c is None for c in counts):
        return False
    first, output = counts[0], counts[1]
    assert first is not None and output is not None
    details_key = "completion_tokens_details" if kind == "chat" else "output_tokens_details"
    output_details = usage.get(details_key) or {}
    if not isinstance(output_details, Mapping):
        return False
    reasoning = _optional(
        output_details, "thinking_tokens" if kind == "anthropic" else "reasoning_tokens"
    )
    if reasoning is None or reasoning > output:
        return False
    if kind == "anthropic":
        cache = [
            _optional(usage, k) for k in ("cache_read_input_tokens", "cache_creation_input_tokens")
        ]
        if any(c is None for c in cache):
            return False
        total_in = first + sum(c for c in cache if c is not None)
    else:
        details_key = "input_tokens_details" if kind == "responses" else "prompt_tokens_details"
        details = usage.get(details_key) or {}
        if not isinstance(details, Mapping):
            return False
        cached, written, hits = (
            _optional(details, "cached_tokens"),
            _optional(details, "cache_write_tokens"),
            _optional(usage, "prompt_cache_hit_tokens"),
        )
        if cached is None or written is None or hits is None:
            return False
        # The reads the parser bills (the detail counter, else DeepSeek's top-level hits) and
        # the writes must both fit inside the input: a clamped split would understate the cost.
        if (cached or hits) + written > first or hits > first:
            return False
        total_in = first
        total = usage.get("total_tokens")
        if total is not None and _count(total) != first + output:
            return False
    return total_in > 0 and output > 0


_PARSERS: dict[str, Callable[[Mapping[str, Any] | None], TokenUsage]] = {
    "anthropic": anthropic_usage,
    "responses": openai_responses_usage,
    "chat": chat_completions_usage,
}


def billing_usage(kind: str, usage: Any) -> TokenUsage | None:
    """The tokens a provider billed a reply for, read from the reply's ``usage`` alone (``kind``
    as for :func:`has_billing_usage`), or None when its counters cannot be priced.

    Usage is checked before it is converted, and this never raises whatever it holds: a counter
    that JSON decodes as an infinite float (``1e1000``, ``Infinity``) or as a string, and
    counters nested in something that is not an object, are unusable like a missing counter. A
    reply whose usage is None is still a reply: it is used, and charged its full reservation."""
    if not has_billing_usage(kind, usage):
        return None
    return _PARSERS[kind](usage)
