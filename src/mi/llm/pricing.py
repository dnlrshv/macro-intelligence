"""USD price table for paid API calls (Q9b).

The packaged ``mi/llm/pricing.yaml`` is the default; ``<MI_DATA_ROOT>/etc/llm_pricing.yaml``
replaces it when present. Every ledger row records :attr:`PriceTable.version` so a cost can be
re-derived after the owner edits prices.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, ROUND_UP, Decimal
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from mi.llm.sandbox import data_root, read_private
from mi.llm.types import LLMError, SandboxError
from mi.llm.usage import TokenUsage

PRICING_RELPATH = "etc/llm_pricing.yaml"
DELIVERIES = ("sync", "batch")
_PRICE_KINDS = ("input", "cache_read", "cache_write", "output")
_MICRO = Decimal("0.000001")
_PER = Decimal(1_000_000)
# Upper bound for estimates before a call: byte-level BPE tokenizers emit at most one token per
# UTF-8 byte, so "1 token per byte" can never under-reserve (it over-reserves ~3-4x; the
# reservation is settled to the actual usage right after the call).
ESTIMATE_BYTES_PER_TOKEN = 1
# Input the provider may add to a request beyond what MI sends (e.g. Anthropic's structured-output
# system prompt); reserved on top of the estimate.
RESERVE_OVERHEAD_TOKENS = 4096


class PricingError(LLMError, ValueError):
    """The price table is malformed, or a model has no price (fail closed)."""


@dataclass(frozen=True)
class LongContextPrice:
    """Rates that apply to the whole request once its input exceeds ``threshold_tokens``."""

    threshold_tokens: int
    input: Decimal
    cache_read: Decimal
    cache_write: Decimal
    output: Decimal


@dataclass(frozen=True)
class ModelPrice:
    provider: str
    model: str
    input: Decimal
    cache_read: Decimal
    cache_write: Decimal
    output: Decimal
    # Provider Batch API discount (Q9d): every token kind of a batch request costs this
    # fraction of its synchronous rate (``batch_multiplier.<provider>``, default 1, at most 1).
    batch_multiplier: Decimal = Decimal(1)
    # Requests whose input may exceed this cannot be priced (no long-context tier known):
    # the money guard refuses them before sending.
    max_input_tokens: int | None = None
    long_context: LongContextPrice | None = None

    def check_bounded(self, usage: TokenUsage) -> None:
        """Raise PricingError when ``usage`` (an upper-bound estimate) cannot be priced."""
        limit = self.max_input_tokens
        if limit is not None and usage.total_input > limit:
            raise PricingError(
                f"{self.provider}/{self.model}: request may exceed {limit} input tokens "
                f"(upper bound {usage.total_input}); no price is known above that"
            )

    def upper_bound_cost(self, estimate: TokenUsage, *, delivery: str = "sync") -> Decimal:
        """A cost no call matching ``estimate`` can exceed: every input token at the highest
        input rate of any cache state or context tier, and every output token at the highest
        output rate. (Callers add ``RESERVE_OVERHEAD_TOKENS`` to the estimate's input for text a
        provider adds to the prompt.)"""
        tiers: list[ModelPrice | LongContextPrice] = [self]
        if self.long_context is not None:
            tiers.append(self.long_context)
        max_in = max(max(t.input, t.cache_read, t.cache_write) for t in tiers)
        max_out = max(t.output for t in tiers)
        total = (estimate.total_input * max_in + estimate.output * max_out) / _PER
        total *= self._multiplier(delivery)
        return total.quantize(_MICRO, rounding=ROUND_UP)

    def cost(self, usage: TokenUsage, *, delivery: str = "sync") -> Decimal:
        """USD for ``usage`` delivered as ``delivery`` (``batch``: at the provider's Batch API
        rates), rounded to micro-dollars. Reasoning is inside ``output``."""
        multiplier = self._multiplier(delivery)
        rates: ModelPrice | LongContextPrice = self
        if self.long_context is not None and usage.total_input > self.long_context.threshold_tokens:
            rates = self.long_context
        total = (
            usage.input * rates.input
            + usage.cache_read * rates.cache_read
            + usage.cache_write * rates.cache_write
            + usage.output * rates.output
        ) / _PER
        return (total * multiplier).quantize(_MICRO, rounding=ROUND_HALF_UP)

    def _multiplier(self, delivery: str) -> Decimal:
        if delivery not in DELIVERIES:
            raise PricingError(f"unknown delivery {delivery!r}")
        return self.batch_multiplier if delivery == "batch" else Decimal(1)


@dataclass(frozen=True)
class PriceTable:
    effective_date: str
    providers: Mapping[str, Mapping[str, ModelPrice]]
    version: str

    def price(self, provider: str, model: str) -> ModelPrice:
        """The price of ``provider``/``model``; raises PricingError when it has none."""
        found = self.providers.get(provider, {}).get(model)
        if found is None:
            raise PricingError(
                f"no price for {provider}/{model} in the price table (version {self.version}); "
                f"add it to {PRICING_RELPATH} before enabling this seat"
            )
        return found

    @classmethod
    def from_mapping(cls, data: Any) -> PriceTable:
        if not isinstance(data, Mapping):
            raise PricingError("price table must be a mapping")
        if (
            data.get("unit", "per_1m_tokens") != "per_1m_tokens"
            or data.get("currency", "USD") != "USD"
        ):
            raise PricingError("price table must be USD per_1m_tokens")
        effective = data.get("effective_date")
        if not isinstance(effective, str) or not effective.strip():
            raise PricingError("price table needs an effective_date")
        raw_mult = data.get("batch_multiplier") or {}
        if not isinstance(raw_mult, Mapping):
            raise PricingError("batch_multiplier must map provider -> multiplier")
        raw_providers = data.get("providers") or {}
        if not isinstance(raw_providers, Mapping):
            raise PricingError("providers must map provider -> model -> prices")
        providers: dict[str, dict[str, ModelPrice]] = {}
        for provider, models in raw_providers.items():
            if models is None:
                models = {}
            if not isinstance(models, Mapping):
                raise PricingError(f"providers.{provider} must map model -> prices")
            mult = _amount(raw_mult.get(provider, 1), f"batch_multiplier.{provider}")
            if not Decimal(0) < mult <= 1:
                raise PricingError(f"batch_multiplier.{provider} must be > 0 and <= 1")
            providers[str(provider)] = {}
            for model, prices in models.items():
                where = f"providers.{provider}.{model}"
                if not isinstance(prices, Mapping):
                    raise PricingError(f"{where} must be a mapping")
                unknown = set(prices) - {
                    *_PRICE_KINDS,
                    "source",
                    "note",
                    "max_input_tokens",
                    "long_context",
                }
                if unknown:
                    raise PricingError(f"{where}: unknown keys {sorted(unknown)}")
                missing = [k for k in _PRICE_KINDS if k not in prices]
                if missing:
                    raise PricingError(f"{where}: missing {missing}")
                providers[str(provider)][str(model)] = ModelPrice(
                    provider=str(provider),
                    model=str(model),
                    batch_multiplier=mult,
                    max_input_tokens=_tokens(prices.get("max_input_tokens"), where),
                    long_context=_long_context(prices.get("long_context"), where),
                    **{k: _amount(prices[k], f"{where}.{k}") for k in _PRICE_KINDS},
                )
        unknown_mult = set(map(str, raw_mult)) - set(providers)
        if unknown_mult:
            raise PricingError(f"batch_multiplier: unknown providers {sorted(unknown_mult)}")
        canonical = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
        version = f"{effective.strip()}:{hashlib.sha256(canonical.encode()).hexdigest()[:12]}"
        return cls(effective_date=effective.strip(), providers=providers, version=version)

    @classmethod
    def from_yaml(cls, text: str) -> PriceTable:
        try:
            return cls.from_mapping(yaml.safe_load(text))
        except yaml.YAMLError as exc:
            raise PricingError(f"invalid YAML in price table: {exc}") from exc


def _tokens(value: Any, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PricingError(f"{where}: token limits must be positive integers")
    return value


def _long_context(value: Any, where: str) -> LongContextPrice | None:
    if value is None:
        return None
    where = f"{where}.long_context"
    if not isinstance(value, Mapping):
        raise PricingError(f"{where} must be a mapping")
    unknown = set(value) - {*_PRICE_KINDS, "threshold_tokens"}
    missing = [k for k in (*_PRICE_KINDS, "threshold_tokens") if k not in value]
    if unknown or missing:
        raise PricingError(f"{where}: unknown keys {sorted(unknown)}, missing {missing}")
    threshold = _tokens(value["threshold_tokens"], where)
    assert threshold is not None
    return LongContextPrice(
        threshold_tokens=threshold,
        **{k: _amount(value[k], f"{where}.{k}") for k in _PRICE_KINDS},
    )


def _amount(value: Any, where: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise PricingError(f"{where} must be a number")
    try:
        amount = Decimal(str(value))
    except ArithmeticError as exc:
        raise PricingError(f"{where} must be a number") from exc
    if not amount.is_finite() or amount < 0:
        raise PricingError(f"{where} must be a finite number >= 0")
    return amount


def packaged_price_table() -> PriceTable:
    text = resources.files("mi.llm").joinpath("pricing.yaml").read_text(encoding="utf-8")
    return PriceTable.from_yaml(text)


def load_price_table(root: Path | None = None) -> PriceTable:
    """The owner's ``etc/llm_pricing.yaml`` when present, else the packaged table."""
    root = root or data_root()
    try:
        text = read_private(root, PRICING_RELPATH)
    except (SandboxError, OSError) as exc:  # a symlink, a directory, ...
        raise PricingError(f"{PRICING_RELPATH}: {exc}") from exc
    return PriceTable.from_yaml(text) if text is not None else packaged_price_table()


def estimate_input_tokens(*texts: str) -> int:
    """Conservative pre-call input token estimate from rendered request text."""
    size = sum(len(t.encode("utf-8")) for t in texts)
    return math.ceil(size / ESTIMATE_BYTES_PER_TOKEN)
