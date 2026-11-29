"""Q9b price table: parsing, validation, cost math, overrides and the version string."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from mi.llm.pricing import (
    PRICING_RELPATH,
    PriceTable,
    PricingError,
    estimate_input_tokens,
    load_price_table,
    packaged_price_table,
)
from mi.llm.usage import TokenUsage


def _table(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "version": 1,
        "effective_date": "2026-11-18",
        "currency": "USD",
        "unit": "per_1m_tokens",
        "providers": {
            "acme": {"m1": {"input": 2.0, "cache_read": 0.2, "cache_write": 2.5, "output": 10.0}}
        },
    }
    data.update(overrides)
    return data


def test_packaged_table_prices_the_example_seats() -> None:
    table = packaged_price_table()
    assert table.effective_date == "2026-11-18"
    for provider, model in (
        ("openai", "gpt-6.1-terra"),
        ("openai", "gpt-6.2-sol"),
        ("anthropic", "claude-sonnet-5-5"),
        ("anthropic", "claude-opus-5-5"),
        ("anthropic", "claude-haiku-5-5"),
    ):
        price = table.price(provider, model)
        assert price.input > 0 and price.output > price.input
        assert price.cache_read < price.input
    assert (
        table.price("anthropic", "claude-sonnet-5-5").cache_write
        > table.price("anthropic", "claude-sonnet-5-5").input
    )  # Anthropic charges cache writes above input


def test_cost_math_prices_every_kind_and_never_reasoning_twice() -> None:
    price = PriceTable.from_mapping(_table()).price("acme", "m1")
    usage = TokenUsage(input=1_000_000, cache_read=500_000, cache_write=200_000, output=100_000)
    # 2.0 + 0.5*0.2 + 0.2*2.5 + 0.1*10 = 2 + 0.1 + 0.5 + 1 = 3.6
    assert price.cost(usage) == Decimal("3.600000")
    with_reasoning = TokenUsage(
        input=1_000_000, cache_read=500_000, cache_write=200_000, output=100_000, reasoning=90_000
    )
    assert price.cost(with_reasoning) == Decimal("3.600000")  # reasoning is inside output


def test_batch_prices_apply_the_provider_multiplier_to_every_kind() -> None:
    """Q9d: a Batch API request costs ``batch_multiplier`` of the sync rates for every token
    kind, in both the settlement and the reservation upper bound; sync prices are unchanged."""
    price = PriceTable.from_mapping(_table(batch_multiplier={"acme": 0.5})).price("acme", "m1")
    usage = TokenUsage(input=1_000_000, cache_read=500_000, cache_write=200_000, output=100_000)
    assert price.cost(usage) == Decimal("3.600000")
    assert price.cost(usage, delivery="batch") == Decimal("1.800000")
    estimate = TokenUsage(cache_write=1_000_000, output=100_000)
    assert price.upper_bound_cost(estimate, delivery="batch") == (
        price.upper_bound_cost(estimate) / 2
    )
    with pytest.raises(PricingError, match="unknown delivery"):
        price.cost(usage, delivery="flex")


def test_packaged_batch_multiplier_halves_openai_and_anthropic() -> None:
    table = packaged_price_table()
    for provider, model in (("openai", "gpt-6.1-terra"), ("anthropic", "claude-sonnet-5-5")):
        assert table.price(provider, model).batch_multiplier == Decimal("0.5")
    assert table.price("deepseek", "deepseek-flash").batch_multiplier == Decimal(1)


@pytest.mark.parametrize(
    ("multiplier", "match"),
    [
        ({"acme": 0}, "must be > 0"),
        ({"acme": 1.5}, "<= 1"),
        ({"acme": "x"}, "batch_multiplier.acme"),
        ({"other": 0.5}, "unknown providers"),
        (["acme"], "must map provider"),
    ],
)
def test_bad_batch_multiplier_is_refused(multiplier: Any, match: str) -> None:
    with pytest.raises(PricingError, match=match):
        PriceTable.from_mapping(_table(batch_multiplier=multiplier))


def test_cost_rounds_to_micro_dollars() -> None:
    price = PriceTable.from_mapping(_table()).price("acme", "m1")
    assert price.cost(TokenUsage(input=1)) == Decimal("0.000002")
    assert price.cost(TokenUsage(cache_read=1)) == Decimal("0.000000")
    assert price.cost(TokenUsage(cache_read=3)) == Decimal("0.000001")  # 0.6 micro rounds up


def test_missing_price_refuses() -> None:
    table = PriceTable.from_mapping(_table())
    with pytest.raises(PricingError, match="no price for acme/m2"):
        table.price("acme", "m2")
    with pytest.raises(PricingError, match="no price for other/m1"):
        table.price("other", "m1")
    with pytest.raises(PricingError):  # retired id: not priced
        packaged_price_table().price("deepseek", "deepseek-chat")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"currency": "EUR"}, "USD"),
        ({"unit": "per_1k_tokens"}, "per_1m_tokens"),
        ({"effective_date": ""}, "effective_date"),
        ({"effective_date": None}, "effective_date"),
        ({"providers": ["acme"]}, "providers"),
        ({"providers": {"acme": ["m1"]}}, "providers.acme"),
        ({"providers": {"acme": {"m1": 3}}}, "must be a mapping"),
        ({"providers": {"acme": {"m1": {"input": 1, "output": 2}}}}, "missing"),
        (
            {
                "providers": {
                    "acme": {
                        "m1": {
                            "input": 1,
                            "cache_read": 1,
                            "cache_write": 1,
                            "output": 2,
                            "outptu": 3,
                        }
                    }
                }
            },
            "unknown keys",
        ),
        (
            {
                "providers": {
                    "acme": {"m1": {"input": -1, "cache_read": 1, "cache_write": 1, "output": 2}}
                }
            },
            ">= 0",
        ),
        (
            {
                "providers": {
                    "acme": {"m1": {"input": "nan", "cache_read": 1, "cache_write": 1, "output": 2}}
                }
            },
            "finite",
        ),
        (
            {
                "providers": {
                    "acme": {"m1": {"input": True, "cache_read": 1, "cache_write": 1, "output": 2}}
                }
            },
            "number",
        ),
        (
            {
                "providers": {
                    "acme": {"m1": {"input": "two", "cache_read": 1, "cache_write": 1, "output": 2}}
                }
            },
            "number",
        ),
    ],
)
def test_malformed_tables_are_rejected(change: dict[str, Any], match: str) -> None:
    with pytest.raises(PricingError, match=match):
        PriceTable.from_mapping(_table(**change))


def test_not_a_mapping_and_bad_yaml() -> None:
    with pytest.raises(PricingError):
        PriceTable.from_mapping(["x"])
    with pytest.raises(PricingError, match="YAML"):
        PriceTable.from_yaml("providers: [unclosed")


def test_version_is_effective_date_plus_content_hash() -> None:
    a = PriceTable.from_mapping(_table())
    b = PriceTable.from_mapping(_table())
    assert a.version == b.version
    assert a.version.startswith("2026-11-18:") and len(a.version.split(":")[1]) == 12
    changed = _table()
    changed["providers"]["acme"]["m1"]["output"] = 11.0
    assert PriceTable.from_mapping(changed).version != a.version
    redated = PriceTable.from_mapping(_table(effective_date="2026-12-01"))
    assert redated.version.startswith("2026-12-01:")


def test_owner_override_replaces_the_packaged_table(data_root: Path) -> None:
    assert load_price_table().version == packaged_price_table().version
    (data_root / "etc").mkdir()
    (data_root / PRICING_RELPATH).write_text(yaml.safe_dump(_table()))
    table = load_price_table()
    assert table.price("acme", "m1").input == Decimal("2.0")
    with pytest.raises(PricingError):  # the override replaces the whole table
        table.price("openai", "gpt-6.1-terra")
    assert table.version != packaged_price_table().version


def test_override_symlink_is_refused(data_root: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "prices.yaml"
    elsewhere.write_text(yaml.safe_dump(_table()))
    (data_root / "etc").mkdir()
    (data_root / PRICING_RELPATH).symlink_to(elsewhere)
    with pytest.raises(PricingError):
        load_price_table()


def test_malformed_override_fails_closed(data_root: Path) -> None:
    (data_root / "etc").mkdir()
    (data_root / PRICING_RELPATH).write_text(yaml.safe_dump(_table(currency="EUR")))
    with pytest.raises(PricingError):
        load_price_table()


def test_estimate_is_conservative() -> None:
    # Upper bound (Codex review): byte-level BPE emits at most one token per UTF-8 byte.
    assert estimate_input_tokens("") == 0
    assert estimate_input_tokens("abc") == 3
    assert estimate_input_tokens("abcd") == 4
    assert estimate_input_tokens("а" * 3) == 6  # 6 UTF-8 bytes
    text = "The quick brown fox jumps over the lazy dog. " * 100
    assert estimate_input_tokens(text) >= len(text) / 4


def test_override_that_is_a_directory_fails_closed(data_root: Path) -> None:
    (data_root / PRICING_RELPATH).mkdir(parents=True)
    with pytest.raises(PricingError):
        load_price_table()
