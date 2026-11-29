"""Direct calls are synchronous. ``delivery: batch`` (provider Batch APIs, Q9d) runs only through
annotation panel seats (``mi.llm.batch_api``); every path that calls a provider directly refuses
it, naming the panel-seat rule, before anything is reserved or sent.

The refusal is ``mi.llm.delivery.UnsupportedDelivery``, a ValueError (a configuration error the
router never fails over on); the tests match the ValueError and its message."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
from llm_fakes import SCHEMA, VALID, codex_ok

from mi.llm.context import call_context
from mi.llm.providers import REGISTRY, ClaudeCLI, OpenAIAPI
from mi.llm.router import RouteEntry, Router, Routing

API_ENTRY = {"provider": "openai", "model": "gpt-6.1-terra", "mode": "api"}


@pytest.mark.parametrize("delivery", ["batch", " Batch ", "BATCH"])
def test_routing_refuses_batch_delivery_naming_panel_seats(delivery: str) -> None:
    """r1 P1 (shared routing): the parser passed ``delivery`` through as a provider option, which
    the adapters ignore, so a batch route ran as synchronous paid calls."""
    where = r"task 't' entry 0: delivery 'batch'.*panel seats"
    with pytest.raises(ValueError, match=where):
        Routing.from_mapping({"tasks": {"t": [{**API_ENTRY, "delivery": delivery}]}})


def test_routing_refuses_batch_delivery_from_defaults() -> None:
    with pytest.raises(ValueError, match="panel seats"):
        Routing.from_mapping({"defaults": {"delivery": "batch"}, "tasks": {"t": [API_ENTRY]}})


def test_routing_refuses_an_unknown_delivery_and_accepts_sync() -> None:
    with pytest.raises(ValueError, match=r"delivery must be 'sync'"):
        Routing.from_mapping({"tasks": {"t": [{**API_ENTRY, "delivery": "async"}]}})
    (entry,) = Routing.from_mapping({"tasks": {"t": [{**API_ENTRY, "delivery": "sync"}]}}).route(
        "t"
    )
    assert entry.options == {"delivery": "sync"}
    assert entry.build().model == "gpt-6.1-terra"


def test_routes_providers_and_call_contexts_built_in_code_refuse_batch_delivery() -> None:
    """Bypassing the parser does not bypass the check: a route constructed or copied in code, a
    provider instantiated directly and a call context all refuse a batch delivery."""
    with pytest.raises(ValueError, match=r"route openai/gpt-6\.1-terra/api.*panel seats"):
        RouteEntry("openai", "gpt-6.1-terra", "api", {"delivery": "batch"})
    entry = RouteEntry("openai", "gpt-6.1-terra", "api", {"effort": "low"})
    with pytest.raises(ValueError, match="panel seats"):
        dataclasses.replace(entry, options={**entry.options, "delivery": "batch"})
    with pytest.raises(ValueError, match=r"openai/gpt-6\.1-terra/api.*panel seats"):
        OpenAIAPI("gpt-6.1-terra", delivery="batch")
    with pytest.raises(ValueError, match="panel seats"):
        ClaudeCLI("sonnet", delivery="batch")
    for name, cls in REGISTRY.items():
        model = "gemini-3.1-pro" if name == "agy" else "m"
        with pytest.raises(ValueError, match="panel seats"):
            cls(model, cls.modes[0], delivery="batch")
        assert cls(model, cls.modes[0], delivery="sync").model == model, name
    with (
        pytest.raises(ValueError, match=r"call context.*panel seats"),
        call_context(delivery="batch"),
    ):
        pytest.fail("a batch call context was bound")
    with call_context(delivery="sync") as ctx:
        assert ctx.delivery == "sync"


def test_a_batch_route_stops_the_router_instead_of_failing_over(
    fake_cli: Any, tmp_path: Path
) -> None:
    """A refused delivery is a configuration error, not a provider failure: the router neither
    fails over to the next route nor sends anything for the batch route."""
    codex = fake_cli("codex", codex_ok(VALID))
    options: dict[str, Any] = {}
    batch = RouteEntry("openai", "gpt-6.1-terra", "api", options)
    options["delivery"] = "batch"  # mutated after construction (the options are not frozen)
    router = Router(Routing({"t": (batch, RouteEntry("codex", "gpt-5.6", "cli"))}))
    with pytest.raises(ValueError, match="panel seats"):
        router.complete("t", "p", SCHEMA)
    assert codex.calls == []
