"""A model's quota failure must leave alternatives on the same backend available."""

import json

import httpx
import pytest
from api_fakes import write_budgets, write_key, write_prices
from llm_fakes import claude_error, claude_ok

from mi.llm.context import call_context
from mi.llm.router import Router, Routing


@pytest.mark.parametrize("status", [429, 400])
def test_api_preflight_probes_fallback_model_at_same_endpoint(data_root, engine, status):
    # Q9b: the key is a 0600 file under secrets/; paid calls need a price, a budget and the ledger.
    write_key(data_root, "openai-compat-api-key", "test-key")
    write_budgets(data_root, {"openai_compat": 1})
    free = {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0}
    write_prices(data_root, {"openai_compat": {"limited": free, "available": free}})
    seen = []

    def handler(request):
        model = json.loads(request.content)["model"]
        seen.append(model)
        if model == "limited":
            return httpx.Response(status, json={"error": "model unavailable"})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok":true}'}}]})

    api = {
        "provider": "openai_compat",
        "mode": "api",
        "base_url": "https://same.test/v1",
        "transport": httpx.MockTransport(handler),
    }
    router = Router(
        Routing.from_mapping(
            {
                "tasks": {
                    "t": [
                        {**api, "model": "limited"},
                        {**api, "model": "available"},
                        {**api, "model": "limited"},  # reuse only this model's failed probe
                    ]
                }
            }
        )
    )
    with call_context(engine=engine):
        selected = router.preflight("t")
        assert [entry.model for entry in selected.routing.route("t")] == ["available"]
        assert seen == ["limited", "available"]
        assert selected.complete("t", "p", {"type": "object"}).data == {"ok": True}
    assert seen == ["limited", "available", "available"]


def test_cli_preflight_probes_fallback_model_after_quota(fake_cli):
    cli = fake_cli("claude", claude_error("rate limit reached"), claude_ok('{"ok":true}'))
    router = Router(
        Routing.from_mapping(
            {
                "tasks": {
                    "t": [
                        ["claude", "limited", "cli"],
                        ["claude", "available", "cli"],
                    ]
                }
            }
        )
    )
    selected = router.preflight("t")
    assert [entry.model for entry in selected.routing.route("t")] == ["available"]
    assert [call["argv"][call["argv"].index("--model") + 1] for call in cli.calls] == [
        "limited",
        "available",
    ]
