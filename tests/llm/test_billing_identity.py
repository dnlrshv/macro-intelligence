"""Owner decision 2026-11-22: a first-party provider is one billing identity (``mi.llm.billing``).

A monthly billing stop and the monthly budget cover the entire provider; alternate account labels
and shared-key aliases are refused when the route or the configuration is loaded (fail closed).
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from api_fakes import Recorder, openai_ok, reply, write_budgets, write_key
from llm_fakes import SCHEMA, VALID
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.db.models import LLMCostLedger
from mi.llm.context import call_context
from mi.llm.providers import AnthropicAPI, DeepSeekAPI, OpenAIAPI, OpenAICompatAPI
from mi.llm.router import RouteEntry, Routing
from mi.llm.spend import SpendGuard
from mi.llm.types import BillingExhausted, BudgetExceeded, Document, NotConfigured

DOCS = [Document("d1", "Fed holds rates.")]
FIRST_PARTY = [
    (AnthropicAPI, "claude-sonnet-5-5"),
    (OpenAIAPI, "gpt-6.1-terra"),
    (DeepSeekAPI, "deepseek-flash"),
]


def _ledger(engine: Engine) -> list[LLMCostLedger]:
    with Session(engine) as s:
        return list(s.scalars(select(LLMCostLedger).order_by(LLMCostLedger.created_at)))


@pytest.mark.parametrize(("cls", "model"), FIRST_PARTY)
def test_a_first_party_provider_bills_to_its_own_account_only(cls: Any, model: str) -> None:
    """sync-r2 P1: a route of a first-party provider under another ``account`` label had its
    own billing stop and budget. The provider's own label is its only billing identity."""
    assert cls(model).billing_account == cls.account
    assert cls(model, account=cls.account).billing_account == cls.account
    with pytest.raises(ValueError, match="alternate account"):
        cls(model, account=f"{cls.account}-alias")
    with pytest.raises(ValueError, match="alternate account"):
        RouteEntry(cls.name, model, "api", {"account": "review-alias"})
    with pytest.raises(ValueError, match="alternate account"):
        Routing.from_mapping(
            {
                "tasks": {
                    "t": [{"provider": cls.name, "model": model, "mode": "api", "account": "x"}]
                }
            }
        )


def test_an_insufficient_quota_stop_covers_every_route_of_the_provider(
    paid_root: Path, engine: Engine
) -> None:
    """sync-r2 P1: after a mocked insufficient_quota, a second route with the same endpoint and
    key file dispatched under another ``account`` label. That alias is refused when it is built,
    and the stop covers every route of the provider: another seat and model too. A route with
    another key file is refused when it is built (one provider-owned key file per provider)."""
    alias = "review-openai-alias"
    write_budgets(paid_root, {"openai": 200, alias: 20})
    write_key(paid_root, "openai-project-b", "sk-proj-SECONDprojectKEY0123456789")
    blocked = Recorder(reply(429, {"error": {"code": "insufficient_quota"}}))
    other = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(ValueError, match="alternate account"):
        OpenAIAPI("gpt-6.1-terra", account=alias, transport=other.transport)
    with pytest.raises(ValueError, match="own key file"):
        OpenAIAPI("gpt-6.2-sol", key_file="openai-project-b", transport=other.transport)
    with call_context(engine=engine, seat="seat-a"), pytest.raises(BillingExhausted):
        OpenAIAPI("gpt-6.1-terra", transport=blocked.transport).complete(
            "t", "Classify.", SCHEMA, DOCS
        )
    later = OpenAIAPI("gpt-6.2-sol", transport=other.transport)
    with (
        call_context(engine=engine, seat="seat-b"),
        pytest.raises(BudgetExceeded, match="openai: blocked"),
    ):
        later.complete("t", "Classify.", SCHEMA, DOCS)
    assert other.requests == []
    assert [(r.entry, r.account) for r in _ledger(engine)] == [
        ("reserve", "openai"),
        ("block", "openai"),
        ("release", "openai"),
    ]


def test_the_monthly_budget_covers_every_route_of_the_provider(
    paid_root: Path, engine: Engine
) -> None:
    """Spend of one route (any seat or model) counts in the provider's one monthly budget:
    another route's reservation that would exceed it is refused before dispatch."""
    rec = Recorder(reply(200, openai_ok(VALID)))
    with call_context(engine=engine, seat="seat-a"):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "Classify.", SCHEMA, DOCS)
    (spent,) = [a for a in SpendGuard(engine).summary().accounts if a.account == "openai"]
    # The budget leaves less than the next reservation (the same estimate) above that spend.
    (reserve,) = [r for r in _ledger(engine) if r.entry == "reserve"]
    write_budgets(paid_root, {"openai": str(spent.spent_usd + Decimal(reserve.usd) / 2)})
    with (
        call_context(engine=engine, seat="seat-b"),
        pytest.raises(BudgetExceeded, match=r"would exceed the .* budget"),
    ):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "Classify.", SCHEMA, DOCS)
    assert len(rec.requests) == 1


@pytest.mark.parametrize(
    ("options", "match"),
    [
        # A first-party key file under the generic route: a shared-key alias.
        (
            {"base_url": "https://llm.example.test/v1", "key_file": "openai-api-key"},
            "shared-key alias",
        ),
        ({"base_url": "https://llm.example.test/v1", "key_file": "anthropic-api-key"}, "alias"),
        # A first-party endpoint (any of its hosts) is billed by that provider.
        ({"base_url": "https://api.openai.com/v1", "key_file": "my-key"}, "openai's endpoint"),
        ({"base_url": "https://eu.api.openai.com/v1"}, "openai's endpoint"),
        ({"base_url": "https://API.Anthropic.com/v1"}, "anthropic's endpoint"),
        ({"base_url": "https://api.deepseek.com"}, "deepseek's endpoint"),
        # A first-party provider's account label.
        ({"base_url": "https://llm.example.test/v1", "account": "openai"}, "billing identity"),
    ],
)
def test_the_generic_route_never_stands_in_for_a_first_party_provider(
    options: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        OpenAICompatAPI("local-model", **options)
    with pytest.raises(ValueError, match=match):
        RouteEntry("openai_compat", "local-model", "api", options)


def test_routes_sharing_a_key_file_under_different_accounts_are_refused_at_load() -> None:
    api = {"provider": "openai_compat", "mode": "api", "model": "m", "key_file": "shared-key"}
    a = {**api, "base_url": "https://a.example.test/v1", "account": "acct-a"}
    b = {**api, "base_url": "https://b.example.test/v1", "account": "acct-b"}
    with pytest.raises(ValueError, match="shared-key alias"):
        Routing.from_mapping({"tasks": {"t": [a], "u": [b]}})
    # A first-party route reads its provider's own key file only, and no other route shares it.
    first = {"provider": "openai", "mode": "api", "model": "gpt-6.1-terra"}
    with pytest.raises(ValueError, match="own key file"):
        Routing.from_mapping({"tasks": {"t": [{**first, "key_file": "team"}]}})
    with pytest.raises(ValueError, match="shared-key alias"):
        Routing.from_mapping({"tasks": {"t": [first, {**a, "key_file": "openai-api-key"}]}})
    # One key file under one account is one identity.
    routing = Routing.from_mapping({"tasks": {"t": [a, {**a, "model": "other"}]}})
    assert len(routing.route("t")) == 2


def test_a_generic_route_without_an_endpoint_is_not_configured(
    paid_root: Path, engine: Engine
) -> None:
    """The generic route has no default endpoint (it used to default to OpenAI's)."""
    rec = Recorder(reply(200, openai_ok(VALID)))
    api = OpenAICompatAPI("local-model", transport=rec.transport)
    with call_context(engine=engine), pytest.raises(NotConfigured, match="no base_url"):
        api.complete("t", "Classify.", SCHEMA, DOCS)
    assert rec.requests == [] and _ledger(engine) == []
    assert api.probe() == "NOT_CONFIGURED"


def test_options_changed_after_construction_are_refused_before_any_reservation(
    paid_root: Path, engine: Engine
) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))
    api = OpenAIAPI("gpt-6.1-terra", transport=rec.transport)
    api.options["account"] = "review-alias"
    with call_context(engine=engine), pytest.raises(ValueError, match="alternate account"):
        api.complete("t", "Classify.", SCHEMA, DOCS)
    assert rec.requests == [] and _ledger(engine) == []


# --- sync-resume-r3 (advisor fix 4): credential ownership and endpoint diagnostics --------------

API_PROVIDERS = (AnthropicAPI, OpenAIAPI, DeepSeekAPI, OpenAICompatAPI)
FOREIGN_KEY_FILES = [
    pytest.param(cls, model, other.default_key_file, id=f"{cls.name}-{other.default_key_file}")
    for cls, model in FIRST_PARTY
    for other in API_PROVIDERS
    if other.name != cls.name
]


@pytest.mark.parametrize(("cls", "model", "key_file"), FOREIGN_KEY_FILES)
def test_a_first_party_route_never_uses_another_providers_key_file(
    cls: Any, model: str, key_file: str
) -> None:
    """GPT-6.2-Sol #3: a standalone Anthropic routing configuration with ``key_file:
    openai-api-key`` passed validation (the first-party branch never checked who owns the key
    file, and the shared-key check only compares routes of one configuration), so the route
    would have sent OpenAI's key to Anthropic. Refused when built in code, as a route, through
    routing load and as a panel seat."""
    from mi.annotation.panel import PanelConfig, PanelConfigError

    with pytest.raises(ValueError, match="shared-key alias"):
        cls(model, key_file=key_file)
    with pytest.raises(ValueError, match="shared-key alias"):
        RouteEntry(cls.name, model, "api", {"key_file": key_file})
    standalone = {"provider": cls.name, "model": model, "mode": "api", "key_file": key_file}
    with pytest.raises(ValueError, match="shared-key alias"):
        Routing.from_mapping({"tasks": {"t": [standalone]}})
    seat = {"provider": cls.name, "model": model, "cli_mode": "api", "key_file": key_file}
    with pytest.raises(PanelConfigError, match="shared-key alias"):
        PanelConfig.from_mapping({"seats": {"s": seat}})


@pytest.mark.parametrize(("cls", "model"), FIRST_PARTY)
def test_a_first_party_seat_or_route_reads_only_its_providers_own_key_file(
    cls: Any, model: str
) -> None:
    """GPT-6.2-Sol r4 P1: an OpenAI panel seat and a generic bake-off route with one custom key
    file name both loaded, under two billing accounts, the generic route sending that key to an
    endpoint of the owner's choosing: ownership was known for default names only, and the
    shared-key check compares the routes of one file. A first-party provider has one
    provider-owned key file (spec item 2): any other name is refused at panel load and routing
    load and when a route or provider is built, so the pair can never both load. Its own key
    file, named or by default, still loads."""
    from mi.annotation.panel import PanelConfig, PanelConfigError

    custom = f"{cls.name}-project-custom"
    seat = {"provider": cls.name, "model": model, "cli_mode": "api"}
    route = {"provider": cls.name, "model": model, "mode": "api"}
    with pytest.raises(PanelConfigError, match=r"own key file .* only"):
        PanelConfig.from_mapping({"seats": {"example-api": {**seat, "key_file": custom}}})
    with pytest.raises(ValueError, match=r"own key file .* only"):
        Routing.from_mapping({"tasks": {"eval_bakeoff": [{**route, "key_file": custom}]}})
    with pytest.raises(ValueError, match=r"own key file .* only"):
        RouteEntry(cls.name, model, "api", {"key_file": custom})
    with pytest.raises(ValueError, match=r"own key file .* only"):
        cls(model, key_file=custom)
    # The generic route keeps a key file of its own name under an account of its own.
    generic = {
        "provider": "openai_compat",
        "model": model,
        "mode": "api",
        "account": "proxy-budget",
        "key_file": custom,
        "base_url": "https://proxy.example.test/v1",
    }
    (proxy,) = Routing.from_mapping({"tasks": {"eval_bakeoff": [generic]}}).route("eval_bakeoff")
    assert proxy.build().billing_account == "proxy-budget"
    for own in ({}, {"key_file": cls.default_key_file}):
        panel = PanelConfig.from_mapping({"seats": {"example-api": {**seat, **own}}})
        assert panel.seat("example-api").key_file == own.get("key_file")
        loaded = Routing.from_mapping({"tasks": {"eval_bakeoff": [{**route, **own}]}})
        built = loaded.route("eval_bakeoff")[0].build()
        assert (built.key_file, built.billing_account) == (cls.default_key_file, cls.account)


@pytest.mark.parametrize("key_file", ["openai-api-key", "anthropic-team-key"])
def test_another_providers_key_file_is_refused_at_credential_load(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch, key_file: str
) -> None:
    """The key-file check runs again before the key is read: an Anthropic route whose options
    were changed after construction to another key file (OpenAI's, or one of another name)
    never loads that key, reserves or sends anything."""
    from mi.llm.providers import api_base

    write_key(paid_root, "anthropic-team-key", "sk-ant-api03-TEAMkeyTEAMkeyTEAMkey0123456789")
    loaded: list[str] = []
    real_load = api_base.load_api_key

    def load(key_file: str) -> str:
        loaded.append(key_file)
        return real_load(key_file)

    monkeypatch.setattr(api_base, "load_api_key", load)
    rec = Recorder(reply(200, openai_ok(VALID)))
    api = AnthropicAPI("claude-sonnet-5-5", transport=rec.transport)
    api.options["key_file"] = key_file
    with call_context(engine=engine), pytest.raises(ValueError, match="shared-key alias"):
        api.complete("t", "Classify.", SCHEMA, DOCS)
    assert loaded == [] and rec.requests == [] and _ledger(engine) == []


@pytest.mark.parametrize(("cls", "model"), FIRST_PARTY)
def test_an_endpoint_refusal_never_echoes_the_url_or_its_credentials(cls: Any, model: str) -> None:
    """The first-party endpoint refusal printed the configured URL, and the bake-off command
    prints that message: a URL with userinfo leaked its password (the endpoint policy of
    ``mi.llm.endpoints`` prints no URL on purpose). Every refusal names the priced endpoint
    instead."""
    url = cls.default_base_url.replace("https://", "https://mi-user:hunter2-secret@", 1)
    options = {"base_url": url}
    builds = (
        lambda: cls(model, **options),
        lambda: RouteEntry(cls.name, model, "api", options),
        lambda: Routing.from_mapping(
            {"tasks": {"t": [{"provider": cls.name, "model": model, "mode": "api", **options}]}}
        ),
    )
    for build in builds:
        with pytest.raises(ValueError, match="priced endpoint") as caught:
            build()
        assert "hunter2-secret" not in str(caught.value) and "mi-user" not in str(caught.value)
        assert cls.default_base_url in str(caught.value)
