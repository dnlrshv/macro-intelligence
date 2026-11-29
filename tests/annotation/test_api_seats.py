"""Q9b paid API seats in the annotation panel: config, tier selector, gate, runner, budget CLI.

Every HTTP call goes to an ``httpx.MockTransport`` injected through ``run_panel``'s route-options
hook; no network, no real keys. A first-party provider is one billing account (``mi.llm.billing``),
so every database test gets its own database (``engine`` below): no ledger, block or budget of one
test can couple another.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from sqlalchemy import select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.annotation.cli import annotate_app
from mi.annotation.gate import (
    AnnotationQuotaGate,
    ApiSeatState,
    api_seat_weekly_docs,
    evaluate_api_seat_decision,
    iso_week_start,
    seat_account,
)
from mi.annotation.panel import (
    DEFAULT_API_WEEKLY_USD_CAP,
    INITIAL_ROSTER,
    PanelConfig,
    PanelConfigError,
    SeatConfig,
    load_panel_config,
    recommended_starting_panel_config,
    write_panel_config,
)
from mi.annotation.prompts import to_llm_document
from mi.annotation.runner import _missing_documents, run_panel
from mi.annotation.sources import load_tier1_list, packaged_tier1_list
from mi.annotation.store import SeatConfig as StorageSeat
from mi.db.models import Annotation, Document, ExtractionRun, LLMCall, LLMCostLedger, Source
from mi.llm import rawlog
from mi.llm.providers.agy import AgyCLI
from mi.llm.providers.base import CLIProvider
from mi.llm.sandbox import write_private
from mi.llm.spend import SpendGuard, period_week
from mi.llm.types import RawResponse
from mi.llm.usage import TokenUsage
from tests.annotation.conftest import FIXED_NOW

ANNOTATION = {
    "event_type": "other",
    "is_new_information": True,
    "surprise": 0,
    "summary_en": "The company published news.",
    "entities": [],
}
API_KEY = "sk-test-" + "k" * 32
# Passes the JSON schema and fails the summary grounding check.
DISCARDED = {
    **ANNOTATION,
    "summary_en": "The release is dated after its publication date.",
}


# --- helpers ----------------------------------------------------------------------------------


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    """A fresh database per test (``tests/annotation/conftest.py``)."""
    return teacher_engine


def _uid() -> str:
    return uuid.uuid4().hex[:10]


def api_env(
    root: Path,
    *,
    account: str,
    budget: float = 50.0,
    models: tuple[str, ...] = ("gpt-6.2-sol", "gpt-6.1-terra"),
    key: bool = True,
) -> None:
    """Key file (0600), a budget and a price table for one test-private budget account."""
    if key:
        write_private(root, "secrets/openai-api-key", API_KEY + "\n")
        os.chmod(root / "secrets" / "openai-api-key", 0o600)
    write_private(
        root,
        "etc/llm_budgets.yaml",
        yaml.safe_dump({"version": 1, "monthly_usd": {account: budget}}),
    )
    prices = {
        m: {"input": 2.0, "cache_read": 0.1, "cache_write": 2.0, "output": 10.0} for m in models
    }
    write_private(
        root,
        "etc/llm_pricing.yaml",
        yaml.safe_dump(
            {
                "version": 1,
                "effective_date": "2026-11-18",
                "currency": "USD",
                "unit": "per_1m_tokens",
                "providers": {account: prices},
            }
        ),
    )


def api_seat(account: str, **overrides: Any) -> dict[str, Any]:
    return {
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "cli_mode": "api",
        # Owner-triggered (``run_panel(seat=...)``): Q11a refuses ``triage: off`` on a paid
        # ``mode: auto`` seat. Panel-wide runs set ``mode: auto`` with ``triage: required`` and
        # record positive triage decisions (``approve``).
        "mode": "manual",
        "effort": "high",
        "weekly_cap": 500,
        "batch_size": 15,
        "account": account,
        "weekly_usd_cap": 10.0,
        "sources": "all",
        # These tests exercise the Q9b paid-seat machinery on short fake documents; Q11a's
        # triage gate (paid seats default to ``triage: required``) has its own tests.
        "triage": "off",
        **overrides,
    }


def approve(engine: Any, ids: list[uuid.UUID]) -> None:
    """Positive triage decisions for ``ids`` (no model call), so a ``triage: required`` paid
    seat may take them in a panel-wide run."""
    from mi.annotation.selection import SelectionPolicy
    from mi.annotation.triage import store_triage_results
    from mi.db.models import AnnotationTriage

    with Session(engine) as session, session.begin():
        docs = [
            doc
            for i in ids
            if (doc := session.get(Document, i)) is not None
            if not session.scalar(
                select(AnnotationTriage.id)
                .where(
                    AnnotationTriage.document_id == doc.id,
                    AnnotationTriage.content_version == doc.content_version,
                    AnnotationTriage.seat == SelectionPolicy().triage_gate,
                )
                .limit(1)
            )
        ]
        if not docs:
            return
        store_triage_results(
            session,
            docs=docs,
            llm_docs={},
            seat="triage-gpt-6-luna",
            seat_revision="triage-gpt-6-luna:api:000000000000",
            provider="openai",
            mode="api",
            model="gpt-6-luna",
            policy=SelectionPolicy(),
            items={
                str(i): {
                    "worth_annotating": True,
                    "doc_class": "news",
                    "reason": "Company news.",
                    "confidence": 0.9,
                }
                for i in ids
            },
        )


class OpenAIMock:
    """Responses API double: answers every document id listed in the request."""

    def __init__(self, status: int = 200, error: dict[str, Any] | None = None) -> None:
        self.requests: list[dict[str, Any]] = []
        self.status = status
        self.error = error
        # Documents answered with a schema-valid annotation that MI's checks discard.
        self.discard: set[str] = set()
        # Next reply repeats its first doc id in place of the second (passes the JSON schema,
        # fails the batch split).
        self.duplicate_next = False
        # Next reply can carry a character PostgreSQL rejects (escaped in the JSON).
        self.invalid_char_next = ""
        # This many next replies are not JSON at all (schema-invalid: MI sends a repair).
        self.invalid_next = 0
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        assert request.headers["authorization"] == f"Bearer {API_KEY}"
        if self.status != 200:
            return httpx.Response(self.status, json=self.error or {})
        user = body["input"][-1]["content"]
        listed = user.split("DOCUMENT IDS IN THIS REQUEST: ", 1)[1]
        ids = json.loads(listed[: listed.index("]") + 1])
        if self.duplicate_next and len(ids) > 1:
            self.duplicate_next = False
            ids = [ids[0], ids[0], *ids[2:]]
        result = ANNOTATION
        suffix = ""
        invalid = self.invalid_char_next
        if invalid:
            self.invalid_char_next = ""
            result = {**ANNOTATION, "summary_en": f"The company{invalid} published news."}
            suffix = f"{invalid}suffix" if invalid == "\x00" else ""
        reply: Any = {
            "results": [
                {"doc_id": i, "result": DISCARDED if i in self.discard else result} for i in ids
            ]
        }
        if self.invalid_next:
            self.invalid_next -= 1
            reply = "no JSON here"
        return httpx.Response(
            200,
            json={
                "id": f"resp_{len(self.requests)}{suffix}",
                "model": body["model"] + "-2026-11-01" + suffix,
                "status": "completed",
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [{"type": "summary_text", "text": "Reading the batch."}],
                        "encrypted_content": "gAAAAencrypted",
                    },
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": reply if isinstance(reply, str) else json.dumps(reply),
                            }
                        ],
                    },
                ],
                "usage": {
                    "input_tokens": 1200,
                    "input_tokens_details": {"cached_tokens": 1000},
                    "output_tokens": 300,
                    "output_tokens_details": {"reasoning_tokens": 100},
                },
            },
        )


def hook(mock: OpenAIMock) -> Callable[[SeatConfig], dict[str, Any]]:
    return lambda cfg: {"transport": mock.transport} if cfg.is_api else {}


@pytest.fixture
def cli_inference(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str]]]:
    """Fake agy CLI seat (no subprocess), as in test_runner."""
    calls: list[tuple[str, list[str]]] = []

    def call(self: AgyCLI, prompt_text: str, json_schema: dict[str, Any]) -> RawResponse:
        ids = json_schema["properties"]["results"]["items"]["properties"]["doc_id"]["enum"]
        calls.append((self.model, list(ids)))
        return RawResponse(
            json.dumps({"results": [{"doc_id": i, "result": ANNOTATION} for i in ids]})
        )

    monkeypatch.setattr(AgyCLI, "probe", lambda self: "OK")
    monkeypatch.setattr(CLIProvider, "cli_version", lambda self: "fake-cli 1.2.3")
    monkeypatch.setattr(AgyCLI, "check_configured", lambda self: None)
    monkeypatch.setattr(AgyCLI, "_call", call)
    return calls


def make_source(
    engine: Any, *, tier: int = 3, my_pick: bool = False, slug: str | None = None
) -> Source:
    with Session(engine, expire_on_commit=False) as session:
        source = Source(
            slug=slug or f"q9b-{uuid.uuid4()}",
            name="Q9b",
            source_type="web",
            tier=tier,
            my_pick=my_pick,
        )
        session.add(source)
        session.commit()
        return source


FILLER = "Revenue, margins and guidance were unchanged, the company said in its quarterly filing."


def make_docs(
    engine: Any, source: Source, count: int, *, gate_approved: bool = True
) -> list[uuid.UUID]:
    with Session(engine) as session:
        docs = []
        for i in range(count):
            # Q11a: paid seats never send zero-information text (under 80 characters).
            text = f"Company update {source.slug} {i}. {FILLER}"
            docs.append(
                Document(
                    source_id=source.id,
                    title=f"Item {i}",
                    clean_text=text,
                    text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    available_at=FIXED_NOW - timedelta(minutes=i),
                    content_version=1,
                    backfill=False,
                )
            )
        session.add_all(docs)
        session.commit()
        ids = [d.id for d in docs]
    if gate_approved:
        approve(engine, ids)
    return ids


def only_sources(monkeypatch: pytest.MonkeyPatch, *sources: Source) -> None:
    """Restrict the runner's document selection to this test's sources (shared test DB)."""
    import mi.annotation.runner as runner

    real_select = runner.select
    ids = [s.id for s in sources]
    monkeypatch.setattr(
        runner, "select", lambda model: real_select(model).where(Document.source_id.in_(ids))
    )


def gate(**kwargs: Any) -> AnnotationQuotaGate:
    return AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [], **kwargs)


def seat_annotations(engine: Any, seat: str) -> list[Annotation]:
    with Session(engine) as session:
        return list(
            session.scalars(select(Annotation).where(Annotation.seat_revision.like(f"{seat}:%")))
        )


def ledger(engine: Any, account: str) -> list[LLMCostLedger]:
    with Session(engine) as session:
        return list(
            session.scalars(
                select(LLMCostLedger)
                .where(LLMCostLedger.account == account)
                .order_by(LLMCostLedger.created_at)
            )
        )


# --- seat configuration -----------------------------------------------------------------------


def test_roster_ships_api_and_cli_seats_all_off() -> None:
    terra = INITIAL_ROSTER["bulk-gpt-6.1-terra"]
    assert (terra.provider, terra.model, terra.cli_mode) == ("openai", "gpt-6.1-terra", "api")
    # Bulk seats default to provider Batch APIs (Q9d); the tier-1 seats stay synchronous.
    assert (terra.sources, terra.delivery) == ("all", "batch")
    assert INITIAL_ROSTER["tier1-gpt-6.2-sol"].delivery == "sync"
    assert INITIAL_ROSTER["tier1-claude-sonnet-5-5"].delivery == "sync"
    sol = INITIAL_ROSTER["tier1-gpt-6.2-sol"]
    assert (sol.provider, sol.model, sol.cli_mode, sol.sources) == (
        "openai",
        "gpt-6.2-sol",
        "api",
        "tier1",
    )
    sonnet = INITIAL_ROSTER["tier1-claude-sonnet-5-5"]
    assert (sonnet.provider, sonnet.model, sonnet.cli_mode, sonnet.sources) == (
        "anthropic",
        "claude-sonnet-5-5",
        "api",
        "tier1",
    )
    assert (
        INITIAL_ROSTER["claude-cli-sonnet"].provider,
        INITIAL_ROSTER["claude-cli-sonnet"].model,
    ) == (
        "claude",
        "sonnet",
    )
    assert INITIAL_ROSTER["qwen-cli-coder"].provider == "qwen"
    assert INITIAL_ROSTER["qwen-cli-coder"].model == "coder-model"
    new = (
        "bulk-gpt-6.1-terra",
        "tier1-gpt-6.2-sol",
        "tier1-claude-sonnet-5-5",
        "claude-cli-sonnet",
        "qwen-cli-coder",
    )
    for name in new:
        assert INITIAL_ROSTER[name].mode == "off"
        assert recommended_starting_panel_config().seat(name).mode == "off"
    for name in ("bulk-gpt-6.1-terra", "tier1-gpt-6.2-sol", "tier1-claude-sonnet-5-5"):
        assert INITIAL_ROSTER[name].weekly_usd_cap == DEFAULT_API_WEEKLY_USD_CAP


def test_api_seat_keys_parse_and_round_trip_through_yaml() -> None:
    panel = PanelConfig.from_mapping(
        {
            "seats": {
                "paid": {
                    "provider": "anthropic",
                    "model": "claude-haiku-5-5",
                    "cli_mode": "api",
                    "delivery": "sync",
                    "sources": ["wsj_world", "ft_markets", "wsj_world"],
                    "weekly_usd_cap": 7,
                    "max_output_tokens": 4000,
                    "account": "anthropic",  # a first-party seat may name its own account only
                }
            }
        }
    )
    seat = panel.seat("paid")
    assert seat.is_api and seat.delivery == "sync"
    assert seat.sources == ("wsj_world", "ft_markets")
    assert seat.weekly_usd_cap == 7.0 and seat.max_output_tokens == 4000
    assert seat.account == "anthropic"
    assert seat.mode == "off"  # never on unless the owner says so
    # An API seat without a USD cap is still capped.
    assert (
        PanelConfig.from_mapping(
            {"seats": {"p": {"provider": "openai", "model": "gpt-6-luna", "cli_mode": "api"}}}
        )
        .seat("p")
        .weekly_usd_cap
        == DEFAULT_API_WEEKLY_USD_CAP
    )
    # The runner's first-run initialization writes asdict() of every seat; it must parse back.
    from dataclasses import asdict

    rec = recommended_starting_panel_config()
    text = yaml.safe_dump({"seats": {n: asdict(c) for n, c in rec.seats.items()}})
    assert dict(PanelConfig.from_yaml(text).seats) == dict(rec.seats)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"cli_mode": "web"}, "cli_mode"),
        ({"delivery": "batch"}, "only valid for cli_mode 'api'"),
        ({"cli_mode": "api", "provider": "deepseek", "delivery": "batch"}, "has no Batch API"),
        ({"cli_mode": "api", "provider": "openai", "delivery": " Batch "}, "delivery must be"),
        ({"cli_mode": "api", "provider": "openai", "delivery": "async"}, "delivery"),
        ({"sources": "tier2"}, "sources"),
        ({"sources": []}, "must not be empty"),
        ({"sources": ["ok", 3]}, "source slugs"),
        ({"weekly_usd_cap": 5}, "only applies to cli_mode 'api'"),
        ({"cli_mode": "api", "provider": "openai", "weekly_usd_cap": -1}, ">= 0"),
        ({"cli_mode": "api", "provider": "openai", "weekly_usd_cap": "lots"}, "finite number"),
        ({"cli_mode": "api", "provider": "openai", "weekly_usd_cap": True}, "finite number"),
        ({"max_output_tokens": 0}, "max_output_tokens"),
        ({"max_output_tokens": True}, "max_output_tokens"),
        ({"account": "openai"}, "only applies to cli_mode 'api'"),
        ({"cli_mode": "api", "provider": "openai", "account": "Bad Name"}, "account"),
        ({"usd_cap": 1}, "unknown keys"),
        # Owner decision 2026-11-22: a first-party provider is one billing identity.
        ({"cli_mode": "api", "provider": "openai", "account": "openai-b"}, "alternate account"),
        ({"cli_mode": "api", "provider": "anthropic", "account": "openai"}, "alternate account"),
        (
            {"cli_mode": "api", "provider": "openai", "base_url": "https://eu.api.openai.com/v1"},
            "priced endpoint",
        ),
        # One provider-owned key file per provider (sync-resume-r4 advisor ruling 3).
        ({"cli_mode": "api", "provider": "openai", "key_file": "openai-team-key"}, "own key file"),
        (
            {"cli_mode": "api", "provider": "anthropic", "key_file": "openai-api-key"},
            "own key file",
        ),
        (
            {
                "cli_mode": "api",
                "provider": "openai_compat",
                "base_url": "https://llm.example.com/v1",
                "key_file": "anthropic-api-key",
            },
            "shared-key alias",
        ),
        (
            {
                "cli_mode": "api",
                "provider": "openai_compat",
                "base_url": "https://api.openai.com/v1",
            },
            "openai's endpoint",
        ),
        (
            {
                "cli_mode": "api",
                "provider": "openai_compat",
                "base_url": "https://llm.example.com/v1",
                "account": "deepseek",
            },
            "first-party provider deepseek",
        ),
    ],
)
def test_seat_config_validation(raw: dict[str, Any], match: str) -> None:
    seat = {"provider": "agy", "model": "m", **raw}
    with pytest.raises(PanelConfigError, match=match):
        PanelConfig.from_mapping({"seats": {"s": seat}})


COMPAT = {"provider": "openai_compat", "model": "local-model", "cli_mode": "api"}


@pytest.mark.parametrize(
    ("url", "normalized"),
    [
        ("https://llm.example.com/v1/", "https://llm.example.com/v1"),
        ("http://127.0.0.1:1234/v1", "http://127.0.0.1:1234/v1"),
        ("http://localhost:8080/v1", "http://localhost:8080/v1"),
        ("http://[::1]:8080/v1", "http://[::1]:8080/v1"),
    ],
)
def test_openai_compat_seat_options_reach_the_route(url: str, normalized: str) -> None:
    from mi.annotation.runner import route_options

    seat = PanelConfig.from_mapping(
        {
            "seats": {
                "local": {
                    **COMPAT,
                    "base_url": url,
                    "key_file": "local-llm-key",
                    "structured_output": False,
                    "account": "local",
                }
            }
        }
    ).seat("local")
    assert (seat.base_url, seat.key_file, seat.structured_output) == (
        normalized,
        "local-llm-key",
        False,
    )
    options = route_options(seat)
    assert options["base_url"] == normalized and options["key_file"] == "local-llm-key"
    assert options["structured_output"] is False and options["account"] == "local"
    # Unset options stay out of the route, so the provider defaults apply.
    plain = PanelConfig.from_mapping({"seats": {"p": COMPAT}}).seat("p")
    assert not {"base_url", "key_file", "structured_output"} & set(route_options(plain))


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({**COMPAT, "base_url": "http://llm.example.com/v1"}, "loopback"),
        ({**COMPAT, "base_url": "http://10.0.0.5:8080/v1"}, "loopback"),
        ({**COMPAT, "base_url": "ftp://llm.example.com"}, "https URL"),
        ({**COMPAT, "base_url": "https://user:pw@llm.example.com/v1"}, "credentials"),
        ({**COMPAT, "base_url": "https://llm.example.com/v1?key=x"}, "query"),
        ({**COMPAT, "base_url": "https:///v1"}, "https URL"),
        ({**COMPAT, "base_url": 5}, "must be a URL"),
        ({**COMPAT, "key_file": "../openai-api-key"}, "bare file name"),
        ({**COMPAT, "key_file": "secrets/key"}, "bare file name"),
        ({**COMPAT, "key_file": "Key"}, "bare file name"),
        ({**COMPAT, "structured_output": "yes"}, "true or false"),
        ({"provider": "agy", "model": "m", "base_url": "https://x.example"}, "only applies"),
        ({"provider": "agy", "model": "m", "key_file": "k"}, "only applies"),
        ({"provider": "agy", "model": "m", "structured_output": True}, "only applies"),
    ],
)
def test_openai_compat_seat_option_validation(raw: dict[str, Any], match: str) -> None:
    with pytest.raises(PanelConfigError, match=match):
        PanelConfig.from_mapping({"seats": {"s": raw}})


SHARED = {**COMPAT, "key_file": "team-key"}


@pytest.mark.parametrize(
    ("first", "other"),
    [
        # A generic seat with a first-party provider's own key file, under its own account.
        (
            {"provider": "openai", "model": "gpt-6.1-terra"},
            {**COMPAT, "base_url": "https://llm.example.com/v1", "key_file": "openai-api-key"},
        ),
        # Two first-party providers on one key.
        (
            {"provider": "openai", "model": "gpt-6.1-terra"},
            {"provider": "anthropic", "model": "claude-haiku-5-5", "key_file": "openai-api-key"},
        ),
        # Two generic seats on one key file under different accounts.
        (
            {**SHARED, "base_url": "https://a.example.com/v1", "account": "acct-a"},
            {**SHARED, "base_url": "https://b.example.com/v1", "account": "acct-b"},
        ),
    ],
)
def test_seats_sharing_a_key_file_under_different_accounts_are_refused(
    first: dict[str, Any], other: dict[str, Any]
) -> None:
    """Owner decision 2026-11-22: a key is one billing identity. Seats sharing a key file under
    different accounts are refused when the panel loads (a shared-key alias)."""
    seats = {"a": {**first, "cli_mode": "api"}, "b": {**other, "cli_mode": "api"}}
    with pytest.raises(PanelConfigError, match="shared-key alias"):
        PanelConfig.from_mapping({"seats": seats})
    # The same key file under one account is one identity: two seats of one provider, with its
    # own key file (named or by default).
    a = {"provider": "openai", "model": "gpt-6.1-terra", "cli_mode": "api"}
    b = {**a, "model": "gpt-6.2-sol", "key_file": "openai-api-key"}
    panel = PanelConfig.from_mapping({"seats": {"a": a, "b": b}})
    assert {seat_account(panel.seat(n)) for n in ("a", "b")} == {"openai"}


@pytest.mark.db
def test_openai_compat_panel_seat_calls_its_own_endpoint_with_its_key_file(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "local-llm", f"local-{_uid()}"
    api_env(data_root, account=account, models=("local-model",), key=False)
    write_private(data_root, "secrets/local-llm-key", "local-secret-key-123456\n")
    os.chmod(data_root / "secrets" / "local-llm-key", 0o600)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config(
        {
            "seats": {
                name: {
                    **COMPAT,
                    "mode": "manual",  # triage off: owner-triggered only (Q11a)
                    "batch_size": 15,
                    "account": account,
                    "base_url": "http://127.0.0.1:1234/v1",
                    "key_file": "local-llm-key",
                    "triage": "off",  # short fake documents; the Q11a gate has its own tests
                }
            }
        }
    )
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        reply = {"results": [{"doc_id": str(i), "result": ANNOTATION} for i in ids]}
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "local-model",
                "choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 100},
            },
        )

    transport = httpx.MockTransport(handle)
    (report,) = run_panel(
        engine, gate=gate(), seat=name, route_options_hook=lambda cfg: {"transport": transport}
    )
    assert report.completed == 5, report
    (request,) = seen
    assert str(request.url) == "http://127.0.0.1:1234/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer local-secret-key-123456"
    assert json.loads(request.content)["model"] == "local-model"
    assert [e.entry for e in ledger(engine, account)] == ["reserve", "settle"]


# --- tier selector ----------------------------------------------------------------------------


@pytest.mark.db
def test_tier_selector_all_tier1_and_explicit_list(engine: Any, data_root: Path) -> None:
    tier1 = make_source(engine, tier=1)
    picked = make_source(engine, my_pick=True)
    listed = make_source(engine, slug=f"listed-{_uid()}")
    plain = make_source(engine)
    ids = {s.slug: set(make_docs(engine, s, 2)) for s in (tier1, picked, listed, plain)}
    ours = set().union(*ids.values())
    # The owner's list replaces the packaged one entirely.
    write_private(data_root, "etc/tier1_sources.yaml", yaml.safe_dump({"slugs": [listed.slug]}))
    tier1_list = load_tier1_list()
    assert tier1_list.slugs == (listed.slug,)
    storage = StorageSeat("tier-seat", "openai", "api", "gpt-6.2-sol", "high", "api")

    def selected(sources: Any) -> set[uuid.UUID]:
        with Session(engine) as session:
            docs = _missing_documents(
                session, storage, frozenset(), 100_000, set(), sources=sources, tier1=tier1_list
            )
        return {d.id for d in docs} & ours

    assert selected("all") == ours
    assert selected("tier1") == ids[tier1.slug] | ids[picked.slug] | ids[listed.slug]
    assert selected((plain.slug,)) == ids[plain.slug]
    assert selected((plain.slug, tier1.slug)) == ids[plain.slug] | ids[tier1.slug]


def test_packaged_tier1_list_names_premium_sponsr_and_profitking_slugs(data_root: Path) -> None:
    slugs = set(packaged_tier1_list().slugs)
    assert {"wsj_markets", "barrons", "ft_markets", "crimsonanalytics", "tg_profitking"} <= slugs
    assert load_tier1_list().slugs == packaged_tier1_list().slugs  # no override on disk


# --- gate ---------------------------------------------------------------------------------------


def _state(**kw: Any) -> ApiSeatState:
    base: dict[str, Any] = {
        "weekly_used_docs": 0,
        "account": "acct",
        "month": "2026-11",
        "budget_usd": Decimal(100),
        "account_spent_usd": Decimal(0),
        "account_blocked": False,
        "block_reason": None,
        "weekly_usd_spent": Decimal(0),
    }
    return ApiSeatState(**{**base, **kw})


@pytest.mark.parametrize(
    ("state_kw", "seat_kw", "reason"),
    [
        ({}, {}, "ok"),
        ({"weekly_used_docs": 500}, {}, "weekly_cap_exhausted"),
        ({"weekly_used_docs": 498}, {}, "weekly_cap_exhausted"),  # 5-doc batch > 2 remaining
        ({"budget_usd": Decimal(0)}, {}, "budget_disabled"),
        ({"account_blocked": True, "block_reason": "insufficient_quota"}, {}, "billing_blocked"),
        ({"price_error": "no price"}, {}, "no_price"),
        ({"account_spent_usd": Decimal(100)}, {}, "budget_exhausted"),
        ({"weekly_usd_spent": Decimal("10.0")}, {}, "weekly_usd_cap_exhausted"),
        ({"error": "OperationalError: down"}, {}, "cost_ledger_error"),
        ({}, {"mode": "off"}, "seat_mode_off"),
        ({}, {"active_window": "03:00-04:00"}, "outside_active_window"),
    ],
)
def test_api_seat_decision_reasons(
    state_kw: dict[str, Any], seat_kw: dict[str, Any], reason: str
) -> None:
    cfg = SeatConfig(
        **{
            "name": "paid",
            "provider": "openai",
            "model": "gpt-6.2-sol",
            "cli_mode": "api",
            "mode": "auto",
            "weekly_usd_cap": 10.0,
            **seat_kw,
        }
    )
    decision = evaluate_api_seat_decision(cfg, _state(**state_kw), batch_docs=5, now=FIXED_NOW)
    assert decision.reason == reason
    assert decision.allowed is (reason == "ok")
    assert decision.bucket == "acct API" and decision.cli_mode == "api"


def test_api_seat_without_ledger_and_kill_switch_refuse() -> None:
    cfg = SeatConfig(name="p", provider="openai", model="m", cli_mode="api", mode="auto")
    assert evaluate_api_seat_decision(cfg, None, now=FIXED_NOW).reason == "cost_ledger_unavailable"
    killed = evaluate_api_seat_decision(cfg, _state(), now=FIXED_NOW, kill_switch=(True, None))
    assert killed.reason == "kill_switch" and not killed.allowed


@pytest.mark.db
def test_gate_ignores_quota_snapshot_and_build_lanes_for_api_seats(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    write_panel_config({"seats": {name: api_seat(account)}})
    # No quota snapshot at all, and a build lane "running" for every provider.
    monkeypatch.setenv("MI_QUOTA_STATUS_PATH", str(data_root / "missing.json"))
    g = AnnotationQuotaGate(
        now_fn=lambda: FIXED_NOW, ps_fn=lambda: ["codex exec", "claude -p"], engine=engine
    )
    decision = g.check_batch(name, trigger="manual", batch_docs=5)
    assert decision.allowed, decision.reason
    assert decision.account == account and decision.account_budget_usd == 50.0
    assert decision.weekly_usd_cap == 10.0 and decision.weekly_usd_remaining == 10.0
    # Without the engine the gate fails closed before any call.
    assert (
        gate().check_batch(name, trigger="manual", batch_docs=5).reason == "cost_ledger_unavailable"
    )


@pytest.mark.db
def test_suggest_shows_api_ask_seats_with_usd_headroom(engine: Any, data_root: Path) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    write_panel_config({"seats": {name: api_seat(account, mode="ask")}})
    report = gate(engine=engine).suggest(seat=name)
    (suggestion,) = report.suggestions
    assert suggestion.seat == name and suggestion.suggested_docs == 500
    assert "$10.00 of $10.00 weekly seat cap left" in suggestion.prompt
    assert f"account {account}: $50.00 of $50.00 left" in suggestion.prompt
    assert "paid API" in suggestion.prompt
    payload = json.loads(report.to_json())
    assert payload["seats"][0]["cli_mode"] == "api"
    # Without the ledger the seat is shown, not suggested.
    report = gate().suggest(seat=name)
    assert report.suggestions == ()
    assert report.decisions[0].ask_reason == "cost_ledger_unavailable"


# --- runner -----------------------------------------------------------------------------------


@pytest.mark.db
def test_cli_and_api_seats_run_side_by_side_with_tiers_ledger_and_call_log(
    engine: Any,
    data_root: Path,
    write_snapshot: Callable[..., Path],
    cli_inference: list[tuple[str, list[str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_snapshot()
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    premium = make_source(engine, tier=1)
    plain = make_source(engine)
    premium_ids = make_docs(engine, premium, 6)
    plain_ids = make_docs(engine, plain, 6)
    only_sources(monkeypatch, premium, plain)
    # A paid seat on auto requires triage (Q11a): every document has a positive decision, so the
    # tier selector alone keeps the plain documents away from the API seat.
    approve(engine, premium_ids + plain_ids)
    write_panel_config(
        {
            "seats": {
                "claude-sonnet-5-5": {"mode": "auto", "weekly_cap": 500, "batch_size": 15},
                name: api_seat(account, sources="tier1", mode="auto", triage="required"),
            }
        }
    )
    mock = OpenAIMock()
    reports = {r.seat: r for r in run_panel(engine, gate=gate(), route_options_hook=hook(mock))}
    assert reports["claude-sonnet-5-5"].completed == 12, reports
    assert reports[name].completed == 6 and reports[name].status == "ok", reports[name]
    # The API seat only saw tier-1 documents, in one request, with no paid preflight probe.
    assert len(mock.requests) == 1
    body = mock.requests[0]
    assert body["model"] == "gpt-6.2-sol" and body["max_output_tokens"] == 16000
    assert body["reasoning"]["effort"] == "high"
    sent = {str(i) for i in premium_ids}
    assert all(i in body["input"][-1]["content"] for i in sent)
    assert not any(str(i) in body["input"][-1]["content"] for i in plain_ids)
    assert len(cli_inference) == 1 and set(cli_inference[0][1]) == sent | {
        str(i) for i in plain_ids
    }

    rows = seat_annotations(engine, name)
    assert {r.document_id for r in rows} == set(premium_ids)
    assert all(r.ok and r.cli_version == "api" for r in rows)
    assert all(r.resolved_model == "gpt-6.2-sol-2026-11-01" for r in rows)

    entries = ledger(engine, account)
    assert [e.entry for e in entries] == ["reserve", "settle"]
    run_ids = {e.run_id for e in entries}
    assert len(run_ids) == 1 and None not in run_ids
    assert all(e.seat == name for e in entries)
    settle = entries[1]
    assert (settle.input_tokens, settle.cache_read_tokens, settle.output_tokens) == (200, 1000, 300)
    # 200*2 + 1000*0.1 + 300*10 per 1M tokens
    assert Decimal(settle.usd) == Decimal("0.0035")

    with Session(engine) as session:
        api_calls = list(session.scalars(select(LLMCall).where(LLMCall.seat == name)))
        cli_calls = list(
            session.scalars(
                select(LLMCall).where(
                    LLMCall.seat == "claude-sonnet-5-5", LLMCall.run_id.in_(run_ids)
                )
            )
        )
    (api_call,) = api_calls
    assert api_call.mode == "api" and api_call.status == "OK" and api_call.usd is not None
    assert Decimal(api_call.usd) == Decimal("0.0035")
    refs = {ref["id"]: ref for ref in api_call.document_refs}
    assert set(refs) == sent
    from mi.llm.prompt import block_sha256

    with Session(engine) as session:
        doc = session.get(Document, premium_ids[0])
        assert doc is not None
        assert refs[str(doc.id)] == {
            "id": str(doc.id),
            "content_version": 1,
            "text_sha256": doc.text_sha256,
            "block_sha256": block_sha256(to_llm_document(doc)),
        }
    # The CLI seat's call is indexed too, under the same run.
    assert len(cli_calls) == 1 and cli_calls[0].mode == "cli"
    assert len(cli_calls[0].document_refs) == 12


@pytest.mark.db
def test_budget_refusal_happens_before_any_http_request_and_writes_no_attempts(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    # The gate sees an enabled, unspent budget, but one 16k-output reservation does not fit.
    api_env(data_root, account=account, budget=0.05)
    source = make_source(engine)
    make_docs(engine, source, 6)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.status == "blocked"
    assert report.reason.startswith("budget: "), report.reason
    assert mock.requests == []
    assert seat_annotations(engine, name) == []
    assert ledger(engine, account) == []  # refused reservations never touch the ledger
    with Session(engine) as session:
        (call,) = session.scalars(select(LLMCall).where(LLMCall.seat == name))
    assert call.status == "BUDGET" and len(call.document_refs) == 6


@pytest.mark.db
@pytest.mark.parametrize(
    ("setup", "reason"),
    [("disabled", "budget_disabled"), ("no_price", "no_price"), ("no_key", "NOT_CONFIGURED")],
)
def test_gate_refuses_api_seat_before_any_call(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, setup: str, reason: str
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(
        data_root,
        account=account,
        budget=0 if setup == "disabled" else 50,
        models=("gpt-6.1-terra",) if setup == "no_price" else ("gpt-6.2-sol",),
        key=setup != "no_key",
    )
    source = make_source(engine)
    make_docs(engine, source, 6)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    if setup == "no_key":  # a missing key file is a setup error, reported before any attempt
        with pytest.raises(PanelConfigError, match=reason):
            run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    else:
        (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
        assert (report.status, report.reason) == ("blocked", reason)
    assert mock.requests == []
    assert seat_annotations(engine, name) == []


@pytest.mark.db
def test_weekly_usd_cap_blocks_the_seat_before_any_call(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    guard = SpendGuard(engine, now=lambda: FIXED_NOW)
    spent = guard.reserve(
        account=account,
        provider="openai",
        model="gpt-6.2-sol",
        estimate=TokenUsage(input=1000, output=1000),
        seat=name,
    )
    guard.settle(spent, TokenUsage(input=500_000, output=100_000))  # $1 + $1
    source = make_source(engine)
    make_docs(engine, source, 6)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_usd_cap=2.0)}})
    mock = OpenAIMock()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert (report.status, report.reason) == ("blocked", "weekly_usd_cap_exhausted")
    assert mock.requests == [] and seat_annotations(engine, name) == []
    # Raising the cap lets the same seat run.
    write_panel_config({"seats": {name: api_seat(account, weekly_usd_cap=3.0)}})
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.completed == 6 and len(mock.requests) == 1


@pytest.mark.db
def test_weekly_doc_cap_counts_this_seats_attempts_from_the_database(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    make_docs(engine, source, 12)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=5)}})
    mock = OpenAIMock()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.completed == 5 and len(mock.requests) == 1
    assert (report.status, report.reason) == ("blocked", "weekly_cap_exhausted")
    g = gate(engine=engine)
    assert g.weekly_used(name) == 5
    (again,) = run_panel(engine, gate=g, seat=name, route_options_hook=hook(mock))
    assert (again.status, again.reason, again.completed) == ("blocked", "weekly_cap_exhausted", 0)
    assert len(mock.requests) == 1


@pytest.mark.parametrize("written", ["api-x ", " api-x", "\tapi-x\n"])
def test_a_padded_seat_name_is_one_canonical_seat_everywhere(written: str) -> None:
    """Storage spells a seat revision with the stripped seat name; the panel, gate, ledger and
    call log now use the same spelling, whatever surrounds the name in the YAML."""
    panel = PanelConfig.from_mapping({"seats": {written: api_seat("openai")}})
    cfg = panel.seat(written)
    assert cfg.name == "api-x" and panel.seat("api-x") is cfg
    assert written not in panel.seats and panel.seats["api-x"] is cfg
    assert SeatConfig(name=written, provider="openai", model="gpt-6.2-sol").name == "api-x"
    storage = StorageSeat(
        seat=written,
        provider="openai",
        mode="api",
        requested_model="gpt-6.2-sol",
        effort="high",
        cli_version="api",
    )
    assert storage.seat_revision.startswith(f"{cfg.name}:")


@pytest.mark.parametrize(
    "seats",
    [
        {"api-x": api_seat("openai"), "api-x ": api_seat("openai")},
        [{"name": "api-x", **api_seat("openai")}, {"name": " api-x", **api_seat("openai")}],
        [{"name": "api-x", **api_seat("openai")}, {"name": "api-x", **api_seat("openai")}],
    ],
    ids=["mapping", "list", "list-duplicate"],
)
def test_seat_names_that_collide_after_normalization_are_refused(seats: Any) -> None:
    with pytest.raises(PanelConfigError, match="are the same seat 'api-x'"):
        PanelConfig.from_mapping({"seats": seats})
    cfg = SeatConfig(name="api-x", provider="openai", model="gpt-6.2-sol")
    with pytest.raises(PanelConfigError, match="are the same seat 'api-x'"):
        PanelConfig(seats={"api-x": cfg, "api-x ": cfg})


@pytest.mark.db
def test_a_padded_seat_name_keeps_its_stored_attempts_in_the_weekly_doc_cap(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r1 P1: a quoted seat name with a trailing space processed 10 documents under a cap of 5.
    Storage trimmed the name in the seat revision while the gate matched the name as written,
    and the paid reservations were excluded once their results were stored, so the gate saw
    0 used."""
    account, canonical = "openai", f"api-{_uid()}"
    name = f"{canonical} "
    api_env(data_root, account=account)
    source = make_source(engine)
    make_docs(engine, source, 10)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=5)}})
    mock = OpenAIMock()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert (len(mock.requests), report.completed) == (1, 5), report
    assert (report.status, report.reason) == ("blocked", "weekly_cap_exhausted")
    assert gate(engine=engine).weekly_used(name) == gate(engine=engine).weekly_used(canonical) == 5
    assert len(seat_annotations(engine, canonical)) == 5
    assert {e.seat for e in ledger(engine, account)} == {canonical}
    assert [c.seat for c in ok_calls(engine, canonical)] == [canonical]
    (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert (again.status, again.reason, len(mock.requests)) == (
        "blocked",
        "weekly_cap_exhausted",
        1,
    )


@pytest.mark.db
def test_billing_error_blocks_account_without_attempts(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    make_docs(engine, source, 6)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock(
        429, {"error": {"code": "insufficient_quota", "message": "You exceeded your current quota"}}
    )
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.status == "blocked" and report.reason.startswith("billing: "), report.reason
    assert len(mock.requests) == 1 and seat_annotations(engine, name) == []
    assert [e.entry for e in ledger(engine, account)] == ["reserve", "block", "release"]
    # The block is for the provider's (real) month, so check it on the real clock.
    real = AnnotationQuotaGate(ps_fn=lambda: [])
    (again,) = run_panel(engine, gate=real, seat=name, route_options_hook=hook(mock))
    assert (again.status, again.reason) == ("blocked", "billing_blocked")
    assert len(mock.requests) == 1


@pytest.mark.db
def test_sync_billing_block_is_visible_before_capacity_is_released(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.llm.context import call_context
    from mi.llm.providers.openai_api import OpenAIAPI
    from mi.llm.spend import SpendGuard
    from mi.llm.types import BillingExhausted

    account = "openai"
    api_env(data_root, account=account)
    release = SpendGuard.release
    blocks_at_release = []

    def observe_release(guard: SpendGuard, *args: Any, **kwargs: Any) -> None:
        release(guard, *args, **kwargs)
        row = next(row for row in guard.summary().accounts if row.account == account)
        blocks_at_release.append(row.blocked)

    monkeypatch.setattr(SpendGuard, "release", observe_release)
    provider = OpenAIAPI(
        "gpt-6.1-terra",
        "api",
        account=account,
        transport=httpx.MockTransport(
            lambda _: httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
        ),
    )
    with call_context(engine=engine, seat=f"api-{_uid()}"), pytest.raises(BillingExhausted):
        provider.complete("test", "test", {"type": "object"})
    assert blocks_at_release == [True]


# --- mi annotate budget -----------------------------------------------------------------------


@pytest.mark.db
def test_annotate_budget_reports_and_unblocks(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account, budget=40)
    write_panel_config({"seats": {name: api_seat(account, mode="off", weekly_usd_cap=5.0)}})
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    guard = SpendGuard(engine)
    settled = guard.reserve(
        account=account,
        provider="openai",
        model="gpt-6.2-sol",
        estimate=TokenUsage(input=10, output=10),
        seat=name,
    )
    guard.settle(settled, TokenUsage(input=1_000_000, output=100_000))  # $2 + $1
    guard.reserve(
        account=account,
        provider="openai",
        model="gpt-6.2-sol",
        estimate=TokenUsage(output=100_000),  # $1 still reserved
        seat=name,
    )
    guard.block(account, "openai: HTTP 429 insufficient_quota")

    result = CliRunner().invoke(annotate_app, ["budget", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    (acct,) = [a for a in payload["accounts"] if a["account"] == account]
    assert Decimal(acct["budget_usd"]) == 40 and Decimal(acct["settled_usd"]) == 3
    assert Decimal(acct["reserved_usd"]) == 1 and Decimal(acct["remaining_usd"]) == 36
    assert acct["blocked"] is True and "insufficient_quota" in acct["block_reason"]
    (seat,) = [s for s in payload["seats"] if s["seat"] == name]
    assert Decimal(seat["month_usd"]) == 4 and seat["weekly_usd_cap"] == "5.0"
    assert seat["mode"] == "off"

    text = CliRunner().invoke(annotate_app, ["budget"])
    assert text.exit_code == 0, text.output
    line = next(line for line in text.output.splitlines() if line.startswith(account))
    assert "40.00" in line and "BLOCKED" in line
    assert any(line.startswith(name) and "5.00" in line for line in text.output.splitlines())

    refused = CliRunner().invoke(annotate_app, ["budget", "--unblock", account])
    assert refused.exit_code == 2 and "--reason" in refused.output
    unknown = CliRunner().invoke(annotate_app, ["budget", "--unblock", "nope", "--reason", "x"])
    assert unknown.exit_code == 2
    done = CliRunner().invoke(
        annotate_app, ["budget", "--unblock", account, "--reason", "topped up", "--json"]
    )
    assert done.exit_code == 0, done.output
    payload = json.loads(done.stdout.splitlines()[-1])
    (acct,) = [a for a in payload["accounts"] if a["account"] == account]
    assert acct["blocked"] is False
    assert [e.entry for e in ledger(engine, account)][-1] == "unblock"
    assert load_panel_config().seat(name).mode == "off"


# --- restart safety (Codex review r2) -----------------------------------------------------------


@pytest.mark.db
def test_sync_restart_recovers_paid_results_from_the_call_log_without_paying_again(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.annotation.runner as runner

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=5)}})
    mock = OpenAIMock()
    real_store = runner.store_batch_annotations

    def killed(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("items_by_doc_id"):  # the paid call succeeded and was settled
            raise RuntimeError("worker killed before storing annotations")
        return real_store(*args, **kwargs)

    monkeypatch.setattr(runner, "store_batch_annotations", killed)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1 and seat_annotations(engine, name) == []
    assert [e.entry for e in ledger(engine, account)] == ["reserve", "settle"]
    # The paid-but-unstored documents already count against the weekly doc cap.
    decision = gate(engine=engine).check_batch(name, trigger="manual", batch_docs=5)
    assert decision.weekly_used == 5 and decision.reason == "weekly_cap_exhausted"

    monkeypatch.setattr(runner, "store_batch_annotations", real_store)
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1  # no new HTTP request
    assert [e.entry for e in ledger(engine, account)] == ["reserve", "settle"]  # no second charge
    rows = seat_annotations(engine, name)
    assert {r.document_id for r in rows} == set(ids)
    assert all(r.ok and r.cli_version == "api" for r in rows)
    assert all(r.resolved_model == "gpt-6.2-sol-2026-11-01" for r in rows)
    assert report.completed == 5
    assert any(
        line.startswith("sync:") and line.endswith(":recovered=5") for line in report.recovered
    )
    # The cap is still exactly five documents (stored now, no longer pending).
    assert gate(engine=engine).check_batch(name, batch_docs=5).weekly_used == 5

    # Recovery is idempotent: a third run stores nothing more and sends nothing.
    (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1 and len(seat_annotations(engine, name)) == 5
    assert not any("recovered=" in line for line in again.recovered)


def ok_calls(engine: Any, seat: str) -> list[LLMCall]:
    with Session(engine) as session:
        return list(
            session.scalars(
                select(LLMCall)
                .where(LLMCall.seat == seat, LLMCall.status == "OK")
                .order_by(LLMCall.created_at)
            )
        )


def revise(engine: Any, doc_id: uuid.UUID, text: str = "Corrected company update.") -> None:
    """A new version of a stored document (as an edit after a paid call would make it)."""
    with Session(engine) as session:
        doc = session.get(Document, doc_id)
        assert doc is not None
        text = f"{text} {FILLER}"  # Q11a: never a zero-information text for a paid seat
        doc.clean_text = text
        doc.text_sha256 = hashlib.sha256(text.encode()).hexdigest()
        doc.content_version += 1
        session.commit()

    approve(engine, [doc_id])


@pytest.mark.db
def test_reservation_records_the_request_and_its_documents_before_dispatch(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reservation, written before any network I/O, is the durable record of which
    documents a paid call is for: the same references the call log records afterwards."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    at_dispatch: list[tuple[str | None, list[Any]]] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        with Session(engine) as session:
            (reserve,) = session.scalars(
                select(LLMCostLedger).where(
                    LLMCostLedger.seat == name, LLMCostLedger.entry == "reserve"
                )
            )
            at_dispatch.append((reserve.request_id, list(reserve.document_refs)))
        return mock.handle(request)

    mock.transport = httpx.MockTransport(dispatch)
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.completed == 5
    (call,) = ok_calls(engine, name)
    ((request_id, refs),) = at_dispatch
    assert request_id == call.request_id and refs == call.document_refs
    with Session(engine) as session:
        versions = {
            str(i): (doc.content_version, doc.text_sha256)
            for i in ids
            if (doc := session.get(Document, i)) is not None
        }
    assert {r["id"]: (r["content_version"], r["text_sha256"]) for r in refs} == versions


@pytest.mark.db
def test_a_billed_invalid_reply_counts_once_when_its_repair_is_refused(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r14 P1: the first call of a five-document group was billed but invalid, and the money
    guard refused its repair. The runner stopped without storing attempts and the weekly count
    saw zero of five documents, so a later run could pay to process them again."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=5)}})
    mock = OpenAIMock()
    mock.invalid_next = 1  # billed, schema-invalid: MI reserves a repair call
    reserve = SpendGuard.reserve

    def refuse_repair(self: SpendGuard, **kwargs: Any) -> Any:
        if mock.requests and kwargs["seat"] == name:  # the seat's weekly USD cap is used up
            kwargs["seat_weekly_usd_cap"] = Decimal(0)
        return reserve(self, **kwargs)

    monkeypatch.setattr(SpendGuard, "reserve", refuse_repair)
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert (report.status, len(mock.requests)) == ("blocked", 1)
    assert report.reason.startswith("budget: ") and report.failed == 5, report
    rows = seat_annotations(engine, name)
    assert {r.document_id for r in rows} == set(ids) and not any(r.ok for r in rows)
    with Session(engine) as session:
        (billed,) = session.scalars(
            select(LLMCall).where(LLMCall.seat == name, LLMCall.status == "INVALID")
        )
        run = session.get(ExtractionRun, rows[0].extraction_run_id)
        assert run is not None and run.provenance["call_ids"] == [str(billed.id)]
    assert gate(engine=engine).weekly_used(name) == 5
    # A later run never pays to process the same documents again under the five-document cap.
    monkeypatch.setattr(SpendGuard, "reserve", reserve)
    (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert (again.status, again.reason) == ("blocked", "weekly_cap_exhausted")
    assert len(mock.requests) == 1 and gate(engine=engine).weekly_used(name) == 5


@pytest.mark.db
def test_a_refusal_before_any_billed_call_still_writes_no_attempts(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flip side: when the provider rejected the group for billing before inference (its
    reservation released), nothing was processed and no attempt is stored."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=5)}})
    mock = OpenAIMock(402, {"error": {"code": "insufficient_quota"}})
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.status == "blocked" and report.reason.startswith("billing: "), report
    assert len(mock.requests) == 1 and seat_annotations(engine, name) == []
    assert gate(engine=engine).weekly_used(name) == 0


@pytest.mark.db
def test_a_billing_stop_whose_block_failed_stops_a_sibling_seat_before_it_sends(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync-resume-r3 (GPT-6.2-Sol #1, Gemini-Carbon P1, advisor fix 1): a seat hit
    insufficient_quota and the account block could not be written, which aborted the run. The
    next run ordered a sibling seat on the same account first; recovery was scoped to the seat
    that hit the stop, so the sibling sent. Its first paid call now recovers the account's stop:
    refused (a budget block) before any request, the stop and the release written once."""
    from sqlalchemy.exc import OperationalError

    account = "openai"
    stopped_seat, sibling_seat = f"api-a-{_uid()}", f"api-b-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    approve(engine, make_docs(engine, source, 6))  # paid auto seats require triage (Q11a)
    only_sources(monkeypatch, source)
    auto = {"mode": "auto", "triage": "required"}
    write_panel_config(
        {
            "seats": {
                stopped_seat: api_seat(account, model="gpt-6.1-terra", **auto),
                sibling_seat: api_seat(account, priority=10, **auto),  # first in a panel run
            }
        }
    )
    stopped = OpenAIMock(402, {"error": {"code": "insufficient_quota", "message": "no credit"}})
    sibling = OpenAIMock()
    mocks = {stopped_seat: stopped, sibling_seat: sibling}

    def per_seat(cfg: SeatConfig) -> dict[str, Any]:
        return {"transport": mocks[cfg.name].transport} if cfg.is_api else {}

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("block", {}, Exception("block: server closed the connection"))

    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "block", unavailable)
        with pytest.raises(OperationalError, match="server closed the connection"):
            run_panel(engine, gate=gate(), seat=stopped_seat, route_options_hook=per_seat)
    assert len(stopped.requests) == 1
    assert [e.entry for e in ledger(engine, account)] == ["reserve"]  # the stop: archived only

    reports = {r.seat: r for r in run_panel(engine, gate=gate(), route_options_hook=per_seat)}
    assert list(reports) == [sibling_seat, stopped_seat]
    assert reports[sibling_seat].status == "blocked", reports[sibling_seat]
    assert reports[sibling_seat].reason.startswith("budget: ")
    assert "blocked" in reports[sibling_seat].reason
    assert sibling.requests == [] and len(stopped.requests) == 1
    assert [e.entry for e in ledger(engine, account)] == ["reserve", "block", "release"]
    assert seat_annotations(engine, stopped_seat) == []
    assert seat_annotations(engine, sibling_seat) == []


def _truncate_the_next_archive_append(patch: pytest.MonkeyPatch) -> None:
    """The next call-log append writes a frame cut short (e.g. a full disk) and fails."""
    write = rawlog.append

    def truncated(record: Any, when: Any = None) -> Path:
        path = write(record, when)
        path.write_bytes(path.read_bytes()[:-8])
        raise OSError("simulated disk failure during frame append")

    patch.setattr(rawlog, "append", truncated)


@pytest.mark.db
def test_a_truncated_unindexed_paid_call_counts_against_the_weekly_cap(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r14 P1: a five-document paid reply whose archive append was cut short (a truncated
    frame and no call-index row) was skipped on restart, and the same five documents were paid
    for again under a five-document cap."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=5)}})
    mock = OpenAIMock()
    with monkeypatch.context() as patch:
        _truncate_the_next_archive_append(patch)
        with pytest.raises(OSError, match="simulated disk failure"):
            run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1 and not seat_annotations(engine, name)
    (reserve,) = ledger(engine, account)
    assert reserve.entry == "reserve" and len(reserve.document_refs) == 5
    assert gate(engine=engine).weekly_used(name) == 5
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1, (report.status, report.reason, report.completed)
    assert (report.status, report.reason) == ("blocked", "weekly_cap_exhausted")


@pytest.mark.db
def test_an_unresolved_paid_call_holds_its_documents_until_it_is_reconciled(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r14 P1 (selection hold): with weekly capacity to spare, a restart must not pay again for
    the documents of a paid call whose outcome is unknown (its reply was never archived)."""
    import mi.annotation.runner as runner

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})  # 500 documents a week
    mock = OpenAIMock()
    with monkeypatch.context() as patch:
        _truncate_the_next_archive_append(patch)
        with pytest.raises(OSError, match="simulated disk failure"):
            run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    (reserve,) = ledger(engine, account)
    for _ in range(2):
        (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
        assert len(mock.requests) == 1, (report.status, report.reason, report.completed)
        assert f"sync:{reserve.call_id}:unresolved" in report.recovered, report.recovered
        assert (report.status, report.reason) == ("idle", "fewer_than_five_missing_documents")
    assert gate(engine=engine).weekly_used(name) == 5
    # Stale reconciliation settles the reservation at its estimate (the reply is lost): the
    # documents are eligible again, and paying for them again counts again.
    monkeypatch.setattr(runner, "STALE_SYNC_AFTER", timedelta(0))
    (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert again.stale_settled >= 1 and again.completed == 5 and len(mock.requests) == 2
    assert not any(line.endswith(":unresolved") for line in again.recovered), again.recovered
    assert gate(engine=engine).weekly_used(name) == 10


@pytest.mark.db
def test_an_unresolved_paid_call_does_not_hold_a_revised_document(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    docs = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    with monkeypatch.context() as patch:
        _truncate_the_next_archive_append(patch)
        with pytest.raises(OSError, match="simulated disk failure"):
            run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    revise(engine, docs[0])  # the unresolved call never sent this version
    later = make_docs(engine, source, 4)
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 2 and report.completed == 5, report
    assert set(_request_ids(mock.requests[1])) == {str(docs[0]), *map(str, later)}
    assert gate(engine=engine).weekly_used(name) == 5 + 5


@pytest.mark.db
def test_weekly_doc_count_counts_each_possibly_billed_request_document_once(
    engine: Any, data_root: Path
) -> None:
    from mi.core.ids import uuid7

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=50)}})
    ids = make_docs(engine, make_source(engine), 3)
    refs = [{"id": str(i), "content_version": 1, "text_sha256": "0" * 64} for i in ids]
    guard = SpendGuard(engine)

    def reserve(request_id: str, documents: list[dict[str, Any]]) -> Any:
        return guard.reserve(
            account=account,
            provider="openai",
            model="gpt-6.2-sol",
            estimate=TokenUsage(output=10),
            seat=name,
            call_id=uuid7(),
            request_id=request_id,
            documents=documents,
        )

    assert gate(engine=engine).weekly_used(name) == 0
    billed = reserve("request-1", refs)
    guard.settle(billed, TokenUsage(output=5))
    reserve("request-1", refs)  # its repair attempt, outcome unknown: the same request
    assert gate(engine=engine).weekly_used(name) == 3
    never_sent = reserve("request-2", refs[:1])
    guard.release(never_sent, "not sent: ConnectError")
    assert gate(engine=engine).weekly_used(name) == 3
    reserve("request-3", [{"id": "not-a-uuid"}])  # any reference counts, and never breaks it
    assert gate(engine=engine).weekly_used(name) == 4


def _gate_at(moment: datetime, engine: Any) -> AnnotationQuotaGate:
    return AnnotationQuotaGate(now_fn=lambda: moment, ps_fn=lambda: [], engine=engine)


def _backdate_ledger(engine: Any, account: str, moment: datetime) -> None:
    """Give the account's ledger rows the insert time their periods say they were written at
    (the test moved only the guard's clock; PostgreSQL stamped created_at with its own)."""
    trigger = "TRIGGER llm_cost_ledger_append_only"
    with engine.begin() as conn:
        conn.exec_driver_sql(f"ALTER TABLE llm_cost_ledger DISABLE {trigger}")
        conn.execute(
            text("UPDATE llm_cost_ledger SET created_at = :at WHERE account = :account"),
            {"at": moment, "account": account},
        )
        conn.exec_driver_sql(f"ALTER TABLE llm_cost_ledger ENABLE {trigger}")


@pytest.mark.db
def test_a_prior_week_paid_call_replayed_this_week_keeps_its_documents_in_the_prior_week(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r1 P1: the weekly count attributed stored results to their insert time, so replaying five
    results of a call reserved, billed and settled last week used all five slots of this week's
    cap and blocked five fresh documents. Paid documents count in their request's ledger
    periods, which a replay does not change."""
    import mi.annotation.runner as runner

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    paid = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=5)}})
    now = datetime.now(UTC)
    last_week = iso_week_start(now) - timedelta(hours=1)  # Sunday 23:00 UTC, within replay reach
    mock = OpenAIMock()
    with monkeypatch.context() as patch:  # last week: paid and settled, killed before storage
        patch.setattr(SpendGuard, "now", lambda self: last_week)

        def killed(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("worker killed before storage")

        patch.setattr(runner, "store_batch_annotations", killed)
        with pytest.raises(RuntimeError, match="worker killed"):
            run_panel(
                engine, gate=_gate_at(last_week, engine), seat=name, route_options_hook=hook(mock)
            )
    _backdate_ledger(engine, account, last_week)
    week = period_week(last_week)
    assert [(e.entry, e.period_week, e.possible_week_from) for e in ledger(engine, account)] == [
        ("reserve", week, None),
        ("settle", week, None),
    ]
    (call,) = ok_calls(engine, name)
    assert period_week(call.created_at) == week  # billed last week
    assert api_seat_weekly_docs(engine, name, last_week) == 5
    assert api_seat_weekly_docs(engine, name, now) == 0

    current = _gate_at(now, engine)
    (replayed,) = run_panel(engine, gate=current, seat=name, route_options_hook=hook(mock))
    assert any(line.endswith(":recovered=5") for line in replayed.recovered), replayed.recovered
    assert len(mock.requests) == 1
    assert {a.document_id for a in seat_annotations(engine, name) if a.ok} == set(paid)
    # The replayed results are still last week's paid documents; this week's cap is untouched.
    assert api_seat_weekly_docs(engine, name, last_week) == 5
    assert current.weekly_used(name) == 0

    fresh = make_docs(engine, source, 5)
    (report,) = run_panel(engine, gate=current, seat=name, route_options_hook=hook(mock))
    assert (len(mock.requests), report.completed) == (2, 5), report
    assert set(_request_ids(mock.requests[1])) == set(map(str, fresh))
    assert current.weekly_used(name) == 5


@pytest.mark.db
@pytest.mark.parametrize(
    ("close", "next_week_docs"),
    [("open", 5), ("settled_next_week", 5), ("settled_same_week", 0), ("released", 0)],
)
def test_a_paid_request_counts_in_every_week_its_ledger_span_reaches(
    engine: Any, data_root: Path, close: str, next_week_docs: int
) -> None:
    """r1 P1: the gate read reservations made since the start of the week, so a five-document
    call still open in the next week, or settled in it, counted zero there and another five
    documents were authorized under a cap of five. A request counts in every week from its
    reservation's to its settlement's (every week while open), like its USD; a request settled
    or released in its own week does not reach the next."""
    from mi.core.ids import uuid7

    account, seat = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    write_panel_config({"seats": {seat: api_seat(account, weekly_cap=5)}})
    docs = make_docs(engine, make_source(engine), 5)
    started = datetime.now(UTC)
    next_week = iso_week_start(started) + timedelta(days=7, seconds=1)
    guard = SpendGuard(engine, now=lambda: started)
    reservation = guard.reserve(
        account=account,
        provider="openai",
        model="gpt-6.2-sol",
        estimate=TokenUsage(output=100),
        seat=seat,
        call_id=uuid7(),
        request_id=f"request-{_uid()}",
        documents=[{"id": str(d), "content_version": 1, "text_sha256": "0" * 64} for d in docs],
    )
    if close == "settled_next_week":
        guard.settle(reservation, TokenUsage(output=10), billed_at=next_week)
    elif close == "settled_same_week":
        guard.settle(reservation, TokenUsage(output=10), billed_at=started)
    elif close == "released":
        guard.release(reservation, "not sent: ConnectError")
    assert api_seat_weekly_docs(engine, seat, started) == (0 if close == "released" else 5)
    assert api_seat_weekly_docs(engine, seat, next_week) == next_week_docs
    decision = gate(engine=engine).check_batch(seat, trigger="manual", batch_docs=5, now=next_week)
    assert (decision.weekly_used, decision.allowed, decision.reason) == (
        (5, False, "weekly_cap_exhausted") if next_week_docs else (0, True, "ok")
    )


@pytest.mark.db
def test_sync_recovery_keeps_unchanged_batchmates_of_a_revised_document(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r14 P1: a revision of one document after a paid call used to skip the whole call, so the
    other four documents were paid for again. Only the revised document is annotated afresh."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    (paid,) = ok_calls(engine, name)
    revise(engine, ids[0])
    later = make_docs(engine, source, 4)  # with the revised document, a fresh group of five
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert f"sync:{paid.id}:recovered=4" in report.recovered, report.recovered
    assert f"sync:{paid.id}:documents_changed=1" in report.recovered, report.recovered
    # Paid for again: only the revised document (its new version) with the new documents.
    assert len(mock.requests) == 2
    assert set(_request_ids(mock.requests[1])) == {str(ids[0]), *map(str, later)}
    rows = seat_annotations(engine, name)
    ok = {r.document_id: r for r in rows if r.ok}
    assert set(ok) == set(ids) | set(later) and len(rows) == 9
    assert ok[ids[0]].content_version == 2  # never stored from the reply to its old text
    assert all(ok[i].content_version == 1 for i in ids[1:])
    assert [e.entry for e in ledger(engine, account)] == ["reserve", "settle"] * 2


@pytest.mark.db
def test_a_paid_call_archive_references_its_documents_without_copying_them(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync-r1 P1: the append-only call archive stored every paid input document twice, in
    request.prompt and in response.request_body. Both keep references (id, stored version, text
    hash, rendered-block hash) instead; the provider still received the documents."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    marker = f"Private full-content marker {uuid.uuid4()}."
    revise(engine, ids[0], marker)
    mock = OpenAIMock()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.completed == 5
    (call,) = ok_calls(engine, name)
    (record,) = rawlog.read(data_root / call.body_path)
    with Session(engine) as session:
        docs = {d.id: d for d in session.scalars(select(Document).where(Document.id.in_(ids)))}
    assert marker in json.dumps(mock.requests[0])  # sent to the provider
    for archived in (record["request"], record["response"]["request_body"]):
        dumped = json.dumps(archived, ensure_ascii=False)
        assert not any(doc.clean_text in dumped for doc in docs.values()), archived
    from mi.llm.prompt import block_sha256, document_references

    references = document_references(record["documents"])
    assert references in record["request"]["prompt"]
    assert references in record["response"]["request_body"]["input"][-1]["content"]
    assert [ref["id"] for ref in record["documents"]] == _request_ids(mock.requests[0])
    for ref in record["documents"]:
        doc = docs[uuid.UUID(ref["id"])]
        assert (ref["content_version"], ref["text_sha256"]) == (
            doc.content_version,
            doc.text_sha256,
        )
        assert ref["block_sha256"] == block_sha256(to_llm_document(doc))
    assert call.document_refs == record["documents"]
    assert docs[ids[0]].content_version == 2


@pytest.mark.db
def test_sync_recovery_compares_the_rendered_block_hash_not_only_the_version(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive keeps a hash of each rendered block: a title edit that kept the content
    version and text hash still changes what the document renders to, so its paid result is not
    stored for the new rendering, while its unchanged batchmates are recovered."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    (paid,) = ok_calls(engine, name)
    with Session(engine) as session:
        retitled = session.get(Document, ids[0])
        assert retitled is not None
        retitled.title = "Retitled item"
        session.commit()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert f"sync:{paid.id}:recovered=4" in report.recovered, report.recovered
    assert f"sync:{paid.id}:documents_changed=1" in report.recovered, report.recovered
    assert {r.document_id for r in seat_annotations(engine, name)} == set(ids[1:])
    assert len(mock.requests) == 1


@pytest.mark.db
def test_sync_recovery_keeps_paid_results_when_a_batchmate_is_deleted(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r14 P1: deleting one of six documents after a paid call used to skip the whole call, so
    restart paid again for the other five despite an intact archive."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    docs = make_docs(engine, source, 6, gate_approved=False)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(
            engine,
            gate=gate(),
            trial_ids=tuple(docs),
            trial_seats=(name,),
            route_options_hook=hook(mock),
        )
    restore()
    (paid,) = ok_calls(engine, name)
    with Session(engine) as session, session.begin():
        session.delete(session.get(Document, docs[0]))
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1, (report.completed, report.recovered)
    assert f"sync:{paid.id}:recovered=5" in report.recovered, report.recovered
    assert f"sync:{paid.id}:documents_deleted=1" in report.recovered, report.recovered
    assert {row.document_id for row in seat_annotations(engine, name) if row.ok} == set(docs[1:])
    assert report.completed == 5
    assert [e.entry for e in ledger(engine, account)] == ["reserve", "settle"]


@pytest.mark.db
def test_sync_recovery_matches_documents_as_sent_after_redaction(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MI redacts key-shaped strings from everything it sends and logs, so the archived
    request of a document quoting one differs from its unredacted rendering. Recovery compares
    what was sent, and still restores every paid result of the call."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    quoted = "sk-" + "a1" * 12  # synthetic, key-shaped
    ids = make_text_docs(
        engine,
        source,
        [
            f"The filing quoted {quoted} by mistake. {FILLER}",
            *(f"Company update {i}. {FILLER}" for i in range(4)),
        ],
    )
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    assert quoted not in json.dumps(mock.requests[0])  # what the provider saw is redacted
    (paid,) = ok_calls(engine, name)
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert f"sync:{paid.id}:recovered=5" in report.recovered, report.recovered
    assert len(mock.requests) == 1
    assert {r.document_id for r in seat_annotations(engine, name) if r.ok} == set(ids)


@pytest.mark.db
def test_sync_recovery_replays_a_repaired_call_per_document(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paid reply of a repair attempt is recovered from its archived repair prompt, whose
    base prompt still matches the call's prompt_sha, and per document."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    mock.invalid_next = 1  # the first reply fails the schema; its repair is valid
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    assert len(mock.requests) == 2
    (repaired,) = ok_calls(engine, name)
    assert repaired.attempt == 2
    revise(engine, ids[0])
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert f"sync:{repaired.id}:recovered=4" in report.recovered, report.recovered
    assert f"sync:{repaired.id}:documents_changed=1" in report.recovered, report.recovered
    assert len(mock.requests) == 2  # the revised document waits for a group of five
    assert {r.document_id for r in seat_annotations(engine, name) if r.ok} == set(ids[1:])


@pytest.mark.db
@pytest.mark.parametrize("allow", [False, True])
def test_sync_recovery_follows_premium_body_policy(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, allow: bool
) -> None:
    from mi.core.settings import get_settings

    monkeypatch.setenv("MI_PREMIUM_BODIES", "allow" if allow else "withhold")
    get_settings.cache_clear()
    try:
        _assert_sync_recovery_premium_policy(engine, data_root, monkeypatch, allow)
    finally:
        get_settings.cache_clear()


def _assert_sync_recovery_premium_policy(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, allow: bool
) -> None:
    """Q10b x Q9b: a crawl through a premium session can mark a stored body in place (same
    version, same text) after a paid call sent it. Such a body is never annotated, so replay
    leaves it out, stores its batchmates' paid results, and the seat keeps running; replay used
    to fail on it and defer the whole seat on every run."""
    from mi.core.redistribution import premium_body_meta

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    (paid,) = ok_calls(engine, name)
    with Session(engine) as session:
        doc = session.get(Document, ids[0])
        assert doc is not None
        doc.meta = {**(doc.meta or {}), **premium_body_meta()}  # version and text unchanged
        session.commit()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert not any(line.startswith("sync_recovery_error") for line in report.recovered), (
        report.recovered
    )
    if allow:
        assert f"sync:{paid.id}:recovered=5" in report.recovered, report.recovered
        assert not any("premium_withheld" in line for line in report.recovered)
        assert report.completed == 5 and len(mock.requests) == 1
        assert {r.document_id for r in seat_annotations(engine, name)} == set(ids)
        return
    assert f"sync:{paid.id}:recovered=4" in report.recovered, report.recovered
    assert f"sync:{paid.id}:premium_withheld=1" in report.recovered, report.recovered
    assert report.completed == 4
    assert len(mock.requests) == 1  # nothing is paid for again, the premium body is never sent
    assert {r.document_id for r in seat_annotations(engine, name)} == set(ids[1:])


@pytest.mark.db
def test_a_reply_that_arrived_with_the_window_closing_is_settled_and_replayed(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restart 2026-11-22 (sync-r2 open case): the night window's WindowExpired landing as the
    dispatch lock closed charged the paid request its estimate and archived its reply as an
    ERROR attempt, so the next run paid for the same documents again. The reply is settled from
    its usage and recorded OK; the run checkpoints, and the next run replays it without a call."""
    from contextlib import contextmanager

    from mi.llm.pricing import load_price_table
    from mi.llm.usage import openai_responses_usage
    from mi.ops.window import WindowExpired

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    real_dispatch = SpendGuard.paid_dispatch

    @contextmanager
    def window_closes_as_the_lock_exits(self: SpendGuard, account_: str, *args: Any) -> Any:
        with real_dispatch(self, account_, *args):
            yield
            raise WindowExpired()

    monkeypatch.setattr(SpendGuard, "paid_dispatch", window_closes_as_the_lock_exits)
    (first,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert (first.status, first.reason) == ("deferred", "host_window_checkpoint")
    assert len(mock.requests) == 1 and seat_annotations(engine, name) == []
    (paid,) = ok_calls(engine, name)
    reserve, settle = ledger(engine, account)
    usage = openai_responses_usage(
        {
            "input_tokens": 1200,
            "input_tokens_details": {"cached_tokens": 1000},
            "output_tokens": 300,
            "output_tokens_details": {"reasoning_tokens": 100},
        }
    )
    charge = load_price_table().price(account, "gpt-6.2-sol").cost(usage)
    assert settle.entry == "settle" and Decimal(settle.usd) == charge < Decimal(reserve.usd)

    monkeypatch.setattr(SpendGuard, "paid_dispatch", real_dispatch)
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert f"sync:{paid.id}:recovered=5" in report.recovered, report.recovered
    assert len(mock.requests) == 1  # replayed, not paid for again
    assert [e.entry for e in ledger(engine, account)] == ["reserve", "settle"]
    assert {r.document_id for r in seat_annotations(engine, name) if r.ok} == set(ids)


@pytest.mark.db
def test_run_panel_settles_stale_sync_reservations_for_api_seats(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import timedelta as _td

    import mi.annotation.runner as runner

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    write_panel_config({"seats": {name: api_seat(account)}})
    source = make_source(engine)
    only_sources(monkeypatch, source)  # no documents: the seat itself stays idle
    guard = SpendGuard(engine)
    orphan = guard.reserve(
        account=account,
        provider="openai",
        model="gpt-6.2-sol",
        estimate=TokenUsage(input=1000, output=1000),
        seat=name,
    )
    monkeypatch.setattr(runner, "STALE_SYNC_AFTER", _td(0))  # the orphan counts as stale
    mock = OpenAIMock()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.stale_settled >= 1 and mock.requests == []
    closing = [e for e in ledger(engine, account) if e.reservation_id == orphan.id]
    assert [e.entry for e in closing] == ["settle"]
    assert Decimal(closing[0].usd) == orphan.usd and "stale" in (closing[0].reason or "")

    # Fail-soft: a ledger error is logged and the run continues.
    def broken(self: SpendGuard, **kwargs: Any) -> Any:
        from sqlalchemy.exc import OperationalError

        raise OperationalError("SELECT 1", {}, Exception("ledger down"))

    monkeypatch.setattr(SpendGuard, "reconcile_stale", broken)
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.stale_settled == 0 and report.status in {"idle", "ok"}


def _crash_after_paid_call(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Kill the next run between the settled paid call and annotation storage."""
    import mi.annotation.runner as runner

    real_store = runner.store_batch_annotations

    def killed(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("items_by_doc_id"):
            raise RuntimeError("worker killed before storing annotations")
        return real_store(*args, **kwargs)

    monkeypatch.setattr(runner, "store_batch_annotations", killed)
    return lambda: monkeypatch.setattr(runner, "store_batch_annotations", real_store)


@pytest.mark.db
@pytest.mark.parametrize(
    "change",
    [
        {"model": "gpt-6.1-terra"},
        {"effort": "low"},
        {"max_output_tokens": 8000},  # inference options are part of the cell identity
        {"structured_output": False},
    ],
)
def test_sync_recovery_never_stores_an_old_seat_revisions_output(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, str]
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    # The owner changes the seat's model or effort before the restart: a new cell identity.
    write_panel_config({"seats": {name: api_seat(account, **change)}})
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    # The old call is never replayed (filtered by provider/model/effort and seat revision).
    assert not any("recovered=" in line for line in report.recovered)
    assert len(mock.requests) == 2  # a fresh call under the new revision
    assert mock.requests[1]["model"] == change.get("model", "gpt-6.2-sol")
    assert mock.requests[1]["max_output_tokens"] == change.get("max_output_tokens", 16000)
    rows = seat_annotations(engine, name)
    assert {r.document_id for r in rows} == set(ids) and len(rows) == 5
    expected_effort = change.get("effort", "high")
    assert all(
        r.requested_model == change.get("model", "gpt-6.2-sol") and r.effort == expected_effort
        for r in rows
    )


@pytest.mark.db
def test_sync_recovery_ignores_calls_logged_without_a_seat_revision(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.annotation.runner as runner

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    real_context = runner.call_context

    def legacy_context(**kwargs: Any) -> Any:  # a call logged before seat_revision existed
        kwargs.pop("seat_revision", None)
        return real_context(**kwargs)

    monkeypatch.setattr(runner, "call_context", legacy_context)
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    monkeypatch.setattr(runner, "call_context", real_context)
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert any(line.endswith(":seat_revision_changed") for line in report.recovered)
    assert len(mock.requests) == 2
    assert {r.document_id for r in seat_annotations(engine, name)} == set(ids)


@pytest.mark.db
def test_sync_recovery_never_replays_an_ingested_call_with_a_discarded_document(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    mock.discard = {str(ids[0])}
    (first,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    rows = seat_annotations(engine, name)
    assert len(rows) == 5 and sum(not r.ok for r in rows) == 1, first
    used = gate(engine=engine).check_batch(name).weekly_used
    for _ in range(2):  # later runs: nothing replayed, nothing re-sent, the cap unchanged
        (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
        assert not any("recovered=" in line for line in again.recovered), again.recovered
    assert len(seat_annotations(engine, name)) == 5 and len(mock.requests) == 1
    assert gate(engine=engine).check_batch(name).weekly_used == used == 5
    with Session(engine) as session:  # the stored run carries the call ids it came from
        from mi.db.models import ExtractionRun

        run = session.get(ExtractionRun, rows[0].extraction_run_id)
        assert run is not None and len(run.provenance["call_ids"]) == 1


@pytest.mark.db
@pytest.mark.parametrize("block", ["kill_switch", "seat_mode_off"])
def test_sync_recovery_waits_while_the_seat_may_not_run(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, block: str
) -> None:
    from mi.annotation.panel import clear_kill_switch, engage_kill_switch

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    if block == "kill_switch":
        engage_kill_switch("test")
    else:
        write_panel_config({"seats": {name: api_seat(account, mode="off")}})
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert f"sync_recovery_skipped:{block}" in report.recovered
    assert (report.status, report.reason) == ("blocked", block)
    assert seat_annotations(engine, name) == [] and len(mock.requests) == 1
    # Once the seat may run again, the paid results are recovered without a new call.
    clear_kill_switch()
    write_panel_config({"seats": {name: api_seat(account)}})
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert {r.document_id for r in seat_annotations(engine, name)} == set(ids)
    assert len(mock.requests) == 1 and report.completed == 5


@pytest.mark.db
def test_sync_recovery_stores_a_newer_paid_result_despite_an_older_discarded_attempt(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    first = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    mock.discard = {str(first[0])}  # call 1: one document's annotation is discarded
    run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert sum(not r.ok for r in seat_annotations(engine, name)) == 1
    later = make_docs(engine, source, 4)
    mock.discard = set()
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):  # call 2 retries first[0]
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    assert len(mock.requests) == 2
    assert str(first[0]) in mock.requests[1]["input"][-1]["content"]
    # The unconsumed paid call counts in full, although first[0] has an earlier attempt.
    assert gate(engine=engine).check_batch(name).weekly_used == 5 + 5

    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 2  # recovered, not paid again
    assert any(line.endswith(":recovered=5") for line in report.recovered), report.recovered
    ok = {r.document_id for r in seat_annotations(engine, name) if r.ok}
    assert ok == set(first) | set(later)
    assert gate(engine=engine).check_batch(name).weekly_used == 5 + 5
    assert [e.entry for e in ledger(engine, account)] == ["reserve", "settle"] * 2


@pytest.mark.db
@pytest.mark.parametrize("limit", [0, -1])
def test_selector_returns_nothing_for_a_nonpositive_limit(
    engine: Any, data_root: Path, limit: int
) -> None:
    source = make_source(engine)
    make_docs(engine, source, 3)
    storage = StorageSeat("limit-seat", "openai", "api", "gpt-6.2-sol", "high", "api")
    with Session(engine) as session:
        assert _missing_documents(session, storage, frozenset(), limit, set()) == []
        assert len(_missing_documents(session, storage, frozenset(), 1, set())) == 1


def _crash_on_any_store(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Kill the run before it stores anything (successes or failed attempts)."""
    import mi.annotation.runner as runner

    real_store = runner.store_batch_annotations

    def killed(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("worker killed before storing annotations")

    monkeypatch.setattr(runner, "store_batch_annotations", killed)
    return lambda: monkeypatch.setattr(runner, "store_batch_annotations", real_store)


@pytest.mark.db
def test_a_malformed_older_call_does_not_block_recovery_of_a_newer_paid_call(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q11a Round 3 (advisor ruling): the malformed older call is no longer skipped on every
    replay (its documents were bought again in the same run); recovery stores it once as a
    failed group and its documents wait for the next run, whose newer paid call is recovered."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    # Call 1: duplicate doc ids (schema-valid, logged OK, split fails); the run dies before
    # storing its failed attempts, so call 1 stays unconsumed in the call log.
    mock.duplicate_next = True
    restore = _crash_on_any_store(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    # Recovery stores call 1 as the live path stores that failed group; nothing is bought.
    (stored,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1, stored.recovered
    assert any(line.endswith(":recovered_failed=5:BatchSplitError") for line in stored.recovered)
    # Call 2, the next run's retry: valid and paid; the run dies before storing it.
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    assert len(mock.requests) == 2 and not any(r.ok for r in seat_annotations(engine, name))

    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 2  # the newer call is recovered, nothing is paid again
    assert not any("BatchSplitError" in line for line in report.recovered), report.recovered
    assert any(line.endswith(":recovered=5") for line in report.recovered), report.recovered
    assert {r.document_id for r in seat_annotations(engine, name) if r.ok} == set(ids)


@pytest.mark.db
def test_a_failed_split_consumes_its_call_so_it_is_never_replayed(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=10)}})
    mock = OpenAIMock()
    mock.duplicate_next = True
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.status == "failed" and report.failed == 5
    rows = seat_annotations(engine, name)
    assert len(rows) == 5 and not any(r.ok for r in rows)
    with Session(engine) as session:
        from mi.db.models import ExtractionRun

        run = session.get(ExtractionRun, rows[0].extraction_run_id)
        (call,) = session.scalars(select(LLMCall).where(LLMCall.seat == name))
        assert run is not None and run.provenance["call_ids"] == [str(call.id)]
    # Consumed: it neither counts twice against the weekly cap nor is replayed.
    assert gate(engine=engine).check_batch(name).weekly_used == 5
    (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert not any(str(call.id) in line for line in again.recovered), again.recovered


def make_text_docs(engine: Any, source: Source, texts: list[str]) -> list[uuid.UUID]:
    with Session(engine) as session:
        docs = [
            Document(
                source_id=source.id,
                title=f"Long {i}",
                clean_text=text,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                available_at=FIXED_NOW - timedelta(minutes=i),
                content_version=1,
                backfill=False,
            )
            for i, text in enumerate(texts)
        ]
        session.add_all(docs)
        session.commit()
        ids = [d.id for d in docs]
    approve(engine, ids)
    return ids


def _ceiling_env(root: Path, account: str, max_input_tokens: int) -> None:
    prices = {
        "input": 2.0,
        "cache_read": 0.1,
        "cache_write": 2.0,
        "output": 10.0,
        "max_input_tokens": max_input_tokens,
    }
    write_private(
        root,
        "etc/llm_pricing.yaml",
        yaml.safe_dump(
            {
                "version": 1,
                "effective_date": "2026-11-18",
                "providers": {account: {"gpt-6.2-sol": prices}},
            }
        ),
    )


def _bound(engine: Any, name: str, ids: list[uuid.UUID]) -> int:
    """The runner's own upper-bound estimate for a request of these documents."""
    from mi.annotation.runner import _request_input_bound, route_options
    from mi.llm.providers.openai_api import OpenAIAPI

    cfg = load_panel_config().seat(name)
    provider = OpenAIAPI(cfg.model, "api", **route_options(cfg))
    with Session(engine) as session:
        docs = [session.get(Document, i) for i in ids]
        return _request_input_bound(provider, [d for d in docs if d is not None])


def _request_ids(body: dict[str, Any]) -> list[str]:
    listed = body["input"][-1]["content"].split("DOCUMENT IDS IN THIS REQUEST: ", 1)[1]
    return json.loads(listed[: listed.index("]") + 1])


@pytest.mark.db
@pytest.mark.parametrize("fits", [5, 7])
def test_an_oversized_group_is_shrunk_under_the_input_ceiling(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, fits: int
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_text_docs(engine, source, [f"Компания {i} сообщила. " * 300 for i in range(10)])
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    ceiling = _bound(engine, name, ids[:fits])
    assert _bound(engine, name, ids[: fits + 1]) > ceiling
    _ceiling_env(data_root, account, ceiling)
    mock = OpenAIMock()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.completed == 10 and report.failed == 0, report
    sizes = [len(_request_ids(body)) for body in mock.requests]
    assert sizes == [fits, 10 - fits]


@pytest.mark.db
def test_a_document_too_large_alone_is_recorded_and_not_reselected(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    (huge,) = make_text_docs(engine, source, ["Очень длинный отчёт. " * 4000])
    small = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    ceiling = _bound(engine, name, small) + 1000
    assert _bound(engine, name, [huge]) > ceiling
    _ceiling_env(data_root, account, ceiling)
    mock = OpenAIMock()
    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.completed == 5 and report.failed == 1, report
    assert len(mock.requests) == 1 and str(huge) not in json.dumps(mock.requests[0])
    (row,) = [r for r in seat_annotations(engine, name) if r.document_id == huge]
    assert not row.ok and row.error is not None
    assert row.error.startswith("too large for gpt-6.2-sol pricing ceiling")
    # Not reselected: the next runs neither send it nor record it again.
    for _ in range(2):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1
    assert len([r for r in seat_annotations(engine, name) if r.document_id == huge]) == 1


@pytest.mark.db
@pytest.mark.parametrize("invalid", ["\x00", "\ud800"], ids=["nul", "lone-surrogate"])
def test_invalid_unicode_in_live_sync_reply_is_stored_and_settled(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 10)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, batch_size=5)}})
    mock = OpenAIMock()
    mock.invalid_char_next = invalid

    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert report.completed == 10 and report.failed == 0, report
    assert len(mock.requests) == 2
    first_ids = set(_request_ids(mock.requests[0]))
    rows = seat_annotations(engine, name)
    assert {r.document_id for r in rows if r.ok} == set(ids)
    for row in rows:
        expected = (
            "The company\ufffd published news."
            if str(row.document_id) in first_ids
            else ANNOTATION["summary_en"]
        )
        assert row.summary_en == expected
    with Session(engine) as session:
        closes = session.scalars(
            select(LLMCostLedger).where(
                LLMCostLedger.account == account, LLMCostLedger.entry == "settle"
            )
        ).all()
    first_request_id = "resp_1\ufffdsuffix" if invalid == "\x00" else "resp_1"
    assert {r.provider_request_id for r in closes if r.usd > 0} == {first_request_id, "resp_2"}


@pytest.mark.db
@pytest.mark.parametrize("older_reply", ["nul", "lone-surrogate", "db-error", "archive-error"])
def test_sync_recovery_isolates_older_call_and_recovers_newer_call(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, older_reply: str
) -> None:
    import zstandard

    import mi.annotation.runner as runner
    import mi.annotation.sync_recovery as recovery

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    first, second = make_source(engine), make_source(engine)
    first_ids, second_ids = make_docs(engine, first, 5), make_docs(engine, second, 5)
    only_sources(monkeypatch, first, second)
    mock = OpenAIMock()
    # Call 1 (first source's documents) is paid; the run dies before storing.
    write_panel_config({"seats": {name: api_seat(account, sources=[first.slug])}})
    restore = _crash_after_paid_call(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    # Call 2 (second source), recovery held back so both calls stay unconsumed; dies too.
    write_panel_config({"seats": {name: api_seat(account, sources=[second.slug])}})
    real_recover = runner._recover_sync_seat
    monkeypatch.setattr(runner, "_recover_sync_seat", lambda *a, **k: set())
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    restore()
    monkeypatch.setattr(runner, "_recover_sync_seat", real_recover)
    assert len(mock.requests) == 2 and seat_annotations(engine, name) == []
    write_panel_config({"seats": {name: api_seat(account, sources=[first.slug, second.slug])}})

    # Emulate a legacy archive written before live reply sanitization was in place.
    path = rawlog.log_path()
    records = list(rawlog.read(path))
    first, second = [record for record in records if record["status"] == "OK"]
    if older_reply == "archive-error":
        read = rawlog.read_day
        failed = False

        def read_archive(when: datetime) -> Any:
            nonlocal failed
            if not failed:
                failed = True
                raise OSError("temporary archive read failure")
            return read(when)

        monkeypatch.setattr(rawlog, "read_day", read_archive)
    elif older_reply == "db-error":
        store = recovery.store_batch_annotations

        def fail_older_insert(session: Session, **kwargs: Any) -> Any:
            written = store(session, **kwargs)
            if {doc.id for doc in kwargs["docs"]} == set(first_ids):
                # PostgreSQL aborts the transaction after the first record's inserts.
                session.execute(text("SELECT CAST('invalid integer' AS integer)"))
            return written

        monkeypatch.setattr(recovery, "store_batch_annotations", fail_older_insert)
    else:
        escaped = r"\u0000" if older_reply == "nul" else r"\ud800"
        first["response"]["text"] = first["response"]["text"].replace(
            ANNOTATION["summary_en"], rf"The company{escaped} published news."
        )
        assert escaped in first["response"]["text"]
        assert escaped not in second["response"]["text"]
        path.write_bytes(
            zstandard.ZstdCompressor().compress(
                "".join(json.dumps(record) + "\n" for record in records).encode()
            )
        )

    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 2  # recovery sends no paid requests
    rows = seat_annotations(engine, name)
    assert f"sync:{second['call_id']}:recovered=5" in report.recovered
    if older_reply in ("db-error", "archive-error"):
        if older_reply == "db-error":
            assert f"sync:{first['call_id']}:storage_error:DataError" in report.recovered
            monkeypatch.setattr(recovery, "store_batch_annotations", store)
        else:
            assert f"sync:{first['call_id']}:archive_error:OSError" in report.recovered
        assert {r.document_id for r in rows} == set(second_ids)
        (retry,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
        assert f"sync:{first['call_id']}:recovered=5" in retry.recovered
        assert len(mock.requests) == 2
        rows = seat_annotations(engine, name)
        assert {r.document_id for r in rows if r.ok} == set(first_ids) | set(second_ids)
        return
    assert f"sync:{first['call_id']}:recovered=5" in report.recovered
    assert {r.document_id for r in rows if r.ok} == set(first_ids) | set(second_ids)
    normalized = [r for r in rows if r.document_id in set(first_ids)]
    assert all(r.summary_en == "The company\ufffd published news." for r in normalized)


@pytest.mark.db
def test_sync_index_insert_failure_rebuilds_call_and_annotations_before_paid_selection(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import SQLAlchemyError

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    docs = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=5)}})
    mock = OpenAIMock()
    dispatch_ids = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        with Session(engine) as session:
            (reserve,) = session.scalars(
                select(LLMCostLedger)
                .where(LLMCostLedger.seat == name, LLMCostLedger.entry == "reserve")
                .order_by(LLMCostLedger.created_at.desc())
                .limit(1)
            )
            dispatch_ids.append(reserve.call_id)
        return mock.handle(request)

    mock.transport = httpx.MockTransport(dispatch)

    def index_unavailable(engine: Any, record: Any, body_path: str) -> None:
        with Session(engine) as session:
            session.execute(text("DO $$ BEGIN RAISE EXCEPTION USING ERRCODE='40001'; END; $$"))

    with monkeypatch.context() as patch:
        patch.setattr(rawlog, "_insert_row", index_unavailable)
        with pytest.raises(SQLAlchemyError):
            run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1
    (saved,) = [r for r in rawlog.read(rawlog.log_path()) if r["seat"] == name]
    assert saved["status"] == "OK"
    call_id = uuid.UUID(saved["call_id"])
    with Session(engine) as session:
        assert session.get(LLMCall, call_id) is None
        (reserved,) = session.scalars(select(LLMCostLedger).where(LLMCostLedger.seat == name))
    assert reserved.entry == "reserve"

    (replayed,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1 and replayed.completed == 5
    assert {row.document_id for row in seat_annotations(engine, name) if row.ok} == set(docs)
    with Session(engine) as session:
        indexed = session.get(LLMCall, call_id)
        assert indexed is not None and indexed.status == "OK"
        (settled,) = session.scalars(
            select(LLMCostLedger).where(LLMCostLedger.reservation_id == reserved.id)
        )
    assert dispatch_ids == [call_id] and reserved.call_id == settled.call_id == call_id
    assert (settled.entry, settled.usd, settled.price_version) == (
        "settle",
        Decimal(saved["usd"]),
        saved["price_version"],
    )
    assert (
        run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))[0].completed == 0
    )
    assert len(mock.requests) == 1 and list(rawlog.read(rawlog.log_path())) == [saved]


# --- Q9b sync round 2: a received paid reply survives failed bookkeeping -------------------------


def _dispatch_lock_fails_on_exit(patch: pytest.MonkeyPatch) -> None:
    """Every paid dispatch is answered, then the dispatch lock's transaction fails (the database
    connection drops as the lock is released)."""
    from contextlib import contextmanager

    from sqlalchemy.exc import OperationalError

    real = SpendGuard.paid_dispatch

    @contextmanager
    def dispatch(self: SpendGuard, account: str, *args: Any) -> Any:
        with real(self, account, *args):
            yield
            raise OperationalError("COMMIT", {}, Exception("server closed the connection"))

    patch.setattr(SpendGuard, "paid_dispatch", dispatch)


@pytest.mark.db
def test_a_reply_answered_before_the_dispatch_lock_fails_is_stored_not_bought_again(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync-r2 P1: a database failure on dispatch-lock exit after an HTTP 200 charged the
    estimate and archived the attempt without the reply, so sync replay had nothing and the
    next run paid for the same documents again."""
    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    with monkeypatch.context() as patch:
        _dispatch_lock_fails_on_exit(patch)
        (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert (report.status, report.completed, len(mock.requests)) == ("ok", 5, 1), report
    assert {r.document_id for r in seat_annotations(engine, name) if r.ok} == set(ids)
    reserve, settle = ledger(engine, account)
    assert settle.entry == "settle" and Decimal(settle.usd) < Decimal(reserve.usd)  # from usage
    (call,) = ok_calls(engine, name)
    assert call.provider_request_id == "resp_1" and call.reasoning_tokens == 100
    (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1 and again.completed == 0


@pytest.mark.db
def test_a_paid_reply_whose_settlement_fails_is_settled_and_replayed_from_its_archive(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync-r2 P1 (settlement): the database drops after the reply arrived, so neither the
    dispatch lock nor the settlement can be written. The archived attempt is the settlement
    record: the next run settles the reservation from it (the reply's usage, not the estimate)
    and replays the paid result per document instead of paying again."""
    from sqlalchemy.exc import OperationalError, SQLAlchemyError

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account, weekly_cap=5)}})
    mock = OpenAIMock()

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("INSERT", {}, Exception("server closed the connection"))

    with monkeypatch.context() as patch:
        _dispatch_lock_fails_on_exit(patch)
        patch.setattr(SpendGuard, "settle", unavailable)
        with pytest.raises(SQLAlchemyError, match="server closed the connection"):
            run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1 and seat_annotations(engine, name) == []
    (reserve,) = ledger(engine, account)
    assert reserve.entry == "reserve"  # not settled: the reservation still counts in full
    assert gate(engine=engine).weekly_used(name) == 5
    (saved,) = [r for r in rawlog.read(rawlog.log_path()) if r["seat"] == name]
    assert saved["status"] == "OK" and saved["response"]["reservation_id"] == str(reserve.id)
    assert saved["provider_request_id"] == "resp_1"
    assert saved["reasoning"][0]["encrypted_content"] == "gAAAAencrypted"
    assert Decimal(saved["usd"]) < Decimal(reserve.usd)

    (report,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1, (report.status, report.reason, report.recovered)
    assert any(line.endswith(":recovered=5") for line in report.recovered), report.recovered
    assert {r.document_id for r in seat_annotations(engine, name) if r.ok} == set(ids)
    reserve, settle = ledger(engine, account)
    assert (settle.entry, Decimal(settle.usd)) == ("settle", Decimal(saved["usd"]))
    assert str(settle.call_id) == saved["call_id"] and settle.provider_request_id == "resp_1"
    assert gate(engine=engine).weekly_used(name) == 5


def _usage_reported_as(mock: OpenAIMock, input_tokens: str) -> None:
    """Every reply of ``mock`` reports ``usage.input_tokens`` as the raw JSON ``input_tokens``."""
    answer = mock.handle

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(answer(request).content)
        body["usage"]["input_tokens"] = "@@counter@@"
        return httpx.Response(200, content=json.dumps(body).replace('"@@counter@@"', input_tokens))

    mock.transport = httpx.MockTransport(handle)


@pytest.mark.db
@pytest.mark.parametrize(
    "stop", [None, "worker_killed_before_storing", "database_lost_before_settling"]
)
def test_a_paid_reply_with_an_unusable_usage_counter_is_stored_and_never_bought_again(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, stop: str | None
) -> None:
    """sync-resume-r7 P1: a valid reply for five documents reported ``usage.input_tokens`` as
    ``1e1000``, which JSON decodes as an infinite float. Converting it raised OverflowError before
    the usage was checked: the call was archived as ERROR without a charge, stale reconciliation
    charged the estimate, and the next panel run sent the same five documents again. The reply is
    recorded OK and charged its full reservation, and its annotations are stored: by this run, or
    replayed from the call log by the next one when the worker stops first. One request in all."""
    from sqlalchemy.exc import OperationalError, SQLAlchemyError

    import mi.annotation.runner as runner

    account, name = "openai", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    # A weekly cap far above five documents: only the call log can keep them from a second call.
    write_panel_config({"seats": {name: api_seat(account)}})
    mock = OpenAIMock()
    _usage_reported_as(mock, "1e1000")
    real_store = runner.store_batch_annotations

    def killed(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("items_by_doc_id"):  # the paid call was recorded and settled
            raise RuntimeError("worker killed before storing annotations")
        return real_store(*args, **kwargs)

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("INSERT", {}, Exception("server closed the connection"))

    with monkeypatch.context() as patch:
        if stop is None:
            (first,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
            assert (first.status, first.completed, first.failed) == ("ok", 5, 0), first
        elif stop == "worker_killed_before_storing":
            patch.setattr(runner, "store_batch_annotations", killed)
            with pytest.raises(RuntimeError, match="worker killed"):
                run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
        else:
            _dispatch_lock_fails_on_exit(patch)
            patch.setattr(SpendGuard, "settle", unavailable)
            with pytest.raises(SQLAlchemyError, match="server closed the connection"):
                run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1
    reserve = ledger(engine, account)[0]
    (saved,) = [r for r in rawlog.read(rawlog.log_path()) if r["seat"] == name]
    # An answer, charged its full reservation (noted in the record before any ledger write).
    assert saved["status"] == "OK" and saved["response"]["reservation_id"] == str(reserve.id)
    assert Decimal(saved["usd"]) == Decimal(reserve.usd) > 0
    assert saved["input_tokens"] is None and saved["output_tokens"] is None
    assert gate(engine=engine).weekly_used(name) == 5

    # The next run, with every open reservation already due for stale reconciliation.
    monkeypatch.setattr(runner, "STALE_SYNC_AFTER", timedelta(0))
    (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1, (again.status, again.reason, again.recovered)
    assert {r.document_id for r in seat_annotations(engine, name) if r.ok} == set(ids)
    assert len(seat_annotations(engine, name)) == 5
    replayed = any(line.endswith(":recovered=5") for line in again.recovered)
    assert replayed is (stop is not None), again.recovered
    reserve, settle = ledger(engine, account)
    assert (settle.entry, settle.reservation_id) == ("settle", reserve.id)
    assert Decimal(settle.usd) == Decimal(reserve.usd)  # the estimate, charged once
    assert str(settle.call_id) == saved["call_id"]
    (call,) = ok_calls(engine, name)
    assert str(call.id) == saved["call_id"] and Decimal(call.usd) == Decimal(reserve.usd)
    assert gate(engine=engine).weekly_used(name) == 5


def _metadata_reported_as(mock: OpenAIMock, **fields: str) -> None:
    """Every reply of ``mock`` reports each of ``fields`` as the given raw JSON."""
    answer = mock.handle

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(answer(request).content)
        markers = {f"@@{field}@@": token for field, token in fields.items()}
        body.update({field: f"@@{field}@@" for field in fields})
        content = json.dumps(body)
        for marker, token in markers.items():
            content = content.replace(json.dumps(marker), token)
        return httpx.Response(200, content=content)

    mock.transport = httpx.MockTransport(handle)


# Reply metadata that is not usable text, as (field, raw JSON, what MI records for it). The
# escaped lone surrogates decode to strings that neither the call log nor PostgreSQL can encode.
_UNUSABLE_METADATA: dict[str, tuple[str, str, str | None]] = {
    "model-object": ("model", '{"name": "gpt"}', None),
    "id-object": ("id", '{"x": 1}', None),
    "model-number": ("model", "7", None),
    "model-blank": ("model", '"  "', None),
    "model-lone-surrogate": ("model", '"gpt-6.2-sol\\ud800"', "gpt-6.2-sol�"),
    "id-lone-surrogate": ("id", '"resp_1\\ud800"', "resp_1�"),
}


@pytest.mark.db
@pytest.mark.parametrize(
    "stop",
    [None, "worker_killed_before_storing", "database_lost_before_settling", "call_index_lost"],
)
@pytest.mark.parametrize("case", list(_UNUSABLE_METADATA))
def test_a_paid_reply_with_unusable_metadata_is_stored_and_never_bought_again(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, case: str, stop: str | None
) -> None:
    """sync-resume-r7 P1 (metadata): a valid reply for five documents whose ``model`` or ``id``
    was a JSON object was archived OK, but its call-log row could not be written
    (ProgrammingError: cannot adapt type 'dict'). It was never settled, and every later panel run
    failed the same way re-inserting the row from the archive: one request, only a reservation
    in the ledger, no annotations; an object id also stopped every other paid call on the
    account. A lone surrogate failed the row too (UnicodeEncodeError) and the next run bought the
    same documents again; a number or blank text crashed storing the annotations. A reply's model
    and id are kept only as text (else unknown): the reply is recorded OK and settled once from
    its usage, and its annotations are stored under the model it reported (else the one
    requested), by this run or replayed from the call log by the next one, whatever stopped the
    worker. One request in all, and another seat on the account still dispatches."""
    from sqlalchemy.exc import OperationalError, SQLAlchemyError

    import mi.annotation.runner as runner

    field, token, kept = _UNUSABLE_METADATA[case]
    account, name, other = "openai", f"api-{_uid()}", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    # A weekly cap far above five documents: only the call log can keep them from a second call.
    write_panel_config({"seats": {name: api_seat(account), other: api_seat(account)}})
    mock = OpenAIMock()
    _metadata_reported_as(mock, **{field: token})
    real_store = runner.store_batch_annotations

    def killed(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("items_by_doc_id"):  # the paid call was recorded and settled
            raise RuntimeError("worker killed before storing annotations")
        return real_store(*args, **kwargs)

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("INSERT", {}, Exception("server closed the connection"))

    with monkeypatch.context() as patch:
        if stop is None:
            (first,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
            assert (first.status, first.completed, first.failed) == ("ok", 5, 0), first
        elif stop == "worker_killed_before_storing":
            patch.setattr(runner, "store_batch_annotations", killed)
            with pytest.raises(RuntimeError, match="worker killed"):
                run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
        else:
            if stop == "database_lost_before_settling":
                _dispatch_lock_fails_on_exit(patch)
                patch.setattr(SpendGuard, "settle", unavailable)
            else:  # archived, then its call-log row cannot be written: recovery inserts it
                patch.setattr(rawlog, "_insert_row", unavailable)
            with pytest.raises(SQLAlchemyError, match="server closed the connection"):
                run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1
    reserve = ledger(engine, account)[0]
    (saved,) = [r for r in rawlog.read(rawlog.log_path()) if r["seat"] == name]
    recorded = {"model": "gpt-6.2-sol-2026-11-01", "id": "resp_1", field: kept}
    assert saved["status"] == "OK" and saved["response"]["reservation_id"] == str(reserve.id)
    assert (saved["resolved_model"], saved["provider_request_id"]) == (
        recorded["model"],
        recorded["id"],
    )
    # The raw reply keeps what the provider sent (the log writes a lone surrogate as "?").
    sent = json.loads(json.dumps(json.loads(token), ensure_ascii=False).encode(errors="replace"))
    assert json.loads(saved["response"]["body"])[field] == sent
    assert Decimal(saved["usd"]) < Decimal(reserve.usd)  # charged from its usage
    assert gate(engine=engine).weekly_used(name) == 5

    # The next runs, with every open reservation already due for stale reconciliation.
    monkeypatch.setattr(runner, "STALE_SYNC_AFTER", timedelta(0))
    (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1, (again.status, again.reason, again.recovered)
    replayed = any(line.endswith(":recovered=5") for line in again.recovered)
    assert replayed is (stop is not None), again.recovered
    (third,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert len(mock.requests) == 1 and third.completed == 0, third
    annotations = seat_annotations(engine, name)
    assert len(annotations) == 5 and {r.document_id for r in annotations if r.ok} == set(ids)
    assert {r.resolved_model for r in annotations} == {recorded["model"] or "gpt-6.2-sol"}
    reserve, settle = ledger(engine, account)
    assert (settle.entry, settle.reservation_id) == ("settle", reserve.id)
    # Settled once, from the reply's usage (1200 input of which 1000 cached, 300 output).
    assert Decimal(settle.usd) == Decimal(saved["usd"]) < Decimal(reserve.usd)
    assert (settle.input_tokens, settle.cache_read_tokens, settle.output_tokens) == (200, 1000, 300)
    assert str(settle.call_id) == saved["call_id"]
    assert settle.provider_request_id == recorded["id"]
    (call,) = ok_calls(engine, name)
    assert str(call.id) == saved["call_id"] and Decimal(call.usd) == Decimal(settle.usd)
    assert (call.resolved_model, call.provider_request_id) == (recorded["model"], recorded["id"])
    assert gate(engine=engine).weekly_used(name) == 5

    # Another seat on the same account still dispatches, and settles from its own usage.
    (theirs,) = run_panel(engine, gate=gate(), seat=other, route_options_hook=hook(mock))
    assert (theirs.status, theirs.completed, len(mock.requests)) == ("ok", 5, 2), theirs
    assert [r.entry for r in ledger(engine, account)] == ["reserve", "settle"] * 2
    assert SpendGuard(engine).reconcile_stale(older_than=timedelta(0)) == []


@pytest.mark.db
@pytest.mark.parametrize("recovered_by", ["next_run", "other_seat"])
def test_a_reply_archived_with_object_metadata_before_the_fix_is_indexed_settled_and_replayed(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, recovered_by: str
) -> None:
    """Fable sync-resume-r7 ruling: f616bb5 archived a reply's object model and id verbatim, then
    failed to index the call (cannot adapt type 'dict') and left its reservation open. A record
    already written that way is indexed and settled from its archive with both unknown, at the
    charge it notes, and its five annotations are replayed: by the seat's next run (with stale
    reconciliation due at once), or after another seat's paid call on the account first
    recovers the account from it. Nothing is bought twice, and stale reconciliation and account
    recovery stay quiet afterwards."""
    import zstandard
    from sqlalchemy.exc import ProgrammingError

    import mi.annotation.runner as runner

    account, name, other = "openai", f"api-{_uid()}", f"api-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {name: api_seat(account), other: api_seat(account)}})
    mock = OpenAIMock()
    _metadata_reported_as(mock, model='{"name": "gpt"}', id='{"x": 1}')

    def not_adapted(*args: Any, **kwargs: Any) -> Any:  # the call-log insert, as on f616bb5
        raise ProgrammingError("INSERT INTO llm_calls", {}, Exception("cannot adapt type 'dict'"))

    with monkeypatch.context() as patch:
        patch.setattr(rawlog, "_insert_row", not_adapted)
        with pytest.raises(ProgrammingError, match="cannot adapt type"):
            run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    # The record as f616bb5 archived it, with the reply's model and id verbatim.
    path = rawlog.log_path()
    (saved,) = list(rawlog.read(path))
    saved.update(resolved_model={"name": "gpt"}, provider_request_id={"x": 1})
    path.write_bytes(zstandard.ZstdCompressor().compress((json.dumps(saved) + "\n").encode()))
    (reserve,) = ledger(engine, account)  # never settled
    assert ok_calls(engine, name) == [] and Decimal(saved["usd"]) < Decimal(reserve.usd)

    def other_seat_runs() -> None:
        (theirs,) = run_panel(engine, gate=gate(), seat=other, route_options_hook=hook(mock))
        assert (theirs.status, theirs.completed, len(mock.requests)) == ("ok", 5, 2), theirs

    if recovered_by == "other_seat":  # its paid call recovers the account from the archive
        other_seat_runs()
    monkeypatch.setattr(runner, "STALE_SYNC_AFTER", timedelta(0))
    (again,) = run_panel(engine, gate=gate(), seat=name, route_options_hook=hook(mock))
    assert any(line.endswith(":recovered=5") for line in again.recovered), again.recovered
    if recovered_by == "next_run":
        other_seat_runs()
    assert len(mock.requests) == 2
    annotations = seat_annotations(engine, name)
    assert len(annotations) == 5 and {r.document_id for r in annotations if r.ok} == set(ids)
    assert {r.resolved_model for r in annotations} == {"gpt-6.2-sol"}  # the model requested
    (call,) = ok_calls(engine, name)
    assert str(call.id) == saved["call_id"]
    assert (call.resolved_model, call.provider_request_id) == (None, None)
    (settle,) = [r for r in ledger(engine, account) if r.reservation_id == reserve.id]
    assert settle.entry == "settle" and Decimal(settle.usd) == Decimal(saved["usd"])
    assert settle.provider_request_id is None
    assert [r.entry for r in ledger(engine, account)].count("settle") == 2
    guard = SpendGuard(engine)
    guard.recover_account(account)
    assert guard.reconcile_stale(older_than=timedelta(0)) == []


@pytest.mark.db
def test_a_seat_whose_replay_cannot_be_indexed_is_deferred_and_the_panel_runs_on(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fable sync-resume-r7 ruling (ride-along): a database error in a seat's replay (here,
    indexing its archived paid call) aborted the whole panel run, so every seat after it
    stopped too. That seat is deferred (``sync_recovery_error``), sending nothing, and the
    panel's other seats run; its replay stores the paid result on a later run."""
    from sqlalchemy.exc import OperationalError

    account = "openai"
    first, second = f"api-a-{_uid()}", f"api-b-{_uid()}"
    api_env(data_root, account=account)
    source = make_source(engine)
    ids = make_docs(engine, source, 5)
    only_sources(monkeypatch, source)
    approve(engine, ids)  # paid auto seats require triage (Q11a)
    auto = {"mode": "auto", "triage": "required"}
    write_panel_config(
        {"seats": {first: api_seat(account, **auto), second: api_seat(account, **auto)}}
    )
    mock = OpenAIMock()
    real_insert = rawlog._insert_row

    def unindexed(bound: Any, call: Any, body_path: str) -> None:
        if call.get("seat") == first:
            raise OperationalError("INSERT", {}, Exception("server closed the connection"))
        real_insert(bound, call, body_path)

    with monkeypatch.context() as patch:
        patch.setattr(rawlog, "_insert_row", unindexed)
        with pytest.raises(OperationalError, match="server closed the connection"):
            run_panel(engine, gate=gate(), seat=first, route_options_hook=hook(mock))
        # The whole panel, while the first seat's paid call still cannot be indexed.
        reports = {r.seat: r for r in run_panel(engine, gate=gate(), route_options_hook=hook(mock))}
    assert (reports[first].status, reports[first].reason) == ("deferred", "sync_recovery_error")
    assert any(line.startswith("sync_recovery_error:") for line in reports[first].recovered)
    assert (reports[second].status, reports[second].completed) == ("ok", 5), reports[second]
    assert len(mock.requests) == 2 and seat_annotations(engine, first) == []

    (again,) = run_panel(engine, gate=gate(), seat=first, route_options_hook=hook(mock))
    assert any(line.endswith(":recovered=5") for line in again.recovered), again.recovered
    assert {r.document_id for r in seat_annotations(engine, first) if r.ok} == set(ids)
    assert len(mock.requests) == 2
