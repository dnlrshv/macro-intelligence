"""Q9b review fixes (Codex round 1): spend reads, echoed-secret redaction, cache-write pricing,
upper-bound reservations, conservative settlement, stale reservations, OpenAI cache breakpoint."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import ROUND_UP, Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from api_fakes import OPENAI_KEY, Recorder, openai_ok, reply
from llm_fakes import SCHEMA, VALID
from sqlalchemy import Engine, event, select
from sqlalchemy.orm import Session

from mi.db.models import LLMCall, LLMCostLedger
from mi.llm import rawlog
from mi.llm.context import call_context
from mi.llm.pricing import (
    RESERVE_OVERHEAD_TOKENS,
    PriceTable,
    estimate_input_tokens,
    packaged_price_table,
)
from mi.llm.providers import OpenAIAPI, OpenAICompatAPI
from mi.llm.spend import SpendGuard, _account_parts
from mi.llm.types import (
    BillingExhausted,
    BudgetExceeded,
    Document,
    LLMTimeout,
    ProviderError,
    SchemaValidationError,
)
from mi.llm.usage import TokenUsage, openai_responses_usage

DOCS = [Document("doc-1", "Fed holds rates at 4.25%."), Document("doc-2", "ECB cuts by 25bp.")]


@pytest.fixture
def ready(paid_root: Path, engine: Engine) -> Iterator[Engine]:
    with call_context(engine=engine, seat="seat-r", run_id="run-r"):
        yield engine


def _ledger(engine: Engine) -> list[LLMCostLedger]:
    with Session(engine) as s:
        return list(
            s.scalars(select(LLMCostLedger).order_by(LLMCostLedger.created_at, LLMCostLedger.id))
        )


def test_spend_parts_are_read_in_one_statement(engine: Engine) -> None:
    # Two separate SUMs could miss a reservation that settles between them (Codex P0).
    statements: list[str] = []

    def count(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
        if "llm_cost_ledger" in statement:
            statements.append(statement)

    event.listen(engine, "before_cursor_execute", count)
    try:
        with Session(engine) as session:
            assert _account_parts(session, "openai", "2026-11") == (Decimal(0), Decimal(0))
    finally:
        event.remove(engine, "before_cursor_execute", count)
    assert len(statements) == 1


def test_provider_echoed_key_never_reaches_repairs_rows_or_errors(ready: Engine) -> None:
    schema = {
        "$id": "test.kind/1",
        "type": "object",
        "properties": {"kind": {"enum": ["a", "b"]}},
        "required": ["kind"],
        "additionalProperties": False,
    }
    rec = Recorder(
        reply(200, openai_ok(json.dumps({"kind": OPENAI_KEY}))),
        reply(200, openai_ok(json.dumps({"kind": OPENAI_KEY}))),
    )
    with pytest.raises(SchemaValidationError) as caught:
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport, max_repairs=1).complete(
            "t", "Classify.", schema, DOCS
        )
    assert OPENAI_KEY not in str(caught.value) and OPENAI_KEY not in caught.value.last_text
    assert all(OPENAI_KEY not in e for e in caught.value.errors)
    assert len(rec.requests) == 2
    assert OPENAI_KEY not in rec.requests[1].content.decode()  # the repair prompt
    with Session(ready) as s:
        rows = list(s.scalars(select(LLMCall)))
    assert rows and all(OPENAI_KEY not in json.dumps(r.validation_errors) for r in rows)
    assert OPENAI_KEY.encode() not in rawlog.log_path().read_bytes()


def test_openai_cache_writes_are_parsed_and_priced_at_their_rate() -> None:
    usage = openai_responses_usage(
        {
            "input_tokens": 10_000,
            "input_tokens_details": {"cached_tokens": 6_000, "cache_write_tokens": 3_000},
            "output_tokens": 100,
        }
    )
    assert usage == TokenUsage(input=1_000, cache_read=6_000, cache_write=3_000, output=100)
    terra = packaged_price_table().price("openai", "gpt-6.1-terra")
    assert terra.cache_write == Decimal("1.25")
    # 1000*1.00 + 6000*0.05 + 3000*1.25 + 100*5.00 = 5550 per 1M
    assert terra.cost(usage) == Decimal("0.005550")


def test_long_context_rates_apply_above_the_threshold() -> None:
    terra = packaged_price_table().price("openai", "gpt-6.1-terra")
    small = TokenUsage(input=272_000, output=1_000)
    large = TokenUsage(input=272_001, output=1_000)
    assert terra.cost(small) == Decimal("0.277000")  # 272000*1.00 + 1000*5.00
    assert terra.cost(large) == Decimal("0.551502")  # 272001*2.00 + 1000*7.50


def test_unbounded_price_is_refused_before_any_request(ready: Engine) -> None:
    # gpt-6.2-sol has no long-context price: a request that may exceed 272K input is refused.
    rec = Recorder(reply(200, openai_ok(VALID)))
    big = [Document("big", "x" * 300_000)]
    with pytest.raises(BudgetExceeded, match="272000 input tokens"):
        OpenAIAPI("gpt-6.2-sol", transport=rec.transport).complete("t", "S.", SCHEMA, big)
    assert rec.requests == []
    assert _ledger(ready) == []


def test_reservation_is_an_upper_bound_priced_as_cache_writes(ready: Engine) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))
    OpenAIAPI("gpt-6.1-terra", transport=rec.transport, max_output_tokens=1000).complete(
        "t", "S.", SCHEMA, DOCS
    )
    reserve = _ledger(ready)[0]
    body = json.loads(rec.requests[0].content)
    expected_tokens = estimate_input_tokens(json.dumps(body, ensure_ascii=False))
    assert expected_tokens == len(json.dumps(body, ensure_ascii=False).encode())
    assert reserve.input_tokens == 0
    assert reserve.cache_write_tokens == expected_tokens + RESERVE_OVERHEAD_TOKENS
    # Upper bound: every input token (+ overhead) at the highest input rate, output at the
    # highest output rate; Terra's long-context tier is the most expensive one.
    assert Decimal(reserve.usd) == (
        (
            Decimal(expected_tokens + RESERVE_OVERHEAD_TOKENS) * Decimal("2.50")
            + 1000 * Decimal("7.50")
        )
        / Decimal(1_000_000)
    ).quantize(Decimal("0.000001"), rounding=ROUND_UP)


def test_read_error_after_sending_is_charged_not_released(ready: Engine) -> None:
    def drop(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadError("connection reset", request=request)

    with pytest.raises(ProviderError):
        OpenAIAPI("gpt-6.1-terra", transport=Recorder(drop).transport).complete(
            "t", "S.", SCHEMA, DOCS
        )
    reserve, close = _ledger(ready)
    assert close.entry == "settle" and Decimal(close.usd) == Decimal(reserve.usd)


def test_reply_without_usage_is_charged_at_the_estimate(ready: Engine) -> None:
    body = openai_ok(VALID)
    del body["usage"]
    OpenAIAPI("gpt-6.1-terra", transport=Recorder(reply(200, body)).transport).complete(
        "t", "S.", SCHEMA, DOCS
    )
    reserve, close = _ledger(ready)
    assert close.entry == "settle" and Decimal(close.usd) == Decimal(reserve.usd) > 0


def test_stale_open_sync_reservations_are_settled_at_their_estimate(
    paid_root: Path, engine: Engine
) -> None:
    now = datetime.now(UTC)  # rows get the database's now() as created_at
    guard = SpendGuard(engine, now=lambda: now)
    sync = guard.reserve(
        account="openai",
        provider="openai",
        model="gpt-6.1-terra",
        estimate=TokenUsage(cache_write=1000, output=100),
    )
    later = SpendGuard(engine, now=lambda: now + timedelta(days=2))
    assert later.reconcile_stale(older_than=timedelta(hours=24)) == [sync.id]
    assert later.reconcile_stale(older_than=timedelta(hours=24)) == []
    closes = [r for r in _ledger(engine) if r.entry == "settle"]
    assert [c.reservation_id for c in closes] == [sync.id]
    assert Decimal(closes[0].usd) == sync.usd


def test_openai_static_prefix_carries_an_explicit_cache_breakpoint(ready: Engine) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))
    OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    body = json.loads(rec.requests[0].content)
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    developer, user = body["input"]
    (part,) = developer["content"]
    assert part["type"] == "input_text"
    assert part["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert "Fed holds rates" not in part["text"]
    assert "Fed holds rates" in user["content"]


def test_price_table_validates_long_context_and_limits() -> None:
    base = {"input": 1, "cache_read": 0.1, "cache_write": 1.25, "output": 5}
    with pytest.raises(ValueError, match="long_context"):
        PriceTable.from_mapping(
            {
                "effective_date": "2026-11-18",
                "providers": {"openai": {"m": {**base, "long_context": {"input": 2}}}},
            }
        )
    with pytest.raises(ValueError, match="positive integers"):
        PriceTable.from_mapping(
            {
                "effective_date": "2026-11-18",
                "providers": {"openai": {"m": {**base, "max_input_tokens": 0}}},
            }
        )


def test_openai_compat_structured_output_switch(ready: Engine) -> None:
    from api_fakes import chat_ok

    from mi.llm.providers import DeepSeekAPI

    rec = Recorder(reply(200, chat_ok(VALID)))
    DeepSeekAPI("deepseek-chat", transport=rec.transport, structured_output=False).complete(
        "t", "S.", SCHEMA, DOCS
    )
    assert "response_format" not in json.loads(rec.requests[0].content)


def test_budget_cli_reconciles_stale_sync_reservations(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    import mi.db.engine as db_engine
    from mi.annotation.cli import annotate_app

    SpendGuard(engine).reserve(
        account="openai",
        provider="openai",
        model="gpt-6.1-terra",
        estimate=TokenUsage(cache_write=100, output=10),
    )
    later = datetime.now(UTC) + timedelta(days=3)
    monkeypatch.setattr(SpendGuard, "now", lambda self: later)
    real = db_engine.make_engine
    # Only the CLI's engine: fixture teardown (AUTOCOMMIT admin engine) must get a real one.
    monkeypatch.setattr(
        db_engine, "make_engine", lambda *a, **k: real(*a, **k) if a or k else engine
    )
    result = CliRunner().invoke(annotate_app, ["budget", "--reconcile-stale-hours", "24"])
    assert result.exit_code == 0, result.output
    assert "reconciled 1 stale sync reservation" in result.output


# --- Codex review round 2 -------------------------------------------------------------------


def test_reservation_covers_a_price_card_whose_cache_write_rate_is_below_input() -> None:
    table = PriceTable.from_mapping(
        {
            "effective_date": "2026-11-18",
            "providers": {
                "local": {"m": {"input": 1, "cache_read": 0, "cache_write": 0, "output": 1}}
            },
        }
    )
    price = table.price("local", "m")
    estimate = TokenUsage(cache_write=1_000, output=1_000)
    worst = TokenUsage(input=1_000, output=1_000)
    assert price.upper_bound_cost(estimate) >= price.cost(worst) > price.cost(estimate)


def test_gateway_5xx_is_charged_and_4xx_is_released(ready: Engine) -> None:
    for status, entry in ((502, "settle"), (400, "release")):
        rec = Recorder(reply(status, {"error": {"message": "upstream"}}))
        with pytest.raises(Exception):  # noqa: B017 - the error class is not the point here
            OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
        reserve, close = _ledger(ready)[-2:]
        assert close.entry == entry and close.reservation_id == reserve.id
        if entry == "settle":
            assert Decimal(close.usd) == Decimal(reserve.usd)


def test_openai_sync_pins_the_standard_service_tier(ready: Engine) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))
    OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert json.loads(rec.requests[0].content)["service_tier"] == "default"


def test_redaction_covers_mapping_keys() -> None:
    from mi.llm import secrets

    secrets._loaded.add(OPENAI_KEY)
    redacted = secrets.redact({OPENAI_KEY: {"nested": [OPENAI_KEY]}})
    assert OPENAI_KEY not in json.dumps(redacted)


def test_default_deepseek_route_is_priced_at_peak() -> None:
    from mi.llm.router import Routing

    (entry,) = [e for e in Routing.load().route("default") if e.provider == "deepseek"]
    price = packaged_price_table().price("deepseek", entry.model)
    assert entry.model == "deepseek-flash"
    assert (price.input, price.output) == (Decimal("0.30"), Decimal("1.20"))


# --- Gemini review round 2 ------------------------------------------------------------------


def test_interrupted_request_is_charged_and_logged(ready: Engine) -> None:
    from mi.ops.window import WindowExpired

    def interrupt(request: httpx.Request) -> httpx.Response:
        raise WindowExpired()

    with pytest.raises(WindowExpired) as caught:
        OpenAIAPI("gpt-6.1-terra", transport=Recorder(interrupt).transport).complete(
            "t", "S.", SCHEMA, DOCS
        )
    reserve, close = _ledger(ready)
    assert close.entry == "settle" and Decimal(close.usd) == Decimal(reserve.usd)
    assert caught.value.raw["reservation_id"] == str(reserve.id)  # type: ignore[attr-defined]
    (record,) = list(rawlog.read(rawlog.log_path()))
    assert record["status"] == "ERROR" and record["usd"] == str(Decimal(close.usd))


def test_api_probe_is_local_and_never_sends(paid_root: Path) -> None:
    from api_fakes import write_budgets

    rec = Recorder(reply(200, openai_ok(VALID)))
    assert OpenAIAPI("gpt-6.1-terra", transport=rec.transport).probe() == "OK"
    assert OpenAIAPI("no-such-model", transport=rec.transport).probe() == "NOT_CONFIGURED"
    write_budgets(paid_root, {"openai": 0})
    assert OpenAIAPI("gpt-6.1-terra", transport=rec.transport).probe() == "NOT_CONFIGURED"
    assert rec.requests == []


def test_paid_calls_are_refused_on_interactive_paths(paid_root: Path, engine: Engine) -> None:
    from mi.llm.types import NotConfigured

    rec = Recorder(reply(200, openai_ok(VALID)))
    with (
        call_context(engine=engine, seat="brief", paid=False),
        pytest.raises(NotConfigured, match="not allowed"),
    ):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert rec.requests == [] and _ledger(engine) == []


def test_malformed_reply_items_are_charged_not_crashing(ready: Engine) -> None:
    rec = Recorder(reply(200, {"output": [None], "usage": {"input_tokens": 1}}))
    with pytest.raises(ProviderError, match="unexpected response body"):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    reserve, close = _ledger(ready)
    assert close.entry == "settle" and Decimal(close.usd) == Decimal(reserve.usd)


def test_summary_lists_seats_of_a_week_that_started_last_month(
    paid_root: Path, engine: Engine
) -> None:
    monday = datetime(2026, 11, 30, 12, tzinfo=UTC)  # ISO week 2026-W49 spans Nov/Dec
    SpendGuard(engine, now=lambda: monday).reserve(
        account="openai",
        provider="openai",
        model="gpt-6.1-terra",
        seat="straddle",
        estimate=TokenUsage(output=1000),
    )
    tuesday = SpendGuard(engine, now=lambda: datetime(2026, 12, 1, 12, tzinfo=UTC))
    (seat,) = [s for s in tuesday.summary().seats if s.seat == "straddle"]
    # the November reservation is still open, so it also counts in December (Codex r8)
    assert seat.week == "2026-W49" and seat.week_usd > 0 and seat.month_usd == seat.week_usd


def test_brief_calls_bind_the_engine_and_refuse_paid_routes(engine: Engine) -> None:
    from mi.briefs.engine import BriefEngine
    from mi.llm.context import current

    seen: list[Any] = []

    class FakeLLM:
        def complete(self, task: str, prompt: str, schema: Any, docs: Any = ()) -> Any:
            seen.append(current())
            return {"subqueries": []} if task == "brief.plan" else {"claims": []}

    BriefEngine(llm=FakeLLM(), bind=engine, retrieve=lambda q: []).brief("rates")
    assert seen and all(c.engine is engine and c.paid is False and c.seat == "brief" for c in seen)
    assert len({c.run_id for c in seen}) == 1


# --- Codex review round 3 -------------------------------------------------------------------


def test_redacted_transport_errors_do_not_chain_the_original(ready: Engine) -> None:
    import traceback

    def leak(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadError(f"connection reset while sending {OPENAI_KEY}", request=request)

    with pytest.raises(ProviderError) as caught:
        OpenAIAPI("gpt-6.1-terra", transport=Recorder(leak).transport).complete(
            "t", "S.", SCHEMA, DOCS
        )
    formatted = "".join(traceback.format_exception(caught.value))
    assert OPENAI_KEY not in formatted


@pytest.mark.parametrize("usage", [{"total_tokens": 321}, {}, {"input_tokens": "7"}])
def test_unusable_usage_is_charged_its_reservation(ready: Engine, usage: Any) -> None:
    body = openai_ok(VALID)
    body["usage"] = usage
    OpenAIAPI("gpt-6.1-terra", transport=Recorder(reply(200, body)).transport).complete(
        "t", "S.", SCHEMA, DOCS
    )
    reserve, close = _ledger(ready)
    assert close.entry == "settle" and Decimal(close.usd) == Decimal(reserve.usd)


def test_settlement_waits_for_the_call_record(
    ready: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(rawlog, "record", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        OpenAIAPI(
            "gpt-6.1-terra", transport=Recorder(reply(200, openai_ok(VALID))).transport
        ).complete("t", "S.", SCHEMA, DOCS)
    # Not recorded, so not settled: the reservation stays open (counted as spent) for the
    # conservative stale reconciliation; a recorded reply is settled right after its record.
    assert [r.entry for r in _ledger(ready)] == ["reserve"]


@pytest.mark.parametrize(("model", "explicit"), [("gpt-5.5", False), ("gpt-6.1-terra", True)])
def test_explicit_cache_breakpoints_only_where_supported(
    paid_root: Path, model: str, explicit: bool
) -> None:
    api = OpenAIAPI(model)
    prompt = api.render("t", "S.", SCHEMA, DOCS)
    body = api.build_body(prompt, SCHEMA)
    developer = body["input"][0]
    assert ("prompt_cache_options" in body) is explicit
    assert isinstance(developer["content"], list) is explicit
    assert body["prompt_cache_key"].startswith("mi:")


# --- Gemini review round 3 ------------------------------------------------------------------


def test_reply_metadata_is_redacted_before_provenance(ready: Engine) -> None:
    body = openai_ok(VALID, model=f"proxy-{OPENAI_KEY}", resp_id=f"resp_{OPENAI_KEY}")
    result = OpenAIAPI("gpt-6.1-terra", transport=Recorder(reply(200, body)).transport).complete(
        "t", "S.", SCHEMA, DOCS
    )
    assert OPENAI_KEY not in json.dumps(result.provenance.as_dict(), default=str)
    assert all(OPENAI_KEY not in (r.provider_request_id or "") for r in _ledger(ready))


def test_error_text_is_redacted_before_it_is_cut() -> None:
    from mi.llm import secrets
    from mi.llm.failures import failure_error

    secrets._loaded.add(OPENAI_KEY)
    text = "x" * 490 + OPENAI_KEY  # the key straddles the 500-character cut
    message = str(failure_error("cli", text))
    assert OPENAI_KEY[:8] not in message


# --- Codex review round 4 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "usage", "ok"),
    [
        ("responses", {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}, True),
        ("responses", {"input_tokens": 0, "output_tokens": 0, "total_tokens": 321}, False),
        ("responses", {"input_tokens": 100, "output_tokens": 20, "total_tokens": 999}, False),
        (
            "responses",
            {"input_tokens": 10, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 50}},
            False,
        ),
        ("chat", {"prompt_tokens": 40, "completion_tokens": 6}, True),
        ("chat", {"prompt_tokens": 40, "completion_tokens": 0}, False),
        (
            "chat",
            {"prompt_tokens": 40, "completion_tokens": 6, "prompt_cache_hit_tokens": 41},
            False,
        ),
        (
            "anthropic",
            {"input_tokens": 0, "cache_read_input_tokens": 900, "output_tokens": 9},
            True,
        ),
        ("anthropic", {"input_tokens": 0, "output_tokens": 9}, False),
        # Gemini r5: explicit nulls on optional cache counters mean 0
        (
            "anthropic",
            {"input_tokens": 5, "output_tokens": 9, "cache_read_input_tokens": None},
            True,
        ),
        (
            "responses",
            {
                "input_tokens": 5,
                "output_tokens": 9,
                "input_tokens_details": {"cached_tokens": None},
            },
            True,
        ),
    ],
)
def test_billing_usage_must_be_consistent(kind: str, usage: dict[str, Any], ok: bool) -> None:
    from mi.llm.usage import has_billing_usage

    assert has_billing_usage(kind, usage) is ok


def test_contradictory_usage_is_charged_its_reservation(ready: Engine) -> None:
    body = openai_ok(VALID, usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 321})
    OpenAIAPI("gpt-6.1-terra", transport=Recorder(reply(200, body)).transport).complete(
        "t", "S.", SCHEMA, DOCS
    )
    reserve, close = _ledger(ready)
    assert close.entry == "settle" and Decimal(close.usd) == Decimal(reserve.usd)


# --- Codex review round 5 -------------------------------------------------------------------


def test_json_escaped_keys_are_redacted_in_logs_and_repairs(ready: Engine) -> None:
    escaped = "".join(f"\\u{ord(c):04x}" for c in OPENAI_KEY)  # "sk..." in JSON
    schema = {
        "$id": "test.kind/2",
        "type": "object",
        "properties": {"kind": {"enum": ["a", "b"]}},
        "required": ["kind"],
        "additionalProperties": False,
    }
    bad = openai_ok('{"kind": "' + escaped + '"}')
    rec = Recorder(reply(200, bad), reply(200, openai_ok('{"kind": "a"}')))
    OpenAIAPI("gpt-6.1-terra", transport=rec.transport, max_repairs=1).complete(
        "t", "Classify.", schema, DOCS
    )
    second = rec.requests[1].content.decode()
    assert OPENAI_KEY not in json.loads(second)["input"][-1]["content"]
    assert escaped not in second
    archived = rawlog.log_path().read_bytes()
    from mi.llm.rawlog import read

    text = json.dumps(list(read(rawlog.log_path())), ensure_ascii=False)
    assert OPENAI_KEY not in text and escaped not in text and OPENAI_KEY.encode() not in archived


def test_anthropic_pins_the_global_geography(ready: Engine) -> None:
    from api_fakes import anthropic_ok

    from mi.llm.providers import AnthropicAPI

    rec = Recorder(reply(200, anthropic_ok(VALID)))
    AnthropicAPI("claude-sonnet-5-5", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert json.loads(rec.requests[0].content)["inference_geo"] == "global"


# --- Codex review round 6 -------------------------------------------------------------------


def test_slash_escaped_key_never_survives_in_the_archived_body(
    ready: Engine, paid_root: Path
) -> None:
    from api_fakes import chat_ok, write_key

    from mi.llm.providers import DeepSeekAPI
    from mi.llm.rawlog import read

    key = "sk-with/slash/TESTq9b0123456789abcdef"
    write_key(paid_root, "deepseek-api-key", key)
    echoed = key.replace("/", "\\/")
    body = chat_ok(VALID)
    raw_text = json.dumps(body).replace(VALID.replace('"', '\\"'), VALID.replace('"', '\\"'))
    raw_text = raw_text[:-1] + ', "echo": "' + echoed + '"}'
    rec = Recorder(httpx.Response(200, text=raw_text, headers={"content-type": "application/json"}))
    DeepSeekAPI("deepseek-chat", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    (record,) = list(read(rawlog.log_path()))
    archived = json.loads(record["response"]["body"])
    assert key not in json.dumps(archived) and key not in json.dumps(record)
    assert echoed not in rawlog.log_path().read_bytes().decode("utf-8", "replace")


def test_non_default_endpoints_of_a_first_party_provider_are_refused(
    paid_root: Path, engine: Engine
) -> None:
    """A regional or proxy endpoint can bill differently (e.g. OpenAI data-residency uplift),
    and it would need its own account, but a first-party provider is one billing identity
    (owner decision 2026-11-22): the route is refused when it is built, nothing is sent."""
    rec = Recorder(reply(200, openai_ok(VALID)))
    eu = "https://eu.api.openai.com/v1"
    for options in ({"base_url": eu}, {"base_url": eu, "account": "openai-eu"}):
        with pytest.raises(ValueError, match=r"priced endpoint|alternate account"):
            OpenAIAPI("gpt-6.2-sol", transport=rec.transport, **options)
    # Nor does the generic route stand in for it (a shared-key alias of OpenAI's billing).
    with pytest.raises(ValueError, match="openai's endpoint"):
        OpenAICompatAPI("gpt-6.2-sol", transport=rec.transport, base_url=eu, key_file="eu-key")
    assert rec.requests == []


# --- Gemini review round 6 ------------------------------------------------------------------


def test_redaction_keeps_json_valid_with_escapes_and_astral_characters() -> None:
    from mi.llm import secrets

    secrets._loaded.add(OPENAI_KEY)
    payload = {"summary": 'He said "buy"\nnow 🚀 ' + OPENAI_KEY, "n": 1}
    as_ascii = json.dumps(payload)  # "-free but \n, 🚀 escapes
    nested = json.dumps({"text": as_ascii})  # JSON in JSON: double escapes
    for text in (as_ascii, nested):
        redacted = secrets.redact(text)
        decoded = json.loads(redacted)
        inner = json.loads(decoded["text"]) if "text" in decoded else decoded
        assert inner["summary"] == 'He said "buy"\nnow 🚀 [REDACTED]' and inner["n"] == 1
        assert OPENAI_KEY not in redacted


@pytest.mark.parametrize(
    "spelling",
    [
        lambda k: "".join(f"\\u{ord(c):04x}" for c in k),  # all escaped
        lambda k: k[:3] + f"\\u{ord(k[3]):04X}" + k[4:],  # one mid-token escape, upper hex
        lambda k: k.replace("/", "\\/"),  # RFC 8259 solidus escape
        lambda k: "".join(f"\\\\u{ord(c):04x}" for c in k),  # double-escaped (nested)
    ],
)
def test_escaped_spellings_of_a_loaded_key_are_redacted_in_plain_text(spelling: Any) -> None:
    from mi.llm import secrets

    key = "local/Secret-q9b-0123456789abcdef"
    secrets._loaded.add(key)
    text = f"not json: echo {spelling(key)} end"
    assert spelling(key) not in secrets.redact(text)
    assert "[REDACTED]" in secrets.redact(text)


def test_call_log_survives_a_lone_surrogate(data_root: Path) -> None:
    rawlog.append({"request_id": "r", "response": {"text": "broken \ud83d pair"}})
    (record,) = list(rawlog.read(rawlog.log_path()))
    assert record["request_id"] == "r"


def test_compat_non_string_content_is_a_clean_provider_error(ready: Engine) -> None:
    from api_fakes import chat_ok

    from mi.llm.providers import DeepSeekAPI

    body = chat_ok(VALID)
    body["choices"][0]["message"]["content"] = [{"type": "text", "text": VALID}]
    with pytest.raises(ProviderError, match="unexpected response body"):
        DeepSeekAPI("deepseek-chat", transport=Recorder(reply(200, body)).transport).complete(
            "t", "S.", SCHEMA, DOCS
        )


# --- Gemini review round 7 ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        '{"error": "' + OPENAI_KEY + '", "error": {"message": "invalid key"}}',
        '{"answer": "ok", "note": "' + OPENAI_KEY + '", "note": "clean"}',
        '{"\\u0061": "' + OPENAI_KEY + '", "a": "clean"}',
    ],
)
def test_duplicate_json_keys_cannot_hide_a_secret(text: str) -> None:
    from mi.llm import secrets

    secrets._loaded.add(OPENAI_KEY)
    redacted = secrets.redact(text)
    assert OPENAI_KEY not in redacted
    json.loads(redacted)  # still JSON


def test_eval_written_outputs_are_redacted(data_root: Path) -> None:
    from mi.eval.artifacts import write_output
    from mi.llm import secrets

    secrets._loaded.add(OPENAI_KEY)
    out = data_root / "eval-out"
    write_output(out, "report.md", f"leak {OPENAI_KEY}")
    assert OPENAI_KEY not in (out / "report.md").read_text()


# --- Codex review round 8 -------------------------------------------------------------------


def test_backslash_and_quote_keys_escaped_in_mixed_text_are_redacted(
    ready: Engine, paid_root: Path
) -> None:
    from api_fakes import write_key

    from mi.llm.providers import DeepSeekAPI

    key = 'sk-back\\slash"quote-TESTq9b0123456789'
    write_key(paid_root, "deepseek-api-key", key)
    quoted = json.dumps(key)[1:-1]  # backslash and quote JSON-escaped
    rec = Recorder(httpx.Response(502, text=f"Bad gateway; upstream said: {json.dumps(key)}"))
    with pytest.raises(ProviderError) as caught:
        DeepSeekAPI("deepseek-chat", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert quoted not in str(caught.value) and key not in str(caught.value)
    (record,) = list(rawlog.read(rawlog.log_path()))
    archived_body = record["response"]["body"]
    assert archived_body == 'Bad gateway; upstream said: "[REDACTED]"'
    for spelling in (key, quoted, json.dumps(quoted)[1:-1]):
        assert spelling not in archived_body
        assert spelling not in json.dumps(record, ensure_ascii=False)


def test_open_reservations_from_last_month_count_against_this_month(
    paid_root: Path, engine: Engine
) -> None:
    from mi.llm.spend import Budgets

    budgets = Budgets.from_mapping({"monthly_usd": {"openai": "0.03"}})
    late = SpendGuard(engine, budgets=budgets, now=lambda: datetime(2026, 11, 30, 23, tzinfo=UTC))
    late.reserve(
        account="openai",
        provider="openai",
        model="gpt-6.1-terra",
        estimate=TokenUsage(output=4000),  # 4000 x $7.50 (max output rate) = $0.03
    )
    december = SpendGuard(engine, budgets=budgets, now=lambda: datetime(2026, 12, 1, 1, tzinfo=UTC))
    with pytest.raises(BudgetExceeded):
        december.reserve(
            account="openai",
            provider="openai",
            model="gpt-6.1-terra",
            estimate=TokenUsage(output=100),
        )


def test_anthropic_thinking_tokens_are_recorded_not_charged_twice() -> None:
    from mi.llm.usage import anthropic_usage

    usage = anthropic_usage(
        {"input_tokens": 10, "output_tokens": 100, "output_tokens_details": {"thinking_tokens": 60}}
    )
    assert usage.reasoning == 60 and usage.output == 100
    price = packaged_price_table().price("anthropic", "claude-sonnet-5-5")
    assert price.cost(usage) == price.cost(TokenUsage(input=10, output=100))


def test_nul_in_provider_values_never_blocks_the_audit_row(data_root: Path, engine: Engine) -> None:
    rawlog.record(
        {
            "request_id": "r",
            "provider": "openai",
            "model": "m",
            "resolved_model": "gpt\x00x",
            "status": "OK",
            "attempt": 1,
            "task": "t",
            "mode": "api",
        },
        engine=engine,
    )
    from mi.db.models import LLMCall

    with Session(engine) as s:
        (row,) = s.scalars(select(LLMCall)).all()
    assert row.resolved_model == "gpt�x"


# --- Codex review round 9 -------------------------------------------------------------------


def test_settlement_after_month_end_keeps_counting_in_the_new_month(
    paid_root: Path, engine: Engine
) -> None:
    from mi.llm.spend import Budgets

    budgets = Budgets.from_mapping({"monthly_usd": {"openai": "0.05"}})
    november = SpendGuard(
        engine, budgets=budgets, now=lambda: datetime(2026, 11, 30, 23, tzinfo=UTC)
    )
    res = november.reserve(
        account="openai", provider="openai", model="gpt-6.1-terra", estimate=TokenUsage(output=4000)
    )
    december = SpendGuard(engine, budgets=budgets, now=lambda: datetime(2026, 12, 1, 2, tzinfo=UTC))
    before = december.summary().accounts
    december.settle(res, TokenUsage(input=100, output=4000))
    after = december.summary().accounts
    (b,) = [a for a in before if a.account == "openai"]
    (a,) = [a for a in after if a.account == "openai"]
    assert b.spent_usd > 0 and a.spent_usd > 0  # never drops to $0 after settling


def test_nul_in_a_reply_is_replaced_before_it_is_returned_or_stored(ready: Engine) -> None:
    body = openai_ok(json.dumps({"answer": "a\u0000b", "score": 1}))
    result = OpenAIAPI("gpt-6.1-terra", transport=Recorder(reply(200, body)).transport).complete(
        "t", "S.", SCHEMA, DOCS
    )
    assert "\x00" not in result.text
    assert result.data["answer"] == "a\ufffdb"


def test_nul_in_a_raw_billing_error_does_not_lose_the_account_block(ready: Engine) -> None:
    rec = Recorder(httpx.Response(402, content=b"billing\x00denied"))
    provider = OpenAIAPI("gpt-6.1-terra", transport=rec.transport)
    with pytest.raises(BillingExhausted, match="billing\ufffddenied"):
        provider.complete("t", "S.", SCHEMA, DOCS)
    entries = {r.entry: r for r in _ledger(ready)}
    assert entries.keys() == {"reserve", "release", "block"}
    assert entries["block"].reason.endswith("billing\ufffddenied")
    with pytest.raises(BudgetExceeded, match="blocked"):
        provider.complete("t", "S.", SCHEMA, DOCS)
    assert len(rec.requests) == 1


def test_summary_lists_seats_with_only_carried_forward_reservations(
    paid_root: Path, engine: Engine
) -> None:
    october = SpendGuard(engine, now=lambda: datetime(2026, 10, 31, 23, tzinfo=UTC))
    october.reserve(
        account="openai",
        provider="openai",
        model="gpt-6.1-terra",
        seat="carry",
        estimate=TokenUsage(output=1000),
    )
    from mi.llm.spend import Budgets

    november = SpendGuard(
        engine, budgets=Budgets({}), now=lambda: datetime(2026, 11, 18, 12, tzinfo=UTC)
    )
    report = november.summary()
    (seat,) = report.seats
    (account,) = report.accounts
    assert seat.seat == "carry" and account.account == "openai"
    assert seat.week_usd == seat.month_usd == account.reserved_usd > 0


def test_committed_block_refuses_an_already_reserved_sync_dispatch(
    ready: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock = Recorder(reply(200, openai_ok(VALID)))
    api = OpenAIAPI("gpt-6.1-terra", transport=mock.transport)
    make_client = api._client

    def client() -> httpx.Client:
        SpendGuard(ready).block("openai", "billing error committed by another worker")
        return make_client()

    monkeypatch.setattr(api, "_client", client)
    with pytest.raises(BudgetExceeded, match="blocked for"):
        api.complete("t", "Classify.", SCHEMA, DOCS)
    assert mock.requests == []
    reserved, block, released = _ledger(ready)
    assert (reserved.entry, block.entry, released.entry) == ("reserve", "block", "release")
    assert released.reservation_id == reserved.id and released.usd == 0


def test_stale_sync_reconciliation_uses_archived_cost_and_billing_period(
    ready: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.llm.spend import period_month, period_week

    mock = Recorder(reply(200, openai_ok(VALID, usage={"input_tokens": 100, "output_tokens": 12})))

    def interrupt(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("interrupted before settlement")

    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "settle", interrupt)
        with pytest.raises(RuntimeError, match="interrupted before settlement"):
            OpenAIAPI("gpt-6.1-terra", transport=mock.transport).complete(
                "t", "Classify.", SCHEMA, DOCS
            )
    (reserved,) = _ledger(ready)
    (archived,) = rawlog.read_day(datetime.now(UTC))
    later = reserved.created_at + timedelta(days=40)
    guard = SpendGuard(ready, now=lambda: later)
    assert guard.reconcile_stale(older_than=timedelta(days=1)) == [reserved.id]
    _, settled = _ledger(ready)
    assert settled.entry == "settle"
    assert settled.usd == Decimal(archived["usd"]) < reserved.usd
    assert settled.price_version == archived["price_version"]
    assert str(settled.call_id) == archived["call_id"]
    assert (settled.period_month, settled.period_week) == (
        period_month(reserved.created_at),
        period_week(reserved.created_at),
    )


# --- Q9b round 14 (sync split): settlement across a period boundary -----------------------------


@pytest.mark.parametrize("outcome", ["timeout", "gateway_5xx", "reply"])
def test_settlement_crossing_a_period_boundary_counts_in_both_periods(
    ready: Engine, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """A call reserved on Sunday 2026-05-31 whose outcome MI observes on Monday 2026-06-01 may
    have been billed in either month and either ISO week: its charge counts in May and June and
    in 2026-W22 and 2026-W23 (fail closed), never only in the later period."""
    from mi.llm.spend import period_month, period_week

    sunday = datetime(2026, 5, 31, 23, 59, 59, tzinfo=UTC)
    monday = datetime(2026, 6, 1, 0, 0, 1, tzinfo=UTC)
    assert (period_month(sunday), period_week(sunday)) == ("2026-05", "2026-W22")
    assert (period_month(monday), period_week(monday)) == ("2026-06", "2026-W23")
    clock = [sunday]

    def answer(request: httpx.Request) -> httpx.Response:
        clock[0] = monday  # midnight passes while the provider works on the request
        if outcome == "timeout":
            raise httpx.ReadTimeout("reply timed out", request=request)
        if outcome == "gateway_5xx":
            return httpx.Response(502, json={"error": {"message": "upstream gateway error"}})
        return httpx.Response(200, json=openai_ok(VALID))

    seat = "rollover-seat"
    with monkeypatch.context() as patch, call_context(seat=seat):
        patch.setattr(SpendGuard, "now", lambda self: clock[0])
        api = OpenAIAPI("gpt-6.1-terra", transport=httpx.MockTransport(answer))
        if outcome == "reply":
            api.complete("t", "S.", SCHEMA, DOCS)
        else:
            with pytest.raises((LLMTimeout, ProviderError)):
                api.complete("t", "S.", SCHEMA, DOCS)
    reserve, settle = _ledger(ready)
    assert (reserve.period_month, reserve.period_week) == ("2026-05", "2026-W22")
    assert (settle.entry, settle.period_month, settle.period_week) == (
        "settle",
        "2026-06",
        "2026-W23",
    )
    charged = Decimal(settle.usd)
    assert charged > 0
    if outcome != "reply":  # ambiguous: the provider may have billed the full reservation
        assert charged == Decimal(reserve.usd)
    for moment in (sunday, monday):
        summary = SpendGuard(ready, now=lambda at=moment: at).summary(period_month(moment))
        (account,) = [a for a in summary.accounts if a.account == "openai"]
        (row,) = [s for s in summary.seats if s.seat == seat]
        assert (account.settled_usd, account.reserved_usd) == (charged, 0), moment
        assert (row.week, row.week_usd, row.month_usd) == (period_week(moment), charged, charged)


# --- Q9b sync round 2: a received reply survives failed bookkeeping ------------------------------

REASONING_MARKER = "reasoning-kept-through-a-ledger-failure"
REASONING_ITEM = {
    "type": "reasoning",
    "id": "rs_kept",
    "summary": [{"type": "summary_text", "text": REASONING_MARKER}],
    "encrypted_content": "gAAAA-encrypted-kept",
}
BILLED_USAGE = {
    "input_tokens": 100,
    "input_tokens_details": {"cached_tokens": 40},
    "output_tokens": 12,
    "output_tokens_details": {"reasoning_tokens": 5},
}


def _ledger_down(what: str) -> Any:
    from sqlalchemy.exc import OperationalError

    return OperationalError(what, {}, Exception(f"{what}: server closed the connection"))


def _dispatch_lock_fails_on_exit(error: BaseException) -> Any:
    """``SpendGuard.paid_dispatch`` whose lock transaction fails after the request was answered
    (e.g. the database connection drops while the lock is released)."""
    from contextlib import contextmanager

    real = SpendGuard.paid_dispatch

    @contextmanager
    def dispatch(self: SpendGuard, account: str, *args: Any) -> Iterator[None]:
        with real(self, account, *args):
            yield
            raise error

    return dispatch


def _reconciled_later(engine: Engine, reserved: LLMCostLedger) -> LLMCostLedger:
    """Stale reconciliation 40 days later (another month and ISO week); returns the closing
    row it wrote."""
    later = SpendGuard(engine, now=lambda: reserved.created_at + timedelta(days=40))
    assert later.reconcile_stale(older_than=timedelta(days=1)) == [reserved.id]
    closing = [r for r in _ledger(engine) if r.reservation_id == reserved.id]
    assert len(closing) == 1
    return closing[0]


def test_a_reply_received_before_the_dispatch_lock_fails_to_close_is_used_and_settled(
    ready: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync-r2 P1: a database failure leaving the dispatch lock after an HTTP 200 dropped the
    reply from the archive and charged the estimate, so sync replay never saw the paid result.
    The lock's transaction only read the block state; the answered request is processed as
    usual, settled from its usage, and the failure is noted in the archived envelope."""
    rec = Recorder(
        reply(
            200,
            openai_ok(VALID, resp_id="resp_exit", reasoning=[REASONING_ITEM], usage=BILLED_USAGE),
            headers={"x-request-id": "req_exit_header"},
        )
    )
    monkeypatch.setattr(
        SpendGuard, "paid_dispatch", _dispatch_lock_fails_on_exit(_ledger_down("COMMIT"))
    )
    result = OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete(
        "t", "Classify.", SCHEMA, DOCS
    )
    assert result.data == json.loads(VALID) and len(rec.requests) == 1
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "OK" and record["response"]["status_code"] == 200
    assert REASONING_MARKER in record["response"]["body"]
    assert record["reasoning"] == [REASONING_ITEM]
    assert record["provider_request_id"] == "resp_exit"
    assert record["response"]["provider_request_id"] == "req_exit_header"
    assert "OperationalError" in record["response"]["dispatch_error"]
    usage = openai_responses_usage(BILLED_USAGE)
    assert record["usage"] == usage.as_dict() == result.provenance.usage
    reserve, settle = _ledger(ready)
    price = packaged_price_table().price("openai", "gpt-6.1-terra")
    assert settle.entry == "settle" and settle.reservation_id == reserve.id
    assert Decimal(settle.usd) == price.cost(usage) == Decimal(record["usd"]) < reserve.usd
    assert settle.provider_request_id == "resp_exit"
    with Session(ready) as s:
        (row,) = s.scalars(select(LLMCall))
    assert (row.status, row.provider_request_id) == ("OK", "resp_exit")
    assert (row.input_tokens, row.cache_read_tokens, row.output_tokens, row.reasoning_tokens) == (
        60,
        40,
        12,
        5,
    )


def test_an_interrupt_at_dispatch_lock_exit_settles_the_received_reply_from_its_usage(
    ready: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restart 2026-11-22 (sync-r2 open case): the night window's WindowExpired arriving as the
    dispatch lock closed charged the reservation and archived the reply as an ERROR attempt that
    replay ignores. The reply that had arrived is validated, recorded OK (so the next run replays
    it) and settled from its usage, in the reserved recovery time; then the interrupt stops the
    worker."""
    from mi.ops.window import WindowExpired

    rec = Recorder(
        reply(
            200,
            openai_ok(VALID, resp_id="resp_late", reasoning=[REASONING_ITEM], usage=BILLED_USAGE),
            headers={"x-request-id": "req_late_header"},
        )
    )
    monkeypatch.setattr(SpendGuard, "paid_dispatch", _dispatch_lock_fails_on_exit(WindowExpired()))
    with pytest.raises(WindowExpired):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "Classify.", SCHEMA, DOCS)
    assert len(rec.requests) == 1
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "OK" and record["response"]["status_code"] == 200
    assert json.loads(record["response"]["text"]) == json.loads(VALID)
    assert REASONING_MARKER in record["response"]["body"]
    assert record["reasoning"] == [REASONING_ITEM]
    assert record["provider_request_id"] == "resp_late"
    assert record["response"]["provider_request_id"] == "req_late_header"
    assert "WindowExpired" in record["response"]["dispatch_error"]
    usage = openai_responses_usage(BILLED_USAGE)
    assert record["usage"] == usage.as_dict()
    reserve, settle = _ledger(ready)
    price = packaged_price_table().price("openai", "gpt-6.1-terra")
    assert settle.entry == "settle" and settle.reservation_id == reserve.id
    assert Decimal(settle.usd) == price.cost(usage) == Decimal(record["usd"]) < reserve.usd
    assert settle.provider_request_id == "resp_late"
    with Session(ready) as s:
        (row,) = s.scalars(select(LLMCall))
    assert (row.status, row.provider_request_id) == ("OK", "resp_late")


@pytest.mark.parametrize(
    ("status", "payload", "closed"),
    [
        (400, {"error": {"type": "invalid_request_error", "message": "bad"}}, "release"),
        (502, {"error": {"type": "server_error", "message": "upstream"}}, "settle"),
    ],
)
def test_an_interrupt_at_dispatch_lock_exit_keeps_an_error_answers_bookkeeping(
    ready: Engine, monkeypatch: pytest.MonkeyPatch, status: int, payload: Any, closed: str
) -> None:
    """An error answer that arrived with the interrupt is closed as that answer decides (a 4xx
    rejected before inference is released, not charged), then the interrupt stops the worker."""
    from mi.ops.window import WindowExpired

    rec = Recorder(reply(status, payload))
    monkeypatch.setattr(SpendGuard, "paid_dispatch", _dispatch_lock_fails_on_exit(WindowExpired()))
    with pytest.raises(WindowExpired):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "Classify.", SCHEMA, DOCS)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["response"]["status_code"] == status
    reserve, closing = _ledger(ready)
    assert (closing.entry, closing.reservation_id) == (closed, reserve.id)
    assert Decimal(closing.usd) == (0 if closed == "release" else Decimal(reserve.usd))


def _interrupt_while_noting_the_answer(monkeypatch: pytest.MonkeyPatch, where: str) -> Any:
    """The night window's WindowExpired, once, right after the provider's answer arrived:
    while ``_send`` takes its arrival time (``guard.now()``) or notes it (``_received`` decodes,
    redacts and re-serialises the body). Returns the transport handler to answer through."""
    from mi.llm.providers import api_base
    from mi.ops.window import WindowExpired

    answered: list[bool] = []
    interrupted: list[bool] = []

    def once() -> None:
        if answered and not interrupted:
            interrupted.append(True)
            raise WindowExpired()

    if where == "noting_it":
        real_received = api_base._received

        def received(resp: httpx.Response) -> dict[str, Any]:
            once()
            return real_received(resp)

        monkeypatch.setattr(api_base, "_received", received)
    else:
        real_now = SpendGuard.now

        def now(self: SpendGuard) -> datetime:
            once()
            return real_now(self)

        monkeypatch.setattr(SpendGuard, "now", now)

    def answer(response: httpx.Response) -> Any:
        def handler(request: httpx.Request) -> httpx.Response:
            answered.append(True)  # the next guard.now() is the answer's arrival time
            return response

        return handler

    return answer


@pytest.mark.parametrize("where", ["taking_its_arrival_time", "noting_it"])
def test_an_interrupt_while_a_reply_is_noted_keeps_it_replayable_and_settled_from_usage(
    ready: Engine, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """GPT-6.2-Sol r4 P1 (advisor ruling 4): ``_send`` kept the provider's answer only once it
    had taken the arrival time and noted the answer, decoding, redacting and re-serialising the
    whole body. The night window's WindowExpired landing in that work took the no-answer path:
    the reservation was charged its estimate and the attempt archived as an ERROR without the
    reply, so nothing was replayed. The answer is kept the moment ``post()`` returns; noting it
    is finished in the reserved recovery time, and the reply is recorded OK (replayable) and
    settled from its usage before the interrupt stops the worker."""
    from mi.ops.window import WindowExpired

    response = reply(
        200,
        openai_ok(VALID, resp_id="resp_noted", reasoning=[REASONING_ITEM], usage=BILLED_USAGE),
        headers={"x-request-id": "req_noted_header"},
    )
    rec = Recorder(_interrupt_while_noting_the_answer(monkeypatch, where)(response))
    with pytest.raises(WindowExpired):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "Classify.", SCHEMA, DOCS)
    assert len(rec.requests) == 1
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "OK" and record["response"]["status_code"] == 200
    assert json.loads(record["response"]["text"]) == json.loads(VALID)
    assert REASONING_MARKER in record["response"]["body"]
    assert record["reasoning"] == [REASONING_ITEM]
    assert record["provider_request_id"] == "resp_noted"
    assert record["response"]["provider_request_id"] == "req_noted_header"
    assert "WindowExpired" in record["response"]["dispatch_error"]
    assert record["response"]["billed_at"]
    usage = openai_responses_usage(BILLED_USAGE)
    assert record["usage"] == usage.as_dict()
    reserve, settle = _ledger(ready)
    price = packaged_price_table().price("openai", "gpt-6.1-terra")
    assert settle.entry == "settle" and settle.reservation_id == reserve.id
    assert Decimal(settle.usd) == price.cost(usage) == Decimal(record["usd"]) < reserve.usd
    assert settle.provider_request_id == "resp_noted"
    with Session(ready) as s:
        (row,) = s.scalars(select(LLMCall))
    assert (row.status, row.provider_request_id) == ("OK", "resp_noted")


@pytest.mark.parametrize("where", ["taking_its_arrival_time", "noting_it"])
@pytest.mark.parametrize(
    ("status", "payload", "entries"),
    [
        (400, {"error": {"type": "invalid_request_error", "message": "bad"}}, ["release"]),
        (402, {"error": {"code": "insufficient_quota"}}, ["block", "release"]),
        (502, {"error": {"type": "server_error", "message": "upstream"}}, ["settle"]),
    ],
)
def test_an_interrupt_while_an_error_answer_is_noted_keeps_its_bookkeeping(
    ready: Engine,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
    status: int,
    payload: Any,
    entries: list[str],
) -> None:
    """The same interrupt on an error answer charged a request the provider rejected before
    inference its estimate, and never wrote a billing stop. The answer decides: a 4xx is
    released, a billing error stops the account, a 5xx is charged its reservation."""
    from mi.ops.window import WindowExpired

    rec = Recorder(_interrupt_while_noting_the_answer(monkeypatch, where)(reply(status, payload)))
    with pytest.raises(WindowExpired):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "Classify.", SCHEMA, DOCS)
    assert len(rec.requests) == 1
    (record,) = rawlog.read(rawlog.log_path())
    assert record["response"]["status_code"] == status
    reserve, *rest = _ledger(ready)
    assert [r.entry for r in rest] == entries
    closing = rest[-1]
    assert closing.reservation_id == reserve.id
    assert Decimal(closing.usd) == (Decimal(reserve.usd) if status >= 500 else 0)
    if status == 402:
        assert record["response"]["billing_stop"]["blocked"] is True


def _interrupted_before_dispatch(
    monkeypatch: pytest.MonkeyPatch, where: str, interrupt: type[BaseException]
) -> None:
    """``interrupt`` (the night window's WindowExpired, or a KeyboardInterrupt) before the request
    is handed to the HTTP client: as the dispatch lock is entered, or after the lock is taken,
    while it checks the account's archived attempts."""
    from mi.llm import spend

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise interrupt()

    if where == "entering_the_lock":
        monkeypatch.setattr(SpendGuard, "paid_dispatch", interrupted)
    else:
        monkeypatch.setattr(spend, "_require_no_archived_stop", interrupted)


@pytest.mark.parametrize("interrupt", ["WindowExpired", "KeyboardInterrupt"])
@pytest.mark.parametrize("where", ["entering_the_lock", "while_the_lock_checks_the_archive"])
def test_an_interrupt_before_dispatch_releases_the_unsent_request(
    ready: Engine, monkeypatch: pytest.MonkeyPatch, where: str, interrupt: str
) -> None:
    """GPT-6.2-Sol sync-resume-r5 P1 3: the night window's WindowExpired while the dispatch lock
    was being taken took the in-flight path, so a request that was never sent was charged its
    estimate. Dispatch begins when the request is handed to the HTTP client. An interrupt before
    that is a confirmed unsent request: it is noted as released and released at $0 in the
    reserved recovery time, and the interrupt still stops the worker."""
    from mi.ops.window import WindowExpired

    kind = {"WindowExpired": WindowExpired, "KeyboardInterrupt": KeyboardInterrupt}[interrupt]
    _interrupted_before_dispatch(monkeypatch, where, kind)
    rec = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(kind) as caught:
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "Classify.", SCHEMA, DOCS)
    assert type(caught.value) is kind and rec.requests == []
    reserve, release = _ledger(ready)
    assert (release.entry, release.reservation_id) == ("release", reserve.id)
    assert Decimal(release.usd) == 0
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "ERROR" and record["error"].startswith(interrupt)
    assert record["response"]["released"] == f"not sent: {interrupt}"
    assert record.get("usd") is None and "billed_at" not in record["response"]
    assert SpendGuard(ready).reconcile_stale(older_than=timedelta(0)) == []


def test_an_unsent_request_whose_release_failed_is_released_from_its_archive(
    ready: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The release of an interrupted, unsent request is noted in the archived attempt before its
    ledger write. When that write fails, the interrupt still stops the worker, and recovery
    releases the request at $0 from the archive instead of charging its estimate."""
    from mi.ops.window import WindowExpired

    _interrupted_before_dispatch(monkeypatch, "entering_the_lock", WindowExpired)

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise _ledger_down("release")

    rec = Recorder(reply(200, openai_ok(VALID)))
    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "release", unavailable)
        with pytest.raises(WindowExpired) as caught:
            OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete(
                "t", "Classify.", SCHEMA, DOCS
            )
    assert "server closed the connection" in str(caught.value.__cause__)
    assert rec.requests == []
    (reserve,) = _ledger(ready)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["response"]["released"] == "not sent: WindowExpired"
    assert SpendGuard(ready).reconcile_stale(older_than=timedelta(0)) == [reserve.id]
    _, release = _ledger(ready)
    assert (release.entry, release.reservation_id) == ("release", reserve.id)
    assert Decimal(release.usd) == 0


def test_a_billing_stop_whose_block_failed_is_written_by_the_next_paid_call(
    ready: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restart 2026-11-22: the archived attempt of a billing error whose block could not be
    written is enough to stop the account and release the request, which the provider never
    billed. sync-resume-r3 (advisor fix 1): the next paid call on the account recovers it before
    it reserves, on the real dispatch path (this test used to call ``reconcile_sync_reply`` by
    hand): it is refused before any request, and the stop and the release are written once."""
    rec = Recorder(reply(402, {"error": {"code": "insufficient_quota", "message": "no credit"}}))

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise _ledger_down("block")

    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "block", unavailable)
        with pytest.raises(Exception, match="server closed the connection"):
            OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete(
                "t", "Classify.", SCHEMA, DOCS
            )
    (record,) = rawlog.read(rawlog.log_path())
    (reserved,) = _ledger(ready)
    guard = SpendGuard(ready)
    assert not next(a for a in guard.summary().accounts if a.account == "openai").blocked
    with pytest.raises(BudgetExceeded, match="blocked"):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "Classify.", SCHEMA, DOCS)
    entries = {r.entry: r for r in _ledger(ready)}
    assert set(entries) == {"reserve", "block", "release"}
    assert entries["release"].reservation_id == reserved.id and entries["release"].usd == 0
    assert "insufficient_quota" in (entries["block"].reason or "")
    stop = record["response"]["billing_stop"]  # noted before the block that failed
    assert stop["at"] and "blocked" not in stop
    assert len(rec.requests) == 1
    guard.reconcile_sync_reply(reserved.id, record)  # idempotent: nothing more is written
    assert len(_ledger(ready)) == 3


@pytest.mark.parametrize(
    ("case", "status", "body", "failing", "charged"),
    [
        # A refusal is billed from its usage: the archived attempt carries that charge.
        ("refusal", 200, "refusal", "settle", "usage"),
        # A gateway error and an unreadable reply are charged their reservation.
        ("gateway_5xx", 502, "error", "settle", "reservation"),
        ("malformed", 200, "malformed", "settle", "reservation"),
        # Not billed: a failed release or billing block is written from the archived attempt.
        ("rejected_4xx", 400, "error", "release", "released"),
        ("billing_402", 402, "billing", "block", "released"),
        ("billing_402_release", 402, "billing", "release", "released"),
    ],
)
def test_a_received_reply_survives_a_failed_ledger_write(
    ready: Engine,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    status: int,
    body: str,
    failing: str,
    charged: str,
) -> None:
    """sync-r2 P1: a settlement that failed after a refusal dropped its provider request id
    and reasoning from the archive (the error left without the envelope). Whatever ledger write
    fails after the reply arrived, the attempt is archived with the reply as received, and a
    charge MI had decided is recorded there, so reconciliation settles exactly that charge.

    Restart 2026-11-22 (sync-r2 open case): a rejected request (4xx) whose release, or a billing
    error whose account block, could not be written was charged its estimate by stale
    reconciliation. The release and the billing stop are noted in the archived attempt before
    the ledger write, and reconciliation releases it (never charged) and writes the stop, for
    the month the provider reported it, when it had not been written."""
    payload: Any
    if body == "refusal":
        payload = openai_ok(
            VALID,
            resp_id="resp_refused",
            refusal="I can't help with that.",
            reasoning=[REASONING_ITEM],
            usage=BILLED_USAGE,
        )
    elif body == "malformed":
        payload = {"id": "resp_malformed", "output": "not a list", "note": REASONING_MARKER}
    elif body == "billing":
        payload = {"error": {"code": "insufficient_quota", "message": REASONING_MARKER}}
    else:
        payload = {"error": {"type": "server_error", "message": REASONING_MARKER}}
    rec = Recorder(reply(status, payload, headers={"x-request-id": f"req_{case}"}))

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise _ledger_down(failing)

    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, failing, unavailable)
        with pytest.raises(Exception, match="server closed the connection"):
            OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete(
                "t", "Classify.", SCHEMA, DOCS
            )
    assert len(rec.requests) == 1
    (record,) = rawlog.read(rawlog.log_path())
    response = record["response"]
    assert response["status_code"] == status and REASONING_MARKER in response["body"]
    (reserved,) = [r for r in _ledger(ready) if r.entry == "reserve"]
    assert response["reservation_id"] == str(reserved.id)
    assert not [r for r in _ledger(ready) if r.reservation_id == reserved.id]  # still open
    if body == "refusal":
        assert record["provider_request_id"] == "resp_refused"
        assert record["reasoning"] == [REASONING_ITEM]
        assert response["stop_reason"] == "refusal"
    else:
        assert record["provider_request_id"] == f"req_{case}"
    closing = _reconciled_later(ready, reserved)
    if charged == "released":  # rejected before inference: never billed
        assert (closing.entry, Decimal(closing.usd)) == ("release", Decimal(0))
        assert record.get("usd") is None and response["released"] == f"HTTP {status}"
        blocks = [r for r in _ledger(ready) if r.entry == "block"]
        if body != "billing":
            assert blocks == []
            return
        # Written once: by the call (a failed release) or by recovery (a failed block), for the
        # month the provider reported it, not that of the (later) reconciliation.
        (block,) = blocks
        assert (block.account, block.period_month) == ("openai", reserved.period_month)
        assert ("recovered from the archived attempt" in (block.reason or "")) == (
            failing == "block"
        )
        (account,) = [
            a
            for a in SpendGuard(ready).summary(month=reserved.period_month).accounts
            if a.account == "openai"
        ]
        assert account.blocked and account.reserved_usd == 0
        return
    assert closing.entry == "settle"
    price = packaged_price_table().price("openai", "gpt-6.1-terra")
    expected = (
        price.cost(openai_responses_usage(BILLED_USAGE))
        if charged == "usage"
        else Decimal(reserved.usd)
    )
    assert Decimal(record["usd"]) == expected
    assert record["price_version"] == reserved.price_version
    assert Decimal(closing.usd) == expected
    assert str(closing.call_id) == record["call_id"]
    assert closing.provider_request_id == record["provider_request_id"]
    # Settled in the billing period of the reply, not in that of the (later) reconciliation.
    assert (closing.period_month, closing.period_week) == (
        reserved.period_month,
        reserved.period_week,
    )
    if charged == "usage":
        assert expected < Decimal(reserved.usd)
        assert record["usage"] == openai_responses_usage(BILLED_USAGE).as_dict()
        assert (
            closing.input_tokens,
            closing.cache_read_tokens,
            closing.output_tokens,
            closing.reasoning_tokens,
        ) == (60, 40, 12, 5)
