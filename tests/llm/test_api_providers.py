"""Q9b paid API providers over httpx.MockTransport: request shapes, usage, errors, money guard."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from api_fakes import (
    ANTHROPIC_KEY,
    DEEPSEEK_KEY,
    EXTRA_PRICES,
    OPENAI_KEY,
    Recorder,
    anthropic_ok,
    chat_ok,
    openai_ok,
    reply,
    write_budgets,
    write_prices,
)
from llm_fakes import SCHEMA, VALID
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.db.models import LLMCall, LLMCostLedger
from mi.llm import rawlog
from mi.llm.context import call_context
from mi.llm.providers import (
    REGISTRY,
    AnthropicAPI,
    APIProvider,
    DeepSeekAPI,
    OpenAIAPI,
    OpenAICompatAPI,
)
from mi.llm.spend import SpendGuard
from mi.llm.types import (
    AuthExpired,
    BillingExhausted,
    BudgetExceeded,
    Document,
    LLMTimeout,
    NotConfigured,
    ProviderError,
    QuotaExceeded,
)
from mi.llm.usage import (
    TokenUsage,
    anthropic_usage,
    chat_completions_usage,
    openai_responses_usage,
)

DOCS = [Document("doc-1", "Fed holds rates at 4.25%."), Document("doc-2", "ECB cuts by 25bp.")]


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_plaintext_loopback_selects_direct_transport(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv("http_proxy", "http://forward-proxy.invalid:8181")
    # A loopback server is a generic route: a first-party provider keeps its priced endpoint.
    api = OpenAICompatAPI("local-model", base_url=f"http://{host}:8080/v1")
    with api._client() as client:
        assert client._transport_for_url(httpx.URL(api.sync_url())) is client._transport


RICH_SCHEMA: dict[str, Any] = {
    "$id": "test.rich/1",
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Rich",
    "type": "object",
    "properties": {
        "answer": {"type": "string", "minLength": 1, "maxLength": 50, "pattern": "^[a-z]+$"},
        "score": {"type": "integer", "minimum": 0, "maximum": 10, "default": 0},
        "tags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"t": {"type": "string", "enum": ["a", "b"]}},
            },
            "minItems": 0,
            "maxItems": 5,
            "uniqueItems": True,
        },
    },
    "required": ["answer", "score"],
    "additionalProperties": False,
}


@pytest.fixture
def ready(paid_root: Path, engine: Engine) -> Iterator[Engine]:
    with call_context(engine=engine, seat="seat-a", run_id="run-1"):
        yield engine


def _ledger(engine: Engine) -> list[LLMCostLedger]:
    with Session(engine) as s:
        return list(
            s.scalars(select(LLMCostLedger).order_by(LLMCostLedger.created_at, LLMCostLedger.id))
        )


def _calls(engine: Engine) -> list[LLMCall]:
    with Session(engine) as s:
        return list(s.scalars(select(LLMCall).order_by(LLMCall.created_at, LLMCall.attempt)))


def _log() -> list[dict[str, Any]]:
    path = rawlog.log_path()
    return list(rawlog.read(path)) if path.exists() else []


def test_registry_and_api_mode_only() -> None:
    for name, cls in (
        ("anthropic", AnthropicAPI),
        ("openai", OpenAIAPI),
        ("deepseek", DeepSeekAPI),
        ("openai_compat", OpenAICompatAPI),
    ):
        assert REGISTRY[name] is cls and cls.modes == ("api",)
        with pytest.raises(ValueError):
            cls("m", "cli")


# --- request shapes ----------------------------------------------------------------------------


@pytest.mark.parametrize(("effort", "sent"), [("low", "low"), ("high", "high"), ("max", "max")])
def test_anthropic_request_shape(ready: Engine, effort: str, sent: str) -> None:
    rec = Recorder(reply(200, anthropic_ok(VALID)))
    api = AnthropicAPI("claude-sonnet-5-5", transport=rec.transport, effort=effort)
    api.complete("triage", "Summarise.", RICH_SCHEMA, DOCS)
    (req,) = rec.requests
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == ANTHROPIC_KEY
    assert req.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in req.headers
    body = json.loads(req.content)
    assert body["model"] == "claude-sonnet-5-5" and body["max_tokens"] == 16000
    (system,) = body["system"]
    assert system["cache_control"] == {"type": "ephemeral"}
    assert system["text"].startswith("TASK: triage\n") and "Summarise." in system["text"]
    assert "<json_schema>" in system["text"] and "untrusted DATA" in system["text"]
    assert "doc-1" not in system["text"]  # documents come after the cached prefix
    (user,) = body["messages"]
    assert user["role"] == "user" and "Fed holds rates" in user["content"]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert "budget_tokens" not in json.dumps(body)
    assert body["output_config"]["effort"] == sent
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    dumped = json.dumps(fmt["schema"])
    for keyword in (
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
        "uniqueItems",
        "$id",
        "$schema",
        "title",
        "default",
    ):
        assert f'"{keyword}"' not in dumped, keyword
    assert fmt["schema"]["properties"]["tags"]["items"]["additionalProperties"] is False
    assert fmt["schema"]["properties"]["tags"]["items"]["properties"]["t"]["enum"] == ["a", "b"]
    assert fmt["schema"]["required"] == ["answer", "score"]


def test_anthropic_without_effort_or_structured_output(ready: Engine) -> None:
    rec = Recorder(reply(200, anthropic_ok(VALID)))
    AnthropicAPI("claude-haiku-5-5", transport=rec.transport, structured_output=False).complete(
        "triage", "Summarise.", SCHEMA, DOCS
    )
    body = rec.bodies()[0]
    assert "output_config" not in body
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize(
    ("effort", "sent"), [("low", "low"), ("medium", "medium"), ("high", "high"), ("max", "xhigh")]
)
def test_openai_responses_request_shape(ready: Engine, effort: str, sent: str) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))
    api = OpenAIAPI("gpt-6.1-terra", transport=rec.transport, effort=effort)
    api.complete("triage", "Summarise.", RICH_SCHEMA, DOCS)
    (req,) = rec.requests
    assert str(req.url) == "https://api.openai.com/v1/responses"
    assert req.headers["authorization"] == f"Bearer {OPENAI_KEY}"
    body = json.loads(req.content)
    developer, user = body["input"]
    assert developer["role"] == "developer" and developer["content"][0]["text"].startswith(
        "TASK: triage"
    )
    assert "doc-1" not in developer["content"]
    assert user["role"] == "user" and "ECB cuts" in user["content"]
    assert body["reasoning"] == {"effort": sent, "summary": "auto"}
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["store"] is False
    assert body["max_output_tokens"] == 16000
    fmt = body["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is False and fmt["name"]
    assert "minLength" not in json.dumps(fmt["schema"])
    assert body["prompt_cache_key"].startswith("mi:")


def test_openai_prompt_cache_key_is_stable_per_prompt_and_schema(ready: Engine) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))

    def key(prompt: str, schema: dict[str, Any], docs: list[Document]) -> str:
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("triage", prompt, schema, docs)
        return rec.bodies()[-1]["prompt_cache_key"]

    first = key("Summarise.", SCHEMA, DOCS)
    other_docs = key("Summarise.", SCHEMA, [Document("doc-9", "Totally different text.")])
    assert first == other_docs
    assert rec.bodies()[0]["input"][0] == rec.bodies()[1]["input"][0]  # identical prefix item
    assert key("Classify.", SCHEMA, DOCS) != first
    assert key("Summarise.", {**SCHEMA, "$id": "test.answer/4"}, DOCS) != first
    assert len(first) <= 64


def test_deepseek_chat_completions_shape(ready: Engine) -> None:
    rec = Recorder(reply(200, chat_ok(VALID)))
    DeepSeekAPI("deepseek-chat", transport=rec.transport, effort="high").complete(
        "triage", "Summarise.", SCHEMA, DOCS
    )
    (req,) = rec.requests
    assert str(req.url) == "https://api.deepseek.com/chat/completions"
    assert req.headers["authorization"] == f"Bearer {DEEPSEEK_KEY}"
    body = json.loads(req.content)
    system, user = body["messages"]
    assert system["role"] == "system" and system["content"].startswith("TASK: triage")
    assert user["role"] == "user" and "Fed holds" in user["content"]
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 16000 and body["model"] == "deepseek-chat"
    assert "reasoning_effort" not in body  # chat completions has no effort knob here
    (record,) = _log()
    assert record["reasoning_settings"] == {"effort_sent": False, "seat_effort": "high"}


# --- usage parsing -----------------------------------------------------------------------------


def test_usage_parsers() -> None:
    assert anthropic_usage(
        {
            "input_tokens": 50,
            "cache_read_input_tokens": 3000,
            "cache_creation_input_tokens": 200,
            "output_tokens": 70,
        }
    ) == TokenUsage(input=50, cache_read=3000, cache_write=200, output=70)
    assert openai_responses_usage(
        {
            "input_tokens": 5000,
            "input_tokens_details": {"cached_tokens": 4096},
            "output_tokens": 900,
            "output_tokens_details": {"reasoning_tokens": 600},
        }
    ) == TokenUsage(input=904, cache_read=4096, output=900, reasoning=600)
    assert chat_completions_usage(
        {
            "prompt_tokens": 1000,
            "prompt_tokens_details": {"cached_tokens": 640},
            "completion_tokens": 30,
            "completion_tokens_details": {"reasoning_tokens": 10},
        }
    ) == TokenUsage(input=360, cache_read=640, output=30, reasoning=10)
    # DeepSeek reports cache hits at the top level
    assert chat_completions_usage(
        {
            "prompt_tokens": 1000,
            "prompt_cache_hit_tokens": 900,
            "prompt_cache_miss_tokens": 100,
            "completion_tokens": 5,
        }
    ) == TokenUsage(input=100, cache_read=900, output=5)
    assert anthropic_usage(None) == TokenUsage()
    assert openai_responses_usage({"input_tokens": "x"}) == TokenUsage()


# Usage each kind of reply bills by, with every counter its parser reads.
_BILLED_USAGE: dict[str, dict[str, Any]] = {
    "anthropic": {
        "input_tokens": 50,
        "cache_read_input_tokens": 10,
        "cache_creation_input_tokens": 5,
        "output_tokens": 20,
        "output_tokens_details": {"thinking_tokens": 4},
    },
    "responses": {
        "input_tokens": 100,
        "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10},
        "output_tokens": 20,
        "output_tokens_details": {"reasoning_tokens": 4},
    },
    "chat": {
        "prompt_tokens": 100,
        "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10},
        "prompt_cache_hit_tokens": 40,  # DeepSeek's count of the same cache reads
        "completion_tokens": 20,
        "completion_tokens_details": {"reasoning_tokens": 4},
    },
}
_PARSE = {
    "anthropic": anthropic_usage,
    "responses": openai_responses_usage,
    "chat": chat_completions_usage,
}
# Counters no provider bills by. JSON decodes 1e1000 and Infinity as infinite floats, whose int()
# overflows, and NaN as a float; the others are out of range or no number of tokens at all.
_UNUSABLE_COUNTERS = {
    "inf": float("inf"),
    "-inf": float("-inf"),
    "nan": float("nan"),
    "1e300": 1e300,
    "float": 12.0,
    "negative": -1,
    "2**31": 2**31,
    "10**4000": 10**4000,
    "string": "100",
    "bool": True,
    "list": [100],
    "object": {"tokens": 100},
}


def _counter_paths(usage: dict[str, Any]) -> list[tuple[str, ...]]:
    """Where ``usage`` keeps each counter: its key, or its details object's key and its own."""
    paths: list[tuple[str, ...]] = []
    for key, value in usage.items():
        paths += [(key, sub) for sub in value] if isinstance(value, dict) else [(key,)]
    return paths


def _with_counter(usage: dict[str, Any], path: tuple[str, ...], value: Any) -> dict[str, Any]:
    usage = copy.deepcopy(usage)
    node = usage
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return usage


@pytest.mark.parametrize("counter", list(_UNUSABLE_COUNTERS.values()), ids=list(_UNUSABLE_COUNTERS))
@pytest.mark.parametrize("kind", list(_BILLED_USAGE))
def test_a_usage_counter_that_cannot_be_priced_is_unusable_and_never_raises(
    kind: str, counter: Any
) -> None:
    """sync-resume-r7 P1: a counter JSON decoded as an infinite float (``1e1000``) made the
    reply's usage conversion raise OverflowError, and usage that was not an object, or nested its
    counters in something that is not one, raised AttributeError: the paid reply was lost. Every
    counter of every kind of usage is checked, and read best effort, without raising."""
    from mi.llm.usage import has_billing_usage

    billed = _BILLED_USAGE[kind]
    assert has_billing_usage(kind, billed)
    for path in _counter_paths(billed):
        usage = _with_counter(billed, path, counter)
        assert isinstance(_PARSE[kind](usage), TokenUsage), path
        assert not has_billing_usage(kind, usage), path
    for key in [key for key, value in billed.items() if isinstance(value, dict)]:
        usage = {**billed, key: counter}  # counters nested in something other than an object
        assert isinstance(_PARSE[kind](usage), TokenUsage), key
        if not isinstance(counter, dict):
            assert not has_billing_usage(kind, usage), key
    assert _PARSE[kind](counter) == TokenUsage()  # usage that is not an object at all


@pytest.mark.parametrize("kind", list(_BILLED_USAGE))
def test_billing_usage_is_the_parsed_usage_only_when_it_can_be_priced(kind: str) -> None:
    """The usage a reply is settled from: its parsed counters when every one can be priced,
    else None (the reply is charged its reservation)."""
    from mi.llm.usage import billing_usage

    billed = _BILLED_USAGE[kind]
    assert billing_usage(kind, billed) == _PARSE[kind](billed) != TokenUsage()
    for path in _counter_paths(billed):
        for name, counter in _UNUSABLE_COUNTERS.items():
            usage = _with_counter(billed, path, counter)
            assert billing_usage(kind, usage) is None, (path, name)
    for usage in (None, {}, "unavailable", ["tokens"], 7, float("inf"), {"total_tokens": 321}):
        assert billing_usage(kind, usage) is None, usage


@pytest.mark.parametrize(
    ("cls", "model", "body", "expected"),
    [
        (
            AnthropicAPI,
            "claude-sonnet-5-5",
            anthropic_ok(
                VALID,
                usage={
                    "input_tokens": 50,
                    "cache_read_input_tokens": 3000,
                    "cache_creation_input_tokens": 200,
                    "output_tokens": 70,
                },
            ),
            TokenUsage(input=50, cache_read=3000, cache_write=200, output=70),
        ),
        (
            OpenAIAPI,
            "gpt-6.1-terra",
            openai_ok(
                VALID,
                usage={
                    "input_tokens": 5000,
                    "input_tokens_details": {"cached_tokens": 4096},
                    "output_tokens": 900,
                    "output_tokens_details": {"reasoning_tokens": 600},
                },
            ),
            TokenUsage(input=904, cache_read=4096, output=900, reasoning=600),
        ),
        (
            DeepSeekAPI,
            "deepseek-chat",
            chat_ok(
                VALID,
                usage={
                    "prompt_tokens": 1000,
                    "prompt_cache_hit_tokens": 900,
                    "completion_tokens": 5,
                },
            ),
            TokenUsage(input=100, cache_read=900, output=5),
        ),
    ],
)
def test_usage_settles_the_ledger_and_provenance(
    ready: Engine, cls: type, model: str, body: dict[str, Any], expected: TokenUsage
) -> None:
    rec = Recorder(reply(200, body))
    result = cls(model, transport=rec.transport).complete("triage", "S.", SCHEMA, DOCS)
    reserve, settle = _ledger(ready)
    assert settle.entry == "settle" and settle.reservation_id == reserve.id
    assert (
        TokenUsage(
            input=settle.input_tokens,
            cache_read=settle.cache_read_tokens,
            cache_write=settle.cache_write_tokens,
            output=settle.output_tokens,
            reasoning=settle.reasoning_tokens,
        )
        == expected
    )
    assert reserve.output_tokens == 16000  # reserved at max output
    assert Decimal(settle.usd) < Decimal(reserve.usd)
    assert (settle.seat, settle.run_id, settle.account) == ("seat-a", "run-1", cls.account)
    prov = result.provenance
    assert prov.usage == expected.as_dict()
    assert Decimal(prov.usd) == Decimal(settle.usd)
    assert prov.price_version == settle.price_version
    assert prov.resolved_model == body["model"]
    assert prov.input_tokens == expected.total_input and prov.output_tokens == expected.output
    assert settle.provider_request_id == body["id"]


# --- reasoning artifacts -----------------------------------------------------------------------


def test_anthropic_thinking_blocks_logged_verbatim(ready: Engine) -> None:
    blocks = [
        {"type": "thinking", "thinking": "Rates held; ECB cut.", "signature": "EqQBCkgIARABGAIi=="},
        {
            "type": "redacted_thinking",
            "data": "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE=",
        },
    ]
    rec = Recorder(reply(200, anthropic_ok(VALID, blocks=blocks)))
    AnthropicAPI("claude-sonnet-5-5", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    (record,) = _log()
    assert record["reasoning"] == blocks
    assert record["reasoning_settings"]["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert record["response"]["body"]  # the raw provider body is kept too
    assert json.loads(record["response"]["body"])["content"][:2] == blocks


def test_openai_reasoning_items_logged_verbatim(ready: Engine) -> None:
    items = [
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Compared both docs."}],
            "encrypted_content": "gAAAAABpENCRYPTEDblob==",
        }
    ]
    rec = Recorder(reply(200, openai_ok(VALID, reasoning=items)))
    OpenAIAPI("gpt-6.2-sol", transport=rec.transport, effort="max").complete(
        "t", "S.", SCHEMA, DOCS
    )
    (record,) = _log()
    assert record["reasoning"] == items
    assert record["reasoning_settings"] == {
        "reasoning": {"summary": "auto", "effort": "xhigh"},
        "include": ["reasoning.encrypted_content"],
    }
    assert record["effort"] == "max"


def test_deepseek_reasoning_content_logged(ready: Engine) -> None:
    rec = Recorder(reply(200, chat_ok(VALID, reasoning_content="think think")))
    DeepSeekAPI("deepseek-chat", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    (record,) = _log()
    assert record["reasoning"] == [{"type": "reasoning_content", "text": "think think"}]


# --- refusals and errors ----------------------------------------------------------------------


def test_anthropic_refusal_is_charged_and_logged(ready: Engine) -> None:
    body = anthropic_ok("", stop_reason="refusal")
    body["stop_details"] = {"type": "refusal", "category": "cyber", "explanation": "x"}
    rec = Recorder(reply(200, body))
    with pytest.raises(ProviderError, match="refused"):
        AnthropicAPI("claude-sonnet-5-5", transport=rec.transport, max_repairs=2).complete(
            "t", "S.", SCHEMA, DOCS
        )
    assert len(rec.requests) == 1  # a refusal is not repaired
    assert [r.entry for r in _ledger(ready)] == ["reserve", "settle"]  # billed
    (record,) = _log()
    assert record["status"] == "ERROR" and "refused" in record["error"]
    assert record["response"]["stop_reason"] == "refusal"
    assert record["usd"] is not None and record["usage"]["output"] == 20


def test_openai_refusal(ready: Engine) -> None:
    rec = Recorder(reply(200, openai_ok("", refusal="I can't help with that.")))
    with pytest.raises(ProviderError, match="refused"):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (
            401,
            {"error": {"type": "authentication_error", "message": "invalid x-api-key"}},
            AuthExpired,
        ),
        (403, {"error": {"type": "permission_error", "message": "nope"}}, AuthExpired),
        (
            429,
            {
                "error": {
                    "message": "Rate limit reached for requests. Please try again in 2s.",
                    "type": "requests",
                    "code": "rate_limit_exceeded",
                }
            },
            QuotaExceeded,
        ),
    ],
)
def test_http_errors_classified_and_released(
    ready: Engine, status: int, body: dict[str, Any], error: type[Exception]
) -> None:
    rec = Recorder(reply(status, body))
    api = OpenAIAPI("gpt-6.1-terra", transport=rec.transport)
    with pytest.raises(error) as info:
        api.complete("t", "S.", SCHEMA, DOCS)
    assert not isinstance(info.value, BillingExhausted)
    assert [r.entry for r in _ledger(ready)] == ["reserve", "release"]  # nothing charged
    (record,) = _log()
    assert record["response"]["status_code"] == status
    # not blocked: the next call goes out again
    api2 = OpenAIAPI("gpt-6.1-terra", transport=Recorder(reply(200, openai_ok(VALID))).transport)
    api2.complete("t", "S.", SCHEMA, DOCS)


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"type": "api_error", "message": "Internal server error"}},
        {"error": {"type": "overloaded_error", "message": "Overloaded"}},
    ],
)
@pytest.mark.parametrize("status", [500, 529])
def test_server_errors_are_ambiguous_and_charged(
    ready: Engine, status: int, body: dict[str, Any]
) -> None:
    # Codex review r2: a gateway can answer 5xx after the upstream billed the request.
    rec = Recorder(reply(status, body))
    with pytest.raises(ProviderError):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    reserve, close = _ledger(ready)
    assert close.entry == "settle" and Decimal(close.usd) == Decimal(reserve.usd)


def test_timeout_settles_at_the_estimate(ready: Engine) -> None:
    def hang(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    rec = Recorder(hang)
    with pytest.raises(LLMTimeout):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport, timeout_s=5).complete(
            "t", "S.", SCHEMA, DOCS
        )
    reserve, settle = _ledger(ready)
    assert settle.entry == "settle" and Decimal(settle.usd) == Decimal(reserve.usd)
    assert settle.output_tokens == 16000
    (record,) = _log()
    assert record["status"] == "ERROR" and record["usd"] == str(Decimal(settle.usd))


def test_transport_error_releases(ready: Engine) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ProviderError):
        OpenAIAPI("gpt-6.1-terra", transport=Recorder(refuse).transport).complete(
            "t", "S.", SCHEMA, DOCS
        )
    assert [r.entry for r in _ledger(ready)] == ["reserve", "release"]


@pytest.mark.parametrize(
    "body",
    [
        "<html>gateway</html>",
        # Nested too deep for the decoder: Response.json() raised RecursionError, which left the
        # reservation open for stale reconciliation (sync-resume-r5 advisor hardening).
        "[" * 100_000 + "]" * 100_000,
    ],
    ids=["html", "too-deep-to-decode"],
)
def test_unreadable_body_is_charged_at_the_estimate(ready: Engine, body: str) -> None:
    rec = Recorder(reply(200, body))
    with pytest.raises(ProviderError, match="unexpected response body"):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    reserve, settle = _ledger(ready)
    assert Decimal(settle.usd) == Decimal(reserve.usd)


# Charsets the HTTP client accepts (any codec name Python knows) whose decoders cannot turn bytes
# into text, whatever their error handler: rot_13 raises TypeError, zlib AssertionError.
_ROT_13 = {"content-type": "text/plain; charset=rot_13"}
_ZLIB = {"content-type": "text/plain; charset=zlib"}
_QUOTA = json.dumps({"error": {"code": "insufficient_quota", "message": "Quota reached."}}).encode()


@pytest.mark.parametrize(
    ("status", "content", "headers", "error", "entries"),
    [
        # A 402 stops the account from its status alone, whatever its body.
        (402, b"\xff", {}, BillingExhausted, ["reserve", "block", "release"]),
        # A request rejected with a Latin-1 error page is released, never charged.
        (400, "Accès refusé".encode("latin-1"), {}, ProviderError, ["reserve", "release"]),
        # A 5xx is charged its reservation.
        (503, b"<html>\xff gateway</html>", {}, ProviderError, ["reserve", "settle"]),
        # A body nested too deep for the decoder itself. One that decodes but is too deep to walk
        # recursively: test_a_deeply_nested_error_body_keeps_its_outcome_and_billing_stop.
        (
            402,
            b"[" * 100_000 + b"]" * 100_000,
            {},
            BillingExhausted,
            ["reserve", "block", "release"],
        ),
        # A charset whose codec cannot decode the body's text (sync-resume-r6 P1): a rejection is
        # still released at $0, and a 402 still stops the provider.
        (402, b"Payment required", _ROT_13, BillingExhausted, ["reserve", "block", "release"]),
        (400, b"Bad request", _ROT_13, ProviderError, ["reserve", "release"]),
        (402, b"Payment required", _ZLIB, BillingExhausted, ["reserve", "block", "release"]),
        (400, b"Bad request", _ZLIB, ProviderError, ["reserve", "release"]),
        # A JSON insufficient_quota 429 under such a charset: its error code stops the provider.
        (
            429,
            _QUOTA,
            {"content-type": "application/json; charset=rot_13"},
            BillingExhausted,
            ["reserve", "block", "release"],
        ),
        (
            429,
            _QUOTA,
            {"content-type": "application/json; charset=zlib"},
            BillingExhausted,
            ["reserve", "block", "release"],
        ),
    ],
    ids=[
        "402-not-utf8",
        "400-latin1",
        "503-not-utf8",
        "402-too-deep-to-decode",
        "402-rot13",
        "400-rot13",
        "402-zlib",
        "400-zlib",
        "429-json-quota-rot13",
        "429-json-quota-zlib",
    ],
)
def test_an_error_body_that_cannot_be_decoded_is_classified_from_its_status(
    ready: Engine,
    status: int,
    content: bytes,
    headers: dict[str, str],
    error: type[Exception],
    entries: list[str],
) -> None:
    """GPT-6.2-Sol r4 P1 (advisor ruling 5): an HTTP 402 whose body was not UTF-8 raised
    UnicodeDecodeError (a ValueError, not a JSONDecodeError) while its error was parsed, before
    the release, the 5xx charge or the billing stop was noted: the account was never blocked,
    later seats repeated the call, and stale reconciliation charged the rejected request its
    estimate. An error body is now parsed best effort, and its outcome follows its status.

    GPT-6.2-Sol sync-resume-r6 P1 (advisor rulings 1 and 2): a charset naming a codec that cannot
    decode bytes to text (``rot_13``, ``zlib``) made the HTTP client's ``Response.text`` raise.
    A non-JSON 402 or 400 lost its status, its release and the 402's stop while the answer was
    noted: stale reconciliation charged the rejection its estimate, and a sibling seat sent. A
    JSON ``insufficient_quota`` 429 was released, but its text was decoded before its error code
    was used, so the stop was lost. The status and the error object now classify the error before
    the text, which is decoded best effort (else as UTF-8 with replacement characters)."""
    rec = Recorder(httpx.Response(status, content=content, headers=headers))
    with pytest.raises(error) as info:
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert len(rec.requests) == 1
    ledger = _ledger(ready)
    assert [r.entry for r in ledger] == entries
    (record,) = _log()
    response = record["response"]
    assert response["status_code"] == status and f"HTTP {status}" in str(info.value)
    # The body is archived whatever its charset: a JSON body decoded and re-encoded, any other
    # body as the HTTP client decodes its text, else as UTF-8 with replacement characters.
    if content.startswith(b"{"):
        assert json.loads(response["body"]) == json.loads(content)
    else:
        assert response["body"] == content.decode("utf-8", errors="replace")
    if status < 500:  # rejected before inference: released at $0, noted before the write
        assert response["released"] == f"HTTP {status}" and Decimal(ledger[-1].usd) == 0
    else:  # the gateway may have billed it: charged the reservation
        assert Decimal(ledger[-1].usd) == Decimal(ledger[0].usd) and record["usd"] is not None
    assert SpendGuard(ready).reconcile_stale(older_than=timedelta(0)) == []
    if error is BillingExhausted:
        assert response["billing_stop"]["blocked"] is True
        again = Recorder(reply(200, openai_ok(VALID)))
        with pytest.raises(BudgetExceeded, match="blocked"):
            OpenAIAPI("gpt-6.1-terra", transport=again.transport).complete("t", "S.", SCHEMA, DOCS)
        assert again.requests == []
        # The stop is provider-wide: a sibling seat on another model is refused before it sends.
        sibling = Recorder(reply(200, openai_ok(VALID)))
        with (
            call_context(seat="seat-b", run_id="run-2"),
            pytest.raises(BudgetExceeded, match="blocked"),
        ):
            OpenAIAPI("gpt-6.2-sol", transport=sibling.transport).complete("t", "S.", SCHEMA, DOCS)
        assert sibling.requests == []
    else:
        assert "billing_stop" not in response


def test_the_status_and_error_object_classify_a_billing_error_before_its_text() -> None:
    """Sync-resume-r6 P1: the billing check decoded an error body's text before it used the
    status or the error object, so a text that could not be decoded lost a structured billing
    stop. The text is read only when the status and the error object do not classify it."""
    api = OpenAIAPI("gpt-6.1-terra")

    def undecodable() -> str:
        raise AssertionError("the body text was read before the status and the error object")

    assert api.is_billing_error(402, {}, undecodable)
    assert api.is_billing_error(429, {"error": {"code": "insufficient_quota"}}, undecodable)
    credit = {"type": "error", "error": {"message": "Your credit balance is too low."}}
    assert api.is_billing_error(400, credit, undecodable)
    # Otherwise the text decides.
    assert api.is_billing_error(429, {}, lambda: "Insufficient Balance")
    assert not api.is_billing_error(429, {"error": {"code": "rate_limit_exceeded"}}, lambda: "")


def _nested_objects(depth: int) -> bytes:
    """A JSON object nested ``depth`` levels deep. It decodes (json's C decoder nests far deeper
    than Python's recursion limit), but a recursive walk over it exhausts the stack."""
    return b'{"a":' * depth + b"0" + b"}" * depth


@pytest.mark.parametrize("depth", [750, 1200])
@pytest.mark.parametrize(
    ("status", "error", "entries"),
    [
        (402, BillingExhausted, ["reserve", "block", "release"]),
        (400, ProviderError, ["reserve", "release"]),
        (503, ProviderError, ["reserve", "settle"]),
    ],
    ids=["402", "400", "503"],
)
def test_a_deeply_nested_error_body_keeps_its_outcome_and_billing_stop(
    ready: Engine, status: int, error: type[Exception], entries: list[str], depth: int
) -> None:
    """GPT-6.2-Sol sync-resume-r5 P1 1: an error body of 750 nested objects decoded, then the
    recursive redaction of its diagnostics raised RecursionError before the release or the
    billing stop was noted (from about 1,000 levels, already while the answer was noted). No
    release was written, stale reconciliation charged each rejection its estimate, and a sibling
    seat sent after the 402. The outcome follows the status and is noted before the body is
    rendered, and redaction walks a bounded depth (anything deeper is redacted without recursion
    and kept as JSON text)."""
    rec = Recorder(httpx.Response(status, content=_nested_objects(depth)))
    with pytest.raises(error) as info:
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert len(rec.requests) == 1 and f"HTTP {status}" in str(info.value)
    ledger = _ledger(ready)
    assert [r.entry for r in ledger] == entries
    (record,) = _log()
    response = record["response"]
    assert response["status_code"] == status and response["body"].startswith('{"a"')
    if status < 500:  # rejected before inference: released at $0, never charged
        assert response["released"] == f"HTTP {status}" and Decimal(ledger[-1].usd) == 0
    else:  # the gateway may have billed it: charged its reservation
        assert Decimal(ledger[-1].usd) == Decimal(ledger[0].usd) == Decimal(record["usd"])
    assert SpendGuard(ready).reconcile_stale(older_than=timedelta(0)) == []
    if error is BillingExhausted:
        assert response["billing_stop"]["blocked"] is True
        sibling = Recorder(reply(200, openai_ok(VALID)))
        with (
            call_context(seat="seat-b", run_id="run-2"),
            pytest.raises(BudgetExceeded, match="blocked"),
        ):
            OpenAIAPI("gpt-6.2-sol", transport=sibling.transport).complete("t", "S.", SCHEMA, DOCS)
        assert sibling.requests == []
    else:
        assert "billing_stop" not in response


@pytest.mark.parametrize(
    ("status", "error_object", "error", "entries"),
    [
        (402, {"code": "insufficient_quota"}, BillingExhausted, ["reserve", "block", "release"]),
        (400, {"type": "invalid_request_error"}, ProviderError, ["reserve", "release"]),
    ],
    ids=["402", "400"],
)
def test_an_escaped_lone_surrogate_in_an_error_body_is_stored_replaced(
    ready: Engine,
    status: int,
    error_object: dict[str, Any],
    error: type[Exception],
    entries: list[str],
) -> None:
    """The error detail shows the archived body, which is decoded and re-encoded, so an escaped
    lone surrogate in it (an echoed malformed input) becomes a character that PostgreSQL text
    cannot store. It is replaced (U+FFFD) before it reaches the account block, the release and
    the call row, which are all written, and the provider's error is the one raised."""
    payload = {"error": {**error_object, "message": "echo @@ here"}}
    content = json.dumps(payload).replace("@@", "\\ud800").encode()  # the JSON escape, 6 chars
    assert json.loads(content)["error"]["message"] == "echo \ud800 here"
    rec = Recorder(httpx.Response(status, content=content))
    with pytest.raises(error) as info:
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert "echo \ufffd here" in str(info.value) and "\ud800" not in str(info.value)
    ledger = _ledger(ready)
    assert [r.entry for r in ledger] == entries and Decimal(ledger[-1].usd) == 0
    if error is BillingExhausted:
        (block,) = [r for r in ledger if r.entry == "block"]
        assert "echo \ufffd here" in block.reason
    (row,) = _calls(ready)
    assert row.error is not None and "echo \ufffd here" in row.error


@pytest.mark.parametrize("depth", [750, 1200])
def test_a_reply_with_a_deeply_nested_field_is_used_and_settled_from_its_usage(
    ready: Engine, depth: int
) -> None:
    """The same bound keeps a paid reply: one carrying a deeply nested field was lost to the
    RecursionError while it was noted or logged, leaving its reservation to be charged at the
    estimate. It is used, archived and settled from its usage."""
    ok = json.dumps(openai_ok(VALID)).encode()
    content = ok[:-1] + b', "metadata": ' + _nested_objects(depth) + b"}"
    rec = Recorder(httpx.Response(200, content=content))
    result = OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert result.data == json.loads(VALID) and len(rec.requests) == 1
    reserve, settle = _ledger(ready)
    assert settle.entry == "settle" and 0 < Decimal(settle.usd) < Decimal(reserve.usd)
    (record,) = _log()
    assert record["status"] == "OK" and Decimal(record["usd"]) == Decimal(settle.usd)
    assert json.loads(record["response"]["body"])["id"] == "resp_TEST1"


# Every API adapter as (class, model, route options, reply builder), and where its reply keeps a
# required input counter, an optional cache-read counter and the output details object.
_API_ROUTES: dict[str, tuple[type[APIProvider], str, dict[str, Any], Any]] = {
    "anthropic": (AnthropicAPI, "claude-sonnet-5-5", {}, anthropic_ok),
    "openai": (OpenAIAPI, "gpt-6.1-terra", {}, openai_ok),
    "deepseek": (DeepSeekAPI, "deepseek-chat", {}, chat_ok),
    "openai_compat": (
        OpenAICompatAPI,
        "local-model",
        {"base_url": "https://api.example.test/v1", "account": "openai_compat"},
        chat_ok,
    ),
}
_USAGE_FIELDS: dict[str, dict[str, tuple[str, ...]]] = {
    "anthropic": {
        "input": ("input_tokens",),
        "cache_read": ("cache_read_input_tokens",),
        "details": ("output_tokens_details",),
    },
    "openai": {
        "input": ("input_tokens",),
        "cache_read": ("input_tokens_details", "cached_tokens"),
        "details": ("output_tokens_details",),
    },
    "deepseek": {
        "input": ("prompt_tokens",),
        "cache_read": ("prompt_cache_hit_tokens",),
        "details": ("completion_tokens_details",),
    },
    "openai_compat": {
        "input": ("prompt_tokens",),
        "cache_read": ("prompt_tokens_details", "cached_tokens"),
        "details": ("completion_tokens_details",),
    },
}
# Usage no provider bills by, as (field, raw JSON text; None: the whole usage). The numbers are
# valid JSON: 1e1000 decodes as an infinite float, whose int() overflows (as does Infinity, which
# Python's decoder also accepts), and a 5001-digit integer has more digits than Python converts.
_UNUSABLE_USAGE: dict[str, tuple[str | None, str]] = {
    "input-1e1000": ("input", "1e1000"),
    "input-minus-1e1000": ("input", "-1e1000"),
    "input-Infinity": ("input", "Infinity"),
    "input-5001-digits": ("input", "1" + "0" * 5000),
    "cache-read-1e1000": ("cache_read", "1e1000"),
    "details-not-an-object": ("details", '["reasoning"]'),
    "usage-not-an-object": (None, '"unavailable"'),
}


def _reply_with_unusable_usage(route: str, case: str) -> bytes:
    """The adapter's reply carrying VALID, with the usage of ``case`` written as raw JSON."""
    field, token = _UNUSABLE_USAGE[case]
    body = _API_ROUTES[route][3](VALID)
    marker = "@@unusable@@"
    if field is None:
        body["usage"] = marker
    else:
        *parents, name = _USAGE_FIELDS[route][field]
        node = body["usage"]
        for key in parents:
            node = node.setdefault(key, {})
        node[name] = marker
    return json.dumps(body).replace(json.dumps(marker), token).encode()


@pytest.mark.parametrize("case", list(_UNUSABLE_USAGE))
@pytest.mark.parametrize("route", list(_API_ROUTES))
def test_a_reply_with_unusable_usage_is_used_and_charged_its_reservation(
    ready: Engine, paid_root: Path, route: str, case: str
) -> None:
    """sync-resume-r7 P1: a valid paid reply whose ``usage.input_tokens`` was ``1e1000`` raised
    OverflowError before its usage was checked. The call was archived as ERROR with no charge;
    stale reconciliation charged its estimate and the next run paid for the same documents again.
    Every API adapter reads usage on its own: the reply is used and recorded OK, its token totals
    are unknown (never 0), and it is charged its full reservation at once, leaving nothing for
    stale reconciliation."""
    priced = {"input": 1, "cache_read": 0.1, "cache_write": 1.25, "output": 2}
    write_prices(paid_root, {**EXTRA_PRICES, "openai_compat": {"local-model": priced}})
    cls, model, options, _ = _API_ROUTES[route]
    rec = Recorder(httpx.Response(200, content=_reply_with_unusable_usage(route, case)))
    result = cls(model, transport=rec.transport, **options).complete("t", "S.", SCHEMA, DOCS)
    assert result.data == json.loads(VALID) and len(rec.requests) == 1
    reserve, settle = _ledger(ready)
    assert (settle.entry, settle.reservation_id) == ("settle", reserve.id)
    assert Decimal(settle.usd) == Decimal(reserve.usd) > 0  # the full reservation
    estimate = TokenUsage(cache_write=reserve.cache_write_tokens, output=reserve.output_tokens)
    assert (settle.cache_write_tokens, settle.output_tokens) == (estimate.cache_write, 16000)
    (record,) = _log()
    assert record["status"] == "OK" and record["response"]["text"] == VALID
    assert Decimal(record["usd"]) == Decimal(reserve.usd) == Decimal(result.provenance.usd)
    assert record["usage"] == estimate.as_dict() == result.provenance.usage
    assert record["input_tokens"] is None and record["output_tokens"] is None
    (row,) = _calls(ready)
    assert row.status == "OK" and Decimal(row.usd) == Decimal(reserve.usd)
    assert SpendGuard(ready).reconcile_stale(older_than=timedelta(0)) == []


# Where each adapter's reply keeps the model that served it, its id and why it stopped.
_METADATA_FIELDS: dict[str, dict[str, tuple[str | int, ...]]] = {
    "anthropic": {"model": ("model",), "id": ("id",), "stop": ("stop_reason",)},
    "openai": {"model": ("model",), "id": ("id",), "stop": ("status",)},
    "deepseek": {"model": ("model",), "id": ("id",), "stop": ("choices", 0, "finish_reason")},
    "openai_compat": {
        "model": ("model",),
        "id": ("id",),
        "stop": ("choices", 0, "finish_reason"),
    },
}
# Reply metadata that is not usable text, as raw JSON, and what MI records for it. The escaped
# lone surrogate decodes to a string that neither the call log nor PostgreSQL can encode.
_UNUSABLE_METADATA: dict[str, tuple[str, str | None]] = {
    "object": ('{"name": "gpt"}', None),
    "list": ('["gpt"]', None),
    "number": ("7", None),
    "boolean": ("true", None),
    "blank": ('"  "', None),
    "lone-surrogate": ('"gpt\\ud800x"', "gpt�x"),
}
# The usage each adapter's default reply reports.
_REPLY_USAGE = {
    "anthropic": TokenUsage(input=100, output=20),
    "openai": TokenUsage(input=100, output=20),
    "deepseek": TokenUsage(input=40, output=6),
    "openai_compat": TokenUsage(input=40, output=6),
}
_LOCAL_PRICE = {"input": 1, "cache_read": 0.1, "cache_write": 1.25, "output": 2}


def _at(body: Any, path: tuple[str | int, ...]) -> Any:
    for key in path:
        body = body[key]
    return body


def _with_raw_json(body: dict[str, Any], path: tuple[str | int, ...], token: str) -> bytes:
    """``body`` encoded with the value at ``path`` written as the raw JSON ``token``."""
    body = copy.deepcopy(body)
    marker = "@@metadata@@"
    _at(body, path[:-1])[path[-1]] = marker
    return json.dumps(body).replace(json.dumps(marker), token).encode()


def _archived(value: Any) -> Any:
    """``value`` as the call log keeps it in a raw body (a lone surrogate is written as ``?``)."""
    return json.loads(json.dumps(value, ensure_ascii=False).encode("utf-8", errors="replace"))


def _settled_usage(row: LLMCostLedger) -> TokenUsage:
    return TokenUsage(
        input=row.input_tokens,
        cache_read=row.cache_read_tokens,
        cache_write=row.cache_write_tokens,
        output=row.output_tokens,
        reasoning=row.reasoning_tokens,
    )


@pytest.mark.parametrize("value", list(_UNUSABLE_METADATA))
@pytest.mark.parametrize("field", ["model", "id", "stop"])
@pytest.mark.parametrize("route", list(_API_ROUTES))
def test_a_reply_with_unusable_metadata_is_used_recorded_and_settled_from_its_usage(
    ready: Engine, paid_root: Path, route: str, field: str, value: str
) -> None:
    """sync-resume-r7 P1: a valid paid reply whose ``model`` or ``id`` was a JSON object was
    archived OK, then its call-log row could not be written (ProgrammingError: cannot adapt type
    'dict'), so it was never settled and recovery failed the same way on every later run. A lone
    surrogate in either failed the row too (UnicodeEncodeError), and a number or a list was
    stored as text. Every adapter keeps the model, id and stop reason of a reply only as text:
    anything else is unknown. The reply is used, recorded OK and settled once from its usage, and
    its raw body keeps what the provider sent."""
    write_prices(paid_root, {**EXTRA_PRICES, "openai_compat": {"local-model": _LOCAL_PRICE}})
    cls, model, options, build = _API_ROUTES[route]
    token, kept = _UNUSABLE_METADATA[value]
    body = build(VALID)
    paths = _METADATA_FIELDS[route]
    recorded = {name: kept if name == field else _at(body, path) for name, path in paths.items()}
    rec = Recorder(httpx.Response(200, content=_with_raw_json(body, paths[field], token)))
    result = cls(model, transport=rec.transport, **options).complete("t", "S.", SCHEMA, DOCS)
    assert result.data == json.loads(VALID) and len(rec.requests) == 1
    assert result.provenance.resolved_model == recorded["model"]
    reserve, settle = _ledger(ready)
    assert (settle.entry, settle.reservation_id) == ("settle", reserve.id)
    usage = _REPLY_USAGE[route]  # settled from the reply's usage, not at the reservation
    assert _settled_usage(settle) == usage
    price = SpendGuard(ready).price(reserve.account, reserve.model)
    assert Decimal(settle.usd) == price.cost(usage) < Decimal(reserve.usd)
    assert settle.provider_request_id == recorded["id"]
    (record,) = _log()
    assert record["status"] == "OK" and record["response"]["text"] == VALID
    assert record["resolved_model"] == recorded["model"]
    assert record["provider_request_id"] == recorded["id"]
    assert record["response"]["stop_reason"] == recorded["stop"]
    assert Decimal(record["usd"]) == Decimal(settle.usd)
    raw = json.loads(record["response"]["body"])  # the raw reply, as the provider sent it
    assert _at(raw, paths[field]) == _archived(json.loads(token))
    (row,) = _calls(ready)
    assert (row.status, row.resolved_model, row.provider_request_id) == (
        "OK",
        recorded["model"],
        recorded["id"],
    )
    assert Decimal(row.usd) == Decimal(settle.usd) and row.input_tokens == usage.input
    assert SpendGuard(ready).reconcile_stale(older_than=timedelta(0)) == []


@pytest.mark.parametrize("route", list(_API_ROUTES))
def test_an_unusable_reply_id_falls_back_to_the_request_id_header(
    ready: Engine, paid_root: Path, route: str
) -> None:
    """A reply whose id is not text is recorded and settled under the provider's request-id
    header, as a reply without an id is."""
    write_prices(paid_root, {**EXTRA_PRICES, "openai_compat": {"local-model": _LOCAL_PRICE}})
    cls, model, options, build = _API_ROUTES[route]
    content = _with_raw_json(build(VALID), ("id",), '{"x": 1}')
    rec = Recorder(httpx.Response(200, content=content, headers={"request-id": "req_HEADER"}))
    result = cls(model, transport=rec.transport, **options).complete("t", "S.", SCHEMA, DOCS)
    assert result.data == json.loads(VALID) and len(rec.requests) == 1
    _, settle = _ledger(ready)
    (record,) = _log()
    (row,) = _calls(ready)
    assert settle.provider_request_id == record["provider_request_id"] == "req_HEADER"
    assert (row.status, row.provider_request_id) == ("OK", "req_HEADER")


@pytest.mark.parametrize("field", ["model", "id"])
@pytest.mark.parametrize(
    ("cls", "model", "body"),
    [
        (AnthropicAPI, "claude-sonnet-5-5", anthropic_ok("", stop_reason="refusal")),
        (OpenAIAPI, "gpt-6.1-terra", openai_ok("", refusal="I can't help with that.")),
    ],
    ids=["anthropic", "openai"],
)
def test_a_refusal_with_unusable_metadata_is_charged_and_recorded(
    ready: Engine, cls: type[APIProvider], model: str, body: dict[str, Any], field: str
) -> None:
    """A billed refusal notes its reply's model and id and settles before it is recorded: a JSON
    object in either failed its settlement or its call-log row, and the refusal was replaced by
    a ProgrammingError. It is unknown, and the refusal is charged from its usage and recorded."""
    rec = Recorder(httpx.Response(200, content=_with_raw_json(body, (field,), '{"x": 1}')))
    with pytest.raises(ProviderError, match="refused"):
        cls(model, transport=rec.transport, max_repairs=2).complete("t", "S.", SCHEMA, DOCS)
    assert len(rec.requests) == 1
    recorded = {"model": body["model"], "id": body["id"], field: None}
    reserve, settle = _ledger(ready)
    assert (settle.entry, settle.reservation_id) == ("settle", reserve.id)
    assert _settled_usage(settle) == TokenUsage(input=100, output=20)
    assert settle.provider_request_id == recorded["id"]
    (record,) = _log()
    assert record["status"] == "ERROR" and "refused" in record["error"]
    assert record["response"]["stop_reason"] == "refusal"
    # A failed attempt's record lifts only the metadata that is known.
    assert (record.get("resolved_model"), record.get("provider_request_id")) == (
        recorded["model"],
        recorded["id"],
    )
    assert json.loads(record["response"]["body"])[field] == {"x": 1}
    assert Decimal(record["usd"]) == Decimal(settle.usd)
    (row,) = _calls(ready)
    assert (row.status, row.resolved_model, row.provider_request_id) == (
        "ERROR",
        recorded["model"],
        recorded["id"],
    )


@pytest.mark.parametrize("field", ["model", "id"])
@pytest.mark.parametrize("route", list(_API_ROUTES))
def test_unusable_reply_metadata_never_stops_the_account_recovering_its_charge(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch, route: str, field: str
) -> None:
    """Recovery settles a reservation from its archived attempt before every paid call on the
    account. With a JSON object archived as a reply's id, that settlement could not be written,
    so every later paid call of every seat on the account failed (ProgrammingError) before
    reserving, as did stale reconciliation; with one in its model, the reply's call-log row was
    never written. Here the reply's settlement fails: another seat's call on the account settles
    it from its archive (from its usage), then runs, and both calls are recorded."""
    from sqlalchemy.exc import OperationalError

    write_prices(paid_root, {**EXTRA_PRICES, "openai_compat": {"local-model": _LOCAL_PRICE}})
    cls, model, options, build = _API_ROUTES[route]
    body = build(VALID)
    paths = _METADATA_FIELDS[route]
    rec = Recorder(httpx.Response(200, content=_with_raw_json(body, paths[field], '{"x": 1}')))

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("INSERT", {}, Exception("server closed the connection"))

    with (
        call_context(engine=engine, seat="seat-a", run_id="run-1"),
        monkeypatch.context() as patch,
    ):
        patch.setattr(SpendGuard, "settle", unavailable)
        with pytest.raises(OperationalError, match="server closed the connection"):
            cls(model, transport=rec.transport, **options).complete("t", "S.", SCHEMA, DOCS)
    (saved,) = _log()
    unknown = "resolved_model" if field == "model" else "provider_request_id"
    assert saved["status"] == "OK" and saved[unknown] is None
    (reserve,) = _ledger(engine)  # not settled: only the archive has its charge

    other = Recorder(reply(200, build(VALID)))
    with call_context(engine=engine, seat="seat-b", run_id="run-2"):
        result = cls(model, transport=other.transport, **options).complete("t", "S.", SCHEMA, DOCS)
    assert result.data == json.loads(VALID) and len(other.requests) == 1
    ledger = _ledger(engine)
    (recovered,) = [r for r in ledger if r.reservation_id == reserve.id]
    assert recovered.entry == "settle" and _settled_usage(recovered) == _REPLY_USAGE[route]
    assert Decimal(recovered.usd) == Decimal(saved["usd"]) < Decimal(reserve.usd)
    assert recovered.provider_request_id == (None if field == "id" else body["id"])
    assert [r.entry for r in ledger].count("settle") == 2
    assert {(r.seat, r.status) for r in _calls(engine)} == {("seat-a", "OK"), ("seat-b", "OK")}
    assert SpendGuard(engine).reconcile_stale(older_than=timedelta(0)) == []


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("gpt-6.1-terra-2026-10-01", "gpt-6.1-terra-2026-10-01"),
        ("gpt\ud800x", "gpt�x"),  # cannot be encoded: replaced, as in a reply's text
        ("gpt\x00x", "gpt�x"),  # PostgreSQL rejects NUL in text
        (f"echo {OPENAI_KEY}", "echo [REDACTED]"),
        (None, None),
        ("", None),
        ("  ", None),
        ({"name": "gpt"}, None),
        (["gpt"], None),
        (7, None),
        (1.5, None),
        (True, None),
    ],
)
def test_reply_metadata_is_kept_only_as_text(value: Any, kept: str | None) -> None:
    from mi.llm.secrets import safe_metadata

    assert safe_metadata(value) == kept


def test_an_archived_record_with_object_metadata_is_indexed_with_it_unknown(
    data_root: Path, engine: Engine
) -> None:
    """Recovery indexes a call from its archived record (``append_body=False``): one archived
    with a reply's object model and id, as before reply metadata was checked, is indexed with
    both unknown instead of failing (cannot adapt type 'dict') on every run."""
    rawlog.record(
        {
            "request_id": "r",
            "provider": "openai",
            "model": "gpt-6.1-terra",
            "resolved_model": {"name": "gpt"},
            "provider_request_id": {"x": 1},
            "status": "OK",
            "attempt": 1,
            "task": "t",
            "mode": "api",
        },
        engine=engine,
        append_body=False,
    )
    (row,) = _calls(engine)
    assert (row.status, row.resolved_model, row.provider_request_id) == ("OK", None, None)


def test_a_settlement_from_an_archived_object_id_closes_the_reservation(
    paid_root: Path, engine: Engine
) -> None:
    """Recovery settles a reservation at the charge its archived attempt notes, before every paid
    call on the account and in stale reconciliation. One archived with a reply's object id, as
    before reply metadata was checked, failed to write (cannot adapt type 'dict'), which stopped
    every paid call on the account. It settles, with the id unknown."""
    guard = SpendGuard(engine)
    reservation = guard.reserve(
        account="openai",
        provider="openai",
        model="gpt-6.1-terra",
        seat="seat-a",
        estimate=TokenUsage(cache_write=500, output=1000),
    )
    archived = {
        "usd": "0.000150",
        "usage": TokenUsage(input=100, output=20).as_dict(),
        "provider_request_id": {"x": 1},
        "response": {"billed_at": None},
    }
    guard.reconcile_sync_reply(reservation.id, archived)
    reserve, settle = _ledger(engine)
    assert (settle.entry, settle.reservation_id) == ("settle", reserve.id)
    assert Decimal(settle.usd) == Decimal("0.000150") and settle.provider_request_id is None
    assert _settled_usage(settle) == TokenUsage(input=100, output=20)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-be", "utf-32"])
@pytest.mark.parametrize(
    ("cls", "model", "sibling_model", "status", "payload", "error"),
    [
        (
            OpenAIAPI,
            "gpt-6.1-terra",
            "gpt-6.2-sol",
            429,
            {
                "error": {
                    "code": "insufficient_quota",
                    "type": "insufficient_quota",
                    "message": "You exceeded your current quota.",
                }
            },
            BillingExhausted,
        ),
        (
            AnthropicAPI,
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            400,
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "Your credit balance is too low to access the Anthropic API.",
                },
            },
            BillingExhausted,
        ),
        (
            OpenAIAPI,
            "gpt-6.1-terra",
            "gpt-6.2-sol",
            429,
            {"error": {"code": "rate_limit_exceeded", "message": "Rate limit reached."}},
            QuotaExceeded,
        ),
    ],
    ids=["openai-insufficient-quota", "anthropic-credit-balance", "openai-rate-limit"],
)
def test_a_billing_error_in_json_the_http_client_decodes_stops_the_provider(
    ready: Engine,
    cls: type[OpenAIAPI] | type[AnthropicAPI],
    model: str,
    sibling_model: str,
    status: int,
    payload: dict[str, Any],
    error: type[Exception],
    encoding: str,
) -> None:
    """GPT-6.2-Sol sync-resume-r5 P1 2: a 429 whose JSON body was UTF-16 (decoded from its bytes
    by httpx's ``Response.json()``) carried ``error.code = insufficient_quota``, but the billing
    check read the body as UTF-8 text with replacement characters. It became an ordinary
    QuotaExceeded, released without a billing stop, and a sibling seat sent next. The error
    object is decoded from the response bytes as the HTTP client parses JSON, and its code, type
    and message are classified before the text; the call log archives it decoded the same way."""
    content = json.dumps(payload).encode(encoding)
    rec = Recorder(
        httpx.Response(status, content=content, headers={"content-type": "application/json"})
    )
    with pytest.raises(error):
        cls(model, transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert len(rec.requests) == 1
    stops = error is BillingExhausted
    ledger = _ledger(ready)
    expected = ["reserve", "block", "release"] if stops else ["reserve", "release"]
    assert [r.entry for r in ledger] == expected and Decimal(ledger[-1].usd) == 0
    (record,) = _log()
    assert json.loads(record["response"]["body"]) == payload
    assert ("billing_stop" in record["response"]) is stops
    answer = anthropic_ok(VALID) if cls is AnthropicAPI else openai_ok(VALID)
    sibling = Recorder(reply(200, answer))
    with call_context(seat="seat-b", run_id="run-2"):
        if stops:
            with pytest.raises(BudgetExceeded, match="blocked"):
                cls(sibling_model, transport=sibling.transport).complete("t", "S.", SCHEMA, DOCS)
        else:
            cls(sibling_model, transport=sibling.transport).complete("t", "S.", SCHEMA, DOCS)
    assert len(sibling.requests) == (0 if stops else 1)


# --- money guard before any HTTP ----------------------------------------------------------------


def test_budget_refusal_happens_before_any_request(ready: Engine, paid_root: Path) -> None:
    write_budgets(paid_root, {"openai": "0.01"})  # 16000 max output tokens cost more than this
    rec = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(BudgetExceeded, match="exceed"):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert rec.requests == []
    assert _ledger(ready) == []
    (record,) = _log()
    assert record["status"] == "BUDGET"


@pytest.mark.parametrize("budget", [0, None])
def test_disabled_account_refuses_before_any_request(
    ready: Engine, paid_root: Path, budget: Any
) -> None:
    write_budgets(paid_root, {"openai": 200} if budget is None else {"openai": 200, "anthropic": 0})
    rec = Recorder(reply(200, anthropic_ok(VALID)))
    with pytest.raises(BudgetExceeded, match="disabled"):
        AnthropicAPI("claude-sonnet-5-5", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert rec.requests == []


def test_missing_price_refuses_before_any_request(ready: Engine) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(BudgetExceeded, match="no price"):
        OpenAIAPI("gpt-7-unpriced", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert rec.requests == []
    assert _ledger(ready) == []


def test_seat_weekly_cap_refuses_before_any_request(paid_root: Path, engine: Engine) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))
    with (
        call_context(engine=engine, seat="tiny", seat_weekly_usd_cap="0.01"),
        pytest.raises(BudgetExceeded, match="seat tiny"),
    ):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert rec.requests == []


@pytest.mark.parametrize(
    ("cls", "model", "status", "body", "ok"),
    [
        (
            OpenAIAPI,
            "gpt-6.1-terra",
            429,
            {
                "error": {
                    "message": "You exceeded your current quota, please check your plan and "
                    "billing details.",
                    "type": "insufficient_quota",
                    "code": "insufficient_quota",
                }
            },
            openai_ok(VALID),
        ),
        (
            AnthropicAPI,
            "claude-sonnet-5-5",
            402,
            {"type": "error", "error": {"type": "billing_error", "message": "Billing issue"}},
            anthropic_ok(VALID),
        ),
        (
            AnthropicAPI,
            "claude-sonnet-5-5",
            400,
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "Your credit balance is too low to access the Anthropic API.",
                },
            },
            anthropic_ok(VALID),
        ),
    ],
)
def test_billing_errors_block_the_account_until_unblocked(
    ready: Engine, cls: type, model: str, status: int, body: dict[str, Any], ok: dict[str, Any]
) -> None:
    from mi.llm.spend import SpendGuard

    rec = Recorder(reply(status, body))
    with pytest.raises(BillingExhausted, match="stopped for this month"):
        cls(model, transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert len(rec.requests) == 1
    assert [r.entry for r in _ledger(ready)] == ["reserve", "block", "release"]
    # the next call is refused without any HTTP request
    again = Recorder(reply(200, ok))
    with pytest.raises(BudgetExceeded, match="blocked"):
        cls(model, transport=again.transport).complete("t", "S.", SCHEMA, DOCS)
    assert again.requests == []
    SpendGuard(ready).unblock(cls.account, "owner topped up")
    cls(model, transport=again.transport).complete("t", "S.", SCHEMA, DOCS)
    assert len(again.requests) == 1


def test_other_accounts_are_not_blocked(ready: Engine) -> None:
    body = {"error": {"message": "insufficient_quota", "code": "insufficient_quota"}}
    with pytest.raises(BillingExhausted):
        OpenAIAPI("gpt-6.1-terra", transport=Recorder(reply(429, body)).transport).complete(
            "t", "S.", SCHEMA, DOCS
        )
    rec = Recorder(reply(200, anthropic_ok(VALID)))
    AnthropicAPI("claude-sonnet-5-5", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert len(rec.requests) == 1


# --- configuration ----------------------------------------------------------------------------


def test_refuses_without_a_bound_engine(paid_root: Path) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(NotConfigured, match="cost ledger"):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert rec.requests == []
    # The probe is a local readiness check (Gemini review): key, price and budget are fine, so
    # it reports OK without any request; the ledger is enforced on the real call above.
    assert OpenAIAPI("gpt-6.1-terra", transport=rec.transport).probe() == "OK"
    assert rec.requests == []


def test_refuses_without_a_key_file(data_root: Path, engine: Engine) -> None:
    rec = Recorder(reply(200, openai_ok(VALID)))
    with call_context(engine=engine), pytest.raises(NotConfigured, match="secrets/openai-api-key"):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert rec.requests == []


def test_options_name_only_the_providers_own_key_file_account_and_endpoint(
    ready: Engine, paid_root: Path
) -> None:
    """A first-party route reads the provider's own key file and bills to the provider's one
    account at its priced endpoint (owner decision 2026-11-22, spec item 2): another key file
    (one that exists and holds a key of the provider included), account label or endpoint is
    refused when the route is built, before anything is sent."""
    from api_fakes import OPENAI_KEY, write_key

    write_key(paid_root, "openai-project-b", "sk-proj-SECONDprojectKEY0123456789")
    rec = Recorder(reply(200, openai_ok(VALID)))
    OpenAIAPI(
        "gpt-6.1-terra",
        transport=rec.transport,
        key_file="openai-api-key",  # its own key file, spelled out
        base_url="https://api.openai.com/v1/",  # its own priced endpoint, spelled out
        account="openai",  # its own account
    ).complete("t", "S.", SCHEMA, DOCS)
    (req,) = rec.requests
    assert str(req.url) == "https://api.openai.com/v1/responses"
    assert req.headers["authorization"] == f"Bearer {OPENAI_KEY}"
    assert {r.account for r in _ledger(ready)} == {"openai"}
    for options, match in (
        ({"key_file": "openai-project-b"}, "own key file"),
        ({"account": "openai-b"}, "alternate account"),
        ({"base_url": "https://proxy.example.test/v1/"}, "priced endpoint"),
    ):
        with pytest.raises(ValueError, match=match):
            OpenAIAPI("gpt-6.1-terra", transport=rec.transport, **options)
    assert len(rec.requests) == 1
