"""Generic OpenAI-compatible chat-completions seat (Q9b: key file under secrets/ + USD ledger)."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from api_fakes import LOCAL_KEY, Recorder, chat_ok, reply, write_key
from llm_fakes import SCHEMA, VALID
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.db.models import LLMCostLedger
from mi.llm import rawlog
from mi.llm.context import call_context
from mi.llm.providers import OpenAICompatAPI
from mi.llm.types import AuthExpired, Document, NotConfigured, ProviderError, QuotaExceeded

LOCAL = {"base_url": "https://api.example.test/v1", "account": "openai_compat"}


@pytest.fixture
def ready(paid_root: Path, engine: Engine) -> Iterator[Engine]:
    with call_context(engine=engine, seat="local"):
        yield engine


def test_not_configured_without_key_file(data_root: Path, engine: Engine, monkeypatch) -> None:
    monkeypatch.setenv("MI_OPENAI_COMPAT_API_KEY", "sk-env-keys-are-ignored-0123456789")
    rec = Recorder(reply(200, chat_ok(VALID)))
    api = OpenAICompatAPI("local-model", "api", transport=rec.transport, **LOCAL)
    with (
        call_context(engine=engine),
        pytest.raises(NotConfigured, match="secrets/openai-compat-api-key"),
    ):
        api.complete("t", "p", SCHEMA)
    assert rec.requests == []


def test_not_configured_without_ledger(paid_root: Path) -> None:
    rec = Recorder(reply(200, chat_ok(VALID)))
    with pytest.raises(NotConfigured, match="cost ledger"):
        OpenAICompatAPI("local-model", transport=rec.transport, **LOCAL).complete("t", "p", SCHEMA)
    assert rec.requests == []


def test_calls_chat_completions_with_key_file(ready: Engine, paid_root: Path) -> None:
    write_key(paid_root, "free-credits", "sk-free-0123456789abcdefXYZ")
    rec = Recorder(reply(200, chat_ok(VALID, model="local-model")))
    api = OpenAICompatAPI(
        "local-model", "api", transport=rec.transport, key_file="free-credits", **LOCAL
    )
    result = api.complete("triage", "Summarise.", SCHEMA, [Document("d1", "text")])
    assert result.data == {"answer": "yes", "score": 2}
    p = result.provenance
    assert (p.provider, p.mode, p.model) == ("openai_compat", "api", "local-model")
    assert (p.input_tokens, p.output_tokens) == (40, 6)
    (req,) = rec.requests
    assert str(req.url) == "https://api.example.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-free-0123456789abcdefXYZ"
    body = json.loads(req.content)
    assert body["model"] == "local-model"
    assert "untrusted DATA" in body["messages"][0]["content"]
    # the key never reaches the raw log
    raw = rawlog.log_path().read_bytes()
    assert b"sk-free-0123456789" not in raw
    (record,) = rawlog.read(rawlog.log_path())
    assert record["response"]["status_code"] == 200
    with Session(ready) as s:
        entries = [r.entry for r in s.scalars(select(LLMCostLedger))]
    assert sorted(entries) == ["reserve", "settle"]


def test_default_key_file(ready: Engine) -> None:
    rec = Recorder(reply(200, chat_ok(VALID, model="local-model")))
    OpenAICompatAPI("local-model", transport=rec.transport, **LOCAL).complete("t", "p", SCHEMA)
    assert rec.requests[0].headers["authorization"] == f"Bearer {LOCAL_KEY}"


@pytest.mark.parametrize(
    ("status", "error"),
    [(429, QuotaExceeded), (401, AuthExpired), (403, AuthExpired), (500, ProviderError)],
)
def test_http_errors_classified(ready: Engine, status: int, error: type[Exception]) -> None:
    api = OpenAICompatAPI(
        "local-model", "api", transport=Recorder(reply(status, "boom")).transport, **LOCAL
    )
    with pytest.raises(error):
        api.complete("t", "p", SCHEMA)


def test_api_mode_only() -> None:
    with pytest.raises(ValueError):
        OpenAICompatAPI("m", "cli")


# --- sync-r2 review: chat-completions cache writes ------------------------------------------

CACHE_WRITE_USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 1,
    "prompt_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 80},
}


def test_chat_completions_cache_writes_are_parsed_as_their_own_kind() -> None:
    from mi.llm.usage import TokenUsage, chat_completions_usage

    assert chat_completions_usage(CACHE_WRITE_USAGE) == TokenUsage(
        input=0, cache_read=20, cache_write=80, output=1
    )
    # DeepSeek's top-level cache hits combine with a cache-write detail the same way.
    assert chat_completions_usage(
        {
            "prompt_tokens": 100,
            "prompt_cache_hit_tokens": 30,
            "prompt_tokens_details": {"cache_write_tokens": 50},
            "completion_tokens": 2,
        }
    ) == TokenUsage(input=20, cache_read=30, cache_write=50, output=2)


def test_chat_cache_hits_and_writes_beyond_the_prompt_are_not_billing_usage() -> None:
    """Counters that cannot all be part of the prompt cannot be priced: the call is charged its
    reservation instead of a clamped, understated split."""
    from mi.llm.usage import has_billing_usage

    usage = {
        "prompt_tokens": 100,
        "prompt_cache_hit_tokens": 50,
        "prompt_tokens_details": {"cache_write_tokens": 80},
        "completion_tokens": 1,
    }
    assert has_billing_usage("chat", usage) is False
    assert has_billing_usage("chat", CACHE_WRITE_USAGE) is True


@pytest.mark.parametrize("check", ["settlement", "next_dispatch"])
def test_chat_cache_writes_are_settled_at_their_rate_within_the_weekly_cap(
    engine: Engine, paid_root: Path, check: str
) -> None:
    """sync-r2 P1: the parser billed reported cache writes at the uncached input rate, so the
    settlement was understated ($0.000083 instead of $0.000803) and the weekly USD cap admitted
    a call that the correct charge refuses."""
    from decimal import Decimal

    from api_fakes import write_prices

    from mi.llm.types import BudgetExceeded

    write_prices(
        paid_root,
        {
            "openai_compat": {
                "review-local": {"input": 1, "cache_read": 0.1, "cache_write": 10, "output": 1}
            }
        },
    )
    rec = Recorder(reply(200, chat_ok(VALID, usage=CACHE_WRITE_USAGE)))
    api = OpenAICompatAPI("review-local", transport=rec.transport, **LOCAL)
    with call_context(engine=engine, seat="review"):
        result = api.complete("t", "Classify.", SCHEMA)
    with Session(engine) as s:
        settled = s.scalars(select(LLMCostLedger).where(LLMCostLedger.entry == "settle")).one()
        held = s.scalars(select(LLMCostLedger).where(LLMCostLedger.entry == "reserve")).one()
    if check == "settlement":
        # 0*1 + 20*0.1 + 80*10 + 1*1 = 803 per 1M tokens
        assert (settled.input_tokens, settled.cache_read_tokens) == (0, 20)
        assert (settled.cache_write_tokens, settled.usd) == (80, Decimal("0.000803"))
        assert result.provenance.usage["cache_write"] == 80
        assert result.provenance.usd == "0.000803"
        return
    # The next reservation (the same estimate) fits under the cap only next to an understated
    # charge: $0.0005 of headroom above it is less than the correct $0.000803.
    cap = Decimal(held.usd) + Decimal("0.000500")
    with (
        call_context(engine=engine, seat="review", seat_weekly_usd_cap=cap),
        pytest.raises(BudgetExceeded, match="weekly cap"),
    ):
        api.complete("t", "Classify.", SCHEMA)
    assert len(rec.requests) == 1
