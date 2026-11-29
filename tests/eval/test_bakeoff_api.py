"""Q9b: ``mi eval bakeoff`` runs paid API routes through the same pricing, ledger and call log."""

from __future__ import annotations

import json
import os
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session
from tests.annotation.conftest import (  # noqa: F401  (Postgres fixtures)
    engine,
    fresh_engine,
    migrated_template,
    pg_dsn,
)
from typer.testing import CliRunner

from mi.db.models import LLMCall, LLMCostLedger
from mi.eval.bakeoff import BakeoffError, run_bakeoff
from mi.eval.schema import EvalSet, serialize_eval_set
from mi.llm.router import RouteEntry, Routing
from mi.llm.sandbox import write_private

API_KEY = "sk-test-" + "b" * 32


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.delenv("MI_PG_DSN", raising=False)
    return root


@pytest.fixture
def account(data_root: Path) -> str:
    """OpenAI's budget account (its only one: ``mi.llm.billing``), with a key, a budget and a
    price. Ledger rows are told apart by their run or seat, not by a private account."""
    name = "openai"
    write_private(data_root, "secrets/openai-api-key", API_KEY + "\n")
    os.chmod(data_root / "secrets" / "openai-api-key", 0o600)
    write_private(data_root, "etc/llm_budgets.yaml", yaml.safe_dump({"monthly_usd": {name: 20}}))
    write_private(
        data_root,
        "etc/llm_pricing.yaml",
        yaml.safe_dump(
            {
                "effective_date": "2026-11-18",
                "providers": {
                    name: {
                        "gpt-6.1-terra": {
                            "input": 1.0,
                            "cache_read": 0.05,
                            "cache_write": 1.0,
                            "output": 5.0,
                        }
                    }
                },
            }
        ),
    )
    return name


class Responses:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": f"resp_{len(self.requests)}",
                "model": "gpt-6.1-terra-2026-10-01",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": '{"views": [], "forecasts": []}'}
                        ],
                    }
                ],
                "usage": {"input_tokens": 2000, "output_tokens": 400},
            },
        )


def _eval_set() -> EvalSet:
    return EvalSet.model_validate(
        {
            "documents": [
                {"id": "d1", "publisher": "P", "published_at": "2025-01-01", "forecasts": []},
                {"id": "d2", "publisher": "P", "published_at": "2025-01-02", "forecasts": []},
            ]
        }
    )


def _route(account: str, mock: Responses) -> RouteEntry:
    return RouteEntry(
        "openai",
        "gpt-6.1-terra",
        "api",
        {"account": account, "effort": "medium", "transport": mock.transport},
    )


@pytest.mark.db
def test_bakeoff_api_route_prices_records_and_reports_cost(
    engine: Any,  # noqa: F811
    data_root: Path,
    account: str,
) -> None:
    mock = Responses()
    report, results = run_bakeoff(
        _eval_set(),
        {"terra": _route(account, mock)},
        raw_output_dir=data_root / "eval" / "bakeoff-raw",
        engine=engine,
    )
    assert len(mock.requests) == 2
    # 2000 input * $1 + 400 output * $5 per 1M tokens, per document.
    assert results["terra"]["cost"]["usd"] == "0.008000"
    lines = [
        json.loads(line)
        for line in (data_root / "eval" / "bakeoff-raw" / "outputs.jsonl").read_text().splitlines()
    ]
    assert [line["usd"] for line in lines] == ["0.004000", "0.004000"]
    assert all(line["usage"]["input"] == 2000 and line["usage"]["output"] == 400 for line in lines)
    assert len({line["price_version"] for line in lines}) == 1 and lines[0]["price_version"]
    assert "transport" not in lines[0]["route"]  # test hook, not configuration
    assert "Cost (USD)" in report and "| terra |" in report
    assert "## Cost" in report and "0.008000" in report
    table = [line for line in report.splitlines() if line.startswith("| terra |")]
    assert table[0].rstrip(" |").endswith("0.0080")
    suggested = yaml.safe_load(report.split("```yaml\n", 1)[1].split("\n```", 1)[0])
    assert "transport" not in suggested["tasks"]["extraction"][0]

    run_id = lines[0]["run_id"]
    with Session(engine) as session:
        entries = list(
            session.scalars(
                select(LLMCostLedger).where(
                    LLMCostLedger.account == account, LLMCostLedger.run_id == run_id
                )
            )
        )
        calls = list(session.scalars(select(LLMCall).where(LLMCall.seat == "bakeoff:terra")))
    assert sorted(e.entry for e in entries) == ["reserve", "reserve", "settle", "settle"]
    assert {e.seat for e in entries} == {"bakeoff:terra"} and {e.run_id for e in entries} == {
        run_id
    }
    assert sum(Decimal(e.usd) for e in entries if e.entry == "settle") == Decimal("0.008")
    assert len(calls) == 2 and {c.run_id for c in calls} == {run_id}


@pytest.mark.db
@pytest.mark.parametrize(
    "base_url",
    [
        pytest.param("http://example.invalid/v1", id="remote-http"),
        pytest.param("https://user@example.invalid/v1", id="userinfo"),
        pytest.param("https://example.invalid/v1?query=value", id="query"),
        pytest.param("https://example.invalid/v1#fragment", id="fragment"),
    ],
)
def test_bakeoff_rejects_endpoints_before_loading_credentials(
    engine: Any,  # noqa: F811
    account: str,
    monkeypatch: pytest.MonkeyPatch,
    base_url: str,
) -> None:
    from mi.llm.providers import api_base
    from mi.llm.types import AllProvidersFailed, NotConfigured

    credentials_loaded = []
    load = api_base.load_api_key

    def load_key(filename: str) -> str:
        credentials_loaded.append(True)
        return load(filename)

    monkeypatch.setattr(api_base, "load_api_key", load_key)
    mock = Responses()
    compat = f"compat{uuid.uuid4().hex[:8]}"  # a generic route bills to an account of its own
    (entry,) = Routing.from_mapping(
        {
            "tasks": {
                "eval_bakeoff": [
                    {
                        "provider": "openai_compat",
                        "mode": "api",
                        "model": "gpt-6.1-terra",
                        "account": compat,
                        "key_file": "compat-api-key",
                        "base_url": base_url,
                        "transport": mock.transport,
                    }
                ]
            }
        }
    ).route("eval_bakeoff")
    with pytest.raises((AllProvidersFailed, NotConfigured), match="base_url") as exc:
        run_bakeoff(_eval_set(), {"unsafe": entry}, engine=engine)
    assert not credentials_loaded and not mock.requests
    assert base_url not in str(exc.value)
    with Session(engine) as session:
        assert (
            session.scalars(select(LLMCostLedger).where(LLMCostLedger.account == compat)).all()
            == []
        )


def test_bakeoff_api_route_without_ledger_fails_clearly(data_root: Path, account: str) -> None:
    mock = Responses()
    with pytest.raises(BakeoffError, match="needs the USD cost ledger: set MI_PG_DSN"):
        run_bakeoff(_eval_set(), {"terra": _route(account, mock)})
    assert mock.requests == []


def test_bakeoff_cli_reports_missing_ledger_for_api_routes(
    data_root: Path, account: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.eval import cli as eval_cli

    mock = Responses()
    eval_path = data_root / "set.yaml"
    eval_path.write_text(serialize_eval_set(_eval_set(), ".yaml"), encoding="utf-8")
    routing_path = data_root / "routing.yaml"
    routing_path.write_text("version: 1\n", encoding="utf-8")
    monkeypatch.setattr(
        eval_cli.Routing,
        "load",
        lambda *_a: Routing({"eval_bakeoff": (_route(account, mock),)}),
    )
    result = CliRunner().invoke(
        eval_cli.eval_app,
        ["bakeoff", str(eval_path), str(routing_path), "--out", str(data_root / "r.md")],
    )
    assert result.exit_code == 2
    assert "paid API route" in result.output and "MI_PG_DSN" in result.output
    assert mock.requests == []


@pytest.mark.db
def test_bakeoff_refuses_a_batch_route_before_any_reservation_or_request(
    engine: Any,  # noqa: F811
    data_root: Path,
    account: str,
) -> None:
    """r1 P1: bake-off accepted ``delivery: batch`` and spent synchronously (two mocked requests
    for two documents). A batch route is refused for the whole bake-off (provider Batch APIs run
    only through panel seats) before any route reserves or sends anything; also a route whose
    options were edited in code."""
    sync_mock, batch_mock = Responses(), Responses()
    batch = _route(account, batch_mock)
    batch.options["delivery"] = "batch"  # type: ignore[index]  # bypasses RouteEntry's own check
    first, terra = f"sync-{uuid.uuid4().hex[:8]}", f"terra-{uuid.uuid4().hex[:8]}"
    refused = rf"route {terra} \(openai/gpt-6.1-terra/api\).*panel seats"
    with pytest.raises(BakeoffError, match=refused):
        run_bakeoff(
            _eval_set(),
            {first: _route(account, sync_mock), terra: batch},
            raw_output_dir=data_root / "eval" / "bakeoff-raw",
            engine=engine,
        )
    assert sync_mock.requests == [] and batch_mock.requests == []
    assert not (data_root / "eval" / "bakeoff-raw" / "outputs.jsonl").exists()
    seats = [f"bakeoff:{first}", f"bakeoff:{terra}"]
    with Session(engine) as session:
        assert (
            session.scalars(select(LLMCostLedger).where(LLMCostLedger.seat.in_(seats))).all() == []
        )
        assert session.scalars(select(LLMCall).where(LLMCall.seat.in_(seats))).all() == []


def test_bakeoff_cli_refuses_a_batch_routing_file_naming_q9d(
    data_root: Path, account: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.eval import cli as eval_cli

    def no_request(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("a request was sent for a delivery: batch route")

    monkeypatch.setattr(httpx.Client, "send", no_request)
    eval_path = data_root / "set.yaml"
    eval_path.write_text(serialize_eval_set(_eval_set(), ".yaml"), encoding="utf-8")
    routing_path = data_root / "routing.yaml"
    entry = {"provider": "openai", "model": "gpt-6.1-terra", "mode": "api", "account": account}
    routing_path.write_text(
        yaml.safe_dump({"version": 1, "tasks": {"eval_bakeoff": [{**entry, "delivery": "batch"}]}}),
        encoding="utf-8",
    )
    out = data_root / "r.md"
    result = CliRunner().invoke(
        eval_cli.eval_app, ["bakeoff", str(eval_path), str(routing_path), "--out", str(out)]
    )
    assert result.exit_code == 2, result.output
    assert "delivery 'batch'" in result.output and "panel seats" in result.output
    assert not out.exists()


@pytest.fixture
def daytime(monkeypatch: pytest.MonkeyPatch) -> None:
    """13:00 Europe/Zurich: outside the 00:30-07:00 night window."""
    from datetime import UTC, datetime

    from mi.ops import window

    monkeypatch.setattr(window, "utc_now", lambda: datetime(2026, 11, 15, 12, tzinfo=UTC))


@pytest.fixture
def cli_route(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A subscription CLI route (claude) answered in-process."""
    from mi.llm.providers.claude import ClaudeCLI
    from mi.llm.types import RawResponse

    calls: list[str] = []

    def call(self: ClaudeCLI, prompt_text: str, json_schema: Any) -> RawResponse:
        calls.append(self.model)
        return RawResponse('{"views": [], "forecasts": []}')

    monkeypatch.setattr(ClaudeCLI, "check_configured", lambda self: None)
    monkeypatch.setattr(ClaudeCLI, "_call", call)
    return calls


def test_paid_routes_are_deferred_outside_the_night_window_cli_routes_run(
    data_root: Path, account: str, daytime: None, cli_route: list[str]
) -> None:
    mock = Responses()
    report, results = run_bakeoff(
        _eval_set(),
        {"terra": _route(account, mock), "claude": RouteEntry("claude", "sonnet", "cli")},
    )
    assert mock.requests == []  # no paid call during the day
    assert set(results) == {"claude"} and len(cli_route) == 2
    assert "## Deferred routes" in report and "- terra: outside_host_window" in report


def test_only_paid_routes_outside_the_window_defer_the_whole_bakeoff(
    data_root: Path, account: str, daytime: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.eval import cli as eval_cli
    from mi.ops.window import WindowClosed

    mock = Responses()
    with pytest.raises(WindowClosed):
        run_bakeoff(_eval_set(), {"terra": _route(account, mock)})
    eval_path = data_root / "set.yaml"
    eval_path.write_text(serialize_eval_set(_eval_set(), ".yaml"), encoding="utf-8")
    routing_path = data_root / "routing.yaml"
    routing_path.write_text("version: 1\n", encoding="utf-8")
    monkeypatch.setattr(
        eval_cli.Routing,
        "load",
        lambda *_a: Routing({"eval_bakeoff": (_route(account, mock),)}),
    )
    out = data_root / "r.md"
    result = CliRunner().invoke(
        eval_cli.eval_app, ["bakeoff", str(eval_path), str(routing_path), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "deferred to next window" in result.stdout
    assert not out.exists() and mock.requests == []


@pytest.mark.db
def test_paid_route_stops_when_the_window_closes_mid_route(
    engine: Any,  # noqa: F811
    data_root: Path,
    account: str,
    monkeypatch: pytest.MonkeyPatch,
    cli_route: list[str],
) -> None:
    from contextlib import contextmanager

    import mi.eval.bakeoff as bakeoff
    from mi.ops.window import WindowExpired

    mock = Responses()
    real = bakeoff.paid_route_window

    @contextmanager
    def closing(entry: RouteEntry) -> Any:
        if bakeoff.is_api_route(entry) and mock.requests:  # night ends after one paid call
            raise WindowExpired()
        with real(entry):
            yield

    monkeypatch.setattr(bakeoff, "paid_route_window", closing)
    report, results = run_bakeoff(
        _eval_set(),
        {"terra": _route(account, mock), "claude": RouteEntry("claude", "sonnet", "cli")},
        engine=engine,
    )
    assert len(mock.requests) == 1
    assert set(results) == {"claude"} and len(cli_route) == 2
    assert "- terra: host_window_checkpoint" in report


@pytest.mark.db
def test_bakeoff_cost_never_shows_a_token_kind_a_cli_route_did_not_report_as_zero(
    engine: Any,  # noqa: F811
    data_root: Path,
    account: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """sync-r2: CLI calls now carry the token counts their CLI prints, with the others null. The
    cost table sums the reported counts of a CLI route and shows an unreported kind as "-"."""
    from mi.llm.providers.claude import ClaudeCLI
    from mi.llm.types import RawResponse
    from mi.llm.usage import CLIUsage

    def call(self: ClaudeCLI, prompt_text: str, json_schema: Any) -> RawResponse:
        counts = CLIUsage(input=11, cache_read=3, cache_write=5, output=7)
        return RawResponse('{"views": [], "forecasts": []}', usage=counts)

    monkeypatch.setattr(ClaudeCLI, "check_configured", lambda self: None)
    monkeypatch.setattr(ClaudeCLI, "_call", call)
    report, results = run_bakeoff(
        _eval_set(),
        {"terra": _route(account, Responses()), "claude": RouteEntry("claude", "sonnet", "cli")},
        engine=engine,
    )
    assert results["claude"]["cost"]["usage"] == {
        "input": 22,
        "cache_read": 6,
        "cache_write": 10,
        "output": 14,
        "reasoning": None,
    }
    assert results["terra"]["cost"]["usage"]["reasoning"] == 0  # API usage: every kind known
    cost = report.split("## Cost", 1)[1]
    assert "| claude | 2 | 22 | 6 | 10 | 14 | - | - | - |" in cost


@pytest.mark.db
def test_a_billing_stop_whose_block_failed_stops_a_bakeoff_route_before_it_sends(
    fresh_engine: Any,  # noqa: F811
    data_root: Path,
    account: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """sync-resume-r3 (GPT-6.2-Sol #1, advisor fix 1): the bake-off ran no recovery and the
    shared dispatch gate checked committed block rows only, so after a seat's insufficient_quota
    whose account block could not be written, ``mi eval bakeoff`` still sent its paid requests.
    Its calls recover the account first: refused before any request, the stop written once.
    (Its own database: the stop blocks OpenAI's one account for the month.)"""
    ledger_db = fresh_engine
    from sqlalchemy.exc import OperationalError

    from mi.llm.context import call_context
    from mi.llm.providers import OpenAIAPI
    from mi.llm.spend import SpendGuard
    from mi.llm.types import AllProvidersFailed

    quota = httpx.MockTransport(
        lambda request: httpx.Response(402, json={"error": {"code": "insufficient_quota"}})
    )

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("block", {}, Exception("block: server closed the connection"))

    with (
        monkeypatch.context() as patch,
        call_context(engine=ledger_db, seat="annotation-seat", run_id="run-a"),
    ):
        patch.setattr(SpendGuard, "block", unavailable)
        with pytest.raises(OperationalError, match="server closed the connection"):
            OpenAIAPI("gpt-6.1-terra", transport=quota).complete("test", "test", {"type": "object"})
    mock = Responses()
    with pytest.raises(AllProvidersFailed, match=r"BUDGET: openai: blocked"):
        run_bakeoff(
            _eval_set(),
            {"terra": _route(account, mock)},
            raw_output_dir=data_root / "eval" / "bakeoff-raw",
            engine=ledger_db,
        )
    assert mock.requests == []
    with Session(ledger_db) as session:
        entries = session.scalars(
            select(LLMCostLedger).order_by(LLMCostLedger.created_at, LLMCostLedger.id)
        ).all()
    assert [(e.entry, e.seat) for e in entries] == [
        ("reserve", "annotation-seat"),
        ("block", None),
        ("release", "annotation-seat"),
    ]
    assert "recovered from the archived attempt" in (entries[1].reason or "")


def test_bakeoff_cli_refusing_an_endpoint_never_prints_its_credentials(
    data_root: Path, account: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync-resume-r3 (advisor fix 4): the first-party endpoint refusal echoed the configured
    URL, and ``mi eval bakeoff`` prints it; a URL with userinfo leaked its password there."""
    from mi.eval import cli as eval_cli

    def no_request(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("a request was sent for a refused route")

    monkeypatch.setattr(httpx.Client, "send", no_request)
    eval_path = data_root / "set.yaml"
    eval_path.write_text(serialize_eval_set(_eval_set(), ".yaml"), encoding="utf-8")
    routing_path = data_root / "routing.yaml"
    entry = {
        "provider": "openai",
        "model": "gpt-6.1-terra",
        "mode": "api",
        "base_url": "https://mi-user:hunter2-endpoint-secret@api.openai.com/v1",
    }
    routing_path.write_text(
        yaml.safe_dump({"version": 1, "tasks": {"eval_bakeoff": [entry]}}), encoding="utf-8"
    )
    out = data_root / "r.md"
    result = CliRunner().invoke(
        eval_cli.eval_app, ["bakeoff", str(eval_path), str(routing_path), "--out", str(out)]
    )
    assert result.exit_code == 2, result.output
    assert "priced endpoint" in result.output
    assert "hunter2-endpoint-secret" not in result.output and "mi-user" not in result.output
    assert not out.exists()
