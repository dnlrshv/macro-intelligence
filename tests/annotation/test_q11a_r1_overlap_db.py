"""Q11a Round 1: panel overlap means cross-family agreement labels. Two model families (an
OpenAI bulk seat and an Anthropic overlap seat, fake HTTP only), pair completions ahead of the
seat's own backlog, and the frozen gold reader (the export's computed coverage is tested in
tests/dataset/test_q11a_r1_export_db.py)."""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from mi.annotation.panel import write_panel_config
from mi.annotation.runner import _gold_ids, run_panel
from mi.annotation.selection import model_family_of
from mi.db.models import Annotation
from mi.eval.schema import EvalDocument, EvalSet, serialize_eval_set
from mi.llm.sandbox import write_private
from tests.annotation.test_api_seats import API_KEY, gate, only_sources
from tests.annotation.test_q11a_selection_db import (
    NEWS,
    PanelMock,
    annotation_result,
    hook,
    make_docs,
    make_source,
    paid_seat,
    rows,
)

pytestmark = pytest.mark.db

GOOD_QUOTE = "Coal mining receipts hit a record shortfall of -58.8%."


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def two_family_env(root: Path) -> None:
    for name in ("openai-api-key", "anthropic-api-key"):
        write_private(root, f"secrets/{name}", API_KEY + "\n")
        os.chmod(root / "secrets" / name, 0o600)
    write_private(
        root,
        "etc/llm_budgets.yaml",
        yaml.safe_dump({"version": 1, "monthly_usd": {"openai": 50.0, "anthropic": 50.0}}),
    )
    price = {"input": 2.0, "cache_read": 0.1, "cache_write": 2.0, "output": 10.0}
    write_private(
        root,
        "etc/llm_pricing.yaml",
        yaml.safe_dump(
            {
                "version": 1,
                "effective_date": "2026-11-18",
                "currency": "USD",
                "unit": "per_1m_tokens",
                "providers": {
                    "openai": {"gpt-6.1-terra": price, "gpt-6.2-sol": price},
                    "anthropic": {"claude-sonnet-5-5": price},
                },
            }
        ),
    )


def bulk_seat(**overrides: Any) -> dict[str, Any]:
    # Triage off: owner-triggered runs only (Q11a refuses it on a paid auto seat): run_seats.
    return paid_seat(**{"model": "gpt-6.1-terra", "triage": "off", "mode": "manual", **overrides})


def sonnet_seat(**overrides: Any) -> dict[str, Any]:
    return paid_seat(
        **{
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
            "triage": "off",
            "mode": "manual",
            **overrides,
        }
    )


def run_seats(engine: Any, mock: Any, *seats: str, **kwargs: Any) -> list[Any]:
    """Owner-triggered runs of ``seats``, one after the other in the order a panel run would
    take them (triage-off paid seats never run on auto, Q11a)."""
    return [
        report
        for seat in seats
        for report in run_panel(
            engine, gate=gate(), route_options_hook=hook(mock), seat=seat, **kwargs
        )
    ]


class TwoFamilyMock(PanelMock):
    """OpenAI Responses and Anthropic Messages doubles; records the family of each request."""

    def __init__(self) -> None:
        super().__init__()
        self.annotation_quote = GOOD_QUOTE
        self.families: list[str] = []

    @staticmethod
    def text_of(body: dict[str, Any]) -> str:
        if "messages" not in body:
            return PanelMock.text_of(body)
        parts = [block["text"] for block in body.get("system", [])]
        for message in body["messages"]:
            content = message["content"]
            parts.extend([content] if isinstance(content, str) else [c["text"] for c in content])
        return "\n".join(parts)

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "messages" not in body:
            self.families.append("openai")
            return super().handle(request)
        self.requests.append(body)
        self.families.append("anthropic")
        results = [
            {"doc_id": i, "result": annotation_result(self.annotation_quote)}
            for i in self.ids(body)
        ]
        return httpx.Response(
            200,
            json={
                "id": f"msg_{len(self.requests)}",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": json.dumps({"results": results})}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 1000,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 200,
                },
            },
        )


def annotated_by(engine: Any, seat: str) -> dict[Any, Annotation]:
    return {
        a.document_id: a
        for a in rows(engine, Annotation, Annotation.seat_revision.like(f"{seat}:%"))
        if a.ok
    }


def test_the_overlap_seat_completes_cross_family_pairs_outside_its_sources(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review: the overlap integration test used two OpenAI seats; overlap now means a second
    model family on the sampled documents another family annotated."""
    two_family_env(data_root)
    source = make_source(engine)
    news = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)

    def run(fraction: float) -> None:
        write_panel_config(
            {
                "selection": {"overlap_fraction": fraction},
                "seats": {
                    "bulk": bulk_seat(),
                    "second": sonnet_seat(sources=["no-such-source"], overlap=True),
                },
            }
        )
        run_seats(engine, mock, "bulk", "second")

    mock = TwoFamilyMock()
    run(0.0)
    assert set(annotated_by(engine, "bulk")) == set(news)
    assert annotated_by(engine, "second") == {}
    run(1.0)
    second = annotated_by(engine, "second")
    assert set(second) == set(news)
    assert mock.families == ["openai", "anthropic"]
    for ann in second.values():
        selection = ann.data["selection"]
        assert selection["via"] == "overlap" and selection["overlap_sample"] is True
        assert selection["family"] == "anthropic" and selection["pair_with"] == ["openai"]
        assert "overlap" not in selection  # membership is never stored as coverage


def test_a_same_family_overlap_seat_does_not_claim_cross_family_pairs(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    two_family_env(data_root)
    source = make_source(engine)
    make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config(
        {
            "selection": {"overlap_fraction": 1.0},
            "seats": {
                "bulk": bulk_seat(),
                "second": paid_seat(
                    sources=["no-such-source"], overlap=True, triage="off", mode="manual"
                ),
            },
        }
    )
    run_seats(engine, TwoFamilyMock(), "bulk", "second")
    assert annotated_by(engine, "second") == {}  # gpt-6.2-sol is the bulk seat's family


def test_pair_completions_come_before_the_overlap_seats_own_backlog(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review: independent caps and ordering could leave sampled documents with one family: a
    newer backlog in the overlap seat's own sources consumed its allowance first."""
    from sqlalchemy.orm import Session

    from mi.db.models import Document

    two_family_env(data_root)
    bulk_source = make_source(engine)
    own_source = make_source(engine)
    sampled = make_docs(
        engine, bulk_source, [f"{NEWS} sampled {i}" for i in range(5)], gate_approved=True
    )
    backlog = make_docs(
        engine, own_source, [f"{NEWS} backlog {i}" for i in range(5)], gate_approved=True
    )
    with Session(engine) as session, session.begin():
        for doc_id in sampled:  # older than the overlap seat's own backlog
            doc = session.get(Document, doc_id)
            doc.available_at = doc.available_at - timedelta(days=2)
    only_sources(monkeypatch, bulk_source, own_source)
    write_panel_config(
        {
            "selection": {"overlap_fraction": 1.0},
            "seats": {
                "bulk": bulk_seat(sources=[bulk_source.slug]),
                "second": sonnet_seat(sources=[own_source.slug], overlap=True),
            },
        }
    )
    run_seats(engine, TwoFamilyMock(), "bulk", "second", limit=5)
    assert set(annotated_by(engine, "bulk")) == set(sampled)
    second = annotated_by(engine, "second")
    assert set(second) == set(sampled), "the newer own-source backlog came first"
    assert not set(second) & set(backlog)


def test_the_gold_reader_accepts_the_canonical_frozen_serializer(data_root: Path) -> None:
    """Review: the runner rejected the sha256 field the frozen-gold serializer writes."""
    gold = EvalSet(
        frozen=True,
        task="annotation",
        gold_version="g1",
        documents=[
            EvalDocument(
                id="00000000-0000-0000-0000-0000000000aa", publisher="p", published_at="2026-11-01"
            )
        ],
    )
    write_private(data_root, "etc/annotation_gold.yaml", serialize_eval_set(gold, ".yaml"))
    assert {str(i) for i in _gold_ids(data_root)} == {"00000000-0000-0000-0000-0000000000aa"}


def test_model_families() -> None:
    assert model_family_of("claude-sonnet-5-5") == model_family_of("claude-haiku-5-5")
    assert model_family_of("gpt-6.1-terra") == model_family_of("gpt-6.2-sol") == "openai"
    assert model_family_of("sonnet") == "anthropic"
    assert model_family_of("mystery-1") == "model:mystery-1"
