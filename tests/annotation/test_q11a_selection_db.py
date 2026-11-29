"""Q11a: triage-gated selection for paid annotation seats, pre-filter, audit and overlap samples,
v1 compatibility under prompt v2, and the bounded quote re-ask (database, fake HTTP only)."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.annotation.gate import api_seat_weekly_docs
from mi.annotation.panel import (
    INITIAL_ROSTER,
    PanelConfig,
    PanelConfigError,
    load_panel_config,
    recommended_starting_panel_config,
    write_panel_config,
)
from mi.annotation.prompts import (
    ANNOTATION_PROMPT_V1,
    ARCHIVED_ANNOTATION_CONTRACTS,
    CURRENT_ANNOTATION_PROMPT_SHA,
)
from mi.annotation.runner import api_storage_options, route_options, run_panel
from mi.annotation.selection import SelectionPolicy, in_audit_sample, in_overlap_sample
from mi.annotation.store import SeatConfig as StorageSeat
from mi.annotation.store import ingest_annotation_attempt
from mi.annotation.triage import TRIAGE_TASK, TRIAGE_TEMPLATE_SHA
from mi.db.models import (
    Annotation,
    AnnotationTriage,
    Document,
    ExtractionRun,
    LLMCall,
    LLMCostLedger,
    Source,
)
from mi.llm.router import RouteEntry
from tests.annotation.conftest import FIXED_NOW
from tests.annotation.test_api_seats import api_env, approve, gate, only_sources

pytestmark = pytest.mark.db

NEWS = (
    "Bank of Russia weekly monitoring of sector financial flows. Payments of exporters fell "
    "13.7% below normal while consumer demand held 6.7% above normal. Coal mining receipts hit "
    "a record shortfall of -58.8%."
)
PRIVACY = (
    "Политика в отношении обработки персональных данных ООО «Компания БКС». "
    "Настоящий документ определяет политику в отношении обработки персональных данных."
)
STUB = "В Госдуме рассказали о налоговых льготах"


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def annotation_result(quote: str | None = None) -> dict[str, Any]:
    entities = []
    if quote is not None:
        entities.append(
            {
                "kind": "sector",
                "unresolved_text": "Coal mining",
                "signal_type": "actual",
                "direction": -1,
                "magnitude": 1,
                "sentiment": -0.5,
                "expected_horizon": "weeks",
                "confidence": 0.6,
                "evidence_quote": quote,
            }
        )
    return {
        "event_type": "macro_release",
        "is_new_information": True,
        "surprise": 0,
        "summary_en": "Exporters' payments fell below normal.",
        "entities": entities,
    }


class PanelMock:
    """OpenAI Responses double for annotation, triage and quote re-ask requests."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.worth: dict[str, bool] = {}  # triage decision per document id (default True)
        self.annotation_quote: str | None = None
        self.reask_quote: str | None = None
        self.transport = httpx.MockTransport(self.handle)

    @staticmethod
    def text_of(body: dict[str, Any]) -> str:
        parts = []
        for item in body["input"]:
            content = item["content"]
            if isinstance(content, str):
                parts.append(content)
            else:
                parts.extend(p.get("text", "") for p in content)
        return "\n".join(parts)

    def kind(self, body: dict[str, Any]) -> str:
        text = self.text_of(body)
        for task in (TRIAGE_TASK, "annotation_quote_reask"):
            if f"TASK: {task}" in text:
                return task
        return "annotation"

    def ids(self, body: dict[str, Any]) -> list[str]:
        listed = self.text_of(body).split("DOCUMENT IDS IN THIS REQUEST: ", 1)[1]
        return json.loads(listed[: listed.index("]") + 1])

    def sent(self, kind: str) -> list[str]:
        return [i for body in self.requests if self.kind(body) == kind for i in self.ids(body)]

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        kind, ids = self.kind(body), self.ids(body)
        if kind == TRIAGE_TASK:
            results = [
                {
                    "doc_id": i,
                    "result": {
                        "worth_annotating": self.worth.get(i, True),
                        "doc_class": "news" if self.worth.get(i, True) else "boilerplate",
                        "reason": "Fake triage decision.",
                        "confidence": 0.9,
                    },
                }
                for i in ids
            ]
        elif kind == "annotation_quote_reask":
            results = [
                {
                    "doc_id": i,
                    "result": {"quotes": [{"index": 0, "evidence_quote": self.reask_quote}]},
                }
                for i in ids
            ]
        else:
            results = [
                {"doc_id": i, "result": annotation_result(self.annotation_quote)} for i in ids
            ]
        return httpx.Response(
            200,
            json={
                "id": f"resp_{len(self.requests)}",
                "model": body["model"] + "-2026-11-01",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": json.dumps({"results": results})}
                        ],
                    }
                ],
                "usage": {"input_tokens": 1000, "output_tokens": 200},
            },
        )


def make_source(engine: Any, slug: str | None = None, tier: int = 3) -> Source:
    with Session(engine, expire_on_commit=False) as session:
        source = Source(
            slug=slug or f"q11a-{uuid.uuid4()}", name="Q11a", source_type="web", tier=tier
        )
        session.add(source)
        session.commit()
        return source


def make_docs(
    engine: Any,
    source: Source,
    texts: list[str],
    *,
    title: str = "Item",
    gate_approved: bool = False,
) -> list[uuid.UUID]:
    with Session(engine) as session:
        docs = [
            Document(
                source_id=source.id,
                title=f"{title} {i}",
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
    if gate_approved:
        approve(engine, ids)
    return ids


def paid_seat(**overrides: Any) -> dict[str, Any]:
    return {
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "cli_mode": "api",
        "mode": "auto",
        "effort": "high",
        "weekly_cap": 500,
        "batch_size": 15,
        "weekly_usd_cap": 10.0,
        "sources": "all",
        **overrides,
    }


def triage_seat(**overrides: Any) -> dict[str, Any]:
    return paid_seat(model="gpt-6-luna", task="triage", effort="low", **overrides)


def setup_env(data_root: Path) -> None:
    api_env(data_root, account="openai", models=("gpt-6.2-sol", "gpt-6-luna", "gpt-6.1-terra"))


def hook(mock: PanelMock) -> Callable[[Any], dict[str, Any]]:
    return lambda cfg: {"transport": mock.transport}


def rows(engine: Any, model: Any, *where: Any) -> list[Any]:
    with Session(engine) as session:
        return list(session.scalars(select(model).where(*where)))


# --- configuration -----------------------------------------------------------------------------


def test_roster_ships_triage_seats_off_and_paid_annotation_seats_require_triage() -> None:
    haiku = INITIAL_ROSTER["triage-claude-haiku-5-5"]
    luna = INITIAL_ROSTER["triage-gpt-6-luna"]
    assert (haiku.provider, haiku.model, haiku.cli_mode, haiku.task) == (
        "anthropic",
        "claude-haiku-5-5",
        "api",
        "triage",
    )
    assert (luna.provider, luna.model, luna.task) == ("openai", "gpt-6-luna", "triage")
    starting = recommended_starting_panel_config()
    for name in ("triage-claude-haiku-5-5", "triage-gpt-6-luna"):
        assert INITIAL_ROSTER[name].mode == "off" and starting.seat(name).mode == "off"
        assert INITIAL_ROSTER[name].triage == "off" and INITIAL_ROSTER[name].is_triage
    for name in ("bulk-gpt-6.1-terra", "tier1-gpt-6.2-sol", "tier1-claude-sonnet-5-5"):
        assert INITIAL_ROSTER[name].requires_triage and INITIAL_ROSTER[name].mode == "off"
    # The overlap sample gets a second family: Anthropic next to the OpenAI bulk seat.
    assert INITIAL_ROSTER["tier1-claude-sonnet-5-5"].overlap
    assert not INITIAL_ROSTER["bulk-gpt-6.1-terra"].overlap
    assert not INITIAL_ROSTER["tier1-gpt-6.2-sol"].overlap
    # CLI subscription seats keep their pre-Q11a selection.
    assert INITIAL_ROSTER["claude-sonnet-5-5"].triage == "off"
    # Item 6: Terra runs at effort high (medium under-annotated in the trial).
    assert INITIAL_ROSTER["bulk-gpt-6.1-terra"].effort == "high"
    assert PanelConfig().selection == SelectionPolicy(80, 0.05, 0.10, 3000)


def test_selection_block_and_seat_keys_parse_and_validate() -> None:
    panel = PanelConfig.from_mapping(
        {
            "selection": {"min_chars": 120, "audit_fraction": 0.2, "overlap_fraction": 0.0},
            "seats": {
                "paid": paid_seat(overlap=True),
                "cheap": triage_seat(),
                "free": {"provider": "agy", "model": "gemini-3.8-flash"},
            },
        }
    )
    assert panel.selection == SelectionPolicy(120, 0.2, 0.0, 3000)
    assert panel.seat("paid").requires_triage and panel.seat("paid").overlap
    assert panel.seat("cheap").is_triage and not panel.seat("cheap").requires_triage
    assert panel.seat("free").triage == "off"
    for bad, match in (
        ({"selection": {"audit_fraction": 2}}, "audit_fraction"),
        ({"selection": {"surprise": 1}}, "unknown keys"),
        ({"seats": {"x": paid_seat(task="summarize")}}, "task must be one of"),
        ({"seats": {"x": paid_seat(triage="maybe")}}, "triage must be one of"),
        ({"seats": {"x": triage_seat(overlap=True)}}, "triage seat"),
    ):
        with pytest.raises(PanelConfigError, match=match):
            PanelConfig.from_mapping(bad)


def test_unquoted_yaml_triage_off_is_accepted() -> None:
    """YAML reads an unquoted ``triage: off`` as the boolean false (on an owner-triggered mode:
    a paid auto seat must require triage, tests/annotation/test_q11a_r3_panel.py)."""
    panel = PanelConfig.from_yaml(
        "seats:\n  paid:\n    "
        + "\n    ".join(f"{k}: {json.dumps(v)}" for k, v in paid_seat(mode="manual").items())
        + "\n    triage: off\n"
    )
    assert panel.seat("paid").triage == "off" and panel.seat("paid").requires_triage
    on = PanelConfig.from_mapping({"seats": {"paid": paid_seat(triage=True)}})
    assert on.seat("paid").requires_triage


def test_samples_are_deterministic_and_proportional() -> None:
    policy = SelectionPolicy(audit_fraction=0.05, overlap_fraction=0.10)
    ids = [uuid.UUID(int=i * 7919) for i in range(4000)]
    audited = sum(in_audit_sample(i, policy) for i in ids)
    overlapped = sum(in_overlap_sample(i, policy) for i in ids)
    assert 120 < audited < 280 and 300 < overlapped < 500
    assert [in_audit_sample(i, policy) for i in ids[:50]] == [
        in_audit_sample(i, policy) for i in ids[:50]
    ]
    assert not any(in_audit_sample(i, SelectionPolicy(audit_fraction=0.0)) for i in ids)
    assert all(in_overlap_sample(i, SelectionPolicy(overlap_fraction=1.0)) for i in ids)


# --- selection ---------------------------------------------------------------------------------


def test_paid_seat_spends_only_on_triaged_news_and_never_on_stubs_or_boilerplate(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_env(data_root)
    source = make_source(engine)
    news = make_docs(engine, source, [f"{NEWS} Item {i}." for i in range(5)])
    privacy = make_docs(
        engine,
        source,
        [f"{PRIVACY} {i}" for i in range(5)],
        title="Политикой обработки персональных данных",
    )
    stubs = make_docs(engine, source, [f"{STUB} {i}" for i in range(3)])
    only_sources(monkeypatch, source)
    write_panel_config(
        {
            "selection": {"audit_fraction": 0.0},
            "seats": {"annotator": paid_seat(), "triage-gpt-6-luna": triage_seat()},
        }
    )
    mock = PanelMock()
    mock.worth = {str(i): False for i in privacy}
    reports = {r.seat: r for r in run_panel(engine, gate=gate(), route_options_hook=hook(mock))}

    assert reports["triage-gpt-6-luna"].completed == 10, reports
    assert reports["annotator"].completed == 5, reports
    # Stubs were never sent to any model; privacy pages went to triage only.
    assert set(mock.sent(TRIAGE_TASK)) == {str(i) for i in news + privacy}
    assert set(mock.sent("annotation")) == {str(i) for i in news}
    assert not {str(i) for i in stubs} & {i for b in mock.requests for i in mock.ids(b)}

    skips = rows(engine, AnnotationTriage, AnnotationTriage.stage == "prefilter")
    assert {r.document_id for r in skips} == set(stubs)
    assert all(not r.worth_annotating and r.reason.startswith("too_short") for r in skips)
    assert all(r.extraction_run_id is None and r.seat is None for r in skips)

    decisions = rows(engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert len(decisions) == 10 and all(
        r.status == "ok" and r.seat == "triage-gpt-6-luna" for r in decisions
    )
    by_doc = {r.document_id: r for r in decisions}
    assert all(by_doc[i].features["boilerplate_hit"] for i in privacy)
    assert not any(by_doc[i].features["boilerplate_hit"] for i in news)
    assert all(
        by_doc[i].doc_class == "boilerplate" and not by_doc[i].worth_annotating for i in privacy
    )
    assert all(r.provenance["call_ids"] and r.raw_output["reason"] for r in decisions)
    assert all(r.template_sha == TRIAGE_TEMPLATE_SHA for r in decisions)
    runs = rows(engine, ExtractionRun, ExtractionRun.task == TRIAGE_TASK)
    assert len(runs) == 1 and set(runs[0].document_ids) == set(news + privacy)
    # The triage call went through the ledger and the call log under its own seat and task.
    calls = rows(engine, LLMCall, LLMCall.seat == "triage-gpt-6-luna")
    assert [c.task for c in calls] == [TRIAGE_TASK] and calls[0].usd is not None
    assert {
        e.entry for e in rows(engine, LLMCostLedger, LLMCostLedger.seat == "triage-gpt-6-luna")
    } == {
        "reserve",
        "settle",
    }

    stored = rows(engine, Annotation, Annotation.seat_revision.like("annotator:%"))
    assert {a.document_id for a in stored} == set(news)
    assert all(
        a.template_sha == CURRENT_ANNOTATION_PROMPT_SHA and a.schema_version == "v4" for a in stored
    )
    for ann in stored:
        selection = ann.data["selection"]
        assert selection["triage"]["worth_annotating"] is True and selection["audit"] is False
        assert selection["triage"]["decision_ids"] == [str(by_doc[ann.document_id].id)]
    # Pre-filtered and triaged-out documents never count against the paid seat's weekly cap.
    assert api_seat_weekly_docs(engine, "annotator", FIXED_NOW) == 5


def test_a_paid_seat_without_any_triage_decision_sends_nothing(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_env(data_root)
    source = make_source(engine)
    make_docs(engine, source, [f"{NEWS} {i}" for i in range(6)])
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat()}})
    mock = PanelMock()
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert (report.completed, report.failed, mock.requests) == (0, 0, [])
    assert report.reason == "fewer_than_five_missing_documents"


def test_the_audit_sample_sends_negative_decisions_flagged_audit(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_env(data_root)
    source = make_source(engine)
    privacy = make_docs(engine, source, [f"{PRIVACY} {i}" for i in range(5)])
    only_sources(monkeypatch, source)
    write_panel_config(
        {
            "selection": {"audit_fraction": 1.0},
            "seats": {"annotator": paid_seat(), "triage-gpt-6-luna": triage_seat()},
        }
    )
    mock = PanelMock()
    mock.worth = {str(i): False for i in privacy}
    run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    stored = rows(engine, Annotation, Annotation.seat_revision.like("annotator:%"))
    assert {a.document_id for a in stored} == set(privacy)
    assert all(a.data["selection"]["audit"] is True for a in stored)
    assert all(a.data["selection"]["triage"]["worth_annotating"] is False for a in stored)


def test_an_overlap_seat_of_the_same_family_takes_no_overlap_sample(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overlap is a second model *family* (Round 1 review: this test used to accept a second
    OpenAI seat as overlap). Two OpenAI seats give no cross-family pair, so the overlap seat
    takes nothing outside its sources; the two-family case is
    tests/annotation/test_q11a_r1_overlap_db.py."""
    setup_env(data_root)
    source = make_source(engine)
    news = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)])
    only_sources(monkeypatch, source)

    def run(fraction: float) -> list[Annotation]:
        write_panel_config(
            {
                "selection": {"overlap_fraction": fraction},
                "seats": {
                    "bulk": paid_seat(model="gpt-6.1-terra"),
                    "second": paid_seat(sources=["no-such-source"], overlap=True),
                    "triage-gpt-6-luna": triage_seat(),
                },
            }
        )
        run_panel(engine, gate=gate(), route_options_hook=hook(PanelMock()))
        return rows(engine, Annotation, Annotation.seat_revision.like("second:%"))

    assert run(0.0) == []
    assert run(1.0) == []  # gpt-6.2-sol and gpt-6.1-terra are one family (openai)
    bulk = rows(engine, Annotation, Annotation.seat_revision.like("bulk:%"))
    assert {a.document_id for a in bulk} == set(news)
    assert all(a.data["selection"]["via"] == "sources" for a in bulk)
    # Selected in the first run, at overlap_fraction 0: not sample members.
    assert not any(a.data["selection"]["overlap_sample"] for a in bulk)
    assert all(a.data["selection"]["family"] == "openai" for a in bulk)


def test_v1_annotations_stay_done_under_prompt_v2(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(10)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    # The cell identity the runner computes for this seat (its effective API options).
    cfg = load_panel_config().seat("annotator")
    provider = RouteEntry(cfg.provider, cfg.model, cfg.cli_mode, route_options(cfg)).build()
    storage = StorageSeat(
        seat="annotator",
        provider="openai",
        mode="api",
        requested_model="gpt-6.2-sol",
        effort="high",
        cli_version="api",
        options=api_storage_options(provider),
    )
    with Session(engine) as session, session.begin():
        for doc_id in ids[:5]:
            doc = session.get(Document, doc_id)
            v1 = ingest_annotation_attempt(
                session,
                doc=doc,
                seat_config=storage,
                raw_payload=annotation_result(),
                prompt=ANNOTATION_PROMPT_V1,
            )
            assert v1.ok and v1.schema_version == "v1"
        archived_v4, _ = ARCHIVED_ANNOTATION_CONTRACTS
        archived = ingest_annotation_attempt(
            session,
            doc=session.get(Document, ids[5]),
            seat_config=storage,
            raw_payload=annotation_result(),
            prompt=archived_v4.prompt,
            schema_version=archived_v4.schema_version,
        )
        assert archived.ok and archived.template_sha == archived_v4.template_sha
    mock = PanelMock()
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert report.completed == 5
    assert set(mock.sent("annotation")) == {str(i) for i in ids[5:]}


def test_a_failing_quote_is_reasked_once_and_kept_when_the_seat_supplies_a_verbatim_one(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    mock = PanelMock()
    mock.annotation_quote = "Coal output collapsed to a record low."
    mock.reask_quote = "Coal mining receipts hit a record shortfall of -58.8%."
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert report.completed == 5
    kinds = [mock.kind(b) for b in mock.requests]
    assert kinds == ["annotation", "annotation_quote_reask"]  # one bounded re-ask for the group
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    for ann in stored:
        validation = ann.data["validation"]
        assert validation["dropped_entities"] == 0 and validation["entities_kept"] == 1
        assert validation["reask"]["status"] == "ok" and validation["reask"]["fixed"] == [0]
        assert validation["reask"]["call_ids"]
        assert ann.data["annotation"]["entities"][0]["evidence_quote"] == mock.reask_quote
        assert ann.data["raw_output"]["entities"][0]["evidence_quote"] == mock.annotation_quote
    # Both calls are paid and in the ledger.
    reserves = rows(
        engine, LLMCostLedger, LLMCostLedger.seat == "annotator", LLMCostLedger.entry == "reserve"
    )
    assert len(reserves) == 2
    calls = rows(engine, LLMCall, LLMCall.seat == "annotator")
    assert sorted(c.task for c in calls) == ["annotation", "annotation_quote_reask"]


def test_an_unfixable_quote_drops_only_its_entity_after_the_reask(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    mock = PanelMock()
    mock.annotation_quote = "Coal output collapsed to a record low."
    mock.reask_quote = None
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert report.completed == 5 and report.failed == 0
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert all(a.ok and a.data["validation"]["dropped_entities"] == 1 for a in stored)
    assert all(a.data["validation"]["dropped"][0]["reason"] == "quote_not_found" for a in stored)


def test_a_paid_v1_call_left_unstored_at_the_upgrade_is_replayed_under_v1(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sync recovery keeps the Q9b no-pay-twice protection across the prompt v2 upgrade."""
    import mi.annotation.runner as runner
    from mi.annotation.prompts import ANNOTATION_CONTRACT_V1, ANNOTATION_PROMPT_SHA

    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    mock = PanelMock()
    real_store = runner.store_batch_annotations
    runner_contract = runner.CURRENT_ANNOTATION_CONTRACT
    assert runner_contract.schema_version == "v4"

    def killed(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("items_by_doc_id"):
            raise RuntimeError("worker killed before storing annotations")
        return real_store(*args, **kwargs)

    # A pre-upgrade worker paid for a v1 call and died before storing it.
    monkeypatch.setattr(runner, "CURRENT_ANNOTATION_CONTRACT", ANNOTATION_CONTRACT_V1)
    monkeypatch.setattr(runner, "store_batch_annotations", killed)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 1

    # The upgraded worker replays it under v1 (no new request) and does not re-buy under v2.
    monkeypatch.setattr(runner, "CURRENT_ANNOTATION_CONTRACT", runner_contract)
    monkeypatch.setattr(runner, "store_batch_annotations", real_store)
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 1
    assert any(line.endswith(":recovered=5") for line in report.recovered), report
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert len(stored) == 5
    assert {(a.template_sha, a.schema_version) for a in stored} == {(ANNOTATION_PROMPT_SHA, "v1")}
    assert all(a.ok for a in stored)
