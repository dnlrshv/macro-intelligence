"""Trial-5 annotation repairs through both fake-backed paid delivery paths."""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from sqlalchemy.orm import Session

from mi.annotation import runner, sync_recovery
from mi.annotation.runner import REASK_TASK
from mi.annotation.store import _with_reasked_quotes, validate_for_schema
from mi.db.models import Annotation, AnnotationEntity, Document, LLMCall, Target
from mi.llm import batch_api, rawlog
from mi.llm.batching import batch_schema
from mi.llm.spend import SpendGuard
from mi.llm.types import BudgetExceeded
from mi.llm.validate import parse_and_validate
from tests.annotation.test_api_seats import gate
from tests.annotation.test_batch_api import (
    FakeOpenAI,
    guard_for,
    job_row,
    only_job,
    poll,
    requests_of,
    run_seat,
    runner_seat,
    user_text,
)
from tests.annotation.test_batch_api import api_root as api_root
from tests.annotation.test_q11a_q9d_contract_db import (
    FIXED_QUOTE,
    LONG_SUMMARY,
    MISSING_QUOTE,
    entity,
    reply,
    result,
)
from tests.annotation.test_q11a_q9d_repair_db import repair_job_of
from tests.annotation.test_q11a_r1_runner_db import _kill_storage, _seat_only
from tests.annotation.test_q11a_r2_recovery_db import _age_calls
from tests.annotation.test_q11a_selection_db import PanelMock, hook, rows

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine):
    return teacher_engine


RATE_QUOTE = "We are neutral US, European and Japanese rates."
ACTUAL_BAD = "Acme shares traded at $10, and Beta shares rose."
ACTUAL_GOOD = "Acme shares rose to $10 from $8."
HEADING = "RMB: Нейтральная позиция"


def positioning(name, quote, *, direction=1, **kwargs):
    return entity(
        quote,
        unresolved_text=name,
        kind="fx",
        signal_type="positioning",
        direction=direction,
        measure="allocation",
        **kwargs,
    )


def sample(case):
    if case == "repair":
        text = f"{ACTUAL_BAD}\n{ACTUAL_GOOD}\n{HEADING}"
        actual = entity(ACTUAL_BAD, unresolved_text="Acme", measure="share price", direction=1)
        heading = positioning(
            "Neutral positioning is appropriate", HEADING, direction=0, canonical_id="JPY"
        )
        return (
            text,
            result(actual, heading),
            {
                "quotes": [
                    {"index": 0, "evidence_quote": ACTUAL_GOOD},
                    {"index": 1, "evidence_quote": None, "unresolved_text": "RMB"},
                ],
            },
        )
    if case == "unrepaired":
        actual = entity(ACTUAL_BAD, unresolved_text="Acme", measure="share price", direction=1)
        return ACTUAL_BAD, result(actual), {"quotes": [{"index": 0, "evidence_quote": ACTUAL_BAD}]}
    core = [
        positioning(name, f"{name}: Overweight")
        for name in (
            "AUD",
            "BRL",
            "CAD",
            "CHF",
            "CLP",
            "COP",
            "CZK",
            "GBP",
            "HUF",
            "IDR",
            "INR",
            "KRW",
        )
    ]
    extra = [
        entity(
            RATE_QUOTE,
            kind="rate",
            unresolved_text=name,
            label_en=label,
            signal_type="positioning",
            direction=0,
            measure="allocation",
        )
        for name, label in (
            ("US", "US rates"),
            ("European", "European rates"),
            ("Japanese rates", "Japanese rates"),
        )
    ]
    if case == "duplicate_prefix":
        core = [core[0]] * len(core)
        extra = [positioning("JPY", "JPY: Overweight")]
    supporting = entity("Swiss shares rose.", unresolved_text="Swiss", measure="share price")
    text = "\n".join(row["evidence_quote"] for row in [*core, extra[0], supporting])
    remaining = extra
    if case == "supporting":
        forecast = "We maintain our forecast that foreign investors will buy Swiss stocks."
        text += f"\n{forecast}"
        remaining = [{**supporting, "evidence_quote": forecast, "direction": 1}]
    raw = {
        **result(*core),
        "remaining_explicit_allocations": [
            {key: row[key] for key in ("unresolved_text", "direction", "evidence_quote")}
            for row in remaining
        ],
    }
    return text, raw, {"allocation_entities": [*extra, supporting, core[0]]}


def update_first_document(engine, ids, text):
    from mi.core.ids import sha256_text

    with Session(engine) as session, session.begin():
        doc = session.get(Document, ids[0])
        doc.clean_text = f"{doc.clean_text}\n{text}"
        doc.text_sha256 = sha256_text(doc.clean_text)
        if HEADING in text:
            session.add_all(
                [
                    Target(
                        id="CNY", name="Chinese yuan", kind="currency", meta={"aliases": ["RMB"]}
                    ),
                    Target(id="JPY", name="Japanese yen", kind="currency"),
                ]
            )


class RepairMock(PanelMock):
    def __init__(self, doc_id, raw, repaired):
        super().__init__()
        self.doc_id, self.raw, self.repaired = str(doc_id), raw, repaired

    def handle(self, request):
        response = super().handle(request)
        data = response.json()
        kind = self.kind(self.requests[-1])
        payload = self.repaired if kind == REASK_TASK else self.raw
        results = [
            {"doc_id": i, "result": payload if i == self.doc_id else result()}
            for i in self.ids(self.requests[-1])
        ]
        data["output"][0]["content"][0]["text"] = json.dumps({"results": results})
        return httpx.Response(200, json=data)


def assert_repair_payload(text, case):
    if case == "repair":
        assert '"candidate_names":["RMB"]' in text
        assert '"reason":"invalid_target_name"' in text
        assert '"signal_type":"positioning"' in text
        assert '"measure":"allocation"' in text and '"direction":0' in text
        assert '"reason":"actual_without_comparator"' in text
    elif case == "unrepaired":
        assert '"reason":"actual_without_comparator"' in text
    else:
        assert '"allocation_remaining":' in text
        assert '"unresolved_text":"US"' in text
        assert '"unresolved_text":"European"' in text
        assert '"unresolved_text":"Japanese rates"' in text
        assert '"unresolved_text":"AUD"' not in text


def assert_stored(engine, doc_id, case, *, refused=False):
    (ann,) = rows(engine, Annotation, Annotation.document_id == doc_id)
    assert ann.ok, ann.error
    entities = ann.data["annotation"]["entities"]
    validation = ann.data["validation"]
    if case == "repair":
        assert [e["evidence_quote"] for e in entities] == [ACTUAL_GOOD, HEADING]
        assert [e["unresolved_text"] for e in entities] == ["Acme", "RMB"]
        assert entities[1].get("canonical_id") is None
        stored = rows(engine, AnnotationEntity, AnnotationEntity.annotation_id == ann.id)
        assert [(e.ordinal, e.target_id) for e in sorted(stored, key=lambda e: e.ordinal)] == [
            (0, None),
            (1, "CNY"),
        ]
        assert validation["reask"]["fixed"] == [0, 1]
    elif case == "unrepaired":
        assert entities == []
        assert [drop["reason"] for drop in validation["dropped"]] == ["actual_without_comparator"]
        assert validation["reask"]["fixed"] == []
    elif case == "supporting":
        assert "allocation_overflow" not in validation.get("reask", {})
        assert len(entities) == 12
    elif case == "duplicate_prefix":
        assert "allocation_overflow" not in validation.get("reask", {})
        assert len(entities) == 1
    else:
        assert len(ann.data["raw_output"]["entities"]) == 12
        overflow = validation["reask"]["allocation_overflow"]
        if refused:
            assert len(entities) == 12 and overflow["status"] == "failed"
            assert "budget" in overflow["error"].lower()
        else:
            assert len(entities) == 15 and overflow["status"] == "ok"
            assert overflow["call_ids"]
            assert [(e["label_en"], e["direction"]) for e in entities[12:]] == [
                ("US rates", 0),
                ("European rates", 0),
                ("Japanese rates", 0),
            ]


@pytest.mark.parametrize(
    "case",
    [
        "overflow",
        "supporting",
        "duplicate_prefix",
        "repair",
        "unrepaired",
        "budget_refused",
        "lost_overflow",
    ],
)
def test_sync_annotation_continuation_and_repair_replay(engine, data_root, monkeypatch, case):
    ids = _seat_only(monkeypatch, engine, data_root)
    text, raw, repaired = sample(case)
    update_first_document(engine, ids, text)
    mock = RepairMock(ids[0], raw, repaired)

    def run():
        (report,) = runner.run_panel(
            engine, gate=gate(), route_options_hook=hook(mock), seat="annotator"
        )
        return report

    if case == "budget_refused":
        reserve = SpendGuard.reserve

        def refuse_second(self, **kwargs):
            if mock.requests:
                raise BudgetExceeded("Fake budget refusal before dispatch")
            return reserve(self, **kwargs)

        monkeypatch.setattr(SpendGuard, "reserve", refuse_second)
        assert run().completed == 5
        assert len(mock.requests) == 1
        assert_stored(engine, ids[0], case, refused=True)
        return
    if case in {"supporting", "duplicate_prefix"}:
        assert run().completed == 5
        assert len(mock.requests) == 1
    else:
        restore = _kill_storage(monkeypatch)
        with pytest.raises(RuntimeError, match="before storing annotations"):
            run()
        assert [mock.kind(body) for body in mock.requests] == ["annotation", REASK_TASK]
        assert_repair_payload(mock.text_of(mock.requests[-1]), case)
        restore()
        if case == "lost_overflow":
            _age_calls(engine, days=30)
            logged_call = sync_recovery._logged_call

            def missing_repair_body(row):
                return None if row.task == REASK_TASK else logged_call(row)

            monkeypatch.setattr(sync_recovery, "_logged_call", missing_repair_body)
            assert run().completed == 5
            assert len(mock.requests) == 2
            (ann,) = rows(engine, Annotation, Annotation.document_id == ids[0])
            assert ann.data["validation"]["entities_kept"] == 12
            overflow = ann.data["validation"]["reask"]["allocation_overflow"]
            assert overflow["status"] == "failed" and "unavailable" in overflow["error"]
            return
        assert run().completed == 5
        assert len(mock.requests) == 2
        (ann,) = rows(engine, Annotation, Annotation.document_id == ids[0])
        assert ann.data["validation"]["reask"]["recovered"] is True
    assert_stored(engine, ids[0], case)


@pytest.mark.parametrize(
    ("version", "change"),
    [("v3", None), ("v4", None), ("v4", "document_title"), ("v4", "reply_quote")],
)
def test_recover_paid_quote_reask_from_before_q11l(engine, data_root, version, change):
    # Captured from the fake-backed sync runner at 3dbfbfa, after the repair was
    # paid and before annotation storage. The archived prompt and block SHA are fixed.
    path = Path(__file__).parents[1] / "fixtures" / "q11l_pre_rollout_reasks.json"
    case = next(
        case for case in json.loads(path.read_text())["cases"] if case["schema_version"] == version
    )
    saved = case["document"]
    archive = case["repair_call"]
    meta = {k: v for k, v in saved["meta"].items() if k != "reporting_source"}
    meta["source_id"] = UUID(meta["source_id"])
    meta["available_at"] = datetime.fromisoformat(meta["available_at"])
    doc = Document(
        id=UUID(saved["id"]),
        clean_text=saved["text"],
        text_sha256=archive["documents"][0]["text_sha256"],
        **meta,
    )
    if change == "document_title":
        doc.title += " (edited)"
    if change == "reply_quote":
        response = archive["response"]
        response["text"] = response["text"].replace("Acme shares rose from $8 to $10.", "Acme")

    rawlog.record(archive, engine=engine, when=datetime.fromisoformat(archive["logged_at"]))
    (paid,) = rows(engine, LLMCall)
    parent = LLMCall(
        id=UUID(archive["caller"]["reask_of"][0]),
        seat=paid.seat,
        created_at=paid.created_at,
    )
    raw = case["primary_result"]
    with Session(engine) as session:
        repairs, held = sync_recovery._recover_reask(
            session,
            parent,
            {},
            [doc],
            {str(doc.id): raw},
            held=set(),
            reask_now=lambda *_: pytest.fail("a linked paid re-ask must not be bought again"),
            schema_version=version,
        )
    assert not held
    repair = repairs[str(doc.id)]
    if change == "document_title":
        assert repair["status"] == "failed"
        assert repair["quotes"] == {}
        return

    assert repair["status"] == "ok" and repair["recovered"] is True
    assert repair["call_ids"] == [str(paid.id)]
    assert len(rows(engine, LLMCall)) == 1
    repaired = _with_reasked_quotes(raw, repair)
    _, outcome, error = validate_for_schema(repaired, doc, version)
    assert outcome.ok, error
    if version == "v4":
        assert repair["surfaces"] == {"1": "RMB"}
    if change == "reply_quote":
        assert outcome.kept_indexes == [1]
        assert outcome.dropped[0]["reason"] == "actual_without_comparator"
    else:
        assert outcome.kept_indexes == ([0] if version == "v3" else [0, 1])
        assert outcome.payload.entities[0].evidence_quote == "Acme shares rose from $8 to $10."


@pytest.mark.parametrize("case", ["overflow", "repair", "unrepaired"])
def test_batch_annotation_continuation_and_repair_replay(engine, data_root, monkeypatch, case):
    _, name, ids = runner_seat(engine, data_root, monkeypatch, 5)
    text, raw, repaired = sample(case)
    update_first_document(engine, ids, text)
    fake = FakeOpenAI()
    assert run_seat(engine, name, fake).status == "submitted"
    primary = only_job(engine, name)
    (req,) = requests_of(engine, primary)
    fake.texts[req.custom_id] = reply({str(ids[0]): raw})
    fake.status = "completed"
    assert poll(engine, fake, guard_for(engine), primary).succeeded == 1
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}

    if case == "overflow":

        def tight(request):
            return batch_api.SendDecision(True, seat_weekly_usd_cap=Decimal("0.000001"))

        assert batch_api.dispatch_repairs(
            engine, seat=name, authorize=tight, guard=guard_for(engine)
        ) == (f"{primary}:{req.custom_id}:waiting:usd_allowance",)
        assert only_job(engine, name) == primary
    repair_fake = FakeOpenAI()
    assert run_seat(engine, name, repair_fake).repairs == (f"{primary}:{req.custom_id}:dispatched",)
    assert_repair_payload(user_text(repair_fake.lines[0]["body"]), case)
    repair = repair_job_of(engine, name, primary)
    assert job_row(engine, repair).schema_version == "mi.annotation.batch_reask/v4/2/allocations"
    (repair_req,) = requests_of(engine, repair)
    repair_fake.texts[repair_req.custom_id] = reply({str(ids[0]): repaired})
    repair_fake.status = "completed"
    assert poll(engine, repair_fake, guard_for(engine), repair).succeeded == 1
    assert run_seat(engine, name, repair_fake).repairs == ()
    assert repair_fake.calls.count(("POST", "/v1/batches")) == 1
    assert_stored(engine, ids[0], case)


def test_batch_allocation_continuation_accepts_mixed_legacy_repairs(engine, data_root, monkeypatch):
    _, name, ids = runner_seat(engine, data_root, monkeypatch, 5)
    text, raw, overflow = sample("overflow")
    update_first_document(engine, ids, text)
    overflow_id, summary_id, quote_id, both_id, unsolicited_id = map(str, ids)
    summary = {**result(), "summary_en": LONG_SUMMARY}
    quote = result(entity(MISSING_QUOTE))
    fake = FakeOpenAI()
    assert run_seat(engine, name, fake).status == "submitted"
    primary = only_job(engine, name)
    (req,) = requests_of(engine, primary)
    fake.texts[req.custom_id] = reply(
        {
            overflow_id: raw,
            summary_id: summary,
            quote_id: quote,
            both_id: {**quote, "summary_en": LONG_SUMMARY},
            unsolicited_id: summary,
        }
    )
    fake.status = "completed"
    assert poll(engine, fake, guard_for(engine), primary).succeeded == 1
    assert batch_api.pending_document_ids(engine, seat=name) == set(ids)

    repair_fake = FakeOpenAI()
    assert run_seat(engine, name, repair_fake).repairs == (f"{primary}:{req.custom_id}:dispatched",)
    body = repair_fake.lines[0]["body"]
    assert user_text(body).count('"allocation_remaining":') == 1
    repair = repair_job_of(engine, name, primary)
    (repair_req,) = requests_of(engine, repair)
    repair_ids = list(map(str, repair_req.document_ids))
    repaired_summary = {"summary_en": "The company published an update."}
    repaired_quote = {"quotes": [{"index": 0, "evidence_quote": FIXED_QUOTE}]}
    repair_reply = reply(
        {
            overflow_id: overflow,
            summary_id: repaired_summary,
            quote_id: repaired_quote,
            both_id: {**repaired_summary, **repaired_quote},
            unsolicited_id: {**repaired_summary, **overflow},
        }
    )
    item_schema = batch_api._job_meta(job_row(engine, repair))["item_schema"]
    _, errors = parse_and_validate(repair_reply(repair_ids), batch_schema(item_schema, repair_ids))
    assert errors == []
    assert "Omit allocation_entities when meta.allocation_remaining is absent." in json.dumps(body)
    repair_fake.texts[repair_req.custom_id] = repair_reply
    repair_fake.status = "completed"
    assert poll(engine, repair_fake, guard_for(engine), repair).succeeded == 1

    assert_stored(engine, ids[0], "overflow")
    stored = {str(ann.document_id): ann for ann in rows(engine, Annotation)}
    for doc_id in (summary_id, quote_id, both_id, unsolicited_id):
        ann = stored[doc_id]
        assert ann.ok and "allocation_overflow" not in ann.data["validation"]["reask"]
        if doc_id != quote_id:
            assert ann.summary_en == repaired_summary["summary_en"]
        if doc_id in (quote_id, both_id):
            assert ann.data["validation"]["reask"]["fixed"] == [0]
