"""Fake-only regression checks for Q11j annotation follow-ups."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from mi.annotation import cli, prompts, runner, store
from mi.annotation.validation import canonical_measure
from mi.db.models import Document
from tests.annotation.test_q11a_store_db import entity, output, seat


@pytest.mark.parametrize(
    ("measure", "quote", "rejected"),
    [
        ("bond yield", "Bond yield rose.", True),
        ("облигации issue", "Облигации issued.", True),
        ("coupon", "Coupon rose.", True),
        ("Eurobond placement", "Eurobond placement.", True),
        ("net debt", "Net debt rose.", False),
        ("debt/EBITDA", "Debt/EBITDA rose.", False),
        ("SPO/share placement", "Share placement.", False),
        ("размещение акций", "Размещение акций.", False),
        ("выпуск продукции", "Выпуск продукции.", False),
    ],
)
def test_equity_guard_only_rejects_debt_instruments(monkeypatch, measure, quote, rejected):
    target = SimpleNamespace(id="EQ.TEST", kind="stock")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="ticker",
        canonical_id="EQ.TEST",
        unresolved_text="Company",
        measure=measure,
        evidence_quote=quote,
        sector_code=None,
    )
    result, _ = store._resolve_entity_with_lookup(None, row, as_of=None, cache={})
    assert (result is None) == rejected


def test_batch_combines_summary_and_quote_repairs():
    doc = Document(id=uuid4(), clean_text="Company shares rose.", title="Report")
    raw = output(
        entity("invented quote", kind="ticker", unresolved_text="Company", sector_code=None),
        summary_en="Shares rose. The firm grew. A third sentence.",
    )
    asked = runner.reask_documents([doc], {str(doc.id): raw}, schema_version="v3")
    assert len(asked) == 1
    assert "summary" in asked[0][1].meta
    assert asked[0][1].meta["quote_fixes"][0]["index"] == 0
    records = runner.reask_records(
        asked,
        {
            str(doc.id): {
                "summary_en": "Shares rose.",
                "quotes": [{"index": 0, "evidence_quote": "Company shares rose."}],
            }
        },
    )
    assert records[str(doc.id)]["summary_repair"]["summary_en"] == "Shares rose."
    assert records[str(doc.id)]["quotes"]["0"] == "Company shares rose."


@pytest.mark.parametrize(
    ("left", "right"), [("revenue", "выручка"), ("dividend", "дивиденд"), ("CPI", "инфляция")]
)
def test_measure_synonyms(left, right):
    assert canonical_measure(left) == canonical_measure(right)
    assert canonical_measure("EBITDA") == "ebitda"
    assert canonical_measure("revenue") != canonical_measure("net income")


def test_v51_registry_list_has_no_duplicates_and_preserves_v5():
    assert prompts.CURRENT_ANNOTATION_CONTRACT.version == "v5.2"
    assert any(c.version == "v5" for c in prompts.ANNOTATION_CONTRACTS)
    ids = []
    for line in prompts._registry_prompt_ids().splitlines():
        ids.extend(line.split(": ", 1)[1].split(", "))
    assert len(ids) == len(set(ids))


def test_direct_ingestion_drops_ungrounded_truncated_summary(monkeypatch):
    from mi.llm.types import Document as LLMDocument

    doc = LLMDocument(id=str(uuid4()), text="Company shares rose.", meta={})
    raw = output(
        entity(
            "Company shares rose.",
            kind="ticker",
            unresolved_text="Company",
            sector_code=None,
            signal_type="actual",
            measure="price",
            direction=1,
        ),
        summary_en="In 2025 shares rose. The company grew. More news.",
    )
    monkeypatch.setattr(store, "store_annotation", lambda session, **kw: kw)
    monkeypatch.setattr(store, "record_failed_annotation", lambda session, **kw: {"failed": kw})
    result = store.ingest_annotation_attempt(
        None, doc=doc, seat_config=seat(), raw_payload=raw, schema_version="v4"
    )
    assert "failed" not in result
    assert result["payload"].summary_en == "Summary unavailable."
    assert len(result["payload"].entities) == 1
    assert result["payload"].entities[0].signal_type == "actual"
    assert any(n["reason"] == "summary_dropped_ungrounded" for n in result["validation"].notes)


def test_triage_export_renders_sandbox_error(monkeypatch, tmp_path):
    from mi.annotation import trial
    from mi.llm.sandbox import SandboxError

    engine = SimpleNamespace(dispose=lambda: None)
    monkeypatch.setattr(cli, "_optional_engine", lambda: engine)

    def fail(*args):
        raise SandboxError("unsafe export")

    monkeypatch.setattr(trial, "export_triage_trial", fail)
    result = CliRunner().invoke(
        cli.annotate_app, ["trial-export", "--run-id", "abc", "--output", str(tmp_path)]
    )
    assert result.exit_code == 2
    assert "error: unsafe export" in result.output
    assert result.exception is not None and isinstance(result.exception, SystemExit)


def test_summary_reask_preserves_provider_error(monkeypatch):
    doc = Document(id=uuid4(), clean_text="Company shares rose.", title="Report")
    raw = output(summary_en="One. Two. Three.")
    monkeypatch.setattr(
        runner,
        "complete_batched",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("provider unavailable")),
    )
    records = runner.reask_long_summaries(None, [doc], {str(doc.id): raw})
    assert "provider unavailable" in records[str(doc.id)]["summary_repair"]["error"]


def test_recovery_keeps_failed_summary_error_without_repurchase(monkeypatch):
    from mi.annotation import sync_recovery

    doc = Document(id=uuid4(), clean_text="Company shares rose.", title="Report")
    raw = output(summary_en="One. Two. Three.")
    monkeypatch.setattr(
        sync_recovery,
        "_linked_reask_calls",
        lambda *a, **k: (
            [(SimpleNamespace(status="ERROR", error="provider unavailable"), {})],
            False,
        ),
    )

    def repurchase(*args):
        pytest.fail("recovery repurchased a failed repair")

    records, held = sync_recovery._recover_reask(
        None,
        None,
        {},
        [doc],
        {str(doc.id): raw},
        held=set(),
        reask_now=repurchase,
        schema_version="v3",
        summary=True,
    )
    assert not held
    assert records[str(doc.id)]["summary_repair"]["error"] == "provider unavailable"


def test_reresolve_clears_inverted_fx_pair(monkeypatch):
    from mi.annotation import backfill

    row = SimpleNamespace(
        id=uuid4(),
        annotation_id=uuid4(),
        document_id=uuid4(),
        kind="fx",
        canonical_id="FX.USDRUB",
        unresolved_text="USD/RUB",
        evidence_quote="USD/RUB rose",
        target_id="FX.USDRUB",
        direction=1,
    )
    session = SimpleNamespace(
        execute=lambda statement: [(row, {}, None, None, 1, 1, None, "USD/RUB rose")]
    )
    monkeypatch.setattr(backfill, "registry_health", lambda s: ("current", 1))
    monkeypatch.setattr(
        backfill, "resolve_annotation_entity_target", lambda *a, **k: ("FX.RUBUSD", None)
    )
    monkeypatch.setattr(backfill, "record_event", lambda *a, **k: None)
    backfill.re_resolve(session, apply=True, include_resolved=True)
    assert row.target_id is None
    assert row.direction == 1


def test_batch_storage_drops_ungrounded_truncated_summary(monkeypatch):
    from mi.llm.types import Document as LLMDocument

    doc = LLMDocument(id=str(uuid4()), text="Company shares rose.", meta={})
    raw = output(
        entity(
            "Company shares rose.",
            kind="ticker",
            unresolved_text="Company",
            sector_code=None,
            signal_type="actual",
            measure="price",
            direction=1,
        ),
        summary_en="In 2025 shares rose. The company grew. More news.",
    )
    monkeypatch.setattr(store, "build_annotation_identity", lambda *a, **k: None)
    monkeypatch.setattr(store, "_record_annotation_run", lambda *a, **k: None)
    monkeypatch.setattr(store, "store_annotation", lambda session, **kw: kw)
    monkeypatch.setattr(store, "record_failed_annotation", lambda session, **kw: {"failed": kw})
    (result,) = store.store_batch_annotations(
        None,
        docs=[doc],
        seat_config=seat(),
        items_by_doc_id={str(doc.id): raw},
        schema_version="v4",
    )
    assert "failed" not in result
    assert result["payload"].summary_en == "Summary unavailable."
    assert len(result["payload"].entities) == 1
    assert result["payload"].entities[0].signal_type == "actual"
    assert any(n["reason"] == "summary_dropped_ungrounded" for n in result["validation"].notes)


def test_sync_truncated_ungrounded_summary_keeps_entities(monkeypatch):
    from mi.llm.types import Document as LLMDocument

    doc = LLMDocument(id=str(uuid4()), text="Company shares rose.", meta={})
    raw = output(
        entity(
            "Company shares rose.",
            kind="ticker",
            unresolved_text="Company",
            sector_code=None,
            signal_type="actual",
            measure="price",
            direction=1,
        ),
        summary_en="In 2025 shares rose. The company grew. More news.",
    )
    monkeypatch.setattr(store, "store_annotation", lambda session, **kw: kw)
    monkeypatch.setattr(store, "record_failed_annotation", lambda session, **kw: {"failed": kw})
    reask = {
        "summary_repair": {
            "summary_en": "In 2025 shares rose. The company grew.",
            "truncated": True,
            "error": "provider failed",
        }
    }
    result = store.ingest_annotation_attempt(
        None, doc=doc, seat_config=seat(), raw_payload=raw, schema_version="v4", reask=reask
    )
    assert "failed" not in result
    assert result["payload"].summary_en == "Summary unavailable."
    assert len(result["payload"].entities) == 1
    assert result["payload"].entities[0].signal_type == "actual"
    assert result["reask"]["summary_repair"]["error"] == "provider failed"


def test_batch_repair_replay_stores_once_without_repurchase(monkeypatch):
    from mi.llm import batch_api

    doc = Document(id=uuid4(), clean_text="Company shares rose.", title="Report")
    raw = output(
        entity("invented quote", kind="ticker", unresolved_text="Company", sector_code=None),
        summary_en="Shares rose. Firm grew. More news.",
    )
    intent = {
        "status": batch_api.REPAIR_PENDING,
        "documents": [str(doc.id)],
        "items": {str(doc.id): raw},
        "repair_job_id": "paid",
    }
    meta = {"repairs": {"request": intent}, "schema_version": "v3", "storage_seat": {}}
    primary = SimpleNamespace(schema_version="v3", model="fake", prompt_sha="fake")
    session = SimpleNamespace(scalars=lambda *a: [doc])
    monkeypatch.setattr(batch_api, "_job_meta", lambda job: meta)
    monkeypatch.setattr(batch_api, "_set_meta", lambda job, **changes: meta.update(changes))
    monkeypatch.setattr(batch_api, "_drift", lambda *a: None)
    monkeypatch.setattr(batch_api, "_storage_seat", lambda *a: seat())
    stored = []
    monkeypatch.setattr(store, "store_batch_annotations", lambda *a, **kw: stored.append(kw))
    reply = {
        str(doc.id): {
            "summary_en": "Shares rose.",
            "quotes": [{"index": 0, "evidence_quote": "Company shares rose."}],
        }
    }
    assert batch_api._finish_repair(
        session, primary, "request", replies=reply, repair_job_id="paid"
    )
    assert not batch_api._finish_repair(
        session, primary, "request", replies=reply, repair_job_id="paid"
    )
    assert len(stored) == 1
    record = stored[0]["reask_by_doc_id"][str(doc.id)]
    assert record["quotes"]["0"] == "Company shares rose."
    assert record["summary_repair"]["summary_en"] == "Shares rose."


def test_sync_quote_repair_survives_ungrounded_summary_fallback():
    doc = Document(id=uuid4(), clean_text="Company shares rose.", title="Report")
    raw = output(
        entity("invented quote", kind="ticker", unresolved_text="Company", sector_code=None),
        summary_en="In 2025 shares rose. The company grew. More news.",
    )
    items = {str(doc.id): raw}
    summary_asked = runner.summary_reask_documents([doc], items)
    records = runner.summary_reask_records(summary_asked, {})
    assert records[str(doc.id)]["summary_repair"]["truncated"] is True
    prepared = store._with_reasked_quotes(raw, records[str(doc.id)], mask_truncated=True)
    asked = runner.reask_documents(
        [doc], {str(doc.id): prepared}, schema_version="v3", include_summaries=False
    )
    assert asked[0][1].meta["quote_fixes"][0]["index"] == 0


def test_short_ungrounded_summary_never_buys_quote_repair(monkeypatch):
    from mi.annotation import sync_recovery

    doc = Document(id=uuid4(), clean_text="Company shares rose.", title="Report")
    raw = output(
        entity("invented quote", kind="ticker", unresolved_text="Company", sector_code=None),
        summary_en="In 2025 shares rose.",
    )
    items = {str(doc.id): raw}
    assert runner.reask_documents([doc], items, schema_version="v3") == []
    monkeypatch.setattr(
        runner, "complete_batched", lambda *a, **kw: pytest.fail("unexpected paid repair")
    )
    assert runner.reask_failing_quotes(None, [doc], items, schema_version="v3") == {}
    records, held = sync_recovery._recover_reask(
        None,
        None,
        {},
        [doc],
        items,
        held=set(),
        reask_now=lambda *a: pytest.fail("unexpected recovery purchase"),
        schema_version="v3",
    )
    assert records == {}
    assert held is False
