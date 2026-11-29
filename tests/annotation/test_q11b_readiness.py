"""Teacher readiness regressions, using stored fixtures and fake model replies only."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.annotation import prompts, runner, triage
from mi.annotation.cli import annotate_app
from mi.annotation.rescore import rescore_directory
from mi.annotation.selection import (
    SelectionPolicy,
    in_triage_audit_sample,
    prefilter_reason,
    sample_sql,
)
from mi.annotation.store import ingest_annotation_attempt, store_batch_annotations
from mi.db.models import (
    AnnotationEntity,
    AnnotationTriage,
    Document,
    Event,
    ExtractionRun,
    Job,
    Source,
    Target,
)
from mi.registry import loader
from mi.registry.cli import registry_app
from tests.annotation.test_q11a_store_db import entity, make_doc, output, seat

TEXT = "Банк сообщил о планах Росатома. Rate Hikes. SBER expects revenue to rise next year."


def test_annotation_v3_prompt_and_schema_preserve_v2():
    contract = prompts.ANNOTATION_CONTRACT_V3
    assert contract.version == contract.schema_version == "v3"
    assert contract.template_sha != prompts.ANNOTATION_PROMPT_V2_SHA
    assert (prompts.ANNOTATION_PROMPT_V2_SHA, "v2") in prompts.done_identities(contract)
    schema = contract.json_schema
    definition = schema["$defs"]["AnnotationEntityPayloadV3"]
    assert "unresolved_text" in definition["required"]
    assert "unspecified" in json.dumps(schema)
    for phrase in (
        "SBER",
        "MOEX",
        "RU.CPI.YOY",
        "KR.POLICY_RATE",
        "OKVED2:63",
        "bloc",
        "publication date",
        "view_call",
        "spillovers",
        "central bank",
        "population",
        "duplicate",
        "surprise",
        "200",
        "confidence",
        "metadata",
    ):
        assert phrase in contract.prompt


def test_triage_v3_prompt_keeps_schema_and_ships_gate_config():
    assert triage.TRIAGE_PROMPT_VERSION == "triage-v5"
    assert triage.TRIAGE_SCHEMA_VERSION == "mi.annotation.triage/1"
    for phrase in (
        "dated call",
        "concrete figure",
        "diplomatic",
        "greetings",
        "sports",
        "charity",
        "medical",
    ):
        assert phrase in triage.TRIAGE_PROMPT
    from mi.annotation.panel import recommended_starting_panel_config

    panel = recommended_starting_panel_config()
    assert panel.selection.triage_gate == "triage-gpt-6-luna"
    assert panel.selection.triage_audit_fraction == 0.10
    assert panel.seat("triage-claude-haiku-5-5").is_triage
    assert all(cfg.mode == "off" for cfg in panel.seats.values() if cfg.is_api)


@pytest.mark.db
def test_coverage_and_paid_runner_refuse_empty_or_stale_registry(fresh_engine, monkeypatch):
    from mi.registry import cli

    monkeypatch.setattr(cli, "_engine", lambda: fresh_engine)
    result = CliRunner().invoke(registry_app, ["coverage"])
    assert result.exit_code == 1
    assert "empty" in result.output and "mi registry sync" in result.output
    with Session(fresh_engine) as session, session.begin():
        session.add(Target(id="TEST.STALE", name="Stale", kind="macro"))
    result = CliRunner().invoke(registry_app, ["coverage"])
    assert result.exit_code == 1 and "stale" in result.output
    from mi.annotation.panel import recommended_starting_panel_config

    cfg = recommended_starting_panel_config().seat("tier1-gpt-6.2-sol")
    report = runner._run_seat(fresh_engine, None, cfg, None, frozenset(), manual=True, limit=5)
    assert (report.status, report.reason) == ("blocked", "target_registry_stale")
    loader.load_registry(fresh_engine)
    assert CliRunner().invoke(registry_app, ["coverage"]).exit_code == 0
    monkeypatch.setattr(loader, "registry_version", lambda *_args: "new-revision")
    assert "stale" in CliRunner().invoke(registry_app, ["coverage"]).output


@pytest.mark.db
def test_registry_targets_and_point_in_time_backfill(fresh_engine, monkeypatch):
    import mi.annotation.cli as annotation_cli

    monkeypatch.setattr(annotation_cli, "_optional_engine", lambda: fresh_engine)
    raw = output(
        entity(TEXT, kind="ticker", sector_code=None, canonical_id="YNDX", unresolved_text="SBER")
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, TEXT)
        doc.published_at = datetime(2023, 5, 1, tzinfo=UTC)
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), raw_payload=raw, schema_version="v2"
        )
        annotation_id = ann.id
    loader.load_registry(fresh_engine)
    with Session(fresh_engine) as session:
        assert {
            session.get(Target, code).kind
            for code in ("RU", "US", "UA", "CN", "KZ", "MD", "TJ", "ZA", "SA", "KR", "AU", "GB")
        } == {"country"}
        assert session.get(Target, "EU").kind == "bloc"
        divisions = "01 02 03 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 35 36 37 38 39 41 42 43 45 46 47 49 50 51 52 53 55 56 58 59 60 61 62 63 64 65 66 68 69 70 71 72 73 74 75 77 78 79 80 81 82 84 85 86 87 88 90 91 92 93 94 95 96 97 98 99"
        assert all(
            session.get(Target, f"OKVED2:{code}")
            for code in [*"ABCDEFGHIJKLMNOPQRSTU", *divisions.split()]
        )
    cli = CliRunner()
    assert cli.invoke(annotate_app, ["re-resolve"]).exit_code == 0
    with Session(fresh_engine) as session:
        assert session.scalar(select(AnnotationEntity.target_id)) is None
    for _ in range(2):
        result = cli.invoke(annotate_app, ["re-resolve", "--apply"])
        assert result.exit_code == 0, result.output
    from mi.db.models import Annotation

    with Session(fresh_engine) as session:
        assert session.scalar(select(AnnotationEntity.target_id)) == "EQ.MOEX.YDEX"
        assert session.get(Annotation, annotation_id).data["raw_output"] == raw
        assert (
            len(session.scalars(select(Event).where(Event.kind == "annotation.re_resolved")).all())
            == 1
        )


@pytest.mark.db
def test_v3_resolves_aliases_and_keeps_grounded_unknown_targets(fresh_engine):
    loader.load_registry(fresh_engine)
    body = "SBER and MOEX operate in Russia. Activity at data centers and Rosatom rose."
    raw = output(
        *[
            entity(
                body,
                kind=kind,
                canonical_id=canonical,
                sector_code=code,
                unresolved_text=surface,
                expected_horizon="unspecified",
            )
            for kind, canonical, code, surface in (
                ("ticker", "SBER", None, "SBER"),
                ("ticker", "MOEX", None, "MOEX"),
                ("country", "RU", None, "Russia"),
                ("sector", None, "OKVED2:63.11", "data centers"),
                ("ticker", "UNKNOWN", None, "Rosatom"),
            )
        ]
    )
    with Session(fresh_engine) as session, session.begin():
        ann = ingest_annotation_attempt(
            session,
            doc=make_doc(session, body),
            seat_config=seat(),
            raw_payload=raw,
            schema_version="v3",
        )
        entities = ann.data["annotation"]["entities"]
        assert [e["resolved_target_id"] for e in entities] == [
            "EQ.MOEX.SBER",
            "EQ.MOEX.MOEX",
            "RU",
            "OKVED2:63",
            None,
        ]
        assert entities[3]["sector_code"] == "OKVED2:63.11"
        assert entities[4]["unresolved_text"] == "Rosatom"
        assert ann.data["raw_output"] == raw


@pytest.mark.db
def test_v3_repairs_missing_surface_once_and_preserves_raw(fresh_engine):
    raw = output(
        entity(TEXT, kind="ticker", canonical_id="UNKNOWN", sector_code=None, unresolved_text=None)
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, TEXT)
        asked = runner.reask_documents([doc], {str(doc.id): raw}, schema_version="v3")
        assert len(asked) == 1
        assert asked[0][1].meta["quote_fixes"][0]["needs_surface"] is True
        for reply, kept in (({"unresolved_text": "SBER"}, 1), ({}, 0)):
            records = runner.reask_records(
                asked, {str(doc.id): {"quotes": [{"index": 0, "evidence_quote": None, **reply}]}}
            )
            ann = ingest_annotation_attempt(
                session,
                doc=doc,
                seat_config=seat(),
                raw_payload=raw,
                schema_version="v3",
                reask=records[str(doc.id)],
            )
            assert ann.data["raw_output"] == raw
            assert ann.data["validation"]["entities_kept"] == kept
            assert ann.data["validation"]["dropped_entities"] == 1 - kept


@pytest.mark.db
def test_v3_surface_reanchors_inflection_and_rejects_event_names(fresh_engine):
    raw = output(
        entity(TEXT, kind="ticker", sector_code=None, unresolved_text="Росатом"),
        entity(TEXT, kind="rate", sector_code=None, unresolved_text="Rate Hikes"),
        entity("x" * 201, kind="ticker", sector_code=None, unresolved_text="SBER"),
    )
    with Session(fresh_engine) as session, session.begin():
        stored = ingest_annotation_attempt(
            session,
            doc=make_doc(session, TEXT + "x" * 201),
            seat_config=seat(),
            raw_payload=raw,
            schema_version="v3",
        )
        assert stored.data["annotation"]["entities"][0]["unresolved_text"] == "Росатома"
        validation = stored.data["validation"]
        assert validation["surface_reanchored"][0]["original"] == "Росатом"
        assert [d["reason"] for d in validation["dropped"]] == [
            "invalid_target_name",
            "quote_too_long",
        ]


def test_rescore_counts_historical_store_drops(tmp_path):
    raw = output(entity(TEXT, canonical_id="RU", unresolved_text=None))
    (tmp_path / "attempt.json").write_text(
        json.dumps(
            {
                "doc_id": "a",
                "seat": "terra",
                "clean_text": TEXT * 2,
                "ok": True,
                "raw_output": raw,
                "annotation": output(),
                "data": {
                    "validation": {
                        "entities_in": 1,
                        "entities_kept": 0,
                        "dropped": [{"index": 0, "reason": "unresolved_canonical_id"}],
                        "dropped_entities": 1,
                    }
                },
            }
        )
    )
    stats = rescore_directory(tmp_path).seats["terra"]
    assert (stats.entities_in, stats.entities_kept) == (1, 0)
    assert stats.dropped_by_reason == {"unresolved_canonical_id": 1}


@pytest.mark.db
def test_batch_cost_share_uses_full_call_membership(fresh_engine):
    with Session(fresh_engine) as session, session.begin():
        docs = [make_doc(session) for _ in range(3)]
        ids = [str(doc.id) for doc in docs]
        provenance = {"usd": "0.010000", "call_ids": ["fake-call"]}
        stored = store_batch_annotations(
            session,
            docs=docs,
            seat_config=seat(),
            provenance=provenance,
            items_by_doc_id={key: output() for key in ids[:2]},
            errors_by_doc_id={ids[2]: "fake error"},
            schema_version="v2",
        )
        values = [ann.data["provenance"] for ann in stored]
        assert sum(Decimal(value["usd"]) for value in values) == Decimal(provenance["usd"])
        assert all(value["call_total_usd"] == provenance["usd"] for value in values)
        assert all(value["call_ids"] == ["fake-call"] for value in values)
        recovered = store_batch_annotations(
            session,
            docs=docs[1:2],
            seat_config=seat(),
            provenance=provenance,
            items_by_doc_id={ids[1]: output()},
            call_document_ids=ids,
            schema_version="v2",
        )
        assert recovered[0].data["provenance"]["usd"] == values[1]["usd"]


def _decision(session, doc, name, worth, category="news"):
    run = ExtractionRun(
        task=triage.TRIAGE_TASK,
        provider="fake",
        mode="api",
        model="fake",
        prompt_sha=triage.TRIAGE_TEMPLATE_SHA,
        schema_version=triage.TRIAGE_SCHEMA_VERSION,
        document_id=doc.id,
        document_ids=[doc.id],
        raw_json={},
    )
    session.add(run)
    session.flush()
    row = AnnotationTriage(
        extraction_run_id=run.id,
        document_id=doc.id,
        content_version=doc.content_version,
        stage="llm",
        seat=name,
        seat_revision=name,
        prompt_version=triage.TRIAGE_PROMPT_VERSION,
        template_sha=triage.TRIAGE_TEMPLATE_SHA,
        schema_version=triage.TRIAGE_SCHEMA_VERSION,
        input_signature="a" * 64,
        status="ok",
        worth_annotating=worth,
        doc_class=category,
        reason="Fake decision",
        confidence=0.9,
    )
    session.add(row)
    session.flush()
    return row


@pytest.mark.db
def test_only_gate_admits_and_stub_is_a_negative_for_sampling(fresh_engine):
    with Session(fresh_engine) as session, session.begin():
        good, no, stub, undecided = [make_doc(session) for _ in range(4)]
        gate = "explicit-gate"
        for doc, worth, category in [
            (good, True, "news"),
            (no, False, "news"),
            (stub, True, "stub"),
        ]:
            _decision(session, doc, gate, worth, category)
        for doc in (no, stub, undecided):
            _decision(session, doc, "other", True)
        for fraction, expected in [(0, {good.id}), (1, {good.id, no.id, stub.id})]:
            policy = SelectionPolicy(triage_gate=gate, audit_fraction=fraction)
            admitted = session.scalars(
                select(Document.id).where(
                    triage.triage_gate_condition(sample_sql("audit", fraction), policy)
                )
            ).all()
            assert set(admitted) == expected


@pytest.mark.db
def test_paired_audit_and_enabled_source_priority(fresh_engine):
    with Session(fresh_engine) as session, session.begin():
        priority, regular, special, undecided = [make_doc(session) for _ in range(4)]
        priority.id = UUID("00000000-0000-0000-0000-000000000002")
        session.flush()
        special_source = session.get(Source, special.source_id)
        policy = SelectionPolicy(
            triage_audit_fraction=0, triage_audit_sources=(special_source.slug,)
        )
        priority.available_at = datetime(2020, 1, 1, tzinfo=UTC)
        session.flush()
        options = {
            "policy": policy,
            "attempted": set(),
            "source_condition": True,
            "priority_condition": Document.id == priority.id,
        }
        first = triage.triage_candidates(session, seat_revision="gate", limit=1, **options)
        assert [doc.id for doc in first] == [priority.id]
        for doc in (priority, regular, special):
            _decision(session, doc, policy.triage_gate, True)
        audit = triage.triage_candidates(
            session, seat_revision="audit", limit=5, audit=True, **options
        )
        assert [doc.id for doc in audit] == [special.id]
        fraction = 0.1
        options["policy"] = SelectionPolicy(triage_audit_fraction=fraction)
        audit = triage.triage_candidates(
            session, seat_revision="audit", limit=5, audit=True, **options
        )
        assert priority in audit
        assert {doc.id for doc in audit} == {
            doc.id
            for doc in (priority, regular, special)
            if in_triage_audit_sample(doc.id, doc.content_version, fraction)
        }
        assert undecided not in audit


@pytest.mark.db
def test_title_only_and_teaser_record_and_queue_web_fetch(fresh_engine):
    title = "Substantive-looking newspaper headline " * 3
    for text in (title, f"{title.strip()}\n\nBrief teaser."):
        assert prefilter_reason(text, SelectionPolicy(), title=title) == "title_only"
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, title.strip() + "\n\nBrief teaser.")
        source = session.get(Source, doc.source_id)
        source.url = "https://example.org/"
        source.config = {"extract": {"capture_articles": True}}
        doc.title = title
        doc.url = "https://example.org/article/1"
        doc.doc_type = "news"
        session.flush()
        assert triage.record_prefilter_skips(session, SelectionPolicy()) == 1
        assert triage.record_prefilter_skips(session, SelectionPolicy()) == 0
        decision = session.scalar(select(AnnotationTriage))
        assert decision.reason.startswith("title_only")
        assert decision.doc_class == "stub" and not decision.worth_annotating
        job = session.scalar(select(Job))
        assert job.kind == "collect.web-fulltext"
        assert job.payload["article_url"] == doc.url


def test_trial_cli_parses_exact_ids_and_seats(tmp_path, monkeypatch):
    import uuid

    import mi.annotation.cli as cli

    ids = [uuid.uuid4() for _ in range(3)]
    path = tmp_path / "documents.txt"
    path.write_text("\n".join(map(str, [ids[0], ids[1], ids[0], ids[2]])))
    captured = {}

    class Engine:
        def dispose(self):
            pass

    def fake_run(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(cli, "_optional_engine", lambda: Engine())
    monkeypatch.setattr(runner, "run_panel", fake_run)
    result = CliRunner().invoke(
        annotate_app, ["trial", "--docs", str(path), "--seats", "a,b,c", "--limit", "2"]
    )
    assert result.exit_code == 0, result.output
    assert captured["trial_ids"] == tuple(ids[:2])
    assert captured["trial_seats"] == ("a", "b", "c")


@pytest.mark.db
def test_trial_suggestion_balances_strata_deterministically(fresh_engine):
    from mi.annotation.trial import suggest_trial_set
    from mi.db.models import LicenseClass

    with Session(fresh_engine) as session, session.begin():
        by_class = {}
        for kind in (
            "analysis",
            "forecast_or_house_view",
            "data_release",
            "filing",
            "stub",
            "news",
        ):
            doc = make_doc(session, TEXT * (2 if kind == "news" else 40))
            by_class[kind] = doc.id
            _decision(session, doc, SelectionPolicy().triage_gate, kind != "stub", kind)
        premium = make_doc(session, TEXT * 8)
        source = session.get(Source, premium.source_id)
        source.tier = 1
        source.license_class = LicenseClass.PREMIUM
        by_class["tier1"] = premium.id
        research = make_doc(session, TEXT * 40)
        _decision(session, research, SelectionPolicy().triage_gate, True, "analysis")
        session.flush()

        first = suggest_trial_set(session, seed=19, limit=7)
        assert first == suggest_trial_set(session, seed=19, limit=7)
        assert set(first[1:]) == set(by_class.values()) - {by_class["analysis"]}
        for seed in (0, 19, 45):
            expected = min(
                (by_class["analysis"], research.id),
                key=lambda key: hashlib.md5(
                    f"{key}|{seed}".encode(), usedforsecurity=False
                ).digest(),
            )
            assert suggest_trial_set(session, seed=seed, limit=7)[0] == expected


@pytest.mark.db
def test_q5_exports_gate_audit_and_backfilled_target(fresh_engine):
    from mi.annotation import backfill
    from mi.dataset.build import assemble
    from tests.dataset.test_export_db import seed
    from tests.dataset.test_q11a_r1_export_db import doc_record, gold_of

    ids = seed(fresh_engine)
    with Session(fresh_engine) as session, session.begin():
        doc = session.get(Document, ids[0])
        for name in (SelectionPolicy().triage_gate, "triage-claude-haiku-5-5"):
            _decision(session, doc, name, True)
        quote = doc.clean_text
        raw = output(
            entity(quote, kind="country", sector_code=None, canonical_id="RU", unresolved_text=None)
        )
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), raw_payload=raw, schema_version="v2"
        )
        assert ann.ok
        ann_id = ann.id
        ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), raw_payload=output(), schema_version="v3"
        )
        triage.record_prefilter_skip(
            session, session.get(Document, ids[1]), reason="title_only", policy=SelectionPolicy()
        )
    loader.load_registry(fresh_engine)
    with Session(fresh_engine) as session, session.begin():
        assert backfill.re_resolve(session, apply=True)[1] == 1
    with Session(fresh_engine) as session:
        documents, card = assemble(session, [gold_of(ids[2])], test_fraction=0.5)
        result = doc_record(documents, ids[0])
        assert {row["role"] for row in result["triage"]} == {"gate", "audit"}
        assert card["distillation"]["triage_roles"] == {"gate": 1, "audit": 1, "prefilter": 1}
        assert card["distillation"]["prefilter_reasons"] == {"title_only": 1}
        assert card["distillation"]["annotation_schema_versions"]["v3"] == 1
        stored = next(item for item in result["annotations"] if item["id"] == str(ann_id))
        assert stored["entities"][0]["target_id"] == "RU"
        assert stored["data"]["annotation"]["entities"][0]["resolved_target_id"] == "RU"


@pytest.mark.db
def test_trial_runs_named_modes_on_exact_ids_with_budget_gates(fresh_engine, data_root):
    from mi.annotation.panel import write_panel_config
    from tests.annotation.test_api_seats import api_env, api_seat, gate, make_source
    from tests.annotation.test_q11a_selection_db import NEWS, PanelMock, make_docs

    account = "openai"
    api_env(data_root, account=account)
    loader.load_registry(fresh_engine)
    ids = make_docs(fresh_engine, make_source(fresh_engine), [f"{NEWS} {i}" for i in range(5)])
    config = {
        name: api_seat(account, mode=mode, sources=["different-source"], triage="required")
        for name, mode in (("owner-manual", "manual"), ("owner-ask", "ask"), ("owner-auto", "auto"))
    }
    config["capped"] = api_seat(account, mode="manual", weekly_cap=1, triage="required")
    write_panel_config({"seats": config})
    mock = PanelMock()
    reports = runner.run_panel(
        fresh_engine,
        trial_ids=(ids[3], ids[0]),
        trial_seats=tuple(config),
        limit=2,
        gate=gate(engine=fresh_engine),
        route_options_hook=lambda _cfg: {"transport": mock.transport},
    )
    assert [r.completed for r in reports] == [2, 2, 2, 1]
    assert [mock.ids(body) for body in mock.requests] == [
        [str(ids[3]), str(ids[0])],
        [str(ids[3]), str(ids[0])],
        [str(ids[3]), str(ids[0])],
        [str(ids[3])],
    ]


@pytest.mark.db
@pytest.mark.parametrize("collector", ["web", "rss", "rss_premium"])
def test_title_only_jobs_fetch_the_same_revision_via_existing_collectors(
    fresh_engine, data_root, collector, monkeypatch
):
    from mi.collectors.rss import RssCollector
    from mi.collectors.scheduler import work
    from mi.core.redistribution import is_premium_body
    from mi.core.settings import Settings
    from mi.db.models import LicenseClass
    from tests.collectors.test_web_budget import FixtureClient

    premium = collector == "rss_premium"
    url = "https://www.wsj.com/articles/one" if premium else "https://example.org/article/one"
    title = "Teaser about corporate earnings and market guidance"
    body = (
        "The board approved the budget and published earnings guidance for the next quarter. "
        "Revenue rose by seventeen percent after the new production facility went into operation. "
        "The company also released a dated forecast for orders across its principal markets."
    )
    html = f"<html><head><title>{title}</title></head><body><article><h1>{title}</h1><p>{body}</p></article></body></html>"
    client = FixtureClient({url: (html, "text/html")})
    if premium:
        monkeypatch.setattr(RssCollector, "_premium_gate", lambda *_args: (True, None))
        monkeypatch.setattr(RssCollector, "_premium_fetcher", lambda *_args: client)
    kind = "rss" if premium else collector
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, title + "\n\nShort teaser.")
        doc_id = doc.id
        doc.title, doc.url = title, url
        doc.doc_type = "news"
        source = session.get(Source, doc.source_id)
        source.source_type = kind
        source.license_class = LicenseClass.PREMIUM if premium else LicenseClass.PUBLIC
        if collector == "web":
            source.url = "https://example.org/"
            source.config = {"extract": {"capture_articles": True}}
        else:
            source.url = "https://example.org/feed.xml"
            source.config = {
                "feed_url": source.url,
                **(
                    {"premium_full_text": {"enabled": True}}
                    if premium
                    else {"fetch_full_text": True}
                ),
            }
            doc.meta = {"feed_entry_sha": "a" * 64, "external_id": "1", "feed_link": url}
        session.flush()
        assert triage.record_prefilter_skips(session, SelectionPolicy()) == 1
    report = work(
        fresh_engine,
        settings=Settings(data_root=data_root, allow_any_data_root=True),
        client_factory=lambda _source: client,
        enabled_kinds=[kind],
        max_jobs=1,
    )
    assert [result.status for result in report.results] == ["ok"]
    assert client.seen == [url]
    with Session(fresh_engine) as session:
        doc = session.get(Document, doc_id)
        assert doc.content_version == 2 and body in doc.clean_text
        assert is_premium_body(doc.meta) is premium
        if kind == "rss":
            assert doc.published_at == datetime(2026, 11, 20, tzinfo=UTC)


@pytest.mark.db
@pytest.mark.parametrize(
    ("refetch", "status", "job_state"),
    [("full-body", "ok", "done"), ("same-body", "error", "queued"), ("stale", "ok", "done")],
)
def test_web_article_refetch_preserves_source_coverage(
    fresh_engine, data_root, refetch, status, job_state
):
    from mi.collectors.coverage import VisitOutcome, coverage_rows, record_visit
    from mi.collectors.parse import parse_html
    from mi.collectors.scheduler import WEB_FULL_TEXT_JOB_KIND, queue_article_refetch, work
    from mi.core.settings import Settings
    from mi.db.models import SourceCoverage
    from tests.collectors.test_web_budget import FixtureClient

    url = "https://example.org/article/one"
    html = "<html><body><article><p>Quarterly revenue rose after exports recovered.</p></article></body></html>"
    at = datetime(2026, 11, 20, tzinfo=UTC)
    parsed = parse_html(html.encode(), url=url, now=at)
    client = FixtureClient({url: (html, "text/html")})
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, parsed.text if refetch == "same-body" else "Teaser.")
        doc.url = url
        source = session.get(Source, doc.source_id)
        source.url = "https://example.org/"
        source.config = {"extract": {"capture_articles": True}}
        source_id, doc_id = source.id, doc.id
        queue_article_refetch(session, source, doc)
        if refetch == "stale":
            doc.content_version += 1
    record_visit(
        fresh_engine,
        source_id,
        VisitOutcome("ok", at, at, pages_fetched=9, documents_seen=8, documents_new=6),
    )

    [result] = work(
        fresh_engine,
        settings=Settings(data_root=data_root, allow_any_data_root=True),
        client_factory=lambda _source: client,
        kinds=[WEB_FULL_TEXT_JOB_KIND],
        max_jobs=1,
    ).results

    assert result.status == status
    if refetch == "same-body":
        assert result.error == "queued article still has no full-text body"
    assert client.seen == ([] if refetch == "stale" else [url])
    with Session(fresh_engine) as session:
        assert session.scalar(select(Job)).state == job_state
        assert session.get(Document, doc_id).content_version == (1 if status == "error" else 2)
        coverage = session.get(SourceCoverage, source_id)
        assert coverage.last_attempt_at == coverage.last_success_at == at
        assert coverage.last_status == "ok" and coverage.last_error is None
        assert coverage.consecutive_failures == 0 and coverage.runs == 1
        assert (coverage.last_pages_fetched, coverage.last_documents_seen) == (9, 8)
        assert coverage.last_documents_new == coverage.total_documents_new == 6
    [coverage] = coverage_rows(fresh_engine)
    assert coverage.yield_ratio == 0.75


@pytest.mark.db
def test_skipped_premium_web_article_refetch_stays_queued_without_spending_retry(
    fresh_engine, data_root
):
    from mi.collectors.scheduler import WEB_FULL_TEXT_JOB_KIND, queue_article_refetch, work
    from mi.core.settings import Settings
    from mi.db.models import JobAttempt, LicenseClass, SourceCoverage
    from tests.collectors.test_web_budget import FixtureClient

    client = FixtureClient({})
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, "Teaser.")
        doc.url = "https://www.barrons.com/articles/one"
        doc_id, source_id = doc.id, doc.source_id
        source = session.get(Source, source_id)
        source.url = "https://www.barrons.com/topics/markets"
        source.config = {
            "access_mode": "authenticated_manual",
            "premium_sections": {"enabled": True},
        }
        source.license_class = LicenseClass.PREMIUM
        queue_article_refetch(session, source, doc)
        assert session.scalar(select(Job)).kind == WEB_FULL_TEXT_JOB_KIND

    [result] = work(
        fresh_engine,
        settings=Settings(data_root=data_root, allow_any_data_root=True),
        kinds=[WEB_FULL_TEXT_JOB_KIND],
        client_factory=lambda _source: client,
    ).results

    assert result.status == "skipped" and result.error.startswith("premium_session_missing")
    assert client.seen == []
    with Session(fresh_engine) as session:
        job = session.scalar(select(Job))
        assert job.idempotency_key == f"annotation-refetch:{doc_id}:1"
        assert (job.state, job.attempts) == ("queued", 0)
        assert job.last_error == result.error
        assert job.run_after == job.window_deferred_until > datetime.now(UTC)
        assert session.scalar(select(JobAttempt)).outcome == "deferred"
        assert session.get(SourceCoverage, source_id) is None


@pytest.mark.db
def test_triage_runner_prioritizes_enabled_paid_sources_and_respects_caps(fresh_engine, data_root):
    from mi.annotation.panel import write_panel_config
    from tests.annotation.test_api_seats import api_env, api_seat, gate, make_source
    from tests.annotation.test_q11a_selection_db import NEWS, PanelMock, make_docs

    api_env(data_root, account="openai", models=("gpt-6.2-sol", "gpt-6-luna"))
    preferred = make_source(fresh_engine, tier=1)
    other = make_source(fresh_engine, tier=3)
    preferred_ids = make_docs(fresh_engine, preferred, [f"{NEWS} {i}" for i in range(3)])
    other_ids = make_docs(fresh_engine, other, [f"{NEWS} {i}" for i in range(4)])
    with Session(fresh_engine) as session, session.begin():
        from datetime import timedelta

        for doc_id in preferred_ids:
            doc = session.get(Document, doc_id)
            doc.available_at -= timedelta(days=300)
            doc.backfill = True
    gate_name = "triage-gpt-6-luna"
    cfg = {
        "teacher": api_seat("openai", sources="tier1", mode="manual"),
        "bulk": api_seat("openai", sources="all", mode="manual"),
        gate_name: api_seat(
            "openai",
            model="gpt-6-luna",
            task="triage",
            weekly_cap=4,
            batch_size=2,
            mode="manual",
        ),
    }
    write_panel_config({"seats": cfg})
    mock = PanelMock()
    (report,) = runner.run_panel(
        fresh_engine,
        seat=gate_name,
        gate=gate(engine=fresh_engine),
        route_options_hook=lambda _cfg: {"transport": mock.transport},
    )
    expected = [str(doc_id) for doc_id in [*preferred_ids, other_ids[0]]]
    assert report.completed == 4
    assert [mock.ids(body) for body in mock.requests] == [expected[:2], expected[2:]]


@pytest.mark.db
@pytest.mark.parametrize(
    ("separator", "doc_type", "source_type", "meta", "url", "expected_reason"),
    [
        pytest.param(" ", None, "web", {}, None, None, id="inline-prefix"),
        pytest.param("\n", "post", "web", {}, None, None, id="post"),
        pytest.param("\n", None, "telegram", {}, None, None, id="telegram-source"),
        pytest.param(
            "\n",
            None,
            "web",
            {"legacy": {"source_id": "tg_sample"}},
            None,
            None,
            id="legacy-telegram",
        ),
        pytest.param("\n", None, "web", {"collector": "telegram"}, None, None, id="collector"),
        pytest.param("\n", None, "web", {"format": "telegram"}, None, None, id="importer"),
        pytest.param("\n", None, "web", {}, "HTTPS://T.ME/sample/42", None, id="https-url"),
        pytest.param("\n", None, "web", {}, "http://t.me/sample/42", None, id="http-url"),
        pytest.param("\n", "pdf", "web", {}, None, None, id="pdf"),
        pytest.param(
            "\n",
            "post",
            "web",
            {"format": "sponsr"},
            None,
            "title_only",
            id="sponsr",
        ),
        pytest.param(
            "\n",
            None,
            "web",
            {"legacy": {"source_id": "tgbank"}},
            None,
            "title_only",
            id="legacy-non-telegram",
        ),
    ],
)
def test_synthesized_title_with_178_char_body_keeps_information(
    fresh_engine, separator, doc_type, source_type, meta, url, expected_reason
):
    from sqlalchemy import not_

    body = "Headline transcribed from a Telegram channel here." + separator + "a" * 127
    assert len(body) == 178
    title = body[:50]
    policy = SelectionPolicy(min_chars=150)
    is_post = separator == "\n"
    assert prefilter_reason(body, policy, title=title, title_synthesized=is_post) is None
    assert prefilter_reason(title, policy, title=title, title_synthesized=True) == "title_only"
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, body)
        doc.title = title
        doc.doc_type, doc.meta, doc.url = doc_type, meta, url
        session.get(Source, doc.source_id).source_type = source_type
        session.flush()
        excluded = session.scalar(select(Document.id).where(not_(triage.has_information(policy))))
        assert excluded == (doc.id if expected_reason else None)
        assert triage.record_prefilter_skips(session, policy) == int(expected_reason is not None)
        assert session.scalar(select(AnnotationTriage.reason)) == expected_reason


@pytest.mark.parametrize(
    ("provenance", "skipped"),
    [
        ({"source_type": "telegram"}, 0),
        ({"meta": {"legacy": {"source_id": "tg_sample"}}}, 0),
        ({"doc_type": "pdf"}, 0),
        ({"doc_type": "post", "meta": {"format": "sponsr"}}, 1),
    ],
)
def test_rescore_uses_title_provenance(tmp_path, provenance, skipped):
    title = "Headline transcribed from a Telegram channel here."
    (tmp_path / "attempt.json").write_text(
        json.dumps(
            {
                "seat": "terra",
                "title": title,
                "clean_text": f"{title}\n{'a' * 127}",
                "ok": False,
                **provenance,
            }
        )
    )
    report = rescore_directory(tmp_path, policy=SelectionPolicy(min_chars=150))
    assert report.seats["terra"].prefilter_skipped == skipped


@pytest.mark.db
@pytest.mark.parametrize(
    "transition",
    ["revision", "attempts", "missing", "expired", "stale", "recovered", "grace_override"],
)
def test_premium_summary_is_awaiting_full_text_until_transition(
    fresh_engine, data_root, monkeypatch, transition
):
    from mi.collectors import premium
    from tests.collectors.test_rss_premium import _session

    monkeypatch.setenv("MI_PREMIUM_BODIES", "allow")
    from mi.core.settings import get_settings

    if transition == "grace_override":
        monkeypatch.setenv("MI_PREMIUM_SUMMARY_GRACE_DAYS", "1")
    get_settings.cache_clear()
    try:

        def advance_time(days):
            when = datetime.now(UTC) + timedelta(days=days)
            monkeypatch.setattr(premium, "utc_now", lambda: when)

        with Session(fresh_engine) as session, session.begin():
            _assert_summary_transition(session, data_root, transition, _session, advance_time)
    finally:
        get_settings.cache_clear()


def _assert_summary_transition(session, data_root, transition, save_session, advance_time):
    import os

    from mi.annotation.trial import suggest_trial_set
    from mi.collectors.sessions import SESSION_MAX_AGE_DAYS
    from mi.collectors.sessions import save_session as store_session
    from mi.core.redistribution import premium_body_meta
    from mi.db.models import LicenseClass

    now = datetime.now(UTC)
    policy = SelectionPolicy()
    body = ("Markets rallied after investors revised their forecasts. " * 3).strip()
    doc = make_doc(session, body)
    source = session.get(Source, doc.source_id)
    source.source_type = "rss"
    source.url = "https://www.wsj.com/feed.xml"
    source.license_class = LicenseClass.PREMIUM
    source.config = {"premium_full_text": {"enabled": True}}
    doc.first_seen_at = now - timedelta(days=7)
    doc.published_at = doc.first_seen_at
    doc.title = "Wednesday markets"
    doc.doc_type = "filing"  # makes it eligible for the trial set when released
    doc.url = "https://www.wsj.com/articles/sample"
    doc.meta = {"collector": "rss", "feed_entry_sha": "sha", "external_id": "item"}
    paid = seat()
    if transition == "stale":
        path = store_session(data_root, "wsj", {"cookies": [], "origins": []})
        mtime = (now - timedelta(days=SESSION_MAX_AGE_DAYS + 1)).timestamp()
        os.utime(path, (mtime, mtime))
    elif transition not in {"missing", "recovered", "grace_override"}:
        save_session(data_root, days=-1 if transition == "expired" else 10)
    session.flush()

    def candidates():
        return triage.triage_candidates(
            session,
            seat_revision="fake",
            policy=policy,
            limit=10,
            attempted=set(),
            source_condition=True,
        )

    def annotation_candidates():
        return runner._missing_documents(
            session, paid, frozenset(), 10, set(), paid=True, policy=policy
        )

    assert triage.record_prefilter_skips(session, policy) == 1
    assert triage.record_prefilter_skips(session, policy) == 0
    row = session.scalar(select(AnnotationTriage))
    assert (row.reason, row.content_version, row.worth_annotating) == (
        "awaiting_full_text",
        1,
        False,
    )
    assert candidates() == annotation_candidates() == []
    assert suggest_trial_set(session, seed=11, limit=10) == []
    if transition == "revision":
        doc.content_version = 2
        doc.clean_text += " The full article contains the investment rationale." * 4
        doc.meta = {**doc.meta, **premium_body_meta()}
    elif transition == "attempts":
        doc.meta = {**doc.meta, "premium_full_text_attempts": 3}
    elif transition in {"missing", "grace_override"}:
        advance_time(4 if transition == "missing" else 2)
    elif transition == "expired":
        save_session(data_root, days=-4)
    elif transition == "stale":
        advance_time(1)
        assert candidates() == annotation_candidates() == []
        advance_time(3)
    else:
        advance_time(4)
        assert [candidate.id for candidate in candidates()] == [doc.id]
        save_session(data_root)
        assert candidates() == annotation_candidates() == []
        triage.record_prefilter_skips(session, policy)
        (data_root / "secrets" / "premium_wsj_state.json").unlink()
        assert candidates() == annotation_candidates() == []
        return
    assert [row.id for row in candidates()] == [doc.id]
    assert [row.id for row in annotation_candidates()] == [doc.id]
    assert suggest_trial_set(session, seed=11, limit=10) == [doc.id]


@pytest.mark.db
def test_premium_summary_hold_uses_article_link_eligibility(fresh_engine, data_root, monkeypatch):
    from mi.collectors import premium
    from mi.db.models import LicenseClass
    from tests.collectors.test_rss_premium import _session

    _session(data_root)
    checked_hosts = []
    load_session = premium.load_session

    def track_session(*args, **kwargs):
        checked_hosts.append(args[1])
        return load_session(*args, **kwargs)

    monkeypatch.setattr(premium, "load_session", track_session)
    with Session(fresh_engine) as session, session.begin():
        eligible = make_doc(session, TEXT * 3)
        source = session.get(Source, eligible.source_id)
        source.source_type = "rss"
        source.url = "https://www.wsj.com/feed.xml"
        source.license_class = LicenseClass.PREMIUM
        source.config = {
            "premium_full_text": {"enabled": True},
            "extract": {
                "link_allow": [r"https://www\.wsj\.com/articles/.*"],
                "link_deny": [r"https://www\.wsj\.com/articles/denied"],
            },
        }
        eligible.url = "https://www.wsj.com/articles/allowed"
        eligible.meta = {"collector": "rss"}
        ineligible = []
        for link in (
            "https://www.wsj.com/articles/research.pdf?download=1",
            "https://www.wsj.com/articles/denied",
            "https://www.wsj.com/other/denied-by-allowlist",
            "https://www.ft.com/content/denied-by-allowlist",
        ):
            doc = make_doc(session, TEXT * 3)
            doc.source_id = source.id
            doc.url = eligible.url
            doc.meta = {"collector": "rss", "premium_feed_item": {"link": link}}
            ineligible.append(doc.id)
        session.flush()
        held = session.scalars(
            select(Document.id).where(premium.awaiting_premium_full_text(session))
        ).all()
        assert held == [eligible.id]
        assert checked_hosts == ["https://www.wsj.com"]
        scoped = premium.awaiting_premium_full_text(session, document_ids=ineligible)
        assert session.scalars(select(Document.id).where(scoped)).all() == []
        assert checked_hosts == ["https://www.wsj.com"]
        assert triage.record_prefilter_skips(session, SelectionPolicy()) == 1
        assert session.scalar(select(AnnotationTriage.document_id)) == eligible.id
