"""Trial 3 regression cases, reconstructed with synthetic evidence and fake replies."""

from __future__ import annotations

import json

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.annotation import prompts, runner, triage
from mi.annotation.cli import annotate_app
from mi.annotation.selection import SelectionPolicy, prefilter_reason
from mi.annotation.store import ingest_annotation_attempt, list_annotation_entities
from mi.annotation.validation import MAX_ENTITIES, validate_annotation_v2
from mi.db.models import Annotation, AnnotationEntity, AnnotationTriage, Event, Target
from mi.registry.loader import load_registry
from tests.annotation.test_q11a_store_db import entity, make_doc, output, seat

BODY = (
    "Boeing gained. UK: Overweight. ECB discussed liquidity. "
    "The policy rate was held in June. A year-end policy rate cut is expected. "
    "The yen is neutral in positioning. The yen could depreciate."
)


def signal(quote, surface, *, kind="rate", **extra):
    return entity(quote, kind=kind, unresolved_text=surface, sector_code=None, **extra)


@pytest.mark.db
@pytest.mark.parametrize(
    ("kind", "target", "surface", "quote", "rejected"),
    [
        ("ticker", "BA", "Boeing", "Boeing gained.", "BA"),
        ("rate", None, "UK", "UK: Overweight.", "GB"),
        ("bloc", "EU", "ECB", "ECB discussed liquidity.", "EU"),
        ("fx", "FX.USDJPY", "yen", "The yen is neutral in positioning.", "FX.USDJPY"),
        ("fx", "FX.USDCHF", "CHF", "CHF weakened.", "FX.USDCHF"),
        ("fx", "FX.USDRUB", "ослабление рубля", "Началось ослабление рубля.", "FX.USDRUB"),
        ("macro", None, "SBER", "SBER traded.", "EQ.MOEX.SBER"),
        ("rate", "RUOFZ10Y", "OFZ yield", "10-year OFZ yield rose.", None),
    ],
)
def test_trial_targets_require_compatible_kind(
    fresh_engine, kind, target, surface, quote, rejected
):
    load_registry(fresh_engine)
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, f"{BODY} {quote}")
        ann = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v3",
            raw_payload=output(signal(quote, surface, kind=kind, canonical_id=target)),
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        if rejected:
            assert row.target_id is None
            assert any(note["target_id"] == rejected for note in ann.data["validation"]["notes"])
        else:
            assert row.target_id == "RU.GOVT_YIELD.10Y"


@pytest.mark.db
def test_fx_resolves_explicit_pairs_and_single_currency_targets(fresh_engine):
    load_registry(fresh_engine)
    candidates = [
        ("USD/CHF", "FX.USDCHF", "FX.USDCHF"),
        ("USD vs CHF", "FX.USDCHF", "FX.USDCHF"),
        ("доллар к рублю", None, "FX.USDRUB"),
        ("yen", None, "JPY"),
    ]
    raw = output(
        *(
            signal(f"{name} rose.", name, kind="fx", canonical_id=target)
            for name, target, _ in candidates
        )
    )
    with Session(fresh_engine) as session, session.begin():
        assert session.get(Target, "CHF") is None
        doc = make_doc(session, " ".join(row["evidence_quote"] for row in raw["entities"]))
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), schema_version="v3", raw_payload=raw
        )
        assert [
            row.target_id for row in list_annotation_entities(session, annotation_id=ann.id)
        ] == [expected for _, _, expected in candidates]


@pytest.mark.db
def test_re_resolve_checks_old_non_null_targets_without_changing_raw(fresh_engine, monkeypatch):
    from mi.annotation import cli

    load_registry(fresh_engine)
    monkeypatch.setattr(cli, "_optional_engine", lambda: fresh_engine)
    raw = output(signal("Boeing gained.", "Boeing", kind="ticker", canonical_id="BA"))
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, BODY)
        ann = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v3",
            raw_payload=raw,
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        row.target_id = "BA"
        ann_id, row_id = ann.id, row.id
    for iteration, (flags, expected) in enumerate(
        (([], "BA"), (["--apply"], None), (["--apply"], None))
    ):
        result = CliRunner().invoke(annotate_app, ["re-resolve", "--include-resolved", *flags])
        assert result.exit_code == 0, result.output
        if iteration == 1:
            assert "BA ->" in result.output
            assert "reason" in result.output
        if iteration == 2:
            assert "null -> null" in result.output
            assert "unchanged" in result.output
        with Session(fresh_engine) as session:
            assert session.get(AnnotationEntity, row_id).target_id == expected
            assert session.get(Annotation, ann_id).data["raw_output"] == raw
    with Session(fresh_engine) as session:
        (event,) = session.scalars(select(Event).where(Event.kind == "annotation.re_resolved"))
        assert event.payload["previous_target_id"] == "BA"
        assert event.payload["target_id"] is None


@pytest.mark.db
def test_trial_registry_monthly_cpi_ofz_and_single_currencies(fresh_engine):
    load_registry(fresh_engine)
    with Session(fresh_engine) as session:
        for target_id, kind in {
            "RU.CPI.MOM": "macro",
            "RU.GOVT_YIELD.3M": "yield",
            "RU.GOVT_YIELD.1Y": "yield",
            "RU.GOVT_YIELD.3Y": "yield",
            "RU.GOVT_YIELD.15Y": "yield",
            "RU.GOVT_YIELD.2Y": "yield",
            "RU.GOVT_YIELD.5Y": "yield",
            "JPY": "currency",
            "RUB": "currency",
            "USD": "currency",
            "EUR": "currency",
            "GBP": "currency",
            "CNY": "currency",
            "AUD": "currency",
        }.items():
            assert session.get(Target, target_id).kind == kind
        assert session.get(Target, "FX.USDJPY").kind == "fx"


def test_v4_contract_signal_types_and_legacy_identities():
    contract = prompts.CURRENT_ANNOTATION_CONTRACT
    assert contract.schema_version == "v4"
    assert contract.template_sha != prompts.ANNOTATION_PROMPT_V3_SHA
    assert {v for _, v in prompts.done_identities(contract)} >= {"v2", "v3", "v4"}
    definition = contract.json_schema["$defs"]["AnnotationEntityPayloadV4"]
    assert "signal_type" in definition["required"]
    assert "text" not in definition["properties"]
    for phrase in ("12 months", "0.4", "0.8", "bond price", "bond yield", "guidance"):
        assert phrase in contract.prompt


@pytest.mark.db
def test_v4_dedup_uses_resolved_target_signal_measure_and_horizon(fresh_engine):
    load_registry(fresh_engine)
    rows = [
        signal(
            "The policy rate was held in June.",
            "policy rate",
            canonical_id="RU.POLICY_RATE",
            signal_type="forecast",
            measure="policy rate",
            expected_horizon="weeks",
            direction=0,
        ),
        signal(
            "A year-end policy rate cut is expected.",
            "policy rate",
            canonical_id="RU.POLICY_RATE",
            signal_type="forecast",
            measure="policy rate",
            expected_horizon="months",
        ),
        signal(
            "The policy rate was held in June.",
            "policy rate",
            canonical_id="RU.POLICY_RATE",
            signal_type="actual",
            measure="policy rate",
            expected_horizon="weeks",
            direction=0,
        ),
        signal(
            "The policy rate was held in June.",
            "policy rate",
            canonical_id="RU.POLICY_RATE",
            signal_type="guidance",
            measure="policy rate",
            expected_horizon="weeks",
            direction=0,
        ),
        signal(
            "The yen is neutral in positioning.",
            "yen",
            kind="fx",
            canonical_id="JPY",
            signal_type="positioning",
            measure="allocation",
            direction=0,
        ),
        signal(
            "The yen could depreciate.",
            "yen",
            kind="fx",
            signal_type="forecast",
            measure="currency value",
        ),
        signal(
            "The yen could depreciate.",
            "yen",
            kind="fx",
            signal_type="forecast",
            measure="implied volatility",
        ),
    ]
    duplicate = {**rows[5], "canonical_id": "JPY", "measure": "Currency Value"}
    raw = output(*rows, duplicate)
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, BODY)
        contract = prompts.CURRENT_ANNOTATION_CONTRACT
        ann = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v4",
            prompt=contract.prompt,
            raw_payload=raw,
        )
        assert ann.template_sha == contract.template_sha
        assert ann.data["raw_output"] == raw
        stored = ann.data["annotation"]["entities"]
        assert [e["signal_type"] for e in stored] == [e["signal_type"] for e in rows]
        assert [
            e["target_id"]
            for e in ann.data["validation"]["dropped"]
            if e["reason"] == "duplicate_signal"
        ] == ["JPY"]
        assert len(list_annotation_entities(session, annotation_id=ann.id)) == len(rows)


def capped_signals():
    first = signal("The yen could depreciate.", "yen", kind="fx", signal_type="forecast")
    return [
        first,
        *(dict(first, measure=f"measure {i}") for i in range(1, MAX_ENTITIES)),
    ]


def test_v4_validation_deduplicates_and_caps_distinct_signals():
    rows = capped_signals()
    duplicate = dict(rows[0], evidence_quote="The yen is neutral in positioning.")
    excess = dict(rows[0], measure="excess")
    outcome = validate_annotation_v2(output(duplicate, *rows, excess), BODY, schema_version="v4")
    assert outcome.kept_indexes == [0, *range(2, MAX_ENTITIES + 1)]
    assert [(drop["index"], drop["reason"]) for drop in outcome.dropped] == [
        (1, "duplicate_signal"),
        (MAX_ENTITIES + 1, "over_entity_cap"),
    ]


@pytest.mark.db
@pytest.mark.parametrize("has_slot", [False, True])
def test_v4_repair_uses_resolved_dedup_and_remaining_capacity(fresh_engine, has_slot):
    load_registry(fresh_engine)
    rows = capped_signals()
    alias_duplicate = dict(rows[0], canonical_id="JPY")
    last = rows.pop() if has_slot else dict(rows[-1], measure="excess")
    broken = dict(last, evidence_quote="invented quote")
    raw = output(alias_duplicate, *rows, broken)
    broken_index = len(raw["entities"]) - 1
    if not has_slot:
        raw["entities"].append(dict(last, unresolved_text="invented target"))
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, BODY)
        asked = runner.reask_documents([doc], {str(doc.id): raw}, schema_version="v4")
        if has_slot:
            assert [fix["index"] for fix in asked[0][1].meta["quote_fixes"]] == [broken_index]
        else:
            assert asked == []
        ann = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v4",
            raw_payload=raw,
            reask={"status": "ok", "quotes": {str(broken_index): last["evidence_quote"]}}
            if has_slot
            else None,
        )
        assert ann.data["validation"]["entities_kept"] == MAX_ENTITIES
        expected_drops = [(1, "duplicate_signal")]
        if has_slot:
            assert ann.data["validation"]["reask"]["fixed"] == [broken_index]
        else:
            expected_drops += [
                (broken_index, "over_entity_cap"),
                (broken_index + 1, "over_entity_cap"),
            ]
        assert [
            (d["index"], d["reason"]) for d in ann.data["validation"]["dropped"]
        ] == expected_drops


@pytest.mark.parametrize("version", ["v3", "v4"])
@pytest.mark.parametrize("surface", ["Central Bank", "Central\r\n\u00a0Bank"])
def test_wrapped_surface_stores_verbatim_contiguous_name(version, surface):
    name = "Central\r\n\u00a0Bank"
    quote = f"The {name} held rates."
    text = f"{quote} The Central regional Bank also met."
    fields = {"signal_type": "actual", "direction": 0} if version == "v4" else {}
    outcome = validate_annotation_v2(
        output(
            signal("The Central Bank held rates.", surface, **fields),
            signal("The Central regional Bank also met.", "regional Bank also", **fields),
            signal("The Central regional Bank also met.", "regional also", **fields),
            signal(quote, "The Central\nBank held rates!", **fields),
            signal("The Central held rates.", surface, **fields),
        ),
        text,
        schema_version=version,
    )
    assert outcome.kept_indexes == [0, 1]
    assert outcome.payload.entities[0].unresolved_text == name
    assert outcome.payload.entities[0].evidence_quote == quote
    start, end = outcome.spans[0]
    assert text[start:end] == quote
    assert [drop["reason"] for drop in outcome.dropped] == [
        "unresolved_text_not_in_document",
        "invalid_target_name",
        "quote_not_found",
    ]


@pytest.mark.parametrize("version", ["v3", "v4"])
def test_legacy_text_does_not_replace_teacher_surface(version):
    raw = output(
        signal(
            "The yen is neutral in positioning.",
            "yen",
            kind="fx",
            text="neutral yen",
            **({"signal_type": "positioning"} if version == "v4" else {}),
        )
    )
    validated = validate_annotation_v2(raw, BODY, schema_version=version)
    assert validated.kept_indexes == [0]
    assert validated.payload.entities[0].unresolved_text == "yen"
    assert validated.record()["notes"] == [{"index": 0, "reason": "conflicting_text"}]


@pytest.mark.db
def test_identity_reask_requires_final_quote_and_surface_survival(fresh_engine):
    raw = output(
        signal("The yen could depreciate.", "Japanese Yen", kind="fx"),
        signal("invented quote", "The yen is neutral in positioning.", kind="fx"),
        signal("The policy rate was held in June.", "Rate Hikes"),
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, BODY + " Rate Hikes.")
        asked = runner.reask_documents([doc], {str(doc.id): raw}, schema_version="v3")
        _, llm_doc = asked[0]
        assert [
            (a["index"], a["needs_quote"], a["needs_surface"]) for a in llm_doc.meta["quote_fixes"]
        ] == [
            (0, False, True),
            (1, True, True),
            (2, False, True),
        ]
        repairs = runner.reask_records(
            asked,
            {
                str(doc.id): {
                    "quotes": [
                        {"index": 0, "unresolved_text": "yen"},
                        {
                            "index": 1,
                            "evidence_quote": "The yen is neutral in positioning.",
                            "unresolved_text": "Yen",
                        },
                        {"index": 2, "unresolved_text": "policy rate"},
                    ]
                }
            },
        )
        ann = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v3",
            raw_payload=raw,
            reask=repairs[str(doc.id)],
        )
        assert ann.data["validation"]["reask"]["fixed"] == [0, 2]
        assert ann.data["validation"]["reask"]["fixed_quotes"] == []
        assert ann.data["validation"]["reask"]["fixed_surfaces"] == [0, 2]
        assert ann.data["raw_output"] == raw


@pytest.mark.db
def test_triage_v3_records_stubs_and_admits_short_release(fresh_engine):
    assert triage.TRIAGE_PROMPT_VERSION == "triage-v5"
    for phrase in ("originating", "downstream", "supplied lead", "restoration", "vague political"):
        assert phrase in triage.TRIAGE_PROMPT
    with Session(fresh_engine) as session, session.begin():
        stub = make_doc(session, "Inflation report")
        stub.title = "Inflation report"
        release = make_doc(session, "Inflation report\nCPI rose 0.4% in May.")
        release.title = "Inflation report"
        policy = SelectionPolicy()
        assert prefilter_reason(release.clean_text, policy, title=release.title) is None
        assert triage.record_prefilter_skips(session, policy) == 1
        (row,) = session.scalars(select(AnnotationTriage))
        assert row.document_id == stub.id
        assert row.features["prefilter_reason"] == "title_only"


def test_rescore_reports_registry_signals_and_final_repair_survival(tmp_path):
    for i, (name, kind, direction) in enumerate(
        [
            ("seat-a", "actual", 1),
            ("seat-b", "guidance", -1),
        ]
    ):
        stored = output(
            signal(
                "The yen could depreciate.", "yen", kind="fx", signal_type=kind, direction=direction
            ),
            signal("ECB discussed liquidity.", "liquidity", signal_type="spillover", direction=-1),
        )
        record = {
            "seat": name,
            "doc_id": "trial",
            "content_version": 2,
            "clean_text": BODY,
            "ok": True,
            "schema_version": "v4",
            "annotation": stored,
            "stored_entities": [
                {"ordinal": 0, "target_id": "JPY"},
                {"ordinal": 1, "target_id": None},
            ],
            "validation": {
                "status": "ok",
                "entities_in": 3,
                "entities_kept": 2,
                "reask": {"fixed": [0, 1], "fixed_quotes": [0], "fixed_surfaces": [1]},
            },
        }
        (tmp_path / f"{i}.json").write_text(json.dumps(record), encoding="utf-8")
    result = CliRunner().invoke(annotate_app, ["rescore", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    value = json.loads(result.output)
    metrics = value["comparisons"]["annotation"][0]
    assert metrics["agreement"]["targets_shared"] == 2
    assert metrics["agreement"]["registry_targets"]["shared"] == 1
    assert metrics["agreement"]["signals"]["shared"] == 0
    assert metrics["agreement"]["surfaces"]["shared"] == 2
    for stats in value["seats"]:
        assert (
            stats["repaired_quotes"],
            stats["repaired_surfaces"],
            stats["final_entities_survived"],
        ) == (1, 1, 2)


def test_q11d_operator_docs_cover_new_contract_and_dataset_policy():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    runbook = (root / "docs/annotation.md").read_text()
    card = (root / "docs/dataset.md").read_text()
    changelog = (root / "CHANGELOG.md").read_text()
    assert all(term in runbook for term in ("signal_type", "--include-resolved", "reparse-pdfs"))
    assert all(term in card for term in ("signal_type", "target_masked", "all_entities_dropped"))
    assert "Q11d" in changelog


@pytest.mark.db
def test_resolution_cache_separates_shared_code_by_kind(fresh_engine):
    load_registry(fresh_engine)
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, "BA is a country code as well as a stock symbol.")
        ann = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v3",
            raw_payload=output(
                signal(doc.clean_text, "BA", kind="country"),
                signal(doc.clean_text, "BA", kind="ticker"),
            ),
        )
        assert [e.target_id for e in list_annotation_entities(session, annotation_id=ann.id)] == [
            "BA",
            None,
        ]


def test_v4_historical_rows_are_neutral_and_spillovers_use_low_confidence():
    history = signal("The yen could depreciate.", "yen", kind="fx", signal_type="historical")
    history.pop("direction")
    spillover = signal(
        "ECB discussed liquidity.", "liquidity", signal_type="spillover", confidence=0.4
    )
    result = validate_annotation_v2(
        output(history, {**history, "direction": 1}, spillover, {**spillover, "confidence": 0.8}),
        BODY,
        schema_version="v4",
    )
    assert result.kept_indexes == [0, 2]
    assert [e.direction for e in result.payload.entities] == [0, -1]


@pytest.mark.db
def test_current_resolver_repoints_a_legacy_id_and_requires_an_audit_event(
    fresh_engine, monkeypatch
):
    from sqlalchemy.exc import DBAPIError

    from mi.annotation import store
    from mi.annotation.backfill import re_resolve

    load_registry(fresh_engine)
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, BODY)
        with monkeypatch.context() as patch:
            patch.setattr(
                store, "resolve_annotation_entity_target", lambda *args, **kw: ("BA", "yen")
            )
            ann = ingest_annotation_attempt(
                session,
                doc=doc,
                seat_config=seat(),
                schema_version="v3",
                raw_payload=output(
                    signal("The yen could depreciate.", "yen", kind="fx", canonical_id="JPY")
                ),
            )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        row_id = row.id
        assert re_resolve(session, apply=True) == (0, 0)
    with (
        pytest.raises(DBAPIError, match="append-only"),
        Session(fresh_engine) as session,
        session.begin(),
    ):
        session.get(AnnotationEntity, row_id).target_id = "JPY"
    with Session(fresh_engine) as session, session.begin():
        assert re_resolve(session, include_resolved=True, apply=True) == (1, 1)
        assert session.get(AnnotationEntity, row_id).target_id == "JPY"
        (event,) = session.scalars(select(Event).where(Event.kind == "annotation.re_resolved"))
        assert (event.payload["previous_target_id"], event.payload["target_id"]) == ("BA", "JPY")
