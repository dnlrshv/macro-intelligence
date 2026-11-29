"""Regression cases for the Q11e trial findings. All examples and model replies are synthetic."""

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.annotation import backfill, prompts, triage
from mi.annotation.rescore import rescore_directory
from mi.annotation.selection import SelectionPolicy
from mi.annotation.store import (
    ingest_annotation_attempt,
    list_annotation_entities,
    resolve_annotation_entity_target,
    validate_for_schema,
)
from mi.annotation.validation import validate_annotation_v2
from mi.db.models import Document, Event
from mi.extraction.contracts import AnnotationEntityPayloadV3
from mi.llm.batching import complete_batched
from mi.llm.prompt import render_prompt
from mi.llm.types import Document as LLMDocument
from mi.llm.types import LLMResult, Provenance
from mi.registry.loader import DEFAULT_REGISTRY_DIR, load_registry
from tests.annotation.test_q11a_store_db import make_doc, output, seat
from tests.annotation.test_q11d_signal_quality import signal

BODY = "Sberbank shares rose. SBER could fall. SBER held steady. " * 4


def payload(*entities, **fields):
    return output(*entities, summary_en="Sberbank shares moved.", **fields)


@pytest.mark.parametrize("version", ["v3", "v4"])
def test_rendered_schema_uses_canonical_id_only(version):
    contract = prompts.contract_for_schema_version(version)
    rendered = prompts.render_annotation_prompt(
        LLMDocument("fixture", BODY), prompt=contract.prompt, json_schema=contract.json_schema
    )
    definition = contract.json_schema["$defs"][f"AnnotationEntityPayload{version.upper()}"]
    assert "canonical_id" in definition["properties"]
    assert '"target_id"' not in rendered


def test_q11d_v4_archived_request_recovers_under_its_original_identity():
    from mi.annotation.sync_recovery import _archived_annotation_request
    from mi.llm.batching import BATCH_INSTRUCTION, batch_schema
    from mi.llm.prompt import document_references, schema_version
    from mi.llm.providers.api_base import documents_suffix_tail, static_prefix

    archived, _ = prompts.ARCHIVED_ANNOTATION_CONTRACTS
    assert (
        archived.template_sha == "f1126692e33342126a8cb9e45da215a3f2d9f5bbec6f013ce1f75c5c344a6972"
    )
    identity = (archived.template_sha, archived.schema_version)
    assert identity in prompts.ANNOTATION_IDENTITIES
    assert identity not in prompts.done_identities(prompts.CURRENT_ANNOTATION_CONTRACT)
    ids = ["fixture"]
    digest = "1" * 64
    refs = [{"id": ids[0], "block_sha256": digest}]
    schema = batch_schema(archived.json_schema, ids)
    prompt = f"{archived.prompt.strip()}\n\n{BATCH_INSTRUCTION}"
    request = static_prefix("annotation", prompt, schema) + document_references(refs)
    request += documents_suffix_tail(schema, ids)
    result = _archived_annotation_request(
        schema_version(schema), {"request": {"prompt": request}}, refs
    )
    assert result == (archived, schema, [digest])


@pytest.mark.parametrize("version", ["v2", "v3", "v4"])
def test_conflicting_legacy_target_id_keeps_canonical_id(version):
    extra = {"signal_type": "actual", "direction": 1} if version == "v4" else {}
    raw = payload(
        signal(
            "Sberbank shares rose.",
            "Sberbank",
            kind="ticker",
            canonical_id="EQ.MOEX.SBER",
            target_id="RU",
            **extra,
        )
    )
    result = validate_annotation_v2(raw, BODY, schema_version=version)
    assert result.kept_indexes == [0]
    assert result.payload.entities[0].canonical_id == "EQ.MOEX.SBER"
    assert "conflicting_target_id" in {note["reason"] for note in result.notes}


@pytest.mark.parametrize("version", ["v2", "v3", "v4"])
@pytest.mark.parametrize("label", [None, "Existing label"])
def test_conflicting_legacy_text_fills_only_a_missing_label(version, label):
    extra = {"signal_type": "actual", "direction": 1} if version == "v4" else {}
    raw = payload(
        signal(
            "Sberbank shares rose.",
            "Sberbank",
            kind="ticker",
            text="Sberbank ordinary shares",
            label_en=label,
            **extra,
        )
    )
    result = validate_annotation_v2(raw, BODY, schema_version=version)
    (entity,) = result.payload.entities
    assert entity.unresolved_text == "Sberbank"
    assert entity.label_en == (label or "Sberbank ordinary shares")
    assert "conflicting_text" in {note["reason"] for note in result.notes}


def test_v4_prompt_calibrates_direction_and_requests_one_security_call():
    prompt = " ".join(prompts.ANNOTATION_PROMPT_V4.split())
    for phrase in (
        "certainty of the market or economic direction",
        "already-enacted",
        "rate decision",
        "reported figure",
        "rating action",
        "price move",
        "at most 0.75",
        "below 0.50",
        "one net call per security and horizon",
        "header table",
        "intermediate valuation metric",
    ):
        assert phrase in prompt


@pytest.mark.parametrize("signal_type", ["forecast", "guidance", "positioning"])
def test_v4_clamps_forward_signals(signal_type):
    raw = payload(
        signal("SBER could fall.", "SBER", kind="ticker", signal_type=signal_type, confidence=0.98)
    )
    outcome = validate_annotation_v2(raw, BODY, schema_version="v4")
    assert outcome.payload.entities[0].confidence == 0.75
    assert outcome.notes[0]["reason"] == "confidence_clamped"


def test_v4_flags_neutral_confidence_without_dropping():
    raw = payload(
        signal(
            "SBER held steady.",
            "SBER",
            kind="ticker",
            signal_type="actual",
            direction=0,
            confidence=0.5,
        )
    )
    outcome = validate_annotation_v2(raw, BODY, schema_version="v4")
    assert outcome.kept_indexes == [0]
    assert outcome.notes[0]["reason"] == "neutral_confidence"


@pytest.mark.parametrize(
    ("confidence", "horizon", "kept", "conflict"),
    [
        (0.55, "days", [1], True),
        (0.56, "days", [0, 1], True),
        (0.55, "weeks", [0, 1], False),
    ],
)
def test_v4_conflicts_use_resolved_security_horizon_and_calibrated_gap(
    confidence,
    horizon,
    kept,
    conflict,
):
    raw = payload(
        signal(
            "Sberbank shares rose.",
            "Sberbank",
            kind="ticker",
            signal_type="positioning",
            direction=1,
            expected_horizon="days",
            confidence=confidence,
        ),
        signal(
            "SBER could fall.",
            "SBER",
            kind="ticker",
            signal_type="positioning",
            direction=-1,
            expected_horizon=horizon,
            confidence=0.98,
        ),
    )
    outcome = validate_annotation_v2(
        raw,
        BODY,
        schema_version="v4",
        resolve_signal_target=lambda _index, _entity: "EQ.MOEX.SBER",
    )
    assert outcome.kept_indexes == kept
    assert (any(n["reason"] == "conflicting_calls" for n in outcome.notes)) == conflict
    assert outcome.payload.entities[-1].confidence == 0.75
    assert [BODY[start:end] for start, end in outcome.spans] == [
        raw["entities"][index]["evidence_quote"] for index in kept
    ]


@pytest.mark.db
def test_store_calibrates_and_reconciles_resolved_security_aliases(fresh_engine):
    load_registry(fresh_engine)
    text = "ВсеИнструменты.ру is a buy. Sell VSEH."
    raw = payload(
        signal(
            "ВсеИнструменты.ру is a buy.",
            "ВсеИнструменты.ру",
            kind="ticker",
            signal_type="positioning",
            confidence=0.55,
            direction=1,
        ),
        signal(
            "Sell VSEH.",
            "VSEH",
            kind="ticker",
            signal_type="positioning",
            confidence=0.99,
            direction=-1,
        ),
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, text)
        ann = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            raw_payload=raw,
            schema_version="v4",
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        assert (row.target_id, row.direction, row.confidence) == ("EQ.MOEX.VSEH", -1, 0.75)
        assert text[row.char_start : row.char_end] == "Sell VSEH."
        assert ann.data["validation"]["kept_indexes"] == [1]
        assert {note["reason"] for note in ann.data["validation"]["notes"]} == {
            "confidence_clamped",
            "conflicting_calls",
        }
        assert ann.data["raw_output"] == raw


GICS = (
    "Information Technology",
    "Materials",
    "Energy",
    "Real Estate",
    "Financials",
    "Health Care",
    "Industrials",
    "Utilities",
    "Consumer Staples",
    "Consumer Discretionary",
    "Communication Services",
)
COUNTRIES = {
    "AR": "Аргентина",
    "AU": "Австралия",
    "BR": "Бразилия",
    "CA": "Канада",
    "CN": "Китай",
    "DE": "Германия",
    "FR": "Франция",
    "GB": "Великобритания",
    "ID": "Индонезия",
    "IN": "Индия",
    "IT": "Италия",
    "JP": "Япония",
    "KR": "Южная Корея",
    "MX": "Мексика",
    "RU": "Россия",
    "SA": "Саудовская Аравия",
    "TR": "Турция",
    "US": "США",
    "ZA": "ЮАР",
    "AM": "Армения",
    "AZ": "Азербайджан",
    "BY": "Беларусь",
    "KZ": "Казахстан",
    "KG": "Кыргызстан",
    "MD": "Молдова",
    "TJ": "Таджикистан",
    "TM": "Туркменистан",
    "UZ": "Узбекистан",
    "UA": "Украина",
    "GE": "Грузия",
    "ES": "Испания",
    "QA": "Катар",
    "IR": "Иран",
    "TW": "Тайвань",
    "VE": "Венесуэла",
}


def test_trial_country_aliases_cover_g20_cis_and_other_trial_countries():
    with (DEFAULT_REGISTRY_DIR / "countries.csv").open(encoding="utf-8", newline="") as stream:
        aliases = {row["code"]: row["aliases"].split(";") for row in csv.DictReader(stream)}
    assert {code: name for code, name in COUNTRIES.items() if name not in aliases[code]} == {}
    assert {"Korea", "South Korea", "Корея", "Южная Корея"} <= set(aliases["KR"])


@pytest.mark.db
def test_trial_aliases_resolve_to_existing_typed_targets(fresh_engine):
    load_registry(fresh_engine)
    aliases = [
        *((name, "sector", f"SECTOR.GICS.{name.upper().replace(' ', '_')}") for name in GICS),
        *(
            (name, "commodity", "CMDTY.BRENT")
            for name in ("нефть", "цены на нефть", "Oil", "Crude oil")
        ),
        *(
            (name, "rate", "RU.GOVT_YIELD.10Y")
            for name in (
                "доходность ОФЗ",
                "Индикативная доходность 10-ти летних ОФЗ",
            )
        ),
        *((name, "ticker", "EQ.MOEX.VSEH") for name in ("ВсеИнструменты.ру", "ВсеИнструменты")),
        *((name, "ticker", "EQ.MOEX.MTLRP") for name in ("Мечел-п", "префы Мечела", "Мечел преф")),
        ("нефтегазовый сектор", "sector", "OKVED2:06"),
        ("банковский сектор", "sector", "OKVED2:64"),
        ("металлурги", "sector", "OKVED2:24"),
        ("Korea", "country", "KR"),
        ("Корея", "country", "KR"),
        ("Венесуэлы", "country", "VE"),
        ("Europe", "bloc", None),
        ("European Union", "bloc", "EU"),
    ]
    benchmark_quotes = {
        "commodity": "Brent crude oil rose.",
        "rate": "Доходность 10-летних ОФЗ выросла.",
    }
    with Session(fresh_engine) as session:
        actual = {}
        for surface, kind, _ in aliases:
            candidate = AnnotationEntityPayloadV3.model_construct(
                kind=kind,
                canonical_id=None,
                unresolved_text=surface,
                evidence_quote=benchmark_quotes.get(kind),
            )
            actual[surface] = resolve_annotation_entity_target(session, candidate)[0]
    assert actual == {surface: expected for surface, _, expected in aliases}


@pytest.mark.db
def test_europe_geography_stays_unresolved_even_if_the_model_supplies_eu(fresh_engine):
    load_registry(fresh_engine)
    with Session(fresh_engine) as session:
        for canonical_id in (None, "EU"):
            entity = AnnotationEntityPayloadV3.model_construct(
                kind="bloc",
                canonical_id=canonical_id,
                unresolved_text="Europe",
            )
            assert resolve_annotation_entity_target(session, entity) == (None, "Europe")


def test_v4_prompt_lists_registry_ids_and_fx_sign():
    rows = yaml.safe_load((DEFAULT_REGISTRY_DIR / "targets.yaml").read_text(encoding="utf-8"))
    expected = {
        row["id"]
        for row in rows
        if row["id"].startswith(("FX.", "SECTOR.GICS.", "CMDTY."))
        or row["id"].endswith((".POLICY_RATE", ".GOVT_YIELD.10Y"))
    }
    import re

    prompt = prompts.ANNOTATION_PROMPT_V4
    catalog = prompt.split("Registry IDs:", 1)[1].split("FX direction", 1)[0]
    assert set(re.findall(r"[A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)+", catalog)) == expected
    assert "FX.USDxxx +1 = USD stronger" in prompt


@pytest.mark.db
def test_central_bank_names_cannot_resolve_as_currencies_or_blocs(fresh_engine):
    load_registry(fresh_engine)
    names = ("Fed", "FOMC", "BoE", "BoJ", "PBoC", "SNB", "ЦБ", "Банк России", "ФРС", "ЕЦБ")
    with Session(fresh_engine) as session:
        actual = {}
        for name in names:
            for kind, cid in (("bloc", "EU"), ("fx", "JPY")):
                entity = AnnotationEntityPayloadV3.model_construct(
                    kind=kind,
                    canonical_id=cid,
                    unresolved_text=name,
                )
                actual[(name, kind)] = resolve_annotation_entity_target(session, entity)[0]
    assert all(target is None for target in actual.values()), actual


def _attempt(directory, seat_name, entities, **fields):
    record = {
        "seat": seat_name,
        "doc_id": "d1",
        "clean_text": BODY,
        "schema_version": "v4",
        "ok": True,
        "annotation": payload(*entities),
        **fields,
    }
    (directory / f"{seat_name}.json").write_text(json.dumps(record), encoding="utf-8")


def test_rescore_compares_direction_by_target_signal_and_horizon(tmp_path):
    actual = signal(
        "SBER held steady.",
        "SBER",
        kind="ticker",
        signal_type="actual",
        expected_horizon="days",
        direction=0,
        confidence=0.4,
    )
    forecast = signal(
        "SBER could fall.",
        "SBER",
        kind="ticker",
        signal_type="forecast",
        expected_horizon="weeks",
        direction=-1,
    )
    later = {**forecast, "expected_horizon": "months", "direction": 1}
    rows = [{"ordinal": i, "target_id": "EQ.MOEX.SBER"} for i in range(3)]
    _attempt(tmp_path, "a", [actual, forecast, later], stored_entities=rows)
    _attempt(tmp_path, "b", [later, forecast, actual], stored_entities=rows)
    (comparison,) = rescore_directory(tmp_path).comparisons()["annotation"]
    agreement = comparison["agreement"]
    assert agreement["direction_compared"] == agreement["direction_agree"] == 3
    assert agreement["signals"]["shared"] == 3


def test_rescore_surface_overlap_uses_typed_registry_aliases(tmp_path):
    text = "Brent crude oil rose. " * 7
    left = signal(
        "Brent crude oil rose.",
        "Brent",
        kind="commodity",
        signal_type="actual",
        direction=1,
    )
    right = {**left, "unresolved_text": "crude oil"}
    for name, entity in (("a", left), ("b", right)):
        _attempt(tmp_path, name, [entity], clean_text=text)
    (comparison,) = rescore_directory(tmp_path).comparisons()["annotation"]
    agreement = comparison["agreement"]
    assert agreement["surfaces"]["shared"] == 1
    assert agreement["signals"]["shared"] == 1


def test_rescore_legacy_exports_preserve_ordinals_after_entity_drop(tmp_path):
    first = signal("Fabricated quote", "SBER", kind="ticker", signal_type="forecast")
    last = signal(
        "Sberbank shares rose.", "Sberbank", kind="ticker", signal_type="actual", direction=1
    )
    _attempt(
        tmp_path,
        "legacy",
        [first, last],
        stored_entities=[
            {"ordinal": 0, "target_id": "legacy-wrong"},
            {"ordinal": 1, "target_id": "legacy-right"},
        ],
    )
    _attempt(
        tmp_path,
        "verified",
        [last],
        stored_entities=[
            {"ordinal": 0, "target_id": "legacy-right"},
        ],
    )
    (comparison,) = rescore_directory(tmp_path).comparisons()["annotation"]
    assert comparison["agreement"]["registry_targets"]["shared"] == 1


@pytest.mark.parametrize(
    ("label", "body"),
    [
        (
            "municipal utility outages and restorations",
            "Power returned to two municipal blocks after a routine outage. Local crews repaired a cable.",
        ),
        (
            "routine airport restrictions",
            "The airport paused takeoffs briefly as a safety precaution. Normal flights resumed that evening.",
        ),
        (
            "broker IT, custody or office operational notices",
            "The broker will upgrade its IT portal, change custody helpdesk hours and close its branch office on Sunday.",
        ),
        (
            "personality or lifestyle profiles",
            "The profile describes the entrepreneur’s daily routine, family hobbies and favorite restaurants.",
        ),
    ],
)
def test_triage_prompt_negative_fixtures(label, body):
    doc = Document(id="fixture", title="Routine news", clean_text=body, meta={}, content_version=1)
    llm_doc = triage.triage_document(doc, source_slug="fake", policy=SelectionPolicy())

    class TriageFake:
        def preflight(self, task):
            assert task == triage.TRIAGE_TASK
            return self

        def complete(self, task, prompt, schema, documents):
            rendered = render_prompt(task, prompt, schema, documents)
            instructions = rendered.split("<<<BEGIN_DOCUMENT", 1)[0]
            assert label in " ".join(instructions.split())
            assert "worth_annotating=false unless" in " ".join(instructions.split())
            assert body in rendered
            result = {
                "worth_annotating": False,
                "doc_class": "other",
                "reason": body.split(". ", 1)[0],
                "confidence": 0.95,
            }
            data = {"results": [{"doc_id": llm_doc.id, "result": result}]}
            provenance = Provenance(task, "fake", "cli", "fake", "sha", "v", 1, "test", "now", 1)
            return LLMResult(data, json.dumps(data), provenance)

    result = complete_batched(
        TriageFake(),
        triage.TRIAGE_TASK,
        triage.TRIAGE_PROMPT,
        triage.TRIAGE_SCHEMA,
        [llm_doc],
        min_size=1,
    )
    assert result[llm_doc.id].data["worth_annotating"] is False
    assert (
        triage.TRIAGE_TEMPLATE_SHA
        != "827b6cfd6b77cdbbaec70617c33ff9b8021bdbb304b6d8d8f521a4e104290c4f"
    )


@pytest.mark.db
def test_store_resolution_notes_do_not_mutate_validation_outcome(fresh_engine):
    from mi.annotation.store import store_annotation

    load_registry(fresh_engine)
    raw = payload(signal("SBER could fall.", "SBER", kind="ticker", canonical_id="RU"))
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, BODY)
        _, outcome, _ = validate_for_schema(raw, doc, "v3", session=session)
        snapshot = outcome.record()
        ann = store_annotation(
            session,
            doc=doc,
            seat_config=seat(),
            payload=raw,
            schema_version="v3",
            validation=outcome,
        )
        assert outcome.notes == snapshot["notes"] == []
        assert ann.data["validation"]["notes"] == [
            {"index": 0, "reason": "incompatible_target", "target_id": "RU"},
        ]


@pytest.mark.db
def test_re_resolve_uses_stored_surface_after_incompatible_canonical_id(fresh_engine):
    raw = payload(signal("SBER could fall.", "SBER", kind="ticker", canonical_id="RU"))
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, BODY)
        doc.published_at = datetime(2026, 11, 28, tzinfo=UTC)
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), raw_payload=raw, schema_version="v3"
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        assert row.target_id is None
        ann_id = ann.id
    load_registry(fresh_engine)
    with Session(fresh_engine) as session, session.begin():
        assert backfill.re_resolve(session) == (1, 1)
        assert backfill.re_resolve(session, apply=True) == (1, 1)
        (row,) = list_annotation_entities(session, annotation_id=ann_id)
        assert (row.canonical_id, row.target_id, row.unresolved_text) == (
            "RU",
            "EQ.MOEX.SBER",
            "SBER",
        )
        (event,) = session.scalars(select(Event).where(Event.kind == "annotation.re_resolved"))
        assert event.payload["notes"] == [{"reason": "incompatible_target", "target_id": "RU"}]


@pytest.mark.parametrize("offset", ["char_start", "char_end"])
def test_one_quote_offset_repairs_to_the_intended_repeated_quote(offset):
    quote = "SBER could fall."
    start = BODY.rindex(quote)
    end = start + len(quote)
    entity = signal(
        quote,
        "SBER",
        kind="ticker",
        signal_type="forecast",
        **{offset: start if offset == "char_start" else end},
    )
    outcome = validate_annotation_v2(payload(entity), BODY, schema_version="v4")
    assert outcome.spans == [(start, end)]
    assert outcome.reanchored[0]["method"] == "offsets_corrected"


def test_q11e_docs_cover_calibration_registry_dataset_and_changes():
    annotation, dataset, changes = (
        Path(path).read_text(encoding="utf-8")
        for path in ("docs/annotation.md", "docs/dataset.md", "CHANGELOG.md")
    )
    for phrase in ("confidence_clamped", "conflicting_calls", "FX.USDxxx", "GICS sectors"):
        assert phrase in annotation
    assert "whole-attempt discards" in dataset
    assert "Q11e" in changes
