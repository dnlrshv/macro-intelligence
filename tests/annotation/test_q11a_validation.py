"""Q11a: annotation schema/prompt v2 and per-entity validation (pure, no database)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from mi.annotation.prompts import (
    ANNOTATION_CONTRACT_V51,
    ANNOTATION_CONTRACT_V52,
    ANNOTATION_CONTRACT_V53,
    ANNOTATION_CONTRACTS,
    ANNOTATION_IDENTITIES,
    ANNOTATION_PROMPT_SHA,
    ANNOTATION_PROMPT_V1,
    ANNOTATION_PROMPT_V2,
    ANNOTATION_PROMPT_V2_SHA,
    ANNOTATION_PROMPT_V3_SHA,
    ANNOTATION_PROMPT_V4_SHA,
    ANNOTATION_PROMPT_V5_SHA,
    ANNOTATION_SCHEMA_VERSION,
    ANNOTATION_SCHEMA_VERSION_V2,
    ARCHIVED_ANNOTATION_CONTRACTS,
    CURRENT_ANNOTATION_CONTRACT,
    contract_for_schema_version,
)
from mi.annotation.validation import (
    DROP_INVALID,
    DROP_OVER_CAP,
    DROP_QUOTE_NOT_FOUND,
    DROP_QUOTE_TOO_LONG,
    DROP_SURFACE_NOT_IN_TEXT,
    MAX_ENTITIES,
    MAX_QUOTE_CHARS,
    normalize_for_anchor,
    reanchor_quote,
    summary_grounding_error,
    validate_annotation_v2,
)
from mi.extraction.contracts import (
    ANNOTATION_SCHEMA,
    ANNOTATION_SCHEMA_V2,
    AnnotationEntityPayload,
    AnnotationEntityPayloadV2,
)

TEXT = (
    "Ruffer Review 2026.\n"
    "We expect market and inflation volatility to stay high.\n"
    "Платежи в добыче угля (5) снизились на 32,1% — рекордное значение.\n"
    "Overweight Europe and the UK. Underweight duration."
)


def entity(quote: str, **extra: Any) -> dict[str, Any]:
    return {
        "kind": "sector",
        "unresolved_text": "добыче угля",
        "direction": -1,
        "magnitude": 1,
        "sentiment": -0.5,
        "expected_horizon": "weeks",
        "confidence": 0.6,
        "evidence_quote": quote,
        **extra,
    }


def annotation(*entities: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "event_type": "other",
        "is_new_information": False,
        "surprise": 0,
        "summary_en": "Ruffer expects volatility to stay high.",
        "entities": list(entities),
        **extra,
    }


# --- per-entity validation ----------------------------------------------------------------


def test_one_non_verbatim_quote_drops_only_that_entity_and_keeps_the_annotation() -> None:
    good = entity("We expect market and inflation volatility to stay high.")
    bad = entity("Ruffer sees a recession in 2027 as certain.")
    outcome = validate_annotation_v2(annotation(good, bad), TEXT)

    assert outcome.ok and outcome.payload is not None
    assert [e.evidence_quote for e in outcome.payload.entities] == [good["evidence_quote"]]
    record = outcome.record()
    assert record["status"] == "ok"
    assert (record["entities_in"], record["entities_kept"], record["dropped_entities"]) == (2, 1, 1)
    assert record["dropped"][0]["index"] == 1
    assert record["dropped"][0]["reason"] == DROP_QUOTE_NOT_FOUND
    assert record["dropped"][0]["entity"] == bad  # the raw entity stays available for audit
    assert outcome.failing_quotes() == [1]


def test_reanchoring_normalizes_whitespace_nbsp_quotes_and_dashes_and_records_the_original() -> (
    None
):
    # The model wrote an ordinary space for the NBSP, an ASCII hyphen for the em dash and a
    # line break as a space; the stored quote is the document's own substring.
    model_quote = "Платежи в добыче угля (5) снизились на 32,1% - рекордное значение."
    outcome = validate_annotation_v2(
        annotation(entity(model_quote, char_start=3, char_end=9)), TEXT
    )

    assert outcome.ok and outcome.payload is not None
    kept = outcome.payload.entities[0]
    assert kept.evidence_quote == TEXT[kept.char_start : kept.char_end]
    assert kept.evidence_quote.startswith("Платежи в добыче угля")
    assert "—" in kept.evidence_quote
    [moved] = outcome.record()["reanchored"]
    assert moved["method"] == "normalized"
    assert (moved["original_quote"], moved["original_char_start"], moved["original_char_end"]) == (
        model_quote,
        3,
        9,
    )
    assert (moved["char_start"], moved["char_end"]) == (kept.char_start, kept.char_end)


def test_wrong_offsets_for_an_exact_quote_are_corrected_and_recorded() -> None:
    quote = "Underweight duration."
    outcome = validate_annotation_v2(annotation(entity(quote, char_start=0, char_end=21)), TEXT)
    assert outcome.ok and outcome.payload is not None
    kept = outcome.payload.entities[0]
    assert TEXT[kept.char_start : kept.char_end] == quote
    assert outcome.record()["reanchored"][0]["method"] == "offsets_corrected"


def test_reanchoring_is_conservative() -> None:
    # Case, ellipsis and paraphrase never match.
    assert reanchor_quote("we expect market and inflation volatility", TEXT) is None
    assert reanchor_quote("We expect market … volatility to stay high.", TEXT) is None
    assert reanchor_quote("Overweight Europe & the UK.", TEXT) is None
    normalized, positions = normalize_for_anchor("a \n\t«b»­c—d")
    assert normalized == 'a "b"c-d'
    assert len(positions) == len(normalized)


def test_entity_and_quote_limits_apply() -> None:
    quote = "Overweight Europe and the UK."
    many = [entity(quote) for _ in range(MAX_ENTITIES + 3)]
    long_quote = "x" * (MAX_QUOTE_CHARS + 1)
    outcome = validate_annotation_v2(
        annotation(entity(long_quote), *many), TEXT + "\n" + long_quote
    )
    assert outcome.ok and outcome.payload is not None
    assert len(outcome.payload.entities) == MAX_ENTITIES
    reasons = [d["reason"] for d in outcome.record()["dropped"]]
    assert reasons.count(DROP_QUOTE_TOO_LONG) == 1
    assert reasons.count(DROP_OVER_CAP) == 3


def test_an_invalid_entity_is_dropped_with_its_reason() -> None:
    broken = entity("Overweight Europe and the UK.", direction=5)
    no_identity = entity("Underweight duration.", unresolved_text=None)
    outcome = validate_annotation_v2(annotation(broken, no_identity), TEXT)
    assert outcome.ok and outcome.payload is not None and outcome.payload.entities == []
    assert [d["reason"] for d in outcome.record()["dropped"]] == [DROP_INVALID, DROP_INVALID]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"event_type": "earthquake"}, "event_type"),
        ({"summary_en": "One. Two. Three."}, "at most 2 sentences"),
        ({"surprise": 3}, "surprise"),
        # Round 3: a malformed entity list with valid summary and event fields keeps the
        # annotation (test_a_malformed_entity_list_keeps_the_annotation_with_a_marker); with an
        # invalid top-level field the whole annotation is still discarded.
        ({"event_type": "earthquake", "entities": "none"}, "event_type"),
        ({"summary_en": "Ruffer changed course in 2023.", "entities": "none"}, "2023"),
    ],
)
def test_invalid_top_level_fields_still_discard_the_whole_annotation(
    change: dict[str, Any], match: str
) -> None:
    outcome = validate_annotation_v2(annotation(**change), TEXT)
    assert not outcome.ok
    assert match in (outcome.error or "")
    assert outcome.record()["status"] == "discarded"


_MISSING = object()


@pytest.mark.parametrize(
    "entities",
    ["none", None, {"kind": "sector"}, 3, _MISSING],
    ids=["string", "null", "object", "number", "missing"],
)
def test_a_malformed_entity_list_keeps_the_annotation_with_a_marker(entities: Any) -> None:
    """Round 3 review probe: with a valid summary and event, ``entities: "none"`` discarded the
    whole record. The spec reserves that for invalid summary or event fields: the annotation is
    kept with no entities and one pseudo-drop recording the raw value (advisor ruling)."""
    raw = annotation()
    if entities is _MISSING:
        del raw["entities"]
    else:
        raw["entities"] = entities
    outcome = validate_annotation_v2(raw, TEXT)
    assert outcome.ok and outcome.payload is not None and outcome.payload.entities == []
    assert outcome.payload.summary_en == raw["summary_en"]
    record = outcome.record()
    assert (record["status"], record["error"]) == ("ok", None)
    assert (record["entities_in"], record["entities_kept"], record["dropped_entities"]) == (0, 0, 1)
    (marker,) = record["dropped"]
    assert marker["index"] is None and marker["reason"] == "invalid_entity_list"
    assert marker["entity"] == (None if entities is _MISSING else entities)
    assert ("missing" if entities is _MISSING else "must be a list") in marker["detail"]
    assert outcome.failing_quotes() == []  # never a quote re-ask


def test_summary_metadata_and_date_claims_must_be_grounded() -> None:
    # Trial 031 (bulk-gpt-6.1-terra): a meta-claim from prompt metadata, not the text.
    text = "Index Announcement\nNew York, NY, July 16, 2024 - RBA announced changes."
    summary = (
        "RBA is changing its index methodology. The announcement is dated July 16, 2024, "
        "later than the document's stated publication date."
    )
    assert "metadata" in (summary_grounding_error(summary, text) or "")
    assert "2023" in (summary_grounding_error("RBA changed it in 2023.", text) or "")
    assert summary_grounding_error("RBA changed its index on July 16, 2024.", text) is None
    outcome = validate_annotation_v2(annotation(summary_en=summary), text)
    assert not outcome.ok and "metadata" in (outcome.error or "")


def test_unresolved_text_absent_from_the_document_never_becomes_a_surface_label() -> None:
    """Addendum: unresolved_text keeps the document's own surface text. A translation absent
    from the text is never kept as unresolved_text (the trial's 18 English Sonnet labels)."""
    english = entity("Underweight duration.", unresolved_text="Coal mining")
    russian = entity("Платежи в добыче угля (5) снизились на 32,1%")
    outcome = validate_annotation_v2(annotation(english, russian), TEXT)
    assert outcome.ok and outcome.payload is not None
    assert [e.unresolved_text for e in outcome.payload.entities] == ["добыче угля"]
    record = outcome.record()
    assert record["unresolved_text_not_in_document"] == [0]
    assert [(d["index"], d["reason"]) for d in record["dropped"]] == [(0, DROP_SURFACE_NOT_IN_TEXT)]
    # With a canonical id the entity is kept under that id; the English text is a label only.
    with_id = entity("Underweight duration.", unresolved_text="Coal mining", canonical_id="X:1")
    outcome = validate_annotation_v2(annotation(with_id), TEXT)
    assert outcome.ok and outcome.payload is not None
    (kept,) = outcome.payload.entities
    assert (kept.canonical_id, kept.unresolved_text, kept.label_en) == ("X:1", None, "Coal mining")
    assert outcome.record()["unresolved_text_cleared"] == [
        {"index": 0, "unresolved_text": "Coal mining"}
    ]


# --- schema v2 contract ----------------------------------------------------------------------


def test_schema_v2_adds_surface_label_sector_code_and_view_call_fields() -> None:
    props = ANNOTATION_SCHEMA_V2["$defs"]["AnnotationEntityPayloadV2"]["properties"]
    assert {"label_en", "sector_code", "view_call"} <= set(props)
    assert ANNOTATION_SCHEMA_V2["$id"] == "mi.extraction.annotation/2"
    assert ANNOTATION_SCHEMA["$id"] == "mi.extraction.annotation/1"
    v1_props = ANNOTATION_SCHEMA["$defs"]["AnnotationEntityPayload"]["properties"]
    assert not {"label_en", "sector_code", "view_call"} & set(v1_props)
    ok = AnnotationEntityPayloadV2.model_validate(
        entity("x", sector_code="OKVED2:05", label_en="coal mining", view_call="forecast")
    )
    assert ok.sector_code == "OKVED2:05"
    with pytest.raises(ValidationError):
        AnnotationEntityPayloadV2.model_validate(entity("x", sector_code="05 coal"))


@pytest.mark.parametrize("model", [AnnotationEntityPayload, AnnotationEntityPayloadV2])
@pytest.mark.parametrize("key", ["resolved_target_id", "resolved_unresolved_text"])
def test_store_side_resolution_keys_are_never_accepted_from_a_model(model: Any, key: str) -> None:
    """Item 5: these keys are written by the store, never accepted as model output."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model.model_validate(entity("x", **{key: "IMOEX"}))
    for schema, name in (
        (ANNOTATION_SCHEMA, "AnnotationEntityPayload"),
        (ANNOTATION_SCHEMA_V2, "AnnotationEntityPayloadV2"),
    ):
        definition = schema["$defs"][name]
        assert key not in definition["properties"]
        assert definition["additionalProperties"] is False


# --- prompt v2 --------------------------------------------------------------------------------


def test_prompt_v2_is_a_new_identity_and_v1_is_unchanged() -> None:
    assert (
        ANNOTATION_PROMPT_SHA == "b51a933aa2addfdbae1ea709c014650df90954f6e02820402f18106fb2eb9a8f"
    )
    assert ANNOTATION_PROMPT_V2_SHA != ANNOTATION_PROMPT_SHA
    assert (ANNOTATION_SCHEMA_VERSION, ANNOTATION_SCHEMA_VERSION_V2) == ("v1", "v2")
    assert (
        ANNOTATION_PROMPT_V2_SHA
        == "8d1f0a4f95570c2294513dad86e02ce804017147b11ea61f2fc1e477a5929e30"
    )
    v2 = contract_for_schema_version("v2")
    assert v2.prompt == ANNOTATION_PROMPT_V2
    assert v2.json_schema == ANNOTATION_SCHEMA_V2
    assert CURRENT_ANNOTATION_CONTRACT.version == "v5.4"
    expected_identities = (
        (CURRENT_ANNOTATION_CONTRACT.template_sha, "v4"),
        (ANNOTATION_CONTRACT_V53.template_sha, "v4"),
        (ANNOTATION_CONTRACT_V52.template_sha, "v4"),
        (ANNOTATION_CONTRACT_V51.template_sha, "v4"),
        (ANNOTATION_PROMPT_V5_SHA, "v4"),
        (ANNOTATION_PROMPT_V4_SHA, "v4"),
        (ANNOTATION_PROMPT_V3_SHA, "v3"),
        (ANNOTATION_PROMPT_V2_SHA, "v2"),
        (ANNOTATION_PROMPT_SHA, "v1"),
        (ARCHIVED_ANNOTATION_CONTRACTS[0].template_sha, "v4"),
    )
    assert expected_identities == ANNOTATION_IDENTITIES
    assert [c.version for c in ANNOTATION_CONTRACTS] == [
        "v5.4",
        "v5.3",
        "v5.2",
        "v5.1",
        "v5",
        "v4",
        "v3",
        "v2",
        "v1",
    ]
    assert "Задача (RU)" in ANNOTATION_PROMPT_V1


@pytest.mark.parametrize(
    "rule",
    [
        "Use 'other' for a document that reports no market event",
        "relative ONLY to expectations the document itself states",
        "If the document states no expectation, use 0",
        "at most 12 entries, the most material first",
        "at most 200 characters",
        "never a translation",
        "label_en",
        "'OKVED2:<code>'",
        "calibrated",
        "Reserve\n    magnitude above 1 for price-relevant targets",
        "encode EVERY dated\n  positioning or forecast call",
        "Do not comment on the document's publication date",
        "stewardship report",
    ],
)
def test_prompt_v2_states_the_trial_review_rules(rule: str) -> None:
    assert rule in ANNOTATION_PROMPT_V2
    assert rule not in ANNOTATION_PROMPT_V1


def test_v2_prompt_document_fields_match_the_schema() -> None:
    props = ANNOTATION_SCHEMA_V2["$defs"]["AnnotationEntityPayloadV2"]["properties"]
    for name in ("label_en", "sector_code", "view_call", "unresolved_text", "evidence_quote"):
        assert name in props and name in ANNOTATION_PROMPT_V2
    json.dumps(ANNOTATION_SCHEMA_V2)  # serializable for providers
