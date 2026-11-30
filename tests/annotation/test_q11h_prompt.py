"""Prompt v5 preserves the trial 4 semantic distinctions."""

import pytest

from mi.annotation import prompts


def test_prompt_v5_semantics_and_identity():
    prompt = prompts.CURRENT_ANNOTATION_CONTRACT.prompt
    assert prompts.CURRENT_ANNOTATION_CONTRACT.version == "v5.4"
    assert prompts.CURRENT_ANNOTATION_CONTRACT.template_sha != prompts.ANNOTATION_PROMPT_V4_SHA
    for phrase in (
        "stated change, comparator or enacted directional action",
        "price-relevant direction",
        "local operational events",
        "retrospective portfolio performance attribution",
        "debt issuance or placement",
        "explicit neutral allocations",
        "same quote must not support two different signal types",
    ):
        assert phrase in prompt
    assert (prompts.ANNOTATION_PROMPT_V4_SHA, "v4") in prompts.ANNOTATION_IDENTITIES


@pytest.mark.db
def test_store_derives_compatibility_view_call(fresh_engine):
    from sqlalchemy.orm import Session

    from mi.annotation.store import ingest_annotation_attempt
    from mi.registry.loader import load_registry
    from tests.annotation.test_q11a_store_db import entity, make_doc, output, seat

    load_registry(fresh_engine)
    quotes = ["Mechel will rise.", "Mechel issues guidance.", "Mechel is overweight."]
    rows = [
        entity(
            quote,
            kind="ticker",
            unresolved_text="Mechel",
            sector_code=None,
            signal_type=signal,
            measure=signal,
            direction=1,
        )
        for quote, signal in zip(quotes, ["forecast", "guidance", "positioning"], strict=True)
    ]
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, " ".join(quotes))
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), schema_version="v4", raw_payload=output(*rows)
        )
        assert [row["view_call"] for row in ann.data["annotation"]["entities"]] == [
            "forecast",
            "forecast",
            "positioning",
        ]
