"""Instrument and FX resolution regressions from trial 4."""

import pytest
from sqlalchemy.orm import Session

from mi.annotation.store import ingest_annotation_attempt, list_annotation_entities
from mi.registry.loader import load_registry
from tests.annotation.test_q11a_store_db import entity, make_doc, output, seat


@pytest.mark.db
@pytest.mark.parametrize(
    ("surface", "target", "quote", "measure"),
    [
        (
            "РусГидро",
            "EQ.MOEX.HYDR",
            "Рекомендуем к покупке облигации РусГидро.",
            "bond allocation",
        ),
        ("Акрона", "EQ.MOEX.AKRN", "Рекомендуем к покупке облигации Акрона.", "allocation"),
        ("ДОМ.РФ", "EQ.MOEX.DOMRF", "ДОМ.РФ продаст ипотечные облигации.", "bond issuance"),
    ],
)
def test_bond_rows_never_resolve_to_equity(fresh_engine, surface, target, quote, measure):
    load_registry(fresh_engine)
    raw = output(
        entity(
            quote,
            kind="ticker",
            unresolved_text=surface,
            canonical_id=target,
            sector_code=None,
            signal_type="positioning",
            measure=measure,
            direction=-1 if measure == "bond issuance" else 1,
        )
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, quote)
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), schema_version="v4", raw_payload=raw
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        assert row.target_id is None
        assert any(n["reason"] == "incompatible_target" for n in ann.data["validation"]["notes"])


@pytest.mark.db
@pytest.mark.parametrize(
    ("surface", "quote", "target", "expected"),
    [
        ("рубля", "Возможно ослабление рубля.", "FX.USDRUB", None),
        ("ослаблению рубля", "Возможно ослаблению рубля.", None, "RUB"),
        ("доллара", "Курс доллара к рублю вырастет.", "FX.USDRUB", "FX.USDRUB"),
        ("yen", "The dollar against the yen will rise.", "FX.USDJPY", "FX.USDJPY"),
    ],
)
def test_fx_requires_both_legs_in_row(fresh_engine, surface, quote, target, expected):
    load_registry(fresh_engine)
    raw = output(
        entity(
            quote,
            kind="fx",
            unresolved_text=surface,
            canonical_id=target,
            sector_code=None,
            signal_type="forecast",
            measure="exchange rate",
        )
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, quote)
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), schema_version="v4", raw_payload=raw
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        assert row.target_id == expected


@pytest.mark.db
def test_re_resolve_clears_pair_to_single_currency_transition(fresh_engine):
    from mi.annotation.backfill import re_resolve
    from mi.db.events import record_event

    load_registry(fresh_engine)
    quote = "Возможно ослабление рубля."
    raw = output(
        entity(
            quote,
            kind="fx",
            unresolved_text="рубля",
            canonical_id="FX.USDRUB",
            sector_code=None,
            signal_type="forecast",
            measure="exchange rate",
            direction=-1,
        )
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, quote)
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), schema_version="v4", raw_payload=raw
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        record_event(
            session,
            "annotation.re_resolved",
            entity_type="annotation_entity",
            entity_id=row.id,
            actor="test",
            payload={"previous_target_id": row.target_id, "target_id": "FX.USDRUB"},
        )
        session.flush()
        row.target_id = "FX.USDRUB"
        session.flush()
        re_resolve(session, apply=True, include_resolved=True)
        assert row.target_id is None
        assert row.direction == -1


@pytest.mark.db
def test_re_resolve_clears_single_to_pair_currency_transition(fresh_engine):
    from mi.annotation.backfill import re_resolve
    from mi.db.events import record_event

    load_registry(fresh_engine)
    quote = "Курс доллара к рублю вырастет."
    raw = output(
        entity(
            quote,
            kind="fx",
            unresolved_text="доллара",
            canonical_id="FX.USDRUB",
            sector_code=None,
            signal_type="forecast",
            measure="exchange rate",
            direction=-1,
        )
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, quote)
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), schema_version="v4", raw_payload=raw
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        record_event(
            session,
            "annotation.re_resolved",
            entity_type="annotation_entity",
            entity_id=row.id,
            actor="test",
            payload={"previous_target_id": row.target_id, "target_id": "RUB"},
        )
        session.flush()
        row.target_id = "RUB"
        session.flush()
        re_resolve(session, apply=True, include_resolved=True)
        assert row.target_id is None
        assert row.direction == -1


@pytest.mark.db
def test_re_resolve_rejected_pair_keeps_unresolved_sign(fresh_engine):
    from mi.annotation.backfill import re_resolve

    load_registry(fresh_engine)
    quote = "Возможно ослабление рубля."
    raw = output(
        entity(
            quote,
            kind="fx",
            unresolved_text="рубля",
            canonical_id="FX.USDRUB",
            sector_code=None,
            signal_type="forecast",
            measure="exchange rate",
            direction=1,
        )
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, quote)
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), schema_version="v4", raw_payload=raw
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        assert (row.target_id, row.direction) == (None, 1)
        assert {"index": 0, "reason": "incompatible_target", "target_id": "FX.USDRUB"} in ann.data[
            "validation"
        ]["notes"]
        re_resolve(session, apply=True)
        assert (row.target_id, row.direction) == (None, 1)


@pytest.mark.db
def test_re_resolve_cpi_context_is_revision_safe(fresh_engine):
    from mi.annotation.backfill import re_resolve

    load_registry(fresh_engine)
    quote = "Потребительские цены выросли."
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text="Потребительские цены",
            canonical_id=None,
            sector_code=None,
            signal_type="actual",
            measure="CPI inflation (MoM)",
            label_en="Monthly consumer prices",
            direction=1,
        )
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, "По данным Росстата. " + quote)
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), schema_version="v4", raw_payload=raw
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        assert row.target_id == "RU.CPI.MOM"
        re_resolve(session, apply=True, include_resolved=True)
        assert row.target_id == "RU.CPI.MOM"
        doc.content_version += 1
        session.flush()
        re_resolve(session, apply=True, include_resolved=True)
        assert row.target_id is None


@pytest.mark.db
def test_re_resolve_guards_canonical_pair_even_if_lookup_returns_currency(
    fresh_engine, monkeypatch
):
    from mi.annotation import backfill

    load_registry(fresh_engine)
    quote = "Возможно ослабление рубля."
    raw = output(
        entity(
            quote,
            kind="fx",
            unresolved_text="рубля",
            canonical_id="FX.USDRUB",
            sector_code=None,
            signal_type="forecast",
            measure="exchange rate",
            direction=1,
        )
    )
    with Session(fresh_engine) as session, session.begin():
        doc = make_doc(session, quote)
        ann = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), schema_version="v4", raw_payload=raw
        )
        (row,) = list_annotation_entities(session, annotation_id=ann.id)
        assert row.target_id is None
        monkeypatch.setattr(
            backfill, "resolve_annotation_entity_target", lambda *a, **kw: ("RUB", "рубля")
        )
        backfill.re_resolve(session, apply=True)
        assert (row.target_id, row.direction) == (None, 1)
