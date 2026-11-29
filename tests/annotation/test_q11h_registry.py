"""Registry coverage for trial 4."""

import pytest
from sqlalchemy.orm import Session

from mi.annotation import prompts
from mi.annotation.store import resolve_annotation_entity_target
from mi.extraction.contracts import AnnotationEntityPayloadV4
from mi.registry.loader import load_registry
from tests.annotation.test_q11a_store_db import entity


def test_prompt_registry_contains_macro_and_currency_ids():
    ids = prompts._registry_prompt_ids()
    for target in ("AUD", "CNY", "EUR", "GBP", "JPY", "RUB", "USD", "RU.CPI.MOM"):
        assert target in ids


@pytest.mark.db
@pytest.mark.parametrize(
    ("surface", "kind", "expected"),
    [
        ("RMB", "fx", "CNY"),
        ("the yen", "fx", "JPY"),
        ("yen", "fx", "JPY"),
        ("Gilt", "rate", "GB.GOVT_YIELD.10Y"),
        ("Gilts", "rate", "GB.GOVT_YIELD.10Y"),
        ("ГК Самолет", "ticker", "EQ.MOEX.SMLT"),
        ("Самолет", "ticker", "EQ.MOEX.SMLT"),
    ],
)
def test_verified_aliases(fresh_engine, surface, kind, expected):
    load_registry(fresh_engine)
    quote = f"10-year {surface} yield rose." if kind == "rate" else surface
    raw = entity(
        quote,
        kind=kind,
        unresolved_text=surface,
        sector_code=None,
        signal_type="actual",
        measure="yield" if kind == "rate" else "price",
    )
    row = AnnotationEntityPayloadV4.model_validate(raw)
    with Session(fresh_engine) as session:
        assert resolve_annotation_entity_target(session, row)[0] == expected


@pytest.mark.db
def test_gilt_specific_other_tenor_is_not_ten_year(fresh_engine):
    load_registry(fresh_engine)
    raw = entity(
        "Two-year gilt yields rose.",
        kind="rate",
        unresolved_text="gilt",
        sector_code=None,
        signal_type="actual",
        measure="2 year gilt yield",
    )
    with Session(fresh_engine) as session:
        assert (
            resolve_annotation_entity_target(
                session, AnnotationEntityPayloadV4.model_validate(raw)
            )[0]
            is None
        )


@pytest.mark.db
def test_monthly_russian_cpi_uses_measure_and_geography(fresh_engine):
    load_registry(fresh_engine)
    raw = entity(
        "Потребительские цены выросли.",
        kind="macro",
        unresolved_text="Потребительские цены",
        sector_code=None,
        signal_type="actual",
        measure="CPI inflation (MoM)",
        label_en="Russian monthly consumer price inflation",
    )
    from mi.llm.types import Document

    doc = Document(id="1", text="По данным Росстата, потребительские цены выросли.", meta={})
    with Session(fresh_engine) as session:
        row = AnnotationEntityPayloadV4.model_validate(raw)
        assert resolve_annotation_entity_target(session, row)[0] == "RU.CPI.MOM"
        assert resolve_annotation_entity_target(session, row, doc=doc)[0] == "RU.CPI.MOM"


@pytest.mark.db
def test_individual_ofz_issue_remains_unresolved(fresh_engine):
    load_registry(fresh_engine)
    raw = entity(
        "ОФЗ 26238 подешевели.",
        kind="rate",
        unresolved_text="ОФЗ 26238",
        sector_code=None,
        signal_type="actual",
        measure="bond price",
    )
    with Session(fresh_engine) as session:
        assert (
            resolve_annotation_entity_target(
                session, AnnotationEntityPayloadV4.model_validate(raw)
            )[0]
            is None
        )


@pytest.mark.db
@pytest.mark.parametrize(
    ("measure", "quote"),
    [
        ("allocation (rates)", "current front-end yields appear relatively attractive"),
        ("bond price", "Gilt yields rose"),
        ("yield", "6m gilt yields rose"),
        ("yield", "long-dated gilt yields rose"),
    ],
)
def test_gilt_rejects_non_yield_calls_and_non_ten_year_tenors(fresh_engine, measure, quote):
    load_registry(fresh_engine)
    raw = entity(
        quote,
        kind="rate",
        unresolved_text="Gilt",
        sector_code=None,
        signal_type="positioning",
        measure=measure,
    )
    with Session(fresh_engine) as session:
        assert (
            resolve_annotation_entity_target(
                session, AnnotationEntityPayloadV4.model_validate(raw)
            )[0]
            is None
        )
