"""Fake-backed trial-5 regression cases."""

import json
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from mi.annotation import prompts, store
from mi.annotation.validation import canonical_measure, validate_annotation_v2
from tests.annotation.test_q11a_store_db import entity, output


@pytest.mark.parametrize(
    "measure",
    ["CPI inflation", "annual inflation", "inflation rate", "inflation, year on year", "инфляция"],
)
def test_inflation_measures(measure):
    assert canonical_measure(measure) == canonical_measure("CPI")
    assert canonical_measure("monthly inflation") != canonical_measure(measure)


def test_allocation_and_dividend_measures():
    assert canonical_measure("allocation (rates)") == canonical_measure("allocation")
    assert canonical_measure("dividends") == canonical_measure("dividend")


@pytest.mark.parametrize(
    ("target_id", "measure", "quote", "expected"),
    [
        ("RU.GOVT_YIELD.10Y", "issuance", "OFZ issuance", None),
        ("US.GOVT_YIELD.10Y", "allocation", "Overweight US rates", None),
        ("RU.GOVT_YIELD.10Y", "yield", "доходность 10-летних ОФЗ выросла", "RU.GOVT_YIELD.10Y"),
        ("CMDTY.BRENT", "price", "OIL JUN rose", None),
        ("CMDTY.BRENT", "price", "Brent rose", "CMDTY.BRENT"),
        ("TEST.ISSUER", "bond issuance", "Company bond issuance", None),
        ("TEST.ISSUER", "issuance", "Company placed its bonds", None),
    ],
)
def test_benchmark_and_debt_identity(monkeypatch, target_id, measure, quote, expected):
    target = SimpleNamespace(id=target_id, kind="macro")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="macro",
        canonical_id=target_id,
        unresolved_text="Company",
        measure=measure,
        evidence_quote=quote,
        sector_code=None,
    )
    notes = []
    actual, _ = store._resolve_entity_with_lookup(None, row, as_of=None, cache={}, notes=notes)
    assert actual == expected
    if expected is None and (".GOVT_YIELD." in target_id or target_id.startswith("CMDTY.")):
        assert any(n["reason"] == "unsupported_benchmark" for n in notes)


def test_neutral_confidence_and_heading():
    quote = "USD: Neutral"
    raw = output(
        entity(
            quote,
            kind="fx",
            unresolved_text=quote,
            sector_code=None,
            signal_type="positioning",
            measure="allocation",
            direction=0,
            confidence=0.8,
        )
    )
    outcome = validate_annotation_v2(raw, quote, schema_version="v4")
    assert outcome.payload.entities[0].unresolved_text == "USD"
    assert outcome.payload.entities[0].confidence < 0.5


def test_prompt_version():
    assert prompts.CURRENT_ANNOTATION_CONTRACT.version == "v5.4"
    assert any(c.version == "v5.1" for c in prompts.ANNOTATION_CONTRACTS)


def test_allocation_sign_mismatch_is_repairable():
    from uuid import uuid4

    from mi.annotation import runner
    from mi.db.models import Document

    quote = "We are overweight US rates."
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text="US rates",
            sector_code=None,
            signal_type="positioning",
            measure="allocation",
            direction=-1,
        )
    )
    outcome = validate_annotation_v2(raw, quote, schema_version="v4")
    assert outcome.dropped[0]["reason"] == "allocation_sign_mismatch"
    doc = Document(id=uuid4(), clean_text=quote)
    fixes = runner._failing_quotes([doc], {str(doc.id): raw}, "v4")[str(doc.id)]
    assert fixes[0]["reason"] == "allocation_sign_mismatch"
    assert fixes[0]["direction"] == -1


def test_government_yield_tenor_and_conflicting_measure(monkeypatch):
    target = SimpleNamespace(id="RU.GOVT_YIELD.3M", kind="rate")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="rate",
        canonical_id=target.id,
        unresolved_text="OFZ",
        measure="yield",
        evidence_quote="3-month OFZ yield rose",
        sector_code=None,
    )
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] == target.id
    target.id = "RU.GOVT_YIELD.10Y"
    row.canonical_id = target.id
    row.measure = "allocation"
    row.evidence_quote = "10-year gilt yield rose; allocation is overweight"
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] is None


def test_actual_level_requires_comparator_and_reask():
    from uuid import uuid4

    from mi.annotation import runner
    from mi.db.models import Document

    quote = "Инфляция достигла отметки 7%."
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text="Инфляция",
            sector_code=None,
            signal_type="actual",
            measure="CPI",
            direction=1,
        )
    )
    outcome = validate_annotation_v2(raw, quote, schema_version="v4")
    assert outcome.dropped[0]["reason"] == "actual_without_comparator"
    doc = Document(id=uuid4(), clean_text=quote)
    fixes = runner._failing_quotes([doc], {str(doc.id): raw}, "v4")[str(doc.id)]
    assert fixes[0]["reason"] == "actual_without_comparator"


def test_actual_macro_magnitude_and_horizon():
    quote = "CPI inflation rose from 5% to 7%."
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text="CPI",
            sector_code=None,
            signal_type="actual",
            measure="CPI",
            direction=1,
            magnitude=3,
            expected_horizon="months",
        )
    )
    outcome = validate_annotation_v2(raw, quote, schema_version="v4")
    row = outcome.payload.entities[0]
    assert row.magnitude <= 1
    assert row.expected_horizon == "unspecified"


def test_actual_quote_must_name_target_and_price_move():
    text = "Acme doubled its bond program. Other shares rose."
    for quote in ("Acme doubled its bond program.",):
        raw = output(
            entity(
                quote,
                kind="ticker",
                unresolved_text="Acme",
                sector_code=None,
                signal_type="actual",
                measure="share price",
                direction=1,
            )
        )
        outcome = validate_annotation_v2(raw, text, schema_version="v4")
        assert outcome.dropped[0]["reason"] == "actual_without_comparator"


def test_invalid_heading_reask_has_context_and_anchored_candidate():
    from uuid import uuid4

    from mi.annotation import runner
    from mi.db.models import Document

    quote = "RMB: Overweight"
    raw = output(
        entity(
            quote,
            kind="fx",
            unresolved_text=quote,
            sector_code=None,
            signal_type="positioning",
            measure="allocation",
            direction=-1,
        )
    )
    doc = Document(id=uuid4(), clean_text=quote)
    fix = runner._failing_quotes([doc], {str(doc.id): raw}, "v4")[str(doc.id)][0]
    assert fix["reason"] == "invalid_target_name"
    assert fix["signal_type"] == "positioning"
    assert fix["measure"] == "allocation" and fix["direction"] == -1
    assert "RMB" in fix["candidate_names"]


def test_unsupported_benchmark_cannot_fall_through_during_backfill(monkeypatch):
    benchmark = SimpleNamespace(id="CMDTY.BRENT", kind="commodity")
    generic = SimpleNamespace(id="OTHER", kind="commodity")
    monkeypatch.setattr(
        store,
        "_resolve_target_by_kind",
        lambda lookup, candidate, **kw: (benchmark if candidate == "CMDTY.BRENT" else generic, ()),
    )
    row = SimpleNamespace(
        kind="commodity",
        canonical_id="CMDTY.BRENT",
        unresolved_text="Oil",
        measure="price",
        evidence_quote="Oil rose",
        sector_code=None,
    )
    assert (
        store._resolve_entity_with_lookup(None, row, as_of=None, cache={}, retry_incompatible=True)[
            0
        ]
        is None
    )


def test_yield_binds_its_tenor_alongside_other_maturities(monkeypatch):
    target = SimpleNamespace(id="GB.GOVT_YIELD.10Y", kind="yield")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    for quote in ("10-year yield and 5-year yield rose", "10-year yield and long-end yields rose"):
        row = SimpleNamespace(
            kind="rate",
            canonical_id=target.id,
            unresolved_text="gilts",
            measure="yield",
            evidence_quote=quote,
            sector_code=None,
        )
        assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] == target.id


def test_bond_program_size_is_not_equity_or_yield_direction():
    quote = "Acme increased the volume of its bond program."
    for kind in ("ticker", "rate"):
        raw = output(
            entity(
                quote,
                kind=kind,
                unresolved_text="Acme",
                sector_code=None,
                signal_type="actual",
                measure="price" if kind == "ticker" else "yield",
                direction=1,
            )
        )
        outcome = validate_annotation_v2(raw, quote, schema_version="v4")
        assert outcome.dropped[0]["reason"] == "actual_without_comparator"


def test_positioning_sign_checked_when_measure_is_rates():
    quote = "We are overweight rates."
    raw = output(
        entity(
            quote,
            kind="rate",
            unresolved_text="rates",
            sector_code=None,
            signal_type="positioning",
            measure="rates",
            direction=-1,
        )
    )
    outcome = validate_annotation_v2(raw, quote, schema_version="v4")
    assert outcome.dropped[0]["reason"] == "allocation_sign_mismatch"


@pytest.mark.parametrize(
    "quote",
    [
        "Acme traded at $10; Beta shares rose.",
        "Acme traded at $10, and Beta shares rose.",
        "Acme traded at $10, with Beta shares higher than yesterday.",
        "Acme sales rose as the shares traded at $10.",
        "Sales at Acme rose as the shares traded at $10.",
        "Acme doubled its bond program while its shares traded at $10.",
        "We expect Acme shares to rise from $8 to $10.",
        "The market priced in a move in Acme shares from $8 to $10.",
        "If the deal closes, Acme shares could be higher than $10.",
        "Acme traded at $10, while Beta traded at $20 versus $18.",
        "Acme shares were $10 versus $8 expected.",
    ],
)
def test_actual_evidence_must_describe_realized_target_measure(quote):
    raw = output(
        entity(
            quote,
            kind="ticker",
            unresolved_text="Acme",
            sector_code=None,
            measure="share price",
            signal_type="actual",
            direction=1,
        )
    )
    outcome = validate_annotation_v2(raw, quote, schema_version="v4")
    assert [drop["reason"] for drop in outcome.dropped] == ["actual_without_comparator"]


@pytest.mark.parametrize(
    ("quote", "name", "measure", "direction"),
    [
        ("Acme shares were at $10, versus $8 last month.", "Acme", "share price", 1),
        ("Акции «Сбера» стоили 250 руб. против 270 руб. накануне.", "Сбера", "цена акций", -1),
        ("Банк России повысил ключевую ставку с 15% до 16%.", "Банк России", "policy rate", 1),
        ("The Fed announced a cut to its policy rate.", "Fed", "policy rate", -1),
        ("The Fed cut its rate after markets priced in a hold.", "Fed", "policy rate", -1),
        ("The Fed cut its policy rate.", "policy rate", "policy rate", -1),
        ("Acme shares closed higher.", "Acme", "share price", 1),
        ("Inflation came in at 5% compared with 6% a year earlier.", "Inflation", "CPI", -1),
        (
            "Acme's GAAP earnings for Q2 were $8 versus $10 a year earlier.",
            "Acme",
            "net income",
            -1,
        ),
        ("Снизилась чистая прибыль ВТБ за первое полугодие 2025 года.", "ВТБ", "net income", -1),
        ("In line with expectations, the ECB cut its policy rate.", "ECB", "policy rate", -1),
        ("Contrary to market forecasts, the Fed cut rates.", "Fed", "policy rate", -1),
    ],
)
def test_actual_english_and_russian_comparators_and_enacted_actions(
    quote, name, measure, direction
):
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text=name,
            sector_code=None,
            measure=measure,
            signal_type="actual",
            direction=direction,
        )
    )
    outcome = validate_annotation_v2(raw, quote, schema_version="v4")
    assert outcome.kept_indexes == [0], outcome.dropped


@pytest.mark.parametrize(
    ("quote", "name", "measure", "period", "magnitude"),
    [
        ("CPI rose 3% in the third quarter of 2025.", "CPI", "CPI", "third quarter of 2025", 1),
        ("Credit growth increased to 12% in Q1.", "Credit growth", "credit growth", "Q1", 1),
        ("Инфляция выросла на 2% за III квартал.", "Инфляция", "инфляция", "III квартал", 1),
        ("CPI rose in September, pushing bond yields higher.", "CPI", "CPI", "September", 3),
        ("October CPI rose 3%.", "CPI", "CPI", "October", 1),
    ],
)
def test_actual_preserves_reporting_period_and_caps_unlinked_macro(
    quote, name, measure, period, magnitude
):
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text=name,
            sector_code=None,
            measure=measure,
            signal_type="actual",
            magnitude=3,
            expected_horizon="months",
            direction=1,
        )
    )
    outcome = validate_annotation_v2(raw, quote, schema_version="v4")
    (row,) = outcome.payload.entities
    assert row.expected_horizon == "unspecified"
    assert row.measure == f"{measure} ({period})"
    assert row.magnitude == magnitude


@pytest.mark.parametrize(
    ("heading", "direction"),
    [("USD: Нейтральная позиция", 0), ("RMB: Покупка", 1), ("USD: Ниже рынка", -1)],
)
def test_heading_normalization_resolves_anchored_name(heading, direction):
    name = heading.split(":")[0]
    raw = output(
        entity(
            heading,
            kind="fx",
            unresolved_text=heading,
            canonical_id="JPY",
            sector_code=None,
            measure="allocation",
            signal_type="positioning",
            direction=direction,
            confidence=0.9,
        )
    )

    def resolve(_index, row):
        assert row.unresolved_text == name
        assert row.canonical_id is None
        return row.unresolved_text

    outcome = validate_annotation_v2(
        raw, heading, schema_version="v4", resolve_signal_target=resolve
    )
    (row,) = outcome.payload.entities
    assert row.unresolved_text == name and row.direction == direction
    if direction == 0:
        assert row.confidence < 0.5


def test_neutral_heading_rejects_disagreeing_direction_after_surface_repair():
    raw = output(
        entity(
            "USD: Нейтральная позиция",
            kind="fx",
            unresolved_text="USD",
            sector_code=None,
            measure="allocation",
            signal_type="positioning",
            direction=1,
        )
    )
    outcome = validate_annotation_v2(raw, raw["entities"][0]["evidence_quote"], schema_version="v4")
    assert [drop["reason"] for drop in outcome.dropped] == ["allocation_sign_mismatch"]


def test_current_prompt_one_issuer_per_row_and_preserves_prior_contracts():
    prompt = prompts.CURRENT_ANNOTATION_CONTRACT.prompt
    assert "each instrument and issuer in its own row" in prompt
    assert "never combine issuers" in prompt
    assert "remaining_explicit_allocations" in prompt
    assert len({c.template_sha for c in prompts.ANNOTATION_CONTRACTS[:4]}) == 4


@pytest.mark.parametrize(
    ("name", "direction", "accepted"),
    [
        ("US rates", 1, True),
        ("US rates", -1, False),
        ("European rates", -1, True),
    ],
)
def test_allocation_sign_follows_named_rates_in_mixed_call(name, direction, accepted):
    quote = "We are overweight US rates and underweight European rates."
    outcome = validate_annotation_v2(
        output(
            entity(
                quote,
                kind="rate",
                unresolved_text=name,
                sector_code=None,
                signal_type="positioning",
                measure="allocation (rates)",
                direction=direction,
            )
        ),
        quote,
        schema_version="v4",
    )
    assert [drop["reason"] for drop in outcome.dropped] == (
        [] if accepted else ["allocation_sign_mismatch"]
    )


def test_repaired_heading_quote_must_name_same_target():
    quote = "USD: Underweight"
    outcome = validate_annotation_v2(
        output(
            entity(
                quote,
                kind="fx",
                unresolved_text="RMB",
                sector_code=None,
                signal_type="positioning",
                measure="allocation",
                direction=-1,
            )
        ),
        f"RMB: Overweight\n{quote}",
        schema_version="v4",
    )
    assert [drop["reason"] for drop in outcome.dropped] == ["heading_target_mismatch"]


@pytest.mark.parametrize(
    ("target_id", "quote"),
    [
        ("RU.GOVT_YIELD.10Y", "В 2025 году доходность 10-летних ОФЗ выросла до 16%."),
        ("RU.GOVT_YIELD.10Y", "Доходность 10-летних ОФЗ выросла до максимума за 2 года."),
        ("RU.GOVT_YIELD.10Y", "Over the next 6 months, 10-year OFZ yields should fall."),
        ("RU.GOVT_YIELD.10Y", "2-year and 10-year OFZ yields rose 5 bps."),
        ("RU.GOVT_YIELD.3M", "Доходность 3-месячных ОФЗ выросла."),
        ("RU.GOVT_YIELD.10Y", "OFZ10Y yield rose 10 bps."),
        ("RU.GOVT_YIELD.10Y", "Доходность десятилетних ОФЗ выросла до 16%."),
        ("RU.GOVT_YIELD.5Y", "Доходность пятилетних ОФЗ выросла на 5 б.п."),
        ("RU.GOVT_YIELD.2Y", "Доходность двухлетних ОФЗ снизилась."),
        ("RU.GOVT_YIELD.3Y", "Доходность трехлетних ОФЗ снизилась."),
        ("RU.GOVT_YIELD.3M", "Доходность трёхмесячных ОФЗ выросла."),
        ("RU.GOVT_YIELD.15Y", "Доходность пятнадцатилетних ОФЗ выросла."),
        ("RU.GOVT_YIELD.10Y", "Доходности 2-летних и 10-летних ОФЗ выросли."),
        ("GB.GOVT_YIELD.10Y", "The 10-year gilt yield hit a 2-year high."),
        ("GB.GOVT_YIELD.10Y", "Ten-year gilt yields fell, then 10-year yields rose."),
        ("GB.GOVT_YIELD.10Y", "The yield on the 10-year UK government bonds rose."),
        ("GB.GOVT_YIELD.10Y", "In the short term, 10-year sterling gilt yields should rise."),
        ("RU.GOVT_YIELD.10Y", "10-year OFZ fell to their lowest level in two years."),
        ("US.GOVT_YIELD.10Y", "Yields on U.S. 10-year Treasuries rose."),
        ("CMDTY.GOLD", "Цены на золото выросли на 2%."),
        ("CMDTY.COPPER", "Цены на медь снизились."),
        ("CMDTY.SILVER", "Цены на серебро выросли."),
        ("CMDTY.BRENT", "Нефть марки Брент подорожала."),
        ("CMDTY.NATGAS", "Цены на природный газ выросли на 5%."),
        ("CMDTY.NATGAS", "Стоимость газа выросла на 5%."),
    ],
)
def test_advisor_benchmark_positives(monkeypatch, target_id, quote):
    target = SimpleNamespace(id=target_id, kind="macro")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="macro",
        canonical_id=target_id,
        unresolved_text="x",
        measure="yield" if "GOVT_YIELD" in target_id else "price",
        evidence_quote=quote,
        sector_code=None,
    )
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] == target_id


@pytest.mark.db
def test_advisor_russian_yield_registry_aliases(fresh_engine):
    from sqlalchemy.orm import Session

    from mi.extraction.contracts import AnnotationEntityPayloadV4
    from mi.registry.loader import load_registry

    load_registry(fresh_engine)
    with Session(fresh_engine) as session:
        for surface, tenor in [
            ("ОФЗ 3 месяца", "3M"),
            ("ОФЗ 1 год", "1Y"),
            ("ОФЗ 2 года", "2Y"),
            ("ОФЗ 3 года", "3Y"),
            ("ОФЗ 5 лет", "5Y"),
            ("ОФЗ 10 лет", "10Y"),
            ("ОФЗ 15 лет", "15Y"),
            ("Индикативная доходность 10-ти летних ОФЗ", "10Y"),
        ]:
            quote = (
                f"{surface} выросла."
                if surface.startswith("Индикативная")
                else (f"Доходность {surface} выросла.")
            )
            row = AnnotationEntityPayloadV4.model_validate(
                entity(
                    quote,
                    kind="rate",
                    sector_code=None,
                    unresolved_text=surface,
                    measure="yield",
                    signal_type="actual",
                )
            )
            assert store.resolve_annotation_entity_target(session, row) == (
                f"RU.GOVT_YIELD.{tenor}",
                surface,
            )


@pytest.mark.parametrize(
    ("target_id", "measure", "quote", "binds"),
    [
        ("GB.GOVT_YIELD.10Y", "yield", "10-year gilt yield and 5-year gilt yield rose.", True),
        (
            "GB.GOVT_YIELD.10Y",
            "yield",
            "2-year gilt yields rose while 10-year gilt yield fell.",
            True,
        ),
        ("GB.GOVT_YIELD.10Y", "yield", "Ten-year yield and five-year yield rose.", True),
        (
            "GB.GOVT_YIELD.10Y",
            "yield",
            "Ten-year gilt yields fell and four-year yields rose.",
            True,
        ),
        (
            "GB.GOVT_YIELD.10Y",
            "yield",
            "Ten-year gilt yields fell; twenty-five-year yields rose.",
            True,
        ),
        ("RU.GOVT_YIELD.5Y", "yield", "Twenty-five-year OFZ yields rose.", False),
        (
            "GB.GOVT_YIELD.10Y",
            "yield",
            "10-year gilt yields fell; the 4-year benchmark rate rose.",
            True,
        ),
        ("GB.GOVT_YIELD.10Y", "10Y yield", "2-year gilt yields rose.", False),
        ("GB.GOVT_YIELD.10Y", "yield", "Yields rose to a ten-year high.", False),
        ("GB.GOVT_YIELD.10Y", "yield", "Gilt yields rose over the last ten years.", False),
        (
            "GB.GOVT_YIELD.10Y",
            "yield",
            "Over the next ten years, 2-year gilt yields may fall.",
            False,
        ),
        ("GB.GOVT_YIELD.10Y", "yield", "Ten-year returns rose as gilt yields fell.", False),
        (
            "RU.GOVT_YIELD.10Y",
            "yield",
            "Доходности 10-летних ОФЗ и доходности 5-летних ОФЗ выросли.",
            True,
        ),
        (
            "RU.GOVT_YIELD.10Y",
            "yield",
            "Доходность ОФЗ 2 года упала, а доходность ОФЗ 10 лет выросла.",
            True,
        ),
        ("RU.GOVT_YIELD.10Y", "yield", "Доходность ОФЗ выросла до максимума за 10 лет.", False),
        ("CMDTY.NATGAS", "price", "Цены на газойль выросли.", False),
    ],
)
def test_advisor_benchmark_requires_tenor_on_the_yield_phrase(target_id, measure, quote, binds):
    def lookup(candidate, kind, as_of):
        assert candidate == target_id
        return SimpleNamespace(id=target_id, kind=kind), ()

    row = SimpleNamespace(
        kind="rate",
        canonical_id=target_id,
        unresolved_text="Benchmark",
        measure=measure,
        evidence_quote=quote,
    )
    notes = []
    result = store._resolve_entity_with_lookup(
        lookup, row, as_of=None, cache={}, notes=notes, retry_incompatible=True
    )
    assert result == (target_id if binds else None, "Benchmark")
    assert notes == ([] if binds else [{"reason": "unsupported_benchmark", "target_id": target_id}])


@pytest.mark.parametrize(
    ("measure", "expected"),
    [
        ("revenue (Q3)", "revenue"),
        ("выручка (Q3)", "revenue"),
        ("IFRS revenue", "revenue"),
        ("IFRS net profit", "net income"),
        ("dividend per share", "dividend"),
        ("consumer prices", "cpi"),
        ("потребительские цены", "cpi"),
    ],
)
def test_advisor_composite_measures(measure, expected):
    assert canonical_measure(measure) == expected


@pytest.mark.parametrize(
    ("quote", "name", "measure"),
    [
        ("Выручка Сбербанка в III квартале выросла на 15%.", "Сбербанка", "revenue"),
        ("Чистая прибыль ВТБ по МСФО выросла на 10%.", "ВТБ", "net income"),
        ("US CPI inflation in October rose 0.3%.", "CPI inflation", "CPI"),
        ("10-year US Treasury yields rose 5 bps.", "US", "yield"),
        (
            "Как и ожидалось, Банк России повысил ключевую ставку до 21%.",
            "Банк России",
            "policy rate",
        ),
        ("Despite expectations of a hold, the Fed hiked its policy rate.", "Fed", "policy rate"),
        ("Выручка Сбербанка в III квартале 2025 года выросла на 15%.", "Сбербанка", "revenue"),
        ("Выручка Сбербанка за III квартал выросла на 15%.", "Сбербанка", "revenue"),
        ("Выручка Сбербанка по итогам 2024 года выросла на 15%.", "Сбербанка", "revenue"),
        ("Чистая прибыль ВТБ по РСБУ выросла на 10%.", "ВТБ", "net income"),
        ("US CPI inflation in October 2025 rose 0.3%.", "CPI inflation", "CPI"),
        ("US CPI inflation for October rose 0.3%.", "CPI inflation", "CPI"),
        ("Acme revenue in Q3 rose 15%.", "Acme", "revenue"),
        ("Acme revenue, for the third quarter of 2025, rose 15%.", "Acme", "revenue"),
        ("10-year UK gilt yields rose 5 bps.", "UK", "yield"),
        ("10-year German Bund yields rose 5 bps.", "German", "yield"),
        ("Выросла выручка Сбербанка на 15%.", "Сбербанка", "revenue"),
        ("Выросла на 12,5% выручка Сбербанка.", "Сбербанка", "revenue"),
        ("As expected, the Fed hiked its policy rate.", "Fed", "policy rate"),
        (
            "Вопреки ожиданиям рынка, Банк России повысил ключевую ставку до 21%.",
            "Банк России",
            "policy rate",
        ),
        ("Согласно прогнозу аналитиков, выросла выручка Сбербанка.", "Сбербанка", "revenue"),
    ],
)
def test_advisor_grounded_actual(quote, name, measure):
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text=name,
            sector_code=None,
            signal_type="actual",
            measure=measure,
            direction=1,
        )
    )
    result = validate_annotation_v2(raw, quote, schema_version="v4")
    assert result.kept_indexes == [0], result.dropped


@pytest.mark.parametrize(
    ("quote", "name", "measure", "reason"),
    [
        (
            "According to analyst forecasts, the Fed will hike next month.",
            "Fed",
            "policy rate",
            "actual_without_comparator",
        ),
        (
            "Contrary to expectations, the Fed held its policy rate at 5%.",
            "Fed",
            "policy rate",
            "actual_without_comparator",
        ),
        (
            "Acme's IFRS revenue for Q4 was $10 versus $8 expected.",
            "Acme",
            "revenue",
            "actual_without_comparator",
        ),
        (
            "Acme revenue in Q3 was $8, while Beta's rose.",
            "Acme",
            "revenue",
            "actual_without_comparator",
        ),
        (
            "Выросла выручка Сбербанка по МСФО на 15%.",
            "Сбербанка",
            "share price",
            "actual_without_comparator",
        ),
        (
            "Вопреки ожиданиям рынка, выручка ВТБ может вырасти.",
            "ВТБ",
            "revenue",
            "actual_without_comparator",
        ),
        ("Снизилась выручка Сбербанка.", "Сбербанка", "revenue", "actual_sign_mismatch"),
    ],
)
def test_advisor_actual_qualifiers_require_matching_realized_move(quote, name, measure, reason):
    raw = output(
        entity(
            quote,
            unresolved_text=name,
            sector_code=None,
            measure=measure,
            signal_type="actual",
            direction=1,
        )
    )
    result = validate_annotation_v2(raw, quote, schema_version="v4")
    assert [drop["reason"] for drop in result.dropped] == [reason]


@pytest.mark.parametrize(
    ("quote", "name"),
    [
        (
            "US equities are overweight, while European equities are underweight.",
            "European equities",
        ),
        ("US rates: Overweight; European rates: Underweight", "European rates"),
        ("По акциям США перевес, а по акциям Европы — недовес.", "акциям Европы"),
        ("US equities are overweight, and European equities are underweight.", "European equities"),
        ("US rates are overweight and European rates are underweight.", "European rates"),
        ("US rates: Overweight, European rates: Underweight", "European rates"),
        ("По акциям США сохраняем перевес, тогда как по акциям Европы — недовес.", "акциям Европы"),
        ("По акциям США перевес и по акциям Европы недовес.", "акциям Европы"),
        ("US rates are overweight, and European and Japanese rates are underweight.", "European"),
        ("We are overweight US, European and Japanese rates and underweight UK rates.", "UK rates"),
    ],
)
@pytest.mark.parametrize("direction", [-1, 1])
def test_advisor_target_before_allocation_stance(quote, name, direction):
    raw = output(
        entity(
            quote,
            kind="rate",
            unresolved_text=name,
            sector_code=None,
            signal_type="positioning",
            measure="allocation",
            direction=direction,
        )
    )
    result = validate_annotation_v2(raw, quote, schema_version="v4")
    if direction == -1:
        assert result.kept_indexes == [0], result.dropped
    else:
        assert [drop["reason"] for drop in result.dropped] == ["allocation_sign_mismatch"]


@pytest.mark.parametrize("region", ["US", "EU"])
@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("equities", "rates"),
        ("Treasuries", "credit"),
        ("gilts", "corporate bonds"),
        ("Bunds", "investment-grade bonds"),
        ("ОФЗ", "корпоративные облигации"),
    ],
)
def test_advisor_allocation_asset_classes_do_not_collide(region, resolved, first, second):
    quote = f"We are overweight {region} {first}. We are neutral {region} {second}."
    rows = [
        entity(
            quote,
            kind="index" if asset == "equities" else "rate",
            unresolved_text=region,
            label_en=f"{region} {asset}",
            sector_code=None,
            signal_type="positioning",
            measure=f"allocation ({asset})" if asset in {"equities", "rates"} else "allocation",
            direction=direction,
        )
        for asset, direction in [
            (first, 1),
            (second, 0),
        ]
    ]
    raw = output(*rows)
    result = validate_annotation_v2(
        raw,
        quote,
        schema_version="v4",
        resolve_signal_target=(lambda *_: region) if resolved else None,
    )
    assert result.kept_indexes == [0, 1], result.dropped


def test_advisor_allocation_asset_class_preserves_single_security_dedup():
    quote = "We are overweight Acme shares. We are overweight Acme equity."
    raw = output(
        *[
            entity(
                quote,
                kind="ticker",
                unresolved_text="Acme",
                label_en=label,
                direction=1,
                sector_code=None,
                signal_type="positioning",
                measure="allocation",
            )
            for label in ("Acme shares", "Acme corporate bonds")
        ]
    )
    result = validate_annotation_v2(
        raw, quote, schema_version="v4", resolve_signal_target=lambda *_: "EQ.TEST.ACME"
    )
    assert result.kept_indexes == [0]
    assert [drop["reason"] for drop in result.dropped] == ["duplicate_signal"]


@pytest.mark.parametrize("joiner", [". We are", ", while we are", " and"])
def test_advisor_allocation_overflow_across_asset_classes(joiner):
    from uuid import uuid4

    from mi.annotation import runner
    from mi.db.models import Document

    quote = f"We are overweight US equities{joiner} neutral US rates."
    commodities = "We are overweight US commodities."
    other = [
        f"{name}: Overweight"
        for name in ["AUD", "BRL", "CAD", "CHF", "CLP", "COP", "CZK", "GBP", "HUF", "IDR"]
    ]
    text = "\n".join([quote, commodities, *other])

    def allocation(name, quote, kind, label, direction, measure="allocation"):
        return entity(
            quote,
            unresolved_text=name,
            kind=kind,
            label_en=label,
            direction=direction,
            measure=measure,
            signal_type="positioning",
            sector_code=None,
        )

    primary = [
        allocation("US", quote, "index", "US equities", 1),
        allocation("US", commodities, "commodity", "US commodities", 1),
    ]
    primary += [allocation(q.split(":")[0], q, "fx", q.split(":")[0], 1) for q in other]
    extra = allocation("US", quote, "rate", "US rates", 0, "allocation (rates)")
    remainder = {"unresolved_text": "US", "evidence_quote": quote, "direction": 0}
    raw = json.loads(
        json.dumps(
            output(
                *primary,
                remaining_explicit_allocations=[
                    {**remainder, "direction": 1},
                    {**remainder, "direction": -1},
                    remainder,
                ],
            )
        )
    )
    Draft202012Validator(prompts.ANNOTATION_SCHEMA_V52).validate(raw)
    pending = runner._remaining_allocations(raw, text)
    assert pending == [remainder]
    doc = Document(id=uuid4(), clean_text=text)
    request = SimpleNamespace(meta={"allocation_remaining": pending})
    reply = json.loads(json.dumps({"allocation_entities": [extra]}))
    _, reask_schema = runner.reask_contract("v4")
    Draft202012Validator(reask_schema).validate(reply)
    records = runner.reask_records([(doc, request)], {str(doc.id): reply})
    overflow = records[str(doc.id)]["allocation_overflow"]
    assert overflow["entities"] == [extra]
    assert overflow["rejected"] == 0


def test_advisor_qualified_overflow_reask():
    from uuid import uuid4

    from mi.annotation import runner
    from mi.db.models import Document

    quote = "We are neutral US rates."
    row = {
        "unresolved_text": "US",
        "evidence_quote": quote,
        "direction": 0,
        "kind": "rate",
        "label_en": "US rates",
        "measure": "allocation (rates)",
        "signal_type": "positioning",
    }
    pending = [{key: row[key] for key in ("unresolved_text", "evidence_quote", "direction")}]
    doc = Document(id=uuid4(), clean_text=quote)
    request = SimpleNamespace(meta={"allocation_remaining": pending})
    overflow = runner.reask_records(
        [(doc, request)], {str(doc.id): {"allocation_entities": [row]}}
    )[str(doc.id)]["allocation_overflow"]
    assert overflow["entities"] == [row]
    assert overflow["rejected"] == 0
