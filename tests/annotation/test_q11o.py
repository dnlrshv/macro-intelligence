import json
from pathlib import Path

import pytest

from mi.annotation import prompts, runner
from mi.annotation.validation import canonical_measure, explicit_allocation


def test_invesco_recall_and_overflow():
    data = json.loads((Path(__file__).parent / "fixtures/q11o_invesco.json").read_text())
    text = data.pop("text")
    assert sum(explicit_allocation(row, text) is not None for row in data["entities"]) == 12
    pending = runner._remaining_allocations(data, text)
    assert {(r["unresolved_text"], r["direction"]) for r in pending} == {
        ("US investment grade", -1),
        ("10-year Treasury", 0),
    }
    assert "a weaker yen" in text
    yen = {
        "unresolved_text": "yen",
        "evidence_quote": "those underlying forces continue to favor\na weaker yen.",
        "direction": -1,
    }
    assert explicit_allocation(yen, text) is not None


@pytest.mark.parametrize(
    ("quote", "name", "sign"),
    [
        ("We still are positive on\nUS rates.", "US", 1),
        ("We have upgraded US rates from neutral to overweight.", "US", 1),
        ("We have downgraded US rates from overweight to neutral.", "US", 0),
        ("We are constructive on US rates.", "US", 1),
        ("We are negative on US rates.", "US", -1),
        ("We are cautious on US rates.", "US", -1),
        ("We stay neutral US rates.", "US", 0),
    ],
)
def test_wrapped_and_revised_stances(quote, name, sign):
    row = {"unresolved_text": name, "evidence_quote": quote, "direction": sign}
    assert explicit_allocation(row, quote) == (name, quote, sign)
    if "from " in quote:
        row["direction"] = 1 if sign == 0 else 0
        assert explicit_allocation(row, quote) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("dividend yield", "dividend yield"),
        ("dividends", "dividend"),
        ("inflation m/m", "cpi mom"),
        ("инфляция мм", "cpi mom"),
        ("month-on-month inflation", "cpi mom"),
        ("annual inflation", "cpi"),
        ("inflation expectations", "inflation expectations"),
        ("US Treasury yield", "bond yield"),
        ("US yield", "bond yield"),
        ("доходность ОФЗ", "bond yield"),
        ("ключевая ставка", "policy rate"),
        ("policy rate", "policy rate"),
        ("oil price", "price"),
        ("price versus benchmark", "price"),
        ("price target", "price target"),
        ("net profit", "net income"),
    ],
)
def test_measure_normalisation(value, expected):
    assert canonical_measure(value) == expected


@pytest.mark.parametrize(
    ("measure", "equivalent", "expected"),
    [
        ("CPI (monthly)", "monthly CPI", "cpi mom"),
        ("inflation (monthly)", "monthly inflation", "cpi mom"),
        ("CPI (monthly) (June 2024)", "monthly CPI", "cpi mom"),
        ("price (March–May)", "price", "price"),
        ("price (JUN24)", "price", "price"),
        ("price (H1 2024)", "price", "price"),
        ("price (third quarter of 2025)", "price", "price"),
        ("price (прошлый квартал)", "price", "price"),
        ("price target (June)", "price target", "price target"),
        ("dividend yield (Q2)", "dividend yield", "dividend yield"),
        ("inflation expectations (H1 2024)", "inflation expectations", "inflation expectations"),
    ],
)
def test_advisor_measure_periods_preserve_comparability(measure, equivalent, expected):
    assert canonical_measure(measure) == canonical_measure(equivalent) == expected


def test_v53_prompt_rules_and_history():
    assert prompts.CURRENT_ANNOTATION_CONTRACT.version == "v5.4"
    assert prompts.CURRENT_ANNOTATION_CONTRACT.template_sha == prompts.CURRENT_ANNOTATION_PROMPT_SHA
    assert prompts.ANNOTATION_PROMPT_V53.startswith(prompts.ANNOTATION_PROMPT_V52)
    assert prompts.ANNOTATION_CONTRACT_V52 in prompts.ANNOTATION_CONTRACTS
    assert (
        prompts.ANNOTATION_PROMPT_V52_SHA
        == "c3a54b1a8048176068df688a33e879f0355bf30378ce2e90981e65557ca1d82e"
    )
    for rule in (
        "14.61%",
        "3.46 roubles",
        "banks",
        "market-implied",
        "OIS",
        "например",
        "such as",
        "2023",
        "future horizon",
        "magnitude 0",
        "ruble weakening",
        "0.6",
        "macro",
        "FX",
    ):
        assert rule in prompts.ANNOTATION_PROMPT_V53


def test_allocation_boundaries_and_distinct_calls():
    for boundary in ("\n• ", "\n1. ", "\nCredit: Neutral\n"):
        quote = f"We are overweight equities.{boundary}US rates"
        assert (
            explicit_allocation(
                {"unresolved_text": "US", "evidence_quote": quote, "direction": 1}, quote
            )
            is None
        )
    rows = []
    for i in range(11):
        quote = f"Asset{i}: Neutral"
        rows.append(
            {
                "unresolved_text": f"Asset{i}",
                "evidence_quote": quote,
                "direction": 0,
                "measure": "allocation",
            }
        )
    rates = {
        "unresolved_text": "US",
        "evidence_quote": "US: Neutral",
        "direction": 0,
        "measure": "allocation (rates)",
    }
    credit = {**rates, "measure": "allocation (credit)"}
    text = "\n".join([*(r["evidence_quote"] for r in rows), rates["evidence_quote"]])
    raw = {"entities": [*rows, rates], "remaining_explicit_allocations": [credit]}
    assert len(runner._remaining_allocations(raw, text)) == 1
    assert runner._remaining_allocations(raw, text, kept_indexes=set(range(11))) == []
    raw["entities"] = [*rows[:10], rates]
    assert runner._remaining_allocations(raw, text) == []


def test_sonnet_invesco_replay():
    data = json.loads((Path(__file__).parent / "fixtures/q11o_invesco_sonnet.json").read_text())
    text = data.pop("text")
    assert sum(explicit_allocation(row, text) is not None for row in data["entities"]) == 11
    assert runner._remaining_allocations(data, text) == []
    # The export's dollar quote omits "US". The document also has a grounded neutral quote.
    data["entities"][-1]["evidence_quote"] = data["remaining_explicit_allocations"][0][
        "evidence_quote"
    ]
    assert sum(explicit_allocation(row, text) is not None for row in data["entities"]) == 12
    assert [row["unresolved_text"] for row in runner._remaining_allocations(data, text)] == [
        "Japanese yen"
    ]


@pytest.mark.parametrize(
    ("quote", "calls"),
    [
        ("RMB: Покупка\nUSD: Ниже рынка", [("RMB", 1), ("USD", -1)]),
        ("Equities: Buy\nBonds: Sell", [("Equities", 1), ("Bonds", -1)]),
        ("EUR: Underweight\nWe expect European currencies to be laggards.", [("EUR", -1)]),
        ("China: Overweight\nWe continue to be positive on Chinese bonds.", [("China", 1)]),
        ("Rates: Перевес\nCredit: Нейтральная позиция", [("Rates", 1), ("Credit", 0)]),
    ],
)
def test_heading_line_boundaries(quote, calls):
    for name, sign in calls:
        row = {"unresolved_text": name, "evidence_quote": quote, "direction": sign}
        assert explicit_allocation(row, quote) is not None


def test_heading_sign_validation():
    from mi.annotation.validation import validate_annotation_v2
    from tests.annotation.test_q11a_validation import annotation, entity

    quote = "RMB: Покупка\nUSD: Ниже рынка"
    for sign, kept, reasons in [(-1, [0], []), (1, [], ["allocation_sign_mismatch"])]:
        row = entity(
            quote,
            kind="fx",
            unresolved_text="USD",
            direction=sign,
            signal_type="positioning",
            measure="allocation",
        )
        result = validate_annotation_v2(annotation(row), quote, schema_version="v4")
        assert result.kept_indexes == kept
        assert [drop["reason"] for drop in result.dropped] == reasons


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("market-implied policy rate", "market-implied policy rate"),
        ("market-implied US Treasury yield", "market-implied bond yield"),
        ("market-implied oil price", "market-implied price"),
        ("market-implied price", "market-implied price"),
        ("market-implied CPI", "market-implied cpi"),
        ("share price target", "share price target"),
        ("stock price target", "stock price target"),
        ("producer price index", "producer price index"),
        ("инфляция м/м", "cpi mom"),
    ],
)
def test_measure_distinctions(value, expected):
    assert canonical_measure(value) == expected


def test_market_implied_and_realized_actuals_are_distinct():
    from mi.annotation.validation import validate_annotation_v2
    from tests.annotation.test_q11a_validation import annotation, entity

    quote = "The policy rate is 5%; market-implied policy rate is 5%."
    row = entity(
        quote,
        kind="rate",
        unresolved_text="policy rate",
        direction=0,
        signal_type="actual",
        measure="policy rate",
        expected_horizon="unspecified",
    )
    result = validate_annotation_v2(
        annotation(row, {**row, "measure": "market-implied policy rate"}),
        quote,
        schema_version="v4",
        resolve_signal_target=lambda i, e: "RATE.TEST",
    )
    assert result.kept_indexes == [0, 1]
    assert result.dropped == []


def test_batch_summary_repair_preserves_allocation_continuation():
    from uuid import uuid4

    from mi.db.models import Document
    from tests.annotation.test_q11a_validation import annotation, entity

    data = json.loads((Path(__file__).parent / "fixtures/q11o_invesco.json").read_text())
    text = data.pop("text")
    raw = annotation(
        *({**entity(row["evidence_quote"]), **row} for row in data["entities"]),
        summary_en="One. Two. Three.",
        remaining_explicit_allocations=data["remaining_explicit_allocations"],
    )
    doc = Document(id=uuid4(), clean_text=text, title="Report")
    from mi.annotation.validation import validate_annotation_v2

    outcome = validate_annotation_v2(
        {**raw, "summary_en": "Summary unavailable."}, text, schema_version="v4"
    )
    assert len(outcome.kept_indexes) == 12, outcome.record()
    asked = runner.reask_documents([doc], {str(doc.id): raw}, schema_version="v4")
    assert len(asked) == 1
    assert "summary" in asked[0][1].meta
    assert {row["unresolved_text"] for row in asked[0][1].meta["allocation_remaining"]} == {
        "US investment grade",
        "10-year Treasury",
    }
