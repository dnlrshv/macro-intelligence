"""Trial 7 regression probes, using only local fakes."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mi.annotation import prompts, runner, store
from mi.annotation.validation import canonical_measure, explicit_allocation

FIXTURES = Path(__file__).parent / "fixtures"
YIELDS = json.loads((FIXTURES / "yield_binding_cases_t7.json").read_text())


@pytest.mark.parametrize("case", YIELDS, ids=lambda case: case["case"])
def test_yield_fixture_unbound(case, monkeypatch):
    target = SimpleNamespace(id="RU.GOVT_YIELD.10Y", kind="rate")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    notes = []
    resolved, _ = store._resolve_entity_with_lookup(
        None, SimpleNamespace(**case["entity"]), as_of=None, cache={}, notes=notes
    )
    assert resolved is None
    assert notes[0]["reason"] == (
        "cohort_not_exact_tenor" if case["case"].endswith("006") else "unsupported_benchmark"
    )


@pytest.mark.parametrize(
    "quote",
    [
        "с дюрацией более 10 лет",
        "с дюрацией до 10 лет",
        "с дюрацией около 10 лет",
        "10 и более лет",
        "more than 10 years",
        "over 10 years",
    ],
)
def test_yield_cohort_unbound(quote, monkeypatch):
    target = SimpleNamespace(id="RU.GOVT_YIELD.10Y", kind="rate")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="rate",
        canonical_id=target.id,
        unresolved_text="ОФЗ",
        measure="yield",
        evidence_quote=f"Доходности ОФЗ {quote} выросли",
        sector_code=None,
    )
    notes = []
    assert (
        store._resolve_entity_with_lookup(None, row, as_of=None, cache={}, notes=notes)[0] is None
    )
    assert notes[0]["reason"] == "cohort_not_exact_tenor"


def test_allocation_does_not_cross_new_sentence_line():
    quote = "We are overweight UK rates\nUS 10-year Treasury yields fell"
    assert (
        explicit_allocation(
            {"unresolved_text": "US", "evidence_quote": quote, "direction": 1}, quote
        )
        is None
    )


def test_count_all_validated_rows():
    rows = [
        {
            "unresolved_text": f"Asset{i}",
            "evidence_quote": f"Asset{i}: Neutral",
            "direction": 0,
            "measure": "allocation",
        }
        for i in range(13)
    ]
    extra = {"unresolved_text": "Extra", "evidence_quote": "Extra: Neutral", "direction": 0}
    text = "\n".join([*(r["evidence_quote"] for r in rows), extra["evidence_quote"]])
    assert runner._remaining_allocations(
        {"entities": rows, "remaining_explicit_allocations": [extra]},
        text,
        kept_indexes=set(range(1, 13)),
    ) == [extra]


@pytest.mark.parametrize(
    ("quote", "name", "sign"),
    [
        ("We prefer US rates over European rates.", "US", 1),
        ("We favor the front end.", "front end", 1),
        ("We expect the curve to steepen.", "curve", 1),
        ("We favor a steepener.", "steepener", 1),
        ("those underlying forces continue to favor\na weaker yen.", "yen", -1),
    ],
)
def test_relative_curve_and_forecast_calls(quote, name, sign):
    assert (
        explicit_allocation(
            {"unresolved_text": name, "evidence_quote": quote, "direction": sign}, quote
        )
        is not None
    )


def test_measure_and_prompt_v54():
    assert canonical_measure("month-over-month inflation") == canonical_measure("monthly inflation")
    assert canonical_measure("price (June)") == canonical_measure("price")
    assert (
        len(
            {
                canonical_measure(x)
                for x in ("price", "price target", "dividend yield", "inflation expectations")
            }
        )
        == 4
    )
    assert prompts.CURRENT_ANNOTATION_CONTRACT.version == "v5.4"
    assert prompts.ANNOTATION_PROMPT_V54.startswith(prompts.ANNOTATION_PROMPT_V53)
    assert (
        prompts.ANNOTATION_PROMPT_V53_SHA
        == "bac2025ddc1c5597b97c367efddd38cdea90d9e9f1f4630dd7794c55a33d9c69"
    )
    assert prompts.ANNOTATION_CONTRACT_V53 in prompts.ANNOTATION_CONTRACTS
    assert prompts.CURRENT_ANNOTATION_CONTRACT.template_sha == prompts.ANNOTATION_PROMPT_V54_SHA
    for phrase in (
        "auction proceeds",
        "bond positioning",
        "medium term",
        "orta vadede",
        "в среднесрочной перспективе",
        "by year-end",
    ):
        assert phrase in prompts.ANNOTATION_PROMPT_V54


def test_forecast_continuation_preserves_forecast():
    from uuid import uuid4

    from mi.db.models import Document

    quote = "those underlying forces continue to favor a weaker yen."
    pending = {"unresolved_text": "yen", "evidence_quote": quote, "direction": -1}
    row = {**pending, "signal_type": "forecast", "measure": "exchange rate"}
    doc = Document(id=uuid4(), clean_text=quote)
    request = SimpleNamespace(meta={"allocation_remaining": [pending]})
    result = runner.reask_records([(doc, request)], {str(doc.id): {"allocation_entities": [row]}})
    assert result[str(doc.id)]["allocation_overflow"]["entities"] == [row]
    assert "relative preferences" in runner._ALLOCATION_REASK_PROMPT
    assert "house forecasts" in runner._ALLOCATION_REASK_PROMPT


@pytest.mark.parametrize(
    ("quote", "direction"),
    [
        ("CPI was 5% below last year.", -1),
        ("CPI was 5% above last year.", 1),
        ("Инфляция ниже на 5 процентов.", -1),
        ("Инфляция выше на 5 процентов.", 1),
    ],
)
def test_numeric_comparison_cues(quote, direction):
    from tests.annotation.test_q11n_actual import _assert_actual_evidence

    name = "CPI" if quote.startswith("CPI") else "Инфляция"
    _assert_actual_evidence(quote, name, "index", "inflation", direction, None)


def test_primary_house_forecast_counts_toward_continuation():
    rows = [
        {
            "unresolved_text": f"Asset{i}",
            "evidence_quote": f"Asset{i}: Neutral",
            "direction": 0,
            "measure": "allocation",
        }
        for i in range(11)
    ]
    forecast = {
        "unresolved_text": "yen",
        "evidence_quote": "those underlying forces continue to favor a weaker yen.",
        "direction": -1,
        "measure": "exchange rate",
        "signal_type": "forecast",
    }
    extra = {"unresolved_text": "Extra", "evidence_quote": "Extra: Neutral", "direction": 0}
    rows.append(forecast)
    text = "\n".join([*(row["evidence_quote"] for row in rows), extra["evidence_quote"]])
    assert runner._remaining_allocations(
        {"entities": rows, "remaining_explicit_allocations": [extra]},
        text,
        kept_indexes=set(range(12)),
    ) == [extra]


def test_parenthetical_nonperiod_measure_is_preserved():
    assert canonical_measure("inflation (expectations)") != canonical_measure("inflation")
    assert canonical_measure("price (target)") != canonical_measure("price")


def test_invesco_overflow_fixture_has_valid_schema():
    from jsonschema import Draft202012Validator

    data = json.loads((FIXTURES / "q11o_invesco.json").read_text())
    data.pop("text")
    Draft202012Validator(prompts.ANNOTATION_SCHEMA_V52).validate(data)


def test_old_allocation_repair_prompt_retained():
    old, old_schema = runner.quote_reask_contract(
        "v4", include_allocations=True, legacy_allocations=True
    )
    new, new_schema = runner.quote_reask_contract("v4", include_allocations=True)
    assert old.endswith(runner._ALLOCATION_REASK_PROMPT_V53)
    assert "Never repeat earlier calls or add supporting observations." in old
    assert "relative preferences" not in old
    assert "relative preferences" in new
    assert old_schema == new_schema


@pytest.mark.parametrize(
    ("quote", "name", "direction"),
    [
        ("Investors prefer US rates over European rates.", "US", 1),
        ("Investors favor the front end.", "front end", 1),
        ("Traders expect the curve to steepen.", "curve", 1),
        ("Investors favor a weaker yen.", "yen", -1),
    ],
)
def test_other_parties_preferences_are_not_house_calls(quote, name, direction):
    assert (
        explicit_allocation(
            {"unresolved_text": name, "evidence_quote": quote, "direction": direction}, quote
        )
        is None
    )


@pytest.mark.parametrize(
    "joiner", ["; ", ", while ", ", whereas ", ", а ", ", при этом ", ", but "]
)
def test_actual_subject_clause_boundaries(joiner):
    from tests.annotation.test_q11n_actual import _assert_actual_evidence

    quote = f"Brent traded at $79{joiner}gas prices rose 4%."
    _assert_actual_evidence(quote, "Brent", "commodity", "price", 1, "actual_without_comparator")


def test_invesco_real_positioning_and_continuation():
    data = json.loads((FIXTURES / "q11o_invesco.json").read_text())
    text = data.pop("text")
    quote = (
        "We therefore remain neutral on the 10-year Treasury, with any\n"
        "constructive rate view expressed via front-end positioning (2s–5s) and curve\n"
        "steepeners."
    )
    old_quote = "We therefore remain neutral on the 10-year Treasury"
    text = text.replace(old_quote, quote)
    calls = [
        {"unresolved_text": name, "evidence_quote": quote, "direction": sign}
        for name, sign in (("10-year Treasury", 0), ("2s–5s", 1), ("curve steepeners", 1))
    ]
    for call in calls:
        assert explicit_allocation(call, text) is not None
        assert (
            explicit_allocation({**call, "direction": 1 if call["direction"] == 0 else 0}, text)
            is None
        )
    excerpt = (
        "constructive rate view expressed via front-end positioning (2s–5s) and curve\nsteepeners."
    )
    for call in calls[1:]:
        assert explicit_allocation({**call, "evidence_quote": excerpt}, text) is not None
    data["remaining_explicit_allocations"] = [data["remaining_explicit_allocations"][0], *calls]
    pending = runner._remaining_allocations(data, text)
    assert {(r["unresolved_text"], r["direction"]) for r in pending} == {
        ("US investment grade", -1),
        ("10-year Treasury", 0),
        ("2s–5s", 1),
        ("curve\nsteepeners", 1),
    }
    # Each real call contributes to the threshold, even when it is a primary row.
    for call in calls[1:]:
        primary = {**call, "measure": "allocation", "signal_type": "positioning"}
        replay = {
            "entities": [*data["entities"][:11], primary],
            "remaining_explicit_allocations": [data["remaining_explicit_allocations"][0]],
        }
        assert runner._remaining_allocations(replay, text) == [
            data["remaining_explicit_allocations"][0]
        ]


def test_constructive_positioning_does_not_attribute_another_party_or_target():
    quote = (
        "Investors favor the 10-year Treasury, with any constructive rate view "
        "expressed via front-end positioning (2s–5s) and curve steepeners."
    )
    for name in ("10-year Treasury", "2s–5s", "curve steepeners"):
        assert (
            explicit_allocation(
                {"unresolved_text": name, "evidence_quote": quote, "direction": 1}, quote
            )
            is None
        )


def test_chart_heading_and_bullets_share_block():
    from mi.annotation.validation import _actual_quote_blocks

    blocks = list(
        _actual_quote_blocks(
            "NATURAL GAS JUN\n• first observation\n• prices rose 4%", "NATURAL GAS"
        )
    )
    assert len(blocks) == 1
    assert blocks[0][0].splitlines() == ["NATURAL GAS JUN", "first observation", "prices rose 4%"]


def test_signed_change_belongs_to_nearest_target():
    from tests.annotation.test_q11n_actual import _assert_actual_evidence

    quote = "Brent traded at $79, gas +4%."
    _assert_actual_evidence(quote, "Brent", "commodity", "price", 1, "actual_without_comparator")


@pytest.mark.parametrize(
    ("quote", "name", "direction"),
    [
        ("We prefer UK rates over German Bunds\nUS 10-year Treasury yields fell", "US", -1),
        ("We prefer UK rates over German Bunds\n\nall US yields fell", "US", -1),
        ("We favor the front end\nUS 10-year Treasury yields fell", "10-year Treasury", 1),
        ("We favor the front end as German Bunds fall.", "German Bunds", 1),
        ("We expect the curve to steepen as US rates rise.", "US rates", 1),
        (
            "As US rates stay high, those underlying forces continue to favor a weaker yen.",
            "US rates",
            -1,
        ),
        (
            "We remain neutral on the 10-year Treasury, with any constructive rate view expressed via\n\n"
            "front-end positioning (2s–5s) and curve steepeners.",
            "2s–5s",
            1,
        ),
    ],
)
def test_advisor_allocation_requires_local_target(quote, name, direction):
    row = {"unresolved_text": name, "evidence_quote": quote, "direction": direction}
    assert explicit_allocation(row, quote) is None


@pytest.mark.parametrize(
    ("quote", "name", "direction", "metadata"),
    [
        (
            "We therefore remain neutral on the 10-year Treasury, with any\n"
            "constructive rate view expressed via front-end positioning (2s–5s) and curve\n"
            "steepeners.",
            "2s–5s",
            1,
            {"measure": "allocation", "label_en": "US 2s-5s Treasury curve"},
        ),
        (
            "those underlying forces continue to favor a weaker yen.",
            "yen",
            -1,
            {"measure": "exchange rate", "label_en": "Japanese yen FX", "signal_type": "forecast"},
        ),
        (
            "We prefer UK rates over German Bunds.",
            "German Bunds",
            -1,
            {"measure": "allocation (rates)"},
        ),
    ],
)
def test_advisor_continuation_counts_each_allocation_once(quote, name, direction, metadata):
    rows = [
        {
            "unresolved_text": f"Asset{i}",
            "evidence_quote": f"Asset{i}: Neutral",
            "direction": 0,
            "measure": "allocation",
        }
        for i in range(11)
    ]
    duplicate = {"unresolved_text": name, "evidence_quote": quote, "direction": direction}
    extra = {"unresolved_text": "Extra", "evidence_quote": "Extra: Neutral", "direction": 0}
    rows.append({**duplicate, "signal_type": "positioning", **metadata})
    text = "\n".join([*(row["evidence_quote"] for row in rows), extra["evidence_quote"]])
    raw = {"entities": rows, "remaining_explicit_allocations": [duplicate]}
    assert runner._remaining_allocations(raw, text, kept_indexes=set(range(12))) == []
    raw["remaining_explicit_allocations"].append(extra)
    assert runner._remaining_allocations(raw, text, kept_indexes=set(range(12))) == [extra]
