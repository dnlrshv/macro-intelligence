"""Comparator recall and government-yield regressions."""

import functools
import json
import operator
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mi.annotation import runner, store
from mi.annotation.validation import validate_annotation_v2
from mi.db.models import Document
from tests.annotation.test_q11a_store_db import entity, output

CASES = functools.reduce(
    operator.iadd,
    (
        json.loads((Path(__file__).parent / f"fixtures/{name}").read_text())
        for name in ("actual_comparator_cases.json", "actual_comparator_cases_t7.json")
    ),
    [],
)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case"])
def test_actual_comparator_fixture(case):
    row = {
        k: v
        for k, v in case["entity"].items()
        if k
        not in {
            "char_start",
            "char_end",
            "target_masked",
            "resolved_target_id",
            "resolved_unresolved_text",
        }
    }
    if row["kind"] == "policy_rate":
        row["kind"] = "rate"
    text = row["unresolved_text"] + "\n" + row["evidence_quote"]
    result = validate_annotation_v2(output(row), text, schema_version="v4")
    expected = case["expected"]
    if expected == "either":
        return
    if expected == "unbind":
        target = SimpleNamespace(id=row["canonical_id"], kind="rate")
        from unittest.mock import patch

        with patch.object(store, "_resolve_target_by_kind", return_value=(target, ())):
            assert (
                store._resolve_entity_with_lookup(
                    None, SimpleNamespace(**{"sector_code": None, **row}), as_of=None, cache={}
                )[0]
                is None
            )
        return
    if expected == "keep":
        assert len(result.payload.entities) == 1, result.dropped
    else:
        reason = "actual_sign_mismatch" if expected == "drop_sign" else "actual_without_comparator"
        assert [drop["reason"] for drop in result.dropped] == [reason]


@pytest.mark.parametrize(
    "quote", ["10y UST yield rose", "10-year Treasury yields rose while 2-year yields fell"]
)
def test_government_yield_binds_own_tenor(quote):
    assert store._supports_government_yield("10Y", "yield", quote)
    assert not store._supports_government_yield("30Y", "yield", quote)


def test_government_yield_without_tenor_does_not_bind():
    assert not store._supports_government_yield("10Y", "yield", "UST yields rose")


def test_multitenor_resolution_binds_10y(monkeypatch):
    target = SimpleNamespace(id="US.GOVT_YIELD.10Y", kind="rate")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    entity = SimpleNamespace(
        kind="rate",
        canonical_id=target.id,
        unresolved_text="10-year Treasuries",
        measure="yield",
        evidence_quote="10-year Treasury yields rose while 2-year yields fell",
        sector_code=None,
    )
    assert store._resolve_entity_with_lookup(None, entity, as_of=None, cache={})[0] == target.id


def test_government_yield_surface_supplies_tenor_with_qualified_measure(monkeypatch):
    target = SimpleNamespace(id="US.GOVT_YIELD.10Y", kind="rate")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="rate",
        canonical_id=target.id,
        unresolved_text="10-year Treasuries",
        measure="weekly bond yield",
        evidence_quote="Yields rose 5bp",
        sector_code=None,
    )
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] is None


@pytest.mark.parametrize(
    "instrument",
    ["UST", "Treasury", "Treasuries", "OFZ", "ОФЗ", "Bund", "BTP", "OAT", "JGB", "gilt"],
)
def test_government_yield_modifiers(instrument):
    assert store._supports_government_yield("10Y", "", f"10y {instrument} yield rose")
    assert store._supports_government_yield("10Y", "", f"Yield on the {instrument} 10y rose")
    assert not store._supports_government_yield("2Y", "", f"10y {instrument} yield rose")
    assert not store._supports_government_yield("10Y", "", f"{instrument} yields rose")


@pytest.mark.parametrize(
    ("quote", "direction", "reason"),
    [
        ("CPI came in at 0.3% m/m.", -1, None),
        ("CPI at 5% compared with the previous month.", 1, None),
        ("CPI against last month.", 1, None),
        ("CPI против прошлого месяца.", 1, None),
        ("CPI from >20 to >25.", 1, None),
        ("CPI from >25 to >20.", 1, "actual_sign_mismatch"),
        ("CPI was 5% vs. 6% last month.", 1, "actual_sign_mismatch"),
        ("CPI: +5 б.п.", 1, None),
        ("CPI: −0.27.", 1, "actual_sign_mismatch"),
        ("CPI на 24-27 б.п.", -1, None),
        ("CPI held at -0.2%.", -1, "actual_without_comparator"),
        ("CPI was 5%. Producer prices rose 3%.", 1, "actual_without_comparator"),
        ("CPI was 5% and should fall to 4% next month.", -1, "actual_without_comparator"),
        ("CPI was 5% and producer prices rose 3%.", 1, "actual_without_comparator"),
        ("CPI fell 3% and then rebounded.", 1, None),
    ],
)
def test_actual_comparison_and_realization(quote, direction, reason):
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text="CPI",
            measure="CPI",
            sector_code=None,
            signal_type="actual",
            direction=direction,
        )
    )
    result = validate_annotation_v2(raw, quote, schema_version="v4")
    assert [drop["reason"] for drop in result.dropped] == ([reason] if reason else [])
    assert result.kept_indexes == ([] if reason else [0])


@pytest.mark.parametrize(
    ("quote", "name", "measure", "direction", "reason"),
    [
        ("Acme was $10, Beta rose 3%.", "Acme", "price", 1, "actual_without_comparator"),
        ("Acme's net income rose.", "Acme", "revenue", 1, "actual_without_comparator"),
        ("Выручка Acme выросла.", "Acme", "net income", 1, "actual_without_comparator"),
        ("The rise in Acme was substantial.", "Acme", "share price", 1, None),
        (
            "Acme's yield was 5% but its price rose 3%.",
            "Acme",
            "yield",
            1,
            "actual_without_comparator",
        ),
        (
            "10-year yields rose 12bp while 2-year yields fell 3bp.",
            "2-year yields",
            "yield",
            1,
            "actual_sign_mismatch",
        ),
        (
            "10-year yields rose 12bp and 2-year yields fell 3bp.",
            "2-year yields",
            "yield",
            -1,
            None,
        ),
        (
            "10-year UST yields rose; 2-year UST yields fell.",
            "UST",
            "10Y yield",
            -1,
            "actual_sign_mismatch",
        ),
        ("Brent 79.1 1.34% USD/RUB 70.131 -0.60%", "Brent", "price", -1, "actual_sign_mismatch"),
        ("Brent 79.1 USD/RUB 70.131 -0.60%", "Brent", "price", -1, "actual_without_comparator"),
        ("Brent | 79.1 | +1.34% | USD/RUB | 70.131 | -0.60%", "USD/RUB", "price", -1, None),
    ],
)
def test_actual_attributes_evidence_to_its_target(quote, name, measure, direction, reason):
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text=name,
            measure=measure,
            sector_code=None,
            signal_type="actual",
            direction=direction,
        )
    )
    result = validate_annotation_v2(raw, quote, schema_version="v4")
    assert [drop["reason"] for drop in result.dropped] == ([reason] if reason else [])
    assert result.kept_indexes == ([] if reason else [0])


@pytest.mark.parametrize(
    ("quote", "name", "measure", "canonical_id", "direction", "reason"),
    [
        (
            "Yields on 10-year Treasuries rose 12bp; 2-year yields fell 3bp.",
            "Treasuries",
            "2Y yield",
            None,
            -1,
            None,
        ),
        (
            "Yields on 10-year Treasuries rose 12bp; 2-year yields fell 3bp.",
            "Treasuries",
            "2Y yield",
            None,
            1,
            "actual_sign_mismatch",
        ),
        (
            "Yields on 10-year Treasuries rose 12bp. 2-year yields fell 3bp.",
            "Treasuries",
            "2Y yield",
            None,
            -1,
            None,
        ),
        (
            "Yields on 10-year Treasuries rose 12bp while 2-year yields fell 3bp.",
            "treasuries",
            "2Y yield",
            None,
            -1,
            None,
        ),
        (
            "2-year yields fell 3bp while 10-year Treasuries rose 12bp.",
            "Treasuries",
            "2Y yield",
            None,
            -1,
            None,
        ),
        (
            "Yields on 10-year Treasuries rose 12bp.",
            "Treasuries",
            "2Y yield",
            "US.GOVT_YIELD.2Y",
            1,
            "actual_without_comparator",
        ),
        (
            "Treasury yields rose 5bp; 10-year Treasury yields were unchanged.",
            "Treasury",
            "2Y yield",
            None,
            1,
            None,
        ),
        (
            "Treasury yields rose 5bp over the past 3 months.",
            "Treasury",
            "2Y yield",
            None,
            1,
            None,
        ),
        (
            "10-year Treasury yields rose 12bp while 2-year Bund yields fell 3bp.",
            "Treasury",
            "2Y yield",
            None,
            -1,
            "actual_without_comparator",
        ),
    ],
)
def test_actual_tenor_scope(quote, name, measure, canonical_id, direction, reason):
    _assert_actual_evidence(
        quote, name, "rate", measure, direction, reason, canonical_id=canonical_id
    )


@pytest.mark.parametrize(
    ("quote", "name", "measure", "direction", "reason"),
    [
        (
            "Acme's net income was $10m versus $8m in Q3.",
            "Acme",
            "revenue",
            1,
            "actual_without_comparator",
        ),
        ("Acme's net income was $10m versus $8m in Q3.", "Acme", "net income", 1, None),
        (
            "Acme's net income went from $8 million to $10 million.",
            "Acme",
            "share price",
            1,
            "actual_without_comparator",
        ),
        ("Acme's net income went from $8 million to $10 million.", "Acme", "net income", 1, None),
        ("Acme's net income: +10%.", "Acme", "revenue", 1, "actual_without_comparator"),
        (
            "Acme's net income was $10m year-on-year.",
            "Acme",
            "revenue",
            1,
            "actual_without_comparator",
        ),
        (
            "Acme's net income was $10m compared with Q3.",
            "Acme",
            "revenue",
            1,
            "actual_without_comparator",
        ),
        (
            "On Monday, Acme's net income rose 10%.",
            "Acme",
            "revenue",
            1,
            "actual_without_comparator",
        ),
        (
            "После отчета выручка Сбербанка выросла на 10%.",
            "Сбербанка",
            "net income",
            1,
            "actual_without_comparator",
        ),
        ("On Monday, Acme's share price rose 5% on strong sales.", "Acme", "price", 1, None),
        ("Acme stood at $10 versus $8 after the revenue report.", "Acme", "share price", 1, None),
    ],
)
def test_actual_measure_applies_to_each_comparator(quote, name, measure, direction, reason):
    _assert_actual_evidence(quote, name, "macro", measure, direction, reason)


@pytest.mark.parametrize(
    ("quote", "name", "direction", "reason"),
    [
        ("Brent 79.1\nUSD/RUB 70.131 -0.60%", "Brent", -1, "actual_without_comparator"),
        (
            "| Brent | 79.1 |\n| USD/RUB | 70.131 | -0.60% |",
            "Brent",
            -1,
            "actual_without_comparator",
        ),
        ("Brent 79.1\nUSD/RUB 70.131 -0.60%", "USD/RUB", -1, None),
        ("Brent 79.1 +1.34%\nUSD/RUB 70.131 -0.60%", "Brent", 1, None),
        ("Oil prices\nrose 2% after the report.", "Oil", 1, None),
        ("Crude prices\nrose 2% after the report.", "Oil", 1, None),
        ("Crude 79.1 +1.34%", "Oil", 1, None),
        ("Crude 79.1 +1.34% USD/RUB 70.131 -0.60%", "Oil", 1, "actual_without_comparator"),
        (
            "OIL JUN\n• Agreement is signed\n\nNATURAL GAS JUN\n• 50% retracement from the pre-war to highest level upside move.",
            "OIL",
            -1,
            "actual_without_comparator",
        ),
        ("• Oil held steady\n• Natural gas prices fell", "crude", -1, "actual_without_comparator"),
        (
            "Oil was unchanged\r\n\r\nNatural gas prices fell",
            "Oil",
            -1,
            "actual_without_comparator",
        ),
    ],
)
def test_actual_quote_preserves_structural_boundaries(quote, name, direction, reason):
    _assert_actual_evidence(quote, name, "commodity", "price", direction, reason)


@pytest.mark.parametrize(
    ("quote", "name", "direction", "reason"),
    [
        pytest.param("Ruonia 6.7 0.27 10Y UST 4.55 -0.05", "Ruonia", 1, None, id="next-tenor"),
        pytest.param(
            "Ruonia 6.7 10Y UST 4.55 -0.05",
            "Ruonia",
            -1,
            "actual_without_comparator",
            id="level-before-tenor",
        ),
        pytest.param(
            "2Y UST 4.15 +0.05\n10Y UST 4.31 -0.03",
            "10Y UST",
            1,
            "actual_sign_mismatch",
            id="english-rows",
        ),
        pytest.param(
            "10-летние ОФЗ 15.20 -0.10\n2-летние ОФЗ 16.00 +0.15",
            "10-летние ОФЗ",
            1,
            "actual_sign_mismatch",
            id="russian-rows",
        ),
        pytest.param(
            "| 2Y UST | 4.15 | +0.05 | 10Y UST | 4.31 | -0.03 |",
            "10Y UST",
            -1,
            None,
            id="pipe-tenor-change",
        ),
    ],
)
def test_actual_indicator_rows_with_tenor_labels(quote, name, direction, reason):
    _assert_actual_evidence(quote, name, "rate", "yield", direction, reason)


@pytest.mark.parametrize("direction", [1, -1], ids=["up", "down"])
@pytest.mark.parametrize(
    ("quote", "name", "kind", "measure"),
    [
        pytest.param("| S&P 500 | 5123.4 |", "S&P 500", "index", "index", id="pipe-index"),
        pytest.param("S&P 500 5123.4", "S&P 500", "index", "index", id="space-index"),
        pytest.param("ОФЗ 26238 14.5%", "ОФЗ 26238", "rate", "yield", id="bond-number"),
        pytest.param(
            "S&P 500 5123.4 10Y UST 4.31 -0.03", "S&P 500", "index", "index", id="adjacent-row"
        ),
    ],
)
def test_actual_indicator_level_after_numeric_label(quote, name, kind, measure, direction):
    _assert_actual_evidence(quote, name, kind, measure, direction, "actual_without_comparator")


@pytest.mark.parametrize("quote", ["S&P 500 5123.4 1.2%", "| S&P 500 | 5123.4 | 1.2% |"])
def test_actual_indicator_change_after_numeric_label(quote):
    _assert_actual_evidence(quote, "S&P 500", "index", "index", 1, None)
    _assert_actual_evidence(quote, "S&P 500", "index", "index", -1, "actual_sign_mismatch")


@pytest.mark.parametrize(
    ("quote", "name", "kind", "measure"),
    [
        ("Brent traded at $79.1 and rose 1.3%.", "Brent", "commodity", "price"),
        ("Акции Сбера торговались по 250 руб. и выросли на 2%.", "Сбера", "ticker", "price"),
        ("CPI reached 5% and accelerated.", "CPI", "macro", "CPI"),
        ("CPI fell 3% and rebounded.", "CPI", "macro", "CPI"),
    ],
    ids=["brent", "sber", "accelerated", "rebounded"],
)
def test_actual_coordinated_predicates_share_subject(quote, name, kind, measure):
    _assert_actual_evidence(quote, name, kind, measure, 1, None)


@pytest.mark.parametrize(
    ("quote", "name", "kind", "measure", "direction", "reason"),
    [
        (
            "Акции «Газпрома» выросли на 3%, а «Лукойла» снизились на 2%.",
            "Газпрома",
            "ticker",
            "share price",
            -1,
            "actual_sign_mismatch",
        ),
        (
            "SOFR stood at 5.3%, and €STR rose 2bp.",
            "SOFR",
            "rate",
            "rate",
            1,
            "actual_without_comparator",
        ),
        (
            "Acme shares were $10, and on Friday Beta shares rose 3%.",
            "Acme",
            "ticker",
            "share price",
            1,
            "actual_without_comparator",
        ),
    ],
    ids=["quoted", "symbol", "leading-period"],
)
def test_actual_coordinated_targets_keep_separate_subjects(
    quote, name, kind, measure, direction, reason
):
    _assert_actual_evidence(quote, name, kind, measure, direction, reason)


@pytest.mark.parametrize(
    ("quote", "name", "measure", "direction", "reason"),
    [
        (
            "Yields on 10-year Treasuries and 2-year Treasuries diverged, "
            "with 2-year yields rising 5bp and 10-year yields falling 3bp.",
            "10-year Treasuries",
            "yield",
            -1,
            None,
        ),
        (
            "2-year Treasury yields rose 5bp while 10-year Treasury yields fell 3bp.",
            "10-year Treasuries",
            "yield",
            1,
            "actual_sign_mismatch",
        ),
        (
            "Thirty-year UST yields rose; seven-year UST yields fell.",
            "UST",
            "30Y yield",
            -1,
            "actual_sign_mismatch",
        ),
        (
            "Доходности тридцатилетних ОФЗ выросли; доходности трёхлетних ОФЗ упали.",
            "ОФЗ",
            "30Y yield",
            -1,
            "actual_sign_mismatch",
        ),
    ],
    ids=["surface-list", "surface-tenor", "english-word-tenors", "russian-word-tenors"],
)
def test_actual_attributes_yield_to_surface_or_word_tenor(quote, name, measure, direction, reason):
    _assert_actual_evidence(quote, name, "rate", measure, direction, reason)


def _assert_actual_evidence(quote, name, kind, measure, direction, reason, *, canonical_id=None):
    raw = output(
        entity(
            quote,
            kind=kind,
            canonical_id=canonical_id,
            unresolved_text=name,
            measure=measure,
            sector_code=None,
            signal_type="actual",
            direction=direction,
        )
    )
    result = validate_annotation_v2(raw, name + "\n" + quote, schema_version="v4")
    assert [drop["reason"] for drop in result.dropped] == ([reason] if reason else [])
    assert result.kept_indexes == ([] if reason else [0])


@pytest.mark.parametrize(
    ("quote", "name", "kind", "measure", "direction", "reason"),
    [
        ("Brent +2%, gas -4%.", "Brent", "commodity", "price", -1, "actual_sign_mismatch"),
        ("Brent +2%, gas -4%.", "gas", "commodity", "price", -1, None),
        ("Brent at $79, gas +4%.", "Brent", "commodity", "price", 1, "actual_without_comparator"),
        (
            "Нефть торговалась по $79, и газ выше на 4%.",
            "Нефть",
            "commodity",
            "price",
            1,
            "actual_without_comparator",
        ),
        ("Brent 2% above May, gas -4%.", "Brent", "commodity", "price", -1, "actual_sign_mismatch"),
        ("Oil prices in May rose 4%.", "Oil", "commodity", "price", 1, None),
        ("CPI rose 3.2% in June, beating expectations.", "CPI", "macro", "CPI", 1, None),
        ("Инфляция выросла на 0,5% против прогноза.", "Инфляция", "macro", "CPI", 1, None),
        (
            "Upside on oil is expected next month.",
            "oil",
            "commodity",
            "price",
            1,
            "actual_without_comparator",
        ),
        (
            "Цены на нефть будут расти.",
            "нефть",
            "commodity",
            "price",
            1,
            "actual_without_comparator",
        ),
        (
            "Oil prices did not rise 4%.",
            "Oil",
            "commodity",
            "price",
            1,
            "actual_without_comparator",
        ),
        (
            "Acme's net income was 5% above last year.",
            "Acme",
            "ticker",
            "revenue",
            1,
            "actual_without_comparator",
        ),
        ("CPI was not 5% below last year.", "CPI", "macro", "CPI", -1, "actual_without_comparator"),
        (
            "Акции Сбера показали рекордное падение.",
            "Сбера",
            "ticker",
            "price",
            1,
            "actual_sign_mismatch",
        ),
        (
            "Акции Сбера показали рекордный минимум.",
            "Сбера",
            "ticker",
            "price",
            1,
            "actual_sign_mismatch",
        ),
        (
            "The industry exported 10 million watches.\n• This was 56% below 2015.",
            "watches",
            "sector",
            "export volume",
            -1,
            None,
        ),
        (
            "The industry exported 10 million watches.\n\nThis was 56% below 2015.",
            "watches",
            "sector",
            "export volume",
            -1,
            None,
        ),
        (
            "The industry exported 10 million watches. Exports came from Europe.\n\nThis was 56% below 2015.",
            "watches",
            "sector",
            "export volume",
            -1,
            "actual_without_comparator",
        ),
        (
            "Brent traded at $79. This was steady, while gas prices rose 4%.",
            "Brent",
            "commodity",
            "price",
            1,
            "actual_without_comparator",
        ),
        (
            "OIL & GAS\n• Oil traded at $79\n• Gas prices rose 4%",
            "Oil",
            "commodity",
            "price",
            1,
            "actual_without_comparator",
        ),
        (
            "• Oil held steady • Natural gas prices fell",
            "Oil",
            "commodity",
            "price",
            -1,
            "actual_without_comparator",
        ),
        (
            "NATURAL GAS JUN\n• Prices rose 4%",
            "Oil",
            "commodity",
            "price",
            1,
            "actual_without_comparator",
        ),
        (
            "NATURAL GAS JUN\n• First observation\n• Prices rose 4%",
            "NATURAL GAS",
            "commodity",
            "price",
            1,
            None,
        ),
    ],
)
def test_advisor_actual_comparator_scope(quote, name, kind, measure, direction, reason):
    _assert_actual_evidence(quote, name, kind, measure, direction, reason)


@pytest.mark.parametrize(
    ("quote", "name", "canonical_id", "reason"),
    [
        (
            "Treasury yields rose 5bp versus 2-year Bund yields.",
            "Treasury",
            "US.GOVT_YIELD.2Y",
            "actual_without_comparator",
        ),
        (
            "2-year Treasury yields rose 5bp versus 2-year Bund yields.",
            "Treasury",
            "US.GOVT_YIELD.2Y",
            None,
        ),
        (
            "Treasury yields rose 5bp versus 2-year Bund yields.",
            "Bund",
            "DE.GOVT_YIELD.2Y",
            "actual_without_comparator",
        ),
        (
            "Treasury yields rose 5bp versus 2-year Treasury yields.",
            "Treasury",
            "US.GOVT_YIELD.2Y",
            "actual_without_comparator",
        ),
        (
            "Доходности ОФЗ с дюрацией более 10 лет подросли на 8-10 б.п. "
            "Индикативная доходность 10-ти летних ОФЗ сложилась на уровне 9,20% годовых.",
            "ОФЗ",
            "RU.GOVT_YIELD.10Y",
            "actual_without_comparator",
        ),
        (
            "Treasury yields over 10 years rose 5bp.",
            "Treasury",
            "US.GOVT_YIELD.10Y",
            "actual_without_comparator",
        ),
    ],
)
def test_advisor_actual_uses_own_exact_tenor(quote, name, canonical_id, reason):
    tenor = canonical_id.rsplit(".", 1)[-1]
    _assert_actual_evidence(
        quote, name, "rate", f"{tenor} yield", 1, reason, canonical_id=canonical_id
    )


@pytest.mark.parametrize(
    ("quote", "surface", "binds"),
    [
        ("Доходности ОФЗ выросли вслед за доходностью 10-летних UST", "ОФЗ", False),
        ("Treasury yields rose 5bp versus 10-year Bund yields", "Treasury", False),
        ("Treasury yields rose 5bp versus 10-year Bund yields", "Bund", True),
        ("10-year UST yields rose versus 5-year Bund yields", "Treasury", True),
        ("Treasury yields rose versus 10-year Canadian government bond yields", "Treasury", False),
        ("10-year Canadian government bond yields rose", "Canadian government bonds", True),
        ("Доходности ОФЗ с дюрацией более 10 лет подросли на 8-10 б.п.", "ОФЗ", False),
        ("Доходности ОФЗ с дюрацией около 10 лет подросли", "ОФЗ", False),
        ("Treasury yields over 10 years rose", "Treasury", False),
        ("Treasury yields for more than ten years rose", "Treasury", False),
    ],
)
def test_advisor_government_yield_requires_own_exact_tenor(quote, surface, binds):
    assert store._supports_government_yield("10Y", "yield", quote, surface=surface) is binds


def test_advisor_government_yield_resolution_uses_registry_market(monkeypatch):
    target = SimpleNamespace(id="US.GOVT_YIELD.10Y", kind="rate")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="rate",
        canonical_id=target.id,
        unresolved_text="Benchmark",
        measure="yield",
        evidence_quote="Treasury yields rose 5bp versus 10-year Bund yields",
    )
    notes = []
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={}, notes=notes) == (
        None,
        "Benchmark",
    )
    assert notes == [{"reason": "unsupported_benchmark", "target_id": target.id}]
    row.evidence_quote = "10-year Treasury yields rose 5bp versus 10-year Bund yields"
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={}) == (
        target.id,
        "Benchmark",
    )


@pytest.mark.parametrize(
    "quote",
    [
        "Минфин РФ провел рекордные аукционы. Минфин разместил ОФЗ на 170 млрд рублей.",
        "США провели рекордные аукционы. На первом аукционе Минфин разместил ОФЗ на 170 млрд рублей.",
        "Минфин РФ запланировал рекордные аукционы. На первом аукционе Минфин разместил ОФЗ на 170 млрд рублей.",
    ],
)
def test_auction_evidence_requires_link_to_realized_record(quote):
    raw = output(
        entity(
            quote,
            kind="rate",
            unresolved_text="ОФЗ",
            measure="auction proceeds",
            sector_code=None,
            signal_type="actual",
            direction=1,
        )
    )
    result = validate_annotation_v2(raw, quote, schema_version="v4")
    assert [drop["reason"] for drop in result.dropped] == ["actual_without_comparator"]


@pytest.mark.parametrize(
    ("quote", "name", "measure", "direction", "reason"),
    [
        (
            "Если работы по запуску электрогенерации начались в Салехарде, подстанцию проверят.",
            "электрогенерации",
            "restoration activity",
            1,
            "actual_without_comparator",
        ),
        (
            "Если город остался без электричества, аварийная служба проверит подстанцию.",
            "электричества",
            "electricity supply",
            -1,
            "actual_without_comparator",
        ),
        (
            "Салехард работает в обычном режиме, при этом Ханты-Мансийск остался без электричества.",
            "Салехард",
            "electricity supply",
            -1,
            "actual_without_comparator",
        ),
        (
            "Салехард работал в обычном режиме, при этом остался без электричества в ночь на пятницу.",
            "Салехард",
            "electricity supply",
            -1,
            None,
        ),
        (
            "Салехард остался без электричества.",
            "Салехард",
            "electricity price",
            -1,
            "actual_without_comparator",
        ),
    ],
    ids=[
        "conditional-restoration",
        "conditional-outage",
        "other-city",
        "same-city",
        "wrong-measure",
    ],
)
def test_actual_power_event_scope(quote, name, measure, direction, reason):
    _assert_actual_evidence(quote, name, "sector", measure, direction, reason)


@pytest.mark.parametrize(
    ("quote", "name", "measure"),
    [
        (
            "Если Минфин РФ провел рекордные аукционы, ведомство опубликует итоги.",
            "ОФЗ",
            "bond placement volume",
        ),
        (
            "Если Минфин РФ провел рекордные аукционы, проверьте результаты. "
            "На первом аукционе Минфин разместил ОФЗ на 170 млрд рублей.",
            "ОФЗ",
            "OFZ auction proceeds",
        ),
        (
            "Минфин РФ провел рекордные аукционы, начиная с ноября 2020 г. "
            "В результате Минфину удалось привлечь 383,7 млрд руб.",
            "Treasuries",
            "bond placement volume",
        ),
        (
            "Минфин РФ провел рекордные аукционы. "
            "На первом аукционе Минфин разместил ОФЗ на 170 млрд рублей.",
            "ОФЗ",
            "OFZ auction yield",
        ),
    ],
    ids=[
        "conditional-aggregate",
        "conditional-linked-record",
        "unrelated-aggregate",
        "wrong-measure",
    ],
)
def test_actual_auction_record_scope(quote, name, measure):
    _assert_actual_evidence(quote, name, "rate", measure, 1, "actual_without_comparator")


@pytest.mark.parametrize("repaired", [False, True])
def test_actual_sign_mismatch_gets_one_quote_reask(monkeypatch, repaired):
    wrong, right = "CPI fell 2%.", "CPI rose 2%."
    doc = Document(id=uuid4(), clean_text=f"{wrong} {right}")
    key = str(doc.id)
    raw = output(
        entity(
            wrong,
            kind="macro",
            unresolved_text="CPI",
            measure="CPI",
            sector_code=None,
            signal_type="actual",
            direction=1,
        )
    )
    calls = []

    def fake_complete(gate, task, prompt, schema, documents, **kwargs):
        calls.append(task)
        assert "Copy the" in prompt
        (fix,) = documents[0].meta["quote_fixes"]
        assert fix["reason"] == "actual_sign_mismatch"
        assert fix["direction"] == 1
        assert fix["needs_quote"] and not fix["needs_surface"]
        return {key: {"quotes": [{"index": 0, "evidence_quote": right if repaired else wrong}]}}

    monkeypatch.setattr(runner, "complete_batched", fake_complete)
    records = runner.reask_failing_quotes(None, [doc], {key: raw}, schema_version="v4")
    updated = store._with_reasked_quotes(raw, records[key])
    _, result, _ = store.validate_for_schema(updated, doc, "v4")
    assert calls == [runner.REASK_TASK]
    assert result.kept_indexes == ([0] if repaired else [])
    assert [drop["reason"] for drop in result.dropped] == (
        [] if repaired else ["actual_sign_mismatch"]
    )
    assert raw["entities"][0]["evidence_quote"] == wrong


@pytest.mark.parametrize(
    ("quote", "binds"),
    [
        ("10y UST YTM rose", True),
        ("доходности ОФЗ с дюрацией до 10 лет снизились", False),
        ("доходности ОФЗ с погашением в 10 лет выросли", True),
    ],
)
def test_yield_maturity_expressions(quote, binds):
    assert store._supports_government_yield("10Y", "yield", quote) is binds


def test_cohort_does_not_bind_exact_tenor(monkeypatch):
    target = SimpleNamespace(id="RU.GOVT_YIELD.10Y", kind="rate")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="rate",
        canonical_id=target.id,
        unresolved_text="ОФЗ",
        measure="yield",
        evidence_quote="доходности ОФЗ с погашением в 10 и более лет подросли",
        sector_code=None,
    )
    notes = []
    assert (
        store._resolve_entity_with_lookup(None, row, as_of=None, cache={}, notes=notes)[0] is None
    )
    assert notes[0]["reason"] == "cohort_not_exact_tenor"


def test_commodity_surface_and_adjacent_label(monkeypatch):
    target = SimpleNamespace(id="CMDTY.NATGAS", kind="commodity", name="Natural Gas")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="commodity",
        canonical_id=target.id,
        unresolved_text="NATURAL GAS",
        measure="price",
        evidence_quote="prices rose 2%",
        sector_code=None,
    )
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] == target.id
    row.unresolved_text, row.evidence_quote = "OIL", "OIL JUN: +1% • NATURAL GAS JUN: +2%"
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] is None
    target.id, target.name = "CMDTY.BRENT", "Brent"
    row.canonical_id, row.unresolved_text, row.evidence_quote = (
        target.id,
        "OIL",
        "OIL JUN: +1% • NATURAL GAS JUN: +2%",
    )
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] is None


@pytest.mark.parametrize(
    ("benchmark", "quote", "binds"),
    [
        ("Natural Gas", "• Oil market remained quiet\n• Natural gas prices fell", False),
        ("Natural Gas", "OIL JUN\nNATURAL GAS JUN\n• 50% retracement", False),
        ("Brent", "OIL JUN\n• Agreement is signed\n• Brent rose 2%", True),
        ("Brent", "• Oil market remained quiet\n• Oil futures tracked Brent up 2%", True),
        ("Brent", "OIL JUN\n• Agreement is signed\nBRENT OIL JUN\n• Brent rose 2%", False),
        ("Brent", "OIL JUN\n• BRENT OIL JUN: +2%\n• Brent rose 2%", False),
    ],
)
def test_commodity_heading_and_bullet_boundaries(monkeypatch, benchmark, quote, binds):
    code = {"Natural Gas": "NATGAS", "Brent": "BRENT"}[benchmark]
    target = SimpleNamespace(id=f"CMDTY.{code}", kind="commodity", name=benchmark)
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="commodity",
        canonical_id=target.id,
        unresolved_text="Oil",
        measure="price",
        evidence_quote=quote,
        sector_code=None,
    )
    notes = []
    resolved, _ = store._resolve_entity_with_lookup(None, row, as_of=None, cache={}, notes=notes)
    assert resolved == (target.id if binds else None)
    assert notes == ([] if binds else [{"reason": "unsupported_benchmark", "target_id": target.id}])


@pytest.mark.parametrize(
    "following_region",
    [
        "NATURAL GAS (JUN)\n• Retracement.",
        "ПРИРОДНЫЙ ГАЗ\n• Цены на газ выросли",
        "NATURAL GAS / JUL-AUG\n• Retracement.",
        "• NG: Natural Gas +2%",
    ],
    ids=["parentheses", "cyrillic", "slash-dash", "short-bullet-label"],
)
def test_commodity_chart_punctuation_and_short_labels_separate_regions(
    monkeypatch, following_region
):
    target = SimpleNamespace(id="CMDTY.NATGAS", kind="commodity", name="Natural Gas")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="commodity",
        canonical_id=target.id,
        unresolved_text="OIL",
        measure="price",
        evidence_quote=f"OIL JUN\n• Agreement signed.\n{following_region}",
        sector_code=None,
    )
    notes = []
    assert (
        store._resolve_entity_with_lookup(None, row, as_of=None, cache={}, notes=notes)[0] is None
    )
    assert notes == [{"reason": "unsupported_benchmark", "target_id": target.id}]


@pytest.mark.parametrize(
    "quote",
    [
        "The impact on banks of rate cuts",
        "Market pricing implies rate cuts",
        "OIS implies a rate cut",
    ],
)
def test_policy_rate_indirect_evidence_not_bound(monkeypatch, quote):
    target = SimpleNamespace(id="US.POLICY_RATE", kind="rate")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="rate",
        canonical_id=target.id,
        unresolved_text="rate cuts",
        measure="policy rate",
        evidence_quote=quote,
        sector_code=None,
    )
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] is None


def test_revalidation_preserves_grounded_raw_quote():
    original = "CPI rose 2%."
    doc = Document(id=uuid4(), clean_text=original + " CPI fell 2%.")
    raw = output(
        entity(
            original,
            kind="macro",
            unresolved_text="CPI",
            measure="CPI",
            sector_code=None,
            signal_type="actual",
            direction=1,
        )
    )
    _, result, _ = store._validate_repaired(
        raw, {"quotes": {"0": "CPI fell 2%."}}, doc, "v4", session=None, cache={}
    )
    assert result.kept_indexes == [0]
    assert result.payload.entities[0].evidence_quote == original


@pytest.mark.parametrize("status", ["success", "discarded", "failed"])
def test_revalidate_dry_run_includes_stored_attempts(monkeypatch, status):
    from datetime import date

    quote = "CPI rose 2%."
    doc = Document(id=uuid4(), clean_text=quote + " CPI fell 2%.")
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text="CPI",
            measure="CPI",
            sector_code=None,
            signal_type="actual",
            direction=1,
        )
    )
    annotation = SimpleNamespace(
        id=uuid4(),
        document_id=doc.id,
        extraction_run_id=uuid4(),
        schema_version="v4",
        ok=status == "success",
        status=status,
        data={
            "raw_output": raw,
            "validation": {
                "kept_indexes": [],
                "dropped": [{"index": 0, "reason": "actual_without_comparator"}],
                "reask": {"quotes": {"0": "CPI fell 2%."}},
            },
        },
    )

    class FakeSession:
        def execute(self, stmt):
            assert "annotations.ok IS true" not in str(stmt)
            return [(annotation, doc)]

    session = FakeSession()
    monkeypatch.setattr(
        store,
        "_validate_repaired",
        lambda raw, reask, doc, version, **kwargs: original_validate(
            raw, reask, doc, version, session=None, cache={}
        ),
    )
    changes = store.revalidate_annotations(session, date(2025, 1, 1))
    assert [(x["before"], x["after"], x["reason"]) for x in changes] == [
        ("drop", "keep", "actual_without_comparator")
    ]
    assert store.revalidate_annotations(session, date(2025, 1, 1)) == changes


original_validate = store._validate_repaired


def test_revalidate_failed_attempt_without_validation_record(monkeypatch):
    from datetime import date

    quote = "CPI rose 2%."
    doc = Document(id=uuid4(), clean_text=quote)
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text="CPI",
            measure="CPI",
            sector_code=None,
            signal_type="actual",
            direction=1,
        )
    )
    annotation = SimpleNamespace(
        id=uuid4(),
        ok=False,
        schema_version="v4",
        data={"raw_output": raw, "error": "previous failure"},
    )
    session = SimpleNamespace(execute=lambda stmt: [(annotation, doc)])
    monkeypatch.setattr(
        store,
        "_validate_repaired",
        lambda raw, reask, doc, version, **kwargs: original_validate(
            raw, reask, doc, version, session=None, cache={}
        ),
    )
    assert store.revalidate_annotations(session, date(2025, 1, 1)) == [
        {
            "id": f"{annotation.id}:0",
            "before": "drop",
            "after": "keep",
            "reason": "previous failure",
        }
    ]


@pytest.mark.parametrize(
    ("name", "quote", "measure", "direction"),
    [
        ("Годовая инфляция", "годовая инфляция ускорилась", "CPI", 1),
        ("кривой доходности", "кривая доходности снизилась", "yield", -1),
        ("volatility", "volatility smoothed", "volatility", -1),
        ("CPI", "CPI surprised on the upside", "CPI", 1),
        ("CPI", "CPI surprised on the downside", "CPI", -1),
        ("PDVSA", "PDVSA defaulted", "credit", -1),
    ],
)
def test_amended_actual_cues(name, quote, measure, direction):
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text=name,
            measure=measure,
            sector_code=None,
            signal_type="actual",
            direction=direction,
        )
    )
    result = validate_annotation_v2(raw, name + "\n" + quote, schema_version="v4")
    assert result.kept_indexes == [0], result.dropped


@pytest.mark.parametrize(
    "prefix", ["further", "additional", "more", "new", "future", "potential", "possible"]
)
def test_rate_action_names_with_prefix_rejected(prefix):
    from mi.annotation.validation import target_name_error

    assert target_name_error(f"{prefix} rate cuts")


@pytest.mark.parametrize(
    ("name", "quote", "measure", "direction", "reason"),
    [
        (
            "Годовая инфляция",
            "Торги спокойны. Годовая инфляция снизилась на 0,2%.",
            "CPI",
            -1,
            None,
        ),
        (
            "Годовая инфляция",
            "Базовая инфляция выросла на 0,1%, тогда как годовая инфляция снизилась на 0,2%.",
            "CPI",
            1,
            "actual_sign_mismatch",
        ),
        (
            "кривой доходности",
            "Рынок стабилен. Кривая доходности снизилась на 15 б.п.",
            "yield",
            -1,
            None,
        ),
        ("нефть brent", "Ruonia 6.7 -0.27 Нефть Brent 79.1 1.34%", "price", 1, None),
        ("Acme", "Acme's share price rose 5% on strong sales.", "price", 1, None),
        ("Acme", "Acme's revenue and earnings rose 10%.", "revenue", 1, None),
        (
            "ОФЗ",
            "Объем размещения ОФЗ с доходностью 10% вырос в 2 раза.",
            "yield",
            1,
            "actual_without_comparator",
        ),
        (
            "Treasuries",
            "Yields on 10-year Treasuries rose 12bp while 2-year yields fell 3bp.",
            "2Y yield",
            -1,
            None,
        ),
        (
            "UST",
            "Ten-year UST yields rose; two-year UST yields fell.",
            "10Y yield",
            -1,
            "actual_sign_mismatch",
        ),
        ("нефть", "Рост цен на нефть и падение курса рубля", "price", -1, "actual_sign_mismatch"),
    ],
)
def test_review_actual_attribution(name, quote, measure, direction, reason):
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text=name,
            measure=measure,
            sector_code=None,
            signal_type="actual",
            direction=direction,
        )
    )
    result = validate_annotation_v2(raw, name + "\n" + quote, schema_version="v4")
    assert [item["reason"] for item in result.dropped] == ([reason] if reason else [])


@pytest.mark.parametrize(
    ("surface", "quote", "expected"),
    [
        ("нефть", "Цены на нефть\nмарки Brent выросли на 2%.", True),
        ("Нефть", "Котировки нефти Brent\nвыросли на 2%", True),
        ("OIL", "OIL JUN\n• Brent rose 2%\nNATURAL GAS JUN\n• Henry Hub rose 2%", True),
        ("OIL", "OIL JUN: +1% • BRENT OIL JUN: +2%", False),
        ("OIL", "OIL JUN\n• BRENT OIL JUN: +2%", False),
    ],
)
def test_review_commodity_regions(monkeypatch, surface, quote, expected):
    target = SimpleNamespace(id="CMDTY.BRENT", kind="commodity", name="Brent")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="commodity",
        canonical_id=target.id,
        unresolved_text=surface,
        measure="price",
        evidence_quote=quote,
        sector_code=None,
    )
    assert (
        store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] == target.id
    ) is expected


def test_review_repaired_summary_keeps_original_quote():
    original = "CPI rose 2%."
    doc = Document(id=uuid4(), clean_text=original + " CPI fell 2%.")
    raw = output(
        entity(
            original,
            kind="macro",
            unresolved_text="CPI",
            measure="CPI",
            sector_code=None,
            signal_type="actual",
            direction=1,
        )
    )
    raw["summary_en"] = "First. Second. Third."
    reask = {"summary_repair": {"summary_en": "First. Second."}, "quotes": {"0": "CPI fell 2%."}}
    _, result, _ = store._validate_repaired(raw, reask, doc, "v4", session=None, cache={})
    assert result.kept_indexes == [0]
    assert result.payload.entities[0].evidence_quote == original


def test_review_surface_repair_and_quote_metadata():
    original = "CPI rose 2%."
    doc = Document(id=uuid4(), clean_text=original + " CPI fell 2%.")
    raw = output(
        entity(
            original,
            kind="macro",
            unresolved_text="missing",
            measure="CPI",
            sector_code=None,
            signal_type="actual",
            direction=1,
        )
    )
    reask = {"status": "ok", "surfaces": {"0": "CPI"}, "quotes": {"0": "CPI fell 2%."}}
    _, result, _ = store._validate_repaired(raw, reask, doc, "v4", session=None, cache={})
    assert result.kept_indexes == [0]
    assert result.payload.entities[0].evidence_quote == original
    recorded = store._merge_reask(result.record(), reask)["reask"]
    assert recorded["fixed_quotes"] == []
    assert recorded["fixed_surfaces"] == [0]


def test_review_cohort_does_not_taint_other_tenor(monkeypatch):
    target = SimpleNamespace(id="RU.GOVT_YIELD.2Y", kind="rate")
    monkeypatch.setattr(store, "_resolve_target_by_kind", lambda *a, **kw: (target, ()))
    row = SimpleNamespace(
        kind="rate",
        canonical_id=target.id,
        unresolved_text="2-летних ОФЗ",
        measure="2Y yield",
        sector_code=None,
        evidence_quote="Доходности 2-летних ОФЗ снизились на 10 б.п., а доходности ОФЗ с погашением в 10 и более лет подросли.",
    )
    assert store._resolve_entity_with_lookup(None, row, as_of=None, cache={})[0] == target.id


def test_review_revalidate_query_filters_and_does_not_mutate(monkeypatch):
    from datetime import date

    from sqlalchemy.dialects import postgresql

    quote = "CPI rose 2%."
    raw = output(
        entity(
            quote,
            kind="macro",
            unresolved_text="CPI",
            measure="CPI",
            sector_code=None,
            signal_type="actual",
            direction=1,
        )
    )
    raw["summary_en"] = "First. Second. Third."
    annotation = SimpleNamespace(
        id=uuid4(),
        ok=False,
        schema_version="v4",
        data={"raw_output": raw, "validation": {"reask": {"quotes": {"0": "CPI fell 2%."}}}},
    )
    doc = Document(id=uuid4(), clean_text=quote + " CPI fell 2%.")
    before = json.dumps(annotation.data, sort_keys=True)

    class FakeSession:
        def execute(self, stmt):
            compiled = stmt.compile(dialect=postgresql.dialect())
            sql = str(compiled)
            assert "annotations.content_version = documents.content_version" in sql
            assert "documents.clean_text IS NOT NULL" in sql
            assert "annotations.created_at >= " in sql
            assert "extraction_runs.provenance" in sql
            assert "ESCAPE" in sql
            assert "api/_sonnet:" in compiled.params.values()
            return [(annotation, doc)]

    monkeypatch.setattr(
        store,
        "_validate_repaired",
        lambda raw, reask, doc, version, **kw: original_validate(
            raw, reask, doc, version, session=None, cache={}
        ),
    )
    changes = store.revalidate_annotations(FakeSession(), date(2025, 1, 1), seat=" api_sonnet ")
    assert [(item["before"], item["after"]) for item in changes] == [("drop", "keep")]
    assert json.dumps(annotation.data, sort_keys=True) == before


def test_review_revalidate_drop_reason_change(monkeypatch):
    from datetime import date

    raw = output(
        entity(
            "CPI fell 2%.",
            kind="macro",
            unresolved_text="CPI",
            measure="CPI",
            sector_code=None,
            signal_type="actual",
            direction=1,
        )
    )
    annotation = SimpleNamespace(
        id=uuid4(),
        ok=True,
        schema_version="v4",
        data={
            "raw_output": raw,
            "validation": {
                "kept_indexes": [],
                "dropped": [{"index": 0, "reason": "actual_without_comparator"}],
            },
        },
    )
    doc = Document(id=uuid4(), clean_text="CPI fell 2%.")
    monkeypatch.setattr(
        store,
        "_validate_repaired",
        lambda raw, reask, doc, version, **kw: original_validate(
            raw, reask, doc, version, session=None, cache={}
        ),
    )
    changes = store.revalidate_annotations(
        SimpleNamespace(execute=lambda stmt: [(annotation, doc)]), date(2025, 1, 1)
    )
    assert [(item["before"], item["after"], item["reason"]) for item in changes] == [
        ("drop", "drop", "actual_sign_mismatch")
    ]
