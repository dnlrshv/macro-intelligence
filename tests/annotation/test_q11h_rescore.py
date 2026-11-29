"""Direction denominator and failure reporting for trial exports."""

import json

from mi.annotation.rescore import render_text, rescore_directory
from tests.annotation.test_q11d_signal_quality import signal
from tests.annotation.test_q11e_signal_gaps import _attempt


def test_measure_keys_and_single_direction_denominator(tmp_path):
    first = signal(
        "SBER net income fell.",
        "SBER",
        kind="ticker",
        signal_type="actual",
        measure="net income",
        direction=-1,
    )
    second = {**first, "measure": "price", "direction": 1, "evidence_quote": "SBER shares rose."}
    other = {**first, "measure": "чистая прибыль"}
    rows = [{"ordinal": i, "target_id": "EQ.MOEX.SBER"} for i in range(2)]
    text = "SBER net income fell. SBER shares rose. " * 4
    _attempt(tmp_path, "a", [first, second], stored_entities=rows, clean_text=text)
    _attempt(tmp_path, "b", [other], stored_entities=rows[:1], clean_text=text)
    report = rescore_directory(tmp_path)
    comparison = report.comparisons()["annotation"][0]["agreement"]
    assert comparison["signals"]["shared"] == 1
    assert comparison["direction_compared"] == comparison["direction_agree"] == 1
    rendered = render_text(report)
    assert rendered.count("direction agree") == 1
    assert "target + signal type + measure + horizon" in rendered


def test_failed_requests_are_separate_from_stored_discards(tmp_path):
    text = "A sufficiently long report. " * 10
    for name, record in {
        "failure": {"status": "failed", "error": "provider timeout"},
        "discard": {
            "status": "discarded",
            "error": "bad summary",
            "validation": {"status": "discarded", "error": "bad summary"},
        },
    }.items():
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"seat": "a", "doc_id": name, "clean_text": text, "ok": False, **record})
        )
    failed_path = tmp_path / "failure.json"
    failed = json.loads(failed_path.read_text())
    del failed["clean_text"]
    failed_path.write_text(json.dumps(failed))
    report = rescore_directory(tmp_path).as_dict()
    seat = report["seats"][0]
    assert seat["failed_requests"] == ["failure.json"]
    assert seat["v2_discarded"] == 1


def test_offline_resolver_uses_entity_and_document_context():
    from mi.annotation.rescore import _SeededResolver

    resolver = _SeededResolver()
    assert (
        resolver.resolve(
            {"kind": "ticker", "unresolved_text": "РусГидро", "measure": "bond allocation"}, None
        )
        is None
    )
    assert (
        resolver.resolve(
            {
                "kind": "fx",
                "canonical_id": "FX.USDJPY",
                "unresolved_text": "yen",
                "evidence_quote": "The dollar against the yen will rise.",
            },
            None,
        )
        == "FX.USDJPY"
    )
    assert (
        resolver.resolve(
            {
                "kind": "rate",
                "unresolved_text": "Gilt",
                "measure": "10 year yield",
                "evidence_quote": "10 year gilt yields rose",
            },
            None,
        )
        == "GB.GOVT_YIELD.10Y"
    )
    assert (
        resolver.resolve(
            {
                "kind": "macro",
                "unresolved_text": "Потребительские цены",
                "measure": "CPI inflation (MoM)",
            },
            None,
            context="По данным Росстата",
        )
        == "RU.CPI.MOM"
    )


def test_offline_surface_overlap_uses_measure_quote_and_context():
    from mi.annotation.rescore import AnnotationDoc, _record_signals, _SeededResolver

    doc = AnnotationDoc("v2_kept", "fixture.json")
    entities = [
        {
            "kind": "ticker",
            "unresolved_text": "РусГидро",
            "measure": "bond allocation",
            "direction": 1,
        },
        {
            "kind": "macro",
            "unresolved_text": "Потребительские цены",
            "measure": "CPI inflation (MoM)",
            "direction": 1,
        },
    ]
    _record_signals(doc, entities, None, [0, 1], _SeededResolver(), None, "По данным Росстата")
    assert "id:EQ.MOEX.HYDR" not in doc.surfaces
    assert "id:RU.CPI.MOM" in doc.surfaces
    assert any(key[0] == "RU.CPI.MOM" for key in doc.signals)
