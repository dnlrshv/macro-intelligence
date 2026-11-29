"""Q11a item 7: the offline re-score harness (no database, no network, no model calls)."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mi.annotation.cli import annotate_app
from mi.annotation.rescore import LIMITATION, rescore_directory

NEWS = (
    "Bank of Russia weekly report. Payments of exporters fell 13.7% below normal. "
    "Coal mining receipts hit a record shortfall of -58.8%."
)
PRIVACY = "Политика в отношении обработки персональных данных. " * 4


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the re-score harness must not use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.delenv("MI_PG_DSN", raising=False)


def raw_entity(quote: str) -> dict[str, Any]:
    """An entity as a model returns it (no store-side keys)."""
    return {k: v for k, v in entity(quote).items() if not k.startswith("resolved_")}


def entity(quote: str, **extra: Any) -> dict[str, Any]:
    return {
        "kind": "sector",
        "unresolved_text": "Coal mining",
        "direction": -1,
        "magnitude": 1,
        "sentiment": -0.5,
        "expected_horizon": "weeks",
        "confidence": 0.6,
        "evidence_quote": quote,
        "resolved_target_id": None,  # store-side keys, stripped before re-validation
        "resolved_unresolved_text": "Coal mining",
        **extra,
    }


def annotation(
    *entities: dict[str, Any], summary: str = "Exporters' payments fell."
) -> dict[str, Any]:
    return {
        "event_type": "macro_release",
        "is_new_information": True,
        "surprise": 0,
        "summary_en": summary,
        "entities": list(entities),
    }


def write(directory: Path, name: str, **record: Any) -> None:
    base = {"slug": "src", "title": "Report", "lang": "en", "status": "ok", "error": None}
    (directory / name).write_text(
        json.dumps({**base, **record}, ensure_ascii=False), encoding="utf-8"
    )


def trial_like(directory: Path) -> Path:
    good = "Coal mining receipts hit a record shortfall of -58.8%."
    write(directory, "_PROMPT.md.json", note="ignored")  # underscore files are not attempts
    write(
        directory,
        "000-seat-a.json",
        seat="seat-a",
        doc_id="d1",
        clean_text=NEWS,
        ok=True,
        annotation=annotation(entity(good), entity("x" * 300)),
    )
    write(
        directory,
        "001-seat-a.json",
        seat="seat-a",
        doc_id="d2",
        clean_text="В Госдуме рассказали",
        ok=True,
        annotation=annotation(),
    )
    write(
        directory,
        "002-seat-a.json",
        seat="seat-a",
        doc_id="d3",
        clean_text=NEWS,
        ok=False,
        status="discarded",
        error="quote does not match exact substring",
        annotation=None,
    )
    write(
        directory,
        "003-seat-b.json",
        seat="seat-b",
        doc_id="d3",
        clean_text=NEWS,
        ok=False,
        status="discarded",
        error="quote does not match",
        annotation=None,
        raw_output=annotation(raw_entity(good), raw_entity("Coal output collapsed.")),
    )
    write(directory, "004-seat-b.json", seat="seat-b", doc_id="d4", clean_text=PRIVACY,
          title="Политикой обработки персональных данных", ok=True,
          annotation=annotation(summary="A routine policy dated after its publication date."),
          triage=[{"seat": "triage-x", "worth_annotating": False, "doc_class": "boilerplate",
                   "reason": "Privacy policy.", "confidence": 0.95}])  # fmt: skip
    return directory


def test_rescore_reports_per_seat_kept_dropped_skipped_and_unrecoverable(tmp_path: Path) -> None:
    report = rescore_directory(trial_like(tmp_path)).as_dict()
    seats = {s["seat"]: s for s in report["seats"]}
    a, b = seats["seat-a"], seats["seat-b"]
    assert (report["files"], report["documents"], report["documents_prefilter_skipped"]) == (
        5,
        4,
        1,
    )
    assert (a["attempts"], a["prefilter_skipped"], a["v2_kept"], a["unrecoverable"]) == (3, 1, 1, 1)
    assert (a["entities_in"], a["entities_kept"], a["dropped_by_reason"]) == (
        2,
        1,
        {"quote_too_long": 1},
    )
    # A discarded v1 attempt with its raw output is recovered under v2 with one entity dropped.
    assert (b["v1_discarded"], b["v2_kept"], b["v2_discarded"]) == (1, 1, 1)
    assert b["dropped_by_reason"] == {"quote_not_found": 1}
    assert b["boilerplate_feature_hits"] == 1
    assert list(b["v2_discard_reasons"]) == [
        "summary_en makes a claim about document metadata ('publication date') that the d"
    ]
    assert report["triage"] == [
        {
            "seat": "triage-x",
            "decisions": 1,
            "worth_annotating": 0,
            "not_worth": 1,
            "doc_classes": {"boilerplate": 1},
            "boilerplate_feature_hits_marked_worth": 0,
        }
    ]
    assert report["limitation"] == LIMITATION and report["paid_calls"] == 0


def test_rescore_counts_a_malformed_entity_list_as_a_drop_not_a_discard(tmp_path: Path) -> None:
    """Round 3: a v2 output with valid summary and event fields and ``entities: "none"`` is kept
    with no entities; the harness counts the ``invalid_entity_list`` marker in
    ``dropped_by_reason`` (advisor ruling)."""
    malformed = {**annotation(), "entities": "none"}
    write(tmp_path, "000-seat-m.json", seat="seat-m", doc_id="d1", clean_text=NEWS, ok=False,
          status="discarded", error="entities must be a list", annotation=None,
          raw_output=malformed)  # fmt: skip
    (seat,) = rescore_directory(tmp_path).as_dict()["seats"]
    assert (seat["v2_kept"], seat["v2_discarded"], seat["v2_discard_reasons"]) == (1, 0, {})
    assert (seat["entities_in"], seat["entities_kept"], seat["entities_dropped"]) == (0, 0, 1)
    assert seat["dropped_by_reason"] == {"invalid_entity_list": 1}
    assert seat["annotations_with_drops"] == 1


def test_rescore_cli_prints_text_and_json(tmp_path: Path) -> None:
    trial_like(tmp_path)
    runner = CliRunner()
    text = runner.invoke(annotate_app, ["rescore", str(tmp_path)])
    assert text.exit_code == 0, text.output
    assert "No model calls" in text.output and "Limitation:" in text.output
    assert "seat-a" in text.output and "triage-x" in text.output
    as_json = runner.invoke(annotate_app, ["rescore", str(tmp_path), "--json", "--min-chars", "0"])
    data = json.loads(as_json.output)
    assert data["documents_prefilter_skipped"] == 0 and data["policy"]["min_chars"] == 0


def test_rescore_refuses_a_malformed_record(tmp_path: Path) -> None:
    (tmp_path / "000-x.json").write_text("{not json", encoding="utf-8")
    result = CliRunner().invoke(annotate_app, ["rescore", str(tmp_path)])
    assert result.exit_code == 2 and "not a JSON attempt record" in result.output


# --- Matched comparisons and per-task availability (Terra vs Haiku replay) ---------------------

COAL_QUOTE = "Coal mining receipts hit a record shortfall of -58.8%."
EXPORTERS_QUOTE = "Payments of exporters fell 13.7% below normal."


def model_entity(text: str | None, quote: str, direction: int = -1, **extra: Any) -> dict[str, Any]:
    return {**raw_entity(quote), "unresolved_text": text, "direction": direction, **extra}


def model_output(*entities: dict[str, Any], event_type: str = "macro_release") -> dict[str, Any]:
    return {**annotation(), "event_type": event_type, "entities": list(entities)}


def verdict(seat: str, worth: Any, doc_class: str | None = "news", **extra: Any) -> dict[str, Any]:
    return {"seat": seat, "worth_annotating": worth, "doc_class": doc_class, **extra}


def attempt(directory: Path, name: str, seat: str, doc_id: str, **record: Any) -> None:
    write(
        directory,
        name,
        **{"seat": seat, "doc_id": doc_id, "clean_text": NEWS, "ok": True, **record},
    )


def by_seat(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["seat"]: row for row in rows}


def test_a_triage_decision_repeated_across_attempt_files_counts_once(tmp_path: Path) -> None:
    yes = verdict("triage-x", True)
    for i, seat in enumerate(("bulk-a", "bulk-b", "bulk-c")):  # one decision, three files
        attempt(tmp_path, f"00{i}-{seat}.json", seat, "d1", annotation=None, triage=[yes])
    # The same document at a new revision is another decision.
    attempt(tmp_path, "010-bulk-a.json", "bulk-a", "d1", content_version=2, triage=[yes])
    # Two different decisions for one revision: a conflict, never counted as either.
    attempt(tmp_path, "020-bulk-a.json", "bulk-a", "d2", triage=[verdict("triage-x", True)])
    attempt(tmp_path, "021-bulk-b.json", "bulk-b", "d2", triage=[verdict("triage-x", False)])
    report = rescore_directory(tmp_path).as_dict()
    assert report["triage"] == [
        {
            "seat": "triage-x",
            "decisions": 2,
            "worth_annotating": 2,
            "not_worth": 0,
            "doc_classes": {"news": 2},
            "boilerplate_feature_hits_marked_worth": 0,
        }
    ]
    assert by_seat(report["availability"]["triage"])["triage-x"] == {
        "seat": "triage-x",
        "entries": 6,
        "decisions": 2,
        "missing_verdicts": 0,
        "conflicts": 1,
        "duplicate_entries": 2,
    }


def test_a_missing_or_non_boolean_verdict_is_unavailable_not_negative(tmp_path: Path) -> None:
    attempt(tmp_path, "000-bulk-a.json", "bulk-a", "d1", triage=[verdict("triage-x", None)])
    attempt(tmp_path, "001-bulk-a.json", "bulk-a", "d2", triage=[verdict("triage-x", "no")])
    attempt(tmp_path, "002-bulk-a.json", "bulk-a", "d3", triage=[{"seat": "triage-x"}])
    attempt(tmp_path, "003-bulk-a.json", "bulk-a", "d4", triage=[verdict("triage-y", False)])
    report = rescore_directory(tmp_path).as_dict()
    triage = by_seat(report["triage"])
    assert (triage["triage-x"]["decisions"], triage["triage-x"]["not_worth"]) == (0, 0)
    assert (triage["triage-y"]["decisions"], triage["triage-y"]["not_worth"]) == (1, 1)
    avail = by_seat(report["availability"]["triage"])["triage-x"]
    assert (avail["decisions"], avail["missing_verdicts"], avail["conflicts"]) == (0, 3, 0)
    (comparison,) = report["comparisons"]["triage"]
    assert comparison == {
        "task": "triage",
        "seats": ["triage-x", "triage-y"],
        "available": False,
        "reason": "no decisions for seat triage-x on task triage",
    }


def overlapping_seats(directory: Path) -> Path:
    """terra and haiku share d2 and d3 (both re-scorable) plus d4 (haiku unrecoverable)."""
    coal, exporters = (
        model_entity("Coal mining", COAL_QUOTE),
        model_entity("exporters", EXPORTERS_QUOTE, canonical_id="RU:EXPORTERS"),
    )
    terra = "bulk-gpt-6.1-terra"
    haiku = "bulk-claude-haiku-5-5"
    attempt(directory, "000-terra.json", terra, "d1", raw_output=model_output(coal))  # only terra
    attempt(directory, "001-terra.json", terra, "d2", raw_output=model_output(coal, exporters))
    attempt(
        directory,
        "002-terra.json",
        terra,
        "d3",
        raw_output=model_output(model_entity("COAL MINING", COAL_QUOTE, direction=1), exporters),
    )
    attempt(directory, "003-terra.json", terra, "d4", raw_output=model_output(coal))
    attempt(directory, "004-terra.json", terra, "d5", clean_text="Short stub", annotation=None)
    attempt(
        directory,
        "010-haiku.json",
        haiku,
        "d2",
        raw_output=model_output(
            model_entity("coal mining", COAL_QUOTE),  # same target, casefolded
            model_entity("Exporters Inc", EXPORTERS_QUOTE),  # not in the text: dropped
        ),
    )
    attempt(
        directory,
        "011-haiku.json",
        haiku,
        "d3",
        raw_output=model_output(
            model_entity("Coal mining", COAL_QUOTE),  # direction -1 vs terra's +1
            # Ungrounded text with a canonical id: kept under the id, the text cleared.
            model_entity("Russian exporters", EXPORTERS_QUOTE, canonical_id="RU:EXPORTERS"),
            event_type="other",
        ),
    )
    attempt(directory, "012-haiku.json", haiku, "d4", ok=False, annotation=None)
    attempt(directory, "013-haiku.json", haiku, "d5", clean_text="Short stub", annotation=None)
    attempt(directory, "014-haiku.json", haiku, "d6", raw_output=model_output(coal))  # only haiku
    return directory


def test_matched_annotation_comparison_pairs_only_shared_revisions(tmp_path: Path) -> None:
    report = rescore_directory(overlapping_seats(tmp_path)).as_dict()
    (c,) = report["comparisons"]["annotation"]
    terra, haiku = "bulk-gpt-6.1-terra", "bulk-claude-haiku-5-5"
    assert c["seats"] == [haiku, terra] and c["available"] is True and c["reason"] is None
    assert (c["documents_matched"], c["matched_documents"]) == (2, ["d2", "d3"])
    assert c["per_seat"][terra] == {
        "v2_kept": 2,
        "v2_discarded": 0,
        "entities_kept": 4,
        "entities_dropped": 0,
        "dropped_by_reason": {},
    }
    assert c["per_seat"][haiku] == {
        "v2_kept": 2,
        "v2_discarded": 0,
        "entities_kept": 3,
        "entities_dropped": 1,
        "dropped_by_reason": {"unresolved_text_not_in_document": 1},
    }
    # haiku's d4 is unrecoverable (listed); d1 was never attempted by haiku; d5 is a stub.
    assert c["unavailable_by_seat"][haiku] == {
        "unrecoverable": ["d4"],
        "prefilter_skipped": 0,
        "not_attempted": 1,
    }
    assert c["unavailable_by_seat"][terra]["not_attempted"] == 1  # d6
    assert c["prefilter_skipped_both"] == 1
    # d2: shared coal (direction agrees), exporters only terra (haiku's was dropped).
    # d3: shared coal (directions differ) and unresolved RU:EXPORTERS; event types differ.
    agreement = c["agreement"]
    assert {
        k: v for k, v in agreement.items() if k not in {"registry_targets", "signals", "surfaces"}
    } == {
        "both_kept": 2,
        "event_type_agree": 1,
        "targets_shared": 3,
        "targets_only": {haiku: 0, terra: 1},
        "target_jaccard": 0.75,
        "direction_compared": 2,
        "direction_agree": 1,
    }
    seats = by_seat(report["seats"])
    assert seats[haiku]["unresolved_text_cleared"] == 1
    assert seats[haiku]["unresolved_text_not_in_document"] == 2  # one dropped, one cleared
    avail = by_seat(report["availability"]["annotation"])
    assert avail[haiku] == {
        "seat": haiku,
        "attempts": 5,
        "document_revisions": 5,
        "rescorable": 3,
        "unrecoverable": 1,
        "prefilter_skipped": 1,
        "repeated_attempts": 0,
    }
    assert report["paid_calls"] == 0


def test_matched_triage_comparison_reports_confusion_on_shared_revisions(tmp_path: Path) -> None:
    haiku, terra = "triage-claude-haiku-5-5", "triage-gpt-6.1-terra"
    rows = {
        "d1": [verdict(haiku, True, "news"), verdict(terra, True, "news")],
        "d2": [verdict(haiku, True, "analysis"), verdict(terra, False, "stub")],
        "d3": [verdict(haiku, False, "boilerplate"), verdict(terra, False, "boilerplate")],
        "d4": [verdict(haiku, False, "stub")],
        "d5": [verdict(terra, True, "news"), verdict(haiku, None)],  # haiku: no verdict
        "d6": [verdict(haiku, False, "stub"), verdict(terra, True, "analysis")],
    }
    for i, (doc_id, entries) in enumerate(rows.items()):
        attempt(tmp_path, f"{i:03d}-bulk-a.json", "bulk-a", doc_id, triage=entries)
    # d1 repeated in another attempt file: still one matched revision.
    attempt(tmp_path, "100-bulk-b.json", "bulk-b", "d1", triage=rows["d1"])
    report = rescore_directory(tmp_path, compare_triage=[(haiku, terra)]).as_dict()
    (c,) = report["comparisons"]["triage"]
    assert c == {
        "task": "triage",
        "seats": [haiku, terra],
        "available": True,
        "reason": None,
        "documents_matched": 4,
        "matched_documents": ["d1", "d2", "d3", "d6"],
        "worth_annotating_agree": 2,
        "worth_annotating_agreement_rate": 0.5,
        "confusion": {"yes_yes": 1, "yes_no": 1, "no_yes": 1, "no_no": 1},
        "doc_class_agree": 2,
        "decided_by_one_only": {haiku: 1, terra: 1},
    }


def test_a_pair_without_data_is_reported_unavailable_with_its_reason(tmp_path: Path) -> None:
    overlapping_seats(tmp_path)
    report = rescore_directory(
        tmp_path,
        compare=[("bulk-gpt-6.1-terra", "bulk-claude-haiku-5-5"), ("bulk-gpt-6.1-terra", "nope")],
        compare_triage=[("triage-claude-haiku-5-5", "triage-gpt-6.1-terra")],
    ).as_dict()
    available, missing = report["comparisons"]["annotation"]
    assert available["available"] is True and available["documents_matched"] == 2
    assert missing == {
        "task": "annotation",
        "seats": ["bulk-gpt-6.1-terra", "nope"],
        "available": False,
        "reason": "no outputs for seat nope on task annotation",
    }
    assert report["comparisons"]["triage"] == [
        {
            "task": "triage",
            "seats": ["triage-claude-haiku-5-5", "triage-gpt-6.1-terra"],
            "available": False,
            "reason": "no decisions for seat triage-claude-haiku-5-5 on task triage; "
            "no decisions for seat triage-gpt-6.1-terra on task triage",
        }
    ]
    assert report["availability"]["triage"] == []


def test_seats_without_a_shared_revision_are_unavailable_not_zero(tmp_path: Path) -> None:
    coal = model_entity("Coal mining", COAL_QUOTE)
    attempt(tmp_path, "000-a.json", "seat-a", "d1", raw_output=model_output(coal))
    attempt(tmp_path, "001-b.json", "seat-b", "d2", raw_output=model_output(coal))
    attempt(tmp_path, "002-b.json", "seat-b", "d1", ok=False, annotation=None)
    (c,) = rescore_directory(tmp_path).as_dict()["comparisons"]["annotation"]
    assert c["available"] is False and "agreement" not in c and "documents_matched" not in c
    assert c["reason"] == "no document revision with re-scorable outputs from both seats"
    assert c["unavailable_by_seat"]["seat-b"]["unrecoverable"] == ["d1"]
    # A single triage seat or none: the comparison is unavailable, not zero.
    (t,) = rescore_directory(tmp_path).as_dict()["comparisons"]["triage"]
    assert t["available"] is False and t["reason"].startswith("fewer than two seats")


def test_rescore_cli_json_and_text_include_comparisons(tmp_path: Path) -> None:
    overlapping_seats(tmp_path)
    runner = CliRunner()
    pair = "bulk-gpt-6.1-terra,bulk-claude-haiku-5-5"
    args = ["rescore", str(tmp_path), "--compare", pair, "--compare-triage", "t-a,t-b"]
    as_json = runner.invoke(annotate_app, [*args, "--json"])
    assert as_json.exit_code == 0, as_json.output
    data = json.loads(as_json.output)
    (annotation_cmp,) = data["comparisons"]["annotation"]
    assert annotation_cmp["seats"] == ["bulk-gpt-6.1-terra", "bulk-claude-haiku-5-5"]
    assert annotation_cmp["documents_matched"] == 2
    (triage_cmp,) = data["comparisons"]["triage"]
    assert triage_cmp["available"] is False and "no decisions for seat t-a" in triage_cmp["reason"]
    assert {row["seat"] for row in data["availability"]["annotation"]} == {
        "bulk-gpt-6.1-terra",
        "bulk-claude-haiku-5-5",
    }
    assert data["paid_calls"] == 0 and data["limitation"] == LIMITATION
    text = runner.invoke(annotate_app, args)
    assert text.exit_code == 0, text.output
    assert "Matched comparisons" in text.output and "2 matched revisions" in text.output
    assert "triage t-a vs t-b: UNAVAILABLE (no decisions for seat t-a" in text.output
    bad = runner.invoke(annotate_app, ["rescore", str(tmp_path), "--compare", "only-one"])
    assert bad.exit_code == 2 and "SEAT_A,SEAT_B" in bad.output
