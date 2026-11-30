import json
import signal
import subprocess
import sys
from textwrap import dedent
from uuid import uuid4

import pytest

from mi.annotation.selection import SelectionPolicy
from mi.annotation.triage import triage_document
from mi.db.models import Document


def document(body):
    return Document(id=uuid4(), clean_text=body, content_version=1)


@pytest.mark.parametrize(
    "front",
    [
        "Table of contents\nIntroduction ........ 3\nMarkets ........ 7",
        "Disclaimer\nThis document is for informational purposes only.",
        "Glossary and abbreviations\nGDP: gross domestic product",
    ],
)
def test_front_matter_lead(front):
    body = front + "\n\nInflation fell to 3 percent as the central bank cut rates."
    lead = triage_document(document(body), source_slug="test", policy=SelectionPolicy())
    assert lead.text.startswith("Inflation fell")
    assert lead.meta["lead_offset"] == len(front) + 2
    assert lead.meta["lead_skipped"] == "front_matter"


def test_normal_and_front_only():
    normal = "The central bank cut rates today."
    lead = triage_document(document(normal), source_slug="test", policy=SelectionPolicy())
    assert lead.text == normal and lead.meta["lead_offset"] == 0
    front = "Disclaimer\nThis document is for informational purposes only."
    lead = triage_document(document(front), source_slug="test", policy=SelectionPolicy())
    assert lead.text == front and lead.meta["front_matter_only"] is True


@pytest.mark.parametrize(
    "front",
    [
        "GLOBAL ECONOMIC OUTLOOK\nResearch Department\nNovember 2026\n\f\n\nContents\nMarkets ........ 7",
        "Contents\n\nExecutive summary ........ 3\n\n1. Markets ........ 7\n\n2. Risks ........ 12",
        "This document is provided for informational purposes only and is not investment advice.",
        "GDP — gross domestic product\nCPI — consumer price index\nPMI — purchasing managers index",
        "© 2026 Example Bank. All rights reserved. Not for distribution to retail investors.",
    ],
)
def test_realistic_front_matter_blocks(front):
    passage = "Inflation fell to 3 percent as the central bank cut rates."
    lead = triage_document(
        document(front + "\n\n" + passage), source_slug="test", policy=SelectionPolicy()
    )
    assert lead.text == passage
    assert lead.meta["lead_offset"] == len(front) + 2


def test_bounded_scan_fails_open_and_preserves_short_wire():
    front = "Contents\n\n" + ("Markets ........ 7\n\n" * 2400)
    body = front + "Inflation fell to 3 percent."
    lead = triage_document(document(body), source_slug="test", policy=SelectionPolicy())
    assert lead.text == body[: SelectionPolicy().lead_chars]
    assert lead.meta["front_matter_only"] is True
    wire = "CPI rose 3%."
    lead = triage_document(document(wire), source_slug="test", policy=SelectionPolicy())
    assert lead.text == wire and lead.meta["lead_offset"] == 0


@pytest.mark.parametrize(
    "body",
    [
        "Содержание нового пакета санкций ЕС затрагивает экспорт СПГ.\n\nФото: ТАСС",
        "Contents of the leaked Treasury memo point to wider tariff exemptions.\n\nReporting by Jane Doe.",
        "Copyright dispute between publishers and AI labs escalates with $3bn claim.\n\nPhoto: Reuters",
        "Disclaimer raises concerns about the central bank's independence.\n\nPhoto: Reuters",
        "Not for distribution in the US. The CBR raised rates by 200 bps.\n\nContacts: Research",
        "This publication analyses monetary policy.\nRates rose 200 bps.\nThis is not investment advice.\n\nContacts: Research",
    ],
)
def test_substantive_front_matter_lookalikes_survive(body):
    lead = triage_document(document(body), source_slug="test", policy=SelectionPolicy())
    assert lead.text == body[: SelectionPolicy().lead_chars]
    assert lead.meta["lead_offset"] == 0
    assert lead.meta["front_matter_only"] is False


def test_single_newline_front_matter_preserves_substantive_passage():
    front = "Not for distribution in the US."
    passage = "CBR hiked the key rate by 200 bps to 21% and signalled further tightening in Q4."
    body = front + "\n" + passage + "\n\nContacts: Moscow Research"
    lead = triage_document(document(body), source_slug="test", policy=SelectionPolicy())
    assert lead.text.startswith(passage)
    assert lead.meta["lead_offset"] == len(front) + 1
    assert lead.meta["front_matter_only"] is False


@pytest.mark.parametrize(
    "front",
    [
        "Table of contents\n" + "Markets ........ 7\n" * 200,
        "Disclaimer\nThis document is for informational purposes only.\n\n",
        "Disclaimer\nThis document is for informational purposes only.  \n \t\n",
        "GLOBAL ECONOMIC OUTLOOK\nResearch Department\nNovember 2026\n\f\n\nContents\nMarkets ........ 7\n",
    ],
    ids=["contents", "disclaimer", "padded-disclaimer", "title"],
)
def test_lead_reaches_substantive_lines_in_long_blocks(front):
    passage = "CBR hiked the key rate by 200 bps to 21%.\n" * 500
    policy = SelectionPolicy()
    lead = triage_document(document(front + passage), source_slug="test", policy=policy)
    assert lead.text == passage[: policy.lead_chars]
    assert lead.meta["lead_offset"] == len(front)
    assert lead.meta["lead_skipped"] == "front_matter"
    assert lead.meta["front_matter_only"] is False


@pytest.mark.parametrize("crosses_boundary", [False, True])
def test_substantive_line_at_scan_boundary(crosses_boundary):
    front = "Table of contents\n" + "Markets ........ 7\n" * 1020
    passage = "Inflation fell to 3 percent."
    padding = 40_000 - len(front) - len(passage) - len("Other markets7\n")
    front += "Other markets" + " " * (padding + int(crosses_boundary)) + "7\n"
    body = front + passage + "\nAnother paragraph."
    policy = SelectionPolicy()
    lead = triage_document(document(body), source_slug="test", policy=policy)
    assert lead.meta["front_matter_only"] is crosses_boundary
    assert lead.meta["lead_offset"] == (0 if crosses_boundary else len(front))
    assert lead.text == (body[: policy.lead_chars] if crosses_boundary else body[len(front) :])


def test_incomplete_line_does_not_disqualify_unlabelled_glossary():
    body = "GDP: gross domestic product\nCPI: consumer price index\n" + "Substantive text " * 3000
    policy = SelectionPolicy()
    lead = triage_document(document(body), source_slug="test", policy=policy)
    assert lead.text == body[: policy.lead_chars]
    assert lead.meta["front_matter_only"] is True


def test_previous_v5_keeps_single_character_block_in_archived_cutoff():
    body = "Disclaimer\n\nX\n\n" + "Inflation fell to 3 percent.\n" * 1000
    policy = SelectionPolicy()
    lead = triage_document(document(body), source_slug="test", policy=policy, previous_v5=True)
    assert lead.text == body[: policy.lead_chars]
    assert lead.meta["lead_offset"] == 0
    assert lead.meta["front_matter_only"] is True


def assert_fast_unchanged_lead(renderer, *bodies):
    cpu_seconds = 1
    code = dedent(
        """\
        import json
        import signal
        import sys

        from mi.annotation import triage

        scan = getattr(triage, sys.argv[1])
        cpu_seconds = int(sys.argv[2])
        signal.signal(signal.SIGPROF, signal.SIG_DFL)
        for body in json.load(sys.stdin):
            # Start the CPU timer after imports and input preparation. The OS
            # can stop the child even if the scanner gets stuck inside re.
            signal.setitimer(signal.ITIMER_PROF, cpu_seconds)
            lead = scan(body, 1000)
            signal.setitimer(signal.ITIMER_PROF, 0)
            assert lead[:3] == (body[:1000], 0, False)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code, renderer, str(cpu_seconds)],
        input=json.dumps(bodies),
        text=True,
        timeout=300,
    )
    assert result.returncode != -signal.SIGPROF, f"{renderer} exceeded {cpu_seconds} s of CPU time"
    result.check_returncode()


def test_toc_hostile_padding_completes_promptly():
    assert_fast_unchanged_lead("_lead", "1." + " " * 10000 + "X", "A" * 10 + " " * 10000 + "X")


@pytest.mark.parametrize("renderer", ["_lead", "_expanded_v5_lead"])
@pytest.mark.parametrize("suffix", ["X", "X\nSubstantive text\f"], ids=["no-break", "later-break"])
def test_title_scan_with_years_and_padding_completes_promptly(renderer, suffix):
    body = "Title\n" + "2020" * 2490 + " " * 9990 + suffix
    assert_fast_unchanged_lead(renderer, body)


@pytest.mark.parametrize("options", [{}, {"previous_v5": True}, {"expanded_v5": True}])
def test_title_scan_accepts_long_date_line(options):
    front = (
        "Global economic outlook\n"
        + "Research Group " * 40
        + "November 2026\n\f \t\f\n\nContents\nMarkets ........ 7\n\n"
    )
    passage = "Inflation fell to 3 percent."
    lead = triage_document(
        document(front + passage), source_slug="test", policy=SelectionPolicy(), **options
    )
    assert lead.text == passage
    assert lead.meta["lead_offset"] == len(front)
    assert lead.meta["front_matter_only"] is False


def test_prompt_history_and_rules():
    from mi.annotation.triage import (
        TRIAGE_PROMPT,
        TRIAGE_PROMPT_V1,
        TRIAGE_PROMPT_V2,
        TRIAGE_PROMPT_V3,
        TRIAGE_PROMPT_V4,
        TRIAGE_PROMPT_VERSION,
    )
    from mi.llm.prompt import sha256_hex

    assert TRIAGE_PROMPT_VERSION == "triage-v8"
    assert [
        sha256_hex(p.strip())
        for p in (TRIAGE_PROMPT_V1, TRIAGE_PROMPT_V2, TRIAGE_PROMPT_V3, TRIAGE_PROMPT_V4)
    ] == [
        "79e12a0842786a4c5e48ddd788776cc93c438bc52a2930e4c2ddf74aa029cbb6",
        "9401cd58ebde3a2d1575d26d5e94a29891b86f4824f9df63f54e9e852d0d8c81",
        "827b6cfd6b77cdbbaec70617c33ff9b8021bdbb304b6d8d8f521a4e104290c4f",
        "2f5edba14fd0baa04ee80025286342a1b466f36e6c73a64d23178bc9396adac2",
    ]
    for phrase in (
        "plausible material",
        "Brevity alone",
        "изменение места хранения",
        "реквизиты для зачисления",
        "подача поручений",
        "broader market impact",
        "local incidents",
        "routine launches",
        "unit sales",
        "originating agency",
        "broker bond monitors",
        "headline-only",
        "general-news wires",
    ):
        assert phrase in TRIAGE_PROMPT


@pytest.mark.parametrize(
    "rule",
    [
        "economic, policy or named-issuer implication",
        "short wires carrying macro, policy or fiscal news are yes",
        "changing custody or storage bank, payment details",
        "order-submission instructions",
        "изменение места хранения валюты/ценных бумаг",
        "реквизиты для зачисления",
        "подача поручений",
        "local service outage or restoration notices",
        "accidents and local incidents",
        "routine launches",
        "unless the text establishes a broader market impact",
        "A named bank or\ngeneric sanctions risk alone does not establish impact",
        "consumer or luxury company's revenue, unit sales, exports\nor strategy are analysis, not lifestyle, and worth annotating",
        "data_release only for the originating agency, ministry or central-bank\npublication of the series",
        "news for wire or newspaper coverage, even citing official statistics",
        "analysis for market monitors, broker bond monitors and interpretive commentary even when opening\nbullets report auction results or macro figures",
        "forecast_or_house_view when the publisher's own\ntarget, recommendation or allocation is central",
        "stub only for headline-only items with no body\nparagraph",
        "rejected general-news wires about accidents, incidents or routine disruptions are other",
    ],
)
def test_v5_all_specified_rules(rule):
    from mi.annotation.triage import TRIAGE_PROMPT

    assert rule in TRIAGE_PROMPT


def test_revision_sample_and_review():
    from datetime import UTC, datetime

    from mi.annotation.selection import in_triage_audit_sample
    from mi.annotation.triage import triage_review_rows

    gate = {
        "document_id": "a",
        "content_version": 1,
        "seat": "gate",
        "worth_annotating": False,
        "status": "ok",
        "created_at": datetime(2026, 1, 1, tzinfo=UTC),
    }
    audit = {**gate, "seat": "audit"}
    rows = triage_review_rows([gate, audit], gate_seat="gate", fraction=1.0)
    assert len(rows) == 1 and rows[0]["sampled_gate_no"]
    assert rows[0]["disagreements"] == []
    audit["worth_annotating"] = True
    rows = triage_review_rows([gate, audit], gate_seat="gate", fraction=0.0)
    assert rows[0]["disagreements"] == ["audit"]
    gate["doc_class"] = "news"
    audit.update(worth_annotating=False, doc_class="analysis")
    rows = triage_review_rows([gate, audit], gate_seat="gate", fraction=0.0)
    assert rows[0]["disagreements"] == ["audit"]
    assert in_triage_audit_sample("a", 1, 0.5) == in_triage_audit_sample("a", 1, 0.5)
    assert any(
        in_triage_audit_sample("a", i, 0.5) != in_triage_audit_sample("a", 1, 0.5)
        for i in range(2, 100)
    )


def test_legacy_lead_renderer_preserves_old_input():
    body = "Disclaimer\nFor informational purposes only.\n\nInterest rates fell."
    lead = triage_document(
        document(body), source_slug="test", policy=SelectionPolicy(), legacy=True
    )
    assert lead.text == body
    assert "lead_offset" not in lead.meta
    assert "front_matter_only" not in lead.meta


@pytest.mark.parametrize("field, old_value", [("prompt_version", "v4"), ("template_sha", "old")])
def test_review_pairs_latest_audit_with_gate_epoch(field, old_value):
    from datetime import UTC, datetime, timedelta

    from mi.annotation.triage import triage_review_rows

    now = datetime(2026, 1, 1, tzinfo=UTC)
    gate = {
        "document_id": "a",
        "content_version": 1,
        "seat": "gate",
        "status": "ok",
        "worth_annotating": True,
        "created_at": now,
        "prompt_version": "v5",
        "template_sha": "new",
    }
    audit = {**gate, "seat": "audit", "worth_annotating": False}
    stale = {
        **audit,
        "created_at": now + timedelta(seconds=1),
        field: old_value,
    }
    rows = triage_review_rows([gate, audit, stale], gate_seat="gate", fraction=0)
    assert rows[0]["audits"]["audit"]["template_sha"] == "new"
    assert triage_review_rows([gate, stale], gate_seat="gate", fraction=0) == []
