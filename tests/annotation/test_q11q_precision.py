import json
from pathlib import Path
from uuid import uuid4

import pytest

from mi.annotation import triage
from mi.annotation.selection import SelectionPolicy
from mi.db.models import Document

CASES = json.loads(
    (Path(__file__).parent / "fixtures/triage_financing_route_cases.json").read_text()
)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["doc_id"][:13])
def test_route_cases(case):
    actual = triage._financing_terms(case["text"])
    print(f"ROUTE {case['doc_id'][:13]} {'fire' if actual else 'drop'}")
    if case["expected"] != "either":
        assert actual == (case["expected"] == "fire")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Bond offering " + "x" * 400 + " ISIN RU000A1090N4", False),
        ("Bond offering\n\nISIN RU000A1090N4", False),
        ("Offering " + "x" * 200 + " bonds ISIN RU000A1090N4", True),
        ("Offering\nof bonds ISIN RU000A1090N4", True),
        ("Order book opens 12 December 2030", False),
        ("Bond offering ISIN RU000A1090N4", True),
        ("Notes to the consolidated financial statements: bond offering ISIN RU000A1090N4", False),
        ("Bond offering to issue an independent auditor’s report ISIN RU000A1090N4", False),
        ("Bond offering issues of social policy ISIN RU000A1090N4", False),
        ("Bond offering fee per page ISIN RU000A1090N4", False),
        ("Bond offering $500,000 after 50 years", False),
        ("Bond offering $5m", True),
        ("Bond offering 5-year bond", True),
        ("Bond offering order book opens 12 December 2030", True),
    ],
)
def test_specificity_and_windows(text, expected):
    assert triage._financing_terms(text) is expected


def test_sample_independent_of_forward():
    body = "Bond offering ISIN RU000A1090N4"
    doc = Document(id=uuid4(), clean_text=body, content_version=1)
    policy = SelectionPolicy(triage_audit_fraction=1.0)
    lead = triage.triage_document(doc, source_slug="test", policy=policy)
    decision = triage.TriagePayload(
        worth_annotating=False, doc_class="other", reason="fake", confidence=0.95
    )
    assert triage._review_reason(doc, lead, decision, policy) == (
        "financing_terms",
        "deterministic_sample",
    )


def test_v8_prompt_additions_and_identity():
    assert triage.TRIAGE_PROMPT_VERSION == "triage-v8"
    assert triage.TRIAGE_PROMPT.startswith(triage.TRIAGE_PROMPT_V7)
    assert triage.sha256_hex(triage.TRIAGE_PROMPT_V7.strip()) == (
        "f3d2fc9506ae5e02481253c400bcc64411560f0b973679ff86019b639b12f43b"
    )
    assert triage.sha256_hex(triage.TRIAGE_PROMPT.strip()) == triage.TRIAGE_TEMPLATE_SHA
    addition = triage.TRIAGE_PROMPT[len(triage.TRIAGE_PROMPT_V7) :]
    for phrase in (
        "auction result",
        "official statistic",
        "data_release",
        "news",
        "housing",
        "no concrete figure",
        "worth_annotating=false",
        "doc_class=other",
    ):
        assert phrase in addition


@pytest.mark.parametrize("term", ["$500,000", "50 years", "$ 2 7,461"])
def test_targeted_audit_rejects_bare_terms(term):
    body = term + " x" * 2000
    doc = Document(id=uuid4(), clean_text=body, content_version=1)
    policy = SelectionPolicy(triage_audit_fraction=0.0)
    lead = triage.triage_document(doc, source_slug="test", policy=policy)
    decision = triage.TriagePayload(
        worth_annotating=False, doc_class="other", reason="fake", confidence=0.95
    )
    assert triage._review_reason(doc, lead, decision, policy) == (None, None)


@pytest.mark.parametrize(
    "text",
    [
        "ISIN RU000A1090N4 bond issue an independent auditor's report",
        "$5m offering notes to the consolidated financial statements",
        "$5m bond offering note to the consolidated financial statements",
        "$5m bond offering issues of social policy",
        "ISIN RU000A1090N4 bond offering fee per page",
    ],
)
@pytest.mark.parametrize("prefix", ["", "x" * 500 + " "])
def test_exclusions_at_both_offsets(text, prefix):
    assert not triage._financing_terms(prefix + text)


@pytest.mark.parametrize("prefix", ["", "x" * 100 + " "])
def test_unrelated_fee_schedule_and_offering_fees(prefix):
    assert triage._financing_terms(
        prefix
        + "Treasury held a bond auction of $2 billion. "
        + "a" * 300
        + " Fee schedule: $5 per page."
    )
    assert triage._financing_terms(
        "Acme priced a $500 million bond offering before underwriting fees."
    )


@pytest.mark.parametrize(
    "text",
    [
        "The board discussed the issue on Monday. "
        + "a" * 340
        + " On Friday, Acme announced a bond offering of $500 million.",
        "Treasury bonds rallied on Monday. "
        + "a" * 345
        + " On Friday, Acme priced an offering of $500 million of 5-year notes.",
        "The paper studies issues of social policy. "
        + "a" * 200
        + " Separately, Acme priced a bond offering of $500 million.",
        "The company discussed an issue. "
        + "x" * 100
        + " Later it announced a placement "
        + "x" * 240
        + " of bonds for $500 million.",
    ],
)
def test_offering_after_unrelated_cues(text):
    assert triage._financing_terms(text)


@pytest.mark.parametrize(
    "text",
    [
        "The Fed discussed tapering its bond purchases by $5 billion.",
        "The bond portfolio was appraised at $5 billion.",
        "A bond replacement in the $5 billion portfolio.",
        "Addressing social issues through a series of documentaries funded by $1 million in donations.",
        "In a series of stories on policy issues, reporters tracked $5 million in grants.",
        "In a podcast series a panel discussed the issue of $5 million in grants.",
        "This was the final episode of a podcast series\nA panel discussed the issue of $5 million in grants.",
        "В финальной серии podcast рассказали про выпуск книги стоимостью 5 млн руб.",
        "Это конец серии\nA new podcast covered the issue of $5 million in grants.",
        "Note 8 - Leases: In 2016, FASB issued ASC 842. Lease assets totaled $6.0 million.",
        "Notes 8 - Leases: In 2016, FASB issued ASC 842. Lease assets totaled $6.0 million.",
        "Note that FASB issued ASC 842. Lease assets totaled $6.0 million.",
        "See the note to the financial statements regarding the $5 million issue.",
        "We note that the foundation issued $5 million in grants last year.",
        "Please note that the charity auction raised $2 million for the hospital.",
    ],
)
def test_financing_token_specificity(text):
    assert not triage._financing_terms(text)


@pytest.mark.parametrize(
    "text",
    [
        "Issuer X announced the reopening of US912828ZT04 at 99.5% of par.",
        "Placement of XS2345678901 with coupon 6.5%.",
        "Сбор заявок по выпуску RU000A1090N4 пройдет 12.12.2026.",
        "Offering of Series A at $5m.",
        "Offering of series 002P-03 at $5m.",
        "Offering of Series AA at $5m.",
        "Offering of Series CO-001 at $5m.",
        "Размещение выпуска серии БО-001Р-02 объемом 5 млрд руб.",
        "Размещение выпуска серии 002Р-03 объемом 5 млрд руб.",
        "Размещение выпуска СЕРИИ\tCO-001 объемом 5 млрд руб.",
    ],
)
def test_isin_and_named_series_as_instruments(text):
    assert triage._financing_terms(text)


@pytest.mark.parametrize(
    "text",
    [
        "Acme announced an offering of $500 million of 6.25% Senior Notes 2031.",
        "Tap offering of €300 million Senior Notes 2028 at 99.5% of par.",
        "Pricing of USD 1 billion Guaranteed Notes 2030 with yield 5.8%.",
        "Acme announced an offering of a 5-year note.",
        "Acme announced an offering of a 2.5 year note.",
        "Acme announced an offering of a 2,5-year note.",
    ],
)
def test_note_offering_instruments(text):
    assert triage._financing_terms(text)


@pytest.mark.parametrize("word", ["bonds ", "notes ", "офз ", "issue "])
def test_hostile_repeated_tokens_cpu_budget(word):
    import signal

    def timeout(*_args):
        raise AssertionError("financing detector exceeded CPU budget")

    previous = signal.signal(signal.SIGPROF, timeout)
    signal.setitimer(signal.ITIMER_PROF, 1)
    try:
        assert not triage._financing_terms((word * (40000 // len(word) + 1))[:40000])
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, previous)
