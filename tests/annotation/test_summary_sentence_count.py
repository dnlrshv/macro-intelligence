"""Q9c: summary_en sentence counter must not split on initials, abbreviations, decimals or rating notations.

The 2026-11-17 bake-off failed every model on document 7344b6af-e177-... (an NKR rating withdrawal for
"AO im. T. G. Shevchenko") with "summary_en must be at most 2 sentences"; the summaries below are the
models' actual outputs for that document.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mi.annotation import AnnotationPayload, count_sentences

# Real bake-off summaries for doc 7344b6af (each failed validation before Q9c).
BAKEOFF_7344B6AF = [
    (
        "NKR withdrew the credit rating (BB+.ru, stable outlook) and the outlook of JSC named after "
        "T. G. Shevchenko, an agricultural company in Krasnodar Krai, because the agreement term ended.",
        1,
    ),
    (
        "NKR withdrew, without affirmation, its BB+.ru/stable credit rating of Krasnodar agricultural "
        "producer AO im. T. G. Shevchenko because the rating agreement expired.",
        1,
    ),
    (
        "NCR withdrew the BB+.ru credit rating and stable outlook of JSC named after T. G. Shevchenko "
        "without reaffirming them because the rating agreement expired.",
        1,
    ),
    (
        "NKR withdrew the credit rating and outlook of JSC named after T. G. Shevchenko without "
        "affirmation because the rating contract expired. The prior rating was BB+.ru with a stable outlook.",
        2,
    ),
]


@pytest.mark.parametrize(("summary", "expected"), BAKEOFF_7344B6AF)
def test_bakeoff_rating_withdrawal_summaries_count_correctly(summary: str, expected: int) -> None:
    assert count_sentences(summary) == expected


@pytest.mark.parametrize(("summary", "_expected"), BAKEOFF_7344B6AF)
def test_bakeoff_rating_withdrawal_summaries_pass_annotation_validation(
    summary: str, _expected: int
) -> None:
    payload = AnnotationPayload.model_validate(
        {
            "event_type": "rating",
            "is_new_information": True,
            "surprise": 0,
            "summary_en": summary,
            "entities": [],
        }
    )
    assert payload.summary_en == summary


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        # chains of personal-name initials, Latin, Cyrillic and accented
        ("A. B. Ivanov was appointed CEO of PJSC Alpha.", 1),
        ("АО им. Т. Г. Шевченко лишилось рейтинга. Рейтинг был BB+.ru.", 2),
        ("S&P appointed É. J. Martin. Shares rose.", 2),
        # abbreviations, also when glued to a dash or bracket
        ("The bank hired a new CFO—Dr. Smith. Shares rose.", 2),
        ("Mr. Smith of Alpha Co. Ltd. said Q3 revenue fell. Margins held.", 2),
        ("Shares rose. A. B. Ivanov resigned.", 2),
        ("The board appointed L. Évrard as CFO. Shares rose.", 2),
        (
            "The fund cut its position in «Nebius Group N.V.» Class A shares. Its cash balance rose.",
            2,
        ),
        (
            "The filing cited “substantial doubt ...” KPMG raised about the bank’s ability to "
            "continue as a going concern. Shares fell.",
            2,
        ),
        (
            "UBS’s report “What’s Next for U.S. Banks?” (published Tuesday) warned of higher "
            "credit losses. Bank shares fell.",
            2,
        ),
        (
            "Sasken Communication Technologies (Shanghai) Co.Ltd. (a subsidiary) won a new "
            "contract. Parent shares rose.",
            2,
        ),
        ("Lukoil posted higher revenue in\u2028the first half. Shares rose.", 2),
        ("U.S. Treasury yields rose. The dollar was flat.", 2),
        ("Revenue reached RUB 5 bln. (USD 50 million). Margins held.", 2),
        # decimals and rating notations
        ("Expert RA affirmed ruAA- (stable) and A+(RU); the key rate is 16.5%.", 1),
        ("Moody's cut the rating to Baa2.ru from A3.ru after leverage rose 2.75 times.", 1),
    ],
)
def test_initials_abbreviations_decimals_and_ratings_do_not_split(
    summary: str, expected: int
) -> None:
    assert count_sentences(summary) == expected


@pytest.mark.parametrize(
    "summary",
    [
        "Expert RA upgraded Alpha to ruAA-. The outlook is stable. Bonds rallied.",
        # a lone capital or an abbreviation that can end a sentence still does (Codex review)
        "The company issued Series B. Proceeds repaid debt. Shares rose.",
        "Margins fell by 2 pp. Revenue rose. Shares gained.",
        "The report was published by A.K.R.A. It covers banks. Bank stocks fell.",
        "The lender acquired Alpha LLC. The deal closed. Shares rose.",
        "The bonds mature in Dec. The issuer will refinance. Yields fell.",
        # a rating grade before a surname is not a name chain; a ticker "IM" is not "im." (round 3)
        "Fitch downgraded the issuer to B. B. Riley cut its price target. Shares fell.",
        "The notes are linked to RACE IM. The coupon is 8%. Principal is at risk.",
        # round 4: "a rating of B." and a ticker suffix are not initials either
        "Fitch assigned the issuer a rating of B. J. de Vries, its CFO, said it would refinance. "
        "Its bonds fell.",
        "The fund added BRK-B. B. Riley Financial was its largest sale. Cash holdings rose.",
        # round 5: a sentence may end inside closing quotes
        "The CEO said the outlook was “uncertain.” Investors cut exposure. Shares fell.",
        # round 7: the "U." of "U.S." does not extend a chain of initials
        "Fitch said the issuer’s long-term rating remains A. U.S. investors pared their exposure. "
        "Bond yields rose.",
        "Fitch rated it B. Moody's followed. Shares fell.",
        "A. B. Ivanov was appointed CEO. The board approved it. Shares rose 2.5%.",
        "NKR withdrew the rating of AO im. T. G. Shevchenko. The agreement expired. It was BB+.ru.",
        "U.S. sales rose. Europe fell! Was it the dollar?",
        "First line.\nSecond line.\nThird line.",
    ],
)
def test_genuine_three_sentence_summaries_are_still_rejected(summary: str) -> None:
    assert count_sentences(summary) >= 3
    with pytest.raises(ValidationError, match="summary_en must be at most 2 sentences"):
        AnnotationPayload.model_validate(
            {
                "event_type": "rating",
                "is_new_information": True,
                "surprise": 0,
                "summary_en": summary,
                "entities": [],
            }
        )


def test_initials_after_a_titlecase_word_are_not_a_name_chain() -> None:
    # "Series B." ends a sentence even though "C." follows (Codex review round 2).
    summary = "The issuer sold Series B. C. Smith led the deal. Shares rose."
    assert count_sentences(summary) >= 3
    with pytest.raises(ValidationError, match="summary_en must be at most 2 sentences"):
        AnnotationPayload.model_validate(
            {
                "event_type": "rating",
                "is_new_information": True,
                "surprise": 0,
                "summary_en": summary,
                "entities": [],
            }
        )
