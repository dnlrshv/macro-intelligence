"""Q11a Round 2 fixes to the Q5 training export (pure policy, no database): textless records take
their publisher's holdout membership as ``publisher_time_split`` assigned it, never as inferred
from story-level exclusions, and the consensus never selects a withheld summary."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from mi.dataset.policy import consensus, partition_stories, split_stories, textless_splits


def sighting(id_: str, publisher: str, day: int, story: str | None = None) -> dict:
    return {
        "id": id_,
        "publisher": publisher,
        "split_at": datetime(2026, 1, day, tzinfo=UTC),
        "story_cluster_id": story,
    }


def test_a_cross_publisher_story_does_not_move_a_training_publisher_into_test() -> None:
    """Round 2 review probe: an excluded crossover story made the textless path classify the
    training publisher ``a`` as held out, so its textless record after the cutoff went to test."""
    docs = [
        sighting("first-a", "a", 1, "crossed"),
        sighting("first-z", "z", 5, "crossed"),
        sighting("train-a", "a", 2),
        sighting("test-z", "z", 6),
    ]
    splits, cutoff, held = partition_stories(docs, test_fraction=0.5)
    assert (splits, cutoff) == split_stories(docs, test_fraction=0.5)
    assert splits == {"crossed": "excluded", "document:train-a": "train", "document:test-z": "test"}
    assert held == {"a": False, "z": True}  # the document-level assignment, not the story's
    late_a, early_a = sighting("late-a", "a", 7), sighting("early-a", "a", 1)
    late_z, early_z = sighting("late-z", "z", 7), sighting("early-z", "z", 1)
    placed = textless_splits([late_a, early_a, late_z, early_z], held, splits, cutoff)
    assert placed == {
        "late-a": "excluded",  # a training publisher after the cutoff: a time crossover
        "early-a": "train",
        "late-z": "test",
        "early-z": "excluded",  # a held publisher before the cutoff
    }


def test_a_held_publisher_seen_only_in_a_crossover_story_stays_held() -> None:
    """The other direction (Round 2 review, publisher ``z`` classified as a training publisher):
    the held publisher's only text before the cutoff is a sighting of an excluded crossover story;
    its textless record before the cutoff must not be placed in train."""
    docs = [
        sighting("a-1", "a", 1),
        sighting("a-3", "a", 3, "crossed"),
        sighting("z-5", "z", 5, "crossed"),
        sighting("z-4", "z", 4),
        sighting("a-5", "a", 5),
        sighting("z-6", "z", 6),
    ]
    splits, cutoff, held = partition_stories(docs, test_fraction=0.5)
    assert splits["crossed"] == "excluded" and cutoff.day == 5
    assert held == {"a": False, "z": True}
    textless = sighting("textless-z", "z", 2, "textless-heldout")
    assert textless_splits([textless], held, splits, cutoff) == {"textless-z": "excluded"}


def test_the_text_documents_are_not_a_holdout_membership() -> None:
    """The pre-fix call shape (the text documents instead of the publishers' membership) is
    refused, never silently inferred from story splits again."""
    docs = [sighting("a", "a", 1), sighting("z", "z", 4)]
    splits, cutoff = split_stories(docs, test_fraction=0.5)
    with pytest.raises(TypeError, match="partition_stories"):
        textless_splits([sighting("q", "a", 2)], docs, splits, cutoff)  # type: ignore[arg-type]


def test_an_unknown_publisher_is_excluded() -> None:
    docs = [sighting("a", "a", 1), sighting("z", "z", 4)]
    splits, cutoff, held = partition_stories(docs, test_fraction=0.5)
    assert textless_splits([sighting("q", "q", 1)], held, splits, cutoff) == {"q": "excluded"}


def _vote(seat: str, summary: str | None, **extra: object) -> dict:
    vote = {
        "id": f"{seat}-1",
        "seat": seat,
        "provider": "test",
        "created_at": "1",
        "ok": True,
        "content_version": 1,
        "event_type": "other",
        "is_new_information": False,
        "surprise": 0,
        "entities": [],
        **extra,
    }
    if summary is not None:
        vote["summary_en"] = summary
    return vote


def test_consensus_never_selects_a_withheld_summary() -> None:
    """A summary withheld from the export (its call crossed the export boundary) is a
    fingerprint: the consensus takes the first exportable summary in stable seat order."""
    withheld = _vote("a", None, summary_en_sha256="0" * 64)
    kept = _vote("b", "Kept summary.")
    assert consensus([withheld, kept], content_version=1)["summary_en"] == "Kept summary."
    assert consensus([withheld], content_version=1)["summary_en"] is None


def test_consensus_groups_withheld_surface_text_by_its_fingerprint() -> None:
    entity = {
        "kind": "ticker",
        "target_id": None,
        "unresolved_text_sha256": "1" * 64,
        "direction": 1,
        "magnitude": 1,
        "sentiment": 0.5,
        "expected_horizon": "days",
        "confidence": 0.5,
        "evidence_quote_sha256": "2" * 64,
        "char_start": 0,
        "char_end": 4,
    }
    other = {**entity, "unresolved_text_sha256": "3" * 64}
    result = consensus(
        [_vote("a", "S.", entities=[entity]), _vote("b", "S.", entities=[entity, other])],
        content_version=1,
    )
    rows = {row["unresolved_text_sha256"]: row for row in result["entities"]}
    assert set(rows) == {"1" * 64, "3" * 64}
    assert rows["1" * 64]["seat_count"] == 2 and rows["1" * 64]["unresolved_text"] is None
    evidence = rows["1" * 64]["evidence"][0]
    assert evidence["evidence_quote"] is None and evidence["evidence_quote_sha256"] == "2" * 64
