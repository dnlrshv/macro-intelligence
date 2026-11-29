from datetime import UTC, datetime

import pytest

from mi.dataset.policy import consensus, split_stories


def annotation(seat, stamp, *, ok=True, version=1, surprise=1, sentiment=0.5):
    return {
        "id": f"{seat}-{stamp}",
        "seat": seat,
        "provider": "test",
        "created_at": stamp,
        "ok": ok,
        "content_version": version,
        "event_type": "earnings",
        "is_new_information": True,
        "surprise": surprise,
        "summary_en": "A summary.",
        "entities": [
            {
                "kind": "ticker",
                "target_id": "ABC",
                "unresolved_text": None,
                "direction": 1,
                "magnitude": 2,
                "sentiment": sentiment,
                "expected_horizon": "days",
                "confidence": 0.8,
                "evidence_quote": "quoted",
                "char_start": 0,
                "char_end": 6,
            }
        ],
    }


def test_consensus_equal_seat_weights_latest_success_current_revision_and_evidence():
    rows = [
        annotation("a", "1", surprise=-2),
        annotation("a", "2", surprise=2),
        annotation("b", "1", surprise=0, sentiment=-0.5),
        annotation("a", "3", ok=False),
        annotation("c", "1", version=2),
    ]
    result = consensus(rows, content_version=1)
    assert result["annotation_ids"] == ["a-2", "b-1"]
    assert result["surprise"] == 1
    assert result["entities"][0]["sentiment"] == 0
    assert result["entities"][0]["evidence"][0]["evidence_quote"] == "quoted"
    assert consensus(list(reversed(rows)), content_version=1) == result
    assert consensus([], content_version=1) is None


def test_consensus_categorical_ties_and_duplicate_entities_do_not_add_votes():
    a, b = annotation("a", "1"), annotation("b", "1")
    a["entities"].append(dict(a["entities"][0], sentiment=-0.5))
    b.update(event_type="other", is_new_information=False)
    b["entities"][0].update(direction=-1, expected_horizon="weeks")
    result = consensus([b, a], content_version=1)
    assert result["event_type"] == "earnings"
    assert result["is_new_information"] is False
    assert result["entities"][0]["direction"] == -1
    assert result["entities"][0]["sentiment"] == 0.25
    assert result["entities"][0]["expected_horizon"] == "days"


def test_consensus_separates_canonical_only_v2_entities_from_each_other_and_resolved_targets():
    a, b = annotation("a", "1", sentiment=0.8), annotation("b", "1", sentiment=0.2)
    first = dict(a["entities"][0], target_id=None, canonical_id="ABC", sentiment=-0.6)
    second = dict(first, canonical_id="OTHER", sentiment=-1)
    a["entities"].extend([first, second])
    b["entities"].append(dict(first, sentiment=-0.2))

    result = consensus([a, b], content_version=1)

    entities = result["entities"]
    assert len(entities) == 3
    assert sorted((e["canonical_id"], e["seat_count"]) for e in entities) == [
        ("ABC", 2),
        ("ABC", 2),
        ("OTHER", 1),
    ]
    assert sorted(e["sentiment"] for e in entities) == pytest.approx([-1, -0.4, 0.5])


def sighting(id, publisher, day, story=None):
    return {
        "id": id,
        "publisher": publisher,
        "split_at": datetime(2026, 1, day, tzinfo=UTC),
        "story_cluster_id": story,
    }


def test_publisher_time_split_collapses_stories_and_excludes_crossovers():
    docs = [
        sighting("a", "a", 1),
        sighting("b", "a", 2, "shared"),
        sighting("c", "z", 3, "shared"),
        sighting("d", "z", 4),
    ]
    result, cutoff = split_stories(docs, test_fraction=0.5)
    assert cutoff.isoformat() == "2026-01-03"
    assert result == {"document:a": "train", "shared": "excluded", "document:d": "test"}


@pytest.mark.parametrize("fraction", [0, 1, -0.1])
def test_invalid_split_fraction_fails_closed(fraction):
    with pytest.raises(ValueError):
        split_stories([sighting("a", "a", 1), sighting("b", "z", 2)], test_fraction=fraction)


def test_insufficient_publishers_fails_closed():
    with pytest.raises(ValueError, match="publishers"):
        split_stories([sighting("a", "a", 1)], test_fraction=0.2)


def test_same_publisher_story_spanning_time_boundary_is_excluded():
    result, _ = split_stories(
        [
            sighting("a", "a", 1, "shared"),
            sighting("b", "a", 3, "shared"),
            sighting("c", "a", 2),
            sighting("d", "z", 4),
        ],
        test_fraction=0.5,
    )
    assert result == {"shared": "excluded", "document:c": "train", "document:d": "test"}


@pytest.mark.parametrize(
    "data",
    [
        {"validation": {"all_entities_dropped": True}},
        {"validation": {"status": "discarded", "entities_in": 0, "entities_kept": 0}},
        {"status": "discarded"},
    ],
)
def test_direct_consensus_excludes_invalid_latest_vote_but_keeps_genuine_empty(data):
    older, empty, invalid = annotation("a", "1"), annotation("b", "1"), annotation("a", "2")
    invalid.update(data=data, entities=[])
    empty.update(
        data={"validation": {"status": "ok", "entities_in": 0, "entities_kept": 0}}, entities=[]
    )
    assert consensus([older, empty, invalid], content_version=1)["annotation_ids"] == ["a-1", "b-1"]
