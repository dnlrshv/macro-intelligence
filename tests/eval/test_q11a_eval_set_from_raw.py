"""Q11a: readers of already parsed eval sets accept the canonical frozen serializer's output."""

from __future__ import annotations

import pytest
import yaml

from mi.eval.schema import EvalDocument, EvalSet, eval_set_from_raw, serialize_eval_set


def frozen() -> EvalSet:
    return EvalSet(
        frozen=True,
        task="annotation",
        gold_version="g1",
        documents=[
            EvalDocument(
                id="00000000-0000-0000-0000-000000000001", publisher="p", published_at="2026-11-01"
            )
        ],
    )


def test_a_serialized_frozen_set_round_trips_with_its_checksum() -> None:
    raw = yaml.safe_load(serialize_eval_set(frozen(), ".yaml"))
    assert "sha256" in raw
    loaded = eval_set_from_raw(raw)
    assert [d.id for d in loaded.documents] == ["00000000-0000-0000-0000-000000000001"]


def test_a_tampered_frozen_set_or_unknown_key_is_refused() -> None:
    raw = yaml.safe_load(serialize_eval_set(frozen(), ".yaml"))
    raw["gold_version"] = "tampered"
    with pytest.raises(ValueError, match="checksum"):
        eval_set_from_raw(raw)
    with pytest.raises(ValueError):
        eval_set_from_raw({"documents": [], "surprise": 1})
