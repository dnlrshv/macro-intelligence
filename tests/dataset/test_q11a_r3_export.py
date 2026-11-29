"""Q11a Round 3: the malformed-entity-list marker survives the Q5 export's withholding of model text
(pure, no database)."""

from __future__ import annotations

import json

from mi.annotation.validation import validate_annotation_v2
from mi.dataset.build import _withhold_validation_text


def test_the_invalid_entity_list_marker_keeps_its_index_and_reason_when_withheld() -> None:
    """Advisor ruling: the export's validation allowlist keeps a drop's index and reason, so the
    ``invalid_entity_list`` marker survives withholding while the raw value is fingerprinted."""
    raw = {
        "event_type": "other",
        "is_new_information": False,
        "surprise": 0,
        "summary_en": "The bank published a note.",
        "entities": "none worth naming",
    }
    record = validate_annotation_v2(raw, "The bank published a note.").record()
    withheld = _withhold_validation_text(record)
    (marker,) = withheld["dropped"]
    assert marker["index"] is None and marker["reason"] == "invalid_entity_list"
    assert "entity" not in marker and "detail" not in marker and marker["withheld_sha256"]
    assert (
        withheld["status"],
        withheld["entities_in"],
        withheld["entities_kept"],
        withheld["dropped_entities"],
    ) == ("ok", 0, 0, 1)
    assert "none worth naming" not in json.dumps(withheld)
