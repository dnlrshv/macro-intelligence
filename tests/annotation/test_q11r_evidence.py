"""Record actual comparator outcomes for the fixture evidence table."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mi.annotation import store
from mi.annotation.validation import validate_annotation_v2
from tests.annotation.test_q11a_store_db import output

FIXTURES = Path(__file__).parent / "fixtures"
CASES = [
    (file, case)
    for file in ("actual_comparator_cases.json", "actual_comparator_cases_t7.json")
    for case in json.loads((FIXTURES / file).read_text())
]


@pytest.mark.parametrize(
    ("file", "case"), CASES, ids=lambda x: x.get("case", "") if isinstance(x, dict) else x
)
def test_record_comparator_outcome(file, case):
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
    result = validate_annotation_v2(
        output(row), row["unresolved_text"] + "\n" + row["evidence_quote"], schema_version="v4"
    )
    outcome = "keep" if result.payload.entities else result.dropped[0]["reason"]
    if case["expected"] == "unbind":
        target = SimpleNamespace(id=row["canonical_id"], kind="rate")
        with patch.object(store, "_resolve_target_by_kind", return_value=(target, ())):
            bound, _ = store._resolve_entity_with_lookup(
                None, SimpleNamespace(**{"sector_code": None, **row}), as_of=None, cache={}
            )
        outcome += ";" + (bound or "unbound")
    print(f"Q11R_RESULT|{file}|{case['case']}|{outcome}")
    expected = case["expected"]
    if expected == "keep":
        assert outcome == "keep"
    elif expected == "drop":
        assert outcome == "actual_without_comparator"
    elif expected == "drop_sign":
        assert outcome == "actual_sign_mismatch"
    elif expected == "unbind":
        assert outcome.endswith(";unbound")
