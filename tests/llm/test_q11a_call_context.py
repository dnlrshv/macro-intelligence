"""Q11a call-context knobs of ``Provider.complete``: a repair cap for bounded follow-up calls,
tolerated per-item validation errors (no repair bought for an item the caller validates
itself), and caller metadata archived with each call record."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from llm_fakes import claude_ok, codex_ok

from mi.llm import rawlog
from mi.llm.context import call_context
from mi.llm.providers import ClaudeCLI, CodexCLI
from mi.llm.types import SchemaValidationError

ITEMS = {
    "$id": "test.items/1",
    "type": "object",
    "additionalProperties": False,
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["doc_id", "result"],
                "properties": {
                    "doc_id": {"type": "string"},
                    "result": {
                        "type": "object",
                        "required": ["score"],
                        "properties": {"score": {"type": "number", "maximum": 1}},
                    },
                },
            },
        }
    },
}
BAD_ITEM = json.dumps({"results": [{"doc_id": "a", "result": {"score": 1.1}}]})
BAD_ENVELOPE = json.dumps({"results": [{"doc_id": "a"}]})
TOLERATE = r"results/\d+/result(?:/|: )"


def test_a_caller_repair_cap_bounds_the_paid_attempts(fake_cli, data_root: Path) -> None:
    cli = fake_cli("claude", claude_ok("not json"))
    with call_context(max_repairs=0), pytest.raises(SchemaValidationError):
        ClaudeCLI("sonnet", max_repairs=2).complete("t", "p", ITEMS)
    assert len(cli.calls) == 1
    # Never raised above the provider's own bound.
    codex = fake_cli("codex", codex_ok("not json"))
    with call_context(max_repairs=5), pytest.raises(SchemaValidationError):
        CodexCLI("m", max_repairs=1).complete("t", "p", ITEMS)
    assert len(codex.calls) == 2


def test_tolerated_item_errors_are_accepted_without_a_repair(fake_cli, data_root: Path) -> None:
    cli = fake_cli("claude", claude_ok(BAD_ITEM))
    with call_context(tolerated_errors=TOLERATE):
        result = ClaudeCLI("sonnet", max_repairs=2).complete("t", "p", ITEMS)
    assert len(cli.calls) == 1
    assert result.data["results"][0]["result"]["score"] == 1.1
    (record,) = list(rawlog.read(rawlog.log_path()))
    assert record["status"] == "OK" and record["tolerated_validation_errors"] is True
    assert record["validation_errors"] and record["validation_errors"][0].startswith("results/0")


def test_errors_outside_the_tolerated_items_are_still_repaired(fake_cli, data_root: Path) -> None:
    cli = fake_cli("claude", claude_ok(BAD_ENVELOPE))
    with call_context(tolerated_errors=TOLERATE), pytest.raises(SchemaValidationError):
        ClaudeCLI("sonnet", max_repairs=1).complete("t", "p", ITEMS)
    assert len(cli.calls) == 2
    statuses = [r["status"] for r in rawlog.read(rawlog.log_path())]
    assert statuses == ["INVALID", "INVALID"]


def test_caller_metadata_is_archived_with_every_attempt(fake_cli, data_root: Path) -> None:
    fake_cli("claude", claude_ok("not json"), claude_ok(BAD_ITEM.replace("1.1", "0.5")))
    with call_context(caller_metadata={"selection": {"a": {"audit": True}}}):
        ClaudeCLI("sonnet", max_repairs=1).complete("t", "p", ITEMS)
    records = list(rawlog.read(rawlog.log_path()))
    assert [r["caller"] for r in records] == [{"selection": {"a": {"audit": True}}}] * 2


def test_invalid_knobs_fail_before_any_call() -> None:
    with pytest.raises(ValueError, match="max_repairs"), call_context(max_repairs=-1):
        pass
    with pytest.raises(re.error), call_context(tolerated_errors="("):
        pass
