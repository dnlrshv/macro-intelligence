"""Response builders for the fake CLIs and shared test fixtures data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def claude_ok(text: str, *, input_tokens: int = 11, output_tokens: int = 7) -> dict[str, Any]:
    envelope = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": text,
        "usage": {
            "input_tokens": input_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": output_tokens,
        },
        "total_cost_usd": 0.0,
    }
    return {"stdout": json.dumps(envelope)}


def claude_error(message: str) -> dict[str, Any]:
    envelope = {"type": "result", "subtype": "success", "is_error": True, "result": message}
    return {"stdout": json.dumps(envelope), "exit": 1}


def codex_ok(text: str) -> dict[str, Any]:
    events = [
        {"type": "thread.started", "thread_id": "t"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
        {"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 5}},
    ]
    return {"stdout": "\n".join(json.dumps(e) for e in events), "last_message": text}


def codex_error(message: str) -> dict[str, Any]:
    events = [
        {"type": "error", "message": message},
        {"type": "turn.failed", "error": {"message": message}},
    ]
    return {"stdout": "\n".join(json.dumps(e) for e in events), "exit": 1}


def headless_ok(text: str) -> dict[str, Any]:
    envelope = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": text,
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    return {"stdout": json.dumps(envelope)}


SCHEMA: dict[str, Any] = {
    "$id": "test.answer/3",
    "type": "object",
    "properties": {"answer": {"type": "string"}, "score": {"type": "integer"}},
    "required": ["answer", "score"],
    "additionalProperties": False,
}
VALID = json.dumps({"answer": "yes", "score": 2})


def write_routing(path: Path, tasks: dict[str, list[Any]], **defaults: Any) -> Path:
    import yaml

    path.write_text(yaml.safe_dump({"version": 1, "defaults": defaults, "tasks": tasks}))
    return path
