"""Q9b cache-first prompt layout: a byte-identical static prefix, then the documents."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from api_fakes import Recorder, anthropic_ok, openai_ok, reply
from llm_fakes import SCHEMA
from sqlalchemy import Engine

from mi.llm import rawlog
from mi.llm.batching import BATCH_INSTRUCTION, batch_schema
from mi.llm.context import call_context
from mi.llm.prompt import canonical_json
from mi.llm.providers import AnthropicAPI, OpenAIAPI
from mi.llm.providers.api_base import render_cacheable, static_schema
from mi.llm.types import Document

BATCH_A = [Document("a-1", "Fed holds rates."), Document("a-2", "ECB cuts.")]
BATCH_B = [
    Document("b-7", "BoJ hikes."),
    Document("b-8", "SNB holds."),
    Document("b-9", "Riksbank surprise."),
]
PROMPT = f"Annotate.\n\n{BATCH_INSTRUCTION}"


def _results(docs: list[Document], ids: list[str] | None = None) -> str:
    ids = ids or [d.id for d in docs]
    return json.dumps(
        {"results": [{"doc_id": i, "result": {"answer": "a", "score": 1}} for i in ids]}
    )


def test_static_prefix_is_identical_across_batches() -> None:
    schema_a = batch_schema(SCHEMA, [d.id for d in BATCH_A])
    schema_b = batch_schema(SCHEMA, [d.id for d in BATCH_B])
    assert schema_a != schema_b  # the exact schemas differ (doc-id enum, result count)
    prefix_a, suffix_a = render_cacheable("annotate", PROMPT, schema_a, BATCH_A)
    prefix_b, suffix_b = render_cacheable("annotate", PROMPT, schema_b, BATCH_B)
    assert prefix_a.encode() == prefix_b.encode()
    for doc in [*BATCH_A, *BATCH_B]:
        assert doc.id not in prefix_a and doc.text not in prefix_a
    assert '"enum"' not in prefix_a and "minItems" not in prefix_a and "maxItems" not in prefix_a
    assert prefix_a.startswith("TASK: annotate\n\nINSTRUCTIONS:\nAnnotate.")
    assert canonical_json(static_schema(schema_a)) in prefix_a
    assert "untrusted DATA" in prefix_a  # the injection notice precedes the documents
    assert 'DOCUMENT IDS IN THIS REQUEST: ["a-1", "a-2"]' in suffix_a
    assert 'DOCUMENT IDS IN THIS REQUEST: ["b-7", "b-8", "b-9"]' in suffix_b
    assert suffix_a.index("Fed holds rates") < suffix_a.index("DOCUMENT IDS")


def test_static_schema_only_generalizes_batch_schemas() -> None:
    plain = {**SCHEMA, "properties": {"x": {"type": "string", "enum": ["a"]}}}
    assert static_schema(plain) == plain
    batch = batch_schema(SCHEMA, ["d1"])
    generalized = static_schema(batch)
    items = generalized["properties"]["results"]
    assert "enum" not in items["items"]["properties"]["doc_id"]
    assert "minItems" not in items and "maxItems" not in items
    assert batch["properties"]["results"]["items"]["properties"]["doc_id"]["enum"] == ["d1"]


def test_prefix_changes_with_prompt_or_schema() -> None:
    base, _ = render_cacheable("annotate", PROMPT, batch_schema(SCHEMA, ["x"]), BATCH_A)
    other_prompt, _ = render_cacheable("annotate", "Other.", batch_schema(SCHEMA, ["x"]), BATCH_A)
    other_schema, _ = render_cacheable(
        "annotate", PROMPT, batch_schema({**SCHEMA, "$id": "test.answer/9"}, ["x"]), BATCH_A
    )
    other_task, _ = render_cacheable("triage", PROMPT, batch_schema(SCHEMA, ["x"]), BATCH_A)
    assert len({base, other_prompt, other_schema, other_task}) == 4


@pytest.fixture
def ready(paid_root: Path, engine: Engine) -> Iterator[Engine]:
    with call_context(engine=engine, seat="seat-a"):
        yield engine


def test_anthropic_cached_system_block_identical_across_batches(ready: Engine) -> None:
    rec = Recorder(
        reply(200, anthropic_ok(_results(BATCH_A))), reply(200, anthropic_ok(_results(BATCH_B)))
    )
    for docs in (BATCH_A, BATCH_B):
        AnthropicAPI("claude-sonnet-5-5", transport=rec.transport).complete(
            "annotate", PROMPT, batch_schema(SCHEMA, [d.id for d in docs]), docs
        )
    first, second = rec.bodies()
    assert first["system"] == second["system"]
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first["output_config"]["format"] == second["output_config"]["format"]
    assert "a-1" in first["messages"][0]["content"] and "b-7" in second["messages"][0]["content"]
    assert "a-1" not in json.dumps(first["system"]) + json.dumps(first["output_config"])


def test_openai_prefix_and_cache_key_identical_across_batches(ready: Engine) -> None:
    rec = Recorder(
        reply(200, openai_ok(_results(BATCH_A))), reply(200, openai_ok(_results(BATCH_B)))
    )
    for docs in (BATCH_A, BATCH_B):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete(
            "annotate", PROMPT, batch_schema(SCHEMA, [d.id for d in docs]), docs
        )
    first, second = rec.bodies()
    assert first["input"][0] == second["input"][0]
    assert first["prompt_cache_key"] == second["prompt_cache_key"]
    assert first["text"] == second["text"]  # the structured-output schema is generalized too


def test_validation_still_enforces_the_exact_doc_ids(ready: Engine) -> None:
    ids = [d.id for d in BATCH_A]
    rec = Recorder(
        reply(200, openai_ok(_results(BATCH_A, ["a-1", "zz-9"]))),  # unknown id: invalid
        reply(200, openai_ok(_results(BATCH_A, ["a-1"]))),  # missing a result: invalid
        reply(200, openai_ok(_results(BATCH_A))),
    )
    result = OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete(
        "annotate", PROMPT, batch_schema(SCHEMA, ids), BATCH_A
    )
    assert [r["doc_id"] for r in result.data["results"]] == ids
    records = list(rawlog.read(rawlog.log_path()))
    assert [r["status"] for r in records] == ["INVALID", "INVALID", "OK"]
    assert any("zz-9" in e for e in records[0]["validation_errors"])
