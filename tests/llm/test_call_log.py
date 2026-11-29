"""Q9b call log: one mi.llm.call/1 record (and one llm_calls row) per attempt, API and CLI."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from api_fakes import Recorder, anthropic_ok, chat_ok, openai_ok, reply
from llm_fakes import SCHEMA, VALID, claude_ok
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.db.models import LLMCall, LLMCostLedger
from mi.llm import rawlog
from mi.llm.batching import batch_schema
from mi.llm.context import call_context
from mi.llm.prompt import REPAIR_HEADER, render_documents, sha256_hex
from mi.llm.providers import AnthropicAPI, ClaudeCLI, DeepSeekAPI, OpenAIAPI
from mi.llm.types import Document, SchemaValidationError

DOCS = [Document("doc-1", "Fed holds rates at 4.25%."), Document("doc-2", "ECB cuts by 25bp.")]
REFS = {
    "doc-1": {"content_version": 3, "text_sha256": sha256_hex("Fed holds rates at 4.25%.")},
    "doc-2": {"content_version": 1, "text_sha256": sha256_hex("ECB cuts by 25bp.")},
}
# What each record keeps of DOCS: the references plus the hash of each rendered block.
ARCHIVED_DOCS = [
    {"id": d.id, **REFS[d.id], "block_sha256": sha256_hex(render_documents([d]))} for d in DOCS
]
FIELDS = {
    "schema",
    "logged_at",
    "call_id",
    "request_id",
    "task",
    "seat",
    "run_id",
    "provider",
    "model",
    "resolved_model",
    "mode",
    "delivery",
    "effort",
    "reasoning_settings",
    "attempt",
    "prompt_sha",
    "schema_version",
    "documents",
    "request",
    "response",
    "reasoning",
    "usage",
    "usd",
    "price_version",
    "latency_ms",
    "provider_request_id",
    "status",
    "validation_errors",
}


@pytest.fixture
def ready(paid_root: Path, engine: Engine) -> Iterator[Engine]:
    with call_context(engine=engine, seat="seat-a", run_id="run-7", document_refs=REFS):
        yield engine


def _rows(engine: Engine) -> list[LLMCall]:
    with Session(engine) as s:
        return list(s.scalars(select(LLMCall).order_by(LLMCall.attempt, LLMCall.created_at)))


def _restored(value: Any, refs: list[dict[str, Any]], docs: list[Document] = DOCS) -> Any:
    """An archived request (prompt or provider body) with the referenced blocks rendered back
    in from the documents: what was sent."""
    from mi.llm.prompt import document_references

    if isinstance(value, str):
        return value.replace(document_references(refs), render_documents(docs), 1)
    if isinstance(value, dict):
        return {k: _restored(v, refs, docs) for k, v in value.items()}
    if isinstance(value, list):
        return [_restored(v, refs, docs) for v in value]
    return value


def _assert_documents_referenced_not_copied(record: dict[str, Any]) -> None:
    archived = json.dumps([record["request"], record["response"].get("request_body")])
    assert not any(d.text in archived for d in DOCS), "a document body was archived"
    from mi.llm.prompt import document_references

    assert document_references(record["documents"]) in record["request"]["prompt"]


_REPAIR_REF = re.compile(re.escape(REPAIR_HEADER) + r"<<<REPAIR_REF (\{[^\n]*\})>>>\n")


def _repair_reference(archived: str) -> dict[str, Any]:
    (match,) = _REPAIR_REF.finditer(archived)
    return json.loads(match.group(1))


def _repair_section(previous: dict[str, Any]) -> str:
    """The repair section MI sent after the attempt recorded as ``previous``, rebuilt from that
    record: its reply (normalized like the reply MI validates) and its validation errors."""
    from mi.llm.prompt import render_repair
    from mi.llm.validate import normalize_reply_text

    text = normalize_reply_text(previous["response"]["text"])
    return render_repair("", text, previous["validation_errors"])


def _rebuilt(
    value: Any,
    records: list[dict[str, Any]],
    docs: list[Document] = DOCS,
    refs: list[dict[str, Any]] = ARCHIVED_DOCS,
) -> Any:
    """An archived request (prompt or provider body) with the referenced documents rendered back
    in and each repair reference replaced by the section rebuilt from the record it names (after
    checking that record's reply hash and the section hash): what was sent."""
    by_id = {r["call_id"]: r for r in records}

    def section(match: re.Match[str]) -> str:
        reference = json.loads(match.group(1))
        previous = by_id[reference["call_id"]]
        assert reference["reply_sha256"] == sha256_hex(previous["response"]["text"])
        rebuilt = _repair_section(previous)
        assert reference["sha256"] == sha256_hex(rebuilt)
        return rebuilt

    def walk(node: Any) -> Any:
        if isinstance(node, str):
            return _REPAIR_REF.sub(section, node)
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(_restored(value, refs, docs))


def test_api_call_record_is_complete(ready: Engine) -> None:
    thinking = {
        "type": "thinking",
        "thinking": "Both are central-bank moves.",
        "signature": "sig==",
    }
    body = anthropic_ok(
        VALID,
        blocks=[thinking],
        usage={
            "input_tokens": 120,
            "cache_read_input_tokens": 2048,
            "cache_creation_input_tokens": 0,
            "output_tokens": 64,
        },
        model="claude-sonnet-5-5-20261101",
        msg_id="msg_01ABC",
    )
    rec = Recorder(reply(200, body, headers={"request-id": "req_011XYZ"}))
    result = AnthropicAPI("claude-sonnet-5-5", transport=rec.transport, effort="high").complete(
        "triage", "Summarise.", SCHEMA, DOCS
    )
    (record,) = rawlog.read(rawlog.log_path())
    assert set(record) >= FIELDS, FIELDS - set(record)
    assert record["schema"] == "mi.llm.call/1"
    assert record["call_id"] == result.provenance.call_ids[0]
    assert record["request_id"] == result.provenance.request_id
    assert (record["seat"], record["run_id"], record["task"]) == ("seat-a", "run-7", "triage")
    assert (record["provider"], record["model"], record["mode"], record["delivery"]) == (
        "anthropic",
        "claude-sonnet-5-5",
        "api",
        "sync",
    )
    assert record["resolved_model"] == "claude-sonnet-5-5-20261101"
    assert record["effort"] == "high"
    assert record["reasoning_settings"] == {
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config.effort": "high",
    }
    assert record["attempt"] == 1 and record["status"] == "OK"
    assert record["validation_errors"] == []
    # the full rendered request: prompt, schema and the exact parameters sent, with every
    # document referenced (id, stored version, text hash, rendered-block hash), never copied
    # (sync-r1 P1: both the prompt and the request body used to carry each document's text)
    assert record["documents"] == ARCHIVED_DOCS
    _assert_documents_referenced_not_copied(record)
    assert record["request"]["json_schema"] == SCHEMA
    assert record["prompt_sha"] == sha256_hex(_restored(record["request"]["prompt"], ARCHIVED_DOCS))
    sent = json.loads(rec.requests[0].content)
    assert "Fed holds rates" in json.dumps(sent)  # the provider did receive the documents
    assert _restored(record["response"]["request_body"], ARCHIVED_DOCS) == sent
    assert record["response"]["url"] == "https://api.anthropic.com/v1/messages"
    # the raw response and every reasoning artifact
    assert json.loads(record["response"]["body"]) == body
    assert record["reasoning"] == [thinking]
    assert record["usage"] == {
        "input": 120,
        "cache_read": 2048,
        "cache_write": 0,
        "output": 64,
        "reasoning": 0,
    }
    assert record["provider_request_id"] == "msg_01ABC"
    assert Decimal(record["usd"]) > 0 and record["price_version"].startswith("2026-11-18:")
    assert isinstance(record["latency_ms"], int)

    (row,) = _rows(ready)
    assert str(row.id) == record["call_id"]
    assert row.request_id == record["request_id"] and row.attempt == 1
    assert (row.seat, row.run_id, row.provider, row.mode, row.delivery) == (
        "seat-a",
        "run-7",
        "anthropic",
        "api",
        "sync",
    )
    assert (row.requested_model, row.resolved_model) == (
        "claude-sonnet-5-5",
        "claude-sonnet-5-5-20261101",
    )
    assert row.effort == "high" and row.reasoning_settings == record["reasoning_settings"]
    assert row.prompt_sha == record["prompt_sha"] and row.schema_version == "test.answer/3"
    assert row.document_refs == record["documents"]
    assert (
        row.input_tokens,
        row.cache_read_tokens,
        row.cache_write_tokens,
        row.output_tokens,
        row.reasoning_tokens,
    ) == (120, 2048, 0, 64, 0)
    assert Decimal(row.usd) == Decimal(record["usd"])
    assert row.price_version == record["price_version"]
    assert row.status == "OK" and row.provider_request_id == "msg_01ABC"
    assert row.body_path == rawlog.log_relpath()
    with Session(ready) as s:
        settle = s.scalars(select(LLMCostLedger).where(LLMCostLedger.entry == "settle")).one()
    assert Decimal(settle.usd) == Decimal(row.usd)


def test_every_attempt_including_repairs_is_logged(ready: Engine) -> None:
    rec = Recorder(
        reply(200, openai_ok("not json", resp_id="resp_1")),
        reply(200, openai_ok(json.dumps({"answer": "y"}), resp_id="resp_2")),
        reply(200, openai_ok(VALID, resp_id="resp_3")),
    )
    result = OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete(
        "triage", "Summarise.", SCHEMA, DOCS
    )
    records = list(rawlog.read(rawlog.log_path()))
    assert [r["attempt"] for r in records] == [1, 2, 3]
    assert [r["status"] for r in records] == ["INVALID", "INVALID", "OK"]
    assert all(r["validation_errors"] for r in records[:2])
    assert len({r["call_id"] for r in records}) == 3
    assert {r["request_id"] for r in records} == {result.provenance.request_id}
    assert [r["call_id"] for r in records] == list(result.provenance.call_ids)
    assert [r["provider_request_id"] for r in records] == ["resp_1", "resp_2", "resp_3"]
    assert "REPAIR" in records[1]["request"]["prompt"]
    for record, request in zip(records, rec.requests, strict=True):  # repairs reference too
        _assert_documents_referenced_not_copied(record)
        sent = json.loads(request.content)
        assert _rebuilt(record["response"]["request_body"], records) == sent
    # Each repair references the attempt it repairs, whose record keeps the reply.
    assert [_repair_reference(r["request"]["prompt"])["call_id"] for r in records[1:]] == [
        r["call_id"] for r in records[:2]
    ]
    assert result.provenance.attempts == 3
    rows = _rows(ready)
    assert [r.attempt for r in rows] == [1, 2, 3]
    assert [r.status for r in rows] == ["INVALID", "INVALID", "OK"]
    with Session(ready) as s:
        settles = s.scalars(select(LLMCostLedger).where(LLMCostLedger.entry == "settle")).all()
    assert len(settles) == 3  # every attempt is paid for
    assert Decimal(result.provenance.usd) == sum(Decimal(s.usd) for s in settles)
    # repairs keep the cached prefix: the developer item is identical on every attempt
    bodies = rec.bodies()
    assert bodies[0]["input"][0] == bodies[1]["input"][0] == bodies[2]["input"][0]
    assert len({b["prompt_cache_key"] for b in bodies}) == 1


def test_repair_archives_reference_the_previous_reply_instead_of_its_echoed_documents(
    ready: Engine,
) -> None:
    """Owner decision 2026-11-22 (sync-r2 P1): a reply that echoed the rendered documents is
    quoted by the repair prompt, in the previous reply and in its validation error. The repair
    attempt's archived prompt and request body reference the previous attempt (its call ID and
    the hash of its reply) instead of quoting it, so they hold no document text. The previous
    attempt's record keeps the full raw reply, and the records rebuild exactly what was sent."""
    echo = render_documents(DOCS)
    # The score is not an integer: its validation error quotes it, i.e. the echoed documents.
    first = json.dumps({"answer": "yes", "score": echo})
    rec = Recorder(
        reply(200, openai_ok(first, resp_id="resp_1")),
        reply(200, openai_ok(VALID, resp_id="resp_2")),
    )
    OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete(
        "triage", "Summarise.", SCHEMA, DOCS
    )
    records = list(rawlog.read(rawlog.log_path()))
    previous, repair = records
    sent = rec.bodies()
    # The repair request sent the documents three times: as documents, in the error, in the reply.
    assert sent[1]["input"][-1]["content"].count(DOCS[0].text) == 3
    assert previous["status"] == "INVALID" and repair["status"] == "OK"
    assert json.loads(previous["response"]["text"]) == {"answer": "yes", "score": echo}
    answered = json.loads(previous["response"]["body"])["output"][0]["content"][0]["text"]
    assert json.loads(answered)["score"] == echo  # the raw response body is kept intact
    assert any(DOCS[0].text in error for error in previous["validation_errors"])
    for record in records:
        _assert_documents_referenced_not_copied(record)
    reference = _repair_reference(repair["request"]["prompt"])
    assert reference["call_id"] == previous["call_id"]
    assert reference["reply_sha256"] == sha256_hex(previous["response"]["text"])
    assert repair["response"]["request_body"]["input"][-1]["content"].endswith(
        _REPAIR_REF.search(repair["request"]["prompt"]).group(0)
    )
    for record, body in zip(records, sent, strict=True):
        assert _rebuilt(record["response"]["request_body"], records) == body
    assert sha256_hex(_rebuilt(previous["request"]["prompt"], records)) == previous["prompt_sha"]
    rebuilt_repair = _rebuilt(repair["request"]["prompt"], records)
    assert rebuilt_repair.startswith(_rebuilt(previous["request"]["prompt"], records))
    assert rebuilt_repair.endswith(_repair_section(previous))


def _strings(value: Any) -> list[str]:
    """Every string nested in ``value``."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def test_a_document_quoting_the_repair_section_leaves_no_document_text_in_the_archive(
    paid_root: Path, engine: Engine
) -> None:
    """sync-resume-r3 (Gemini-Carbon P1, advisor fix 3): the archive replaced the repair section
    everywhere first, then the documents once. An untrusted document holding the exact section of
    a predictable invalid reply had that copy rewritten, so the documents no longer matched and
    every document of the request (its batchmate's too) was archived verbatim in the repair
    attempt's request body. The documents are referenced first: the archived prompt and body
    hold the references and no document text, and still rebuild exactly what was sent."""
    from mi.llm.prompt import document_references, render_repair
    from mi.llm.secrets import redact
    from mi.llm.validate import normalize_reply_text, parse_and_validate

    invalid = json.dumps({"answer": "yes"})  # a fixed invalid reply: "score" is missing
    text = normalize_reply_text(invalid)
    _, errors = parse_and_validate(text, SCHEMA)
    section = render_repair("", redact(text), [redact(e) for e in errors])
    docs = [
        Document("doc-1", "Fed holds rates at 4.25%."),
        Document("doc-2", f"A post quoting an MI repair block:{section}"),
    ]
    refs = {d.id: {"content_version": 1, "text_sha256": sha256_hex(d.text)} for d in docs}
    rec = Recorder(
        reply(200, openai_ok(invalid, resp_id="resp_1")),
        reply(200, openai_ok(VALID, resp_id="resp_2")),
    )
    with call_context(engine=engine, seat="seat-a", run_id="run-7", document_refs=refs):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete(
            "triage", "Summarise.", SCHEMA, docs
        )
    records = list(rawlog.read(rawlog.log_path()))
    previous, repair = records
    assert previous["status"] == "INVALID" and repair["status"] == "OK"
    sent = rec.bodies()
    assert sent[1]["input"][-1]["content"].count(section) == 2  # in doc-2, then as the section
    for record in records:
        archived = _strings([record["request"], record["response"]["request_body"]])
        for doc in docs:
            assert not any(doc.text in s for s in archived), f"{doc.id}'s text was archived"
        references = document_references(record["documents"])
        assert references in record["request"]["prompt"]
        assert any(references in s for s in _strings(record["response"]["request_body"]))
    assert _repair_reference(repair["request"]["prompt"])["call_id"] == previous["call_id"]
    for record, body in zip(records, sent, strict=True):
        rebuilt = _rebuilt(record["response"]["request_body"], records, docs, record["documents"])
        assert rebuilt == body
    assert (
        sha256_hex(_rebuilt(previous["request"]["prompt"], records, docs, previous["documents"]))
        == previous["prompt_sha"]
    )


class _DocumentsInParts(OpenAIAPI):
    """A provider laying the documents of a request out across two content parts (none does
    today): the rendered documents never occur as one string of its request body."""

    def build_body(self, prompt_text: str, json_schema: Any) -> dict[str, Any]:
        body = super().build_body(prompt_text, json_schema)
        user = body["input"][-1]
        first, rest = user["content"].split("\n\n", 1)
        user["content"] = [
            {"type": "input_text", "text": first},
            {"type": "input_text", "text": rest},
        ]
        return body


def test_a_request_body_still_holding_a_rendered_document_is_withheld(ready: Engine) -> None:
    """sync-resume-r3 (advisor fix 3): when a rendered document block remains in the archived
    request body after its references were put in, the body is withheld with a note, never
    copied; the archived prompt still references the documents."""
    rec = Recorder(reply(200, openai_ok(VALID)))
    _DocumentsInParts("gpt-6.1-terra", transport=rec.transport).complete(
        "triage", "Summarise.", SCHEMA, DOCS
    )
    (sent,) = rec.bodies()
    assert DOCS[0].text in sent["input"][-1]["content"][0]["text"]  # it was sent in parts
    (record,) = rawlog.read(rawlog.log_path())
    body = record["response"]["request_body"]
    assert set(body) == {"withheld"} and "request.prompt" in body["withheld"]
    archived = _strings([record["request"], body])
    assert not any(doc.text in s for doc in DOCS for s in archived)
    _assert_documents_referenced_not_copied(record)


def test_cli_repair_archive_references_the_previous_reply(
    fake_cli: Any, data_root: Path, engine: Engine
) -> None:
    """The same for a CLI seat, whose archived request is the prompt it got on stdin."""
    echo = render_documents(DOCS)
    cli = fake_cli(
        "claude", claude_ok(json.dumps({"answer": "yes", "score": echo})), claude_ok(VALID)
    )
    with call_context(engine=engine, seat="claude-cli", run_id="run-cli", document_refs=REFS):
        ClaudeCLI("sonnet").complete("triage", "Summarise.", SCHEMA, DOCS)
    records = list(rawlog.read(rawlog.log_path()))
    previous, repair = records
    assert cli.calls[1]["stdin"].count(DOCS[0].text) == 3
    assert json.loads(previous["response"]["text"])["score"] == echo
    assert DOCS[0].text in previous["response"]["stdout"]  # the CLI's output is kept intact
    for record in records:
        _assert_documents_referenced_not_copied(record)
    assert _repair_reference(repair["request"]["prompt"])["call_id"] == previous["call_id"]
    for record, call in zip(records, cli.calls, strict=True):
        assert _rebuilt(record["request"]["prompt"], records) == call["stdin"]


def test_failed_validation_after_all_repairs_still_logged(ready: Engine) -> None:
    rec = Recorder(reply(200, openai_ok("nope")))
    with pytest.raises(SchemaValidationError):
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport, max_repairs=1).complete(
            "triage", "S.", SCHEMA, DOCS
        )
    assert [r.status for r in _rows(ready)] == ["INVALID", "INVALID"]


def test_cli_call_is_logged_with_a_row_when_an_engine_is_bound(
    fake_cli: Any, data_root: Path, engine: Engine
) -> None:
    cli = fake_cli("claude", claude_ok(VALID, input_tokens=11, output_tokens=7))
    with call_context(engine=engine, seat="claude-cli", run_id="run-cli", document_refs=REFS):
        result = ClaudeCLI("sonnet").complete("triage", "Summarise.", SCHEMA, DOCS)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["schema"] == "mi.llm.call/1"
    assert (record["provider"], record["mode"], record["delivery"]) == ("claude", "cli", "sync")
    assert (record["seat"], record["run_id"]) == ("claude-cli", "run-cli")
    assert record["documents"] == ARCHIVED_DOCS
    _assert_documents_referenced_not_copied(record)  # the CLI got them on stdin
    assert _restored(record["request"]["prompt"], ARCHIVED_DOCS) == cli.calls[0]["stdin"]
    assert record["response"]["stdout"] and record["status"] == "OK"
    assert record["call_id"] == result.provenance.call_ids[0]
    (row,) = _rows(engine)
    assert str(row.id) == record["call_id"]
    assert (row.mode, row.provider, row.requested_model, row.seat) == (
        "cli",
        "claude",
        "sonnet",
        "claude-cli",
    )
    assert row.usd is None and row.status == "OK"
    with Session(engine) as s:
        assert s.scalars(select(LLMCostLedger)).all() == []  # CLIs never touch the USD ledger


def test_cli_call_without_an_engine_only_writes_the_log(fake_cli: Any, data_root: Path) -> None:
    fake_cli("claude", claude_ok(VALID))
    ClaudeCLI("sonnet").complete("triage", "Summarise.", SCHEMA, DOCS)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["schema"] == "mi.llm.call/1" and record["seat"] is None
    assert record["documents"] == [
        {"id": ref["id"], "block_sha256": ref["block_sha256"]} for ref in ARCHIVED_DOCS
    ]
    _assert_documents_referenced_not_copied(record)


def test_failed_cli_attempt_is_logged(fake_cli: Any, data_root: Path, engine: Engine) -> None:
    from llm_fakes import claude_error

    from mi.llm.types import QuotaExceeded

    fake_cli("claude", claude_error("You've hit your usage limit. Resets in 3h."))
    with call_context(engine=engine, seat="claude-cli"), pytest.raises(QuotaExceeded):
        ClaudeCLI("sonnet").complete("triage", "S.", SCHEMA, DOCS)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "QUOTA" and "usage limit" in record["error"]
    (row,) = _rows(engine)
    assert row.status == "QUOTA"


def test_batch_schema_call_logs_the_exact_schema(ready: Engine) -> None:
    ids = [d.id for d in DOCS]
    schema = batch_schema(SCHEMA, ids)
    good = {"results": [{"doc_id": i, "result": {"answer": "a", "score": 1}} for i in ids]}
    rec = Recorder(reply(200, openai_ok(json.dumps(good))))
    OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("triage", "S.", schema, DOCS)
    (record,) = rawlog.read(rawlog.log_path())
    # the log keeps the exact (per-batch) schema the reply was validated against
    assert record["request"]["json_schema"] == schema


@pytest.mark.parametrize("provider", ["anthropic", "openai", "deepseek"])
def test_api_request_bodies_reference_documents_and_restore_exactly(
    ready: Engine, provider: str
) -> None:
    """sync-r1 P1: the append-only archive kept two full copies of every paid input document
    (request.prompt and response.request_body). Every API provider's archived body keeps the
    references instead, and is exactly the body sent once the blocks are rendered back in."""
    text = VALID
    if provider == "anthropic":
        rec = Recorder(reply(200, anthropic_ok(VALID)))
        adapter: Any = AnthropicAPI("claude-sonnet-5-5", transport=rec.transport)
    elif provider == "openai":
        rec = Recorder(reply(200, openai_ok(text)))
        adapter = OpenAIAPI("gpt-6.1-terra", transport=rec.transport)
    else:
        rec = Recorder(reply(200, chat_ok(text)))
        adapter = DeepSeekAPI("deepseek-chat", transport=rec.transport)
    adapter.complete("triage", "Summarise.", SCHEMA, DOCS)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["provider"] == provider and record["documents"] == ARCHIVED_DOCS
    _assert_documents_referenced_not_copied(record)
    (request,) = rec.requests
    assert _restored(record["response"]["request_body"], ARCHIVED_DOCS) == json.loads(
        request.content
    )
    assert record["prompt_sha"] == sha256_hex(_restored(record["request"]["prompt"], ARCHIVED_DOCS))
    (row,) = _rows(ready)
    assert row.document_refs == ARCHIVED_DOCS


# --- sync-r2 (advisor ruling): a CLI call records what the CLI reports ---------------------------


def _row_tokens(row: LLMCall) -> tuple[int | None, ...]:
    return (
        row.input_tokens,
        row.cache_read_tokens,
        row.cache_write_tokens,
        row.output_tokens,
        row.reasoning_tokens,
    )


def _claude_envelope(**extra: Any) -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": VALID,
        "session_id": "5f0c2a8e-claude-session",
        "usage": {
            "input_tokens": 11,
            "cache_read_input_tokens": 3,
            "cache_creation_input_tokens": 5,
            "output_tokens": 7,
        },
        "modelUsage": {
            "claude-sonnet-5-5-20261101": {
                "inputTokens": 11,
                "outputTokens": 7,
                "cacheReadInputTokens": 3,
                "cacheCreationInputTokens": 5,
            }
        },
        "total_cost_usd": 0.0,
        **extra,
    }


def test_claude_cli_call_records_its_token_kinds_served_model_and_session(
    fake_cli: Any, data_root: Path, engine: Engine
) -> None:
    """sync-r2 (advisor): the CLI wrapper rebuilt each reply from its text and two totals, so a
    CLI record had no per-kind usage and every llm_calls token column was NULL, although Claude
    prints input, cache-read, cache-write and output counts, the model that served the call
    and a session id. A count the CLI does not print (reasoning) stays null, never 0."""
    envelope = _claude_envelope()
    fake_cli("claude", {"stdout": json.dumps(envelope)})
    with call_context(engine=engine, seat="claude-cli", run_id="run-cli", document_refs=REFS):
        result = ClaudeCLI("sonnet").complete("triage", "Summarise.", SCHEMA, DOCS)
    usage = {"input": 11, "cache_read": 3, "cache_write": 5, "output": 7, "reasoning": None}
    (record,) = rawlog.read(rawlog.log_path())
    assert record["usage"] == usage and result.provenance.usage == usage
    assert (record["input_tokens"], record["output_tokens"]) == (19, 7)  # legacy totals
    assert record["resolved_model"] == "claude-sonnet-5-5-20261101"
    assert result.provenance.resolved_model == "claude-sonnet-5-5-20261101"
    assert record["provider_request_id"] == "5f0c2a8e-claude-session"
    # MI sends Claude Code no reasoning setting, and its JSON result carries no thinking.
    assert record["reasoning_settings"] == {} and record["reasoning"] == []
    assert json.loads(record["response"]["stdout"]) == envelope  # the raw output, verbatim
    (row,) = _rows(engine)
    assert _row_tokens(row) == (11, 3, 5, 7, None)
    assert (row.resolved_model, row.provider_request_id) == (
        "claude-sonnet-5-5-20261101",
        "5f0c2a8e-claude-session",
    )
    assert row.usd is None and row.reasoning_settings == {}


def test_claude_cli_served_model_is_not_guessed_among_several(
    fake_cli: Any, data_root: Path
) -> None:
    models = {"claude-sonnet-5-5-20261101": {}, "claude-haiku-5-5-20261001": {}}
    fake_cli("claude", {"stdout": json.dumps(_claude_envelope(modelUsage=models))})
    result = ClaudeCLI("sonnet").complete("triage", "Summarise.", SCHEMA, DOCS)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["resolved_model"] is None and result.provenance.resolved_model is None
    assert record["usage"]["cache_write"] == 5


def _codex_stdout(usage: dict[str, Any], *items: dict[str, Any]) -> dict[str, Any]:
    events = [
        {"type": "thread.started", "thread_id": "0199c2f4-codex-thread"},
        {"type": "turn.started"},
        *({"type": "item.completed", "item": item} for item in items),
        {
            "type": "item.completed",
            "item": {"id": "item_9", "type": "agent_message", "text": VALID},
        },
        {"type": "turn.completed", "usage": usage},
    ]
    return {"stdout": "\n".join(json.dumps(e) for e in events), "last_message": VALID}


def test_codex_cli_call_records_cached_and_reasoning_tokens_effort_and_thread(
    fake_cli: Any, data_root: Path, engine: Engine
) -> None:
    """sync-r2 (advisor): Codex reports cached input and reasoning output tokens, and MI sends
    it a reasoning effort override; the record kept none of them. Codex prints reasoning items
    in its event stream; they are archived verbatim as the call's reasoning artifacts."""
    from mi.llm.providers import CodexCLI

    thought = {"id": "item_0", "type": "reasoning", "text": "**Checking the schema fields**"}
    usage = {
        "input_tokens": 20,
        "cached_input_tokens": 12,
        "output_tokens": 5,
        "reasoning_output_tokens": 3,
    }
    fake_cli("codex", _codex_stdout(usage, thought))
    with call_context(engine=engine, seat="codex-cli", run_id="run-cli"):
        result = CodexCLI("gpt-6-luna", effort="high").complete("triage", "S.", SCHEMA, DOCS)
    kinds = {"input": 8, "cache_read": 12, "cache_write": None, "output": 5, "reasoning": 3}
    (record,) = rawlog.read(rawlog.log_path())
    assert record["usage"] == kinds and result.provenance.usage == kinds
    assert (record["input_tokens"], record["output_tokens"]) == (20, 5)
    assert record["effort"] == "high"
    assert record["reasoning_settings"] == {"model_reasoning_effort": "high"}
    assert record["reasoning"] == [thought]
    assert record["provider_request_id"] == "0199c2f4-codex-thread"
    assert record["resolved_model"] is None  # codex does not print the model that served it
    (row,) = _rows(engine)
    assert _row_tokens(row) == (8, 12, None, 5, 3)
    assert row.reasoning_settings == {"model_reasoning_effort": "high"}
    assert row.provider_request_id == "0199c2f4-codex-thread"


def test_codex_cli_without_effort_or_reasoning_counts_records_neither(
    fake_cli: Any, data_root: Path
) -> None:
    from mi.llm.providers import CodexCLI

    fake_cli("codex", _codex_stdout({"input_tokens": 20, "output_tokens": 5}))
    CodexCLI("gpt-6-luna").complete("triage", "S.", SCHEMA, DOCS)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["usage"] == {
        "input": 20,
        "cache_read": None,
        "cache_write": None,
        "output": 5,
        "reasoning": None,
    }
    assert record["reasoning_settings"] == {} and record["reasoning"] == []


@pytest.mark.parametrize("provider", ["agy", "qwen"])
def test_headless_cli_call_records_the_two_totals_it_reports(
    fake_cli: Any, data_root: Path, engine: Engine, provider: str
) -> None:
    """AGY and Qwen print an input and an output total and no cache split: the record and row
    keep both totals and leave the kinds they do not report null. AGY sends a seat effort as
    the model variant; the record keeps the effort and that setting."""
    from llm_fakes import headless_ok

    from mi.llm.providers import AgyCLI, QwenCLI

    fake_cli(provider, headless_ok(VALID))
    adapter: Any = (
        AgyCLI("gemini-3.1-pro", effort="high") if provider == "agy" else QwenCLI("coder-model")
    )
    with call_context(engine=engine, seat=f"{provider}-cli"):
        adapter.complete("triage", "S.", SCHEMA, DOCS)
    (record,) = rawlog.read(rawlog.log_path())
    totals = {"input": 3, "cache_read": None, "cache_write": None, "output": 2, "reasoning": None}
    assert record["usage"] == totals
    (row,) = _rows(engine)
    assert _row_tokens(row) == (3, None, None, 2, None)
    if provider == "agy":
        assert record["model"] == "gemini-3.1-pro-high" and record["effort"] == "high"
        assert record["reasoning_settings"] == {"model_effort_variant": "high"}
    else:
        assert record["effort"] is None and record["reasoning_settings"] == {}
