"""Q9d Batch API delivery (OpenAI Batch API, Anthropic Message Batches), fully mocked.

Real Postgres storage/ledger (a fresh database per test: a first-party provider bills to its one
account), fake providers over ``httpx.MockTransport``; no network, no paid call.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import stat
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.annotation.cli import annotate_app
from mi.annotation.store import get_successful_annotation, list_failed_annotations
from mi.db.models import (
    Annotation,
    Document,
    ExtractionRun,
    LLMBatchJob,
    LLMBatchRequest,
    LLMCall,
    LLMCostLedger,
    Source,
)
from mi.llm import batch_api, rawlog
from mi.llm.batching import batch_schema
from mi.llm.context import call_context
from mi.llm.pricing import load_price_table
from mi.llm.prompt import canonical_json, sha256_hex
from mi.llm.spend import Budgets, SpendGuard, period_month, period_week
from mi.llm.types import BudgetExceeded, LLMError, ProviderError
from mi.llm.usage import TokenUsage
from mi.ops.window import WindowClosed
from tests.annotation.conftest import FIXED_NOW

pytestmark = pytest.mark.db

OPENAI_KEY = "sk-proj-batchTESTkey0123456789abcdefXYZ"
ANTHROPIC_KEY = "sk-ant-api03-batchTESTkey0123456789abcdef"
PAYLOAD = {
    "event_type": "other",
    "is_new_information": True,
    "surprise": 0,
    "summary_en": "The company published news.",
    "entities": [],
}
_IDS = re.compile(r"DOCUMENT IDS IN THIS REQUEST: (\[[^\]]*\])")
_period = itertools.count(1)


# --- fixtures -------------------------------------------------------------------------------


@pytest.fixture
def engine(teacher_engine: Engine) -> Engine:
    """Each test gets its own migrated database: every OpenAI or Anthropic route bills to the
    provider's one account (``mi.llm.billing``), whose budget and billing stops tests share."""
    return teacher_engine


@pytest.fixture
def api_root(data_root: Path) -> Path:
    secrets = data_root / "secrets"
    secrets.mkdir(mode=0o700)
    for name, key in (("openai-api-key", OPENAI_KEY), ("anthropic-api-key", ANTHROPIC_KEY)):
        path = secrets / name
        path.write_text(key + "\n")
        path.chmod(0o600)
    etc = data_root / "etc"
    etc.mkdir(mode=0o700, exist_ok=True)
    (etc / "llm_budgets.yaml").write_text("monthly_usd:\n  openai: 200\n  anthropic: 200\n")
    return data_root


def guard_for(engine: Engine, **budget: str) -> SpendGuard:
    """A guard on a period no other test uses, so account spend starts at zero.

    Open reservations count in every later period until settled (spend.py), so each new
    guard's period lies strictly before every earlier guard's (and before the real clock):
    nothing another test left open can count against it."""
    n = next(_period)
    moment = datetime(1999 - n, 12 - n % 12, 15, tzinfo=UTC)
    budgets = Budgets(
        {k: Decimal(v) for k, v in (budget or {"openai": "200", "anthropic": "200"}).items()}
    )
    return SpendGuard(engine, budgets=budgets, now=lambda: moment)


def make_docs(engine: Engine, count: int) -> list[Document]:
    with Session(engine, expire_on_commit=False) as session:
        source = Source(slug=f"q9b-batch-{uuid.uuid4()}", name="Q9b batch", source_type="web")
        session.add(source)
        session.flush()
        docs = [
            Document(
                source_id=source.id,
                title=f"Item {i}",
                clean_text=f"Company update {i}.",
                available_at=FIXED_NOW - timedelta(minutes=i),
                content_version=1,
                backfill=False,
            )
            for i in range(count)
        ]
        session.add_all(docs)
        session.commit()
    return docs


def seat_name() -> str:
    return f"api-seat-{uuid.uuid4().hex[:8]}"


def user_text(body: dict[str, Any]) -> str:
    if "input" in body:
        return str(body["input"][-1]["content"])
    return str(body["messages"][-1]["content"])


def ids_in(body: dict[str, Any]) -> list[str]:
    match = _IDS.search(user_text(body))
    assert match, "request body lacks the document id list"
    return list(json.loads(match.group(1)))


def answer(ids: list[str]) -> str:
    return json.dumps({"results": [{"doc_id": i, "result": PAYLOAD} for i in ids]})


DEFAULT_OPENAI_USAGE: dict[str, Any] = {
    "input_tokens": 1000,
    "input_tokens_details": {"cached_tokens": 400},
    "output_tokens": 300,
    "output_tokens_details": {"reasoning_tokens": 100},
}


def openai_reply(
    ids: list[str],
    text: str | None = None,
    *,
    usage: dict[str, Any] | None = DEFAULT_OPENAI_USAGE,
    resp_id: str | None = None,
) -> dict[str, Any]:
    reply = {
        "id": resp_id or f"resp_{ids[0][:8]}",
        "object": "response",
        "model": "gpt-6.1-terra-2026-11-01",
        "status": "completed",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Checked each document."}],
                "encrypted_content": "gAAAAENCRYPTEDreasoningBLOB==",
            },
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": text if text is not None else answer(ids)}
                ],
            },
        ],
    }
    if usage is not None:
        reply["usage"] = usage
    return reply


def anthropic_reply(ids: list[str]) -> dict[str, Any]:
    return {
        "id": f"msg_{ids[0][:8]}",
        "type": "message",
        "model": "claude-sonnet-5-5",
        "content": [
            {"type": "thinking", "thinking": "Summary of thinking.", "signature": "SIGabc123"},
            {"type": "redacted_thinking", "data": "REDACTEDthinkingDATA=="},
            {"type": "text", "text": answer(ids)},
        ],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 500,
            "cache_read_input_tokens": 1000,
            "cache_creation_input_tokens": 200,
            "output_tokens": 400,
        },
    }


# Batch prices from pricing.yaml (batch_multiplier 0.5):
#   terra:  (600*1.00 + 400*0.05 + 300*5.00) / 1e6 * 0.5          = 0.001060
#   sonnet: (500*2.00 + 1000*0.10 + 200*2.50 + 400*10.00) / 1e6 * 0.5 = 0.002800
OPENAI_REQUEST_USD = Decimal("0.001060")
LONG_CONTEXT_USD = Decimal("0.283750")
ANTHROPIC_REQUEST_USD = Decimal("0.002800")


class FakeOpenAI:
    """OpenAI Files + Batch API for /v1/responses lines."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.uploaded: bytes = b""
        self.lines: list[dict[str, Any]] = []
        self.created: list[dict[str, Any]] = []
        self.status = "in_progress"
        self.outcomes: dict[str, str] = {}  # custom_id -> ok | error | expired | invalid
        self.create_errors: list[BaseException] = []
        self.listed: list[dict[str, Any]] = []  # GET /v1/batches, newest first, paged
        self.list_params: list[dict[str, str]] = []
        self.drop_create_reply = False  # accept the create, then lose the reply
        self.results_gone = False  # result files past retention: 404
        self.usage: dict[str, Any] | None = DEFAULT_OPENAI_USAGE  # None: reply without usage
        self.texts: dict[str, Callable[[list[str]], str]] = {}  # custom_id -> reply text
        self.bodies: dict[str, Any] = {}  # custom_id -> raw response body (malformed replies)
        self.resp_id: str | None = None
        self.before: Callable[[httpx.Request], None] | None = None
        self.id = f"batch_{uuid.uuid4().hex[:12]}"  # provider batch ids are unique in the DB
        self.created_at = 0
        self.upload_reply_id = "file-in-1"  # what the upload reply calls the file
        self.list_payloads: list[Any] | None = None  # raw GET /v1/batches replies, in order
        self.request_counts: dict[str, int] | None = None
        self.deleted = False  # GET /v1/batches/{id} -> 404
        self.raw_replies: dict[tuple[str, str], str] = {}  # (method, path) -> non-JSON 200 body
        self.row_overrides: dict[str, dict[str, Any]] = {}  # custom_id -> raw output row
        self.status_overrides: dict[str, int] = {}  # path -> error status (404, 401, ...)
        self.completed_at: int | None = None
        self.create_reply_id: str | None = None  # what the create reply calls the batch
        self.file_bytes = b""

    def batch(self) -> dict[str, Any]:
        ended = self.status in ("completed", "expired", "cancelled", "failed")
        return {
            "id": self.id,
            "object": "batch",
            "endpoint": "/v1/responses",
            "status": self.status,
            "input_file_id": "file-in-1",
            "output_file_id": "file-out-1" if ended else None,
            "error_file_id": "file-err-1" if ended else None,
            "metadata": (self.created[-1].get("metadata") if self.created else None),
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            **({"request_counts": self.request_counts} if self.request_counts else {}),
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        self.calls.append((method, path))
        if self.before:
            self.before(request)
        if path in self.status_overrides:
            return httpx.Response(
                self.status_overrides[path], json={"error": {"message": "unavailable"}}
            )
        if (method, path) in self.raw_replies:
            if method == "POST" and path == "/v1/batches":
                self.created.append(json.loads(request.content))  # accepted, reply garbled
            return httpx.Response(200, text=self.raw_replies[(method, path)])
        if method == "POST" and path == "/v1/files":
            self.uploaded = request.content
            raws = [raw for raw in request.content.split(b"\n") if raw.startswith(b'{"custom_id"')]
            self.lines = [json.loads(raw) for raw in raws]
            self.file_bytes = b"".join(raw + b"\n" for raw in raws)  # the file, byte for byte
            return httpx.Response(200, json={"id": self.upload_reply_id, "purpose": "batch"})
        if method == "POST" and path == "/v1/batches":
            if self.create_errors:
                raise self.create_errors.pop(0)
            self.created.append(json.loads(request.content))
            self.created_at = self.created_at or int(datetime.now(UTC).timestamp())
            if self.drop_create_reply:
                self.drop_create_reply = False
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
            reply = self.batch()
            if self.create_reply_id is not None:
                reply["id"] = self.create_reply_id
            return httpx.Response(200, json=reply)
        if method == "GET" and path == "/v1/batches":
            params = dict(request.url.params)
            self.list_params.append(params)
            if self.list_payloads is not None:
                payload = (
                    self.list_payloads.pop(0)
                    if len(self.list_payloads) > 1
                    else self.list_payloads[0]
                )
                return httpx.Response(200, json=payload)
            limit = int(params.get("limit", 20))
            ids = [b["id"] for b in self.listed]
            start = ids.index(params["after"]) + 1 if "after" in params else 0
            page = self.listed[start : start + limit]
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": page,
                    "has_more": start + limit < len(self.listed),
                    "last_id": page[-1]["id"] if page else None,
                },
            )
        if method == "GET" and path == f"/v1/batches/{self.id}":
            if self.deleted:
                return httpx.Response(404, json={"error": {"message": "No batch found"}})
            return httpx.Response(200, json=self.batch())
        if method == "POST" and path == f"/v1/batches/{self.id}/cancel":
            self.status = "cancelling"
            return httpx.Response(200, json=self.batch())
        if method == "GET" and path == "/v1/files/file-in-1/content":
            return httpx.Response(200, content=self.file_bytes)
        if method == "GET" and path in (
            "/v1/files/file-out-1/content",
            "/v1/files/file-err-1/content",
        ):
            if self.results_gone:
                return httpx.Response(404, json={"error": {"message": "No such File object"}})
            want_errors = "err" in path
            out = []
            for line in self.lines:
                cid, ids = line["custom_id"], ids_in(line["body"])
                kind = self.outcomes.get(cid, "ok")
                if cid in self.row_overrides and not want_errors:
                    out.append(self.row_overrides[cid])
                elif cid in self.row_overrides:
                    pass
                elif kind in ("ok", "invalid") and not want_errors:
                    text = answer(ids) if kind == "ok" else "this is not json"
                    if cid in self.texts:
                        text = self.texts[cid](ids)
                    out.append(
                        {
                            "id": f"batch_req_{cid}",
                            "custom_id": cid,
                            "response": {
                                "status_code": 200,
                                "request_id": f"req_{cid}",
                                "body": self.bodies[cid]
                                if cid in self.bodies
                                else openai_reply(
                                    ids, text, usage=self.usage, resp_id=self.resp_id
                                ),
                            },
                            "error": None,
                        }
                    )
                elif kind == "error" and want_errors:
                    out.append(
                        {
                            "id": f"batch_req_{cid}",
                            "custom_id": cid,
                            "response": {
                                "status_code": 500,
                                "request_id": f"req_{cid}",
                                "body": {
                                    "error": {
                                        "message": f"server error for key {OPENAI_KEY}",
                                        "type": "server_error",
                                    }
                                },
                            },
                            "error": None,
                        }
                    )
                elif kind == "expired" and want_errors:
                    out.append(
                        {
                            "id": f"batch_req_{cid}",
                            "custom_id": cid,
                            "response": None,
                            "error": {"code": "batch_expired", "message": "not executed in time"},
                        }
                    )
            return httpx.Response(200, text="".join(json.dumps(o) + "\n" for o in out))
        return httpx.Response(404, json={"error": {"message": f"unexpected {method} {path}"}})


class FakeAnthropic:
    """Anthropic Message Batches."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.requests: list[dict[str, Any]] = []
        self.status = "in_progress"
        self.outcomes: dict[str, str] = {}  # custom_id -> ok | errored | canceled | expired
        self.create_errors: list[BaseException] = []
        self.drop_create_reply = False  # accept the create, then lose the reply
        self.results_gone = False  # results past retention: 404
        self.id = f"msgbatch_{uuid.uuid4().hex[:12]}"
        self.hosts: list[tuple[str, str]] = []  # (host, x-api-key) of every request
        self.deleted = False  # GET /v1/messages/batches/{id} -> 404
        self.results_url: str | None = None  # a results_url to advertise (else the real one)

    def batch(self) -> dict[str, Any]:
        ended = self.status == "ended"
        return {
            "id": self.id,
            "type": "message_batch",
            "processing_status": self.status,
            "request_counts": {"processing": 0 if ended else len(self.requests)},
            "results_url": (
                self.results_url
                or f"https://api.anthropic.com/v1/messages/batches/{self.id}/results"
            )
            if ended
            else None,
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        self.calls.append((method, path))
        self.hosts.append((request.url.host, request.headers.get("x-api-key", "")))
        if request.url.host != "api.anthropic.com":
            return httpx.Response(200, text="")
        if method == "POST" and path == "/v1/messages/batches":
            if self.create_errors:
                raise self.create_errors.pop(0)
            self.requests = json.loads(request.content)["requests"]
            if self.drop_create_reply:
                self.drop_create_reply = False
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
            return httpx.Response(200, json=self.batch())
        if method == "GET" and path == f"/v1/messages/batches/{self.id}":
            if self.deleted:
                return httpx.Response(
                    404, json={"type": "error", "error": {"type": "not_found_error"}}
                )
            return httpx.Response(200, json=self.batch())
        if method == "POST" and path == f"/v1/messages/batches/{self.id}/cancel":
            self.status = "canceling"
            return httpx.Response(200, json=self.batch())
        if method == "GET" and path == f"/v1/messages/batches/{self.id}/results":
            if self.results_gone:
                return httpx.Response(404, json={"error": {"message": "results expired"}})
            out = []
            for item in self.requests:
                cid = item["custom_id"]
                kind = self.outcomes.get(cid, "ok")
                if kind == "ok":
                    result: dict[str, Any] = {
                        "type": "succeeded",
                        "message": anthropic_reply(ids_in(item["params"])),
                    }
                elif kind == "errored":
                    result = {
                        "type": "errored",
                        "error": {
                            "type": "error",
                            "error": {"type": "api_error", "message": "boom"},
                        },
                    }
                else:
                    result = {"type": kind}
                out.append({"custom_id": cid, "result": result})
            return httpx.Response(200, text="".join(json.dumps(o) + "\n" for o in out))
        return httpx.Response(404, json={"error": {"message": f"unexpected {method} {path}"}})


PROVIDERS = {
    "openai": ("gpt-6.1-terra", FakeOpenAI, OPENAI_REQUEST_USD),
    "anthropic": ("claude-sonnet-5-5", FakeAnthropic, ANTHROPIC_REQUEST_USD),
}


def submit(
    engine: Engine,
    provider: str,
    fake: Any,
    docs: list[Document],
    guard: SpendGuard,
    seat: str | None = None,
    *,
    billing_account: str | None = None,
    **kw: Any,
) -> batch_api.SubmitReport:
    model = PROVIDERS[provider][0]
    options = {"transport": httpx.MockTransport(fake)}
    if billing_account is not None:
        options["account"] = billing_account
    return batch_api.submit_seat_batches(
        engine,
        seat=seat or seat_name(),
        provider=provider,
        model=model,
        effort="high",
        documents=docs,
        options=options,
        run_id="test-run",
        guard=guard,
        **kw,
    )


def poll(
    engine: Engine, fake: Any, guard: SpendGuard, job_id: uuid.UUID, *, all_reports: bool = False
) -> Any:
    reports = batch_api.poll_batches(
        engine, job_id=job_id, transport=httpx.MockTransport(fake), guard=guard
    )
    if all_reports:
        return reports
    (report,) = [r for r in reports if not r.status.startswith("recovery:")]
    return report


def job_row(engine: Engine, job_id: uuid.UUID) -> LLMBatchJob:
    with Session(engine, expire_on_commit=False) as session:
        job = session.get(LLMBatchJob, job_id)
        assert job is not None
        session.expunge(job)
        return job


def requests_of(engine: Engine, job_id: uuid.UUID) -> list[LLMBatchRequest]:
    with Session(engine, expire_on_commit=False) as session:
        rows = list(
            session.scalars(
                select(LLMBatchRequest)
                .where(LLMBatchRequest.job_id == job_id)
                .order_by(LLMBatchRequest.custom_id)
            )
        )
        session.expunge_all()
        return rows


def ledger(engine: Engine, job_id: uuid.UUID) -> list[LLMCostLedger]:
    with Session(engine, expire_on_commit=False) as session:
        req_ids = select(LLMBatchRequest.id).where(LLMBatchRequest.job_id == job_id)
        rows = list(
            session.scalars(
                select(LLMCostLedger).where(LLMCostLedger.batch_request_id.in_(req_ids))
            )
        )
        session.expunge_all()
        return rows


def open_reservations(rows: list[LLMCostLedger]) -> list[LLMCostLedger]:
    closed = {r.reservation_id for r in rows if r.entry in ("settle", "release")}
    return [r for r in rows if r.entry == "reserve" and r.id not in closed]


def sync_body(engine: Engine, provider: str, docs: list[Document]) -> dict[str, Any]:
    """The body the sync API path sends for the same documents (captured at the transport)."""
    from mi.annotation.prompts import to_llm_document
    from mi.llm.providers import REGISTRY

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        ids = ids_in(body)
        return httpx.Response(
            200, json=openai_reply(ids) if provider == "openai" else anthropic_reply(ids)
        )

    llm_docs = [to_llm_document(d) for d in docs]
    sync = REGISTRY[provider](
        PROVIDERS[provider][0], "api", effort="high", transport=httpx.MockTransport(handler)
    )
    # The runner's current annotation contract (Q11a prompt v2), as sync delivery sends it.
    schema = batch_schema(batch_api.current_contract().json_schema, [d.id for d in llm_docs])
    with call_context(engine=engine, seat="sync-compare"):
        sync.complete("annotation", batch_api.batch_prompt(), schema, llm_docs)
    assert len(captured) == 1
    body = captured[0]
    # The sync-only Standard tier pin (OpenAI's service_tier) never goes into Batch API lines.
    if provider == "openai":
        assert body.pop("service_tier") == "default"
    return body


def docs_by_id(docs: list[Document], ids: list[uuid.UUID]) -> list[Document]:
    by_id = {d.id: d for d in docs}
    return [by_id[i] for i in ids]


def call_log_records() -> list[dict[str, Any]]:
    root = Path(os.environ["MI_DATA_ROOT"])
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("llm_calls/*/*/*/calls.jsonl.zst")):
        out.extend(rawlog.read(path))
    return out


# --- submission -----------------------------------------------------------------------------


def test_openai_submit_uploads_exact_jsonl_identical_to_sync_bodies(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    docs = make_docs(engine, 20)
    report = submit(engine, "openai", fake, docs, guard_for(engine))

    assert report.status == "submitted" and report.provider_batch_id == fake.id
    assert report.requests == 2 and report.documents == 20
    assert fake.calls[:2] == [("POST", "/v1/files"), ("POST", "/v1/batches")]
    assert b'name="purpose"' in fake.uploaded and b"batch" in fake.uploaded
    assert fake.created[0]["endpoint"] == "/v1/responses"
    assert fake.created[0]["completion_window"] == "24h"
    assert fake.created[0]["input_file_id"] == "file-in-1"
    assert fake.created[0]["metadata"] == {"mi_job_id": str(report.job_id)}

    job = job_row(engine, report.job_id)
    assert job.status == "submitted" and job.provider_batch_id == fake.id
    assert job.submitted_at is not None and job.input_file_id == "file-in-1"
    path = api_root / job.request_lines_path
    assert re.fullmatch(
        r"llm_batches/\d{4}/\d{2}/\d{2}/" + str(job.id) + r"\.jsonl", job.request_lines_path
    )
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    content = path.read_text()
    assert job.request_lines_sha256 == __import__("hashlib").sha256(content.encode()).hexdigest()
    assert content.encode() in fake.uploaded  # the persisted bytes are exactly what was uploaded
    persisted = [json.loads(line) for line in content.splitlines()]
    assert persisted == fake.lines and len(persisted) == 2

    reqs = requests_of(engine, job.id)
    assert [r.custom_id for r in reqs] == [line["custom_id"] for line in persisted]
    for req, line in zip(reqs, persisted, strict=True):
        assert line["method"] == "POST" and line["url"] == "/v1/responses"
        body = line["body"]
        assert [str(i) for i in req.document_ids] == ids_in(body)
        # Cache-friendly: the static prefix is the first input item, same key for every request.
        assert body["input"][0]["role"] == "developer"
        assert "<<<BEGIN_DOCUMENT" not in body["input"][0]["content"]
        assert "<<<BEGIN_DOCUMENT" in body["input"][1]["content"]
        assert body["prompt_cache_key"] == persisted[0]["body"]["prompt_cache_key"]
        assert body["input"][0] == persisted[0]["body"]["input"][0]
        assert body == sync_body(
            engine, "openai", docs_by_id(make_docs_reload(engine, docs), req.document_ids)
        )


def test_anthropic_submit_sends_message_batch_identical_to_sync_bodies(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeAnthropic()
    docs = make_docs(engine, 20)
    report = submit(engine, "anthropic", fake, docs, guard_for(engine))

    assert report.status == "submitted" and report.provider_batch_id == fake.id
    assert fake.calls == [("POST", "/v1/messages/batches")]
    job = job_row(engine, report.job_id)
    persisted = [
        json.loads(line) for line in (api_root / job.request_lines_path).read_text().splitlines()
    ]
    assert persisted == fake.requests
    reqs = requests_of(engine, job.id)
    for req, line in zip(reqs, persisted, strict=True):
        assert set(line) == {"custom_id", "params"} and line["custom_id"] == req.custom_id
        params = line["params"]
        assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert params["system"] == persisted[0]["params"]["system"]
        assert params == sync_body(
            engine, "anthropic", docs_by_id(make_docs_reload(engine, docs), req.document_ids)
        )


def test_reservations_precede_any_http_at_batch_prices(engine: Engine, api_root: Path) -> None:
    fake = FakeOpenAI()
    seat = seat_name()
    seen: list[tuple[int, int, bool]] = []

    def before(request: httpx.Request) -> None:
        if seen:
            return
        with Session(engine) as session:
            job = session.scalars(select(LLMBatchJob).where(LLMBatchJob.seat == seat)).one()
            reqs = list(
                session.scalars(select(LLMBatchRequest).where(LLMBatchRequest.job_id == job.id))
            )
            reserved = session.scalar(
                select(func.count()).where(
                    LLMCostLedger.entry == "reserve",
                    LLMCostLedger.delivery == "batch",
                    LLMCostLedger.batch_request_id.in_([r.id for r in reqs]),
                )
            )
            seen.append(
                (
                    len(reqs),
                    reserved or 0,
                    bool(job.provider_status["mi"].get("submit_attempted_at")),
                )
            )

    fake.before = before
    docs = make_docs(engine, 30)
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, docs, guard, seat=seat)
    assert seen == [(2, 2, True)]  # every request reserved and the attempt marked before HTTP

    api = batch_api.build_provider("openai", "gpt-6.1-terra", effort="high")
    plans = batch_api.build_requests(api, docs)
    price = load_price_table().price("openai", "gpt-6.1-terra")
    expected = sum(
        (price.upper_bound_cost(p.estimate, delivery="batch") for p in plans), Decimal(0)
    )
    assert report.reserved_usd == expected
    full = sum((price.upper_bound_cost(p.estimate) for p in plans), Decimal(0))
    assert abs(expected - full / 2) <= Decimal("0.000002")  # batch price = half (micro-$ rounding)


def test_budget_refusal_sends_nothing_and_releases_partial_reservations(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reservation refused mid-job (e.g. a concurrent spend after planning) refuses the
    whole job: nothing is sent and the reservations already made are released."""
    monkeypatch.setattr(batch_api, "fit_to_allowance", lambda plans, *a, **k: list(plans))
    docs = make_docs(engine, 30)
    api = batch_api.build_provider("openai", "gpt-6.1-terra", effort="high")
    plans = batch_api.build_requests(api, docs)
    price = load_price_table().price("openai", "gpt-6.1-terra")
    first, second = (price.upper_bound_cost(p.estimate, delivery="batch") for p in plans)
    fake = FakeOpenAI()
    seat = seat_name()
    guard = guard_for(engine, openai=str(first + second / 2))  # room for one request only

    with pytest.raises(BudgetExceeded):
        submit(engine, "openai", fake, docs, guard, seat=seat)

    assert fake.calls == []
    with Session(engine) as session:
        job = session.scalars(select(LLMBatchJob).where(LLMBatchJob.seat == seat)).one()
        job_id = job.id
        assert job.status == "failed" and job.provider_batch_id is None
    rows = ledger(engine, job_id)
    assert [r.entry for r in rows].count("reserve") == 1
    assert [r.entry for r in rows].count("release") == 1
    assert open_reservations(rows) == []
    assert account(guard, "openai").reserved_usd == 0
    # The refused job's documents are not in flight: the next night can pick them up.
    assert batch_api.pending_document_ids(engine, seat=seat) == set()


def account(guard: SpendGuard, name: str) -> Any:
    (row,) = [a for a in guard.summary(f"{guard.now():%Y-%m}").accounts if a.account == name]
    return row


def test_submission_waits_for_the_night_window(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.ops import window

    monkeypatch.setattr(window, "utc_now", lambda: datetime(2026, 11, 15, 12, tzinfo=UTC))
    fake = FakeOpenAI()
    docs = make_docs(engine, 10)
    with pytest.raises(WindowClosed):
        submit(engine, "openai", fake, docs, guard_for(engine))
    assert fake.calls == []


def test_in_flight_documents_are_not_resubmitted(engine: Engine, api_root: Path) -> None:
    fake = FakeOpenAI()
    seat = seat_name()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    first = submit(engine, "openai", fake, docs, guard, seat=seat)
    assert batch_api.pending_document_ids(engine, seat=seat) == {d.id for d in docs}
    again = submit(engine, "openai", FakeOpenAI(), docs, guard, seat=seat)
    assert again.status == "idle" and again.skipped_in_flight == 10 and again.job_id is None
    assert first.status == "submitted"


# --- polling, ingestion, pricing ------------------------------------------------------------


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_poll_ingests_annotations_and_settles_at_batch_prices(
    engine: Engine, api_root: Path, provider: str
) -> None:
    model, fake_cls, request_usd = PROVIDERS[provider]
    fake = fake_cls()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    report = submit(engine, provider, fake, docs, guard)

    running = poll(engine, fake, guard, report.job_id)
    assert running.status == "submitted" and running.succeeded == 0
    assert job_row(engine, report.job_id).last_polled_at is not None

    fake.status = "completed" if provider == "openai" else "ended"
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.succeeded == 1 and done.usd == request_usd

    job = job_row(engine, report.job_id)
    assert job.status == "ingested" and job.ended_at is not None and job.ingested_at is not None
    (req,) = requests_of(engine, job.id)
    assert req.status == "ingested" and req.usd == request_usd and req.ingested_at is not None
    rows = ledger(engine, job.id)
    (settle,) = [r for r in rows if r.entry == "settle"]
    assert settle.usd == request_usd and settle.delivery == "batch"
    assert settle.reservation_id == req.reservation_id
    assert open_reservations(rows) == []
    # The same usage at sync prices would cost exactly twice as much.
    usage = TokenUsage.from_dict(
        {"input": 600, "cache_read": 400, "output": 300, "reasoning": 100}
        if provider == "openai"
        else {"input": 500, "cache_read": 1000, "cache_write": 200, "output": 400}
    )
    assert guard.prices.price(provider, model).cost(usage) == 2 * request_usd

    storage = batch_api.default_storage_seat(job.seat or "", provider, model, "high")
    contract = batch_api.current_contract()  # the job's contract (Q11a prompt v2)
    with Session(engine) as session:
        for doc in docs:
            stored = session.get(Document, doc.id)
            assert stored is not None
            ann = get_successful_annotation(
                session,
                doc=stored,
                seat_config=storage,
                template_sha=contract.template_sha,
                schema_version=contract.schema_version,
            )
            assert ann is not None and ann.event_type == "other"
            assert ann.data["provenance"]["provider"] == provider
        run = session.get(ExtractionRun, ann.extraction_run_id)
        assert run is not None
        assert run.provenance["delivery"] == "batch"
        assert run.provenance["provider_batch_id"] == job.provider_batch_id
        assert run.provenance["custom_id"] == req.custom_id


def _counts(engine: Engine, job_id: uuid.UUID, docs: list[Document]) -> dict[str, int]:
    ids = [d.id for d in docs]
    with Session(engine) as session:
        req_ids = select(LLMBatchRequest.id).where(LLMBatchRequest.job_id == job_id)
        call_ids = select(LLMBatchRequest.call_id).where(LLMBatchRequest.job_id == job_id)
        return {
            "annotations": session.scalar(
                select(func.count()).where(Annotation.document_id.in_(ids))
            )
            or 0,
            "ok": session.scalar(
                select(func.count()).where(Annotation.document_id.in_(ids), Annotation.ok.is_(True))
            )
            or 0,
            "runs": session.scalar(
                select(func.count())
                .select_from(ExtractionRun)
                .where(ExtractionRun.document_ids.overlap(ids))
            )
            or 0,
            "settles": session.scalar(
                select(func.count()).where(
                    LLMCostLedger.entry == "settle", LLMCostLedger.batch_request_id.in_(req_ids)
                )
            )
            or 0,
            "calls": session.scalar(select(func.count()).where(LLMCall.id.in_(call_ids))) or 0,
        }


def test_poll_twice_and_crash_mid_ingest_never_double_write_or_charge(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.annotation.store as store

    fake = FakeOpenAI()
    docs = make_docs(engine, 20)  # two requests of 10
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, docs, guard)
    fake.status = "completed"

    real = store.store_batch_annotations
    calls = {"n": 0}

    def crash_on_second(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise Crash("simulated crash mid-ingest")
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "store_batch_annotations", crash_on_second)
    with pytest.raises(Crash, match="simulated crash"):
        poll(engine, fake, guard, report.job_id)
    first, second = requests_of(engine, report.job_id)
    assert first.status == "ingested" and second.status == "pending"
    assert job_row(engine, report.job_id).status == "ended"
    # The second request was already settled and logged before the crash.
    mid = _counts(engine, report.job_id, docs)
    assert mid == {"annotations": 10, "ok": 10, "runs": 1, "settles": 2, "calls": 2}

    monkeypatch.setattr(store, "store_batch_annotations", real)
    resumed = poll(engine, fake, guard, report.job_id)
    assert resumed.status == "ingested" and resumed.succeeded == 1
    after = _counts(engine, report.job_id, docs)
    assert after == {"annotations": 20, "ok": 20, "runs": 2, "settles": 2, "calls": 2}

    # Polling again (all jobs, or this job explicitly) changes nothing.
    batch_api.poll_batches(engine, transport=httpx.MockTransport(fake), guard=guard)
    poll(engine, fake, guard, report.job_id)
    assert _counts(engine, report.job_id, docs) == after
    rows = ledger(engine, report.job_id)
    assert sum((r.usd for r in rows if r.entry == "settle"), Decimal(0)) == 2 * OPENAI_REQUEST_USD
    assert len(call_log_records_for(report.job_id)) == 2


def call_log_records_for(job_id: uuid.UUID) -> list[dict[str, Any]]:
    return [r for r in call_log_records() if r.get("batch_job_id") == str(job_id)]


def test_resubmission_after_ingest_does_not_duplicate_cells(engine: Engine, api_root: Path) -> None:
    """Ingest is idempotent per (document, seat, prompt_sha, schema_version) across jobs too."""
    seat = seat_name()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    for _ in range(2):
        fake = FakeOpenAI()
        report = submit(engine, "openai", fake, docs, guard, seat=seat)
        fake.status = "completed"
        assert poll(engine, fake, guard, report.job_id).status == "ingested"
    with Session(engine) as session:
        ok = session.scalar(
            select(func.count()).where(
                Annotation.document_id.in_([d.id for d in docs]), Annotation.ok.is_(True)
            )
        )
    assert ok == 10


# --- partial failures, expiry, cancellation -------------------------------------------------


def test_openai_partial_failure_and_expiry_release_unbilled_requests(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    docs = make_docs(engine, 45)  # three requests of 15
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, docs, guard)
    reqs = requests_of(engine, report.job_id)
    assert len(reqs) == 3
    fake.outcomes = {reqs[1].custom_id: "error", reqs[2].custom_id: "expired"}
    fake.status = "expired"

    done = poll(engine, fake, guard, report.job_id)
    assert (done.succeeded, done.errored, done.expired) == (1, 1, 1)
    assert done.usd == OPENAI_REQUEST_USD and done.status == "ingested"
    ok_req, err_req, exp_req = requests_of(engine, report.job_id)
    assert (ok_req.status, err_req.status, exp_req.status) == ("ingested", "errored", "expired")
    assert err_req.usd == 0 and exp_req.usd == 0
    assert OPENAI_KEY not in (err_req.error or "")

    rows = ledger(engine, report.job_id)
    closes = {r.reservation_id: r.entry for r in rows if r.entry in ("settle", "release")}
    assert closes == {
        ok_req.reservation_id: "settle",
        err_req.reservation_id: "release",
        exp_req.reservation_id: "release",
    }
    with Session(engine) as session:
        # Errored requests store failed attempts; expired ones store nothing (retried later).
        for doc_id in err_req.document_ids:
            failed = list_failed_annotations(session, document_id=doc_id)
            assert len(failed) == 1 and failed[0].status == "failed"
            assert OPENAI_KEY not in (failed[0].error or "")
        for doc_id in exp_req.document_ids:
            assert session.scalar(select(func.count()).where(Annotation.document_id == doc_id)) == 0


def test_openai_invalid_output_is_billed_and_stored_as_failed_attempts(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, docs, guard)
    (req,) = requests_of(engine, report.job_id)
    fake.outcomes = {req.custom_id: "invalid"}
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    assert done.invalid == 1 and done.usd == OPENAI_REQUEST_USD  # billed although unusable
    (req,) = requests_of(engine, report.job_id)
    assert req.status == "ingested" and "not valid JSON" in (req.error or "")
    with Session(engine) as session:
        assert all(len(list_failed_annotations(session, document_id=d.id)) == 1 for d in docs)
    (record,) = call_log_records_for(report.job_id)
    assert record["status"] == "INVALID" and record["validation_errors"]


def test_anthropic_cancel_then_poll_ingests_finished_and_releases_canceled(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeAnthropic()
    docs = make_docs(engine, 20)
    guard = guard_for(engine)
    report = submit(engine, "anthropic", fake, docs, guard)
    status = batch_api.cancel_batch(
        engine, report.job_id, transport=httpx.MockTransport(fake), guard=guard
    )
    assert (
        status.startswith("cancelling")
        and ("POST", f"/v1/messages/batches/{fake.id}/cancel") in fake.calls
    )

    first, second = requests_of(engine, report.job_id)
    fake.outcomes = {second.custom_id: "canceled"}
    fake.status = "ended"
    done = poll(engine, fake, guard, report.job_id)
    assert (done.succeeded, done.canceled) == (1, 1) and done.usd == ANTHROPIC_REQUEST_USD
    first, second = requests_of(engine, report.job_id)
    assert (first.status, second.status) == ("ingested", "canceled")
    assert open_reservations(ledger(engine, report.job_id)) == []


def test_anthropic_all_expired_job_releases_everything(engine: Engine, api_root: Path) -> None:
    fake = FakeAnthropic()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    report = submit(engine, "anthropic", fake, docs, guard)
    (req,) = requests_of(engine, report.job_id)
    fake.outcomes = {req.custom_id: "expired"}
    fake.status = "ended"
    done = poll(engine, fake, guard, report.job_id)
    assert done.expired == 1 and done.usd == 0 and done.status == "expired"
    assert open_reservations(ledger(engine, report.job_id)) == []
    assert account(guard, "anthropic").spent_usd == 0


def test_cancel_before_submission_releases_reservations(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenAI()
    seat = seat_name()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)

    def crash(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt("crash between reserve and submit")

    real = batch_api._submit_job
    monkeypatch.setattr(batch_api, "_submit_job", crash)
    with pytest.raises(KeyboardInterrupt):
        submit(engine, "openai", fake, docs, guard, seat=seat)
    monkeypatch.setattr(batch_api, "_submit_job", real)
    with Session(engine) as session:
        job_id = session.scalars(select(LLMBatchJob.id).where(LLMBatchJob.seat == seat)).one()
    assert job_row(engine, job_id).status == "prepared"
    assert len(open_reservations(ledger(engine, job_id))) == 1

    assert (
        batch_api.cancel_batch(engine, job_id, transport=httpx.MockTransport(fake), guard=guard)
        == "cancelled"
    )
    assert fake.calls == []
    assert job_row(engine, job_id).status == "cancelled"
    assert open_reservations(ledger(engine, job_id)) == []
    assert [r.status for r in requests_of(engine, job_id)] == ["canceled"]


# --- crash between reserve and submit -------------------------------------------------------


def test_crash_before_submit_attempt_resumes_with_exactly_one_submission(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenAI()
    seat = seat_name()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    real = batch_api._submit_job

    def crash(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt("crash between reserve and submit")

    monkeypatch.setattr(batch_api, "_submit_job", crash)
    with pytest.raises(KeyboardInterrupt):
        submit(engine, "openai", fake, docs, guard, seat=seat)
    monkeypatch.setattr(batch_api, "_submit_job", real)

    # A new submission only adopts; it never sends the crashed job without authorization.
    again = submit(engine, "openai", fake, docs, guard, seat=seat)
    assert again.status == "idle" and again.skipped_in_flight == 10
    (waiting,) = again.resumed
    assert waiting.endswith(":waiting") and fake.calls == []
    (resumed,) = batch_api.resume_prepared_jobs(
        engine, seat=seat, transport=httpx.MockTransport(fake), guard=guard, authorize=ALLOW
    )
    assert resumed.endswith(":submitted")
    assert fake.calls.count(("POST", "/v1/batches")) == 1
    job_id = uuid.UUID(resumed.split(":")[0])
    assert job_row(engine, job_id).provider_batch_id == fake.id
    # Nothing left to resume: a third run submits nothing more.
    third = submit(engine, "openai", fake, docs, guard, seat=seat)
    assert third.resumed == () and fake.calls.count(("POST", "/v1/batches")) == 1


def ALLOW(request: Any) -> batch_api.SendDecision:
    return batch_api.SendDecision(True)


@pytest.fixture
def no_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reconcile immediately instead of waiting RECONCILE_GRACE after the lost reply."""
    monkeypatch.setattr(batch_api, "RECONCILE_GRACE", timedelta(0))


def only_job(engine: Engine, seat: str) -> uuid.UUID:
    with Session(engine) as session:
        return session.scalars(select(LLMBatchJob.id).where(LLMBatchJob.seat == seat)).one()


def unrelated_batches(count: int, created_at: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"batch_other_{uuid.uuid4().hex[:10]}",
            "status": "completed",
            "created_at": created_at,
            "metadata": {"mi_job_id": str(uuid.uuid4())},
        }
        for _ in range(count)
    ]


@pytest.mark.parametrize("listed_on_page_two", [True, False])
def test_openai_lost_create_reply_is_adopted_only_on_a_positive_page_match(
    engine: Engine, api_root: Path, no_grace: None, listed_on_page_two: bool
) -> None:
    """OpenAI accepts the create and the reply is lost: recovery pages through the batch list.
    A match on page two is adopted. Paging past the job without a match keeps it held."""
    fake = FakeOpenAI()
    fake.drop_create_reply = True
    seat = seat_name()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, "openai", fake, docs, guard, seat=seat)
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    assert job.status == "prepared" and job.provider_batch_id is None
    assert job.provider_status["mi"]["submission_unknown"] is True
    assert batch_api.pending_document_ids(engine, seat=seat) == {d.id for d in docs}
    assert len(open_reservations(ledger(engine, job_id))) == 1  # maybe billed: still held
    assert len(fake.created) == 1

    now = int(datetime.now(UTC).timestamp())
    if listed_on_page_two:
        mine = {**fake.batch(), "metadata": {"mi_job_id": str(job_id)}}
        fake.listed = [*unrelated_batches(150, now), mine]
    else:  # nothing of ours; the second page is already older than the job
        fake.listed = unrelated_batches(100, now) + unrelated_batches(100, now - 3 * 3600)

    (report,) = [
        r
        for r in poll(engine, fake, guard, job_id, all_reports=True)
        if r.status.startswith("recovery")
    ]
    assert report.status == ("recovery:adopted" if listed_on_page_two else "recovery:unknown")
    assert len(fake.list_params) == 2 and fake.list_params[1]["after"] == fake.listed[99]["id"]
    if not listed_on_page_two:
        assert len(fake.created) == 1
        outcome = batch_api.resume_prepared_jobs(
            engine, job_id=job_id, transport=httpx.MockTransport(fake), guard=guard, authorize=ALLOW
        )
        assert outcome == (f"{job_id}:unknown",)
    assert fake.calls.count(("POST", "/v1/files")) == 1
    assert len(fake.created) == 1
    job = job_row(engine, job_id)
    assert (job.status, job.provider_batch_id) == (
        ("submitted", fake.id) if listed_on_page_two else ("prepared", None)
    )
    assert len(open_reservations(ledger(engine, job_id))) == 1
    assert batch_api.pending_document_ids(engine, seat=seat) == {d.id for d in docs}
    batch_api.poll_batches(engine, job_id=job_id, transport=httpx.MockTransport(fake), guard=guard)
    assert len(fake.created) == 1


def test_openai_lost_reply_is_not_decided_within_the_grace_period(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    fake.drop_create_reply = True
    seat = seat_name()
    guard = guard_for(engine)
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, "openai", fake, make_docs(engine, 10), guard, seat=seat)
    job_id = only_job(engine, seat)
    outcome = batch_api.resume_prepared_jobs(
        engine, seat=seat, transport=httpx.MockTransport(fake), guard=guard
    )
    assert outcome == (f"{job_id}:unknown",)
    assert fake.list_params == [] and len(fake.created) == 1


@pytest.mark.parametrize("recover", [True, False], ids=["direct_call", "caller_recovered_first"])
def test_a_submission_recovers_the_seat_first_unless_its_caller_already_did(
    engine: Engine, api_root: Path, no_grace: None, recover: bool
) -> None:
    """The direct batch API is unchanged: ``submit_seat_batches`` resumes the seat's prepared jobs
    before it sends, so an earlier job whose create reply was lost is looked up (the whole batch
    list) and adopted when found. The runner recovers the seat itself, under the seat lock and
    before its policy check, and passes ``recover=False`` (Q11a merge retry review): then the
    only provider requests are the new job's own upload and create, and the earlier job stays
    held (documents in flight, reservation open) until a later recovery adopts it."""
    fake = FakeOpenAI()
    fake.drop_create_reply = True
    seat, guard = seat_name(), guard_for(engine)
    first = make_docs(engine, 5)
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, "openai", fake, first, guard, seat=seat)
    earlier = only_job(engine, seat)
    lost = fake.batch()  # what the provider made of the create whose reply was lost
    now = int(datetime.now(UTC).timestamp())
    fake.listed = [*unrelated_batches(150, now), lost]  # found on the second page
    fake.id = f"batch_{uuid.uuid4().hex[:12]}"  # the next create gets a batch id of its own
    fake.calls.clear()

    second = make_docs(engine, 5)
    # A direct call passes nothing: the default is what every direct caller gets.
    report = submit(
        engine, "openai", fake, second, guard, seat=seat, **({} if recover else {"recover": False})
    )
    lookup = [("GET", "/v1/batches")] * 2
    own_send = [("POST", "/v1/files"), ("POST", "/v1/batches")]
    assert report.status == "submitted" and report.documents == 5, report
    assert {d for r in requests_of(engine, report.job_id) for d in r.document_ids} == {
        d.id for d in second
    }
    if recover:
        assert report.resumed == (f"{earlier}:adopted",)
        assert fake.calls == [*lookup, *own_send]
    else:
        assert report.resumed == ()
        assert fake.calls == own_send
        held = job_row(engine, earlier)
        assert (held.status, held.provider_batch_id) == ("prepared", None)
        assert len(open_reservations(ledger(engine, earlier))) == 1
        assert batch_api.pending_document_ids(engine, seat=seat) >= {d.id for d in first}
        assert batch_api.resume_prepared_jobs(
            engine, seat=seat, transport=httpx.MockTransport(fake), guard=guard
        ) == (f"{earlier}:adopted",)
    adopted = job_row(engine, earlier)
    assert (adopted.status, adopted.provider_batch_id) == ("submitted", lost["id"])
    assert len(open_reservations(ledger(engine, earlier))) == 1
    assert len(fake.created) == 2  # the earlier create and the new one, nothing sent twice


def test_anthropic_lost_create_reply_holds_documents_and_money_until_owner_confirms(
    engine: Engine, api_root: Path, no_grace: None
) -> None:
    """Anthropic accepts the create and the reply is lost. There is no lookup: the job stays
    prepared (documents in flight, reservations held), is never sent again by recovery or by a
    new submission, and cancel releases it only with --confirm-not-submitted."""
    fake = FakeAnthropic()
    fake.drop_create_reply = True
    seat = seat_name()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, "anthropic", fake, docs, guard, seat=seat)
    job_id = only_job(engine, seat)

    assert batch_api.resume_prepared_jobs(
        engine, seat=seat, transport=httpx.MockTransport(fake), guard=guard
    ) == (f"{job_id}:unknown",)
    polled = batch_api.poll_batches(
        engine, job_id=job_id, transport=httpx.MockTransport(fake), guard=guard
    )
    assert [r.status for r in polled if r.status.startswith("recovery")] == ["recovery:unknown"]
    again = submit(engine, "anthropic", fake, docs, guard, seat=seat)
    assert again.status == "idle" and again.skipped_in_flight == 10
    assert fake.calls.count(("POST", "/v1/messages/batches")) == 1  # never resubmitted
    job = job_row(engine, job_id)
    assert job.status == "prepared" and "--confirm-not-submitted" in (job.error or "")
    assert batch_api.pending_document_ids(engine, seat=seat) == {d.id for d in docs}
    assert len(open_reservations(ledger(engine, job_id))) == 1

    with pytest.raises(batch_api.BatchSubmissionUnknown, match="--confirm-not-submitted"):
        batch_api.cancel_batch(engine, job_id, transport=httpx.MockTransport(fake), guard=guard)
    assert job_row(engine, job_id).status == "prepared"
    assert len(open_reservations(ledger(engine, job_id))) == 1

    status = batch_api.cancel_batch(
        engine, job_id, transport=httpx.MockTransport(fake), guard=guard, confirm_not_submitted=True
    )
    assert status == "cancelled"
    assert open_reservations(ledger(engine, job_id)) == []
    assert batch_api.pending_document_ids(engine, seat=seat) == set()


def test_cli_cancel_needs_the_confirmation_flag_for_an_unconfirmed_job(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.engine as db_engine

    fake = FakeAnthropic()
    fake.drop_create_reply = True
    seat = seat_name()
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, "anthropic", fake, make_docs(engine, 10), guard_for(engine), seat=seat)
    job_id = only_job(engine, seat)
    monkeypatch.setattr(db_engine, "make_engine", lambda *a, **k: engine)
    runner = CliRunner()
    refused = runner.invoke(annotate_app, ["batches", "cancel", str(job_id)])
    assert refused.exit_code == 2 and "--confirm-not-submitted" in refused.output
    assert len(open_reservations(ledger(engine, job_id))) == 1
    ok = runner.invoke(annotate_app, ["batches", "cancel", str(job_id), "--confirm-not-submitted"])
    assert ok.exit_code == 0 and "cancelled" in ok.output, ok.output
    assert open_reservations(ledger(engine, job_id)) == []


def test_definite_submission_error_releases_reservations(engine: Engine, api_root: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, json={"error": {"type": "invalid_request_error", "message": "bad"}}
        )

    seat = seat_name()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    with pytest.raises(Exception, match="HTTP 400"):
        batch_api.submit_seat_batches(
            engine,
            seat=seat,
            provider="anthropic",
            model="claude-sonnet-5-5",
            effort="high",
            documents=docs,
            options={"transport": httpx.MockTransport(handler)},
            guard=guard,
        )
    with Session(engine) as session:
        job_id = session.scalars(select(LLMBatchJob.id).where(LLMBatchJob.seat == seat)).one()
    assert job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []


# --- call log -------------------------------------------------------------------------------


def test_call_log_records_reasoning_blocks_batch_ids_and_no_key_material(
    engine: Engine, api_root: Path
) -> None:
    jobs = {}
    batch_ids: list[str] = []
    for provider in ("openai", "anthropic"):
        fake = PROVIDERS[provider][1]()
        guard = guard_for(engine)
        report = submit(engine, provider, fake, make_docs(engine, 10), guard)
        fake.status = "completed" if provider == "openai" else "ended"
        poll(engine, fake, guard, report.job_id)
        jobs[provider] = report.job_id
        batch_ids.append(fake.id)

    (oa,) = call_log_records_for(jobs["openai"])
    (an,) = call_log_records_for(jobs["anthropic"])
    for record, provider in ((oa, "openai"), (an, "anthropic")):
        (req,) = requests_of(engine, jobs[provider])
        job = job_row(engine, jobs[provider])
        assert record["schema"] == "mi.llm.call/1"
        assert record["call_id"] == str(req.call_id)
        assert record["delivery"] == "batch" and record["mode"] == "api"
        assert record["provider_batch_id"] == job.provider_batch_id
        assert record["custom_id"] == req.custom_id
        assert record["status"] == "OK" and record["validation_errors"] == []
        assert record["usd"] == str(PROVIDERS[provider][2])
        assert record["price_version"] == load_price_table().version
        assert record["usage"]["output"] > 0
        assert [d["id"] for d in record["documents"]] == [str(i) for i in req.document_ids]
        assert all(d["content_version"] == 1 and d["text_sha256"] for d in record["documents"])
        assert record["request"]["line"]["custom_id"] == req.custom_id
        assert record["response"]["result"]["custom_id"] == req.custom_id
        assert record["reasoning_settings"]
    assert oa["reasoning"][0]["encrypted_content"] == "gAAAAENCRYPTEDreasoningBLOB=="
    assert oa["reasoning"][0]["summary"][0]["text"] == "Checked each document."
    assert oa["reasoning_settings"]["reasoning"] == {"summary": "auto", "effort": "high"}
    assert oa["usage"]["reasoning"] == 100 and oa["usage"]["cache_read"] == 400
    envelope = oa["response"]["result"]["response"]
    assert oa["provider_request_id"] == envelope["request_id"] != envelope["body"]["id"]
    (oa_close,) = [r for r in ledger(engine, jobs["openai"]) if r.entry == "settle"]
    assert oa_close.provider_request_id == envelope["request_id"]
    assert an["reasoning"] == [
        {"type": "thinking", "thinking": "Summary of thinking.", "signature": "SIGabc123"},
        {"type": "redacted_thinking", "data": "REDACTEDthinkingDATA=="},
    ]
    assert an["usage"]["cache_write"] == 200

    with Session(engine) as session:
        rows = list(
            session.scalars(select(LLMCall).where(LLMCall.provider_batch_id.in_(batch_ids)))
        )
        call_ids = {uuid.UUID(oa["call_id"]), uuid.UUID(an["call_id"])}
        mine = [r for r in rows if r.id in call_ids]
        assert len(mine) == 2 and {r.delivery for r in mine} == {"batch"}
        assert all(r.usd is not None and r.status == "OK" for r in mine)

    # No key material anywhere MI persisted.
    root = Path(os.environ["MI_DATA_ROOT"])
    for record in call_log_records():
        blob = json.dumps(record)
        assert OPENAI_KEY not in blob and ANTHROPIC_KEY not in blob
    for path in root.glob("llm_batches/**/*.jsonl"):
        text_ = path.read_text()
        assert OPENAI_KEY not in text_ and ANTHROPIC_KEY not in text_
    for job_id in jobs.values():
        blob = json.dumps(job_row(engine, job_id).provider_status)
        assert OPENAI_KEY not in blob and ANTHROPIC_KEY not in blob


def test_errored_result_with_key_text_is_redacted_in_call_log(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    (req,) = requests_of(engine, report.job_id)
    fake.outcomes = {req.custom_id: "error"}
    fake.status = "completed"
    assert poll(engine, fake, guard, report.job_id).errored == 1
    (record,) = call_log_records_for(report.job_id)
    assert record["status"] == "ERROR"
    blob = json.dumps(record)
    assert "server error for key" in blob and OPENAI_KEY not in blob


# --- CLI ------------------------------------------------------------------------------------


def test_cli_registers_batches_commands_and_lists_jobs(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.engine as db_engine

    runner = CliRunner()
    help_ = runner.invoke(annotate_app, ["batches", "--help"])
    assert help_.exit_code == 0
    for command in ("submit", "poll", "list", "cancel"):
        assert command in help_.output

    fake = FakeOpenAI()
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard_for(engine))
    monkeypatch.setattr(db_engine, "make_engine", lambda *a, **k: engine)
    listed = runner.invoke(annotate_app, ["batches", "list", "--json", "--limit", "200"])
    assert listed.exit_code == 0, listed.output
    rows = {r["job_id"]: r for r in json.loads(listed.output)}
    row = rows[str(report.job_id)]
    assert row["status"] == "submitted" and row["provider_batch_id"] == fake.id
    assert row["requests_by_status"] == {"pending": 1}


def test_cli_submit_refuses_an_off_seat_before_any_work(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.engine as db_engine
    from mi.annotation.panel import write_panel_config

    write_panel_config({"seats": {"bulk-gpt-6.1-terra": {"mode": "off"}}})
    monkeypatch.setattr(db_engine, "make_engine", lambda *a, **k: engine)
    called: list[Any] = []
    monkeypatch.setattr(batch_api, "submit_seat_batches", lambda *a, **k: called.append(a))
    result = CliRunner().invoke(annotate_app, ["batches", "submit", "--seat", "bulk-gpt-6.1-terra"])
    assert result.exit_code == 2 and "is off" in result.output
    assert called == []


# --- review r1: recovery through the runner, persisted rates/prompt, doc cap, call log -----


class Crash(BaseException):
    """A worker killed mid-run (not an exception any layer handles)."""


def runner_seat(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch, docs: int, **seat: Any
) -> tuple[str, str, list[uuid.UUID]]:
    """A ``delivery: batch`` OpenAI seat on its own budget account and source."""
    import tests.annotation.test_api_seats as seats_t
    from mi.annotation.panel import write_panel_config

    account, name = "openai", f"api-{uuid.uuid4().hex[:10]}"
    seats_t.api_env(data_root, account=account, models=("gpt-6.1-terra",))
    source = seats_t.make_source(engine)
    ids = seats_t.make_docs(engine, source, docs)
    seats_t.only_sources(monkeypatch, source)
    write_panel_config(
        {
            "seats": {
                name: seats_t.api_seat(account, model="gpt-6.1-terra", delivery="batch", **seat)
            }
        }
    )
    return account, name, ids


def run_seat(
    engine: Engine,
    name: str,
    fake: Any,
    *,
    real_clock: bool = False,
    limit: int | None = None,
    now: datetime | None = None,
) -> Any:
    import tests.annotation.test_api_seats as seats_t
    from mi.annotation.gate import AnnotationQuotaGate
    from mi.annotation.runner import run_panel

    gate = (
        AnnotationQuotaGate(now_fn=lambda: now or datetime.now(UTC), ps_fn=lambda: [])
        if real_clock or now is not None  # the ledger's periods: the real (or given) clock
        else seats_t.gate()
    )
    (report,) = run_panel(
        engine,
        gate=gate,
        seat=name,
        limit=limit,
        route_options_hook=lambda cfg: (
            {"transport": httpx.MockTransport(fake)} if cfg.is_api else {}
        ),
    )
    return report


def crash_before_send(
    engine: Engine, name: str, fake: Any, monkeypatch: pytest.MonkeyPatch
) -> uuid.UUID:
    real = batch_api._submit_job

    def crash(*args: Any, **kwargs: Any) -> None:
        raise Crash("killed between reserve and submit")

    monkeypatch.setattr(batch_api, "_submit_job", crash)
    with pytest.raises(Crash):
        run_seat(engine, name, fake)
    monkeypatch.setattr(batch_api, "_submit_job", real)
    job_id = only_job(engine, name)
    assert job_row(engine, job_id).status == "prepared" and fake.calls == []
    return job_id


def test_runner_recovers_a_crashed_job_even_when_no_new_documents_remain(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The crash took the last five eligible documents: without recovery ahead of selection the
    next run would see them all in flight and go idle, stranding the job."""
    _account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)

    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:submitted",)
    assert report.status == "idle"  # nothing new to submit: all five are in the recovered job
    assert len(fake.created) == 1 and len(fake.lines) == 1
    assert ids_in(fake.lines[0]["body"]) == [
        str(i) for i in requests_of(engine, job_id)[0].document_ids
    ]
    job = job_row(engine, job_id)
    assert job.status == "submitted" and job.provider_batch_id == fake.id
    rows = ledger(engine, job_id)
    assert len(open_reservations(rows)) == 1  # re-reserved once; the old one released
    assert [r.entry for r in rows].count("release") == 1


def test_runner_recovery_rereserves_at_current_prices_and_releases_when_refused(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    from mi.llm.sandbox import write_private

    account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)
    # Output got 1000x dearer since the crash: the policy still allows the seat (little is
    # spent), but re-reserving the job at today's price no longer fits the $50 budget.
    prices = {"input": 2.0, "cache_read": 0.1, "cache_write": 2.0, "output": 10000.0}
    write_private(
        data_root,
        "etc/llm_pricing.yaml",
        yaml.safe_dump(
            {
                "version": 1,
                "effective_date": "2026-11-18",
                "currency": "USD",
                "unit": "per_1m_tokens",
                "batch_multiplier": {account: 0.5},
                "providers": {account: {"gpt-6.1-terra": prices}},
            }
        ),
    )
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:released",)
    assert fake.calls == []
    assert job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []


@pytest.mark.parametrize("policy", ["seat_off", "kill_switch", "budget"])
def test_recovery_never_sends_a_job_the_current_policy_refuses(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """After a crash the owner turned the seat off, engaged the kill switch or shrank the
    budget: neither the runner nor poll may send the saved job; it waits with its documents
    and reservations held until the policy allows it or the owner cancels it."""
    import yaml

    import tests.annotation.test_api_seats as seats_t
    from mi.annotation.panel import engage_kill_switch, write_panel_config
    from mi.llm.sandbox import write_private

    account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)
    expected = {
        "seat_off": "seat_mode_off",
        "kill_switch": "kill_switch",
        "budget": "budget_disabled",
    }[policy]
    if policy == "seat_off":
        write_panel_config(
            {
                "seats": {
                    name: seats_t.api_seat(
                        account, model="gpt-6.1-terra", delivery="batch", mode="off"
                    )
                }
            }
        )
    elif policy == "kill_switch":
        engage_kill_switch("test")
    else:
        write_private(
            data_root,
            "etc/llm_budgets.yaml",
            # The owner disabled the account (a budget merely too small for this job is not a
            # refusal: the job's own reservation is excluded and re-reservation decides).
            yaml.safe_dump({"version": 1, "monthly_usd": {account: 0}}),
        )
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:blocked:{expected}",)
    polled = batch_api.poll_batches(
        engine, job_id=job_id, transport=httpx.MockTransport(fake), guard=guard_for(engine)
    )
    assert [r.status for r in polled if r.status.startswith("recovery")] == ["recovery:waiting"]
    assert fake.calls == []
    assert job_row(engine, job_id).status == "prepared"
    assert len(open_reservations(ledger(engine, job_id))) == 1
    assert batch_api.pending_document_ids(engine, seat=name)


def test_mi_annotate_batches_poll_never_sends_a_crashed_job(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.engine as db_engine

    _account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)
    real_provider = batch_api.provider_for_job
    monkeypatch.setattr(
        batch_api,
        "provider_for_job",
        lambda job, transport=None: real_provider(job, transport=httpx.MockTransport(fake)),
    )
    monkeypatch.setattr(db_engine, "make_engine", lambda *a, **k: engine)
    result = CliRunner().invoke(annotate_app, ["batches", "poll", "--job", str(job_id)])
    assert "recovery:waiting" in result.output, result.output
    assert fake.calls == [] and job_row(engine, job_id).status == "prepared"
    # The runner (current policy allows it) sends it.
    assert run_seat(engine, name, fake).recovered == (f"{job_id}:submitted",)
    assert len(fake.created) == 1


def week_docs(engine: Engine, seat: str, when: datetime | None = None) -> int:
    """The seat's weekly document count as the gate reads it (from the shared ledger)."""
    from mi.annotation.gate import api_seat_weekly_docs

    return api_seat_weekly_docs(engine, seat, when or datetime.now(UTC))


def test_batch_documents_count_against_the_weekly_cap_from_the_ledger(
    engine: Engine, api_root: Path
) -> None:
    """A batch request counts like a sync call: its reservation holds its document references
    from before submission, so its documents count while it is pending, once (not twice, not
    zero times) after its results are stored, and not at all when it expired unbilled."""
    now = datetime.now(UTC)
    guard = SpendGuard(engine, now=lambda: now)
    fake, seat = FakeOpenAI(), seat_name()
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard, seat=seat)
    assert week_docs(engine, seat, now) == 10
    fake.status = "completed"
    assert poll(engine, fake, guard, report.job_id).status == "ingested"
    assert week_docs(engine, seat, now) == 10  # moved from pending to stored, not lost

    expired, other = FakeOpenAI(), seat_name()
    job_id = submit(engine, "openai", expired, make_docs(engine, 10), guard, seat=other).job_id
    assert week_docs(engine, other, now) == 10
    expired.status = "expired"
    expired.outcomes = {line["custom_id"]: "expired" for line in expired.lines}
    expired.request_counts = {"total": 1, "completed": 0, "failed": 0}
    assert poll(engine, expired, guard, job_id).status == "expired"
    assert week_docs(engine, other, now) == 0  # released: never billed, never counted


def test_runner_packs_requests_by_the_seats_batch_size(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _account, name, _ids = runner_seat(engine, data_root, monkeypatch, 13, batch_size=6)
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.status == "submitted"
    # 13 documents at batch_size 6: 6 + 6, and the tail of 1 waits for a later run.
    assert [len(ids_in(line["body"])) for line in fake.lines] == [6, 6]


def test_weekly_doc_cap_counts_pending_batch_documents_before_and_after_ingest(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _account, name, _ids = runner_seat(
        engine, data_root, monkeypatch, 15, weekly_cap=10, batch_size=5
    )
    fake = FakeOpenAI()
    first = run_seat(engine, name, fake)
    assert first.status == "submitted" and [len(ids_in(x["body"])) for x in fake.lines] == [5, 5]
    assert week_docs(engine, name) == 10

    second = run_seat(engine, name, FakeOpenAI())  # 5 more missing, but 10 are in flight
    assert (second.status, second.reason) == ("blocked", "weekly_cap_exhausted")

    fake.status = "completed"
    job_id = only_job(engine, name)
    assert poll(engine, fake, guard_for(engine), job_id).status == "ingested"
    assert week_docs(engine, name) == 10  # moved from pending to stored, not lost
    third = run_seat(engine, name, FakeOpenAI())
    assert (third.status, third.reason) == ("blocked", "weekly_cap_exhausted")


def test_ingest_waits_for_the_seat_lock_held_by_a_counting_submitter(
    engine: Engine, api_root: Path
) -> None:
    import threading

    fake = FakeOpenAI()
    seat = seat_name()
    docs = make_docs(engine, 10)
    guard = SpendGuard(engine)
    report = submit(engine, "openai", fake, docs, guard, seat=seat)
    fake.status = "completed"
    done: list[Any] = []
    with batch_api.seat_lock(engine, seat):
        before = week_docs(engine, seat)
        worker = threading.Thread(
            target=lambda: done.append(poll(engine, fake, guard, report.job_id))
        )
        worker.start()
        worker.join(timeout=3)
        assert worker.is_alive() and done == []  # ingest blocked while the count is held
        assert week_docs(engine, seat) == before == 10
        assert requests_of(engine, report.job_id)[0].status == "pending"
    worker.join(timeout=60)
    assert done and done[0].status == "ingested"
    assert week_docs(engine, seat) == 10


def test_price_and_prompt_edits_between_submit_and_poll_neither_reprice_nor_relabel(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    import mi.annotation.prompts as prompts
    import mi.extraction.contracts as contracts

    fake = FakeOpenAI()
    docs = make_docs(engine, 10)
    report = submit(engine, "openai", fake, docs, guard_for(engine))
    submitted = prompts.CURRENT_ANNOTATION_CONTRACT  # the runner's contract (Q11a prompt v2)
    submitted_sha = submitted.template_sha
    submitted_prices = load_price_table().version

    # A deploy after submission: terra dropped from the price table, the prompt edited and the
    # item schema tightened so the old reply would no longer validate.
    (api_root / "etc" / "llm_pricing.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "effective_date": "2026-12-01",
                "currency": "USD",
                "unit": "per_1m_tokens",
                "batch_multiplier": {"openai": 0.5},
                "providers": {
                    "openai": {
                        "gpt-6.2-sol": {"input": 9, "cache_read": 9, "cache_write": 9, "output": 99}
                    }
                },
            }
        )
    )
    new_prompt = submitted.prompt + "\nAlso report the weather.\n"
    stricter = dict(submitted.json_schema)
    stricter["required"] = [*stricter.get("required", []), "weather"]
    stricter["properties"] = {**stricter.get("properties", {}), "weather": {"type": "string"}}
    monkeypatch.setattr(
        prompts,
        "CURRENT_ANNOTATION_CONTRACT",
        replace(submitted, prompt=new_prompt, json_schema=stricter),
    )
    monkeypatch.setattr(contracts, "ANNOTATION_SCHEMA", stricter)  # the v1 default as well
    assert load_price_table().version != submitted_prices

    # The reply crossed Terra's 272K long-context threshold: the snapshot's long-context tier
    # applies ((280000 * 2.00 + 1000 * 7.50) / 1e6 * 0.5), not the base rates ($0.142500).
    fake.usage = {"input_tokens": 280_000, "output_tokens": 1_000}
    fake.status = "completed"
    done = poll(engine, fake, SpendGuard(engine), report.job_id)
    assert done.status == "ingested" and done.succeeded == 1
    assert done.usd == LONG_CONTEXT_USD  # settled at the submit-time rate card
    (settle,) = [r for r in ledger(engine, report.job_id) if r.entry == "settle"]
    assert settle.usd == LONG_CONTEXT_USD and settle.price_version == submitted_prices
    (record,) = call_log_records_for(report.job_id)
    assert record["price_version"] == submitted_prices and record["status"] == "OK"

    storage = batch_api.default_storage_seat(
        job_row(engine, report.job_id).seat or "", "openai", "gpt-6.1-terra", "high"
    )
    with Session(engine) as session:
        stored = list(
            session.scalars(
                select(Annotation).where(
                    Annotation.document_id.in_([d.id for d in docs]), Annotation.ok.is_(True)
                )
            )
        )
        assert len(stored) == 10 and {a.template_sha for a in stored} == {submitted_sha}
        doc = session.get(Document, docs[0].id)
        assert doc is not None
        # Not a cell of the edited prompt: the runner will annotate it again under the new one.
        assert (
            get_successful_annotation(
                session,
                doc=doc,
                seat_config=storage,
                prompt=new_prompt,
                schema_version=submitted.schema_version,
            )
            is None
        )
        assert get_successful_annotation(
            session,
            doc=doc,
            seat_config=storage,
            template_sha=submitted_sha,
            schema_version=submitted.schema_version,
        )


def test_crash_between_call_log_body_and_row_publishes_the_body_exactly_once(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenAI()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, docs, guard)
    fake.status = "completed"
    real = rawlog._insert_row

    def crash(*args: Any, **kwargs: Any) -> None:
        raise Crash("killed after the body append, before the row insert")

    monkeypatch.setattr(rawlog, "_insert_row", crash)
    with pytest.raises(Crash, match="killed after the body append"):
        poll(engine, fake, guard, report.job_id)
    recorded = call_log_records_for(report.job_id)
    assert len(recorded) == 1 and recorded[0]["status"] == "OK"
    tomorrow = datetime.now(UTC) + timedelta(days=1)
    monkeypatch.setattr(batch_api, "_now", lambda: tomorrow)
    monkeypatch.setattr(rawlog, "_insert_row", real)
    fake.deleted = True
    recovered = poll(engine, fake, guard, report.job_id)
    assert (recovered.status, recovered.succeeded, recovered.errored) == ("ingested", 1, 0)
    poll(engine, fake, guard, report.job_id)

    (req,) = requests_of(engine, report.job_id)
    bodies = call_log_records_for(report.job_id)
    assert bodies == recorded
    assert [b["call_id"] for b in bodies] == [str(req.call_id)]  # published exactly once
    with Session(engine) as session:
        assert session.scalar(select(func.count()).where(LLMCall.id == req.call_id)) == 1
        assert (
            session.scalar(
                select(func.count()).where(
                    Annotation.document_id.in_([d.id for d in docs]), Annotation.ok.is_(True)
                )
            )
            == 10
        )
    assert [r.entry for r in ledger(engine, report.job_id)].count("settle") == 1


def test_batch_size_below_the_packer_minimum_groups_consecutively(
    engine: Engine, api_root: Path
) -> None:
    api = batch_api.build_provider("openai", "gpt-6.1-terra", effort="high")
    docs = make_docs(engine, 12)
    plans = batch_api.build_requests(api, docs, min_size=5, max_size=5)
    assert [len(p.documents) for p in plans] == [5, 5]  # the tail of 2 is not sent undersized
    plans = batch_api.build_requests(api, docs, min_size=5, max_size=15)
    assert [len(p.documents) for p in plans] == [12]


# --- review r2 ------------------------------------------------------------------------------


def _no_key_anywhere(engine: Engine, job_id: uuid.UUID, docs: list[Document]) -> None:
    ids = [d.id for d in docs]
    with Session(engine) as session:
        blobs = [
            json.dumps(a.data, default=str) + str(a.summary_en) + str(a.error)
            for a in session.scalars(select(Annotation).where(Annotation.document_id.in_(ids)))
        ]
        blobs += [
            json.dumps(r.raw_json, default=str) + json.dumps(r.provenance, default=str)
            for r in session.scalars(
                select(ExtractionRun).where(ExtractionRun.document_ids.overlap(ids))
            )
        ]
        reqs = requests_of(engine, job_id)
        blobs += [str(r.error) for r in reqs]
        blobs += [
            f"{c.provider_request_id} {c.error} {c.validation_errors} {c.resolved_model}"
            for c in session.scalars(
                select(LLMCall).where(LLMCall.id.in_([r.call_id for r in reqs]))
            )
        ]
    blobs += [str(r.provider_request_id) for r in ledger(engine, job_id)]
    blobs += [json.dumps(r) for r in call_log_records_for(job_id)]
    assert blobs and not [b for b in blobs if OPENAI_KEY in b]


@pytest.mark.parametrize("where", ["summary", "enum"])
def test_provider_echoed_key_never_reaches_storage_ledger_or_log(
    engine: Engine, api_root: Path, where: str
) -> None:
    fake = FakeOpenAI()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, docs, guard)
    (req,) = requests_of(engine, report.job_id)

    def echo(ids: list[str]) -> str:
        payload = dict(PAYLOAD)
        if where == "summary":  # valid: the key would be stored as the summary
            payload["summary_en"] = f"The company published news {OPENAI_KEY}."
        else:  # invalid enum: the key would reach the validation error
            payload["event_type"] = OPENAI_KEY
        return json.dumps({"results": [{"doc_id": i, "result": payload} for i in ids]})

    fake.texts = {req.custom_id: echo}
    fake.resp_id = f"resp_{OPENAI_KEY}"
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    if where == "summary":
        assert done.succeeded == 1
        with Session(engine) as session:
            stored = list(
                session.scalars(
                    select(Annotation).where(
                        Annotation.document_id.in_([d.id for d in docs]), Annotation.ok.is_(True)
                    )
                )
            )
        assert len(stored) == 10 and all("[REDACTED]" in (a.summary_en or "") for a in stored)
    else:
        # Q11a schema v2: an invalid field of each document's result discards that document
        # (raw output kept, redacted) instead of rejecting the request as a whole.
        assert (done.succeeded, done.invalid) == (1, 0)
        with Session(engine) as session:
            stored = list(
                session.scalars(
                    select(Annotation).where(Annotation.document_id.in_([d.id for d in docs]))
                )
            )
        assert len(stored) == 10 and not any(a.ok for a in stored)
        assert all(a.data["raw_output"]["event_type"] == "[REDACTED]" for a in stored)
        assert all("event_type" in (a.error or "") for a in stored)
        (record,) = call_log_records_for(report.job_id)
        assert record["tolerated_validation_errors"] is True
        assert "[REDACTED]" in json.dumps(record["validation_errors"])
    _no_key_anywhere(engine, report.job_id, docs)


def test_success_without_usage_settles_at_the_reserved_estimate(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    fake.usage = None
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    rows = ledger(engine, report.job_id)
    (reserve,) = [r for r in rows if r.entry == "reserve"]
    (settle,) = [r for r in rows if r.entry == "settle"]
    assert done.succeeded == 1
    assert settle.usd == reserve.usd > 0 and done.usd == reserve.usd
    assert settle.output_tokens == reserve.output_tokens
    (record,) = call_log_records_for(report.job_id)
    assert record["usage_source"] == "reserved_estimate"


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_expired_result_files_close_the_job_at_estimates(
    engine: Engine, api_root: Path, provider: str
) -> None:
    fake = PROVIDERS[provider][1]()
    guard = guard_for(engine)
    report = submit(engine, provider, fake, make_docs(engine, 20), guard)
    fake.status = "completed" if provider == "openai" else "ended"
    fake.results_gone = True
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.errored == 2 and done.error == ""
    rows = ledger(engine, report.job_id)
    reserved = sum((r.usd for r in rows if r.entry == "reserve"), Decimal(0))
    assert open_reservations(rows) == [] and done.usd == reserved > 0
    assert [r.entry for r in rows].count("settle") == 2
    job = job_row(engine, report.job_id)
    assert job.status == "ingested" and "results expired" in (job.error or "")
    assert {
        (r.status, "results expired" in (r.error or "")) for r in requests_of(engine, job.id)
    } == {("errored", True)}
    # Closed for good: polling again neither errors nor charges.
    batch_api.poll_batches(engine, job_id=job.id, transport=httpx.MockTransport(fake), guard=guard)
    assert len(ledger(engine, report.job_id)) == len(rows)


def lost_reply_job(engine: Engine, provider: str) -> tuple[Any, uuid.UUID, str, list[Document]]:
    fake = PROVIDERS[provider][1]()
    fake.drop_create_reply = True
    seat = seat_name()
    docs = make_docs(engine, 20)
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, provider, fake, docs, guard_for(engine), seat=seat)
    return fake, only_job(engine, seat), seat, docs


def test_custom_ids_are_unique_to_the_job(engine: Engine, api_root: Path) -> None:
    fake = FakeOpenAI()
    report = submit(engine, "openai", fake, make_docs(engine, 20), guard_for(engine))
    assert report.job_id is not None
    assert [r.custom_id for r in requests_of(engine, report.job_id)] == [
        f"{report.job_id.hex}-0000",
        f"{report.job_id.hex}-0001",
    ]


def test_owner_adopts_an_anthropic_batch_found_in_the_console(
    engine: Engine, api_root: Path
) -> None:
    fake, job_id, _seat, _docs = lost_reply_job(engine, "anthropic")
    good = [dict(r) for r in fake.requests]

    # A batch that is not this job (other custom_ids), already ended: refused outright.
    fake.requests = [{**r, "custom_id": f"other-{i}"} for i, r in enumerate(good)]
    fake.status = "ended"
    with pytest.raises(ProviderError, match="custom_ids do not match"):
        batch_api.adopt_batch(engine, job_id, fake.id, transport=httpx.MockTransport(fake))
    assert job_row(engine, job_id).status == "prepared"

    # Running: adopted on its request count, verified against the results before ingest.
    fake.status = "in_progress"
    status = batch_api.adopt_batch(engine, job_id, fake.id, transport=httpx.MockTransport(fake))
    assert status.startswith("adopted (verified")
    assert job_row(engine, job_id).status == "submitted"
    fake.status = "ended"
    report = poll(engine, fake, guard_for(engine), job_id)
    assert "do not match" in report.error
    job = job_row(engine, job_id)
    assert job.status == "prepared" and job.provider_batch_id is None
    assert len(open_reservations(ledger(engine, job_id))) == 2  # nothing settled or ingested

    # The right batch: verified at once (ended) and ingested by the next poll.
    fake.requests = good
    assert batch_api.adopt_batch(engine, job_id, fake.id, transport=httpx.MockTransport(fake)) == (
        "adopted"
    )
    fake.deleted = True  # the verified results from adoption are locally replayable
    done = poll(engine, fake, guard_for(engine), job_id)
    assert done.status == "ingested" and done.succeeded == 2
    assert open_reservations(ledger(engine, job_id)) == []


def test_owner_adopts_an_openai_batch_verified_by_its_input_file(
    engine: Engine, api_root: Path
) -> None:
    fake, job_id, _seat, _docs = lost_reply_job(engine, "openai")
    status = batch_api.adopt_batch(engine, job_id, fake.id, transport=httpx.MockTransport(fake))
    assert status == "adopted" and ("GET", "/v1/files/file-in-1/content") in fake.calls
    assert job_row(engine, job_id).provider_batch_id == fake.id
    with pytest.raises(ValueError, match="already has"):
        batch_api.adopt_batch(engine, job_id, fake.id, transport=httpx.MockTransport(fake))


def test_cli_adopt_and_settle_at_estimate(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.engine as db_engine

    monkeypatch.setattr(db_engine, "make_engine", lambda *a, **k: engine)
    runner = CliRunner()

    fake, job_id, _seat, _docs = lost_reply_job(engine, "anthropic")
    real_provider = batch_api.provider_for_job
    monkeypatch.setattr(
        batch_api,
        "provider_for_job",
        lambda job, transport=None: real_provider(job, transport=httpx.MockTransport(fake)),
    )
    adopted = runner.invoke(annotate_app, ["batches", "adopt", str(job_id), fake.id])
    assert adopted.exit_code == 0 and "adopted" in adopted.output, adopted.output
    assert job_row(engine, job_id).status == "submitted"

    _fake2, other, seat2, docs2 = lost_reply_job(engine, "anthropic")
    both = runner.invoke(
        annotate_app,
        ["batches", "cancel", str(other), "--confirm-not-submitted", "--settle-at-estimate"],
    )
    assert both.exit_code == 2
    now = batch_api._now()
    early = runner.invoke(annotate_app, ["batches", "cancel", str(other), "--settle-at-estimate"])
    assert early.exit_code == 2 and "may still run" in early.output, early.output
    assert batch_api.pending_document_ids(engine, seat=seat2) == {d.id for d in docs2}
    monkeypatch.setattr(batch_api, "_now", lambda: now + timedelta(hours=25))
    settled = runner.invoke(annotate_app, ["batches", "cancel", str(other), "--settle-at-estimate"])
    assert settled.exit_code == 0 and "settled_at_estimate" in settled.output, settled.output
    rows = ledger(engine, other)
    reserved = sum((r.usd for r in rows if r.entry == "reserve"), Decimal(0))
    settled_usd = sum((r.usd for r in rows if r.entry == "settle"), Decimal(0))
    assert open_reservations(rows) == [] and settled_usd == reserved > 0
    assert job_row(engine, other).status == "failed"
    assert {r.status for r in requests_of(engine, other)} == {"errored"}
    assert batch_api.pending_document_ids(engine, seat=seat2) == set()
    assert docs2


def test_cli_submit_runs_a_batch_seat_below_five_documents_per_request(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.annotation.runner as runner_mod
    import mi.db.engine as db_engine

    _account, name, _ids = runner_seat(engine, data_root, monkeypatch, 7, batch_size=3)
    fake = FakeOpenAI()
    real_options = runner_mod.route_options
    monkeypatch.setattr(
        runner_mod,
        "route_options",
        lambda cfg: {**real_options(cfg), "transport": httpx.MockTransport(fake)},
    )
    monkeypatch.setattr(db_engine, "make_engine", lambda *a, **k: engine)
    result = CliRunner().invoke(annotate_app, ["batches", "submit", "--seat", name])
    assert result.exit_code == 0, result.output
    assert "submitted" in result.output
    # 7 documents at batch_size 3: 3 + 3; the tail of 1 waits.
    assert [len(ids_in(line["body"])) for line in fake.lines] == [3, 3]


# --- Gemini review r2 -----------------------------------------------------------------------


def test_auto_batch_seat_is_polled_and_ingested_by_the_next_panel_run(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tests.annotation.test_api_seats as seats_t
    from mi.annotation.runner import run_panel

    # Q11a: a paid seat on auto requires triage; every document has a positive decision.
    _account, name, ids = runner_seat(
        engine, data_root, monkeypatch, 10, mode="auto", triage="required"
    )
    seats_t.approve(engine, ids)
    fake = FakeOpenAI()

    def scheduled() -> Any:  # the nightly run: every auto seat, no explicit seat
        (report,) = run_panel(
            engine,
            gate=seats_t.gate(),
            route_options_hook=lambda cfg: {"transport": httpx.MockTransport(fake)},
        )
        return report

    first = scheduled()
    assert first.status == "submitted" and first.polled == ()
    job_id = only_job(engine, name)
    fake.status = "completed"
    second = scheduled()
    assert second.polled == (f"{job_id}:ingested",)
    assert job_row(engine, job_id).status == "ingested"
    with Session(engine) as session:
        ok = session.scalar(
            select(func.count()).where(Annotation.document_id.in_(ids), Annotation.ok.is_(True))
        )
    assert ok == 10
    assert len(fake.created) == 1  # polling never sent anything


def test_malformed_success_body_is_an_errored_request_charged_its_reservation(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    docs = make_docs(engine, 10)
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, docs, guard)
    (req,) = requests_of(engine, report.job_id)
    fake.bodies = {req.custom_id: {"output": [None]}}
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)  # must not raise
    assert done.status == "ingested" and done.errored == 1 and done.error == ""
    rows = ledger(engine, report.job_id)
    (reserve,) = [r for r in rows if r.entry == "reserve"]
    (settle,) = [r for r in rows if r.entry == "settle"]
    assert settle.usd == reserve.usd > 0
    (req,) = requests_of(engine, report.job_id)
    assert req.status == "errored" and "unexpected result body" in (req.error or "")
    with Session(engine) as session:
        assert all(len(list_failed_annotations(session, document_id=d.id)) == 1 for d in docs)


# --- Codex review r3 ------------------------------------------------------------------------


def _db_and_cli_free_of_key(
    engine: Engine, job_id: uuid.UUID, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.engine as db_engine

    job = job_row(engine, job_id)
    blob = json.dumps(
        [
            job.provider_batch_id,
            job.input_file_id,
            job.output_file_id,
            job.error_file_id,
            job.error,
            job.provider_status,
        ],
        default=str,
    )
    assert OPENAI_KEY not in blob
    monkeypatch.setattr(db_engine, "make_engine", lambda *a, **k: engine)
    listed = CliRunner().invoke(annotate_app, ["batches", "list", "--limit", "500"])
    assert listed.exit_code == 0 and OPENAI_KEY not in listed.output


def test_echoed_key_as_upload_file_id_is_never_stored_or_sent(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenAI()
    fake.upload_reply_id = OPENAI_KEY
    seat = seat_name()
    with pytest.raises(batch_api.MalformedProviderReply) as caught:
        submit(engine, "openai", fake, make_docs(engine, 10), guard_for(engine), seat=seat)
    assert OPENAI_KEY not in str(caught.value)
    job_id = only_job(engine, seat)
    assert ("POST", "/v1/batches") not in fake.calls  # never sent back as input_file_id
    job = job_row(engine, job_id)
    # fix-r3: the create was never sent, so the job is released, never held as possibly created.
    assert job.input_file_id is None and job.status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []
    _db_and_cli_free_of_key(engine, job_id, monkeypatch)


def test_echoed_key_as_batch_id_takes_the_ambiguous_path(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenAI()
    fake.create_reply_id = OPENAI_KEY
    seat = seat_name()
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, "openai", fake, make_docs(engine, 10), guard_for(engine), seat=seat)
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    assert job.provider_batch_id is None and job.provider_status["mi"]["submission_unknown"]
    assert len(open_reservations(ledger(engine, job_id))) == 1  # maybe created: held
    _db_and_cli_free_of_key(engine, job_id, monkeypatch)


def test_provider_ids_are_validated() -> None:
    assert batch_api.valid_id("batch_abc-1.2:3") and batch_api.valid_id("file-in-1")
    for bad in (OPENAI_KEY, ANTHROPIC_KEY, "", "a b", "x" * 201, "a/b", None, 7):
        assert not batch_api.valid_id(bad)
    with pytest.raises(batch_api.MalformedProviderReply) as caught:
        batch_api.checked_id(OPENAI_KEY, "batch id")
    assert OPENAI_KEY not in str(caught.value)


def test_anthropic_results_never_go_to_a_returned_url_on_another_origin(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeAnthropic()
    guard = guard_for(engine)
    report = submit(engine, "anthropic", fake, make_docs(engine, 10), guard)
    fake.results_url = "https://example.invalid/steal-the-key"
    fake.status = "ended"
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.succeeded == 1
    assert {host for host, _key in fake.hosts} == {"api.anthropic.com"}
    assert ("GET", f"/v1/messages/batches/{fake.id}/results") in fake.calls


@pytest.mark.parametrize(
    "error", [httpx.ReadError, httpx.ConnectError], ids=["ambiguous", "not-sent"]
)
def test_wrapped_transport_errors_do_not_chain_the_key(
    engine: Engine, api_root: Path, error: type[httpx.HTTPError]
) -> None:
    import traceback

    fake = FakeOpenAI()
    fake.create_errors = [error(f"connection to proxy failed; Authorization: Bearer {OPENAI_KEY}")]
    with pytest.raises(LLMError) as caught:
        submit(engine, "openai", fake, make_docs(engine, 10), guard_for(engine))
    formatted = "".join(traceback.format_exception(caught.value))
    assert OPENAI_KEY not in formatted
    assert "During handling of the above exception" not in formatted
    assert "direct cause" not in formatted


def _set_seat(name: str, account: str, **overrides: Any) -> None:
    import tests.annotation.test_api_seats as seats_t
    from mi.annotation.panel import write_panel_config

    write_panel_config(
        {
            "seats": {
                name: seats_t.api_seat(
                    account, model="gpt-6.1-terra", delivery="batch", **overrides
                )
            }
        }
    )


def test_recovery_reserves_under_the_current_lowered_usd_cap(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)
    _set_seat(name, account, weekly_usd_cap=0.000001)  # lowered far below the job's reservation
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:released",)  # not sent under the saved $10 cap
    assert fake.calls == [] and job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []


def test_a_job_reserving_exactly_the_cap_does_not_block_its_own_recovery(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)
    (reserve,) = [r for r in ledger(engine, job_id) if r.entry == "reserve"]
    _set_seat(name, account, weekly_usd_cap=float(reserve.usd))
    report = run_seat(engine, name, fake, real_clock=True)
    assert report.recovered == (f"{job_id}:submitted",)
    assert len(fake.created) == 1
    assert job_row(engine, job_id).provider_status["mi"]["seat_weekly_usd_cap"] == str(
        Decimal(str(float(reserve.usd)))
    )


def test_recovery_releases_a_job_whose_documents_left_the_seats_sources(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)
    _set_seat(name, account, sources=[f"some-other-source-{uuid.uuid4().hex[:6]}"])
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:released:documents_no_longer_eligible",)
    assert fake.calls == [] and job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []


@pytest.mark.parametrize("case", ["usage_without_counters", "null_body"])
def test_malformed_success_is_charged_its_reservation(
    engine: Engine, api_root: Path, case: str
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    (req,) = requests_of(engine, report.job_id)
    if case == "usage_without_counters":
        fake.usage = {"total_tokens": 321}
    else:
        fake.bodies = {req.custom_id: None}
    fake.status = "completed"
    poll(engine, fake, guard, report.job_id)
    rows = ledger(engine, report.job_id)
    (reserve,) = [r for r in rows if r.entry == "reserve"]
    closes = [r for r in rows if r.entry in ("settle", "release")]
    assert [(c.entry, c.usd) for c in closes] == [("settle", reserve.usd)]


def test_lost_openai_request_lines_are_restored_from_the_input_file(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    path = api_root / job_row(engine, report.job_id).request_lines_path
    original = path.read_bytes()
    path.unlink()
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.succeeded == 1
    assert path.read_bytes() == original
    assert ("GET", "/v1/files/file-in-1/content") in fake.calls


def test_corrupt_anthropic_request_lines_close_the_job_from_provider_usage(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeAnthropic()
    guard = guard_for(engine)
    docs = make_docs(engine, 20)
    report = submit(engine, "anthropic", fake, docs, guard)
    path = api_root / job_row(engine, report.job_id).request_lines_path
    path.write_text(path.read_text() + "tampered\n")
    fake.status = "ended"
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.errored == 2 and done.error == ""
    assert done.usd == 2 * ANTHROPIC_REQUEST_USD  # from the provider's own usage
    job = job_row(engine, report.job_id)
    assert job.status == "ingested" and "request lines lost" in (job.error or "")
    assert open_reservations(ledger(engine, report.job_id)) == []
    with Session(engine) as session:
        assert (
            session.scalar(
                select(func.count()).where(Annotation.document_id.in_([d.id for d in docs]))
            )
            == 0
        )


def test_settle_at_estimate_uses_available_paid_results_when_request_lines_are_lost(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeAnthropic()
    guard = guard_for(engine)
    seat, docs = seat_name(), make_docs(engine, 10)
    report = submit(engine, "anthropic", fake, docs, guard, seat)
    transport = httpx.MockTransport(fake)
    fake.status = "ended"  # results retrievable and lines intact: poll it instead
    with pytest.raises(ValueError, match="retrievable"):
        batch_api.cancel_batch(
            engine, report.job_id, transport=transport, guard=guard, settle_at_estimate=True
        )
    (api_root / job_row(engine, report.job_id).request_lines_path).unlink()
    fake.results_gone = True
    status = batch_api.cancel_batch(
        engine, report.job_id, transport=transport, guard=guard, settle_at_estimate=True
    )
    assert status == "ingested"
    (close,) = [row for row in ledger(engine, report.job_id) if row.entry == "settle"]
    assert close.usd == ANTHROPIC_REQUEST_USD
    assert batch_api.pending_document_ids(engine, seat=seat) == {doc.id for doc in docs}
    assert open_reservations(ledger(engine, report.job_id)) == []


def test_unverified_adoption_whose_results_expired_keeps_everything_held(
    engine: Engine, api_root: Path
) -> None:
    fake, job_id, _seat, _docs = lost_reply_job(engine, "anthropic")
    fake.status = "in_progress"
    status = batch_api.adopt_batch(engine, job_id, fake.id, transport=httpx.MockTransport(fake))
    assert status.startswith("adopted (verified")
    job = job_row(engine, job_id)
    # Provider id, status and verification state were written together.
    assert job.provider_batch_id == fake.id and job.status == "submitted"
    assert job.provider_status["mi"]["adoption_unverified"] is True
    fake.status, fake.results_gone = "ended", True
    poll(engine, fake, guard_for(engine), job_id)
    job = job_row(engine, job_id)
    assert job.status == "prepared" and job.provider_batch_id is None
    assert len(open_reservations(ledger(engine, job_id))) == 2  # neither released nor charged


def test_batch_documents_count_in_the_week_the_provider_completed_them(
    engine: Engine, api_root: Path
) -> None:
    """A job reserved and completed by the provider last week (Sunday) and ingested now
    (Monday) counts in last week only: the settlement is attributed to the provider's completion
    time inside the verified batch window. Stored annotations do not count again this week."""
    now = datetime.now(UTC)
    last_week = now - timedelta(days=7)
    fake, seat = FakeOpenAI(), seat_name()
    report = submit(
        engine,
        "openai",
        fake,
        make_docs(engine, 10),
        SpendGuard(engine, now=lambda: last_week),
        seat=seat,
    )
    fake.created_at = int((last_week - timedelta(minutes=5)).timestamp())
    fake.completed_at = int(last_week.timestamp())
    fake.status = "completed"
    with Session(engine) as session, session.begin():
        job = session.get(LLMBatchJob, report.job_id)
        assert job is not None
        job.submitted_at = last_week
    assert poll(engine, fake, SpendGuard(engine, now=lambda: now), report.job_id).status == (
        "ingested"
    )
    assert week_docs(engine, seat, last_week) == 10
    assert week_docs(engine, seat, now) == 0


# --- Gemini review r3 -----------------------------------------------------------------------


def test_error_text_is_redacted_before_it_is_truncated(engine: Engine, api_root: Path) -> None:
    """A key straddling the truncation point must not leave its prefix behind."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="x" * 490 + OPENAI_KEY + " tail")  # straddles 500

    api = batch_api.build_provider("openai", "gpt-6.1-terra", effort="high")
    api.options["transport"] = httpx.MockTransport(handler)
    adapter = batch_api.adapter_for(api)
    with adapter.client() as client:
        resp = client.get("https://api.openai.com/v1/batches/x")
    with pytest.raises(LLMError) as caught:
        adapter.check(resp, guard_for(engine))
    assert OPENAI_KEY[:10] not in str(caught.value)


def _seat_jobs(engine: Engine, seat: str) -> list[uuid.UUID]:
    with Session(engine) as session:
        return list(session.scalars(select(LLMBatchJob.id).where(LLMBatchJob.seat == seat)))


@pytest.mark.parametrize(
    ("change", "value"), [("max_output_tokens", 1234), ("structured_output", False)]
)
def test_recovery_releases_a_job_whose_account_or_options_changed(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch, change: str, value: Any
) -> None:
    # A first-party provider bills to its one account (mi.llm.billing): another account label
    # is refused at load, so only the seat's inference options can drift under a held job.
    account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)
    _set_seat(name, account, **{change: value})
    # Account and inference options are part of an API seat's storage identity (Codex r4), so
    # the storage-seat check releases the job first, before the account/options checks.
    expected = "seat_settings_changed"
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:released:{expected}",)
    assert job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []
    # The stale job was never sent; the runner selected the documents again under the new
    # settings, as a new job.
    assert len(fake.created) == 1
    (new_job,) = [j for j in _seat_jobs(engine, name) if j != job_id]
    assert fake.created[0]["metadata"] == {"mi_job_id": str(new_job)}


def test_openai_ambiguous_create_keeps_the_hold_after_seat_drift(
    engine: Engine, api_root: Path, no_grace: None
) -> None:
    fake, job_id, seat, docs = lost_reply_job(engine, "openai")
    fake.listed = []
    outcome = batch_api.resume_prepared_jobs(
        engine,
        job_id=job_id,
        transport=httpx.MockTransport(fake),
        guard=guard_for(engine),
        authorize=ALLOW,
        expected_account="some-other-account",
    )
    assert outcome == (f"{job_id}:unknown",)
    _held(engine, fake, job_id)
    assert batch_api.pending_document_ids(engine, seat=seat) == {doc.id for doc in docs}


def test_adopt_refuses_a_job_whose_reservations_were_released(
    engine: Engine, api_root: Path
) -> None:
    fake, job_id, _seat, _docs = lost_reply_job(engine, "anthropic")
    # A job closed as failed after its reservations were released (e.g. a definite error).
    batch_api._release_job(engine, job_id, guard_for(engine), "released", status="failed")
    with pytest.raises(ValueError, match=r"\$0"):
        batch_api.adopt_batch(engine, job_id, fake.id, transport=httpx.MockTransport(fake))
    assert job_row(engine, job_id).provider_batch_id is None


@pytest.mark.parametrize("code", [500, 502, 503, 529])
def test_any_5xx_on_create_is_ambiguous_and_holds_everything(
    engine: Engine, api_root: Path, code: int
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(code, json={"error": {"type": "overloaded_error", "message": "busy"}})

    seat = seat_name()
    docs = make_docs(engine, 10)
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        batch_api.submit_seat_batches(
            engine,
            seat=seat,
            provider="anthropic",
            model="claude-sonnet-5-5",
            effort="high",
            documents=docs,
            options={"transport": httpx.MockTransport(handler)},
            guard=guard_for(engine),
        )
    job_id = only_job(engine, seat)
    assert job_row(engine, job_id).status == "prepared"
    assert len(open_reservations(ledger(engine, job_id))) == 1
    assert batch_api.pending_document_ids(engine, seat=seat) == {d.id for d in docs}


def test_completed_openai_batch_without_an_output_file_charges_its_requests(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 20), guard)
    fake.status = "completed"
    real_batch = fake.batch
    fake.batch = lambda: {**real_batch(), "output_file_id": None, "error_file_id": None}  # type: ignore[method-assign]
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.errored == 2
    rows = ledger(engine, report.job_id)
    reserved = sum((r.usd for r in rows if r.entry == "reserve"), Decimal(0))
    assert [r.entry for r in rows].count("release") == 0
    assert open_reservations(rows) == [] and done.usd == reserved > 0
    assert all(
        r.status == "errored" and "result missing" in (r.error or "")
        for r in requests_of(engine, report.job_id)
    )


# --- Codex review r4 ------------------------------------------------------------------------


def _lost_openai_job(engine: Engine) -> tuple[FakeOpenAI, uuid.UUID]:
    fake, job_id, _seat, _docs = lost_reply_job(engine, "openai")
    return fake, job_id


def _held(engine: Engine, fake: FakeOpenAI, job_id: uuid.UUID) -> None:
    job = job_row(engine, job_id)
    assert job.status == "prepared" and job.provider_batch_id is None
    assert len(fake.created) == 1  # never resubmitted
    assert len(open_reservations(ledger(engine, job_id))) == 2  # never released


@pytest.mark.parametrize(
    "page",
    [
        {},  # no data / has_more at all
        {"data": {}, "has_more": False},
        {"data": [], "has_more": "no"},
        {"data": ["x"], "has_more": False},
        {"data": [], "has_more": True},  # claims more, gives nothing
        {"data": [{}], "has_more": False},  # an entry that is not a Batch object
        {"data": [{"id": "batch_x", "metadata": None}], "has_more": False},  # no created_at
        {"data": [{"id": "batch_x", "created_at": 1, "metadata": []}], "has_more": False},
        {"data": [{"id": OPENAI_KEY, "created_at": 1, "metadata": None}], "has_more": False},
    ],
    ids=[
        "empty-object",
        "data-not-list",
        "has_more-not-bool",
        "bad-entry",
        "empty-page-more",
        "empty-entry",
        "no-created_at",
        "metadata-not-object",
        "key-as-id",
    ],
)
def test_malformed_openai_list_never_concludes_absence(
    engine: Engine, api_root: Path, no_grace: None, page: dict[str, Any]
) -> None:
    fake, job_id = _lost_openai_job(engine)
    fake.list_payloads = [page]
    (outcome,) = batch_api.resume_prepared_jobs(
        engine,
        job_id=job_id,
        transport=httpx.MockTransport(fake),
        guard=guard_for(engine),
        authorize=ALLOW,
    )
    assert outcome.startswith(f"{job_id}:error:") and "unresolved" in outcome
    _held(engine, fake, job_id)


@pytest.mark.parametrize("cursor", [OPENAI_KEY, "has space", "same"], ids=["key", "bad", "stuck"])
def test_openai_list_cursor_is_validated_and_must_advance(
    engine: Engine, api_root: Path, no_grace: None, cursor: str
) -> None:
    fake, job_id = _lost_openai_job(engine)
    now = int(datetime.now(UTC).timestamp())
    page = {"data": unrelated_batches(3, now), "has_more": True, "last_id": cursor}
    if cursor == "same":
        page["last_id"] = "batch_same"
    fake.list_payloads = [page]
    (outcome,) = batch_api.resume_prepared_jobs(
        engine,
        job_id=job_id,
        transport=httpx.MockTransport(fake),
        guard=guard_for(engine),
        authorize=ALLOW,
    )
    assert "unresolved" in outcome
    # An invalid cursor is never sent back (the key never reaches a URL).
    assert all(
        OPENAI_KEY not in json.dumps(p) and "has space" not in json.dumps(p)
        for p in fake.list_params
    )
    if cursor == "same":
        assert len(fake.list_params) == 2  # sent once, then refused to loop
    else:
        assert len(fake.list_params) == 1
    _held(engine, fake, job_id)


@pytest.mark.parametrize(
    ("counts", "charged"),
    [
        ({"total": 2, "completed": 1, "failed": 0}, True),
        ({"total": 2, "completed": 0, "failed": 0}, False),
        (None, True),
    ],
    ids=["billed-count-not-covered", "provably-unbilled", "no-count"],
)
def test_missing_results_of_an_expired_batch_are_charged_unless_provably_unbilled(
    engine: Engine, api_root: Path, counts: dict[str, int] | None, charged: bool
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 20), guard)
    fake.status = "expired"
    fake.request_counts = counts
    real_batch = fake.batch
    fake.batch = lambda: {**real_batch(), "output_file_id": None, "error_file_id": None}  # type: ignore[method-assign]
    poll(engine, fake, guard, report.job_id)
    rows = ledger(engine, report.job_id)
    entries = sorted(r.entry for r in rows if r.entry != "reserve")
    assert entries == (["settle", "settle"] if charged else ["release", "release"])
    reserved = sum((r.usd for r in rows if r.entry == "reserve"), Decimal(0))
    settled = sum((r.usd for r in rows if r.entry == "settle"), Decimal(0))
    assert settled == (reserved if charged else 0)


def test_lost_lines_never_release_a_missing_result_of_a_completed_batch(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeAnthropic()
    guard = guard_for(engine)
    report = submit(engine, "anthropic", fake, make_docs(engine, 20), guard)
    path = api_root / job_row(engine, report.job_id).request_lines_path
    path.write_text("corrupt\n")
    first = fake.requests[0]["custom_id"]
    fake.requests = [r for r in fake.requests if r["custom_id"] != first]  # one result missing
    fake.status = "ended"
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested"
    rows = ledger(engine, report.job_id)
    assert [r.entry for r in rows].count("release") == 0
    assert open_reservations(rows) == []


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_deleted_provider_batch_is_closed_at_its_reservations(
    engine: Engine, api_root: Path, provider: str
) -> None:
    fake = PROVIDERS[provider][1]()
    guard = guard_for(engine)
    report = submit(engine, provider, fake, make_docs(engine, 20), guard)
    fake.deleted = True
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.errored == 2 and done.error == ""
    rows = ledger(engine, report.job_id)
    reserved = sum((r.usd for r in rows if r.entry == "reserve"), Decimal(0))
    assert open_reservations(rows) == [] and done.usd == reserved
    assert [r.entry for r in rows].count("release") == 0
    assert "provider batch deleted" in (job_row(engine, report.job_id).error or "")


def test_settle_at_estimate_accepts_a_submitted_job_whose_batch_is_gone(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    transport = httpx.MockTransport(fake)
    with pytest.raises(ValueError, match="still running"):
        batch_api.cancel_batch(
            engine, report.job_id, transport=transport, guard=guard, settle_at_estimate=True
        )
    fake.deleted = True
    status = batch_api.cancel_batch(
        engine, report.job_id, transport=transport, guard=guard, settle_at_estimate=True
    )
    assert status == "settled_at_estimate"
    assert open_reservations(ledger(engine, report.job_id)) == []


def test_cancel_refuses_an_unverified_adoption(engine: Engine, api_root: Path) -> None:
    fake, job_id, _seat, _docs = lost_reply_job(engine, "anthropic")
    fake.status = "in_progress"
    transport = httpx.MockTransport(fake)
    assert batch_api.adopt_batch(engine, job_id, fake.id, transport=transport).startswith(
        "adopted (verified"
    )
    with pytest.raises(ValueError, match="not verified") as caught:
        batch_api.cancel_batch(engine, job_id, transport=transport, guard=guard_for(engine))
    assert f"Wait for it to end, then run `mi annotate batches poll --job {job_id}`" in str(
        caught.value
    )
    assert ("POST", f"/v1/messages/batches/{fake.id}/cancel") not in fake.calls
    assert job_row(engine, job_id).status == "submitted"


# --- Gemini review r4 -----------------------------------------------------------------------


def test_non_json_create_reply_is_an_ambiguous_submission(engine: Engine, api_root: Path) -> None:
    fake = FakeOpenAI()
    fake.raw_replies[("POST", "/v1/batches")] = "<html>502 from a proxy</html>"
    seat = seat_name()
    docs = make_docs(engine, 10)
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, "openai", fake, docs, guard_for(engine), seat=seat)
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    assert job.status == "prepared" and job.provider_status["mi"]["submission_unknown"] is True
    assert len(open_reservations(ledger(engine, job_id))) == 1
    assert batch_api.pending_document_ids(engine, seat=seat) == {d.id for d in docs}


def test_non_json_list_and_results_never_crash_recovery_or_poll(
    engine: Engine, api_root: Path, no_grace: None
) -> None:
    fake, job_id = _lost_openai_job(engine)
    fake.raw_replies[("GET", "/v1/batches")] = "not json"
    (outcome,) = batch_api.resume_prepared_jobs(
        engine,
        job_id=job_id,
        transport=httpx.MockTransport(fake),
        guard=guard_for(engine),
        authorize=ALLOW,
    )
    assert outcome.startswith(f"{job_id}:error:")
    _held(engine, fake, job_id)

    other = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", other, make_docs(engine, 10), guard)
    other.status = "completed"
    other.raw_replies[("GET", "/v1/files/file-out-1/content")] = "{not json\n"
    polled = poll(engine, other, guard, report.job_id)  # must not raise
    assert polled.error and job_row(engine, report.job_id).status == "ended"
    del other.raw_replies[("GET", "/v1/files/file-out-1/content")]
    assert poll(engine, other, guard, report.job_id).status == "ingested"


def _raise_with_key(path: str) -> Callable[[httpx.Request], None]:
    def before(request: httpx.Request) -> None:
        if request.url.path == path:
            raise httpx.ReadError(f"proxy reset; header was Authorization: Bearer {OPENAI_KEY}")

    return before


def test_cancel_and_adopt_transport_errors_are_sanitized(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, no_grace: None
) -> None:
    import traceback

    import mi.db.engine as db_engine

    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    fake.before = _raise_with_key(f"/v1/batches/{fake.id}/cancel")
    with pytest.raises(ProviderError) as caught:
        batch_api.cancel_batch(
            engine, report.job_id, transport=httpx.MockTransport(fake), guard=guard
        )
    assert OPENAI_KEY not in "".join(traceback.format_exception(caught.value))

    real_provider = batch_api.provider_for_job
    monkeypatch.setattr(
        batch_api,
        "provider_for_job",
        lambda job, transport=None: real_provider(job, transport=httpx.MockTransport(fake)),
    )
    monkeypatch.setattr(db_engine, "make_engine", lambda *a, **k: engine)
    result = CliRunner().invoke(annotate_app, ["batches", "cancel", str(report.job_id)])
    assert result.exit_code == 2 and OPENAI_KEY not in result.output

    lost, job_id = _lost_openai_job(engine)
    lost.before = _raise_with_key(f"/v1/batches/{lost.id}")
    with pytest.raises(ProviderError) as caught:
        batch_api.adopt_batch(engine, job_id, lost.id, transport=httpx.MockTransport(lost))
    assert OPENAI_KEY not in "".join(traceback.format_exception(caught.value))
    assert job_row(engine, job_id).provider_batch_id is None


def test_recovery_counts_against_the_runs_limit(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _account, name, _ids = runner_seat(engine, data_root, monkeypatch, 15, batch_size=5)
    fake = FakeOpenAI()
    real = batch_api._submit_job

    def crash(*args: Any, **kwargs: Any) -> None:
        raise Crash("killed between reserve and submit")

    monkeypatch.setattr(batch_api, "_submit_job", crash)
    with pytest.raises(Crash):
        run_seat(engine, name, fake, limit=10)
    monkeypatch.setattr(batch_api, "_submit_job", real)
    job_id = only_job(engine, name)

    report = run_seat(engine, name, fake, limit=10)
    assert report.recovered == (f"{job_id}:submitted",)
    assert len(fake.created) == 1  # the recovered 10 used the whole --limit: nothing new


def test_resume_releases_a_job_whose_reservations_are_not_all_open(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenAI()
    seat = seat_name()
    guard = guard_for(engine)
    real = batch_api._submit_job

    def crash(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt("crash between reserve and submit")

    monkeypatch.setattr(batch_api, "_submit_job", crash)
    with pytest.raises(KeyboardInterrupt):
        submit(engine, "openai", fake, make_docs(engine, 20), guard, seat=seat)
    monkeypatch.setattr(batch_api, "_submit_job", real)
    job_id = only_job(engine, seat)
    first = open_reservations(ledger(engine, job_id))[0]
    guard.release(first.id, "an interrupted re-reservation released it")
    (outcome,) = batch_api.resume_prepared_jobs(
        engine, seat=seat, transport=httpx.MockTransport(fake), guard=guard, authorize=ALLOW
    )
    assert outcome == f"{job_id}:released"
    assert fake.calls == [] and open_reservations(ledger(engine, job_id)) == []


@pytest.mark.parametrize("path", ["deleted", "results_gone", "lines_lost"])
def test_terminal_close_paths_write_call_records(engine: Engine, api_root: Path, path: str) -> None:
    fake = FakeAnthropic()
    guard = guard_for(engine)
    report = submit(engine, "anthropic", fake, make_docs(engine, 20), guard)
    fake.status = "ended"
    if path == "deleted":
        fake.deleted = True
    elif path == "results_gone":
        fake.results_gone = True
    else:
        (api_root / job_row(engine, report.job_id).request_lines_path).write_text("corrupt\n")
        fake.requests = fake.requests[1:]  # one result missing: charged at its reservation
    poll(engine, fake, guard, report.job_id)
    reqs = requests_of(engine, report.job_id)
    with Session(engine) as session:
        calls = {
            c.id: c
            for c in session.scalars(
                select(LLMCall).where(LLMCall.id.in_([r.call_id for r in reqs]))
            )
        }
    assert set(calls) == {r.call_id for r in reqs}
    assert all(c.delivery == "batch" and c.provider_batch_id == fake.id for c in calls.values())
    assert any(c.status == "ERROR" for c in calls.values())
    assert len(call_log_records_for(report.job_id)) == 2


# --- Codex review r5 ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "row",
    [
        {"response": None, "error": None},
        {"response": "nope", "error": None},
        {"response": {"status_code": 500, "body": None}, "error": None},
        {"response": None, "error": "boom"},
    ],
    ids=["both-null", "response-not-object", "http-error-without-error-object", "error-not-object"],
)
def test_malformed_openai_result_row_is_charged_not_released(
    engine: Engine, api_root: Path, row: dict[str, Any]
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    (req,) = requests_of(engine, report.job_id)
    fake.row_overrides = {req.custom_id: {"id": "batch_req_x", "custom_id": req.custom_id, **row}}
    fake.status = "completed"
    poll(engine, fake, guard, report.job_id)
    rows = ledger(engine, report.job_id)
    (reserve,) = [r for r in rows if r.entry == "reserve"]
    assert [(r.entry, r.usd) for r in rows if r.entry != "reserve"] == [("settle", reserve.usd)]
    (req,) = requests_of(engine, report.job_id)
    assert req.status == "errored"


@pytest.mark.parametrize("result", [{"type": "errored"}, {"type": "mystery"}, "garbage"])
def test_malformed_anthropic_result_row_is_charged_not_released(
    engine: Engine, api_root: Path, result: Any
) -> None:
    fake = FakeAnthropic()
    guard = guard_for(engine)
    report = submit(engine, "anthropic", fake, make_docs(engine, 10), guard)
    real = fake.__call__

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/results"):
            line = {"custom_id": fake.requests[0]["custom_id"], "result": result}
            return httpx.Response(200, text=json.dumps(line) + "\n")
        return real(request)

    fake.status = "ended"
    (report_,) = [
        r
        for r in batch_api.poll_batches(
            engine, job_id=report.job_id, transport=httpx.MockTransport(handler), guard=guard
        )
        if not r.status.startswith("recovery")
    ]
    rows = ledger(engine, report.job_id)
    (reserve,) = [r for r in rows if r.entry == "reserve"]
    assert [(r.entry, r.usd) for r in rows if r.entry != "reserve"] == [("settle", reserve.usd)]
    assert report_.status == "ingested"


def test_error_rows_inconsistent_with_the_providers_counts_are_charged(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 20), guard)
    first, second = requests_of(engine, report.job_id)
    # Both rows claim "expired", but the provider says one request completed (was billed):
    # the rows cannot both be true, and MI cannot tell which one lies.
    fake.outcomes = {first.custom_id: "expired", second.custom_id: "expired"}
    fake.request_counts = {"total": 2, "completed": 1, "failed": 1}
    fake.status = "expired"
    poll(engine, fake, guard, report.job_id)
    rows = ledger(engine, report.job_id)
    assert [r.entry for r in rows].count("release") == 0
    assert open_reservations(rows) == []
    # Consistent counts keep releasing well-formed unbilled rows.
    fake2 = FakeOpenAI()
    report2 = submit(engine, "openai", fake2, make_docs(engine, 20), guard)
    a, b = requests_of(engine, report2.job_id)
    fake2.outcomes = {a.custom_id: "expired", b.custom_id: "expired"}
    fake2.request_counts = {"total": 2, "completed": 0, "failed": 2}
    fake2.status = "expired"
    poll(engine, fake2, guard, report2.job_id)
    assert [r.entry for r in ledger(engine, report2.job_id)].count("release") == 2


def _age_job(engine: Engine, job_id: uuid.UUID, days: int) -> None:
    with Session(engine) as session, session.begin():
        job = session.get(LLMBatchJob, job_id)
        assert job is not None
        job.submitted_at = datetime.now(UTC) - timedelta(days=days)


def test_late_ingest_latency_comes_from_provider_timestamps(engine: Engine, api_root: Path) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    _age_job(engine, report.job_id, 25)  # polled 25 days later: 2.16e9 ms by MI's clock
    fake.created_at = int(datetime.now(UTC).timestamp()) - 25 * 86400
    fake.completed_at = fake.created_at + 3600
    fake.status = "completed"
    assert poll(engine, fake, guard, report.job_id).status == "ingested"
    (req,) = requests_of(engine, report.job_id)
    with Session(engine) as session:
        call = session.get(LLMCall, req.call_id)
        assert call is not None and call.latency_ms == 3_600_000


def test_late_terminal_close_latency_is_capped(engine: Engine, api_root: Path) -> None:
    fake = FakeAnthropic()  # its batch objects carry no timestamps: MI's clock, capped
    guard = guard_for(engine)
    report = submit(engine, "anthropic", fake, make_docs(engine, 10), guard)
    _age_job(engine, report.job_id, 25)
    fake.status, fake.results_gone = "ended", True
    assert poll(engine, fake, guard, report.job_id).status == "ingested"
    (req,) = requests_of(engine, report.job_id)
    with Session(engine) as session:
        call = session.get(LLMCall, req.call_id)
        assert call is not None and call.latency_ms == batch_api.MAX_BATCH_LATENCY_MS


# --- Codex review r6 ------------------------------------------------------------------------


def test_a_plan_larger_than_the_usd_allowance_submits_what_fits(
    engine: Engine, api_root: Path
) -> None:
    docs = make_docs(engine, 30)
    api = batch_api.build_provider("openai", "gpt-6.1-terra", effort="high")
    plans = batch_api.build_requests(api, docs)
    price = load_price_table().price("openai", "gpt-6.1-terra")
    first, second = (price.upper_bound_cost(p.estimate, delivery="batch") for p in plans)
    fake = FakeOpenAI()
    seat = seat_name()
    guard = guard_for(engine, openai=str(first + second / 2))  # room for one request only
    report = submit(engine, "openai", fake, docs, guard, seat=seat)
    assert report.status == "submitted" and report.requests == 1 and report.documents == 15
    assert "1 request(s) wait for USD allowance" in report.reason
    assert len(fake.lines) == 1 and report.reserved_usd == first
    # The documents that did not fit stay eligible for a later run.
    assert len(batch_api.pending_document_ids(engine, seat=seat)) == 15


def test_the_seat_weekly_usd_cap_also_bounds_the_plan(engine: Engine, api_root: Path) -> None:
    docs = make_docs(engine, 45)
    api = batch_api.build_provider("openai", "gpt-6.1-terra", effort="high")
    plans = batch_api.build_requests(api, docs)
    price = load_price_table().price("openai", "gpt-6.1-terra")
    costs = [price.upper_bound_cost(p.estimate, delivery="batch") for p in plans]
    fake = FakeOpenAI()
    report = submit(
        engine, "openai", fake, docs, guard_for(engine), seat_weekly_usd_cap=costs[0] + costs[1]
    )
    assert report.requests == 2 and len(fake.lines) == 2


@pytest.mark.parametrize("counts", [{"total": 2, "completed": 1, "failed": 1}, None])
def test_a_missing_error_file_keeps_the_output_rows(
    engine: Engine, api_root: Path, counts: dict[str, int] | None
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 20), guard)
    ok_req, err_req = requests_of(engine, report.job_id)
    fake.outcomes = {err_req.custom_id: "error"}
    fake.request_counts = counts
    fake.status_overrides = {"/v1/files/file-err-1/content": 404}
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.succeeded == 1  # the output rows were ingested
    ok_req, err_req = requests_of(engine, report.job_id)
    assert ok_req.status == "ingested"
    closes = {r.reservation_id: r.entry for r in ledger(engine, report.job_id) if r.reservation_id}
    # The request the missing error file held: unbilled when the counts prove it, else charged.
    assert closes[err_req.reservation_id] == ("release" if counts else "settle")


def test_a_batch_inaccessible_after_revoked_credentials_closes_after_its_window(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.engine as db_engine

    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 20), guard)
    fake.status_overrides = {f"/v1/batches/{fake.id}": 401}  # the key was revoked
    transport = httpx.MockTransport(fake)
    assert poll(engine, fake, guard, report.job_id).error  # poll cannot reach it
    assert len(open_reservations(ledger(engine, report.job_id))) == 2
    with pytest.raises(LLMError):  # the ordinary close needs the provider too
        batch_api.cancel_batch(
            engine, report.job_id, transport=transport, guard=guard, settle_at_estimate=True
        )
    with pytest.raises(ValueError, match="may still run"):
        batch_api.cancel_batch(
            engine,
            report.job_id,
            transport=transport,
            guard=guard,
            settle_at_estimate=True,
            inaccessible=True,
        )
    _age_job(engine, report.job_id, 32)  # past 24 h + 30 days
    real_provider = batch_api.provider_for_job
    monkeypatch.setattr(
        batch_api,
        "provider_for_job",
        lambda job, transport=None: real_provider(job, transport=httpx.MockTransport(fake)),
    )
    monkeypatch.setattr(db_engine, "make_engine", lambda *a, **k: engine)
    result = CliRunner().invoke(
        annotate_app,
        ["batches", "cancel", str(report.job_id), "--settle-at-estimate", "--inaccessible"],
    )
    assert result.exit_code == 0 and "settled_at_estimate" in result.output, result.output
    rows = ledger(engine, report.job_id)
    reserved = sum((r.usd for r in rows if r.entry == "reserve"), Decimal(0))
    settled = sum((r.usd for r in rows if r.entry == "settle"), Decimal(0))
    assert open_reservations(rows) == [] and settled == reserved
    job = job_row(engine, report.job_id)
    assert job.status == "failed" and "inaccessible" in (job.error or "")
    reqs = requests_of(engine, report.job_id)
    with Session(engine) as session:
        calls = list(
            session.scalars(select(LLMCall).where(LLMCall.id.in_([r.call_id for r in reqs])))
        )
    assert len(calls) == 2 and {c.status for c in calls} == {"ERROR"}


# --- Codex review r7 ------------------------------------------------------------------------

OTHER_PROJECT_KEY = "sk-proj-otherPROJECTkey0123456789abcdef"


def _write_openai_key(root: Path, key: str) -> None:
    path = root / "secrets" / "openai-api-key"
    path.write_text(key + "\n")
    path.chmod(0o600)


def test_a_listing_made_with_another_key_never_proves_absence(
    engine: Engine, api_root: Path, no_grace: None
) -> None:
    fake, job_id = _lost_openai_job(engine)
    fake.listed = []  # the other project's (empty) batch list
    _write_openai_key(api_root, OTHER_PROJECT_KEY)
    transport = httpx.MockTransport(fake)
    (outcome,) = batch_api.resume_prepared_jobs(
        engine, job_id=job_id, transport=transport, guard=guard_for(engine), authorize=ALLOW
    )
    assert outcome == f"{job_id}:unknown:credentials_changed"
    with pytest.raises(batch_api.BatchSubmissionUnknown, match="other credentials"):
        batch_api.cancel_batch(engine, job_id, transport=transport, guard=guard_for(engine))
    _held(engine, fake, job_id)
    # The original key permits reconciliation when the accepted batch appears.
    _write_openai_key(api_root, OPENAI_KEY)
    (outcome,) = batch_api.resume_prepared_jobs(
        engine, job_id=job_id, transport=transport, guard=guard_for(engine), authorize=ALLOW
    )
    assert outcome == f"{job_id}:unknown"
    _held(engine, fake, job_id)


def test_line_separator_in_a_document_survives_the_saved_request_lines(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    docs = make_docs(engine, 10)
    with Session(engine) as session, session.begin():
        doc = session.get(Document, docs[0].id)
        assert doc is not None
        doc.clean_text = "Company update  with a line separator."
    docs = docs_by_id(make_docs_reload(engine, docs), [d.id for d in docs])
    report = submit(engine, "openai", fake, docs, guard)
    assert " " in (api_root / job_row(engine, report.job_id).request_lines_path).read_text()
    fake.status = "completed"
    assert poll(engine, fake, guard, report.job_id).succeeded == 1


def make_docs_reload(engine: Engine, docs: list[Document]) -> list[Document]:
    with Session(engine, expire_on_commit=False) as session:
        rows = list(session.scalars(select(Document).where(Document.id.in_([d.id for d in docs]))))
        session.expunge_all()
        return rows


def test_line_separator_in_a_provider_result_file_is_parsed(engine: Engine, api_root: Path) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    (line,) = fake.lines
    ids = ids_in(line["body"])
    payload = {**PAYLOAD, "summary_en": "The company published news."}
    text = json.dumps(
        {"results": [{"doc_id": i, "result": payload} for i in ids]}, ensure_ascii=False
    )
    row = {
        "id": "batch_req_1",
        "custom_id": line["custom_id"],
        "response": {"status_code": 200, "body": openai_reply(ids, text)},
        "error": None,
    }
    fake.raw_replies[("GET", "/v1/files/file-out-1/content")] = (
        json.dumps(row, ensure_ascii=False) + "\n"
    )
    assert " " in fake.raw_replies[("GET", "/v1/files/file-out-1/content")]
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and (done.succeeded, done.invalid) in ((1, 0), (0, 1))
    assert done.error == ""


def test_invalid_utf8_request_lines_take_the_corrupt_file_path(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeAnthropic()
    guard = guard_for(engine)
    report = submit(engine, "anthropic", fake, make_docs(engine, 10), guard)
    path = api_root / job_row(engine, report.job_id).request_lines_path
    path.write_bytes(b"\xff\xfe not utf-8\n")
    fake.status = "ended"
    done = poll(engine, fake, guard, report.job_id)  # must not raise
    assert done.status == "ingested" and done.usd == ANTHROPIC_REQUEST_USD
    assert "request lines lost" in (job_row(engine, report.job_id).error or "")

    other = FakeAnthropic()
    report2 = submit(engine, "anthropic", other, make_docs(engine, 10), guard)
    (api_root / job_row(engine, report2.job_id).request_lines_path).write_bytes(b"\xc3\x28\n")
    other.status = "ended"
    status = batch_api.cancel_batch(
        engine,
        report2.job_id,
        transport=httpx.MockTransport(other),
        guard=guard,
        settle_at_estimate=True,
    )
    # #258: the provider still serves the paid result, so it is settled from its usage even
    # though the request lines are corrupt (never at the estimate).
    assert status == "ingested"
    (settle,) = [row for row in ledger(engine, report2.job_id) if row.entry == "settle"]
    assert settle.usd == ANTHROPIC_REQUEST_USD


def test_document_metadata_drift_stores_a_failed_attempt_not_a_cell(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    docs = make_docs(engine, 10)
    report = submit(engine, "openai", fake, docs, guard)
    with Session(engine) as session, session.begin():  # same text and version, new metadata
        doc = session.get(Document, docs[0].id)
        assert doc is not None
        doc.title = "A corrected title"
    fake.status = "completed"
    poll(engine, fake, guard, report.job_id)
    with Session(engine) as session:
        ok = set(
            session.scalars(
                select(Annotation.document_id).where(
                    Annotation.document_id.in_([d.id for d in docs]), Annotation.ok.is_(True)
                )
            )
        )
        failed = list_failed_annotations(session, document_id=docs[0].id)
    assert docs[0].id not in ok and len(ok) == 9
    assert len(failed) == 1 and "input changed" in (failed[0].error or "")


def test_call_log_reader_skips_a_damaged_frame(api_root: Path) -> None:
    import zstandard

    from mi.llm.sandbox import append_private

    when = datetime.now(UTC)
    first = {"schema": rawlog.SCHEMA, "call_id": str(uuid.uuid4())}
    second = {"schema": rawlog.SCHEMA, "call_id": str(uuid.uuid4())}
    frame = lambda r: zstandard.ZstdCompressor().compress((json.dumps(r) + "\n").encode())  # noqa: E731
    with append_private(api_root, rawlog.log_relpath(when)) as fh:
        fh.write(frame(first)[:-6])  # an append cut short (e.g. disk full)
        fh.write(frame(second))
    assert [r["call_id"] for r in rawlog.read(rawlog.log_path(when))] == [second["call_id"]]
    assert [r["call_id"] for r in rawlog.read_day(when)] == [second["call_id"]]


@pytest.mark.parametrize("path", ["ingest", "close"])
def test_success_settlement_waits_for_archive_but_estimates_can_close_without_it(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 20), guard)

    def full_disk(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    fake.status = "completed"
    if path == "close":
        fake.results_gone = True
    with monkeypatch.context() as patch:
        patch.setattr(rawlog, "append", full_disk)
        first = poll(engine, fake, guard, report.job_id)
    if path == "ingest":
        assert len(open_reservations(ledger(engine, report.job_id))) == 2
        assert first.status == "ended" and "archive publication failed" in first.error
        assert {r.status for r in requests_of(engine, report.job_id)} == {"pending"}
        done = poll(engine, fake, guard, report.job_id)
        assert done.succeeded == 2
        assert len(call_log_records_for(report.job_id)) == 2
    else:
        done = first
    assert done.status == "ingested" and done.error == ""
    assert (
        sorted(r.entry for r in ledger(engine, report.job_id)) == ["reserve"] * 2 + ["settle"] * 2
    )
    assert {r.status for r in requests_of(engine, report.job_id)} <= {"ingested", "errored"}


# --- Codex review r8 ------------------------------------------------------------------------


def test_a_key_rotated_mid_lookup_never_passes_for_the_submission_key(
    engine: Engine, api_root: Path, no_grace: None
) -> None:
    fake, job_id = _lost_openai_job(engine)  # created under OPENAI_KEY
    fake.listed = []
    _write_openai_key(api_root, OTHER_PROJECT_KEY)  # the lookup starts under another key...
    sent_with: list[str] = []

    def rotate_back(request: httpx.Request) -> None:
        sent_with.append(request.headers.get("authorization", ""))
        if request.url.path == "/v1/batches":  # ...and the file flips back mid-lookup
            _write_openai_key(api_root, OPENAI_KEY)

    fake.before = rotate_back
    (outcome,) = batch_api.resume_prepared_jobs(
        engine,
        job_id=job_id,
        transport=httpx.MockTransport(fake),
        guard=guard_for(engine),
        authorize=ALLOW,
    )
    assert outcome == f"{job_id}:unknown:credentials_changed"
    assert sent_with and all(OTHER_PROJECT_KEY in h for h in sent_with)  # pinned for the lookup
    _held(engine, fake, job_id)


def test_the_saved_identity_is_that_of_the_headers_that_sent_the_create(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    seen: list[str] = []

    def rotate_during_upload(request: httpx.Request) -> None:
        seen.append(request.headers.get("authorization", ""))
        if request.url.path == "/v1/files":
            _write_openai_key(api_root, OTHER_PROJECT_KEY)  # rotated between upload and create

    fake.before = rotate_during_upload
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard_for(engine))
    assert len(seen) == 2 and all(OPENAI_KEY in h for h in seen)  # upload and create: one key
    api = batch_api.build_provider("openai", "gpt-6.1-terra", effort="high")
    identity = batch_api.identity_from_headers(api.headers(OPENAI_KEY), api)
    assert job_row(engine, report.job_id).provider_status["mi"]["submission_identity"] == identity


def test_a_nul_in_a_provider_value_never_strands_the_job(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 20), guard)
    real_reply = openai_reply

    def reply_with_nul(ids: list[str], text: str | None = None, **kw: Any) -> dict[str, Any]:
        body = real_reply(ids, text, **kw)
        body["model"] = "gpt-6.1-terra\u0000x"
        body["id"] = "resp\u0000bad"
        return body

    monkeypatch.setitem(globals(), "openai_reply", reply_with_nul)
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.error == ""
    assert {r.status for r in requests_of(engine, report.job_id)} == {"ingested"}
    assert open_reservations(ledger(engine, report.job_id)) == []


def test_one_failing_paid_request_retries_and_the_rest_are_ingested(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.annotation.store as store

    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 20), guard)
    real = store.store_batch_annotations
    calls = {"n": 0}

    def fail_first(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("a value PostgreSQL rejects")
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "store_batch_annotations", fail_first)
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    assert (done.status, done.errored, done.succeeded) == ("ended", 0, 1)
    first, second = requests_of(engine, report.job_id)
    assert first.status == "pending" and "paid result ingest failed" in done.error
    assert second.status == "ingested"
    fake.deleted = True
    retry = poll(engine, fake, guard, report.job_id)
    assert (retry.status, retry.errored, retry.succeeded) == ("ingested", 0, 1)
    assert len(call_log_records_for(report.job_id)) == 2
    assert (
        sorted(r.entry for r in ledger(engine, report.job_id)) == ["reserve"] * 2 + ["settle"] * 2
    )


# --- Codex review r9 ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("timing", "on_next_period", "also_previous"),
    [
        ("request_completion", True, False),
        ("request_before_batch_end", False, False),
        ("batch_completion", True, True),
        ("missing_completion", True, True),
        ("batch_ended_before_boundary", False, False),
        ("results_gone", True, True),
    ],
)
def test_batch_settlement_uses_execution_month_and_week(
    engine: Engine,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    timing: str,
    on_next_period: bool,
    also_previous: bool,
) -> None:
    from tests.annotation.test_api_seats import api_env

    account, seat = "openai", seat_name()
    model = "gpt-6.1-terra"
    api_env(data_root, account=account, models=(model,))
    sunday = datetime(2026, 5, 31, 22, tzinfo=UTC)
    monday = datetime(2026, 6, 1, 2, tzinfo=UTC)
    late_poll = datetime(2026, 7, 6, 10, tzinfo=UTC)
    monkeypatch.setattr(batch_api, "_now", lambda: sunday)
    fake = FakeOpenAI()
    fake.created_at = int(sunday.timestamp())
    transport = httpx.MockTransport(fake)
    submit_report = batch_api.submit_seat_batches(
        engine,
        seat=seat,
        provider="openai",
        model=model,
        effort="high",
        documents=make_docs(engine, 5),
        options={"account": account, "transport": transport},
        guard=SpendGuard(engine, now=lambda: sunday),
    )
    assert submit_report.status == "submitted"
    (reserve,) = open_reservations(ledger(engine, submit_report.job_id))
    budgets = Budgets({account: reserve.usd})
    next_period = SpendGuard(engine, budgets=budgets, now=lambda: monday)
    previous_period = SpendGuard(engine, budgets=budgets, now=lambda: sunday)

    def account_spend(guard: SpendGuard) -> Any:
        return next(row for row in guard.summary().accounts if row.account == account)

    before = account_spend(next_period)
    assert (before.reserved_usd, before.settled_usd) == (reserve.usd, Decimal(0))
    assert next_period.seat_week_spent(seat) == reserve.usd

    def reserve_more(guard: SpendGuard, *, weekly: bool = False) -> None:
        guard.reserve(
            account=account,
            provider="openai",
            model=model,
            seat=seat,
            delivery="batch",
            estimate=TokenUsage(
                cache_write=reserve.cache_write_tokens, output=reserve.output_tokens
            ),
            seat_weekly_usd_cap=reserve.usd if weekly else None,
        )

    with pytest.raises(BudgetExceeded, match="would exceed the 2026-06 budget"):
        reserve_more(next_period)
    weekly_guard = SpendGuard(engine, now=lambda: monday)
    with pytest.raises(BudgetExceeded, match="weekly cap"):
        reserve_more(weekly_guard, weekly=True)

    fake.status = "completed"
    if timing != "missing_completion":
        completed = (
            sunday + timedelta(hours=1) if timing == "batch_ended_before_boundary" else monday
        )
        fake.completed_at = int(completed.timestamp())
    if timing in {"request_completion", "request_before_batch_end"}:
        (line,) = fake.lines
        body = openai_reply(ids_in(line["body"]))
        request_end = monday if on_next_period else sunday + timedelta(hours=1)
        fake.bodies[line["custom_id"]] = {**body, "completed_at": int(request_end.timestamp())}
    if timing == "results_gone":
        fake.results_gone = True
    late = SpendGuard(engine, budgets=budgets, now=lambda: late_poll)
    monkeypatch.setattr(batch_api, "_now", lambda: late_poll)
    done = poll(engine, fake, late, submit_report.job_id)
    assert done.status == "ingested" and done.usd > 0, done
    (settled,) = [r for r in ledger(engine, submit_report.job_id) if r.entry == "settle"]
    assert settled.usd == done.usd
    attribution = monday if on_next_period else sunday
    assert (settled.period_month, settled.period_week) == (
        period_month(attribution),
        period_week(attribution),
    )
    assert account_spend(late).spent_usd == late.seat_week_spent(seat) == 0
    after = account_spend(next_period)
    next_cost = done.usd if on_next_period else 0
    previous_cost = done.usd if also_previous or not on_next_period else 0
    assert (after.reserved_usd, after.settled_usd) == (0, next_cost)
    assert next_period.seat_week_spent(seat) == next_cost
    assert account_spend(previous_period).settled_usd == previous_cost
    assert previous_period.seat_week_spent(seat) == previous_cost
    if on_next_period:
        with pytest.raises(BudgetExceeded, match="would exceed the 2026-06 budget"):
            reserve_more(next_period)
        with pytest.raises(BudgetExceeded, match="weekly cap"):
            reserve_more(weekly_guard, weekly=True)


@pytest.mark.parametrize("cap", ["monthly", "weekly"])
def test_a_job_reserving_the_whole_budget_recovers_after_month_and_week_end(
    engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch, cap: str
) -> None:
    import yaml

    from mi.llm.sandbox import write_private

    account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)
    (reserve,) = [r for r in ledger(engine, job_id) if r.entry == "reserve"]
    if cap == "monthly":
        write_private(
            data_root,
            "etc/llm_budgets.yaml",
            yaml.safe_dump({"version": 1, "monthly_usd": {account: str(reserve.usd)}}),
        )
    else:
        _set_seat(name, account, weekly_usd_cap=float(reserve.usd))
    next_month = (datetime.now(UTC) + timedelta(days=35)).replace(hour=22)
    assert reserve.period_month < period_month(next_month)
    assert reserve.period_week < period_week(next_month)
    report = run_seat(engine, name, fake, now=next_month)
    assert report.recovered == (f"{job_id}:submitted",)
    assert len(fake.created) == 1
    rows = ledger(engine, job_id)
    (new_reserve,) = open_reservations(rows)
    assert new_reserve.period_month == period_month(next_month)
    assert new_reserve.period_week == period_week(next_month)
    assert new_reserve.usd == reserve.usd
    (released,) = [r for r in rows if r.entry == "release"]
    assert released.reservation_id == reserve.id
    assert (released.period_month, released.period_week) == (
        reserve.period_month,
        reserve.period_week,
    )


def test_a_nul_in_batch_level_provider_data_never_stops_polling(
    engine: Engine, api_root: Path
) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 10), guard)
    real_batch = fake.batch
    fake.batch = lambda: {  # type: ignore[method-assign]
        **real_batch(),
        "errors": {"object": "list", "data": [{"message": "bad\u0000value"}]},
        "metadata": {"mi_job_id": str(report.job_id), "note": "x\u0000y"},
    }
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    assert done.status == "ingested" and done.error == ""
    provider = job_row(engine, report.job_id).provider_status["provider"]
    assert provider["errors"]["data"][0]["message"] == "bad\ufffdvalue"
    assert provider["metadata"]["note"] == "x\ufffdy"


def test_provider_status_is_sanitized_at_the_database_boundary(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    fake = FakeOpenAI()
    guard = guard_for(engine)
    report = submit(engine, "openai", fake, make_docs(engine, 5), guard)
    retrieve = batch_api.OpenAIBatchAdapter.retrieve

    def retrieve_with_nul(*args: Any, **kwargs: Any) -> Any:
        batch = retrieve(*args, **kwargs)
        return replace(batch, raw={**batch.raw, "error\x00key": {"message": "bad\x00value"}})

    monkeypatch.setattr(batch_api.OpenAIBatchAdapter, "retrieve", retrieve_with_nul)
    fake.status = "completed"
    assert poll(engine, fake, guard, report.job_id).status == "ingested"
    provider = job_row(engine, report.job_id).provider_status["provider"]
    assert provider["error\ufffdkey"] == {"message": "bad\ufffdvalue"}


def test_one_failing_job_never_stops_the_next_from_polling(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seat = seat_name()
    guard = guard_for(engine)
    first_fake, second_fake = FakeOpenAI(), FakeOpenAI()
    first = submit(engine, "openai", first_fake, make_docs(engine, 10), guard, seat=seat)
    second = submit(engine, "openai", second_fake, make_docs(engine, 10), guard, seat=seat)
    real_poll_one = batch_api._poll_one

    def poll_one(engine_: Engine, job_id: uuid.UUID, *args: Any) -> Any:
        if job_id == first.job_id:
            raise RuntimeError("a provider value the database rejects")
        return real_poll_one(engine_, job_id, *args)

    monkeypatch.setattr(batch_api, "_poll_one", poll_one)
    second_fake.status = "completed"
    reports = {
        r.job_id: r
        for r in batch_api.poll_batches(
            engine, seat=seat, transport=httpx.MockTransport(second_fake), guard=guard
        )
    }
    assert reports[first.job_id].status == "error"
    assert reports[second.job_id].status == "ingested"


@pytest.mark.parametrize("lost_create_reply", [False, True], ids=["lost-lines", "unknown"])
def test_estimate_settlement_holds_active_batch_across_rollover(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, lost_create_reply: bool
) -> None:
    from tests.annotation.test_api_seats import api_env

    sunday = datetime(2026, 5, 31, 23, tzinfo=UTC)
    monday = datetime(2026, 6, 1, 1, tzinfo=UTC)
    now = sunday
    monkeypatch.setattr(batch_api, "_now", lambda: now)
    guard = SpendGuard(engine, now=lambda: now)
    fake = FakeAnthropic()
    fake.drop_create_reply = lost_create_reply
    seat = seat_name()
    billing = "anthropic"
    api_env(api_root, account=billing, models=(PROVIDERS["anthropic"][0],), key=False)
    docs = make_docs(engine, 5)
    if lost_create_reply:
        with pytest.raises(batch_api.BatchSubmissionUnknown):
            submit(engine, "anthropic", fake, docs, guard, seat, billing_account=billing)
        job_id = only_job(engine, seat)
    else:
        job_id = submit(
            engine, "anthropic", fake, docs, guard, seat, billing_account=billing
        ).job_id
        (api_root / job_row(engine, job_id).request_lines_path).unlink()
    (held,) = open_reservations(ledger(engine, job_id))
    doc_ids = {d.id for d in docs}
    now = monday
    assert account(guard, billing).reserved_usd == guard.seat_week_spent(seat) == held.usd

    def settle() -> str:
        def transport(request: httpx.Request) -> httpx.Response:
            response = fake(request)
            if fake.status == "ended" and request.url.path.endswith(fake.id):
                # The provider's timestamps put execution wholly after the UTC boundary.
                return httpx.Response(
                    200, json={**response.json(), "created_at": monday.isoformat()}
                )
            return response

        return batch_api.cancel_batch(
            engine,
            job_id,
            guard=guard,
            transport=httpx.MockTransport(transport),
            settle_at_estimate=True,
        )

    with pytest.raises(ValueError, match=r"still running|may still run"):
        settle()
    assert batch_api.pending_document_ids(engine, seat=seat) == doc_ids
    assert open_reservations(ledger(engine, job_id))[0].id == held.id
    assert account(guard, billing).reserved_usd == guard.seat_week_spent(seat) == held.usd

    if lost_create_reply:
        now = sunday + timedelta(hours=24)
        with pytest.raises(ValueError, match="may still run"):
            settle()
        now = sunday + timedelta(hours=24, minutes=15)
        assert settle() == "settled_at_estimate"
        assert batch_api.pending_document_ids(engine, seat=seat) == set()
        charged = held.usd
    else:
        fake.status = "ended"
        # #258: the provider still serves the paid results, so they are settled from their
        # verified usage (never the estimate) and their documents stay held for that input.
        assert settle() == "ingested"
        assert batch_api.pending_document_ids(engine, seat=seat) == doc_ids
        (record,) = call_log_records_for(job_id)
        assert record["usage_source"] == "provider"
        charged = Decimal(record["usd"])  # at this test's price table (api_env), not estimated
        assert 0 < charged < held.usd
    assert not open_reservations(ledger(engine, job_id))
    assert account(guard, billing).settled_usd == guard.seat_week_spent(seat) == charged
    previous = SpendGuard(engine, now=lambda: sunday)
    assert (
        account(previous, billing).settled_usd
        == previous.seat_week_spent(seat)
        == (held.usd if lost_create_reply else Decimal(0))
    )


@pytest.mark.parametrize("http_status", [404, 410])
@pytest.mark.parametrize("missing", ["batch", "both-result-files", "one-result-file", "input-file"])
def test_poll_absence_from_other_identity_keeps_reservations_held(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, http_status: int, missing: str
) -> None:
    from tests.annotation.test_api_seats import api_env

    sunday = datetime(2026, 5, 31, 23, tzinfo=UTC)
    monday = datetime(2026, 6, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(batch_api, "_now", lambda: sunday)
    guard = SpendGuard(engine, now=lambda: sunday)
    fake = FakeOpenAI()
    seat = seat_name()
    billing = "openai"
    api_env(api_root, account=billing, models=(PROVIDERS["openai"][0],), key=False)
    docs = make_docs(engine, 5)
    job_id = submit(engine, "openai", fake, docs, guard, seat, billing_account=billing).job_id
    (held,) = open_reservations(ledger(engine, job_id))
    fake.status = "in_progress" if missing == "batch" else "completed"
    if missing == "input-file":
        (api_root / job_row(engine, job_id).request_lines_path).unlink()
    absent = {
        "batch": {f"/v1/batches/{fake.id}"},
        "both-result-files": {"/v1/files/file-out-1/content", "/v1/files/file-err-1/content"},
        "one-result-file": {"/v1/files/file-out-1/content"},
        "input-file": {"/v1/files/file-in-1/content"},
    }[missing]
    _write_openai_key(api_root, OTHER_PROJECT_KEY)

    def other_project(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {OTHER_PROJECT_KEY}"
        if request.url.path in absent:
            return httpx.Response(http_status, json={"error": {"message": "not found in project"}})
        return fake(request)

    done = poll(engine, other_project, guard, job_id)
    assert done.error and "credentials" in done.error
    assert batch_api.pending_document_ids(engine, seat=seat) == {d.id for d in docs}
    rollover = SpendGuard(engine, now=lambda: monday)
    assert account(rollover, billing).reserved_usd == rollover.seat_week_spent(seat) == held.usd
    assert open_reservations(ledger(engine, job_id))[0].id == held.id
    if missing in ("batch", "input-file"):
        with pytest.raises(ValueError, match="credentials"):
            batch_api.cancel_batch(
                engine,
                job_id,
                guard=guard,
                transport=httpx.MockTransport(other_project),
                settle_at_estimate=True,
            )

    _write_openai_key(api_root, OPENAI_KEY)
    fake.status = "completed"
    assert poll(engine, fake, rollover, job_id).succeeded == 1
    assert not open_reservations(ledger(engine, job_id))


def test_poll_pins_submission_credentials_across_requests(engine: Engine, api_root: Path) -> None:
    fake = FakeOpenAI()
    guard = guard_for(engine)
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard).job_id
    fake.status = "completed"
    original_credentials = []

    def rotate_during_poll(request: httpx.Request) -> httpx.Response:
        original_credentials.append(request.headers["authorization"] == f"Bearer {OPENAI_KEY}")
        if request.url.path == f"/v1/batches/{fake.id}":
            _write_openai_key(api_root, OTHER_PROJECT_KEY)
        return fake(request)

    done = poll(engine, rotate_during_poll, guard, job_id)
    assert done.status == "ingested" and done.succeeded == 1
    assert original_credentials == [True, True, True]  # batch, output and error file


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("lose_lines", [False, True], ids=["intact-lines", "lost-lines"])
def test_batch_billing_block_is_durable_before_release(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, provider: str, lose_lines: bool
) -> None:
    fake = PROVIDERS[provider][1]()
    guard = guard_for(engine)
    job_id = submit(engine, provider, fake, make_docs(engine, 5), guard).job_id
    (req,) = requests_of(engine, job_id)
    if lose_lines:
        (api_root / job_row(engine, job_id).request_lines_path).unlink()
    if provider == "openai":
        fake.status = "completed"
        fake.request_counts = {"total": 1, "completed": 0, "failed": 1}
        fake.row_overrides[req.custom_id] = {
            "custom_id": req.custom_id,
            "response": {
                "status_code": 429,
                "request_id": "req_quota",
                "body": {"error": {"code": "insufficient_quota", "message": "Insufficient quota"}},
            },
            "error": None,
        }
        if lose_lines:
            fake.status_overrides["/v1/files/file-in-1/content"] = 404
        transport = fake
    else:
        fake.status = "ended"

        def transport(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/results"):
                row = {
                    "custom_id": req.custom_id,
                    "result": {
                        "type": "errored",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "credit balance is too low",
                        },
                    },
                }
                return httpx.Response(200, text=json.dumps(row) + "\n")
            return fake(request)

    states_at_release = []
    release = guard.release

    def observe_release(*args: Any, **kwargs: Any) -> None:
        states_at_release.append(account(guard, provider).blocked)
        release(*args, **kwargs)

    monkeypatch.setattr(guard, "release", observe_release)
    result = poll(engine, transport, guard, job_id)
    assert result.status == "ingested" and result.errored == 1, result
    assert states_at_release == [True]
    assert account(guard, provider).blocked
    with pytest.raises(BudgetExceeded, match="blocked for"):
        guard.reserve(
            account=provider,
            provider=provider,
            model=PROVIDERS[provider][0],
            estimate=TokenUsage(output=1),
        )
    rows = ledger(engine, job_id)
    assert sorted(r.entry for r in rows) == ["block", "release", "reserve"]


# --- Round 11 review regressions -------------------------------------------------------------


def test_rejected_adoption_preserves_the_local_rollover_billing_window(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.annotation.test_api_seats import api_env

    sunday = datetime(2026, 5, 31, 23, tzinfo=UTC)
    now = sunday
    monkeypatch.setattr(batch_api, "_now", lambda: now)
    guard = SpendGuard(engine, now=lambda: now)
    seat = seat_name()
    api_env(api_root, account="anthropic", models=(PROVIDERS["anthropic"][0],), key=False)
    original = FakeAnthropic()
    original.drop_create_reply = True
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, "anthropic", original, make_docs(engine, 5), guard, seat)
    job_id = only_job(engine, seat)
    (held,) = open_reservations(ledger(engine, job_id))

    other = FakeAnthropic()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/results"):
            return httpx.Response(
                200, text='{"custom_id":"other-job-docs","result":{"type":"canceled"}}\n'
            )
        return httpx.Response(
            200,
            json=other.batch()
            | {
                "created_at": (sunday - timedelta(minutes=5)).isoformat(),
                "ended_at": (sunday - timedelta(minutes=1)).isoformat(),
                "request_counts": {"succeeded": 1},
            },
        )

    transport = httpx.MockTransport(handler)
    assert batch_api.adopt_batch(engine, job_id, other.id, transport=transport).startswith(
        "adopted (verified"
    )
    now = sunday + timedelta(hours=2)
    other.status = "ended"
    assert "do not match" in poll(engine, handler, guard, job_id).error
    assert job_row(engine, job_id).provider_batch_id is None

    now = sunday + timedelta(hours=25)
    assert (
        batch_api.cancel_batch(
            engine, job_id, guard=guard, transport=transport, settle_at_estimate=True
        )
        == "settled_at_estimate"
    )
    (closed,) = [r for r in ledger(engine, job_id) if r.entry == "settle"]
    assert (
        closed.period_month,
        closed.period_week,
        closed.possible_month_from,
        closed.possible_week_from,
    ) == ("2026-06", "2026-W23", "2026-05", "2026-W22")
    assert account(guard, "anthropic").settled_usd == held.usd == guard.seat_week_spent(seat)
    job = job_row(engine, job_id)
    assert "provider" not in job.provider_status and job.provider_status["mi"]["adoption_rejected"]


def test_proven_adoption_commits_before_settlement_uses_provider_timestamps(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = datetime(2026, 5, 31, 21, tzinfo=UTC)
    now = start
    monkeypatch.setattr(batch_api, "_now", lambda: now)
    guard = SpendGuard(engine, now=lambda: now)

    class DatedBatch(FakeAnthropic):
        def batch(self) -> dict[str, Any]:
            return super().batch() | {
                "created_at": start.isoformat(),
                "ended_at": (start + timedelta(hours=1)).isoformat()
                if self.status == "ended"
                else None,
            }

    fake = DatedBatch()
    fake.drop_create_reply = True
    seat = seat_name()
    with pytest.raises(batch_api.BatchSubmissionUnknown):
        submit(engine, "anthropic", fake, make_docs(engine, 5), guard, seat)
    job_id = only_job(engine, seat)
    assert batch_api.adopt_batch(
        engine, job_id, fake.id, transport=httpx.MockTransport(fake)
    ).startswith("adopted (verified")
    assert job_row(engine, job_id).provider_status["mi"]["adoption_unverified"]

    now = start + timedelta(hours=4)
    fake.status = "ended"
    real_settle = guard.settle
    verification_at_settle = []

    def settle(*args: Any, **kwargs: Any) -> Decimal:
        verification_at_settle.append(
            job_row(engine, job_id).provider_status["mi"]["adoption_unverified"]
        )
        return real_settle(*args, **kwargs)

    monkeypatch.setattr(guard, "settle", settle)
    done = poll(engine, fake, guard, job_id)
    assert done.succeeded == 1, done
    (closed,) = [r for r in ledger(engine, job_id) if r.entry == "settle"]
    assert (
        closed.period_month,
        closed.period_week,
        closed.possible_month_from,
        closed.possible_week_from,
    ) == ("2026-05", "2026-W22", None, None)
    assert verification_at_settle == [False]
    assert guard.seat_week_spent(seat) == Decimal(0)


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_batch_input_download_error_preserves_the_paid_result(
    engine: Engine, api_root: Path, status: int
) -> None:
    fake, guard, seat = FakeOpenAI(), guard_for(engine), seat_name()
    docs = make_docs(engine, 5)
    job_id = submit(engine, "openai", fake, docs, guard, seat).job_id
    (api_root / job_row(engine, job_id).request_lines_path).unlink()
    fake.status = "completed"
    path = "/v1/files/file-in-1/content"
    fake.status_overrides[path] = status
    first = poll(engine, fake, guard, job_id)
    assert first.status == "ended" and f"HTTP {status}" in first.error
    assert batch_api.pending_document_ids(engine, seat=seat) == {d.id for d in docs}
    assert len(open_reservations(ledger(engine, job_id))) == 1
    with pytest.raises(LLMError, match=f"HTTP {status}"):
        batch_api.cancel_batch(
            engine,
            job_id,
            guard=guard,
            transport=httpx.MockTransport(fake),
            settle_at_estimate=True,
        )
    del fake.status_overrides[path]
    assert poll(engine, fake, guard, job_id).succeeded == 1
    assert sorted(row.entry for row in ledger(engine, job_id)) == ["reserve", "settle"]


@pytest.mark.parametrize(
    "recovery", ["poll", "output-gone", "batch-gone", "operator", "operator-inaccessible"]
)
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_paid_batch_annotation_storage_retries_only_the_pending_request(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, recovery: str, provider: str
) -> None:
    from mi.annotation import store

    fake, guard, seat = PROVIDERS[provider][1](), guard_for(engine), seat_name()
    job_id = submit(engine, provider, fake, make_docs(engine, 20), guard, seat).job_id
    first, second = requests_of(engine, job_id)
    write_annotations = store.store_batch_annotations

    def write(session: Session, **kwargs: Any) -> Any:
        rows = write_annotations(session, **kwargs)
        if {doc.id for doc in kwargs["docs"]} == set(first.document_ids):
            session.execute(
                text(
                    "DO $$ BEGIN RAISE EXCEPTION USING ERRCODE='40001', "
                    "MESSAGE='injected serialization failure'; END; $$"
                )
            )
        return rows

    fake.status = "completed" if provider == "openai" else "ended"
    with monkeypatch.context() as patch:
        patch.setattr(store, "store_batch_annotations", write)
        interrupted = poll(engine, fake, guard, job_id)
    assert (interrupted.status, interrupted.succeeded, interrupted.errored) == ("ended", 1, 0)
    assert first.custom_id in interrupted.error and "retry" in interrupted.error
    assert batch_api.pending_document_ids(engine, seat=seat) == set(first.document_ids)
    assert [req.status for req in requests_of(engine, job_id)] == ["pending", "ingested"]
    call_ids = {first.call_id, second.call_id}
    recorded = call_log_records()
    assert sorted(record["call_id"] for record in recorded) == sorted(map(str, call_ids))
    assert sorted(row.entry for row in ledger(engine, job_id)) == ["reserve"] * 2 + ["settle"] * 2

    calls_before_replay = list(fake.calls)
    if recovery != "poll":
        fake.results_gone = recovery == "output-gone"
        fake.deleted = recovery in ("batch-gone", "operator", "operator-inaccessible")
        if provider == "openai":
            fake.status_overrides["/v1/files/file-in-1/content"] = 404
        (api_root / job_row(engine, job_id).request_lines_path).unlink()
    if recovery.startswith("operator"):
        if recovery == "operator-inaccessible":
            after_retention = datetime.now(UTC) + timedelta(days=40)
            monkeypatch.setattr(batch_api, "_now", lambda: after_retention)
        assert (
            batch_api.cancel_batch(
                engine,
                job_id,
                guard=guard,
                transport=httpx.MockTransport(fake),
                settle_at_estimate=True,
                inaccessible=recovery == "operator-inaccessible",
            )
            == "ingested"
        )
    else:
        completed = poll(engine, fake, guard, job_id)
        assert (completed.status, completed.succeeded, completed.errored) == ("ingested", 1, 0)
    assert [req.status for req in requests_of(engine, job_id)] == ["ingested", "ingested"]
    assert not batch_api.pending_document_ids(engine, seat=seat)
    third = poll(engine, fake, guard, job_id)
    assert (third.status, third.succeeded, third.errored) == ("ingested", 0, 0)
    assert fake.calls == calls_before_replay
    create_path = "/v1/batches" if provider == "openai" else "/v1/messages/batches"
    assert fake.calls.count(("POST", create_path)) == 1
    assert call_log_records() == recorded
    rows = ledger(engine, job_id)
    assert sorted(row.entry for row in rows) == ["reserve"] * 2 + ["settle"] * 2
    assert sorted(row.call_id for row in rows if row.entry == "settle") == sorted(call_ids)
    with Session(engine) as session:
        assert set(session.scalars(select(LLMCall.id).where(LLMCall.id.in_(call_ids)))) == call_ids
        assert sorted(
            session.scalars(
                select(Annotation.document_id).where(
                    Annotation.document_id.in_(first.document_ids + second.document_ids),
                    Annotation.ok.is_(True),
                )
            )
        ) == sorted(first.document_ids + second.document_ids)


@pytest.mark.parametrize("path", ["openai-input", "openai-output", "anthropic-results"])
@pytest.mark.parametrize("status", [402, 429, 503])
def test_authenticated_batch_downloads_apply_billing_classifier(
    engine: Engine, api_root: Path, path: str, status: int
) -> None:
    provider = path.split("-")[0]
    fake = PROVIDERS[provider][1]()
    guard = guard_for(engine)
    job_id = submit(engine, provider, fake, make_docs(engine, 5), guard).job_id
    fake.status = "completed" if provider == "openai" else "ended"
    if path == "openai-input":
        (api_root / job_row(engine, job_id).request_lines_path).unlink()
    failed_path = {
        "openai-input": "/v1/files/file-in-1/content",
        "openai-output": "/v1/files/file-out-1/content",
        "anthropic-results": f"/v1/messages/batches/{fake.id}/results",
    }[path]

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == failed_path:
            code = {402: "insufficient_quota", 429: "rate_limit", 503: "unavailable"}[status]
            return httpx.Response(status, json={"error": {"code": code}})
        return fake(request)

    paused = poll(engine, respond, guard, job_id)
    assert paused.status == "ended" and str(status) in paused.error
    assert account(guard, provider).blocked is (status == 402)
    assert requests_of(engine, job_id)[0].status == "pending"
    assert poll(engine, fake, guard, job_id).succeeded == 1


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_paid_batch_create_rechecks_billing_block_after_reserve(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    fake = PROVIDERS[provider][1]()
    guard = guard_for(engine)
    seat = seat_name()
    if provider == "openai":

        def block_during_upload(request: httpx.Request) -> None:
            if request.method == "POST" and request.url.path == "/v1/files":
                guard.block(provider, "billing stopped during upload")

        fake.before = block_during_upload
    else:
        reserve = batch_api._reserve_job

        def block_after_reserve(*args: Any, **kwargs: Any) -> Any:
            result = reserve(*args, **kwargs)
            guard.block(provider, "billing stopped after reserving")
            return result

        monkeypatch.setattr(batch_api, "_reserve_job", block_after_reserve)

    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, provider, fake, make_docs(engine, 5), guard, seat)
    create_path = "/v1/batches" if provider == "openai" else "/v1/messages/batches"
    assert ("POST", create_path) not in fake.calls
    with Session(engine) as session:
        job = session.scalars(select(LLMBatchJob).where(LLMBatchJob.seat == seat)).one()
        assert job.status == "failed" and job.provider_batch_id is None
        assert not batch_api._job_meta(job).get("submit_attempted_at")
        assert not batch_api._job_meta(job).get("submission_unknown")
        assert not open_reservations(ledger(engine, job.id))


@pytest.mark.parametrize("replay_after", ["unblock", "rollover"])
def test_batch_billing_result_blocks_once_and_new_result_can_block(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, replay_after: str
) -> None:
    from tests.annotation.test_api_seats import api_env

    fake, seat = FakeOpenAI(), seat_name()
    api_env(api_root, account="openai")
    now = datetime(2026, 5, 31, 23, tzinfo=UTC)
    monkeypatch.setattr(batch_api, "_now", lambda: now)
    guard = SpendGuard(engine, now=lambda: now)
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard, seat).job_id
    (req,) = requests_of(engine, job_id)
    fake.status = "completed"
    fake.request_counts = {"total": 1, "completed": 0, "failed": 1}

    def billing_error(fake: FakeOpenAI, req: LLMBatchRequest) -> None:
        fake.row_overrides[req.custom_id] = {
            "custom_id": req.custom_id,
            "error": {"code": "insufficient_quota", "message": "billing exhausted"},
        }

    billing_error(fake, req)
    (api_root / job_row(engine, job_id).request_lines_path).unlink()
    input_path = "/v1/files/file-in-1/content"
    fake.status_overrides[input_path] = 503
    initial = poll(engine, fake, guard, job_id)
    assert initial.status == "ended" and account(guard, "openai").blocked
    if replay_after == "unblock":
        guard.unblock("openai", "operator restored billing")
    else:
        now += timedelta(hours=2)
    del fake.status_overrides[input_path]
    assert not account(guard, "openai").blocked
    assert poll(engine, fake, guard, job_id).status == "ingested"
    assert not account(guard, "openai").blocked
    blocks = [row for row in ledger(engine, job_id) if row.entry == "block"]
    assert [(row.batch_request_id, row.period_month) for row in blocks] == [(req.id, "2026-05")]

    fresh = FakeOpenAI()
    next_id = submit(engine, "openai", fresh, make_docs(engine, 5), guard, seat).job_id
    (next_req,) = requests_of(engine, next_id)
    fresh.status = "completed"
    fresh.request_counts = fake.request_counts
    billing_error(fresh, next_req)
    assert poll(engine, fresh, guard, next_id).status == "ingested"
    assert account(guard, "openai").blocked
    blocks = [row for row in ledger(engine, next_id) if row.entry == "block"]
    assert [(row.batch_request_id, row.period_month) for row in blocks] == [
        (next_req.id, period_month(now))
    ]


@pytest.mark.parametrize("archive", ["verified", "changed-line"])
def test_archived_batch_replay_checks_input_and_document_revisions(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, archive: str
) -> None:
    fake, guard = FakeOpenAI(), guard_for(engine)
    docs = make_docs(engine, 5)
    job_id = submit(engine, "openai", fake, docs, guard).job_id
    (req,) = requests_of(engine, job_id)

    def interrupt(*args: Any, **kwargs: Any) -> None:
        # The body is durable and only the metadata insert fails.
        with Session(engine) as session:
            session.execute(text("DO $$ BEGIN RAISE EXCEPTION USING ERRCODE='40001'; END; $$"))

    fake.status = "completed"
    with monkeypatch.context() as patch:
        patch.setattr(rawlog, "_insert_row", interrupt)
        first = poll(engine, fake, guard, job_id)
    assert first.status == "ended" and req.custom_id in first.error
    assert requests_of(engine, job_id)[0].status == "pending"
    (saved,) = call_log_records_for(job_id)
    assert saved["status"] == "OK" and saved["call_id"] == str(req.call_id)

    with Session(engine) as session, session.begin():
        revised = session.get(Document, docs[0].id)
        revised.content_version += 1
        revised.clean_text += " A revision after submission."
    if archive == "changed-line":
        read_day = rawlog.read_day

        def changed_line(when: datetime) -> Any:
            for record in read_day(when):
                if record["call_id"] == str(req.call_id):
                    # An archived reply whose request is not the line this job sent.
                    record["request"]["line_sha256"] = "0" * 64
                yield record

        monkeypatch.setattr(rawlog, "read_day", changed_line)
    fake.deleted = True
    (api_root / job_row(engine, job_id).request_lines_path).unlink()
    recovered = poll(engine, fake, guard, job_id)
    assert recovered.status == "ingested"
    with Session(engine) as session:
        call = session.get(LLMCall, req.call_id)
        assert call is not None and call.status == ("ERROR" if archive == "changed-line" else "OK")
        rows = list(
            session.scalars(select(Annotation).where(Annotation.document_id.in_(req.document_ids)))
        )
    if archive == "changed-line":
        assert not rows and recovered.errored == 1
    else:
        assert recovered.succeeded == 1
        assert {row.document_id for row in rows if row.ok} == {doc.id for doc in docs[1:]}
        assert not any(row.ok and row.document_id == docs[0].id for row in rows)
        assert any(not row.ok and row.document_id == docs[0].id for row in rows)
    assert sorted(row.entry for row in ledger(engine, job_id)) == ["reserve", "settle"]
    assert call_log_records_for(job_id) == [saved]


def test_archive_read_failure_preserves_paid_request_on_expiry(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, guard, seat = FakeOpenAI(), guard_for(engine), seat_name()
    job_id = submit(engine, "openai", fake, make_docs(engine, 20), guard, seat).job_id
    first, second = requests_of(engine, job_id)
    ingest = batch_api._ingest_request
    from mi.annotation import store

    def interrupted_storage(*args: Any, **kwargs: Any) -> None:
        with Session(engine) as session:
            session.execute(text("DO $$ BEGIN RAISE EXCEPTION USING ERRCODE='40001'; END; $$"))

    def download_interrupted(
        engine: Engine, job: LLMBatchJob, req: LLMBatchRequest, *args: Any
    ) -> Any:
        if req.id == second.id:
            interrupted_storage()
        return ingest(engine, job, req, *args)

    fake.status = "completed"
    with monkeypatch.context() as patch:
        patch.setattr(store, "store_batch_annotations", interrupted_storage)
        patch.setattr(batch_api, "_ingest_request", download_interrupted)
        paused = poll(engine, fake, guard, job_id)
    assert (
        paused.status == "ended"
        and first.custom_id in paused.error
        and second.custom_id in paused.error
    )
    (archived,) = call_log_records_for(job_id)
    assert archived["call_id"] == str(first.call_id)

    def bad_read(*args: Any, **kwargs: Any) -> None:
        raise OSError("temporary archive I/O failure")

    fake.results_gone = True
    with monkeypatch.context() as patch:
        patch.setattr(rawlog, "read_day", bad_read)
        expired = poll(engine, fake, guard, job_id)
    assert expired.status == "ended" and "retrying archive" in expired.error
    assert [r.status for r in requests_of(engine, job_id)] == ["pending", "ingested"]
    assert expired.succeeded == 1
    assert batch_api.pending_document_ids(engine, seat=seat) == set(first.document_ids)

    recovered = poll(engine, fake, guard, job_id)
    assert (recovered.status, recovered.succeeded, recovered.errored) == ("ingested", 1, 0)
    assert len(call_log_records_for(job_id)) == 2
    assert sorted(row.entry for row in ledger(engine, job_id)) == ["reserve"] * 2 + ["settle"] * 2


@pytest.mark.parametrize("result_time", ["verified", "missing", "out-of-window"])
def test_batch_billing_result_records_original_or_first_observed_period(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, result_time: str
) -> None:
    from tests.annotation.test_api_seats import api_env

    fake, seat = FakeOpenAI(), seat_name()
    api_env(api_root, account="openai")
    now = datetime(2026, 5, 31, 21, tzinfo=UTC)
    created = now
    fake.created_at = int(created.timestamp())
    monkeypatch.setattr(batch_api, "_now", lambda: now)
    guard = SpendGuard(engine, now=lambda: now)
    job_id = submit(engine, "openai", fake, make_docs(engine, 20), guard, seat).job_id
    completed = created + timedelta(hours=1)
    fake.status = "completed"
    fake.completed_at = int(completed.timestamp())
    fake.request_counts = {"total": 2, "completed": 0, "failed": 2}
    requests = requests_of(engine, job_id)
    for req in requests:
        body: dict[str, Any] = {
            "error": {"code": "insufficient_quota", "message": "billing exhausted"}
        }
        if result_time == "verified":
            body["completed_at"] = int(completed.timestamp())
        elif result_time == "out-of-window":
            body["completed_at"] = int((created - timedelta(days=1)).timestamp())
        fake.row_overrides[req.custom_id] = {
            "custom_id": req.custom_id,
            "response": {"status_code": 402, "body": body},
        }
    now += timedelta(hours=5)
    assert poll(engine, fake, guard, job_id).errored == 2
    expected = completed if result_time == "verified" else now
    assert {
        (row.batch_request_id, row.period_month, row.period_week)
        for row in ledger(engine, job_id)
        if row.entry == "block"
    } == {(req.id, period_month(expected), period_week(expected)) for req in requests}
    assert account(guard, "openai").blocked is (result_time != "verified")


def test_operator_estimate_finalizes_already_ingested_requests_after_crash(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, guard = FakeOpenAI(), guard_for(engine)
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard).job_id
    fake.status = "completed"

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise Crash("interrupted before job status committed")

    with monkeypatch.context() as patch:
        patch.setattr(batch_api, "_finish_ingest", interrupt)
        with pytest.raises(Crash, match="job status"):
            poll(engine, fake, guard, job_id)
    assert job_row(engine, job_id).status == "ended"
    assert requests_of(engine, job_id)[0].status == "ingested"
    records = call_log_records_for(job_id)
    calls = list(fake.calls)
    fake.deleted = True
    assert (
        batch_api.cancel_batch(
            engine,
            job_id,
            guard=guard,
            transport=httpx.MockTransport(fake),
            settle_at_estimate=True,
        )
        == "ingested"
    )
    assert fake.calls == calls
    assert call_log_records_for(job_id) == records
    assert sorted(row.entry for row in ledger(engine, job_id)) == ["reserve", "settle"]


# --- Round 13 paid recovery -----------------------------------------------------------------


def _temporary_sql_failure(engine: Engine) -> None:
    with Session(engine) as session:
        session.execute(text("DO $$ BEGIN RAISE EXCEPTION USING ERRCODE='40001'; END; $$"))


def test_paid_reply_survives_archive_write_failure_and_batch_deletion(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, guard, seat = FakeOpenAI(), guard_for(engine), seat_name()
    docs = make_docs(engine, 5)
    job_id = submit(engine, "openai", fake, docs, guard, seat).job_id
    fake.status = "completed"

    def archive_unavailable(*args: Any, **kwargs: Any) -> None:
        raise OSError("temporary archive write failure")

    with monkeypatch.context() as patch:
        patch.setattr(rawlog, "append", archive_unavailable)
        first = poll(engine, fake, guard, job_id)
    assert first.status == "ended" and "archive publication failed" in first.error
    assert [row.entry for row in ledger(engine, job_id)] == ["reserve"]
    assert batch_api.pending_document_ids(engine, seat=seat) == {doc.id for doc in docs}
    fake.deleted = True
    retry = poll(engine, fake, guard, job_id)
    assert (retry.status, retry.succeeded, retry.usd) == ("ingested", 1, OPENAI_REQUEST_USD)
    assert poll(engine, fake, guard, job_id).succeeded == 0
    assert len(fake.created) == len(call_log_records_for(job_id)) == 1
    assert sorted(row.entry for row in ledger(engine, job_id)) == ["reserve", "settle"]
    assert batch_api.pending_document_ids(engine, seat=seat) == set()


def test_completed_and_unindexed_archive_successes_cover_provider_billed_count(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, guard, seat = FakeOpenAI(), guard_for(engine), seat_name()
    job_id = submit(
        engine, "openai", fake, make_docs(engine, 15), guard, seat, min_size=5, max_size=5
    ).job_id
    a, b, c = requests_of(engine, job_id)
    fake.status = "completed"
    fake.outcomes = {c.custom_id: "error"}
    fake.request_counts = {"total": 3, "completed": 2, "failed": 1}
    insert, release = rawlog._insert_row, guard.release

    def interrupt_index(engine: Engine, record: dict[str, Any], path: str) -> None:
        if record["call_id"] == str(b.call_id):
            _temporary_sql_failure(engine)
        insert(engine, record, path)

    def interrupt_release(reservation: uuid.UUID, reason: str) -> None:
        if reservation == c.reservation_id:
            _temporary_sql_failure(engine)
        release(reservation, reason)

    with monkeypatch.context() as patch:
        patch.setattr(rawlog, "_insert_row", interrupt_index)
        patch.setattr(guard, "release", interrupt_release)
        first = poll(engine, fake, guard, job_id)
    assert first.succeeded == 1
    assert [r.status for r in requests_of(engine, job_id)] == ["ingested", "pending", "pending"]
    assert {r.reservation_id for r in ledger(engine, job_id) if r.entry == "settle"} == {
        a.reservation_id
    }
    # Also exercise legacy jobs whose replies were archived before result snapshots existed.
    path = api_root / job_row(engine, job_id).request_lines_path
    for snapshot in path.parent.glob(path.name + ".result-*"):
        snapshot.unlink()
    fake.status_overrides["/v1/files/file-out-1/content"] = 404

    retry = poll(engine, fake, guard, job_id)
    assert (retry.status, retry.succeeded, retry.errored) == ("ingested", 1, 1)
    closes = [
        (r.reservation_id, r.entry, r.usd) for r in ledger(engine, job_id) if r.entry != "reserve"
    ]
    assert len(closes) == 3
    assert set(closes) == {
        (a.reservation_id, "settle", OPENAI_REQUEST_USD),
        (b.reservation_id, "settle", OPENAI_REQUEST_USD),
        (c.reservation_id, "release", Decimal(0)),
    }
    assert len(call_log_records_for(job_id)) == 3


@pytest.mark.parametrize("later_download", ["error-file", "input-restore"])
def test_downloaded_success_survives_a_later_download_failure_and_output_expiry(
    engine: Engine, api_root: Path, later_download: str
) -> None:
    fake, guard, seat = FakeOpenAI(), guard_for(engine), seat_name()
    docs = make_docs(engine, 5)
    job_id = submit(engine, "openai", fake, docs, guard, seat).job_id
    fake.status = "completed"
    fake.request_counts = {"total": 1, "completed": 1, "failed": 0}
    if later_download == "input-restore":
        (api_root / job_row(engine, job_id).request_lines_path).unlink()
        failure_path = "/v1/files/file-in-1/content"
    else:
        failure_path = "/v1/files/file-err-1/content"
    fake.status_overrides[failure_path] = 503

    first = poll(engine, fake, guard, job_id)
    assert "503" in first.error
    assert ("GET", "/v1/files/file-out-1/content") in fake.calls
    assert ("GET", failure_path) in fake.calls
    del fake.status_overrides[failure_path]
    fake.results_gone = True
    second = poll(engine, fake, guard, job_id)
    assert (second.status, first.succeeded + second.succeeded) == ("ingested", 1)
    (record,) = call_log_records_for(job_id)
    assert record["status"] == "OK"
    (close,) = [r for r in ledger(engine, job_id) if r.entry != "reserve"]
    assert (close.entry, close.usd) == ("settle", OPENAI_REQUEST_USD)
    with Session(engine) as session:
        assert (
            session.scalar(
                select(func.count()).where(
                    Annotation.document_id.in_([doc.id for doc in docs]), Annotation.ok.is_(True)
                )
            )
            == 5
        )
    assert len(fake.created) == 1
    assert poll(engine, fake, guard, job_id).succeeded == 0


def test_batch_level_billing_failure_blocks_once_before_release(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.annotation.test_api_seats import api_env

    class BillingFailure(FakeOpenAI):
        def batch(self) -> dict[str, Any]:
            result = super().batch()
            if self.status == "failed":
                result.update(
                    output_file_id=None,
                    error_file_id=None,
                    errors={"data": [{"code": "insufficient_quota"}]},
                    request_counts={"total": 1, "completed": 0, "failed": 1},
                )
            return result

    name = seat_name()
    api_env(api_root, account="openai")
    now = datetime(2026, 5, 31, 22, tzinfo=UTC)
    guard = SpendGuard(engine, now=lambda: now)
    fake = BillingFailure()
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard, name).job_id
    fake.status = "failed"
    release = guard.release

    def interrupt_release(*args: Any, **kwargs: Any) -> None:
        assert account(guard, "openai").blocked
        _temporary_sql_failure(engine)

    with monkeypatch.context() as patch:
        patch.setattr(guard, "release", interrupt_release)
        assert poll(engine, fake, guard, job_id).status == "ended"
    assert account(guard, "openai").blocked
    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, "openai", FakeOpenAI(), make_docs(engine, 5), guard, name)
    guard.unblock("openai", "operator reviewed the billing error")
    now += timedelta(days=1)

    def verify_release(*args: Any, **kwargs: Any) -> None:
        assert not account(guard, "openai").blocked
        release(*args, **kwargs)

    monkeypatch.setattr(guard, "release", verify_release)
    assert poll(engine, fake, guard, job_id).status == "failed"
    with Session(engine) as session:
        (event,) = session.scalars(
            select(LLMCostLedger).where(
                LLMCostLedger.entry == "block", LLMCostLedger.account == "openai"
            )
        )
    assert (event.provider_batch_id, event.period_month) == (fake.id, "2026-05")


def test_accepted_create_with_unverified_reply_stays_held(
    engine: Engine, api_root: Path, no_grace: None
) -> None:
    fake, guard, seat = FakeOpenAI(), guard_for(engine), seat_name()
    fake.raw_replies["POST", "/v1/batches"] = json.dumps(
        {"id": fake.id, "status": "in_progress", "input_file_id": "file-unrelated"}
    )
    docs = make_docs(engine, 5)
    with pytest.raises(batch_api.BatchSubmissionUnknown, match="outcome unknown"):
        submit(engine, "openai", fake, docs, guard, seat)
    job_id = only_job(engine, seat)
    (outcome,) = batch_api.resume_prepared_jobs(
        engine, job_id=job_id, transport=httpx.MockTransport(fake), guard=guard, authorize=ALLOW
    )
    assert outcome == f"{job_id}:unknown"
    assert job_row(engine, job_id).provider_batch_id is None
    assert len(fake.created) == len(open_reservations(ledger(engine, job_id))) == 1
    assert batch_api.pending_document_ids(engine, seat=seat) == {doc.id for doc in docs}


@pytest.mark.parametrize("action", ["resume", "cancel"])
def test_empty_listing_after_grace_cannot_send_or_cancel_until_positive_match(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    fake, job_id, seat, docs = lost_reply_job(engine, "openai")
    future = datetime.now(UTC) + batch_api.RECONCILE_GRACE + timedelta(seconds=5)
    monkeypatch.setattr(batch_api, "_now", lambda: future)
    transport, guard = httpx.MockTransport(fake), guard_for(engine)
    if action == "resume":
        assert batch_api.resume_prepared_jobs(
            engine, job_id=job_id, transport=transport, guard=guard, authorize=ALLOW
        ) == (f"{job_id}:unknown",)
    else:
        with pytest.raises(batch_api.BatchSubmissionUnknown, match="--confirm-not-submitted"):
            batch_api.cancel_batch(engine, job_id, transport=transport, guard=guard)
    _held(engine, fake, job_id)
    assert batch_api.pending_document_ids(engine, seat=seat) == {doc.id for doc in docs}
    fake.listed = [fake.batch()]
    assert batch_api.cancel_batch(engine, job_id, transport=transport, guard=guard) == (
        "cancelling (cancelling)"
    )
    assert job_row(engine, job_id).provider_batch_id == fake.id
    assert len(fake.created) == 1 and len(open_reservations(ledger(engine, job_id))) == 2


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_paid_batch_dispatch_and_billing_block_share_the_account_lock(
    engine: Engine, api_root: Path, provider: str
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    fake, guard = PROVIDERS[provider][1](), guard_for(engine)
    path = "/v1/batches" if provider == "openai" else "/v1/messages/batches"
    starting, committed = Event(), Event()

    def write_block() -> None:
        starting.set()
        SpendGuard(engine, now=guard.now).block(provider, "another worker's billing error")
        committed.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        blocks = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == path:
                blocks.append(pool.submit(write_block))
                assert starting.wait(5)
                assert not committed.wait(0.25)
            return fake(request)

        job_id = submit(engine, provider, handler, make_docs(engine, 5), guard).job_id
        (block,) = blocks
        block.result(timeout=5)
    assert job_row(engine, job_id).status == "submitted"
    assert committed.is_set() and account(guard, provider).blocked


def test_batch_billing_error_without_end_rejects_completion_beyond_24_hours(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.annotation.test_api_seats import api_env

    name, fake = seat_name(), FakeOpenAI()
    api_env(api_root, account="openai")
    now = datetime(2026, 9, 15, 22, tzinfo=UTC)
    fake.created_at = int(now.timestamp())
    monkeypatch.setattr(batch_api, "_now", lambda: now)
    guard = SpendGuard(engine, now=lambda: now)
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard, name).job_id
    (req,) = requests_of(engine, job_id)
    fake.status = "completed"
    fake.request_counts = {"total": 1, "completed": 0, "failed": 1}
    fake.row_overrides[req.custom_id] = {
        "custom_id": req.custom_id,
        "response": {
            "status_code": 402,
            "body": {
                "error": {"code": "insufficient_quota"},
                "completed_at": int(datetime(2026, 9, 30, 22, tzinfo=UTC).timestamp()),
            },
        },
    }
    now = datetime(2026, 10, 1, 22, tzinfo=UTC)
    assert poll(engine, fake, guard, job_id).errored == 1
    (block,) = [r for r in ledger(engine, job_id) if r.entry == "block"]
    assert block.period_month == "2026-10"
    assert account(guard, "openai").blocked


def test_automatic_paid_selection_keeps_documents_held_after_lost_result_closure(
    engine: Engine, api_root: Path
) -> None:
    fake, guard, seat = FakeOpenAI(), guard_for(engine), seat_name()
    docs = make_docs(engine, 5)
    job_id = submit(engine, "openai", fake, docs, guard, seat).job_id
    fake.deleted = True
    assert poll(engine, fake, guard, job_id).status == "ingested"
    assert batch_api.pending_document_ids(engine, seat=seat) == {doc.id for doc in docs}
    next_fake = FakeOpenAI()
    assert submit(engine, "openai", next_fake, docs, guard, seat).status == "idle"
    assert next_fake.calls == []
    (record,) = call_log_records_for(job_id)
    # The record references the documents (the exact line is the job's request-lines file).
    assert record["request"]["line"] == batch_api.referenced_line(
        fake.lines[0], record["documents"]
    )
    assert record["request"]["line_sha256"] == sha256_hex(canonical_json(fake.lines[0]))
    assert not any(doc.clean_text in json.dumps(record) for doc in docs)


def test_out_of_range_batch_usage_settles_at_estimate_without_losing_reply(
    engine: Engine, api_root: Path
) -> None:
    fake, guard = FakeOpenAI(), guard_for(engine)
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard).job_id
    fake.usage = {"input_tokens": 2**31, "output_tokens": 10}
    fake.status = "completed"
    report = poll(engine, fake, guard, job_id)
    assert (report.status, report.succeeded) == ("ingested", 1)
    (reserve, close) = sorted(ledger(engine, job_id), key=lambda row: row.entry)
    assert (reserve.entry, close.entry, close.usd) == ("reserve", "settle", reserve.usd)
    (record,) = call_log_records_for(job_id)
    assert record["usage_source"] == "reserved_estimate"


# --- carried from Q9b (PR #227 round 14, issue #258) -------------------------------------------


def test_first_estimate_cancel_prices_retrievable_paid_results_without_request_lines(
    engine: Engine, api_root: Path
) -> None:
    """#258 P1: on the first lookup of an ended Anthropic batch whose local request lines are
    lost (Anthropic keeps no input file), ``cancel --settle-at-estimate`` skipped the results
    download and charged the estimate ($0.099507 in the reviewers' probe) instead of the
    verified $0.002800, and made the documents eligible for another paid submission. The
    results are fetched and reconciled independently of the request lines: known usage is
    settled, and the documents stay held for the input that was paid for."""
    fake, guard, seat = FakeAnthropic(), guard_for(engine), seat_name()
    docs = make_docs(engine, 5)
    job_id = submit(engine, "anthropic", fake, docs, guard, seat).job_id
    assert job_row(engine, job_id).status == "submitted"  # never polled: no saved results
    (api_root / job_row(engine, job_id).request_lines_path).unlink()
    (held,) = open_reservations(ledger(engine, job_id))
    fake.status = "ended"
    fake.calls.clear()
    status = batch_api.cancel_batch(
        engine, job_id, transport=httpx.MockTransport(fake), guard=guard, settle_at_estimate=True
    )
    (closed,) = [row for row in ledger(engine, job_id) if row.entry == "settle"]
    assert (status, closed.usd) == ("ingested", ANTHROPIC_REQUEST_USD), fake.calls
    assert closed.usd < held.usd
    assert ("GET", f"/v1/messages/batches/{fake.id}/results") in fake.calls
    assert batch_api.pending_document_ids(engine, seat=seat) == {doc.id for doc in docs}
    (record,) = call_log_records_for(job_id)
    assert record["usage_source"] == "provider" and record["usd"] == str(ANTHROPIC_REQUEST_USD)
    assert record["provider_batch_id"] == fake.id
    # A second estimate settlement is a no-op: the job is closed.
    assert (
        batch_api.cancel_batch(
            engine,
            job_id,
            transport=httpx.MockTransport(fake),
            guard=guard,
            settle_at_estimate=True,
        )
        == "ingested"
    )
    assert [row.usd for row in ledger(engine, job_id) if row.entry == "settle"] == [closed.usd]


def _close_lost(engine: Engine, guard: SpendGuard, seat: str, docs: list[Document]) -> Any:
    """Submit ``docs`` and close the job as lost (the provider deleted the batch): every
    request is charged its reservation and its documents are held as a lost paid result."""
    fake = FakeOpenAI()
    job_id = submit(engine, "openai", fake, docs, guard, seat).job_id
    fake.deleted = True
    assert poll(engine, fake, guard, job_id).status == "ingested"
    assert batch_api.pending_document_ids(engine, seat=seat) == {doc.id for doc in docs}
    return job_id


def test_a_lost_paid_result_holds_only_the_submitted_document_revision(
    engine: Engine, api_root: Path
) -> None:
    """#258 P1: the terminal hold of a lost paid result matched only the seat and the document
    id, so after every document advanced to a new version the next submission returned
    ``idle`` and sent nothing, forever. It holds the input that was paid for: a revised
    document (new version and text, or only metadata the prompt renders) is eligible again,
    an unchanged one stays held."""
    guard, seat = guard_for(engine), seat_name()
    docs = make_docs(engine, 6)
    _close_lost(engine, guard, seat, docs[:5])
    with Session(engine) as session, session.begin():
        for original in docs[:4]:
            doc = session.get(Document, original.id)
            assert doc is not None
            doc.content_version += 1
            doc.clean_text = (doc.clean_text or "") + " Revised with new information."
        retitled = session.get(Document, docs[4].id)
        assert retitled is not None
        retitled.title = "A new headline (rendered in the prompt, same text and version)"
    assert batch_api.pending_document_ids(engine, seat=seat) == set()
    unchanged = make_docs(engine, 5)
    _close_lost(engine, guard, seat, unchanged)
    assert batch_api.pending_document_ids(engine, seat=seat) == {d.id for d in unchanged}
    replacement = FakeOpenAI()
    report = submit(engine, "openai", replacement, make_docs_reload(engine, docs), guard, seat)
    assert (report.status, report.documents, len(replacement.created)) == ("submitted", 6, 1)
    assert submit(engine, "openai", FakeOpenAI(), unchanged, guard, seat).status == "idle"


def test_a_lost_paid_result_does_not_hold_documents_under_a_changed_annotation_contract(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#258 P1: the hold is scoped to the annotation contract the request was paid under: a
    changed seat revision (cell identity), prompt template or schema version is a new cell,
    so the same documents are eligible for it."""
    import mi.annotation.prompts as prompts

    guard, seat = guard_for(engine), seat_name()
    docs = make_docs(engine, 5)
    job_id = _close_lost(engine, guard, seat, docs)
    submitted = batch_api._storage_seat(
        batch_api._job_meta(job_row(engine, job_id))["storage_seat"]
    )
    held = {doc.id for doc in docs}
    assert batch_api.pending_document_ids(engine, seat=seat, storage_seat=submitted) == held
    revised_seat = replace(submitted, options={**submitted.options, "max_output_tokens": 1234})
    assert batch_api.pending_document_ids(engine, seat=seat, storage_seat=revised_seat) == set()
    # The contract a new request would be sent under (Q11a: the runner's current one).
    current = prompts.CURRENT_ANNOTATION_CONTRACT
    with monkeypatch.context() as patch:
        patch.setattr(
            prompts,
            "CURRENT_ANNOTATION_CONTRACT",
            replace(current, schema_version="annotation-v999"),
        )
        assert batch_api.pending_document_ids(engine, seat=seat) == set()
    with monkeypatch.context() as patch:
        patch.setattr(
            prompts,
            "CURRENT_ANNOTATION_CONTRACT",
            replace(current, prompt=current.prompt + "\nA new template.\n"),
        )
        assert batch_api.pending_document_ids(engine, seat=seat) == set()
    assert batch_api.pending_document_ids(engine, seat=seat) == held


def test_a_corrupt_result_checkpoint_is_redownloaded_from_the_provider(
    engine: Engine, api_root: Path
) -> None:
    """Carried P2: after a transient input-restore failure, a malformed result checkpoint left
    the job ``ended`` with nothing ingested even once the provider and the request lines were
    available again. A checkpoint that cannot be decoded is discarded and the results are
    downloaded again with the job's credentials, then ingested once."""
    fake, guard = FakeOpenAI(), guard_for(engine)
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard).job_id
    path = api_root / job_row(engine, job_id).request_lines_path
    original = path.read_bytes()
    path.unlink()
    fake.status = "completed"
    fake.status_overrides["/v1/files/file-in-1/content"] = 503
    first = poll(engine, fake, guard, job_id)
    assert first.status == "ended" and "503" in first.error
    (snapshot,) = [
        candidate
        for candidate in path.parent.glob(path.name + ".result-*.json")
        if "output_text" in candidate.read_text()
    ]
    snapshot.write_text("{")
    path.write_bytes(original)
    del fake.status_overrides["/v1/files/file-in-1/content"]
    fake.calls.clear()
    retried = poll(engine, fake, guard, job_id)
    assert (retried.status, retried.succeeded) == ("ingested", 1), retried.error
    assert ("GET", "/v1/files/file-out-1/content") in fake.calls
    assert json.loads(snapshot.read_text())["rows"]  # the checkpoint was rewritten intact
    (settle,) = [row for row in ledger(engine, job_id) if row.entry == "settle"]
    assert settle.usd == OPENAI_REQUEST_USD
    again = poll(engine, fake, guard, job_id)
    assert again.status == "ingested" and again.succeeded == 0


@pytest.mark.parametrize("corrupt", ["[]", '{"observed_at": "x", "rows": {}}', "\udcff"])
def test_any_undecodable_result_checkpoint_falls_back_to_a_download(
    engine: Engine, api_root: Path, corrupt: str
) -> None:
    fake, guard = FakeOpenAI(), guard_for(engine)
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard).job_id
    path = api_root / job_row(engine, job_id).request_lines_path
    fake.status = "completed"
    fake.status_overrides["/v1/files/file-in-1/content"] = 503
    original = path.read_bytes()
    path.unlink()
    assert poll(engine, fake, guard, job_id).status == "ended"
    for snapshot in path.parent.glob(path.name + ".result-*.json"):
        snapshot.write_bytes(corrupt.encode("utf-8", errors="surrogateescape"))
    path.write_bytes(original)
    del fake.status_overrides["/v1/files/file-in-1/content"]
    retried = poll(engine, fake, guard, job_id)
    assert (retried.status, retried.succeeded) == ("ingested", 1), retried.error


# --- Q9d contracts shared with sync delivery ---------------------------------------------------


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_api_seats_of_openai_and_anthropic_accept_batch_delivery(provider: str) -> None:
    from mi.annotation.panel import PanelConfig, PanelConfigError

    model = PROVIDERS[provider][0]
    raw = {"provider": provider, "model": model, "cli_mode": "api", "delivery": "batch"}
    seat = PanelConfig.from_yaml(yaml_dump({"seats": {"bulk": raw}})).seat("bulk")
    assert (seat.delivery, seat.mode, seat.is_api) == ("batch", "off", True)
    with pytest.raises(PanelConfigError, match="has no Batch API"):
        PanelConfig.from_yaml(
            yaml_dump({"seats": {"ds": {**raw, "provider": "deepseek", "model": "deepseek-flash"}}})
        )


def yaml_dump(data: Any) -> str:
    import yaml

    return yaml.safe_dump(data)


def test_batch_call_log_references_documents_without_copying_them(
    engine: Engine, api_root: Path
) -> None:
    """The call log keeps references, never document copies (docs/llm-call-log.md): each
    rendered block of the archived request line is replaced by its reference, the exact line
    is identified by its hash (it stays in the job's guarded request-lines file), and the call
    index row carries the provider batch id, the request id and tokens by kind."""
    fake, guard = FakeOpenAI(), guard_for(engine)
    docs = make_docs(engine, 5)
    job_id = submit(engine, "openai", fake, docs, guard).job_id
    fake.status = "completed"
    assert poll(engine, fake, guard, job_id).succeeded == 1
    (req,) = requests_of(engine, job_id)
    (record,) = call_log_records_for(job_id)
    blob = json.dumps(record)
    assert not any(doc.clean_text in blob for doc in docs)
    assert "<<<BEGIN_DOCUMENT" not in blob
    line = record["request"]["line"]
    assert line["custom_id"] == req.custom_id and "withheld" not in line
    assert json.dumps(line).count("<<<DOCUMENT_REF") == 5
    (exact,) = fake.lines
    assert record["request"]["line_sha256"] == sha256_hex(canonical_json(exact))
    assert record["request"]["request_lines_path"] == job_row(engine, job_id).request_lines_path
    stored = [
        json.loads(raw)
        for raw in (api_root / record["request"]["request_lines_path"]).read_text().splitlines()
    ]
    assert stored == [exact]  # the exact line, documents included, under the guarded root
    refs = record["documents"]
    assert [ref["id"] for ref in refs] == [str(doc.id) for doc in docs]
    assert all(set(ref) == {"id", "content_version", "text_sha256", "block_sha256"} for ref in refs)
    assert record["seat_revision"] and record["batch_job_id"] == str(job_id)
    with Session(engine) as session:
        row = session.get(LLMCall, req.call_id)
        assert row is not None
        assert (row.delivery, row.mode, row.provider_batch_id, row.request_id) == (
            "batch",
            "api",
            fake.id,
            str(req.id),
        )
        assert [ref["id"] for ref in row.document_refs] == [str(doc.id) for doc in docs]
        assert (row.input_tokens, row.cache_read_tokens, row.output_tokens) == (600, 400, 300)
        assert row.reasoning_tokens == 100 and row.usd == OPENAI_REQUEST_USD
        assert row.price_version == load_price_table().version and row.status == "OK"
        assert row.latency_ms is not None and row.reasoning_settings


def test_referenced_line_withholds_a_line_whose_documents_cannot_be_referenced() -> None:
    refs = [{"id": "doc-1", "content_version": 1, "text_sha256": "a" * 64}]
    line = {"custom_id": "x-0000", "params": {"messages": [{"content": "<<<BEGIN_DOCUMENT id="}]}}
    assert batch_api.referenced_line(line, refs) == {
        "custom_id": "x-0000",
        "withheld": batch_api.WITHHELD_LINE,
    }


def test_batch_reservations_hold_their_request_and_documents_before_submission(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each request line is reserved before anything is sent, with its call id, request id and
    document references (what the weekly document cap and selection holds read), after the
    account's archived billing stops were recovered (the stop covers the whole provider)."""
    recovered: list[str] = []
    real_recover = SpendGuard.recover_account

    def spy(self: SpendGuard, account: str) -> None:
        recovered.append(account)
        real_recover(self, account)

    monkeypatch.setattr(SpendGuard, "recover_account", spy)
    seen: list[list[LLMCostLedger]] = []
    fake, seat = FakeOpenAI(), seat_name()

    def before(request: httpx.Request) -> None:
        if not seen:
            with Session(engine) as session:
                seen.append(
                    list(session.scalars(select(LLMCostLedger).where(LLMCostLedger.seat == seat)))
                )

    fake.before = before
    docs = make_docs(engine, 30)
    job_id = submit(engine, "openai", fake, docs, guard_for(engine), seat=seat).job_id
    assert recovered == ["openai"]
    requests = {req.id: req for req in requests_of(engine, job_id)}
    (reserves,) = seen
    assert len(reserves) == 2 and all(r.entry == "reserve" for r in reserves)
    for row in reserves:
        req = requests[row.batch_request_id]
        assert (row.delivery, row.request_id, row.call_id) == ("batch", str(req.id), req.call_id)
        assert [ref["id"] for ref in row.document_refs] == [str(d) for d in req.document_ids]
        assert all(ref["content_version"] == 1 and ref["text_sha256"] for ref in row.document_refs)


def test_a_billing_stop_covers_sync_and_batch_delivery_of_the_provider(
    engine: Engine, api_root: Path
) -> None:
    """Owner decision: a monthly billing stop covers the whole first-party provider. A stop
    written by any route (here, as a sync call writes it) refuses a batch submission before any
    request, and a billing error a batch reports stops sync calls of every seat."""
    guard = guard_for(engine)
    guard.block("openai", "openai: HTTP 429: insufficient_quota (a sync call)")
    blocked = FakeOpenAI()
    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, "openai", blocked, make_docs(engine, 5), guard)
    assert blocked.calls == []
    guard.unblock("openai", "owner topped up")

    fake = FakeOpenAI()
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard).job_id
    (req,) = requests_of(engine, job_id)
    fake.status = "completed"
    fake.request_counts = {"total": 1, "completed": 0, "failed": 1}
    fake.row_overrides[req.custom_id] = {
        "custom_id": req.custom_id,
        "error": {"code": "insufficient_quota", "message": "billing exhausted"},
    }
    assert poll(engine, fake, guard, job_id).errored == 1
    assert account(guard, "openai").blocked
    with pytest.raises(BudgetExceeded, match="blocked for"):
        guard.reserve(
            account="openai",
            provider="openai",
            model="gpt-6.2-sol",
            estimate=TokenUsage(output=10),
            seat="another-sync-seat",
        )
    # Anthropic is its own provider account: unaffected.
    assert not account(guard, "anthropic").blocked


def test_polling_is_light_work_that_runs_outside_the_night_window(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.ops import window

    fake, guard = FakeOpenAI(), guard_for(engine)
    job_id = submit(engine, "openai", fake, make_docs(engine, 5), guard).job_id
    monkeypatch.setattr(window, "utc_now", lambda: datetime(2026, 11, 15, 12, tzinfo=UTC))
    assert not window.allowed()
    fake.status = "completed"
    done = poll(engine, fake, guard, job_id)
    assert (done.status, done.succeeded) == ("ingested", 1)
    # Submitting new work is heavy and still waits for the night.
    with pytest.raises(WindowClosed):
        submit(engine, "openai", FakeOpenAI(), make_docs(engine, 5), guard)


_STOP_POSTS = {
    "openai-upload": ("openai", "/v1/files"),
    "openai-create": ("openai", "/v1/batches"),
    "anthropic-create": ("anthropic", "/v1/messages/batches"),
}


def _billing_refusal(provider: str) -> httpx.Response:
    if provider == "anthropic":
        error = {"type": "billing_error", "message": "Your credit balance is too low"}
        return httpx.Response(400, json={"type": "error", "error": error})
    error = {"code": "insufficient_quota", "message": "You exceeded your current quota."}
    return httpx.Response(429, json={"error": error})


def _account_marks(engine: Engine, account: str) -> list[str]:
    with Session(engine) as session:
        return list(
            session.scalars(
                select(LLMCostLedger.entry)
                .where(
                    LLMCostLedger.account == account,
                    LLMCostLedger.entry.in_(("block", "unblock")),
                )
                .order_by(LLMCostLedger.created_at, LLMCostLedger.id)
            )
        )


def _sync_call(engine: Engine, provider: str, seat: str) -> list[httpx.Request]:
    """A sync call of another seat on the provider's account; returns what it sent."""
    from mi.llm import types as llm_types
    from mi.llm.providers import AnthropicAPI, OpenAIAPI

    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500, json={"error": {"message": "must not be sent"}})

    api_cls = {"openai": OpenAIAPI, "anthropic": AnthropicAPI}[provider]
    route = api_cls(PROVIDERS[provider][0], transport=httpx.MockTransport(handler))
    with (
        call_context(engine=engine, seat=seat, run_id=f"run-{seat}"),
        pytest.raises(BudgetExceeded, match="blocked"),
    ):
        route.complete(
            "t",
            "Classify.",
            {"type": "object"},
            [llm_types.Document("doc-1", "Fed holds rates at 4.25%.")],
        )
    return sent


@pytest.mark.parametrize("sync_first", [False, True], ids=["batch-first", "sync-first"])
@pytest.mark.parametrize("stopped_at", list(_STOP_POSTS))
def test_a_batch_create_billing_stop_whose_block_failed_stops_the_whole_provider(
    engine: Engine,
    api_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    stopped_at: str,
    sync_first: bool,
) -> None:
    """fix-r1 (GPT Sol P1, advisor ruling): the provider refused a batch upload or create with a
    billing error and the account block could not be written. The create path kept no record
    of the stop, account recovery and the dispatch check read only sync archives, and the
    stuck job (attempt marked) was only ever adopted, so the next batch create on the account
    reserved and sent. The create now notes the stop beside the job's request lines before
    the block: the dispatch check refuses on it, the next paid call of either delivery writes
    it once and is refused before dispatch, and recovery releases the stuck job."""
    from sqlalchemy.exc import OperationalError

    provider, stop_path = _STOP_POSTS[stopped_at]
    guard = SpendGuard(engine)  # the real clock: a sync call's guard shares the month
    stopped = PROVIDERS[provider][1]()

    def refuse(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == stop_path:
            stopped.calls.append((request.method, request.url.path))
            return _billing_refusal(provider)
        return stopped(request)

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("block", {}, Exception("block: server closed the connection"))

    seat = seat_name()
    with monkeypatch.context() as patch:
        # The database writes no block while the submission runs: neither the refusal's own nor
        # the one an upload's release writes first (fix-r3), so its release is refused.
        patch.setattr(SpendGuard, "block", unavailable)
        patch.setattr(SpendGuard, "recover_batch_stop", unavailable)
        with pytest.raises(OperationalError, match="server closed the connection"):
            submit(engine, provider, refuse, make_docs(engine, 5), guard, seat)
    assert ("POST", stop_path) in stopped.calls
    job_id = only_job(engine, seat)
    stuck = job_row(engine, job_id)
    assert stuck.status == "prepared" and stuck.provider_batch_id is None
    assert batch_api._job_meta(stuck).get("submit_attempted_at")
    assert len(open_reservations(ledger(engine, job_id))) == 1
    assert _account_marks(engine, provider) == []  # the stop: noted beside the lines only

    # A send that reserved before the stop was noted is refused at the dispatch check.
    with pytest.raises(BudgetExceeded, match="blocked for"), guard.paid_dispatch(provider):
        pytest.fail("dispatched past a noted billing stop")

    def next_batch() -> None:
        fresh = PROVIDERS[provider][1]()
        with pytest.raises(BudgetExceeded, match="blocked for"):
            submit(engine, provider, fresh, make_docs(engine, 5), guard)
        assert fresh.calls == []  # refused before any upload or create

    def next_sync() -> None:
        assert _sync_call(engine, provider, f"sync-{seat}") == []

    for route in (next_sync, next_batch) if sync_first else (next_batch, next_sync):
        route()
        assert _account_marks(engine, provider) == ["block"]  # written once, by the first
    with Session(engine) as session:
        block = session.scalars(
            select(LLMCostLedger).where(
                LLMCostLedger.account == provider, LLMCostLedger.entry == "block"
            )
        ).one()
    assert block.period_month == period_month(guard.now())
    assert "recovered from the batch create note" in (block.reason or "")

    # The stuck job is released without waiting for the reconcile grace: the provider refused it.
    outcomes = batch_api.resume_prepared_jobs(
        engine, job_id=job_id, transport=httpx.MockTransport(stopped), guard=guard
    )
    assert outcomes == (f"{job_id}:released:billing_stop",)
    assert job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []
    assert _account_marks(engine, provider) == ["block"]


def test_a_billing_stop_note_that_cannot_be_written_never_keeps_the_block_from_being_written(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fix-r1: the note is only the fallback for a failed block. A note that cannot be written
    (a full disk) never keeps the block itself from being written: the create is refused for
    billing, the account blocked and the job released as before the note existed."""
    from mi.llm.types import BillingExhausted

    def disk_full(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(batch_api, "note_batch_stop", disk_full)
    stopped, seat = FakeOpenAI(), seat_name()

    def refuse(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/batches":
            return _billing_refusal("openai")
        return stopped(request)

    guard = guard_for(engine)
    with pytest.raises(BillingExhausted, match="billing/quota exhausted"):
        submit(engine, "openai", refuse, make_docs(engine, 5), guard, seat)
    job_id = only_job(engine, seat)
    assert job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []
    assert _account_marks(engine, "openai") == ["block"] and account(guard, "openai").blocked


# --- fix-r2: billing stops and unsent jobs across every batch create boundary -----------------


def _unmount_root(patch: pytest.MonkeyPatch, *, after: int = 0) -> None:
    """Make the guarded data root that ``mi.llm.spend`` keeps batch stop notes under unavailable
    after ``after`` more uses, as ``check_data_root`` reports an unmounted or read-only volume
    (``DataRootError``, not ``OSError``)."""
    from mi.core.guard import DataRootError
    from mi.llm import spend

    real_root, uses = spend.data_root, itertools.count()

    def guarded_root() -> Path:
        if next(uses) >= after:
            raise DataRootError("'/Volumes/mi-archive' is mounted read-only")
        return real_root()

    patch.setattr(spend, "data_root", guarded_root)


@pytest.mark.parametrize("unavailable_for", ["the-note", "the-blocked-mark"])
def test_a_billing_stop_note_on_an_unavailable_data_root_never_skips_the_block_or_release(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, unavailable_for: str
) -> None:
    """fix-r2 (GPT Sol P1 3, Gemini P1 3): the stop note lives under the guarded data root (ARCHIVE)
    and the ledger in PostgreSQL (mi-fast). With the root unmounted or read-only as the
    refusal arrived, the note write raised ``DataRootError``, which the note's handler did not
    catch: it escaped before the account block was written (no note, no block: a sibling create
    went through), or, on the rewrite marking the note blocked, instead of the billing error
    (the rejected job kept its reservations). Any note failure is now logged; the block is
    written, the billing error raised and the job released."""
    from mi.llm.types import BillingExhausted

    guard, seat, fake = guard_for(engine), seat_name(), FakeOpenAI()
    with monkeypatch.context() as patch:

        def refuse(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/v1/batches":
                # The volume goes away as the provider refuses the create for billing.
                _unmount_root(patch, after=int(unavailable_for != "the-note"))
                return _billing_refusal("openai")
            return fake(request)

        with pytest.raises(BillingExhausted, match="billing/quota exhausted"):
            submit(engine, "openai", refuse, make_docs(engine, 5), guard, seat)
    job_id = only_job(engine, seat)
    note = batch_api.read_batch_stop_note(job_row(engine, job_id).request_lines_path)
    if unavailable_for == "the-note":
        assert note is None  # the root refused the note itself
    else:
        assert note is not None and note["blocked"] is False  # it refused the blocked mark
    assert job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []
    assert _account_marks(engine, "openai") == ["block"] and account(guard, "openai").blocked
    sibling = FakeOpenAI()
    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, "openai", sibling, make_docs(engine, 5), guard)
    assert sibling.calls == []


def test_a_billing_stop_note_on_an_unavailable_data_root_refuses_as_a_budget_error(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fix-r2 (GPT Sol P1 3): reading a prepared job's stop note while the guarded data root is
    unavailable raised a bare ``DataRootError`` from account recovery, the dispatch check and
    batch recovery (crashing the recovery loop). It may hide a stop, so it refuses like any
    other unreadable note: ``BudgetExceeded`` for a paid call, a per-job recovery error."""
    from sqlalchemy.exc import OperationalError

    guard, seat = guard_for(engine), seat_name()
    stopped = FakeOpenAI()

    def refuse(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/batches":
            return _billing_refusal("openai")
        return stopped(request)

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("block", {}, Exception("block: server closed the connection"))

    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "block", unavailable)
        with pytest.raises(OperationalError, match="server closed the connection"):
            submit(engine, "openai", refuse, make_docs(engine, 5), guard, seat)
    job_id = only_job(engine, seat)
    assert job_row(engine, job_id).status == "prepared"  # the stop: noted beside the lines only

    with monkeypatch.context() as patch:
        _unmount_root(patch)
        with pytest.raises(BudgetExceeded, match="cannot be read"):
            guard.recover_account("openai")
        with pytest.raises(BudgetExceeded, match="cannot be read"), guard.paid_dispatch("openai"):
            pytest.fail("dispatched past an unreadable billing stop note")
        (outcome,) = batch_api.resume_prepared_jobs(
            engine, job_id=job_id, transport=httpx.MockTransport(stopped), guard=guard
        )
        assert outcome.startswith(f"{job_id}:error:ProviderError") and "cannot be read" in outcome
    assert job_row(engine, job_id).status == "prepared"
    assert len(open_reservations(ledger(engine, job_id))) == 1  # held until the note is read


def _dispatch_lock_fails_on_exit(fault: BaseException) -> Any:
    """``SpendGuard.paid_dispatch`` that fails with ``fault`` as it is left, after the create was
    answered: its read-only transaction cannot commit (the connection dropped), or the night
    window's WindowExpired arrives."""
    from contextlib import contextmanager

    paid_dispatch = SpendGuard.paid_dispatch

    @contextmanager
    def dispatch(self: SpendGuard, account: str, *args: Any, **kwargs: Any) -> Any:
        with paid_dispatch(self, account, *args, **kwargs):
            yield
            raise fault

    return dispatch


@pytest.mark.parametrize("answer", ["billing-refusal", "accepted"])
@pytest.mark.parametrize("fault", ["lock-exit", "window-expired"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_create_answer_survives_a_failure_leaving_the_dispatch_lock(
    engine: Engine,
    api_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    fault: str,
    answer: str,
) -> None:
    """fix-r2 (GPT Sol P1 2, Gemini P1 2): both adapters classified the create's answer only after
    leaving the dispatch lock. A failure there (the lock's transaction failing to commit as the
    connection dropped, or the night window's WindowExpired) discarded an answer that had
    arrived: a billing refusal was neither noted nor blocked (a sibling create and a sync call
    reached the provider), and an accepted batch lost its id. The answer is kept the moment
    ``post()`` returns and classified as usual; an interrupt waits for that bookkeeping, then
    stops the worker."""
    from sqlalchemy.exc import OperationalError

    from mi.llm.types import BillingExhausted
    from mi.ops.window import WindowExpired

    guard, seat = SpendGuard(engine), seat_name()  # the real clock: a sync call shares the month
    fake = PROVIDERS[provider][1]()
    create_path = _STOP_POSTS[f"{provider}-create"][1]
    received: list[int] = []

    def provider_side(request: httpx.Request) -> httpx.Response:
        if answer == "billing-refusal" and (request.method, request.url.path) == (
            "POST",
            create_path,
        ):
            fake.calls.append((request.method, request.url.path))
            response = _billing_refusal(provider)
        else:
            response = fake(request)
        if (request.method, request.url.path) == ("POST", create_path):
            received.append(response.status_code)
        return response

    error: BaseException = (
        OperationalError("COMMIT", {}, Exception("dispatch lock: server closed the connection"))
        if fault == "lock-exit"
        else WindowExpired()
    )
    expected: type[BaseException] = WindowExpired if fault == "window-expired" else Exception
    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "paid_dispatch", _dispatch_lock_fails_on_exit(error))
        if answer == "accepted" and fault == "lock-exit":
            report = submit(engine, provider, provider_side, make_docs(engine, 5), guard, seat)
            assert report.provider_batch_id == fake.id
        else:
            if answer == "billing-refusal" and fault == "lock-exit":
                expected = BillingExhausted
            with pytest.raises(expected) as caught:
                submit(engine, provider, provider_side, make_docs(engine, 5), guard, seat)
            assert type(caught.value) is expected
    assert len(received) == 1  # one create, answered before the lock was left
    job = job_row(engine, only_job(engine, seat))
    if answer == "accepted":
        assert (job.status, job.provider_batch_id) == ("submitted", fake.id)
        assert type(error).__name__ in batch_api._job_meta(job)["dispatch_error"]
        assert len(open_reservations(ledger(engine, job.id))) == 1  # held until ingested
        return
    assert received == [429 if provider == "openai" else 400]
    note = batch_api.read_batch_stop_note(job.request_lines_path)
    assert note is not None and note["blocked"] is True
    assert _account_marks(engine, provider) == ["block"]
    assert job.status == "failed" and open_reservations(ledger(engine, job.id)) == []
    sibling = PROVIDERS[provider][1]()
    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, provider, sibling, make_docs(engine, 5), guard)
    assert sibling.calls == []
    assert _sync_call(engine, provider, f"sync-{seat}") == []


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_an_interrupt_while_a_billing_stop_is_noted_still_writes_the_stop(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """fix-r2 (Gemini P1 2): WindowExpired arriving before the billing stop note was written
    stopped the create with neither the note nor the account block: nothing recorded the stop.
    An interrupted stop is finished in the reserved recovery time (noted, blocked, the note
    marked), then the interrupt stops the worker; recovery releases the refused job."""
    from mi.ops.window import WindowExpired

    guard, seat = guard_for(engine), seat_name()
    stopped = PROVIDERS[provider][1]()
    create_path = _STOP_POSTS[f"{provider}-create"][1]

    def refuse(request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) == ("POST", create_path):
            stopped.calls.append((request.method, request.url.path))
            return _billing_refusal(provider)
        return stopped(request)

    real_note = batch_api.note_batch_stop
    interrupted: list[bool] = []

    def note_interrupted(*args: Any, **kwargs: Any) -> None:
        if not interrupted:
            interrupted.append(True)
            raise WindowExpired()
        real_note(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(batch_api, "note_batch_stop", note_interrupted)
        with pytest.raises(WindowExpired):
            submit(engine, provider, refuse, make_docs(engine, 5), guard, seat)
    assert interrupted and stopped.calls.count(("POST", create_path)) == 1
    job_id = only_job(engine, seat)
    note = batch_api.read_batch_stop_note(job_row(engine, job_id).request_lines_path)
    assert note is not None and note["blocked"] is True
    assert _account_marks(engine, provider) == ["block"] and account(guard, provider).blocked
    sibling = PROVIDERS[provider][1]()
    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, provider, sibling, make_docs(engine, 5), guard)
    assert sibling.calls == []
    assert batch_api.resume_prepared_jobs(
        engine, job_id=job_id, transport=httpx.MockTransport(stopped), guard=guard
    ) == (f"{job_id}:released:billing_stop",)
    assert open_reservations(ledger(engine, job_id)) == []
    assert _account_marks(engine, provider) == ["block"]


@pytest.mark.parametrize("fault", ["WindowExpired", "OperationalError"])
@pytest.mark.parametrize("where", ["entering_the_lock", "while_the_lock_checks_stop_notes"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_create_stopped_before_it_is_sent_releases_the_job(
    engine: Engine,
    api_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    where: str,
    fault: str,
) -> None:
    """fix-r2 (Gemini P1 2, probe 2c): an interrupt or a database failure as the create entered
    the dispatch lock, or while the lock checked the account's billing stops, stopped a create
    that was never sent; no handler released it, so the job stayed prepared with its attempt
    marked: Anthropic recovery reported it ``unknown`` forever with its reservations and
    documents held. Such a create is released at $0 with its attempt cleared (in the reserved
    recovery time for an interrupt), as an unsent sync call is, and the fault still propagates."""
    from sqlalchemy.exc import OperationalError

    from mi.llm import spend
    from mi.ops.window import WindowExpired

    def stop(*args: Any, **kwargs: Any) -> Any:
        if fault == "WindowExpired":
            raise WindowExpired()
        raise OperationalError(
            "SELECT", {}, Exception("dispatch lock: server closed the connection")
        )

    guard, seat, fake = guard_for(engine), seat_name(), PROVIDERS[provider][1]()
    docs = make_docs(engine, 5)
    with monkeypatch.context() as patch:
        if where == "entering_the_lock":
            patch.setattr(SpendGuard, "paid_dispatch", stop)
        else:
            patch.setattr(spend, "_require_no_archived_stop", stop)
        with pytest.raises((WindowExpired, OperationalError)) as caught:
            submit(engine, provider, fake, docs, guard, seat)
    assert type(caught.value).__name__ == fault
    assert ("POST", _STOP_POSTS[f"{provider}-create"][1]) not in fake.calls  # never sent
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    assert job.status == "failed" and job.provider_batch_id is None
    assert not batch_api._job_meta(job).get("submit_attempted_at")
    assert f"not sent: {fault}" in (job.error or "")
    rows = ledger(engine, job_id)
    assert open_reservations(rows) == [] and not [r for r in rows if r.entry == "settle"]
    assert batch_api.pending_document_ids(engine, seat=seat) == set()  # back to selection
    assert batch_api.resume_prepared_jobs(engine, job_id=job_id, guard=guard) == ()


def _create_refused_for_billing_unblocked(
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    guard: SpendGuard,
    provider: str,
    seat: str,
    *,
    created: bool,
) -> tuple[Any, uuid.UUID]:
    """A batch create refused for billing whose account block could not be written: the job
    stays prepared with its attempt marked and the stop noted beside its request lines only.
    The refusal is the provider's 4xx, or (``created``) a 503 carrying the same billing error
    after the provider created the batch: an ambiguous outcome, held for adoption."""
    from sqlalchemy.exc import OperationalError

    fake = PROVIDERS[provider][1]()
    create_path = _STOP_POSTS[f"{provider}-create"][1]

    def refuse(request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) != ("POST", create_path):
            return fake(request)
        refusal = _billing_refusal(provider)
        if not created:
            fake.calls.append((request.method, request.url.path))
            return refusal
        fake(request)  # created at the provider; a gateway answers with the billing error
        return httpx.Response(503, content=refusal.content, headers=refusal.headers)

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("block", {}, Exception("block: server closed the connection"))

    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "block", unavailable)
        with pytest.raises(OperationalError, match="server closed the connection"):
            submit(engine, provider, refuse, make_docs(engine, 5), guard, seat)
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    assert job.status == "prepared" and batch_api._job_meta(job).get("submit_attempted_at")
    note = batch_api.read_batch_stop_note(job.request_lines_path)
    assert note is not None and note["status"] == (
        503 if created else _billing_refusal(provider).status_code
    )
    assert note["stage"] == "create"  # fix-r3: what was refused, beside the status
    assert _account_marks(engine, provider) == []  # the stop: noted beside the lines only
    if created and provider == "openai":
        fake.listed = [fake.batch()]  # what a lookup by metadata.mi_job_id finds
    return fake, job_id


@pytest.mark.parametrize(
    ("provider", "refusal", "action"),
    [
        ("openai", "4xx", "cancel"),
        ("openai", "4xx", "confirm-not-submitted"),
        ("anthropic", "4xx", "confirm-not-submitted"),
        ("anthropic", "4xx", "settle-at-estimate"),
        ("openai", "5xx", "cancel"),
        ("openai", "5xx", "adopt"),
        ("anthropic", "5xx", "adopt"),
        ("anthropic", "5xx", "settle-at-estimate"),
    ],
)
def test_cancel_and_adopt_write_the_billing_stop_a_refused_create_noted(
    engine: Engine,
    api_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    refusal: str,
    action: str,
) -> None:
    """fix-r2 (GPT Sol P1 1, Gemini P1 1): account recovery and the dispatch check find a
    create's billing stop note only while its job is prepared, unsubmitted and holds open
    reservations, and only batch recovery wrote it. ``cancel`` (plain, ``--confirm-not-
    submitted``, ``--settle-at-estimate``, or adopting the batch its lookup found) and ``adopt``
    moved the job on without it: the provider-wide stop was lost, so a sibling batch create and
    a sync call reached the provider, and ``--settle-at-estimate`` charged $0.099507 for a create
    the provider had refused with HTTP 400. Each writes the noted stop first, once; a refusal of
    the request itself (4xx) is released as never submitted, never charged."""
    guard, seat = SpendGuard(engine), seat_name()  # the real clock: a sync call shares the month
    fake, job_id = _create_refused_for_billing_unblocked(
        engine, monkeypatch, guard, provider, seat, created=refusal == "5xx"
    )
    transport = httpx.MockTransport(fake)
    if action == "adopt":
        result = batch_api.adopt_batch(engine, job_id, fake.id, transport=transport, guard=guard)
    elif action == "settle-at-estimate":
        later = batch_api._now() + timedelta(hours=25)  # past the unidentified create's window
        monkeypatch.setattr(batch_api, "_now", lambda: later)
        result = batch_api.cancel_batch(
            engine, job_id, transport=transport, guard=guard, settle_at_estimate=True
        )
    else:
        result = batch_api.cancel_batch(
            engine,
            job_id,
            transport=transport,
            guard=guard,
            confirm_not_submitted=action == "confirm-not-submitted",
        )

    assert _account_marks(engine, provider) == ["block"]  # written once, before the job moved on
    with Session(engine) as session:
        block = session.scalars(
            select(LLMCostLedger).where(
                LLMCostLedger.account == provider, LLMCostLedger.entry == "block"
            )
        ).one()
    assert "recovered from the batch create note" in (block.reason or "")
    assert block.period_month == period_month(guard.now())
    job = job_row(engine, job_id)
    rows = ledger(engine, job_id)
    charged = [r for r in rows if r.entry == "settle"]
    if refusal == "4xx":
        assert result == "cancelled" and job.status == "cancelled"
        assert open_reservations(rows) == [] and charged == []  # never submitted: never charged
    elif action == "settle-at-estimate":
        assert result == "settled_at_estimate"  # possibly created: charged, conservatively
        assert sum((r.usd for r in charged), Decimal(0)) == sum(
            (r.usd for r in rows if r.entry == "reserve"), Decimal(0)
        )
    else:
        assert result.startswith("adopted" if action == "adopt" else "cancelling")
        assert (job.status, job.provider_batch_id) == ("submitted", fake.id)

    sibling = PROVIDERS[provider][1]()
    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, provider, sibling, make_docs(engine, 5), guard)
    assert sibling.calls == []
    assert _sync_call(engine, provider, f"sync-{seat}") == []
    assert _account_marks(engine, provider) == ["block"]


@pytest.mark.parametrize(
    ("unbilled", "then"),
    [
        ("refused-at-dispatch", "recovery"),
        ("refused-at-dispatch", "settle-at-estimate"),
        ("rejected-by-provider", "recovery"),
        ("rejected-by-provider", "settle-at-estimate"),
        ("never-attempted", "settle-at-estimate"),
    ],
)
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_submission_that_was_never_billed_is_never_charged_when_its_release_fails(
    engine: Engine,
    api_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    unbilled: str,
    then: str,
) -> None:
    """fix-r2 (GPT Sol P1 4): the account was blocked after the job reserved, so the dispatch
    check refused the create before anything was sent (or the provider rejected it with a 4xx),
    and the release that followed could not be written. The job stayed prepared with its attempt
    marked: recovery held it as possibly submitted (``unknown``) and, after the completion
    window, ``cancel --settle-at-estimate`` charged $0.099507 for work that never reached the
    provider. The outcome is now noted beside the request lines before the release (as a sync
    call notes ``released`` in its archive): recovery releases the job from the note, and
    estimate settlement releases, never charges, a job that provably never reached the provider
    (also one whose submission was never even attempted)."""
    from contextlib import contextmanager

    from sqlalchemy.exc import OperationalError

    guard, seat, fake = guard_for(engine), seat_name(), PROVIDERS[provider][1]()
    create_path = _STOP_POSTS[f"{provider}-create"][1]
    paid_dispatch = SpendGuard.paid_dispatch

    @contextmanager
    def blocked_after_reserving(self: SpendGuard, account: str, *args: Any, **kwargs: Any) -> Any:
        self.block(account, "billing stop committed after the job reserved")
        with paid_dispatch(self, account, *args, **kwargs):
            yield

    def rejecting(request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) == ("POST", create_path):
            fake.calls.append((request.method, request.url.path))
            return httpx.Response(
                400, json={"error": {"type": "invalid_request_error", "message": "bad"}}
            )
        return fake(request)

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise OperationalError("release", {}, Exception("release: server closed the connection"))

    def crash(*args: Any, **kwargs: Any) -> None:
        raise Crash("killed between reserving and the submission attempt")

    with monkeypatch.context() as patch:
        if unbilled == "never-attempted":
            patch.setattr(batch_api, "_submit_job", crash)
            with pytest.raises(Crash):
                submit(engine, provider, fake, make_docs(engine, 5), guard, seat)
        else:
            if unbilled == "refused-at-dispatch":
                patch.setattr(SpendGuard, "paid_dispatch", blocked_after_reserving)
            patch.setattr(SpendGuard, "release", unavailable)
            with pytest.raises(OperationalError, match="server closed the connection"):
                submit(
                    engine,
                    provider,
                    rejecting if unbilled == "rejected-by-provider" else fake,
                    make_docs(engine, 5),
                    guard,
                    seat,
                )
    sent = [call for call in fake.calls if call == ("POST", create_path)]
    assert len(sent) == (unbilled == "rejected-by-provider")
    job_id = only_job(engine, seat)
    stuck = job_row(engine, job_id)
    assert stuck.status == "prepared" and stuck.provider_batch_id is None
    assert bool(batch_api._job_meta(stuck).get("submit_attempted_at")) == (
        unbilled != "never-attempted"
    )
    (held,) = open_reservations(ledger(engine, job_id))
    later = batch_api._now() + timedelta(days=2)  # past the completion window of any create
    monkeypatch.setattr(batch_api, "_now", lambda: later)

    transport = httpx.MockTransport(fake)
    if then == "recovery":
        assert batch_api.resume_prepared_jobs(
            engine, job_id=job_id, transport=transport, guard=guard
        ) == (f"{job_id}:released:unbilled",)
        assert job_row(engine, job_id).status == "failed"
    status = batch_api.cancel_batch(
        engine, job_id, transport=transport, guard=guard, settle_at_estimate=True
    )
    rows = ledger(engine, job_id)
    charged = [row.usd for row in rows if row.entry == "settle"]
    assert charged == [], (status, held.usd, charged)
    assert open_reservations(rows) == []
    if then == "settle-at-estimate":
        assert status == "cancelled" and job_row(engine, job_id).status == "cancelled"
    assert batch_api.pending_document_ids(engine, seat=seat) == set()


@pytest.mark.parametrize("when", ["upload-in-flight", "upload-answered", "upload-refused"])
def test_an_interrupt_before_the_openai_create_releases_the_unsent_job(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """fix-r2 (Gemini P1 2, the probe 2c boundary on OpenAI): the night window's WindowExpired
    while the input file was uploading, or while its answer was handled, stopped a job whose
    create was never sent. It stayed prepared with its attempt marked: recovery found no batch
    and held it ``unknown``, and after the completion window ``--settle-at-estimate`` would have
    charged it. It is released at $0 like a create stopped at the dispatch lock; a billing
    refusal of the upload is noted and blocked first, in the reserved recovery time."""
    from mi.ops.window import WindowExpired

    guard, seat, fake = guard_for(engine), seat_name(), FakeOpenAI()

    def provider_side(request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) == (
            "POST",
            "/v1/files",
        ) and when != "upload-answered":
            fake.calls.append((request.method, request.url.path))
            if when == "upload-in-flight":
                raise WindowExpired()
            return _billing_refusal("openai")
        return fake(request)

    interrupted: list[str] = []
    real_checked_id, real_note = batch_api.checked_id, batch_api.note_batch_stop

    def file_id_interrupted(value: Any, what: str) -> str:
        if what == "file id" and not interrupted:
            interrupted.append(what)
            raise WindowExpired()
        return real_checked_id(value, what)

    def note_interrupted(*args: Any, **kwargs: Any) -> None:
        if not interrupted:
            interrupted.append("billing stop note")
            raise WindowExpired()
        real_note(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(batch_api, "checked_id", file_id_interrupted)
        patch.setattr(batch_api, "note_batch_stop", note_interrupted)
        with pytest.raises(WindowExpired):
            submit(engine, "openai", provider_side, make_docs(engine, 5), guard, seat)
    assert ("POST", "/v1/files") in fake.calls and ("POST", "/v1/batches") not in fake.calls
    assert (
        interrupted
        == {
            "upload-in-flight": [],
            "upload-answered": ["file id"],
            "upload-refused": ["billing stop note"],
        }[when]
    )
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    assert job.status == "failed" and job.provider_batch_id is None
    assert not batch_api._job_meta(job).get("submit_attempted_at")
    assert "not sent: WindowExpired" in (job.error or "")
    rows = ledger(engine, job_id)
    assert open_reservations(rows) == [] and not [r for r in rows if r.entry == "settle"]
    assert batch_api.pending_document_ids(engine, seat=seat) == set()
    if when == "upload-refused":  # the upload's billing stop was finished before the release
        note = batch_api.read_batch_stop_note(job.request_lines_path)
        assert note is not None and note["blocked"] is True
        assert _account_marks(engine, "openai") == ["block"]
    else:
        assert _account_marks(engine, "openai") == []


# --- fix-r3: one submission boundary for billing stops and unsent creates --------------------


def _statement_timeout() -> Exception:
    from sqlalchemy.exc import OperationalError

    return OperationalError(
        "SELECT pg_advisory_xact_lock",
        {},
        Exception("canceling statement due to statement timeout"),
    )


@pytest.mark.parametrize("lock", ["freed-before-the-release", "contended-through-the-release"])
def test_an_interrupted_upload_billing_stop_survives_the_release_of_its_unsent_job(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, lock: str
) -> None:
    """fix-r3 (GPT Sol P1 1, advisor finding 1): OpenAI refused the input upload for billing.
    The stop was noted beside the request lines, then its account block waited for the account's
    exclusive lock (a dispatch in flight on the account holds it shared): the night window's
    WindowExpired landed there, and the retry in the reserved recovery time hit the statement
    timeout. The create was never sent, so the job was released, taking the only record of the
    stop with it: account recovery and the dispatch check read only the notes of prepared jobs
    with open reservations, so a sibling batch create and a sync call reached the provider. Every
    release now writes the job's noted stop first; while it cannot be written, the job is not
    released and its note stays in force."""
    from mi.llm import spend
    from mi.ops.window import WindowExpired

    guard, seat, fake = SpendGuard(engine), seat_name(), FakeOpenAI()  # a sync call's month
    real_lock = spend._lock_for_mark
    faults: list[BaseException] = []

    def contended(session: Session, account: str) -> None:
        if faults:
            raise faults.pop(0)
        real_lock(session, account)

    def provider_side(request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) == ("POST", "/v1/files"):
            fake.calls.append((request.method, request.url.path))
            faults.extend([WindowExpired(), _statement_timeout()])  # the block, then its retry
            if lock == "contended-through-the-release":
                faults.append(_statement_timeout())  # and the stop the release writes first
            return _billing_refusal("openai")
        return fake(request)

    with monkeypatch.context() as patch:
        patch.setattr(spend, "_lock_for_mark", contended)
        with pytest.raises(WindowExpired):
            submit(engine, "openai", provider_side, make_docs(engine, 5), guard, seat)
    assert faults == [] and fake.calls == [("POST", "/v1/files")]  # the create was never sent
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    note = batch_api.read_batch_stop_note(job.request_lines_path)
    assert note is not None and note["status"] == 429
    if lock == "freed-before-the-release":  # the release wrote the stop, then released the job
        assert _account_marks(engine, "openai") == ["block"]
        assert job.status == "failed" and open_reservations(ledger(engine, job_id)) == []
        assert not batch_api._job_meta(job).get("submit_attempted_at")
    else:  # the release was refused: the job is held, its note in force
        assert _account_marks(engine, "openai") == []
        assert job.status == "prepared" and len(open_reservations(ledger(engine, job_id))) == 1
        with pytest.raises(BudgetExceeded, match="blocked for"), guard.paid_dispatch("openai"):
            pytest.fail("dispatched past the noted billing stop")

    # The next paid calls of the provider, batch or sync, write the stop once and send nothing.
    sibling = FakeOpenAI()
    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, "openai", sibling, make_docs(engine, 5), guard)
    assert sibling.calls == []
    assert _sync_call(engine, "openai", f"sync-{seat}") == []
    assert _account_marks(engine, "openai") == ["block"]
    # Recovery releases a job its release had to keep; nothing is ever charged.
    assert batch_api.resume_prepared_jobs(
        engine, job_id=job_id, transport=httpx.MockTransport(fake), guard=guard
    ) == (() if lock == "freed-before-the-release" else (f"{job_id}:released:billing_stop",))
    rows = ledger(engine, job_id)
    assert open_reservations(rows) == [] and not [r for r in rows if r.entry == "settle"]
    assert _account_marks(engine, "openai") == ["block"]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_every_release_of_an_attempted_job_writes_its_noted_billing_stop_first(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """fix-r3 (advisor invariant 1: stop evidence survives every transition). A create refused for
    billing whose account block failed leaves the stop noted beside the request lines of a
    prepared job, found by account recovery and the dispatch check only while the job holds open
    reservations. The callers that release such a job each wrote the stop first, and one that did
    not (the interrupted upload) lost it. The single exit every release takes now writes it, for
    any caller: a release whose stop cannot be written (the note unreadable while the account is
    not stopped, the block failing) is refused and the job keeps its reservations and note."""
    from sqlalchemy.exc import OperationalError

    guard, seat = SpendGuard(engine), seat_name()  # the real clock: a sync call shares the month
    _fake, job_id = _create_refused_for_billing_unblocked(
        engine, monkeypatch, guard, provider, seat, created=False
    )

    def release() -> None:
        batch_api._release_job(
            engine,
            job_id,
            guard,
            "released by a caller that never read the job's notes",
            status="failed",
            clear_submit_attempt=True,
        )

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise OperationalError("block", {}, Exception("block: server closed the connection"))

    with monkeypatch.context() as patch:
        _unmount_root(patch)
        with pytest.raises(ProviderError, match="billing stop note cannot be read"):
            release()
    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "recover_batch_stop", unavailable)
        with pytest.raises(OperationalError, match="server closed the connection"):
            release()
    job = job_row(engine, job_id)
    assert job.status == "prepared" and batch_api._job_meta(job).get("submit_attempted_at")
    assert len(open_reservations(ledger(engine, job_id))) == 1
    assert _account_marks(engine, provider) == []
    with pytest.raises(BudgetExceeded, match="blocked for"), guard.paid_dispatch(provider):
        pytest.fail("dispatched past the noted billing stop")

    release()
    assert _account_marks(engine, provider) == ["block"]  # written before the release
    job = job_row(engine, job_id)
    assert job.status == "failed" and not batch_api._job_meta(job).get("submit_attempted_at")
    rows = ledger(engine, job_id)
    assert open_reservations(rows) == [] and not [r for r in rows if r.entry == "settle"]
    sibling = PROVIDERS[provider][1]()
    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, provider, sibling, make_docs(engine, 5), guard)
    assert sibling.calls == []
    assert _sync_call(engine, provider, f"sync-{seat}") == []
    assert _account_marks(engine, provider) == ["block"]


_UPLOAD_FAILURES = ("read-timeout", "write-timeout", "protocol-error", "5xx", "5xx-billing")


def _failed_upload(failure: str) -> httpx.Response:
    """What OpenAI's input upload (POST /v1/files) ends with: raised, or answered."""
    if failure == "read-timeout":
        raise httpx.ReadTimeout("The read operation timed out")
    if failure == "write-timeout":
        raise httpx.WriteTimeout("The write operation timed out")
    if failure == "protocol-error":
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
    if failure == "5xx":
        return httpx.Response(
            503, json={"error": {"message": "The server is overloaded", "type": "server_error"}}
        )
    if failure == "5xx-billing":  # a gateway answers with the billing error
        refusal = _billing_refusal("openai")
        return httpx.Response(503, content=refusal.content, headers=refusal.headers)
    return httpx.Response(200, text="<html>upload accepted</html>")  # not JSON


@pytest.mark.parametrize("failure", [*_UPLOAD_FAILURES, "malformed-reply"])
def test_an_openai_upload_that_fails_releases_the_unsent_job_and_is_never_charged(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """fix-r3 (GPT Sol P1 2, advisor finding 2): a read or write timeout, a protocol error, a 5xx
    (with or without a billing error) or a malformed reply of OpenAI's input upload
    (POST /v1/files) stopped the submission before its create (POST /v1/batches) was sent. Only
    some of these released the job: the others held it as possibly submitted (``unknown``), the
    batch list could never show it, and after the completion window ``cancel
    --settle-at-estimate`` charged its whole reservation against the monthly budget and the
    seat's weekly cap. Before the create is handed to the HTTP client nothing billable was sent,
    whatever stopped the submission: the job is released at $0 with its attempt cleared, the
    error still propagates, and a billing refusal's stop is written before the release."""
    guard, seat, fake = SpendGuard(engine), seat_name(), FakeOpenAI()  # a sync call's month

    def provider_side(request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) == ("POST", "/v1/files"):
            fake.calls.append((request.method, request.url.path))
            return _failed_upload(failure)
        return fake(request)

    docs = make_docs(engine, 5)
    with pytest.raises(LLMError) as caught:
        submit(engine, "openai", provider_side, docs, guard, seat)
    assert not isinstance(caught.value, batch_api.BatchSubmissionUnknown), caught.value
    assert fake.calls == [("POST", "/v1/files")]  # the create was never sent
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    assert (job.status, job.provider_batch_id) == ("failed", None)
    meta = batch_api._job_meta(job)
    assert not meta.get("submit_attempted_at") and not meta.get("submission_unknown")
    assert "not sent" in (job.error or "")
    rows = ledger(engine, job_id)
    assert open_reservations(rows) == [] and not [r for r in rows if r.entry == "settle"]
    assert batch_api.pending_document_ids(engine, seat=seat) == set()

    # After the completion window, the owner's estimate close finds nothing to charge.
    later = batch_api._now() + timedelta(days=2)
    monkeypatch.setattr(batch_api, "_now", lambda: later)
    batch_api.cancel_batch(
        engine, job_id, transport=httpx.MockTransport(fake), guard=guard, settle_at_estimate=True
    )
    rows = ledger(engine, job_id)
    assert not [r for r in rows if r.entry == "settle"] and open_reservations(rows) == []
    assert fake.calls == [("POST", "/v1/files")]
    if failure != "5xx-billing":
        assert _account_marks(engine, "openai") == []
        return
    note = batch_api.read_batch_stop_note(job.request_lines_path)
    assert note is not None and (note["status"], note["blocked"]) == (503, True)
    assert note["stage"] == "upload"
    assert _account_marks(engine, "openai") == ["block"]
    sibling = FakeOpenAI()
    with pytest.raises(BudgetExceeded, match="blocked for"):
        submit(engine, "openai", sibling, make_docs(engine, 5), guard)
    assert sibling.calls == []
    assert _sync_call(engine, "openai", f"sync-{seat}") == []
    assert _account_marks(engine, "openai") == ["block"]


@pytest.mark.parametrize("release", ["written", "fails"])
@pytest.mark.parametrize("fault", ["WindowExpired", "DataRootError"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_fault_reading_the_request_lines_after_the_attempt_mark_releases_the_job(
    engine: Engine,
    api_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    fault: str,
    release: str,
) -> None:
    """fix-r3 (advisor, Gemini P2 2 folded into finding 2): after the attempt mark committed, the
    request lines were read (resolving the guarded data root runs a ``diskutil`` subprocess)
    outside the handler that releases an unsent create. The night window's WindowExpired or a
    data-root error there left the job prepared with its attempt marked and no note: held as
    possibly submitted, and charged its estimate after the window. Everything after the mark is
    now one control flow: the job is noted unbilled and released at $0 with its attempt cleared,
    and when that release cannot be written, recovery releases it from the note."""
    from sqlalchemy.exc import OperationalError

    from mi.core.guard import DataRootError
    from mi.ops.window import WindowExpired

    guard, seat, fake = guard_for(engine), seat_name(), PROVIDERS[provider][1]()
    read_lines, faulted = batch_api._read_lines, []

    def lines_read_fails_once_attempted(job: LLMBatchJob) -> Any:
        if not faulted and batch_api._job_meta(job_row(engine, job.id)).get("submit_attempted_at"):
            faulted.append(fault)
            if fault == "WindowExpired":
                raise WindowExpired()
            raise DataRootError("'/Volumes/mi-archive' is not mounted")
        return read_lines(job)

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise OperationalError("release", {}, Exception("release: server closed the connection"))

    expected: type[BaseException] = (
        WindowExpired
        if fault == "WindowExpired"
        else OperationalError
        if release == "fails"  # an error's own release failure is raised instead
        else DataRootError
    )
    with monkeypatch.context() as patch:
        patch.setattr(batch_api, "_read_lines", lines_read_fails_once_attempted)
        if release == "fails":
            patch.setattr(SpendGuard, "release", unavailable)
        with pytest.raises(expected):
            submit(engine, provider, fake, make_docs(engine, 5), guard, seat)
    assert faulted == [fault] and fake.calls == []  # nothing was sent
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    unbilled = batch_api._noted_unbilled(job)
    assert unbilled is not None and f"not sent: {fault}" in unbilled
    if release == "fails":
        assert job.status == "prepared" and batch_api._job_meta(job).get("submit_attempted_at")
        assert batch_api.resume_prepared_jobs(
            engine, job_id=job_id, transport=httpx.MockTransport(fake), guard=guard
        ) == (f"{job_id}:released:unbilled",)
        job = job_row(engine, job_id)
    assert job.status == "failed" and not batch_api._job_meta(job).get("submit_attempted_at")
    rows = ledger(engine, job_id)
    assert open_reservations(rows) == [] and not [r for r in rows if r.entry == "settle"]
    assert batch_api.pending_document_ids(engine, seat=seat) == set()


@pytest.mark.parametrize("then", ["recovery", "settle-at-estimate"])
def test_an_upload_billing_refusal_is_released_by_its_stage_whatever_its_status(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, then: str
) -> None:
    """fix-r3 (advisor invariant 2): OpenAI refused the input upload for billing with a 503. The
    database wrote no block, so the release that writes the stop first was refused and the job
    stayed prepared; the unbilled note was kept nowhere either (a full disk, and the database
    refusing the job's row as well). Recovery then
    judged the stop note by its status alone (a 5xx create may have created the batch): it held
    the job as possibly submitted, and after the window ``cancel --settle-at-estimate`` charged
    it. The note now records the stage refused; an upload refusal means the create was never
    sent, so recovery and every form of cancel release the job whatever the status."""
    from sqlalchemy.exc import OperationalError

    guard, seat, fake = guard_for(engine), seat_name(), FakeOpenAI()
    real_write = batch_api.write_private

    def provider_side(request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) == ("POST", "/v1/files"):
            fake.calls.append((request.method, request.url.path))
            return _failed_upload("5xx-billing")
        return fake(request)

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise OperationalError("block", {}, Exception("block: server closed the connection"))

    def disk_full_for_unbilled_notes(root: Path, relpath: str, text_: str, **kw: Any) -> None:
        if relpath.endswith(".unbilled.json"):
            raise OSError(28, "No space left on device")
        real_write(root, relpath, text_, **kw)

    real_set_meta = batch_api._set_meta

    def row_refused_for_unbilled_notes(job: LLMBatchJob, **changes: Any) -> None:
        if "unbilled" in changes:  # the database keeps the note in the job's row no more
            unavailable()
        real_set_meta(job, **changes)

    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "block", unavailable)
        patch.setattr(SpendGuard, "recover_batch_stop", unavailable)
        patch.setattr(batch_api, "write_private", disk_full_for_unbilled_notes)
        patch.setattr(batch_api, "_set_meta", row_refused_for_unbilled_notes)
        with pytest.raises(OperationalError, match="server closed the connection"):
            submit(engine, "openai", provider_side, make_docs(engine, 5), guard, seat)
    assert fake.calls == [("POST", "/v1/files")]
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    assert job.status == "prepared" and batch_api._job_meta(job).get("submit_attempted_at")
    assert batch_api._noted_unbilled(job) is None
    note = batch_api.read_batch_stop_note(job.request_lines_path)
    assert note is not None
    assert (note["stage"], note["status"], note["blocked"]) == ("upload", 503, False)
    assert _account_marks(engine, "openai") == []

    transport = httpx.MockTransport(fake)
    if then == "recovery":
        assert batch_api.resume_prepared_jobs(
            engine, job_id=job_id, transport=transport, guard=guard
        ) == (f"{job_id}:released:billing_stop",)
        assert job_row(engine, job_id).status == "failed"
    else:
        later = batch_api._now() + timedelta(days=2)  # past the completion window of any create
        monkeypatch.setattr(batch_api, "_now", lambda: later)
        status = batch_api.cancel_batch(
            engine, job_id, transport=transport, guard=guard, settle_at_estimate=True
        )
        assert status == "cancelled" and job_row(engine, job_id).status == "cancelled"
    assert _account_marks(engine, "openai") == ["block"]  # written before the job moved on
    rows = ledger(engine, job_id)
    assert open_reservations(rows) == [] and not [r for r in rows if r.entry == "settle"]
    assert fake.calls == [("POST", "/v1/files")]
    assert batch_api.pending_document_ids(engine, seat=seat) == set()


def test_a_billing_stop_note_releases_by_its_stage_else_by_its_status() -> None:
    """fix-r3: an upload refusal never sent the create, so it is released whatever the status; a
    create's refusal, and a note from before the stage was recorded, keep the status rule (a
    4xx other than 408/409 submitted nothing; a 5xx, 408 or 409 may have created the batch)."""
    refused = batch_api._refused_request
    assert refused({"stage": "upload", "status": 503}) and refused({"stage": "upload"})
    assert refused({"stage": "create", "status": 400}) and refused({"status": 429})
    assert not refused({"stage": "create", "status": 503})
    assert not refused({"stage": "create", "status": 409})
    assert not refused({"status": 503}) and not refused({"status": 408})
    assert not refused({"reason": "billing stop (unreadable note)"}) and not refused(None)


@pytest.mark.parametrize("then", ["recovery", "settle-at-estimate"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_never_billed_submission_keeps_its_unbilled_note_in_its_row_while_the_root_is_gone(
    engine: Engine, api_root: Path, monkeypatch: pytest.MonkeyPatch, provider: str, then: str
) -> None:
    """fix-r3: the guarded data root (an external volume) went away after the job reserved and
    stayed away. Reading the request lines after the attempt mark failed and nothing was sent,
    but the release, which writes the job's noted billing stop first, could not read that note
    and was refused (fail closed), and the unbilled note could not be written either. The job was
    held with nothing recording that it was never billed: once the volume was back, recovery
    reported it unknown and ``--settle-at-estimate`` charged it after the window. The unbilled
    note is now kept in the job's row when the data root refuses it."""
    from mi.core.guard import DataRootError
    from mi.llm import spend

    guard, seat, fake = guard_for(engine), seat_name(), PROVIDERS[provider][1]()
    read_lines, gone = batch_api._read_lines, []

    def unmounted(module: Any) -> Callable[[], Path]:
        real = module.data_root

        def root() -> Path:
            if gone:
                raise DataRootError("'/Volumes/mi-archive' is not mounted")
            return real()

        return root

    def volume_gone_after_the_mark(job: LLMBatchJob) -> Any:
        if batch_api._job_meta(job_row(engine, job.id)).get("submit_attempted_at"):
            gone.append(True)
        return read_lines(job)

    with monkeypatch.context() as patch:
        patch.setattr(batch_api, "data_root", unmounted(batch_api))
        patch.setattr(spend, "data_root", unmounted(spend))
        patch.setattr(batch_api, "_read_lines", volume_gone_after_the_mark)
        with pytest.raises(ProviderError, match="billing stop note cannot be read"):
            submit(engine, provider, fake, make_docs(engine, 5), guard, seat)
    assert gone and fake.calls == []  # nothing was sent
    job_id = only_job(engine, seat)
    job = job_row(engine, job_id)
    assert job.status == "prepared" and batch_api._job_meta(job).get("submit_attempted_at")
    assert len(open_reservations(ledger(engine, job_id))) == 1  # the refused release kept it
    assert not (api_root / batch_api.unbilled_note_path(job.request_lines_path)).exists()
    assert "not sent: DataRootError" in (batch_api._noted_unbilled(job) or "")

    transport = httpx.MockTransport(fake)
    if then == "recovery":
        assert batch_api.resume_prepared_jobs(
            engine, job_id=job_id, transport=transport, guard=guard
        ) == (f"{job_id}:released:unbilled",)
        assert job_row(engine, job_id).status == "failed"
    else:
        later = batch_api._now() + timedelta(days=2)  # past the completion window of any create
        monkeypatch.setattr(batch_api, "_now", lambda: later)
        status = batch_api.cancel_batch(
            engine, job_id, transport=transport, guard=guard, settle_at_estimate=True
        )
        assert status == "cancelled" and job_row(engine, job_id).status == "cancelled"
    rows = ledger(engine, job_id)
    assert open_reservations(rows) == [] and not [r for r in rows if r.entry == "settle"]
    assert fake.calls == [] and batch_api.pending_document_ids(engine, seat=seat) == set()
