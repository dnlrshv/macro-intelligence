"""Append-only LLM call log (``mi.llm.call/1``), see docs/llm-call-log.md.

Bodies: every provider invocation (API or CLI, sync or batch, every attempt) is one JSON line
in ``MI_DATA_ROOT/llm_calls/YYYY/MM/DD/calls.jsonl.zst`` (UTC date). Each line is compressed as
its own zstd frame and appended under an exclusive lock, so existing bytes are never rewritten
and concurrent writers cannot interleave; a multi-frame file decompresses as one JSONL stream.
Files are 0600 and opened without following symlinks below MI_DATA_ROOT. Secrets are redacted
before anything is written.

Metadata: when a database engine is given (or bound with :func:`mi.llm.context.call_context`),
:func:`record` also inserts one ``llm_calls`` row (ids, models, tokens by kind, USD, status,
``body_path``) for querying and for the agent-corpus importer.

Before Q9b the log lived at ``llm_logs/YYYY-MM.jsonl.zst`` with the same line format minus the
``schema`` key; :func:`read` reads both.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import zstandard
from sqlalchemy import Engine
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mi.core.ids import uuid7
from mi.llm.sandbox import append_private, data_root, read_private_bytes
from mi.llm.secrets import redact, safe_metadata

if TYPE_CHECKING:
    from mi.db.models import LLMCostLedger

SCHEMA = "mi.llm.call/1"
LOG_DIR = "llm_calls"
LOG_NAME = "calls.jsonl.zst"
_TOKEN_COLUMNS = {
    "input": "input_tokens",
    "cache_read": "cache_read_tokens",
    "cache_write": "cache_write_tokens",
    "output": "output_tokens",
    "reasoning": "reasoning_tokens",
}


def archived_sha256(text: str) -> str:
    """SHA-256 of ``text`` as a record keeps it: redacted, and UTF-8 encoded the way
    :func:`append` writes it (a lone surrogate is written as ``?``). A reader gets the same hash
    from the record's string (``hashlib.sha256(text.encode()).hexdigest()``)."""
    return hashlib.sha256(redact(text).encode("utf-8", errors="replace")).hexdigest()


def call_time(call_id: uuid.UUID) -> datetime:
    """The UTC start time encoded in the pre-dispatch UUIDv7 call ID."""
    return datetime.fromtimestamp((call_id.int >> 80) / 1000, UTC)


def log_relpath(when: datetime | None = None) -> str:
    when = (when or datetime.now(UTC)).astimezone(UTC)
    return f"{LOG_DIR}/{when:%Y/%m/%d}/{LOG_NAME}"


def log_path(when: datetime | None = None) -> Path:
    return data_root() / log_relpath(when)


def append(record: Mapping[str, Any], when: datetime | None = None) -> Path:
    """Append one redacted call record to the day's log and return the file path."""
    when = when or datetime.now(UTC)
    relpath = log_relpath(when)
    body = redact({"schema": SCHEMA, "logged_at": when.isoformat(), **record})
    line = json.dumps(body, ensure_ascii=False, default=_json_default)
    # errors="replace": a lone surrogate from a malformed reply must never crash the log.
    frame = zstandard.ZstdCompressor(level=6).compress(
        (line + "\n").encode("utf-8", errors="replace")
    )
    with _open(relpath) as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(frame)
            fh.flush()
            if body.get("mode") == "api":
                os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return data_root() / relpath


def record(
    call: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    when: datetime | None = None,
    append_body: bool = True,
) -> Path:
    """Append the call body and, with an engine, its ``llm_calls`` metadata row.

    ``append_body=False`` inserts only the row, for a caller that found the body already
    published (:func:`read_sync_calls`) by a run that crashed before inserting the row."""
    when = when or datetime.now(UTC)
    call = {"call_id": str(call.get("call_id") or uuid7()), "logged_at": when.isoformat(), **call}
    path = append(call, when) if append_body else data_root() / log_relpath(when)
    if engine is not None:
        _insert_row(engine, call, log_relpath(when))
    return path


def check_writable() -> None:
    """Raise now, before a model call is spent, if the log cannot be appended to."""
    _open(log_relpath()).close()


def _open(relpath: str) -> BinaryIO:
    return append_private(data_root(), relpath)


_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def read(path: Path) -> Iterator[dict[str, Any]]:
    """Every record of a day file, frame by frame. A damaged or partial frame (e.g. an append
    cut short by a full disk) and any line that is not a JSON object are skipped; scanning
    resumes at the next frame, so one bad append never hides the records after it."""
    yield from _read_frames(path.read_bytes())


def read_day(when: datetime) -> Iterator[dict[str, Any]]:
    """Read a day's archive beneath the guarded root, surfacing transient read errors."""
    data = read_private_bytes(data_root(), log_relpath(when))
    if data is not None:
        yield from _read_frames(data)


def read_sync_calls(
    reservations: Iterable[LLMCostLedger],
) -> Iterator[tuple[LLMCostLedger, dict[str, Any]]]:
    """Find archived sync calls by their durable, pre-dispatch reservation correlation."""
    days: dict[datetime, dict[str, LLMCostLedger]] = {}
    for reserve in reservations:
        if reserve.call_id is not None and reserve.call_id.version == 7:
            started = call_time(reserve.call_id)
            day = started.replace(hour=0, minute=0, second=0, microsecond=0)
            days.setdefault(day, {})[str(reserve.call_id)] = reserve
    for day, expected in days.items():
        for call in read_day(day):
            call_id = call.get("call_id")
            if not isinstance(call_id, str) or (reserve := expected.get(call_id)) is None:
                continue
            response = call.get("response")
            if (
                isinstance(response, Mapping)
                and response.get("reservation_id") == str(reserve.id)
                and call.get("schema") == SCHEMA
                and call.get("mode") == "api"
                and call.get("delivery") == "sync"
                and call.get("seat") == reserve.seat
                and call.get("run_id") == reserve.run_id
                and call.get("provider") == reserve.provider
                and call.get("model") == reserve.model
            ):
                yield reserve, call


def _read_frames(data: bytes) -> Iterator[dict[str, Any]]:
    pos = 0
    while (start := data.find(_ZSTD_MAGIC, pos)) >= 0:
        try:
            frame = zstandard.ZstdDecompressor().decompressobj()
            text = frame.decompress(data[start:])
            if not frame.eof:  # truncated: its end never arrived
                raise zstandard.ZstdError("truncated frame")
            decoded = text.decode("utf-8")
        except (zstandard.ZstdError, UnicodeDecodeError):
            pos = start + 1  # look for the next frame header
            continue
        pos = len(data) - len(frame.unused_data)
        for line in decoded.split("\n"):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _insert_row(engine: Engine, call: Mapping[str, Any], body_path: str) -> None:
    from mi.db.models import LLMCall  # local: keep mi.llm importable without the ORM loaded

    # Every column redacted (provider-echoed validation errors included) and NUL-free:
    # PostgreSQL rejects \x00 in text and JSONB, which must never block the audit row. The
    # provider's metadata is checked again (``safe_metadata``): recovery inserts this row from an
    # archived record, which a reply's object model or id must not keep from being indexed.
    call = _without_nul(redact(dict(call)))
    usage = call.get("usage") or {}
    response = call.get("response")
    billed_at = (
        response.get("billed_at")
        if call.get("mode") == "api"
        and call.get("delivery") == "sync"
        and isinstance(response, Mapping)
        else None
    )
    statement = insert(LLMCall).values(
        id=uuid.UUID(str(call["call_id"])),
        request_id=str(call.get("request_id") or ""),
        attempt=int(call.get("attempt") or 1),
        task=str(call.get("task") or ""),
        seat=call.get("seat"),
        run_id=call.get("run_id"),
        provider=str(call.get("provider") or ""),
        mode=str(call.get("mode") or ""),
        delivery=str(call.get("delivery") or "sync"),
        requested_model=str(call.get("model") or ""),
        resolved_model=safe_metadata(call.get("resolved_model")),
        provider_request_id=safe_metadata(call.get("provider_request_id")),
        provider_batch_id=safe_metadata(call.get("provider_batch_id")),
        effort=call.get("effort"),
        reasoning_settings=redact(dict(call.get("reasoning_settings") or {})),
        prompt_sha=call.get("prompt_sha"),
        schema_version=call.get("schema_version"),
        document_refs=list(call.get("documents") or []),
        latency_ms=call.get("latency_ms"),
        usd=Decimal(str(call["usd"])) if call.get("usd") is not None else None,
        price_version=call.get("price_version"),
        status=str(call.get("status") or "ERROR"),
        validation_errors=list(call.get("validation_errors") or [])[:50],
        error=redact(str(call["error"]))[:4000] if call.get("error") else None,
        body_path=body_path,
        created_at=datetime.fromisoformat(billed_at or call["logged_at"]),
        **{col: usage.get(kind) for kind, col in _TOKEN_COLUMNS.items()},
    )
    with Session(engine) as session, session.begin():
        session.execute(statement.on_conflict_do_nothing(index_elements=[LLMCall.id]))


def _without_nul(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "\ufffd")
    if isinstance(value, Mapping):
        return {_without_nul(k): _without_nul(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_without_nul(v) for v in value]
    return value
