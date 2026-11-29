"""Q9b API key files and secret redaction (errors, exceptions, raw log bytes, llm_calls rows)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import zstandard
from api_fakes import KEYS, LOCAL_KEY, OPENAI_KEY, Recorder, chat_ok, openai_ok, reply, write_key
from llm_fakes import SCHEMA, VALID
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.db.models import LLMCall, LLMCostLedger
from mi.llm import rawlog
from mi.llm.context import call_context
from mi.llm.providers import OpenAIAPI, OpenAICompatAPI
from mi.llm.secrets import REDACTED, key_relpath, load_api_key, redact
from mi.llm.types import AuthExpired, BillingExhausted, Document, NotConfigured, ProviderError

DOCS = [Document("doc-1", "A task-force-committee-members note; bearer shareholders-of-record.")]


def _log_bytes(root: Path) -> bytes:
    """Every call-log file under the data root, decompressed."""
    out = b""
    for path in sorted((root / "llm_calls").rglob("*.zst")):
        out += (
            zstandard.ZstdDecompressor()
            .stream_reader(path.read_bytes(), read_across_frames=True)
            .read()
        )
    return out


# --- load_api_key -----------------------------------------------------------------------------


def test_load_api_key_reads_a_0600_file(data_root: Path) -> None:
    write_key(data_root, "openai-api-key", OPENAI_KEY)
    assert load_api_key("openai-api-key") == OPENAI_KEY  # trailing newline stripped
    assert redact(f"oops {OPENAI_KEY}") == f"oops {REDACTED}"


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o644, 0o660])
def test_load_api_key_requires_0600(data_root: Path, mode: int) -> None:
    write_key(data_root, "openai-api-key", OPENAI_KEY, mode=mode)
    with pytest.raises(NotConfigured, match="0600") as info:
        load_api_key("openai-api-key")
    assert OPENAI_KEY not in str(info.value)


def test_load_api_key_refuses_symlinks(data_root: Path, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.write_text(OPENAI_KEY)
    os.chmod(target, 0o600)
    (data_root / "secrets").mkdir(mode=0o700)
    (data_root / "secrets" / "openai-api-key").symlink_to(target)
    with pytest.raises(NotConfigured, match="not a plain file"):
        load_api_key("openai-api-key")


def test_load_api_key_refuses_a_symlinked_secrets_dir(data_root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside-secrets"
    outside.mkdir()
    (outside / "openai-api-key").write_text(OPENAI_KEY)
    os.chmod(outside / "openai-api-key", 0o600)
    (data_root / "secrets").symlink_to(outside)
    with pytest.raises(NotConfigured):
        load_api_key("openai-api-key")


def test_load_api_key_missing_empty_or_not_a_file(data_root: Path) -> None:
    with pytest.raises(NotConfigured, match="missing"):
        load_api_key("openai-api-key")
    write_key(data_root, "empty", "   ")
    with pytest.raises(NotConfigured, match="empty"):
        load_api_key("empty")
    (data_root / "secrets" / "adir").mkdir()
    with pytest.raises(NotConfigured):
        load_api_key("adir")


@pytest.mark.parametrize("name", ["../etc/passwd", "secrets/x", "", "UPPER", ".hidden", "a/b"])
def test_key_file_must_be_a_bare_name(name: str) -> None:
    with pytest.raises(NotConfigured, match="invalid API key file name"):
        key_relpath(name)


# --- redact -------------------------------------------------------------------------------------


def test_redact_key_shapes_and_nested_values() -> None:
    value = {
        "Authorization": "Bearer whatever",
        "x-api-key": "anything",
        "note": "used sk-ant-api03-abcDEF0123456789xyz and sk-proj-AAAA1111BBBB2222CCCC",
        "list": ["header: Bearer abcdef0123456789abcdef", ("x-api-key: ABCDEFGH12345678",)],
        "n": 3,
    }
    out = redact(value)
    assert out["Authorization"] == out["x-api-key"] == REDACTED
    assert out["note"] == f"used {REDACTED} and {REDACTED}"
    assert out["list"] == [f"header: Bearer {REDACTED}", [f"x-api-key: {REDACTED}"]]
    assert out["n"] == 3


def test_redact_leaves_ordinary_document_text_alone() -> None:
    for text in (
        "A task-force-committee-members note",
        "risk-assessment-framework-2026-long",
        "bearer shareholders-of-record",
        "desk-officer sk-learn style",
    ):
        assert redact(text) == text


@pytest.mark.parametrize("depth", [750, 1200])
def test_redaction_of_deeply_nested_json_never_raises_and_still_redacts(depth: int) -> None:
    """GPT-6.2-Sol sync-resume-r5 P1 1: JSON nested thousands of levels deep decodes, and the
    recursive redaction walk raised RecursionError on it (in error diagnostics, the archived
    body and the call log). Redaction descends a bounded number of levels and redacts anything
    deeper as JSON text. It never raises, its result is shallow enough for the recursive walks
    after it, and a secret at the bottom never survives, whether loaded or only key-shaped,
    and whether spelled plainly or behind JSON escapes."""
    from mi.llm import secrets
    from mi.llm.spend import _jsonb_safe

    secrets._loaded.add(OPENAI_KEY)
    hidden = "sk-ant-api03-deepTESTkey0123456789"  # key-shaped, never loaded
    escaped = "".join(f"\\u{ord(c):04x}" for c in hidden)
    text = '{"a":' * depth + f'["{OPENAI_KEY}", "{escaped}", "kept"]' + "}" * depth
    for value in (text, json.loads(text), {"record": [json.loads(text)]}):
        out = redact(value)
        flat = out if isinstance(out, str) else json.dumps(out)
        assert OPENAI_KEY not in flat and hidden not in flat and escaped not in flat
        assert "kept" in flat and REDACTED in flat
        assert OPENAI_KEY not in json.dumps(_jsonb_safe(value))


def test_loaded_key_without_a_known_shape_is_redacted(data_root: Path) -> None:
    write_key(data_root, "local", LOCAL_KEY)
    assert redact(f"echo {LOCAL_KEY}") == f"echo {LOCAL_KEY}"  # not loaded yet: unknown shape
    load_api_key("local")
    assert redact(f"echo {LOCAL_KEY}") == f"echo {REDACTED}"


# --- end to end: errors, exceptions, raw log, DB rows -------------------------------------------


@pytest.fixture
def ready(paid_root: Path, engine: Engine) -> Iterator[Engine]:
    with call_context(engine=engine, seat="seat-a", run_id="run-1"):
        yield engine


def _echo_key(status: int):
    def handler(request):  # the provider echoes the credential it received
        auth = request.headers.get("authorization", "")
        body = {"error": {"message": f"Incorrect API key provided: {auth} / {auth[7:]}"}}
        return reply(status, body)

    return handler


@pytest.mark.parametrize("status", [401, 500])
def test_echoed_key_never_reaches_errors_logs_or_rows(
    ready: Engine, paid_root: Path, status: int
) -> None:
    rec = Recorder(_echo_key(status))
    with pytest.raises((AuthExpired, ProviderError)) as info:
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert rec.requests[0].headers["authorization"] == f"Bearer {OPENAI_KEY}"  # it was sent
    assert OPENAI_KEY not in str(info.value)
    assert OPENAI_KEY not in repr(info.value.args)
    data = _log_bytes(paid_root)
    assert data and OPENAI_KEY.encode() not in data
    assert REDACTED.encode() in data
    # Document text reaches the provider intact (redaction spares ordinary words) and the call
    # log references the document instead of copying it (Q9b call-log contract).
    assert b"task-force-committee-members note; bearer shareholders" in rec.requests[0].content
    assert b"task-force-committee-members" not in data and b'"block_sha256"' in data
    with Session(ready) as s:
        (row,) = s.scalars(select(LLMCall))
        assert row.error and OPENAI_KEY not in row.error
        ledger_reasons = [r.reason or "" for r in s.scalars(select(LLMCostLedger))]
    assert all(OPENAI_KEY not in r for r in ledger_reasons)


def test_billing_block_reason_is_redacted(ready: Engine) -> None:
    rec = Recorder(
        lambda request: reply(
            429,
            {
                "error": {
                    "code": "insufficient_quota",
                    "message": f"insufficient_quota for {request.headers['authorization']}",
                }
            },
        )
    )
    with pytest.raises(BillingExhausted) as info:
        OpenAIAPI("gpt-6.1-terra", transport=rec.transport).complete("t", "S.", SCHEMA, DOCS)
    assert OPENAI_KEY not in str(info.value)
    with Session(ready) as s:
        reasons = [r.reason or "" for r in s.scalars(select(LLMCostLedger))]
    assert any("insufficient_quota" in r for r in reasons)
    assert all(OPENAI_KEY not in r for r in reasons)


def test_key_echoed_in_a_successful_reply_is_redacted_in_the_log(
    ready: Engine, paid_root: Path
) -> None:
    """A generic key (no known shape) echoed back in the body, reasoning and output text."""
    body = chat_ok(VALID, model="local-model", reasoning_content=f"the key is {LOCAL_KEY}")
    body["system_fingerprint"] = LOCAL_KEY
    rec = Recorder(reply(200, body))
    api = OpenAICompatAPI(
        "local-model", transport=rec.transport, base_url="http://127.0.0.1:8080/v1"
    )
    api.complete("t", "S.", SCHEMA, DOCS)
    assert rec.requests[0].headers["authorization"] == f"Bearer {LOCAL_KEY}"
    data = _log_bytes(paid_root)
    assert LOCAL_KEY.encode() not in data
    (record,) = rawlog.read(rawlog.log_path())
    assert record["reasoning"] == [{"type": "reasoning_content", "text": f"the key is {REDACTED}"}]
    with Session(ready) as s:
        (row,) = s.scalars(select(LLMCall))
    assert LOCAL_KEY not in str(row.reasoning_settings)


def test_log_and_key_files_are_private(ready: Engine, paid_root: Path) -> None:
    OpenAIAPI("gpt-6.1-terra", transport=Recorder(reply(200, openai_ok(VALID))).transport).complete(
        "t", "S.", SCHEMA, DOCS
    )
    assert oct(rawlog.log_path().stat().st_mode & 0o777) == oct(0o600)
    for name in KEYS:
        assert (paid_root / "secrets" / name).stat().st_mode & 0o077 == 0
