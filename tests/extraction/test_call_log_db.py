"""Q9b: the extraction worker binds its engine to every LLM call, so CLI triage/forecast calls
write ``llm_calls`` rows with the exact document versions and text hashes they saw."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.db.models import Document, LLMCall
from mi.extraction.pipeline import extract
from mi.llm import rawlog
from mi.llm.providers.claude import ClaudeCLI
from mi.llm.types import RawResponse

pytestmark = pytest.mark.db

_TEST_NIGHT = datetime.now(UTC).replace(hour=2, minute=0, second=0, microsecond=0) - timedelta(
    days=1
)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    return root


def test_extraction_cli_calls_write_llm_calls_rows_with_document_refs(
    engine: Any, corpus: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs, fake = corpus  # reuse the corpus' expected per-document outputs

    def call(self: ClaudeCLI, prompt_text: str, json_schema: dict[str, Any]) -> RawResponse:
        ids = json_schema["properties"]["results"]["items"]["properties"]["doc_id"]["enum"]
        results = [{"doc_id": i, "result": fake.outputs[i]["triage"]} for i in ids]
        return RawResponse(json.dumps({"results": results}))

    monkeypatch.setattr(ClaudeCLI, "check_configured", lambda self: None)
    monkeypatch.setattr(ClaudeCLI, "probe", lambda self: "OK")
    monkeypatch.setattr(ClaudeCLI, "_call", call)

    result = extract(
        engine,
        "triage",
        provider=ClaudeCLI("sonnet"),
        spare_quota=True,
        now=_TEST_NIGHT,
    )
    assert result.completed == len(docs)

    with Session(engine) as session:
        calls = list(session.scalars(select(LLMCall).where(LLMCall.task == "triage")))
        stored = {
            str(d.id): d
            for d in session.scalars(select(Document).where(Document.id.in_(docs.values())))
        }
    assert calls, "every extraction call needs an llm_calls row"
    assert {c.mode for c in calls} == {"cli"} and {c.provider for c in calls} == {"claude"}
    assert {c.seat for c in calls} == {"extraction:triage"} and {c.status for c in calls} == {"OK"}
    assert len({c.run_id for c in calls}) == 1 and None not in {c.run_id for c in calls}
    refs = [ref for c in calls for ref in c.document_refs]
    assert sorted(ref["id"] for ref in refs) == sorted(stored)
    for ref in refs:
        doc = stored[ref["id"]]
        assert ref["content_version"] == doc.content_version
        assert ref["text_sha256"] == doc.text_sha256 and doc.text_sha256
    # The compressed body for each call is in the guarded call log as well.
    logged = {line["call_id"] for line in rawlog.read(rawlog.log_path())}
    assert {str(c.id) for c in calls} <= logged
