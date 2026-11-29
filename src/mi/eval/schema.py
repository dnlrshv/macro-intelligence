"""Portable, versioned eval-set contracts."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mi.eval.artifacts import output_path, write_output


class Label(BaseModel):
    model_config = ConfigDict(extra="allow")


class ForecastLabel(Label):
    target: str | None = None
    direction: int | None = Field(default=None, ge=-1, le=1)
    horizon_months: float | None = Field(default=None, gt=0)
    forecaster: str | dict[str, str | None] | None = None
    condition: str | None = None
    quote: str | None = None


class ViewLabel(Label):
    subject: str | None = None
    stance: str | None = None
    rationale: str | None = None


class EvalDocument(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    published_at: date
    text: str = ""
    forecasts: list[ForecastLabel] = Field(default_factory=list)
    views: list[ViewLabel] = Field(default_factory=list)
    annotation: dict[str, Any] | None = None
    story_cluster_id: str | None = None
    split: str | None = None
    reviewed_zero_labels: bool = False

    @field_validator("annotation", mode="before")
    @classmethod
    def validate_annotation_contract(cls, value: Any) -> Any:
        if value is None:
            return None
        from mi.extraction.contracts import AnnotationPayload

        return AnnotationPayload.model_validate(value).model_dump(mode="json")

    @model_validator(mode="after")
    def validate_annotation_evidence(self) -> EvalDocument:
        if self.annotation is not None:
            from mi.extraction.contracts import AnnotationPayload, validate_annotation

            validate_annotation(AnnotationPayload.model_validate(self.annotation), self.text)
        return self


class EvalSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    task: Literal["extraction", "annotation"] = "extraction"
    gold_version: str | None = None
    frozen: bool = False
    gold_document_ids: list[str] = Field(default_factory=list)
    gold_story_cluster_ids: list[str] = Field(default_factory=list)
    documents: list[EvalDocument]

    @field_validator("documents")
    @classmethod
    def unique_documents(cls, docs: list[EvalDocument]) -> list[EvalDocument]:
        ids = [doc.id for doc in docs]
        if len(ids) != len(set(ids)):
            raise ValueError("eval document ids must be unique")
        return docs

    def by_id(self) -> dict[str, EvalDocument]:
        return {doc.id: doc for doc in self.documents}


def load_eval_set(path: str | Path) -> EvalSet:
    """Read a YAML document set or JSONL (one document object per line)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        import json

        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        metadata = rows.pop(0) if rows and rows[0].get("_eval_set") is True else {}
        metadata.pop("_eval_set", None)
        raw: Any = {**metadata, "documents": rows}
    else:
        raw = yaml.safe_load(text)
    return eval_set_from_raw(raw)


def eval_set_from_raw(raw: Any) -> EvalSet:
    """An eval set from already parsed YAML/JSON: a document list or a mapping with
    ``documents``. A frozen set's ``sha256`` (written by :func:`serialize_eval_set`) must match
    its content and is then dropped; any other unknown key is rejected."""
    if isinstance(raw, list):
        raw = {"version": 1, "documents": raw}
    if not isinstance(raw, dict) or not isinstance(raw.get("documents"), list):
        raise ValueError("eval set must contain a documents list")
    if raw.get("frozen") is True:
        expected = raw.get("sha256")
        payload = {key: value for key, value in raw.items() if key != "sha256"}
        digest = hashlib.sha256(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if expected != digest:
            raise ValueError("frozen gold set checksum does not match")
        raw = payload
    return EvalSet.model_validate(raw)


def exclude_gold_documents(documents: list[Any], gold_sets: list[EvalSet]) -> list[Any]:
    """Remove frozen gold sightings and every sighting in their story clusters."""
    document_ids: set[str] = set()
    cluster_ids: set[str] = set()
    for gold in gold_sets:
        if not gold.frozen:
            continue
        document_ids.update(gold.gold_document_ids or [doc.id for doc in gold.documents])
        cluster_ids.update(gold.gold_story_cluster_ids)
        cluster_ids.update(doc.story_cluster_id for doc in gold.documents if doc.story_cluster_id)

    def field(document: Any, name: str) -> Any:
        return document.get(name) if isinstance(document, dict) else getattr(document, name, None)

    return [
        doc
        for doc in documents
        if str(field(doc, "id")) not in document_ids
        and field(doc, "story_cluster_id") not in cluster_ids
    ]


def write_eval_set(eval_set: EvalSet, path: str | Path) -> None:
    """Write a deterministic YAML or JSONL eval set beneath MI_DATA_ROOT."""
    path = Path(path)
    destination = output_path(path)
    if destination.exists() and eval_set.frozen:
        raise ValueError(f"frozen gold set already exists: {destination}")
    directory = destination.parent
    write_output(directory, path.name, serialize_eval_set(eval_set, path.suffix))


def write_eval_artifact(path: str | Path, content: str) -> None:
    """Write an eval report/artifact without replacing an existing frozen gold set."""
    path = Path(path)
    destination = output_path(path)
    directory = destination.parent
    write_output(directory, path.name, content)


def serialize_eval_set(eval_set: EvalSet, suffix: str) -> str:
    """Serialize to YAML or JSONL without writing to disk."""
    import json

    payload = eval_set.model_dump(mode="json")
    if eval_set.frozen:
        payload["sha256"] = hashlib.sha256(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=True).encode("utf-8")
        ).hexdigest()
    if suffix.lower() in {".jsonl", ".ndjson"}:
        metadata = {key: value for key, value in payload.items() if key != "documents"}
        header = {"_eval_set": True, **metadata}
        return (
            json.dumps(header, ensure_ascii=False, sort_keys=True)
            + "\n"
            + "".join(
                json.dumps(doc, ensure_ascii=False, sort_keys=True) + "\n"
                for doc in payload["documents"]
            )
        )
    return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
