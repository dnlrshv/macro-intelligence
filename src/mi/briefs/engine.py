"""Brief planning, retrieval, evidence validation, synthesis, and persistence."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine

from mi import llm as llm_layer
from mi.core.ids import uuid7
from mi.db.engine import Bind
from mi.llm import Document
from mi.llm.context import call_context
from mi.retrieval import SearchFilters, search

CITATION_RE = re.compile(r"^([0-9a-fA-F-]{36}):(\d+)$")
PLAN_SCHEMA: dict[str, Any] = {
    "$id": "mi.briefs.plan/1",
    "type": "object",
    "properties": {"subqueries": {"type": "array", "items": {"type": "string"}, "maxItems": 8}},
    "required": ["subqueries"],
    "additionalProperties": False,
}
SYNTHESIS_SCHEMA: dict[str, Any] = {
    "$id": "mi.briefs.synthesis/2",
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        },
        "forecasts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "forecaster": {"type": ["string", "null"]},
                    "institution": {"type": ["string", "null"]},
                    "call": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                    "track_record": {
                        "anyOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "score": {"type": "number"},
                                    "sample_size": {"type": "integer"},
                                },
                                "required": ["score", "sample_size"],
                                "additionalProperties": False,
                            },
                            {"type": "null"},
                        ]
                    },
                },
                "required": ["forecaster", "institution", "call", "citations", "track_record"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["claims", "forecasts"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class ValidatedClaim:
    text: str
    citations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DroppedClaim:
    text: str
    reason: str


@dataclass(frozen=True, slots=True)
class BriefResult:
    topic: str
    owner_id: str | None
    claims: list[ValidatedClaim]
    forecasts: list[dict[str, Any]]
    cited_ids: list[str]
    dropped_claims: list[DroppedClaim] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    markdown: str = ""
    delta: bool = False
    insights: list[str] = field(default_factory=list)


def _supports_owner_id(retrieve: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(retrieve)
        return "owner_id" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (ValueError, TypeError):
        return True


class BriefEngine:
    """The public pipeline. Callers can replace LLM, retrieval and storage in tests."""

    def __init__(
        self,
        *,
        bind: Bind | None = None,
        llm: Any = llm_layer,
        retrieve: Callable[..., Sequence[Any]] | None = None,
        log_store: Any = None,
        forecast_lookup: Callable[[Sequence[Any]], Sequence[Mapping[str, Any]]] | None = None,
        insight_lookup: Callable[[str, str | None], Sequence[str]] | None = None,
    ) -> None:
        self.bind = bind
        self.llm = llm
        self.retrieve = retrieve or self._retrieve
        self.log_store = log_store
        self.forecast_lookup = forecast_lookup
        self.insight_lookup = insight_lookup

    def _retrieve(self, query: str, *, owner_id: str | None = None) -> Sequence[Any]:
        bind = self.bind
        if bind is None:
            from mi.db.engine import make_engine

            bind = make_engine()
        return search(bind, query, filters=SearchFilters(owner_id=owner_id))

    def _call(
        self, task: str, prompt: str, schema: Mapping[str, Any], docs: Sequence[Document] = ()
    ) -> Any:
        # Q9b call log: bind the database so CLI calls get llm_calls rows with the chunks they
        # cite. Briefs are interactive (daytime, Telegram): paid API routes are refused here.
        refs = {
            d.id: {"document_id": d.meta.get("document_id"), "chunk": d.meta.get("chunk")}
            for d in docs
        }
        with call_context(
            engine=_engine_of(self.bind),
            seat="brief",
            run_id=getattr(self, "_run_id", None),
            paid=False,
            document_refs=refs,
        ):
            result = self.llm.complete(task, prompt, schema, docs)
        return result.data if hasattr(result, "data") else result

    @staticmethod
    def _citation(hit: Any) -> str:
        return f"{hit.document_id}:{hit.ord}"

    def brief(
        self,
        topic: str,
        *,
        owner_id: str | None = None,
        since_last: bool = False,
    ) -> BriefResult:
        if not topic.strip():
            raise ValueError("topic must not be empty")
        self._run_id = f"brief:{uuid7()}"
        plan_data = self._call(
            "brief.plan", f"Plan up to 8 focused search queries for: {topic}", PLAN_SCHEMA
        )
        subqueries = list(dict.fromkeys([topic, *(plan_data.get("subqueries") or [])]))[:9]
        hits: list[Any] = []
        seen: set[str] = set()
        supports_owner = _supports_owner_id(self.retrieve)
        for query in subqueries:
            results = (
                self.retrieve(query, owner_id=owner_id) if supports_owner else self.retrieve(query)
            )
            for hit in results:
                citation = self._citation(hit)
                if citation not in seen:
                    hits.append(hit)
                    seen.add(citation)

        if since_last and self.log_store:
            if hasattr(self.log_store, "prior_cited_ids"):
                prior_ids = set(self.log_store.prior_cited_ids(owner_id, topic))
            elif hasattr(self.log_store, "cumulative_cited_ids"):
                prior_ids = set(self.log_store.cumulative_cited_ids(owner_id, topic))
            elif hasattr(self.log_store, "latest"):
                prior = self.log_store.latest(owner_id, topic)
                prior_ids = set(prior.cited_ids if prior else ())
            else:
                prior_ids = set()
            hits = [hit for hit in hits if self._citation(hit) not in prior_ids]

        citations = {self._citation(hit) for hit in hits}
        docs = [
            Document(
                id=self._citation(hit),
                text=hit.text,
                meta={"document_id": str(hit.document_id), "chunk": hit.ord},
            )
            for hit in hits
        ]
        prompt = (
            f"Write a brief on {topic!r}. Every factual claim must cite one or more exact evidence IDs "
            "in the citations array. Do not use any other IDs. Return only claims and forecasts."
            " Use null for unknown forecasters, institutions and track records."
        )
        raw = self._call("brief.synthesize", prompt, SYNTHESIS_SCHEMA, docs)
        claims: list[ValidatedClaim] = []
        dropped: list[DroppedClaim] = []
        for item in raw.get("claims", []):
            claim_text = str(item.get("text", "")).strip()
            claim_citations = tuple(dict.fromkeys(str(c) for c in item.get("citations", [])))
            if not claim_citations:
                dropped.append(DroppedClaim(claim_text, "uncited"))
            elif any(
                not CITATION_RE.fullmatch(citation) or citation not in citations
                for citation in claim_citations
            ):
                dropped.append(DroppedClaim(claim_text, "invalid_citation"))
            elif claim_text:
                claims.append(ValidatedClaim(claim_text, claim_citations))
        forecasts = [dict(forecast) for forecast in raw.get("forecasts", [])]
        if self.forecast_lookup and hits:
            forecasts = [dict(forecast) for forecast in self.forecast_lookup(hits)] + forecasts
        # A forecast is evidence-backed too; discard any unvalidated forecast rows.
        forecasts = [
            forecast
            for forecast in forecasts
            if forecast.get("citations") and all(c in citations for c in forecast["citations"])
        ]
        insights = (
            list(self.insight_lookup(topic, owner_id)) if self.insight_lookup is not None else []
        )
        cited_ids = list(
            dict.fromkeys(
                [
                    *(citation for claim in claims for citation in claim.citations),
                    *(citation for forecast in forecasts for citation in forecast["citations"]),
                ]
            )
        )
        result = BriefResult(
            topic=topic,
            owner_id=owner_id,
            claims=claims,
            forecasts=forecasts,
            cited_ids=cited_ids,
            dropped_claims=dropped,
            insights=insights,
            delta=since_last,
        )
        result = _with_markdown(result)
        if self.log_store:
            self.log_store.append(result)
        return result


def _with_markdown(result: BriefResult) -> BriefResult:
    from dataclasses import replace

    from mi.briefs.render import render_markdown

    return replace(result, markdown=render_markdown(result))


def result_json(result: BriefResult) -> dict[str, Any]:
    return {
        "topic": result.topic,
        "owner_id": result.owner_id,
        "created_at": result.created_at.isoformat(),
        "delta": result.delta,
        "claims": [{"text": c.text, "citations": list(c.citations)} for c in result.claims],
        "forecasts": result.forecasts,
        "insights": result.insights,
        "cited_ids": result.cited_ids,
        "dropped_claims": [{"text": c.text, "reason": c.reason} for c in result.dropped_claims],
        "markdown": result.markdown,
    }


def _engine_of(bind: Any) -> Engine | None:
    """The Engine behind a brief's bind (an Engine or a Connection), for call-log rows."""
    if isinstance(bind, Engine):
        return bind
    engine = getattr(bind, "engine", None)
    return engine if isinstance(engine, Engine) else None
