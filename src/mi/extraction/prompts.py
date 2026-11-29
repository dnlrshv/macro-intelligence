"""Extraction instructions; document text remains untrusted data in mi.llm envelopes."""

from mi.annotation.prompts import (
    ANNOTATION_PROMPT_DOCS_EN,
    ANNOTATION_PROMPT_DOCS_RU,
    ANNOTATION_PROMPT_SHA,
    ANNOTATION_PROMPT_V1,
    render_annotation_prompt,
    to_llm_document,
)

ANNOTATION_PROMPT = ANNOTATION_PROMPT_V1

__all__ = [
    "ANNOTATION_PROMPT",
    "ANNOTATION_PROMPT_DOCS_EN",
    "ANNOTATION_PROMPT_DOCS_RU",
    "ANNOTATION_PROMPT_SHA",
    "ANNOTATION_PROMPT_V1",
    "FORECAST_PROMPT",
    "TRIAGE_PROMPT",
    "render_annotation_prompt",
    "to_llm_document",
]

TRIAGE_PROMPT = """
Summarize EVERY document independently, including empty documents and hedged commentary.
Return summary, key_points, doc_type, region_tags, sector_tags, asset_tags and has_forecasts.
Flag has_forecasts only when an attributed, forward-looking prediction is actually asserted.
A list of possible scenarios, questions, historical outcomes, or 'could rise or fall' hedges
without an asserted prediction is not a forecast. Do not fill gaps with outside knowledge.
"""

FORECAST_PROMPT = """
Extract narrative views (subject, stance, rationale) and scorable forecasts from flagged docs.
Use only the supplied document. Return empty forecasts for hedged traps: possible scenarios,
unendorsed hypotheticals, questions and historical outcomes are not asserted predictions.
Keep the forecaster's person, institution and role separate from the reporting source in meta.
Classify sighting_tier as primary_author_doc or third_party_quote. Never attribute a quoted
analyst's forecast to the publisher. Copy target_text exactly; target registry mapping is
performed conservatively by code, never invent a canonical target or guess an unknown metric.
Record forecast_type and its direction (-1/0/1), level, range, probability or relative leg,
value_unit, made_at with timezone, horizon_end and horizon_explicit, condition_text predicate
and condition_deadline, conviction (0..1, null if unstated). Do not fabricate dates or values.
A missing horizon stays null unless the document supports an inference; mark it non-explicit.
For backfill=true, NEVER infer a horizon: preserve only explicit horizons, otherwise null.
Flag retrospective mentions explicitly. made_at must be within the configured window of
published_at unless retrospective. Retrospective mentions cannot establish a prospective call.
Copy a verbatim quote with exact zero-based, half-open CHARACTER offsets into the supplied
text (Unicode characters, not bytes). Set is_revision only for an explicit revision of a prior
call by the same forecaster on the same target. No tools or external facts are needed.
"""
