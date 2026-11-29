"""Layer 2 structured news annotation contracts and evidence validation (Q2a)."""

from __future__ import annotations

from mi.db.models import AnnotationEntityKind, AnnotationEventType, ExpectedHorizon
from mi.extraction.contracts import (
    ANNOTATION_SCHEMA,
    AnnotationEntityPayload,
    AnnotationPayload,
    count_sentences,
    validate_annotation,
    validate_evidence_quote,
)

__all__ = [
    "ANNOTATION_SCHEMA",
    "AnnotationEntityKind",
    "AnnotationEntityPayload",
    "AnnotationEventType",
    "AnnotationPayload",
    "ExpectedHorizon",
    "count_sentences",
    "validate_annotation",
    "validate_evidence_quote",
]
