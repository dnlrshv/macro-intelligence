"""Shared helpers for the importer tests."""

from __future__ import annotations

import uuid
from pathlib import Path

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from mi.db.models import Source

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "jsonl"


def make_source(
    engine: Engine,
    fmt: str | None,
    url: str,
    *,
    authors: list[str] | None = None,
    language: str | None = "ru",
) -> str:
    """Register a throwaway source with a unique slug; returns the slug."""
    slug = f"t-{fmt or 'none'}-{uuid.uuid4().hex[:10]}"
    config: dict[str, object] = {}
    if fmt:
        config["jsonl_format"] = fmt
    if language:
        config["language"] = language
    if authors is not None:
        config["authors"] = authors
    with Session(engine) as s, s.begin():
        s.add(Source(slug=slug, name=f"Test {slug}", url=url, source_type="web", config=config))
    return slug
