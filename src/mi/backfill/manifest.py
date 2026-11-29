"""Verified seed documents and discovery references; never expand URL templates."""

from __future__ import annotations

from datetime import date
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mi.db.models import LicenseClass

Nonempty = Annotated[str, Field(min_length=1)]


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    id: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]*$")]
    source: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]*$")]
    url: str | None  # null only when no acquisition URL is verified
    published_at: date | None  # expected publication date; never invent one for a catalog
    license_class: LicenseClass
    status: Literal["verified", "unverified"]
    kind: Literal["document", "catalog", "export"]
    publisher: Nonempty
    authors: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    doc_type: Nonempty
    regions: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    evidence: Nonempty
    notes: Nonempty
    tier: Annotated[int, Field(ge=1, le=5)] = 2
    my_pick: bool = False
    horizon: str = ""

    @model_validator(mode="after")
    def acquisition_contract(self) -> ManifestEntry:
        if self.url is not None:
            parts = urlsplit(self.url)
            if (
                parts.scheme != "https"
                or not parts.hostname
                or parts.username
                or parts.password
                or parts.fragment
                or any(c in self.url for c in "{} ")
            ):
                raise ValueError(
                    "url must be an exact HTTPS reference without credentials/templates"
                )
        if self.status == "verified" and not self.url:
            raise ValueError("verified entries require a URL")
        if self.kind == "document" and self.status == "verified":
            if self.published_at is None or self.license_class != LicenseClass.PUBLIC:
                raise ValueError("verified documents require published_at and public license_class")
            # Landing pages are discovery references, never automatic crawl roots.
            if not urlsplit(self.url).path.lower().endswith(".pdf"):
                raise ValueError("verified documents require an exact PDF URL; use kind=catalog")
        if self.kind == "export" and self.status != "unverified":
            raise ValueError("local exports must be verified by the P1 importer, not HTTP")
        return self


def load_manifest(path: str | Path | None = None) -> tuple[ManifestEntry, ...]:
    resource = Path(path) if path else files("mi.backfill").joinpath("anchors.yaml")
    with resource.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict) or set(raw) != {"anchors"} or not isinstance(raw["anchors"], list):
        raise ValueError("anchor manifest must contain an anchors list")
    entries = tuple(ManifestEntry.model_validate(item) for item in raw["anchors"])
    if len({entry.id for entry in entries}) != len(entries):
        raise ValueError("duplicate anchor id")
    return entries
