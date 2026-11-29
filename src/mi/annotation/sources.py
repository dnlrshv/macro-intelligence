"""Source selectors for annotation seats (Q9b tiered routing).

A seat's ``sources`` setting scopes which documents it annotates:

* ``all`` — every document (no filter);
* ``tier1`` — documents whose source has ``sources.tier = 1``, or ``sources.my_pick``, or whose
  slug is in the owner-editable tier-1 list (packaged ``tier1_sources.yaml``, overridden as a
  whole by ``<MI_DATA_ROOT>/etc/tier1_sources.yaml``);
* an explicit list of source slugs — documents of exactly those sources.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import ColumnElement, or_, select, true

from mi.annotation.panel import PanelConfigError
from mi.core.guard import DataRootError, check_data_root
from mi.core.settings import Settings
from mi.db.models import Document, Source
from mi.llm.sandbox import SandboxError, read_private

TIER1_RELPATH = "etc/tier1_sources.yaml"


@dataclass(frozen=True)
class Tier1List:
    """Slugs that are tier-1 regardless of their ``sources.tier`` / ``my_pick`` columns."""

    slugs: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, data: Any) -> Tier1List:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise PanelConfigError("tier1_sources.yaml must be a mapping")
        unknown = set(data) - {"version", "slugs"}
        if unknown:
            raise PanelConfigError(f"tier1_sources.yaml: unknown keys {sorted(unknown)}")
        raw = data.get("slugs") or []
        if not isinstance(raw, list) or not all(isinstance(s, str) and s.strip() for s in raw):
            raise PanelConfigError("tier1_sources.yaml: 'slugs' must be a list of source slugs")
        return cls(tuple(dict.fromkeys(s.strip() for s in raw)))

    @classmethod
    def from_yaml(cls, text: str) -> Tier1List:
        try:
            return cls.from_mapping(yaml.safe_load(text))
        except yaml.YAMLError as exc:
            raise PanelConfigError(f"invalid YAML in tier1_sources.yaml: {exc}") from exc


def packaged_tier1_list() -> Tier1List:
    text = resources.files("mi.annotation").joinpath("tier1_sources.yaml").read_text("utf-8")
    return Tier1List.from_yaml(text)


def load_tier1_list(settings: Settings | None = None, *, root: Path | None = None) -> Tier1List:
    """The owner's ``etc/tier1_sources.yaml`` when present, else the packaged list."""
    root = root or check_data_root(settings or Settings())
    try:
        raw = read_private(root, TIER1_RELPATH)
    except SandboxError as exc:
        raise DataRootError(str(exc)) from exc
    return Tier1List.from_yaml(raw) if raw is not None else packaged_tier1_list()


def source_filter(
    selector: str | tuple[str, ...], *, tier1: Tier1List | None = None
) -> ColumnElement[bool]:
    """A SQL condition on :class:`~mi.db.models.Document` for a seat's ``sources`` selector."""
    if selector == "all":
        return true()
    if selector == "tier1":
        listed = (tier1 or packaged_tier1_list()).slugs
        conditions: list[ColumnElement[bool]] = [Source.tier == 1, Source.my_pick.is_(True)]
        if listed:
            conditions.append(Source.slug.in_(listed))
        return Document.source_id.in_(select(Source.id).where(or_(*conditions)))
    if isinstance(selector, tuple) and selector:
        return Document.source_id.in_(select(Source.id).where(Source.slug.in_(selector)))
    raise PanelConfigError(f"invalid sources selector {selector!r}")
