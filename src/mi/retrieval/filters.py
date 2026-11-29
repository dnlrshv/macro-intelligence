"""Search filters and their SQL predicates (documents ``d`` joined to sources ``s``)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from sqlalchemy import Integer, Text, bindparam
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.sql.elements import BindParameter

# A source is a pick when flagged globally or picked (directly or via its institution) by the
# owner bound to :pick_owner; a NULL owner matches no ``my_picks`` row.
PICKED_SQL = (
    "s.my_pick OR EXISTS (SELECT 1 FROM my_picks mp WHERE mp.owner_id = :pick_owner"
    " AND (mp.source_id = s.id"
    " OR (s.institution_id IS NOT NULL AND mp.institution_id = s.institution_id)))"
)


def _strs(value: str | Iterable[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    items = (value,) if isinstance(value, str) else tuple(value)
    return tuple(dict.fromkeys(v.strip() for v in items if v and v.strip()))


def _ints(value: int | Iterable[int] | None) -> tuple[int, ...]:
    if value is None:
        return ()
    items = (value,) if isinstance(value, int) else tuple(value)
    for tier in items:
        if not 1 <= tier <= 5:
            raise ValueError(f"source tier must be within 1..5, got {tier}")
    return tuple(dict.fromkeys(items))


def utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


@dataclass(frozen=True, slots=True, init=False)
class SearchFilters:
    """All filters are optional and ANDed; list-valued filters match any listed value.

    ``region``/``asset_class``/``sector`` match (case-insensitively) the tags in the document's
    ``meta`` (``region_tags``, ``asset_tags``, ``sector_tags``) or the source's tags (sector has
    no source column). ``date_from``/``date_to`` bound ``published_at`` (a ``date`` bound is
    inclusive of the whole day; undated documents never match a date bound). ``as_of`` keeps only
    documents already ``available_at`` that time. ``source_tier`` is a set of tiers and
    ``max_tier`` the worst acceptable tier (1 is best). ``forecaster`` matches document authors
    or the forecaster of a forecast sighted in the document. ``my_pick`` selects (True) or
    excludes (False) anchor sources flagged as picks, via the global ``sources.my_pick`` flag or
    the ``owner_id`` owner's own ``my_picks`` rows; without ``owner_id`` only the flag counts, so
    one owner's picks never affect another owner's results.
    """

    region: tuple[str, ...]
    asset_class: tuple[str, ...]
    sector: tuple[str, ...]
    date_from: datetime | date | None
    date_to: datetime | date | None
    as_of: datetime | None
    source_tier: tuple[int, ...]
    max_tier: int | None
    doc_type: tuple[str, ...]
    forecaster: tuple[str, ...]
    my_pick: bool | None
    owner_id: str | None

    def __init__(
        self,
        *,
        region: str | Iterable[str] | None = None,
        asset_class: str | Iterable[str] | None = None,
        sector: str | Iterable[str] | None = None,
        date_from: datetime | date | None = None,
        date_to: datetime | date | None = None,
        as_of: datetime | None = None,
        source_tier: int | Iterable[int] | None = None,
        max_tier: int | None = None,
        doc_type: str | Iterable[str] | None = None,
        forecaster: str | Iterable[str] | None = None,
        my_pick: bool | None = None,
        owner_id: str | None = None,
    ) -> None:
        if max_tier is not None and not 1 <= max_tier <= 5:
            raise ValueError(f"max_tier must be within 1..5, got {max_tier}")
        set_ = object.__setattr__
        set_(self, "region", _strs(region))
        set_(self, "asset_class", _strs(asset_class))
        set_(self, "sector", _strs(sector))
        set_(self, "date_from", date_from)
        set_(self, "date_to", date_to)
        set_(self, "as_of", as_of)
        set_(self, "source_tier", _ints(source_tier))
        set_(self, "max_tier", max_tier)
        set_(self, "doc_type", _strs(doc_type))
        set_(self, "forecaster", _strs(forecaster))
        set_(self, "my_pick", my_pick)
        set_(self, "owner_id", owner_id)

    @classmethod
    def coerce(cls, value: SearchFilters | Mapping[str, Any] | None) -> SearchFilters:
        if value is None:
            return cls()
        if isinstance(value, SearchFilters):
            return value
        known = {f.name for f in fields(cls)}
        unknown = set(value) - known
        if unknown:
            raise ValueError(f"unknown search filters: {sorted(unknown)}")
        return cls(**value)

    def predicates(self) -> tuple[list[str], list[BindParameter[Any]]]:
        """SQL conditions (all must hold) and their bind parameters."""
        sql: list[str] = []
        params: list[BindParameter[Any]] = []

        def tags(name: str, values: tuple[str, ...], source_col: str | None) -> None:
            if not values:
                return
            params.append(bindparam(f"f_{name}", [v.lower() for v in values], type_=ARRAY(Text)))
            meta_key = f"{name}_tags"
            parts = [
                "EXISTS (SELECT 1 FROM jsonb_array_elements_text(CASE WHEN"
                f" jsonb_typeof(d.meta -> '{meta_key}') = 'array' THEN d.meta -> '{meta_key}'"
                f" ELSE '[]'::jsonb END) t(v) WHERE lower(t.v) = ANY(:f_{name}))"
            ]
            if source_col:
                parts.append(
                    f"EXISTS (SELECT 1 FROM unnest(s.{source_col}) t(v)"
                    f" WHERE lower(t.v) = ANY(:f_{name}))"
                )
            sql.append("(" + " OR ".join(parts) + ")")

        tags("region", self.region, "region_tags")
        tags("asset", self.asset_class, "asset_tags")
        tags("sector", self.sector, None)

        if self.date_from is not None:
            lo = self.date_from
            if not isinstance(lo, datetime):
                lo = datetime.combine(lo, time.min, UTC)
            sql.append("d.published_at >= :f_date_from")
            params.append(bindparam("f_date_from", utc(lo)))
        if self.date_to is not None:
            hi = self.date_to
            if isinstance(hi, datetime):
                sql.append("d.published_at <= :f_date_to")
                params.append(bindparam("f_date_to", utc(hi)))
            else:
                sql.append("d.published_at < :f_date_to")
                params.append(
                    bindparam("f_date_to", datetime.combine(hi, time.min, UTC) + timedelta(days=1))
                )
        if self.as_of is not None:
            sql.append("d.available_at <= :f_as_of")
            params.append(bindparam("f_as_of", utc(self.as_of)))
        if self.source_tier:
            sql.append("s.tier = ANY(:f_tiers)")
            params.append(bindparam("f_tiers", list(self.source_tier), type_=ARRAY(Integer)))
        if self.max_tier is not None:
            sql.append("s.tier <= :f_max_tier")
            params.append(bindparam("f_max_tier", self.max_tier))
        if self.doc_type:
            sql.append("lower(d.doc_type) = ANY(:f_doc_type)")
            params.append(
                bindparam("f_doc_type", [v.lower() for v in self.doc_type], type_=ARRAY(Text))
            )
        if self.forecaster:
            sql.append(
                "(EXISTS (SELECT 1 FROM unnest(d.authors) t(v) WHERE lower(t.v) = ANY(:f_fc))"
                " OR EXISTS (SELECT 1 FROM forecast_sightings fs"
                " JOIN forecasts f ON f.id = fs.forecast_id"
                " LEFT JOIN people p ON p.id = f.person_id"
                " LEFT JOIN institutions i ON i.id = f.institution_id"
                " WHERE fs.document_id = d.id AND (lower(f.forecaster_text) = ANY(:f_fc)"
                " OR lower(p.name) = ANY(:f_fc) OR lower(p.slug) = ANY(:f_fc)"
                " OR lower(i.name) = ANY(:f_fc) OR lower(i.slug) = ANY(:f_fc))))"
            )
            params.append(
                bindparam("f_fc", [v.lower() for v in self.forecaster], type_=ARRAY(Text))
            )
        if self.my_pick is not None:
            picked = f"({PICKED_SQL.replace(':pick_owner', ':f_owner')})"
            sql.append(picked if self.my_pick else f"NOT {picked}")
            params.append(bindparam("f_owner", self.owner_id, type_=Text))
        return sql, params
