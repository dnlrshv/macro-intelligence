"""Idempotent synchronization of the tracked YAML registries into Postgres."""

from __future__ import annotations

import csv
import hashlib
import re
from datetime import date
from functools import lru_cache
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.db.engine import Bind, connection_for
from mi.db.events import record_event
from mi.db.models import Affiliation, Event, Institution, Person, SeriesBinding, Target
from mi.registry.moex import read_csv

DEFAULT_REGISTRY_DIR = Path(__file__).resolve().parents[3] / "registry"
MOEX_BINDING_NOTES = "MOEX ISS reference endpoint; dated ticker history is preserved in CSV."


REGISTRY_SYNC_EVENT = "registry.synced"
_TARGET_FILES = (
    "targets.yaml",
    "series_bindings.yaml",
    "moex_securities.csv",
    "countries.csv",
    "okved2.csv",
)


def _seed_path(name: str, root: Path | None = None) -> Traversable:
    if root is not None:
        return root / name
    source = DEFAULT_REGISTRY_DIR / name
    return source if source.is_file() else files("mi").joinpath("data", name)


@lru_cache(maxsize=1)
def tracked_target_ids() -> frozenset[str]:
    """Read IDs from the tracked YAML, with the packaged seed as a fallback."""
    return frozenset(row["id"] for row in _read(_seed_path("targets.yaml")))


def registry_version(root: Path = DEFAULT_REGISTRY_DIR) -> str:
    """Fingerprint the tracked target and ticker inputs to a successful sync."""
    digest = hashlib.sha256()
    for name in _TARGET_FILES:
        path = root / name
        if path.exists():
            digest.update(name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def registry_health(session: Session) -> tuple[str, int]:
    """Return the loaded target count and its health relative to this checkout."""
    count = session.scalar(select(func.count()).select_from(Target))
    if not count:
        return "empty", 0
    version = session.scalar(
        select(Event.payload["target_registry_version"].astext)
        .where(Event.kind == REGISTRY_SYNC_EVENT)
        .order_by(Event.occurred_at.desc(), Event.id.desc())
        .limit(1)
    )
    return ("current" if version == registry_version() else "stale"), count


def registry_health_message(status: str, count: int) -> str:
    message = f"Target registry is {status} ({count} targets)"
    if status != "current":
        message += ". Run mi registry sync before starting paid annotation."
    return message


def _taxonomy_targets(root: Path | None) -> list[dict[str, Any]]:
    targets = []
    for name in ("countries.csv", "okved2.csv"):
        path = _seed_path(name, root)
        if not path.is_file():
            continue  # Custom seed directories created before these files were introduced.
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                code = row["code"]
                sector = name == "okved2.csv"
                kind = "sector" if sector else ("bloc" if code == "EU" else "country")
                meta: dict[str, Any] = {
                    "aliases": [alias for alias in (row.get("aliases") or "").split(";") if alias],
                }
                if sector:
                    meta["okved2_section"] = row["section"]
                targets.append(
                    {
                        "id": f"OKVED2:{code}" if sector else code,
                        "name": row["name"],
                        "kind": kind,
                        "region": "RU" if sector else code,
                        "unit": f"{kind} identity",
                        "sign_convention": "not applicable",
                        "reference_period": "not applicable",
                        "meta": meta,
                    }
                )
    return targets


def _share_qualified(name: str) -> bool:
    """ISS shortnames are company labels unless they explicitly specify a class."""
    return bool(
        re.search(r"[А-ЯЁA-Z](?:ао|ап|п)$", name)
        or re.search(
            r"(?<!\w)(?:ао|ап|ordinary|common|preferred|префы?|обыкновенн\w*|привилегированн\w*)(?!\w)"
            r"|\d(?:ао|ап|п)\b|[-\s](?:п|об|пр)\.?$",
            name.casefold(),
        )
    )


def _separate_share_classes(
    moex_rows: list[dict[str, str]],
    moex_targets: dict[str, dict[str, Any]],
    targets: list[dict[str, Any]],
) -> None:
    """Route unqualified names of typed common/preferred pairs to issuer identities.

    A ticker suffix alone is insufficient: both rows must declare the corresponding
    share types. Unpaired securities retain their existing names and aliases.
    """
    by_symbol = {row["symbol"]: row for row in moex_rows}
    by_id = {row["id"]: row for row in targets}
    for preferred in moex_rows:
        if preferred["type"] != "preferred_share" or not preferred["symbol"].endswith("P"):
            continue
        common = by_symbol.get(preferred["symbol"][:-1])
        if common is None or common["type"] != "common_share":
            continue
        issuer_id = common["target_id"] + ".ISSUER"
        issuer = by_id.get(issuer_id)
        if issuer is None:
            issuer = {
                "id": issuer_id,
                "name": f"{common['symbol']} issuer",
                "kind": "issuer",
                "region": "RU",
                "asset_class": "equity",
                "unit": "issuer identity",
                "sign_convention": "not applicable",
                "reference_period": "not applicable",
                "description": "Issuer identity shared by MOEX common and preferred shares.",
                "meta": {"aliases": [], "issuer_vs_security": "issuer"},
            }
            targets.append(issuer)
            by_id[issuer_id] = issuer
        aliases = list(issuer["meta"].get("aliases") or [])
        for row in (common, preferred):
            target = moex_targets[row["target_id"]]
            security_aliases = []
            for alias in target["aliases"]:
                if _share_qualified(alias) or alias == row["symbol"]:
                    security_aliases.append(alias)
                else:
                    aliases.append(alias)
            target["aliases"] = security_aliases
            # Some ISS full names omit the share class on both securities.
            # Keep the display name informative without exposing a bare issuer
            # name as an exact security-name shortcut in annotation storage.
            if not _share_qualified(target["name"]):
                qualifier = "ordinary" if row is common else "preferred"
                target["name"] = f"{target['name']} {qualifier}"
        issuer["meta"] = {
            **issuer["meta"],
            "aliases": list(dict.fromkeys(aliases)),
            "security_ids": [common["target_id"], preferred["target_id"]],
        }


def _read(path: Traversable) -> list[dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or any(not isinstance(row, dict) for row in raw):
        raise ValueError(f"{path}: expected a YAML list of mappings")
    return raw


def _day(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _upsert_named(session: Session, model: type[Person] | type[Institution], row: dict[str, Any]):
    obj = session.scalar(select(model).where(model.slug == row["slug"]))
    if obj is None:
        obj = model(slug=row["slug"], name=row["name"])
        session.add(obj)
    for field in ("name", "kind", "country", "url", "aliases", "external_ids", "notes"):
        if field in row and hasattr(obj, field):
            setattr(obj, field, row[field])
    return obj


def target_seeds(
    root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Build target identities and dated bindings from the same seeds used in sync."""
    targets = _read(_seed_path("targets.yaml", root)) + _taxonomy_targets(root)
    bindings = _read(_seed_path("series_bindings.yaml", root))
    moex_rows = read_csv(_seed_path("moex_securities.csv", root))
    moex_targets: dict[str, dict[str, Any]] = {}
    # Prefer an open binding, then the most recent closed window. Use a stable
    # symbol tie-breaker so metadata and historical aliases ignore CSV order.
    for row in sorted(
        moex_rows,
        key=lambda row: (
            not bool(row["valid_to"]),
            row["valid_to"],
            row["valid_from"],
            row["symbol"],
        ),
        reverse=True,
    ):
        target = moex_targets.setdefault(
            row["target_id"],
            {
                "id": row["target_id"],
                "name": row["name"],
                "aliases": [],
                "isin": row.get("isin") or None,
                "symbol": row["symbol"],
                "history": [],
            },
        )
        target["aliases"].extend(
            value.strip() for value in row.get("aliases", "").split(";") if value.strip()
        )
        target["aliases"].extend(row[field] for field in ("name", "shortname") if row.get(field))
        if row.get("symbol") != target["symbol"]:
            target["aliases"].append(row["symbol"])
        target["history"].append(
            {key: row[key] for key in ("symbol", "isin", "type", "valid_from", "valid_to")}
        )
    _separate_share_classes(moex_rows, moex_targets, targets)
    for row in moex_targets.values():
        targets.append(
            {
                "id": row["id"],
                "name": row["name"],
                "kind": "stock",
                "region": "RU",
                "asset_class": "equity",
                "unit": "RUB per share",
                "sign_convention": "higher price means a positive total return",
                "reference_period": "daily",
                "description": "MOEX equity from the checked-in ISS securities reference snapshot.",
                "meta": {
                    "aliases": list(dict.fromkeys(row["aliases"])),
                    "moex_symbol": row["symbol"],
                    "isin": row["isin"],
                    "moex_history": row["history"],
                    "issuer_vs_security": "security",
                },
            }
        )
    for row in moex_rows:
        bindings.append(
            {
                "target_id": row["target_id"],
                "vendor": "moex",
                "symbol": row["symbol"],
                "calc": "close",
                "valid_from": row.get("valid_from") or None,
                "valid_to": row.get("valid_to") or None,
                "unit": "RUB per share",
                "priority": 10,
                "notes": MOEX_BINDING_NOTES,
            }
        )
    return targets, bindings, moex_rows


def load_registry(bind: Bind, directory: Path | str | None = None) -> dict[str, int]:
    """Sync all seed YAML files, updating known slugs without duplicating rows."""
    root = Path(directory) if directory else DEFAULT_REGISTRY_DIR
    people = _read(root / "people.yaml")
    institutions = _read(root / "institutions.yaml")
    version = registry_version(root)
    targets, bindings, moex_rows = target_seeds(root)
    moex_target_ids = {row["target_id"] for row in moex_rows}
    for row in targets:
        missing = {"sign_convention", "unit", "reference_period"} - row.keys()
        if missing or any(
            not row.get(key) for key in ("sign_convention", "unit", "reference_period")
        ):
            raise ValueError(f"target {row.get('id')!r} missing required fields: {sorted(missing)}")
    with connection_for(bind) as connection:
        session = Session(bind=connection)
        with session:
            institution_by_slug = {
                row["slug"]: _upsert_named(session, Institution, row) for row in institutions
            }
            people_by_slug = {row["slug"]: _upsert_named(session, Person, row) for row in people}
            session.flush()
            for row in people:
                person = people_by_slug[row["slug"]]
                for aff in row.get("affiliations", []):
                    institution = institution_by_slug[aff["institution"]]
                    criteria = (
                        Affiliation.person_id == person.id,
                        Affiliation.institution_id == institution.id,
                        Affiliation.role == aff.get("role"),
                        Affiliation.valid_from == _day(aff.get("valid_from")),
                        Affiliation.valid_to == _day(aff.get("valid_to")),
                    )
                    if session.scalar(select(Affiliation.id).where(*criteria)) is None:
                        session.add(
                            Affiliation(
                                person_id=person.id,
                                institution_id=institution.id,
                                role=aff.get("role"),
                                valid_from=_day(aff.get("valid_from")),
                                valid_to=_day(aff.get("valid_to")),
                                notes=aff.get("notes"),
                            )
                        )
            for row in targets:
                target = session.get(Target, row["id"])
                if target is None:
                    target = Target(id=row["id"], name=row["name"], kind=row["kind"])
                    session.add(target)
                for field in (
                    "name",
                    "kind",
                    "region",
                    "asset_class",
                    "unit",
                    "sign_convention",
                    "reference_period",
                    "description",
                    "meta",
                ):
                    if field in row:
                        setattr(target, field, row[field])
            session.flush()
            # CSV-owned windows are authoritative. Retain every reviewed window
            # for a reused symbol, repair changed dates/IDs, and remove withdrawn
            # source rows without touching manually managed bindings.
            desired_windows = {
                (row["symbol"], row["target_id"], "close", _day(row.get("valid_from")))
                for row in moex_rows
            }
            seeded_bindings: dict[str, list[SeriesBinding]] = {}
            for binding in session.scalars(
                select(SeriesBinding).where(
                    SeriesBinding.vendor == "moex", SeriesBinding.notes == MOEX_BINDING_NOTES
                )
            ).all():
                seeded_bindings.setdefault(binding.symbol, []).append(binding)
            for row in bindings:
                valid_from, valid_to = _day(row.get("valid_from")), _day(row.get("valid_to"))
                criteria = (
                    SeriesBinding.target_id == row["target_id"],
                    SeriesBinding.vendor == row["vendor"],
                    SeriesBinding.symbol == row["symbol"],
                    SeriesBinding.calc == row.get("calc", "close"),
                    SeriesBinding.valid_from == valid_from,
                )
                binding = session.scalar(select(SeriesBinding).where(*criteria))
                if row["vendor"] == "moex" and row.get("notes") == MOEX_BINDING_NOTES:
                    previous = seeded_bindings.get(row["symbol"], [])
                    if binding is None:
                        binding = next(
                            (
                                stale
                                for stale in previous
                                if (stale.symbol, stale.target_id, stale.calc, stale.valid_from)
                                not in desired_windows
                            ),
                            None,
                        )
                    if binding is not None:
                        if binding in previous:
                            previous.remove(binding)
                        if (
                            binding.target_id != row["target_id"]
                            and binding.target_id not in moex_target_ids
                        ):
                            old_target = session.get(Target, binding.target_id)
                            if old_target is not None:
                                old_target.meta = {
                                    **(old_target.meta or {}),
                                    "superseded_by": row["target_id"],
                                }
                        binding.target_id = row["target_id"]
                if binding is None:
                    binding = SeriesBinding(
                        **{key: row[key] for key in ("target_id", "vendor", "symbol")}
                    )
                    session.add(binding)
                for field, value in {
                    "calc": row.get("calc", "close"),
                    "valid_from": valid_from,
                    "valid_to": valid_to,
                    "quote_direction": row.get("quote_direction", "direct"),
                    "unit": row.get("unit"),
                    "priority": row.get("priority", 0),
                    "notes": row.get("notes"),
                }.items():
                    setattr(binding, field, value)
            for previous in seeded_bindings.values():
                for stale in previous:
                    session.delete(stale)
            session.flush()
            counts = {
                "people": len(people),
                "institutions": len(institutions),
                "targets": len(targets),
                "series_bindings": len(bindings),
            }
            record_event(
                session, REGISTRY_SYNC_EVENT, payload={"target_registry_version": version, **counts}
            )
        return counts
