"""Source recovery catalogue, inclusive health scope and history-preserving registry updates."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import date
from importlib.resources import files
from typing import Any

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.collectors.coverage import coverage_rows
from mi.collectors.diagnose import CLASSIFICATIONS
from mi.collectors.scope import origin_of
from mi.collectors.sources import SourceRef
from mi.db.events import record_event
from mi.db.models import LicenseClass, Source
from mi.health.queries import collect_health

CATALOGUE_NAME = "source-recovery-2026-11.json"


def recovery_catalogue() -> dict[str, dict[str, Any]]:
    return json.loads(files("mi.collectors").joinpath(CATALOGUE_NAME).read_text())


def legacy_source(slug: str) -> SourceRef | None:
    entry = recovery_catalogue().get(slug)
    if entry is None:
        return None
    return SourceRef(
        uuid.uuid5(uuid.NAMESPACE_URL, f"mi:recovery:{slug}"),
        slug,
        entry["name"],
        entry["probe_url"],
        LicenseClass(entry.get("license_class", "public")),
        {},
        "web",
    )


@dataclass(frozen=True)
class RecoveryScope:
    slug: str
    present: bool
    legacy: bool
    enabled: bool | None
    health_reasons: tuple[str, ...]


def recovery_scope(engine: Engine) -> list[RecoveryScope]:
    """Union EVERY non-ok/degraded/unvisited source (disabled included) with legacy names.

    `mi health` supplies success/yield and existing coverage supplies the actual last status.
    Keeping missing legacy names explicit avoids silently dropping unimported registry rows.
    """
    health = {row.slug: row for row in collect_health(engine).sources}
    coverage = {row.slug: row for row in coverage_rows(engine)}
    legacy = recovery_catalogue()
    result = []
    legacy_names = {slug for slug, entry in legacy.items() if entry.get("legacy", True)}
    for slug in sorted(set(health) | set(coverage) | legacy_names):
        h, c = health.get(slug), coverage.get(slug)
        reasons = []
        if h is None and c is None:
            reasons.append("absent_from_registry")
        else:
            if c is None or c.last_status != "ok":
                reasons.append(f"last_status={c.last_status if c else None}")
            if h is None or h.last_success_at is None:
                reasons.append("no_success")
            if h is None or h.documents_window == 0:
                reasons.append("zero_window_yield")
        is_legacy = slug in legacy and legacy[slug].get("legacy", True)
        if reasons or is_legacy:
            result.append(
                RecoveryScope(
                    slug,
                    h is not None or c is not None,
                    is_legacy,
                    h.enabled if h else (c.enabled if c else None),
                    tuple(reasons),
                )
            )
    return result


def apply_recovery(engine: Engine, slugs: list[str] | None = None) -> dict[str, str]:
    """Apply reviewed, checked-in decisions; preserve IDs, documents, notes and prior config.

    Needs-owner entries are explicitly disabled pending resolution, never presented as recovered.
    Missing entries are disabled rows unless a public adapter was verified in the catalogue.
    No schema changes: recovery history lives in existing JSONB and append-only events.
    """
    catalogue = recovery_catalogue()
    selected = sorted(slugs if slugs is not None else catalogue)
    unknown = set(selected) - set(catalogue)
    if unknown:
        raise ValueError(f"no reviewed recovery decision for: {', '.join(sorted(unknown))}")
    statuses = {}
    with Session(engine) as session, session.begin():
        for slug in selected:
            entry = catalogue[slug]
            status = entry["status"]
            if status not in {"recovered", "disabled", "needs-owner"}:
                raise ValueError(f"invalid recovery status for {slug}")
            if entry.get("classification") not in CLASSIFICATIONS:
                raise ValueError(f"invalid recovery classification for {slug}")
            if not entry.get("reason") or not entry.get("recheck_on"):
                raise ValueError(f"recovery reason and recheck date required for {slug}")
            statuses[slug] = status
            row = session.scalar(select(Source).where(Source.slug == slug).with_for_update())
            decision = {
                k: entry[k]
                for k in ("classification", "status", "reason", "recheck_on", "checked_at")
            }
            if date.fromisoformat(decision["recheck_on"]) < date.fromisoformat(
                decision["checked_at"][:10]
            ):
                raise ValueError(f"invalid recovery recheck date for {slug}")
            if row is None:
                row = Source(
                    slug=slug,
                    name=entry["name"],
                    url=entry["probe_url"],
                    source_type="web",
                    enabled=False,
                    license_class=LicenseClass(entry.get("license_class", "public")),
                    config={},
                    notes="Q8b: absent from runtime registry; explicitly accounted for.",
                )
                session.add(row)
                session.flush()
            cfg = dict(row.config or {})
            if cfg.get("source_recovery") == decision:
                continue
            previous = {
                "url": row.url,
                "source_type": row.source_type,
                "enabled": row.enabled,
                "config": {k: v for k, v in cfg.items() if k != "recovery_history"},
            }
            # Config history is kept in DB only; never emitted by diagnose/CLI (may hold headers).
            history = list(cfg.get("recovery_history") or [])
            history.append(previous)
            if status == "recovered":
                if origin_of(row.url) != origin_of(entry["url"]):
                    cfg.pop("request_headers", None)
                    metadata = dict(cfg.get("metadata") or {})
                    metadata.pop("storage_state_path", None)
                    cfg["metadata"] = metadata
                row.url = entry["url"]
                row.source_type = entry["source_type"]
                cfg.update(entry["config"])
                # Reviewed public routes were probed with normal certificate verification.
                # Do not carry an old TLS bypass/pin into the repaired adapter.
                cfg["verify_tls"] = True
                cfg.pop("tls_trust", None)
                if cfg.get("access_mode") != "public_cffi":
                    cfg.pop("impersonate", None)
                row.enabled = True
            else:
                row.enabled = False
            cfg["source_recovery"] = decision
            cfg["recovery_history"] = history
            row.config = cfg
            row.notes = "\n".join(
                filter(
                    None,
                    [
                        row.notes,
                        f"Q8b {decision['checked_at']}: {status}; {decision['reason']}; recheck {decision['recheck_on']}.",
                    ],
                )
            )
            record_event(
                session.connection(),
                "collector.source_recovery",
                entity_type="source",
                entity_id=row.id,
                actor="q8b-source-recovery",
                payload={"slug": slug, **decision},
            )
    return statuses
