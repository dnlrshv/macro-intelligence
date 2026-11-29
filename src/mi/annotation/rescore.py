"""Offline teacher-attempt scoring and matched comparisons by document revision.

Use the stored validation record for observed entity losses when it is available. Revalidate
older records from their raw or normalized output and report missing attempts separately.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Any

from mi.annotation.selection import (
    SelectionPolicy,
    boilerplate_features,
    has_synthesized_title,
    prefilter_reason,
)
from mi.annotation.store import (
    ResolutionCache,
    _coerce_as_of_date,
    _lookup_target_matches,
    _resolve_entity_with_lookup,
)
from mi.annotation.validation import canonical_measure, validate_annotation_v2
from mi.core.forecast_key import normalise_text
from mi.db.models import SeriesBinding, Target
from mi.extraction.contracts import AnnotationEntityPayloadV4
from mi.registry.loader import target_seeds
from mi.registry.matching import (
    binding_in_window,
    canonical_target_key,
    match_target_name,
    normalize_name,
)

STORE_SIDE_ENTITY_KEYS = (
    "resolved_target_id",
    "resolved_unresolved_text",
    "target_masked",
    "ordinal",
)
LIMITATION = (
    "Entity counts use stored validation when available, including historical store-side drops. "
    "Other attempts are re-validated offline. Without raw or stored output, an attempt cannot "
    "be re-validated. Prompt v1 outputs are checked against the current quote and entity limits."
)
TASK_ANNOTATION = "annotation"
TASK_TRIAGE = "triage"

# Per (seat, document revision) annotation status, best first.
STATUS_RANK = {"v2_kept": 3, "v2_discarded": 3, "unrecoverable": 2, "prefilter_skipped": 1}
RESCORABLE = ("v2_kept", "v2_discarded")

DocKey = tuple[str, str | None]  # (doc_id, content_version)
SignalKey = tuple[str, str | None, str, str | None]  # target, signal, measure, horizon


def doc_label(key: DocKey) -> str:
    doc_id, version = key
    return doc_id if version is None else f"{doc_id}@{version}"


def parse_pair(text: str) -> tuple[str, str]:
    """``"A,B"`` -> ``("A", "B")``; two distinct non-empty seat names."""
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2 or not all(parts) or parts[0] == parts[1]:
        raise ValueError(f"comparison {text!r} must be two different seats as SEAT_A,SEAT_B")
    return parts[0], parts[1]


@dataclass
class SeatStats:
    seat: str
    attempts: int = 0
    documents: set[str] = field(default_factory=set)
    prefilter_skipped: int = 0
    boilerplate_feature_hits: int = 0
    v1_ok: int = 0
    v1_discarded: int = 0
    v2_kept: int = 0
    v2_discarded: int = 0
    unrecoverable: int = 0
    entities_in: int = 0
    entities_kept: int = 0
    compared_entities_kept: int = 0
    dropped_by_reason: Counter[str] = field(default_factory=Counter)
    reanchored: int = 0
    repaired_quotes: int = 0
    repaired_surfaces: int = 0
    surface_reanchored: int = 0
    annotations_with_drops: int = 0
    unresolved_text_not_in_document: int = 0
    unresolved_text_cleared: int = 0
    view_call_entities: int = 0
    v2_discard_reasons: Counter[str] = field(default_factory=Counter)
    skipped_documents: list[str] = field(default_factory=list)
    failed_requests: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        sent = self.attempts - self.prefilter_skipped
        return {
            "seat": self.seat,
            "attempts": self.attempts,
            "documents": len(self.documents),
            "prefilter_skipped": self.prefilter_skipped,
            "attempts_after_prefilter": sent,
            "boilerplate_feature_hits": self.boilerplate_feature_hits,
            "v1_ok": self.v1_ok,
            "v1_discarded": self.v1_discarded,
            "v2_kept": self.v2_kept,
            "v2_discarded": self.v2_discarded,
            "unrecoverable": self.unrecoverable,
            "entities_in": self.entities_in,
            "entities_kept": self.entities_kept,
            "entities_dropped": sum(self.dropped_by_reason.values()),
            "dropped_by_reason": dict(sorted(self.dropped_by_reason.items())),
            "reanchored_quotes": self.reanchored,
            "reanchored_surfaces": self.surface_reanchored,
            "repaired_quotes": self.repaired_quotes,
            "repaired_surfaces": self.repaired_surfaces,
            "final_entities_survived": self.entities_kept,
            "annotations_with_drops": self.annotations_with_drops,
            # Entities whose unresolved_text the document lacks: dropped (reason
            # unresolved_text_not_in_document) or, with a canonical_id, kept with the text
            # cleared (unresolved_text_cleared).
            "unresolved_text_not_in_document": self.unresolved_text_not_in_document,
            "unresolved_text_cleared": self.unresolved_text_cleared,
            "view_call_entities": self.view_call_entities,
            "mean_entities_kept": round(self.compared_entities_kept / self.v2_kept, 2)
            if self.v2_kept
            else None,
            "v2_discard_reasons": dict(sorted(self.v2_discard_reasons.items())),
            "skipped_documents": self.skipped_documents,
            "failed_requests": self.failed_requests,
        }


@dataclass
class TriageStats:
    seat: str
    decisions: int = 0
    worth: int = 0
    classes: Counter[str] = field(default_factory=Counter)
    boilerplate_feature_hits_marked_worth: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "seat": self.seat,
            "decisions": self.decisions,
            "worth_annotating": self.worth,
            "not_worth": self.decisions - self.worth,
            "doc_classes": dict(sorted(self.classes.items())),
            "boilerplate_feature_hits_marked_worth": self.boilerplate_feature_hits_marked_worth,
        }


@dataclass
class AnnotationDoc:
    """One seat's re-scored output for one document revision (the comparison unit)."""

    status: str  # v2_kept | v2_discarded | unrecoverable | prefilter_skipped
    file: str
    event_type: str | None = None
    targets: set[str] = field(default_factory=set)
    signals: dict[SignalKey, set[int]] = field(default_factory=dict)
    surfaces: set[str] = field(default_factory=set)
    entities_kept: int = 0
    dropped_by_reason: Counter[str] = field(default_factory=Counter)


@dataclass
class TriageDoc:
    """All entries of one triage seat for one document revision."""

    verdicts: Counter[tuple[bool, str | None]] = field(default_factory=Counter)
    missing: int = 0
    boilerplate_hit: bool = False

    @property
    def conflict(self) -> bool:
        return len(self.verdicts) > 1

    @property
    def decision(self) -> tuple[bool, str | None] | None:
        """The seat's decision, or None when it is missing or conflicting."""
        return next(iter(self.verdicts)) if len(self.verdicts) == 1 else None


@dataclass
class RescoreReport:
    directory: str
    policy: SelectionPolicy
    seats: dict[str, SeatStats] = field(default_factory=dict)
    triage: dict[str, TriageStats] = field(default_factory=dict)
    documents: set[str] = field(default_factory=set)
    skipped_documents: set[str] = field(default_factory=set)
    files: int = 0
    annotation_docs: dict[str, dict[DocKey, AnnotationDoc]] = field(default_factory=dict)
    repeated_attempts: Counter[str] = field(default_factory=Counter)
    triage_docs: dict[str, dict[DocKey, TriageDoc]] = field(default_factory=dict)
    triage_entries: Counter[str] = field(default_factory=Counter)
    compare: list[tuple[str, str]] | None = None
    compare_triage: list[tuple[str, str]] | None = None

    def availability(self) -> dict[str, list[dict[str, Any]]]:
        annotation = []
        for seat in sorted(self.annotation_docs):
            statuses = Counter(d.status for d in self.annotation_docs[seat].values())
            annotation.append(
                {
                    "seat": seat,
                    "attempts": self.seats[seat].attempts,
                    "document_revisions": len(self.annotation_docs[seat]),
                    "rescorable": statuses["v2_kept"] + statuses["v2_discarded"],
                    "unrecoverable": statuses["unrecoverable"],
                    "prefilter_skipped": statuses["prefilter_skipped"],
                    "repeated_attempts": self.repeated_attempts[seat],
                }
            )
        triage = []
        for seat in sorted(self.triage_docs):
            docs = self.triage_docs[seat].values()
            triage.append(
                {
                    "seat": seat,
                    "entries": self.triage_entries[seat],
                    "decisions": sum(d.decision is not None for d in docs),
                    "missing_verdicts": sum(not d.verdicts and d.missing > 0 for d in docs),
                    "conflicts": sum(d.conflict for d in docs),
                    "duplicate_entries": sum(
                        sum(d.verdicts.values()) - 1 for d in docs if d.decision is not None
                    ),
                }
            )
        return {TASK_ANNOTATION: annotation, TASK_TRIAGE: triage}

    def comparisons(self) -> dict[str, list[dict[str, Any]]]:
        return {
            TASK_ANNOTATION: [
                *(
                    _compare_annotation(self.annotation_docs, a, b)
                    for a, b in self._pairs(self.compare, self.annotation_docs)
                ),
                *self._no_pairs_note(self.compare, self.annotation_docs, TASK_ANNOTATION),
            ],
            TASK_TRIAGE: [
                *(
                    _compare_triage(self.triage_docs, a, b)
                    for a, b in self._pairs(self.compare_triage, self.triage_docs)
                ),
                *self._no_pairs_note(self.compare_triage, self.triage_docs, TASK_TRIAGE),
            ],
        }

    @staticmethod
    def _pairs(
        requested: list[tuple[str, str]] | None, present: Mapping[str, Any]
    ) -> list[tuple[str, str]]:
        if requested is not None:
            return list(requested)
        return list(combinations(sorted(present), 2))

    @staticmethod
    def _no_pairs_note(
        requested: list[tuple[str, str]] | None, present: Mapping[str, Any], task: str
    ) -> list[dict[str, Any]]:
        if requested is not None or len(present) >= 2:
            return []
        return [
            {
                "task": task,
                "seats": sorted(present),
                "available": False,
                "reason": f"fewer than two seats with outputs on task {task} "
                f"({len(present)} present)",
            }
        ]

    def as_dict(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "files": self.files,
            "documents": len(self.documents),
            "documents_prefilter_skipped": len(self.skipped_documents),
            "policy": self.policy.as_dict(),
            "seats": [self.seats[s].as_dict() for s in sorted(self.seats)],
            "triage": [self.triage[s].as_dict() for s in sorted(self.triage)],
            "availability": self.availability(),
            "comparisons": self.comparisons(),
            "limitation": LIMITATION,
            "paid_calls": 0,
        }


def _unavailable(task: str, a: str, b: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {"task": task, "seats": [a, b], "available": False, "reason": reason, **extra}


def _no_outputs_reason(
    docs: Mapping[str, Mapping[DocKey, Any]], a: str, b: str, task: str
) -> str | None:
    missing = [s for s in (a, b) if not docs.get(s)]
    if not missing:
        return None
    return "; ".join(f"no outputs for seat {s} on task {task}" for s in missing)


def _overlap(left: Sequence[Mapping], right: Sequence[Mapping]) -> dict[str, Any]:
    shared = only_left = only_right = directions = 0
    for a, b in zip(left, right, strict=True):
        common = a.keys() & b.keys()
        shared += len(common)
        only_left += len(a.keys() - b.keys())
        only_right += len(b.keys() - a.keys())
        directions += sum(a[key] == b[key] for key in common)
    union = shared + only_left + only_right
    return {
        "shared": shared,
        "only_left": only_left,
        "only_right": only_right,
        "jaccard": round(shared / union, 3) if union else None,
        "direction_compared": shared,
        "direction_agree": directions,
    }


def _compare_annotation(
    docs: Mapping[str, Mapping[DocKey, AnnotationDoc]], a: str, b: str
) -> dict[str, Any]:
    reason = _no_outputs_reason(docs, a, b, TASK_ANNOTATION)
    if reason:
        return _unavailable(TASK_ANNOTATION, a, b, reason)
    da, db = docs[a], docs[b]
    rescorable = {
        s: {k for k, d in seat_docs.items() if d.status in RESCORABLE}
        for s, seat_docs in ((a, da), (b, db))
    }
    matched = sorted(rescorable[a] & rescorable[b], key=doc_label)
    # Per seat: revisions the other seat has a re-scorable output for but this one does not.
    unavailable: dict[str, dict[str, Any]] = {}
    for seat, mine, other in ((a, da, rescorable[b]), (b, db, rescorable[a])):
        gaps = sorted(other - rescorable[seat], key=doc_label)
        unavailable[seat] = {
            "unrecoverable": [
                doc_label(k) for k in gaps if k in mine and mine[k].status == "unrecoverable"
            ],
            "prefilter_skipped": sum(
                k in mine and mine[k].status == "prefilter_skipped" for k in gaps
            ),
            "not_attempted": sum(k not in mine for k in gaps),
        }
    both_skipped = sum(
        da[k].status == "prefilter_skipped" == db[k].status for k in set(da) & set(db)
    )
    if not matched:
        no_rescorable = [s for s in (a, b) if not rescorable[s]]
        if no_rescorable:
            reason = "; ".join(
                f"no re-scorable outputs for seat {s} on task {TASK_ANNOTATION}"
                for s in no_rescorable
            )
        else:
            reason = "no document revision with re-scorable outputs from both seats"
        return _unavailable(
            TASK_ANNOTATION,
            a,
            b,
            reason,
            unavailable_by_seat=unavailable,
            prefilter_skipped_both=both_skipped,
        )
    per_seat: dict[str, dict[str, Any]] = {}
    for seat, seat_docs in ((a, da), (b, db)):
        rows = [seat_docs[k] for k in matched]
        dropped: Counter[str] = Counter()
        for row in rows:
            dropped.update(row.dropped_by_reason)
        per_seat[seat] = {
            "v2_kept": sum(r.status == "v2_kept" for r in rows),
            "v2_discarded": sum(r.status == "v2_discarded" for r in rows),
            "entities_kept": sum(r.entities_kept for r in rows),
            "entities_dropped": sum(dropped.values()),
            "dropped_by_reason": dict(sorted(dropped.items())),
        }
    both_kept = [k for k in matched if da[k].status == db[k].status == "v2_kept"]
    event_agree = sum(da[k].event_type == db[k].event_type for k in both_kept)

    targets = _overlap(
        [dict.fromkeys(da[k].targets) for k in both_kept],
        [dict.fromkeys(db[k].targets) for k in both_kept],
    )
    registry = _overlap(
        [dict.fromkeys(target for target, _, _, _ in da[k].signals) for k in both_kept],
        [dict.fromkeys(target for target, _, _, _ in db[k].signals) for k in both_kept],
    )
    signals = _overlap([da[k].signals for k in both_kept], [db[k].signals for k in both_kept])
    registry.update(
        direction_compared=signals["direction_compared"],
        direction_agree=signals["direction_agree"],
    )
    surfaces = _overlap(
        [dict.fromkeys(da[k].surfaces) for k in both_kept],
        [dict.fromkeys(db[k].surfaces) for k in both_kept],
    )
    return {
        "task": TASK_ANNOTATION,
        "seats": [a, b],
        "available": True,
        "reason": None,
        "documents_matched": len(matched),
        "matched_documents": [doc_label(k) for k in matched],
        "per_seat": per_seat,
        "unavailable_by_seat": unavailable,
        "prefilter_skipped_both": both_skipped,
        "agreement": {
            "both_kept": len(both_kept),
            "event_type_agree": event_agree,
            "targets_shared": targets["shared"],
            "targets_only": {a: targets["only_left"], b: targets["only_right"]},
            "target_jaccard": targets["jaccard"],
            "direction_compared": signals["direction_compared"],
            "direction_agree": signals["direction_agree"],
            "registry_targets": registry,
            "signals": signals,
            "surfaces": {
                key: surfaces[key] for key in ("shared", "only_left", "only_right", "jaccard")
            },
        },
    }


def _compare_triage(
    docs: Mapping[str, Mapping[DocKey, TriageDoc]], a: str, b: str
) -> dict[str, Any]:
    decided: dict[str, dict[DocKey, tuple[bool, str | None]]] = {a: {}, b: {}}
    for seat in (a, b):
        for k, d in docs.get(seat, {}).items():
            if (decision := d.decision) is not None:
                decided[seat][k] = decision
    missing = [s for s in (a, b) if not decided[s]]
    if missing:
        return _unavailable(
            TASK_TRIAGE,
            a,
            b,
            "; ".join(f"no decisions for seat {s} on task {TASK_TRIAGE}" for s in missing),
        )
    matched = sorted(decided[a].keys() & decided[b].keys(), key=doc_label)
    only = {
        a: len(decided[a].keys() - decided[b].keys()),
        b: len(decided[b].keys() - decided[a].keys()),
    }
    if not matched:
        return _unavailable(
            TASK_TRIAGE,
            a,
            b,
            "no document revision decided by both seats",
            decided_by_one_only=only,
        )
    confusion = {"yes_yes": 0, "yes_no": 0, "no_yes": 0, "no_no": 0}
    class_agree = 0
    for k in matched:
        (wa, ca), (wb, cb) = decided[a][k], decided[b][k]
        confusion[f"{'yes' if wa else 'no'}_{'yes' if wb else 'no'}"] += 1
        class_agree += ca == cb
    worth_agree = confusion["yes_yes"] + confusion["no_no"]
    return {
        "task": TASK_TRIAGE,
        "seats": [a, b],
        "available": True,
        "reason": None,
        "documents_matched": len(matched),
        "matched_documents": [doc_label(k) for k in matched],
        "worth_annotating_agree": worth_agree,
        "worth_annotating_agreement_rate": round(worth_agree / len(matched), 3),
        # Rows: seats[0]'s worth_annotating; columns: seats[1]'s ("yes_no": a yes, b no).
        "confusion": confusion,
        "doc_class_agree": class_agree,
        "decided_by_one_only": only,
    }


def _strip_store_keys(annotation: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(annotation)
    entities = out.get("entities")
    if isinstance(entities, list):
        out["entities"] = [
            {k: v for k, v in e.items() if k not in STORE_SIDE_ENTITY_KEYS}
            if isinstance(e, Mapping)
            else e
            for e in entities
        ]
    return out


def _triage_entries(record: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    raw = record.get("triage")
    if isinstance(raw, Mapping):
        return [(str(raw.get("seat") or record.get("seat") or "triage"), raw)]
    if isinstance(raw, list):
        return [(str(t.get("seat") or "triage"), t) for t in raw if isinstance(t, Mapping)]
    return []


def _version(value: Any) -> str | None:
    return None if value is None else str(value)


class _SeededResolver:
    """Replay the store's typed resolver against the tracked registry without a database."""

    def __init__(self) -> None:
        target_rows, binding_rows, _ = target_seeds()
        self.targets = {row["id"]: Target(**row) for row in target_rows}
        self.moex_bindings: list[SeriesBinding] = []
        self.bindings_by_symbol: dict[str, list[SeriesBinding]] = {}
        self.cache: ResolutionCache = {}
        for row in binding_rows:
            binding = SeriesBinding(
                **{key: row[key] for key in ("target_id", "vendor", "symbol")},
                valid_from=_coerce_as_of_date(row.get("valid_from")),
                valid_to=_coerce_as_of_date(row.get("valid_to")),
            )
            self.bindings_by_symbol.setdefault(normalise_text(binding.symbol), []).append(binding)
            if binding.vendor == "moex":
                self.moex_bindings.append(binding)

    def lookup(
        self, candidate: str, kind: str | None, as_of: date | None
    ) -> tuple[Target | None, tuple[str, ...]]:
        def match_name(allowed, rejected):
            return match_target_name(
                candidate,
                self.targets,
                self.moex_bindings,
                as_of=as_of,
                target_kinds=allowed,
                rejected=rejected,
            )

        direct = self.targets.get(canonical_target_key(candidate))
        matches = []
        if direct is None:
            for binding in self.bindings_by_symbol.get(normalise_text(candidate), ()):
                target = self.targets.get(binding.target_id)
                if (
                    target is not None
                    and binding_in_window(binding, as_of)
                    and not (target.meta or {}).get("superseded_by")
                ):
                    matches.append((target, binding.vendor))
        return _lookup_target_matches(direct, matches, match_name, kind)

    def is_security(self, target_id: str) -> bool:
        return self.targets[target_id].kind in {"stock", "equity"}

    def resolve(
        self, entity: Mapping[str, Any], as_of: date | None, *, context: str = ""
    ) -> str | None:
        candidate = AnnotationEntityPayloadV4.model_construct(
            kind=entity.get("kind"),
            canonical_id=entity.get("canonical_id"),
            unresolved_text=entity.get("unresolved_text"),
            sector_code=entity.get("sector_code"),
            measure=entity.get("measure"),
            evidence_quote=entity.get("evidence_quote"),
            label_en=entity.get("label_en"),
        )
        target, _ = _resolve_entity_with_lookup(
            self.lookup, candidate, as_of=as_of, cache=self.cache, context=context
        )
        return target


def _record_signals(
    doc: AnnotationDoc,
    entities: Sequence[Any],
    stored_rows: Any,
    ordinals: Sequence[int],
    resolver: _SeededResolver,
    as_of: date | None,
    context: str,
) -> None:
    registry_ids = {
        row.get("ordinal", index): row.get("target_id")
        for index, row in enumerate(stored_rows or ())
        if isinstance(row, Mapping) and "target_id" in row
    }
    for ordinal, entity in zip(ordinals, entities, strict=True):
        if not isinstance(entity, Mapping) or entity.get("direction") not in (-1, 0, 1):
            continue
        direction = entity["direction"]
        signal = entity.get("signal_type") or entity.get("view_call") or "actual"
        horizon = entity.get("expected_horizon")
        if ordinal in registry_ids:
            registry_id = registry_ids[ordinal]
        elif "resolved_target_id" in entity or "target_id" in entity:
            registry_id = entity.get("resolved_target_id", entity.get("target_id"))
        else:
            registry_id = resolver.resolve(entity, as_of, context=context)
        if isinstance(registry_id, str) and registry_id:
            doc.signals.setdefault(
                (registry_id, signal, canonical_measure(entity.get("measure")), horizon), set()
            ).add(direction)

        surface_key = None
        if surface := entity.get("unresolved_text"):
            surface_id = resolver.resolve(
                {**entity, "canonical_id": None, "sector_code": None}, as_of, context=context
            )
            surface_key = (
                f"id:{surface_id}"
                if surface_id
                else f"text:{normalize_name(normalise_text(surface))}"
            )
            doc.surfaces.add(surface_key)

        canonical = registry_id or entity.get("canonical_id")
        target = f"id:{canonical}" if canonical else surface_key
        if target is not None:
            doc.targets.add(target)


def _surviving_repairs(validation: Mapping[str, Any], field: str) -> int:
    repair = validation.get("reask")
    if not isinstance(repair, Mapping):
        return 0
    if f"fixed_{field}" in repair:
        return len(repair[f"fixed_{field}"])
    if validation.get("status") == "discarded" or not validation.get("entities_kept"):
        return 0
    # Historical records marked quotes fixed on anchoring alone. Use final drops to
    # distinguish them from replacements which also survived entity validation.
    dropped = {
        item.get("index") for item in validation.get("dropped") or () if isinstance(item, Mapping)
    }
    try:
        replaced = {int(index) for index in repair.get(field) or ()}
    except (TypeError, ValueError):
        return 0
    if field == "quotes":
        replaced &= set(repair.get("fixed") or ())
    return len(replaced - dropped)


def _record_annotation_doc(
    report: RescoreReport, seat: str, key: DocKey, doc: AnnotationDoc
) -> None:
    seat_docs = report.annotation_docs.setdefault(seat, {})
    previous = seat_docs.get(key)
    if previous is not None:
        report.repeated_attempts[seat] += 1
        if STATUS_RANK[doc.status] < STATUS_RANK[previous.status]:
            return  # keep the better (re-scorable) earlier attempt
    seat_docs[key] = doc  # else the later attempt replaces it


def rescore_directory(
    directory: Path,
    *,
    policy: SelectionPolicy | None = None,
    compare: Sequence[tuple[str, str]] | None = None,
    compare_triage: Sequence[tuple[str, str]] | None = None,
) -> RescoreReport:
    """Re-score every ``*.json`` attempt file in ``directory`` (see the module docstring).

    ``compare`` / ``compare_triage``: seat pairs for the matched comparisons per task; None
    compares every pair of seats present for that task.
    """
    policy = policy or SelectionPolicy()
    if not directory.is_dir():
        raise ValueError(f"{directory} is not a directory")
    report = RescoreReport(
        str(directory),
        policy,
        compare=None if compare is None else list(compare),
        compare_triage=None if compare_triage is None else list(compare_triage),
    )
    resolver = _SeededResolver()
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path.name}: not a JSON attempt record ({exc})") from exc
        if not isinstance(record, Mapping) or (
            "clean_text" not in record and record.get("status") != "failed"
        ):
            continue
        report.files += 1
        text = record.get("clean_text") or ""
        title = record.get("title")
        doc_id = str(record.get("doc_id") or path.stem)
        record_version = _version(record.get("content_version"))
        report.documents.add(doc_id)
        features = boilerplate_features(record.get("url"), title, text)
        for seat, decision in _triage_entries(record):
            key = (doc_id, _version(decision.get("content_version", record_version)))
            report.triage_entries[seat] += 1
            tdoc = report.triage_docs.setdefault(seat, {}).setdefault(key, TriageDoc())
            tdoc.boilerplate_hit = tdoc.boilerplate_hit or bool(features["boilerplate_hit"])
            worth = decision.get("worth_annotating")
            if isinstance(worth, bool):
                doc_class = decision.get("doc_class")
                tdoc.verdicts[(worth, None if doc_class is None else str(doc_class))] += 1
            else:
                tdoc.missing += 1  # no verdict: unavailable, never a negative
        seat = str(record.get("seat") or "unknown")
        if "annotation" not in record and "raw_output" not in record and "ok" not in record:
            continue  # a triage-only record
        key = (doc_id, record_version)
        stats = report.seats.setdefault(seat, SeatStats(seat))
        stats.attempts += 1
        stats.documents.add(doc_id)
        stats.boilerplate_feature_hits += features["boilerplate_hit"]
        if record.get("ok"):
            stats.v1_ok += 1
        else:
            stats.v1_discarded += 1
        nested = record.get("data")
        nested = nested if isinstance(nested, Mapping) else {}
        validation = nested.get("validation") or record.get("validation")
        validation = validation if isinstance(validation, Mapping) else None
        stored = record.get("annotation") or nested.get("annotation")
        raw = record.get("raw_output", nested.get("raw_output"))
        if record.get("status") == "failed" and validation is None:
            stats.failed_requests.append(path.name)
            if stored is None and raw is None:
                stats.unrecoverable += 1
                _record_annotation_doc(report, seat, key, AnnotationDoc("unrecoverable", path.name))
                continue
        prefiltered = (
            prefilter_reason(
                text,
                policy,
                title=title,
                title_synthesized=has_synthesized_title(
                    doc_type=record.get("doc_type"),
                    source_type=record.get("source_type"),
                    meta=record.get("meta"),
                    url=record.get("url"),
                ),
            )
            is not None
        )
        if prefiltered:
            stats.prefilter_skipped += 1
            stats.skipped_documents.append(path.name)
            report.skipped_documents.add(doc_id)
            _record_annotation_doc(report, seat, key, AnnotationDoc("prefilter_skipped", path.name))

        schema = (nested.get("identity") or {}).get("schema_version") or record.get(
            "schema_version"
        )
        original = stored if isinstance(stored, Mapping) else raw
        candidate = _strip_store_keys(original) if isinstance(original, Mapping) else original
        try:
            as_of = _coerce_as_of_date(record.get("published_at") or record.get("available_at"))
        except (TypeError, ValueError):
            as_of = None  # Legacy attempts can lack a usable date.

        def resolve_signal_target(_index, entity, as_of=as_of, text=text):
            return resolver.resolve(entity.model_dump(mode="json"), as_of, context=text)

        outcome = None
        if candidate is not None and not prefiltered and validation is None:
            outcome = validate_annotation_v2(
                candidate,
                text,
                title=title,
                schema_version=schema if schema in {"v3", "v4"} else "v2",
                resolve_signal_target=resolve_signal_target,
                is_resolved_security=resolver.is_security,
            )
        saved_counts = validation or (outcome.record() if outcome is not None else {})
        stats.entities_in += saved_counts.get("entities_in", 0)
        stats.entities_kept += saved_counts.get("entities_kept", 0)
        stats.reanchored += len(saved_counts.get("reanchored") or ())
        stats.surface_reanchored += len(saved_counts.get("surface_reanchored") or ())
        stats.repaired_quotes += _surviving_repairs(saved_counts, "quotes")
        stats.repaired_surfaces += _surviving_repairs(saved_counts, "surfaces")
        stats.unresolved_text_not_in_document += len(
            saved_counts.get("unresolved_text_not_in_document") or ()
        )
        stats.unresolved_text_cleared += len(saved_counts.get("unresolved_text_cleared") or ())
        dropped = Counter(
            item["reason"]
            for item in saved_counts.get("dropped", [])
            if isinstance(item, Mapping) and isinstance(item.get("reason"), str)
        )
        difference = saved_counts.get("dropped_entities", 0) - sum(dropped.values())
        if difference > 0:
            dropped["unspecified"] += difference
        stats.annotations_with_drops += bool(dropped)
        stats.dropped_by_reason.update(dropped)
        if prefiltered:
            continue
        if outcome is None and validation is None:
            stats.unrecoverable += 1
            _record_annotation_doc(report, seat, key, AnnotationDoc("unrecoverable", path.name))
            continue
        if (validation is not None and validation.get("status") == "discarded") or (
            validation is None and outcome is not None and not outcome.ok
        ):
            error = saved_counts.get("error") or "invalid"
            stats.v2_discarded += 1
            stats.v2_discard_reasons[error.split(":", 1)[0][:80]] += 1
            _record_annotation_doc(report, seat, key, AnnotationDoc("v2_discarded", path.name))
            continue
        stats.v2_kept += 1
        stats.compared_entities_kept += saved_counts.get("entities_kept", 0)
        adoc = AnnotationDoc(
            "v2_kept",
            path.name,
            entities_kept=saved_counts.get("entities_kept", 0),
            dropped_by_reason=dropped,
        )
        ordinals = None
        if isinstance(stored, Mapping) and validation is not None:
            adoc.event_type = stored.get("event_type")
            entities = stored.get("entities") or ()
        elif outcome is not None and outcome.payload is not None:
            adoc.event_type = outcome.payload.event_type.value
            ordinals = []
            entities = []
            for index, entity in zip(outcome.kept_indexes, outcome.payload.entities, strict=True):
                source = original["entities"][index]
                ordinals.append(source.get("ordinal", index))
                item = entity.model_dump(mode="json")
                if isinstance(stored, Mapping) and "resolved_target_id" in source:
                    item["resolved_target_id"] = source["resolved_target_id"]
                entities.append(item)
        else:
            entities = record.get("stored_entities") or ()
        stats.view_call_entities += sum(
            isinstance(e, Mapping) and e.get("view_call") is not None for e in entities
        )
        if ordinals is None:
            ordinals = [
                entity.get("ordinal", index) if isinstance(entity, Mapping) else index
                for index, entity in enumerate(entities)
            ]
        _record_signals(
            adoc, entities, record.get("stored_entities"), ordinals, resolver, as_of, text
        )
        _record_annotation_doc(report, seat, key, adoc)
    for seat, seat_docs in report.triage_docs.items():
        tstats = report.triage.setdefault(seat, TriageStats(seat))
        for tdoc in seat_docs.values():
            verdict = tdoc.decision
            if verdict is None:
                continue  # missing or conflicting: not a decision
            is_worth, doc_class = verdict
            tstats.decisions += 1
            tstats.worth += int(is_worth)
            tstats.classes[str(doc_class)] += 1
            tstats.boilerplate_feature_hits_marked_worth += int(is_worth and tdoc.boilerplate_hit)
    return report


def _fmt_seat_counts(values: Mapping[str, Any]) -> str:
    return ", ".join(f"{seat} {value}" for seat, value in values.items())


def _render_comparison(c: Mapping[str, Any]) -> list[str]:
    head = f"  {c['task']} {' vs '.join(c['seats']) or '(no pair)'}"
    if not c["available"]:
        lines = [f"{head}: UNAVAILABLE ({c['reason']})"]
        for seat, gap in (c.get("unavailable_by_seat") or {}).items():
            lines.append(
                f"    {seat} lacks: unrecoverable {gap['unrecoverable'] or 'none'}, "
                f"pre-filter skipped {gap['prefilter_skipped']}, not attempted "
                f"{gap['not_attempted']}"
            )
        if c.get("decided_by_one_only"):
            lines.append(
                f"    decided by one seat only: {_fmt_seat_counts(c['decided_by_one_only'])}"
            )
        return lines
    n = c["documents_matched"]
    if c["task"] == TASK_TRIAGE:
        conf = c["confusion"]
        a, b = c["seats"]
        return [
            f"{head}: {n} matched revisions; worth_annotating agree {c['worth_annotating_agree']}/"
            f"{n}; doc_class agree {c['doc_class_agree']}/{n}",
            f"    confusion ({a} rows, {b} columns): yes/yes {conf['yes_yes']}, yes/no "
            f"{conf['yes_no']}, no/yes {conf['no_yes']}, no/no {conf['no_no']}",
            f"    decided by one seat only: {_fmt_seat_counts(c['decided_by_one_only'])}",
        ]
    lines = [f"{head}: {n} matched revisions"]
    for seat, s in c["per_seat"].items():
        lines.append(
            f"    {seat}: v2 kept {s['v2_kept']}/{n}, discarded {s['v2_discarded']}, entities "
            f"kept {s['entities_kept']}, dropped {s['dropped_by_reason'] or 0}"
        )
    for seat, gap in c["unavailable_by_seat"].items():
        if gap["unrecoverable"] or gap["prefilter_skipped"] or gap["not_attempted"]:
            lines.append(
                f"    {seat} lacks: unrecoverable {gap['unrecoverable'] or 'none'}, "
                f"pre-filter skipped {gap['prefilter_skipped']}, not attempted "
                f"{gap['not_attempted']}"
            )
    ag = c["agreement"]
    lines.append(
        f"    both kept {ag['both_kept']}: event_type agree {ag['event_type_agree']}/"
        f"{ag['both_kept']}; targets shared {ag['targets_shared']}, only "
        f"{_fmt_seat_counts(ag['targets_only'])} (jaccard {ag['target_jaccard']})"
    )
    for key, label in (
        ("registry_targets", "registry IDs"),
        ("signals", "target + signal type + measure + horizon"),
        ("surfaces", "normalized surfaces"),
    ):
        scores = ag[key]
        lines.append(
            f"    {label}: shared {scores['shared']}, "
            f"only {c['seats'][0]} {scores['only_left']}, {c['seats'][1]} {scores['only_right']} "
            f"(jaccard {scores['jaccard']})"
        )
        if key == "signals":
            lines[-1] += (
                f"; direction agree {scores['direction_agree']}/{scores['direction_compared']}"
            )
    return lines


def render_text(report: RescoreReport) -> str:
    data = report.as_dict()
    lines = [
        f"Re-score of {data['directory']}: {data['files']} attempts, {data['documents']} documents "
        f"({data['documents_prefilter_skipped']} pre-filter skips at min_chars "
        f"{report.policy.min_chars}). No model calls.",
        "",
        f"{'seat':<26}{'att':>5}{'skip':>6}{'v1 ok':>7}{'v2 kept':>9}{'v2 disc':>9}{'unrec':>7}"
        f"{'ent in':>8}{'kept':>6}{'drop':>6}{'re-anch':>9}",
    ]
    for seat in data["seats"]:
        lines.append(
            f"{seat['seat']:<26}{seat['attempts']:>5}{seat['prefilter_skipped']:>6}"
            f"{seat['v1_ok']:>7}{seat['v2_kept']:>9}{seat['v2_discarded']:>9}"
            f"{seat['unrecoverable']:>7}{seat['entities_in']:>8}{seat['entities_kept']:>6}"
            f"{seat['entities_dropped']:>6}{seat['reanchored_quotes']:>9}"
        )
    for seat in data["seats"]:
        lines.append(
            f"  {seat['seat']}: repaired quotes {seat['repaired_quotes']}, "
            f"repaired surfaces {seat['repaired_surfaces']}, "
            f"final entity survival {seat['final_entities_survived']}/{seat['entities_in']}"
        )
        if seat["failed_requests"]:
            lines.append(f"  {seat['seat']}: failed request records {seat['failed_requests']}")
        if seat["dropped_by_reason"] or seat["v2_discard_reasons"]:
            lines.append(
                f"  {seat['seat']}: dropped {seat['dropped_by_reason']}; "
                f"discarded {seat['v2_discard_reasons']}"
            )
        if seat["unresolved_text_cleared"]:
            lines.append(
                f"  {seat['seat']}: {seat['unresolved_text_cleared']} ungrounded unresolved_text "
                "cleared (kept under canonical_id)"
            )
    if data["triage"]:
        lines += ["", "Triage decisions (one per seat and document revision):"]
        for t in data["triage"]:
            lines.append(
                f"  {t['seat']}: {t['decisions']} decisions, {t['worth_annotating']} worth "
                f"annotating, classes {t['doc_classes']}"
            )
    else:
        lines += ["", "Triage decisions: none in this directory (no triage seat outputs)."]
    avail = data["availability"]
    lines += ["", "Availability by task (per document revision):"]
    if avail[TASK_ANNOTATION]:
        for s in avail[TASK_ANNOTATION]:
            lines.append(
                f"  annotation {s['seat']}: {s['attempts']} attempts, "
                f"{s['document_revisions']} revisions, {s['rescorable']} re-scorable, "
                f"{s['unrecoverable']} unrecoverable, {s['prefilter_skipped']} pre-filter "
                f"skipped, {s['repeated_attempts']} repeated attempts"
            )
    else:
        lines.append("  annotation: no outputs")
    if avail[TASK_TRIAGE]:
        for s in avail[TASK_TRIAGE]:
            lines.append(
                f"  triage {s['seat']}: {s['decisions']} decisions, {s['missing_verdicts']} "
                f"missing verdicts, {s['conflicts']} conflicts, {s['duplicate_entries']} "
                "duplicate entries collapsed"
            )
    else:
        lines.append("  triage: no outputs")
    lines += ["", "Matched comparisons (same document revision):"]
    for task in (TASK_ANNOTATION, TASK_TRIAGE):
        for comparison in data["comparisons"][task]:
            lines += _render_comparison(comparison)
    lines += ["", f"Limitation: {LIMITATION}"]
    return "\n".join(lines)
