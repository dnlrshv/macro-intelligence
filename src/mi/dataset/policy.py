"""Deterministic v1 policies; no outcome-dependent voting or split selection."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import UTC, date
from json import dumps

from mi.annotation.validation import excludes_annotation_vote
from mi.core.forecast_key import normalise_text
from mi.core.ids import sha256_text
from mi.eval.schema import EvalDocument, EvalSet
from mi.eval.workflow import publisher_time_split


def story_key(doc: dict) -> str:
    return doc["story_cluster_id"] or f"document:{doc['id']}"


def _mode(values):
    counts = Counter(values)
    return min(counts, key=lambda value: (-counts[value], str(value)))


def _mean(values):
    return sum(values) / len(values)


def consensus(annotations: list[dict], *, content_version: int) -> dict | None:
    """One latest successful current-text vote per (provider, seat).

    Categories use mode with lexical ties (False before True). Numeric fields use
    arithmetic means. Repeated entities first average within a seat, then across seats.
    Evidence remains attributed verbatim rather than becoming a synthetic text span.

    Q11a: model text the export withheld (a ``*_sha256`` fingerprint in place of the text: its
    call crossed the export boundary) is never selected or copied. Unresolved entities can
    group by their surface text's fingerprint. A v2 entity with only a model-supplied ID
    groups by that ID's fingerprint, even when another seat can export the ID itself.
    """
    seats = {}
    for ann in sorted(annotations, key=lambda row: (row["created_at"], row["id"])):
        if (
            ann["ok"]
            and ann["content_version"] == content_version
            and not excludes_annotation_vote(ann.get("data") or ann)
        ):
            seats[(ann["provider"], ann["seat"])] = ann
    votes = [seats[key] for key in sorted(seats)]
    if not votes:
        return None
    entities = defaultdict(list)
    for ann in votes:
        by_identity = defaultdict(list)
        for entity in ann["entities"]:
            # Resolved targets group regardless of the original surface spelling.
            target = entity["target_id"] or ""
            surface = "" if target else entity.get("unresolved_text") or ""
            withheld_surface = "" if target else entity.get("unresolved_text_sha256") or ""
            model_id_digest = ""
            if not (target or surface or withheld_surface):
                model_id_digest = entity.get("canonical_id_sha256") or ""
                if model_id := entity.get("canonical_id"):
                    # Match the export's fingerprint of a canonical JSON string.
                    model_id_digest = sha256_text(dumps(model_id, ensure_ascii=False))
            signal = entity.get("signal_type") or ""
            measure = normalise_text(entity.get("measure") or "") if signal else ""
            measure_hash = (entity.get("measure_sha256") or "") if signal else ""
            horizon = entity["expected_horizon"] if signal else ""
            key = (
                entity["kind"],
                target,
                surface,
                withheld_surface,
                model_id_digest,
                signal,
                measure,
                measure_hash,
                horizon,
            )
            by_identity[key].append(entity)
        for key, group in by_identity.items():
            entities[key].append((ann["id"], group))
    combined = []
    for key, groups in sorted(entities.items()):
        (
            kind,
            target,
            surface,
            withheld_surface,
            model_id_digest,
            signal,
            measure,
            measure_hash,
            _,
        ) = key
        row = {
            "kind": kind,
            "canonical_id": target or None,
            "unresolved_text": surface or None,
            "seat_count": len(groups),
            "target_masked": not bool(target),
        }
        if signal:
            row["signal_type"] = signal
            row["measure"] = measure or None
            if measure_hash:
                row["measure_sha256"] = measure_hash
        if withheld_surface:
            row["unresolved_text_sha256"] = withheld_surface
        if model_id_digest:
            row["canonical_id"] = next(
                (
                    entity["canonical_id"]
                    for _, group in groups
                    for entity in group
                    if entity.get("canonical_id")
                ),
                None,
            )
            if row["canonical_id"] is None:
                row["canonical_id_sha256"] = model_id_digest
        for field in ("magnitude", "sentiment", "confidence"):
            row[field] = _mean([_mean([e[field] for e in group]) for _, group in groups])
        for field in ("direction", "expected_horizon"):
            row[field] = _mode([_mode([e[field] for e in group]) for _, group in groups])
        row["evidence"] = [
            {
                "annotation_id": ann_id,
                **{k: entity.get(k) for k in ("evidence_quote", "char_start", "char_end")},
                **(
                    {"evidence_quote_sha256": entity["evidence_quote_sha256"]}
                    if "evidence_quote_sha256" in entity
                    else {}
                ),
            }
            for ann_id, group in groups
            for entity in group
        ]
        combined.append(row)
    return {
        "policy": "equal-seat-v1",
        "annotation_ids": [a["id"] for a in votes],
        "event_type": _mode([a["event_type"] for a in votes]),
        "is_new_information": _mode([a["is_new_information"] for a in votes]),
        "surprise": _mean([a["surprise"] for a in votes]),
        # Summaries are text, never averaged. Stable seat order selects a verbatim summary,
        # the first one the export did not withhold.
        "summary_en": next(
            (a["summary_en"] for a in votes if a.get("summary_en") is not None), None
        ),
        "entities": combined,
    }


def split_stories(docs: list[dict], *, test_fraction: float) -> tuple[dict[str, str], date]:
    """Reuse eval publisher/time selection, excluding a story unless all sightings agree."""
    splits, cutoff, _ = partition_stories(docs, test_fraction=test_fraction)
    return splits, cutoff


def partition_stories(
    docs: list[dict], *, test_fraction: float
) -> tuple[dict[str, str], date, dict[str, bool]]:
    """:func:`split_stories` plus each publisher's holdout membership exactly as
    ``publisher_time_split`` assigned it (True: a held-out publisher).

    The membership comes from the document-level assignment, before any story is excluded: a
    story spanning publishers or the cutoff says nothing about its publishers (Q11a review: the
    textless path inferred membership from such stories and put a held-out publisher in train).
    ``publisher_time_split`` assigns ``test`` to a held publisher on or after the cutoff,
    ``train`` to any other publisher before it and ``excluded`` to the two other cases, so every
    document's assignment and date determine its publisher's membership."""
    partitioned = publisher_time_split(
        EvalSet(
            documents=[
                EvalDocument(
                    id=str(d["id"]),
                    publisher=d["publisher"],
                    published_at=d["split_at"].astimezone(UTC).date(),
                )
                for d in docs
            ]
        ),
        test_fraction=test_fraction,
    )
    assignments = {doc.id: doc.split for doc in partitioned.documents}
    dates = sorted(doc.published_at for doc in partitioned.documents)
    cutoff = dates[min(len(dates) - 1, max(1, int(len(dates) * (1 - test_fraction))))]
    groups = defaultdict(set)
    held: dict[str, bool] = {}
    for doc in docs:
        split = assignments[str(doc["id"])]
        groups[story_key(doc)].add(split)
        day = doc["split_at"].astimezone(UTC).date()
        is_held = split == "test" or (split == "excluded" and day < cutoff)
        if held.setdefault(doc["publisher"], is_held) != is_held:
            # Fail closed if the eval split rule ever stops being per publisher and date.
            raise ValueError(f"publisher {doc['publisher']!r} is both held out and not")
    return (
        {
            key: next(iter(values)) if len(values) == 1 else "excluded"
            for key, values in groups.items()
        },
        cutoff,
        held,
    )


def textless_splits(
    textless: list[dict], held: Mapping[str, bool], splits: dict[str, str], cutoff: date
) -> dict[str, str]:
    """Q11a: the partition of each textless document (exported for its triage records only),
    without moving any text document: the publisher/time rule of ``publisher_time_split`` with
    the publishers' holdout membership (``held``, from :func:`partition_stories`) and the cutoff
    the text documents set. A publisher no text document has is unknown (``excluded``). A
    textless sighting of a text story is placed only when it agrees with that story's
    partition; one that disagrees is left out (absent from the result), and so are textless
    sightings of one story that disagree among themselves."""
    if not isinstance(held, Mapping):
        # The pre-Round-2 call passed the text documents here: their story splits cannot tell
        # the held publishers apart (a crossover story is excluded whoever its publishers are).
        raise TypeError(
            "held must map each publisher to its holdout membership (partition_stories)"
        )
    own: dict[str, str] = {}
    for doc in textless:
        day = doc["split_at"].astimezone(UTC).date()
        is_held = held.get(doc["publisher"])
        if is_held is None:
            own[doc["id"]] = "excluded"
        elif is_held:
            own[doc["id"]] = "test" if day >= cutoff else "excluded"
        else:
            own[doc["id"]] = "train" if day < cutoff else "excluded"
    groups: dict[str, set[str]] = defaultdict(set)
    for doc in textless:
        groups[story_key(doc)].add(own[doc["id"]])
    out = {}
    for doc in textless:
        key = story_key(doc)
        if len(groups[key]) != 1:
            continue
        if key in splits and splits[key] != own[doc["id"]]:
            continue
        out[doc["id"]] = own[doc["id"]]
    return out
