"""Read-only snapshot assembly; publication lives in mi.db.export."""

from collections import Counter, defaultdict
from datetime import UTC, datetime, time
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.annotation.selection import model_family_of
from mi.annotation.validation import excludes_annotation_vote, normalize_for_anchor
from mi.core.doc_time import effective_availability
from mi.core.redistribution import (
    document_access_fields,
    premium_bodies_allowed,
    redistributable_body,
)
from mi.dataset.policy import consensus, partition_stories, story_key, textless_splits
from mi.db.export import _json_value
from mi.db.models import (
    Annotation,
    AnnotationEntity,
    AnnotationTriage,
    Document,
    ExtractionRun,
    LLMCall,
    PriceVintage,
    ReactionContract,
    ReactionEvaluation,
    ReactionLabel,
    ReactionReturn,
    Source,
)
from mi.eval.schema import EvalSet, exclude_gold_documents, load_eval_set


def canonical(value) -> str:
    import json

    return json.dumps(
        _json_value(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def row(model) -> dict:
    return _json_value(
        {c.name: getattr(model, c.name) for c in model.__table__.columns if c.name != "tsv"}
    )


# Only metadata written by Provenance, AnnotationIdentity and the annotation store
# is safe to copy from a run shared with excluded documents. Provider extensions,
# options and diagnostics are opaque: even their keys can contain rejected values.
_PROVENANCE_FIELDS = frozenset(
    (
        "task",
        "provider",
        "mode",
        "model",
        "prompt_sha",
        "schema_version",
        "latency_ms",
        "request_id",
        "created_at",
        "attempts",
        "input_tokens",
        "output_tokens",
        "usd",
        "call_total_usd",
        "template_sha",
        "input_signature",
        "content_version",
        "seat_revision",
        "effort",
        "requested_model",
        "resolved_model",
        "cli_version",
        "seat",
        "status",
        "batch_size",
        "document_id",
    )
)


def _safe_provenance(value: dict) -> dict:
    safe, opaque = {}, {}
    for key, item in value.items():
        if key in _PROVENANCE_FIELDS and not isinstance(item, dict | list):
            safe[key] = item
        elif (
            key == "document_inputs"
            and isinstance(item, list)
            and all(isinstance(entry, dict) for entry in item)
        ):
            safe[key] = [_safe_provenance(entry) for entry in item]
        else:
            opaque[key] = item
    if opaque:
        safe["opaque_sha256"] = sha256(canonical(opaque).encode()).hexdigest()
    return safe


def _fingerprint_fields(value: dict, *fields: str) -> None:
    for field in fields:
        if field in value:
            value[f"{field}_sha256"] = sha256(canonical(value.pop(field)).encode()).hexdigest()


RAW_WITHHELD = "producing_run_crosses_export_boundary"


# What a withheld (boundary-crossing) Q11a validation record keeps: counts, reasons, indexes,
# offsets and call ids. Everything else (dropped raw entities and their diagnostics, the
# discard error, original and re-asked quotes, cleared surface text) is model text and becomes
# one fingerprint per record part.
_VALIDATION_KEEP = frozenset(
    (
        "validator",
        "status",
        "entities_in",
        "entities_kept",
        "dropped_entities",
        "all_entities_dropped",
        "kept_indexes",
        "limits",
        "unresolved_text_not_in_document",
    )
)
_ITEM_KEEP = {
    "notes": frozenset(("index", "other_index", "reason", "target_id")),
    "dropped": frozenset(("index", "reason")),
    "reanchored": frozenset(
        ("index", "method", "char_start", "char_end", "original_char_start", "original_char_end")
    ),
    "unresolved_text_cleared": frozenset(("index",)),
}
_REASK_KEEP = frozenset(
    ("status", "asked", "fixed", "fixed_quotes", "fixed_surfaces", "call_ids", "recovered")
)


def _kept(value: dict, keep: frozenset[str]) -> dict:
    out = {k: v for k, v in value.items() if k in keep}
    rest = {k: v for k, v in value.items() if k not in keep}
    if rest:
        out["withheld_sha256"] = sha256(canonical(rest).encode()).hexdigest()
    return out


def _withhold_validation_text(validation: dict) -> dict:
    """A Q11a validation record without model text (an allowlist: anything not known to be a
    count, reason, index, offset or call id is fingerprinted, so a new free-text key never
    leaks)."""
    out = _kept(
        {k: v for k, v in validation.items() if k not in (*_ITEM_KEEP, "reask")}, _VALIDATION_KEEP
    )
    for key, keep in _ITEM_KEEP.items():
        if isinstance(validation.get(key), list):
            out[key] = [
                _kept(item, keep) if isinstance(item, dict) else {"withheld": True}
                for item in validation[key]
            ]
    if isinstance(validation.get("reask"), dict):
        out["reask"] = _kept(validation["reask"], _REASK_KEEP)
    return out


class _OwnText:
    """Whether a model string is the document's own text (its clean text or title), compared
    case-folded under the v2 validator's conservative normalization (whitespace, quotes,
    dashes): nothing another document of the call said can pass."""

    def __init__(self, title: str | None, text: str | None) -> None:
        self._haystack = normalize_for_anchor(f"{title or ''}\n{text or ''}".casefold())[0]

    def __call__(self, value: Any) -> bool:
        if not isinstance(value, str):
            return False
        needle = normalize_for_anchor(value.casefold())[0].strip(" ")
        return bool(needle) and needle in self._haystack


def _withhold_strings(value: dict, fields: tuple[str, ...], own: _OwnText) -> int:
    """Fingerprint each of ``fields`` holding a string that is not the document's own text;
    returns how many were fingerprinted."""
    withheld = 0
    for field in fields:
        if value.get(field) is not None and not own(value[field]):
            _fingerprint_fields(value, field)
            withheld += 1
    return withheld


def _only(value: dict, keep: frozenset[str], text: tuple[str, ...], own: _OwnText) -> None:
    """``value`` (in place) with the ``keep`` keys, the ``text`` strings that are the document's
    own text, a ``<key>_sha256`` fingerprint per other ``text`` string and one
    ``withheld_sha256`` for every other key (an allowlist: a new key never leaks)."""
    _withhold_strings(value, text, own)
    allowed = keep | set(text) | {f"{key}_sha256" for key in text}
    rest = {key: value.pop(key) for key in list(value) if key not in allowed}
    if rest:
        value["withheld_sha256"] = sha256(canonical(rest).encode()).hexdigest()


# What a boundary-crossing call's parsed annotation keeps as is: validated categories, numbers,
# offsets and registry ids. Its model strings (the summary, an English label, surface text, a
# model-written id, the evidence) survive only as the document's own text.
_PARSED_KEEP = frozenset(("event_type", "is_new_information", "surprise", "entities"))
_PARSED_ENTITY_KEEP = frozenset(
    (
        "kind",
        "direction",
        "magnitude",
        "sentiment",
        "expected_horizon",
        "confidence",
        "char_start",
        "char_end",
        "view_call",
        "signal_type",
        "target_masked",
        "sector_code",  # an OKVED2 code (schema pattern), never free text
        "resolved_target_id",  # a registry id, set by the store
    )
)
_PARSED_ENTITY_TEXT = (
    "canonical_id",
    "evidence_quote",
    "unresolved_text",
    "resolved_unresolved_text",
    "label_en",
    "measure",
)
# Annotation entity text columns. A model-supplied canonical ID is checked separately.
_ENTITY_ROW_TEXT = ("unresolved_text", "evidence_quote")


def _withhold_parsed_text(annotation: Any, own: _OwnText) -> None:
    """A boundary-crossing call's parsed annotation (``data.annotation``) without text another
    document of the call could have put there (Q11a Round 2: an accepted ``summary_en`` copied a
    gold batchmate's sentence)."""
    if not isinstance(annotation, dict):
        return
    _only(annotation, _PARSED_KEEP, ("summary_en",), own)
    entities = annotation.get("entities")
    if not isinstance(entities, list):
        return
    for index, entity in enumerate(entities):
        if not isinstance(entity, dict):
            entities[index] = {"withheld_sha256": sha256(canonical(entity).encode()).hexdigest()}
            continue
        # A model-written id that is the registry id it resolved to is registry vocabulary.
        registry_id = entity.get("canonical_id") is not None and entity.get(
            "canonical_id"
        ) == entity.get("resolved_target_id")
        _only(
            entity,
            _PARSED_ENTITY_KEEP | ({"canonical_id"} if registry_id else frozenset()),
            tuple(f for f in _PARSED_ENTITY_TEXT if not (registry_id and f == "canonical_id")),
            own,
        )


def _call_ids_of(data: Any, run: Any) -> set[str]:
    """Call ids behind a stored attempt: its run's, its own provenance's and, for an annotation,
    its quote re-ask's."""
    ids: set[str] = set()
    sources = [getattr(run, "provenance", None)]
    if isinstance(data, dict):
        sources += [data, data.get("provenance")]
        validation = data.get("validation")
        if isinstance(validation, dict):
            sources.append(validation.get("reask"))
    for source in sources:
        calls = source.get("call_ids") if isinstance(source, dict) else None
        if isinstance(calls, list):
            ids.update(str(c) for c in calls)
    return ids


def _call_members(session: Session, call_ids: set[str]) -> dict[str, set[str]]:
    """Call id -> the ids of the documents the call log says the call was sent."""
    out: dict[str, set[str]] = {}
    valid = []
    for call_id in call_ids:
        try:
            valid.append(UUID(call_id))
        except ValueError:
            continue
    for start in range(0, len(valid), 1000):
        for call_id, refs in session.execute(
            select(LLMCall.id, LLMCall.document_refs).where(
                LLMCall.id.in_(valid[start : start + 1000])
            )
        ):
            out[str(call_id)] = {
                str(ref["id"]) for ref in refs or [] if isinstance(ref, dict) and ref.get("id")
            }
    return out


def _per_document_raw(data: dict, run: Any, doc_id: str) -> Any:
    """The model's own output for this document, carried as ``data.raw_output``: the stored
    per-document copy (schema v2, discarded and failed attempts), else the document's item of
    the run's keyed batch reply (``{doc_id: item}``, how runs store v1 successes). Unkeyed run
    output stays a fingerprint: nothing ties it to this document."""
    if data.get("raw_output") is not None:
        return data["raw_output"]
    raw = getattr(run, "raw_json", None)
    if isinstance(raw, dict) and doc_id in raw and raw[doc_id] is not None:
        data["raw_output"] = raw[doc_id]
        data["raw_output_source"] = "run.raw_json"
        return raw[doc_id]
    return None


def _missing_raw_reason(value: dict) -> str:
    if value["status"] == "failed":
        return "no_reply"  # the provider returned nothing usable (or nothing was sent)
    return "not_recorded"


def _reaction_labels(session: Session, docs: dict) -> defaultdict:
    evaluations = defaultdict(list)
    for evaluation in session.scalars(
        select(ReactionEvaluation).order_by(
            ReactionEvaluation.return_id, ReactionEvaluation.evaluated_at
        )
    ):
        evaluations[str(evaluation.return_id)].append(row(evaluation))
    labels = defaultdict(list)
    for label, window, contract, vintage in session.execute(
        select(ReactionLabel, ReactionReturn, ReactionContract, PriceVintage)
        .outerjoin(ReactionReturn, ReactionLabel.return_id == ReactionReturn.id)
        .join(
            ReactionContract,
            (ReactionLabel.policy_version == ReactionContract.policy_version)
            & (ReactionLabel.calendar_version == ReactionContract.calendar_version),
        )
        .join(PriceVintage, ReactionLabel.vintage_id == PriceVintage.id)
    ):
        if str(label.document_id) not in docs:
            continue
        value = row(label)
        value.update(
            window=row(window) if window else None,
            contract=row(contract),
            vintage=row(vintage),
            evaluations=evaluations[str(label.return_id)],
        )
        value["evaluation"] = value["evaluations"][-1] if value["evaluations"] else None
        value["current_revision"] = (
            label.document_revision == docs[str(label.document_id)]["content_version"]
        )
        endpoint = _window_end(value)
        value["outcome_end_at"] = endpoint.isoformat() if endpoint else None
        labels[str(label.document_id)].append(value)
    return labels


def _sampled(selection: dict) -> bool:
    # "overlap" is the pre-fix name of the sample-membership flag.
    return bool(selection.get("overlap_sample", selection.get("overlap")))


def _overlap_coverage(doc: dict) -> dict:
    """Q11a: the model families with a successful current-revision annotation of the document,
    whether that is at least two (cross-model agreement labels), and whether any attempt was
    selected as a member of the overlap sample."""
    families = sorted(
        {
            model_family_of(ann["requested_model"])
            for ann in doc["annotations"]
            if ann["ok"] and ann["current_revision"]
        }
    )
    sampled = any(
        isinstance(ann["data"], dict)
        and isinstance(ann["data"].get("selection"), dict)
        and _sampled(ann["data"]["selection"])
        for ann in doc["annotations"]
    )
    return {"families": families, "cross_family": len(families) >= 2, "sampled": sampled}


def frozen_sets(values, *, root: Path) -> list[EvalSet]:
    gold = []
    for value in values:
        if isinstance(value, str | Path):
            path = Path(value)
            path = path if path.is_absolute() else root / path
            if ".." in path.parts or not path.is_relative_to(root):
                raise ValueError("frozen gold paths must be beneath MI_DATA_ROOT")
            if any(p.is_symlink() for p in (path, *path.parents) if p.is_relative_to(root)):
                raise ValueError("frozen gold paths must not contain symlinks")
            value = load_eval_set(path)
        gold.append(value)
    if not gold or any(not isinstance(g, EvalSet) or not g.frozen for g in gold):
        raise ValueError("dataset export requires at least one frozen eval set")
    return gold


def _window_end(label: dict) -> datetime | None:
    if label["anchor"] is None:
        return None
    calendar = label["contract"]["manifest"]["calendar"]
    opens = [datetime.fromisoformat(at) for at in calendar["opens"]]
    if any(at.tzinfo is None for at in opens) or opens != sorted(set(opens)):
        raise ValueError("invalid reaction calendar opens")
    try:
        pos = opens.index(datetime.fromisoformat(label["anchor"])) + label["horizon"]
    except ValueError:
        return None
    return opens[pos] if pos < len(opens) else None


def assemble(session: Session, gold: list[EvalSet], *, test_fraction: float) -> tuple[list, dict]:
    """All queries must share the caller's REPEATABLE READ READ ONLY transaction."""
    documents = []
    include_access = premium_bodies_allowed()
    for doc, source in session.execute(
        select(Document, Source)
        .join(Source, Document.source_id == Source.id)
        .where(redistributable_body(Document.meta))
        .order_by(Document.id)
    ):
        record = row(doc)
        record["publisher"] = source.slug
        if include_access:
            record.update(document_access_fields(doc.meta, source.license_class.value))
        source_row = row(source)
        record["source"] = {
            k: source_row[k]
            for k in (
                "id",
                "slug",
                "name",
                "url",
                "source_type",
                "license_class",
                "region_tags",
                "tier",
            )
        }
        record["split_at"] = max(
            effective_availability(doc).prospective_available_at, doc.updated_at
        )
        documents.append(record)
    # Frozen sets can predate clustering. Expand their document IDs using today's
    # snapshot before invoking the shared gold/repost exclusion boundary. Every document
    # counts here, premium bodies included: a gold document whose body is withheld from
    # `documents` above still takes its whole current story out of the export.
    gold_ids = {id for g in gold for id in (g.gold_document_ids or [d.id for d in g.documents])}
    current_clusters = {
        cluster
        for id, cluster in session.execute(
            select(Document.id, Document.story_cluster_id).where(
                Document.story_cluster_id.is_not(None)
            )
        )
        if str(id) in gold_ids
    }
    expanded = [
        g.model_copy(
            update={
                "gold_story_cluster_ids": sorted(set(g.gold_story_cluster_ids) | current_clusters)
            }
        )
        for g in gold
    ]
    allowed = exclude_gold_documents(documents, expanded)
    excluded_gold = len(documents) - len(allowed)
    docs = {d["id"]: d for d in allowed if d["clean_text"]}
    splits, cutoff, held = partition_stories(list(docs.values()), test_fraction=test_fraction)
    # Q11a: a textless document has nothing to annotate, but its zero-information pre-filter
    # decision is triage teacher data (a labelled negative). Documents with triage records are
    # exported under the same publisher/time partition as the text documents (which alone set
    # the held publishers, as assigned per document before story exclusion, and the cutoff); a
    # textless sighting that disagrees with its story's partition is left out.
    triaged = {str(i) for i in session.scalars(select(AnnotationTriage.document_id).distinct())}
    candidates = [d for d in allowed if not d["clean_text"] and d["id"] in triaged]
    placed = textless_splits(candidates, held, splits, cutoff)
    textless = {d["id"]: d for d in candidates if d["id"] in placed}
    exported = {**docs, **textless}
    labels = _reaction_labels(session, exported)
    stories = defaultdict(list)
    for doc in exported.values():
        stories[story_key(doc)].append(doc)
    # The final split per story, after outcome purging: raw-output eligibility is decided on
    # the partition each record is finally exported under, never on a preliminary one.
    story_split: dict[str, str] = {}
    story_reasons: dict[str, list[str]] = {}
    purged = 0
    boundary = datetime.combine(cutoff, time(), UTC)
    for key, sightings in stories.items():
        split = splits.get(key) or placed[sightings[0]["id"]]
        reasons = [] if split != "excluded" else ["publisher_time_or_story_crossover"]
        if split == "train":
            for doc in sightings:
                for label in labels[doc["id"]]:
                    if label["current_revision"] and (
                        label["outcome_end_at"] is None
                        or datetime.fromisoformat(label["outcome_end_at"]) >= boundary
                    ):
                        split = "excluded"
                        reasons = ["outcome_crosses_split_or_unknown_end"]
            purged += split == "excluded"
        story_split[key], story_reasons[key] = split, reasons
    doc_split = {doc_id: story_split[story_key(doc)] for doc_id, doc in exported.items()}

    # Every document a model call saw: the producing run's document_ids plus the documents the
    # call log references for its call ids (a run stored from part of a paid call, e.g. by an
    # older recovery, still has the whole call behind it), and for a quote re-ask its calls.
    annotation_rows = list(
        session.execute(
            select(Annotation, ExtractionRun)
            .join(ExtractionRun, Annotation.extraction_run_id == ExtractionRun.id)
            .order_by(Annotation.created_at, Annotation.id)
        )
    )
    triage_rows = list(
        session.execute(
            select(AnnotationTriage, ExtractionRun)
            .outerjoin(ExtractionRun, AnnotationTriage.extraction_run_id == ExtractionRun.id)
            .order_by(AnnotationTriage.created_at, AnnotationTriage.id)
        )
    )
    call_members = _call_members(
        session,
        {
            *(c for ann, run in annotation_rows for c in _call_ids_of(ann.data, run)),
            *(c for decision, run in triage_rows for c in _call_ids_of(decision.provenance, run)),
        },
    )

    def raw_exportable(run, extra: Any, doc_id: str) -> bool:
        """Q11a (owner amendment B): a model's raw output and free text are training data when
        nothing else could be in them: every document the producing call(s) saw is an exported
        document of this document's final split (so no gold, premium, textless, purged or
        other-partition document)."""
        target = doc_split.get(doc_id)
        ids = {str(i) for i in ((run.document_ids if run is not None else None) or [])}
        for call_id in _call_ids_of(extra, run):
            ids |= call_members.get(call_id, set())
        return target is not None and all(doc_split.get(i) == target for i in ids or {doc_id})

    raw_counts = Counter()
    text_counts: Counter[str] = Counter()
    annotations = {}
    excluded_all_dropped = 0
    # Annotations of boundary-crossing calls: their model text is kept only as the document's
    # own text (the checker per annotation id; entity rows are filtered as they are attached).
    own_text: dict[str, _OwnText] = {}
    own_text_of_doc: dict[str, _OwnText] = {}  # one normalization per document
    for ann, run in annotation_rows:
        if str(ann.document_id) not in docs:
            continue
        if excludes_annotation_vote(ann.data):
            excluded_all_dropped += 1
            continue
        value = row(ann)
        value["run"] = row(run)
        _fingerprint_fields(value["run"], "raw_json")
        value["run"]["provenance"] = _safe_provenance(value["run"]["provenance"])
        # Validation diagnostics can quote any document in a shared batch, just as
        # raw output can. Sanitize both copies, including historical/discarded attempts.
        if value["error"] is not None:
            _fingerprint_fields(value, "error")
        _fingerprint_fields(value["data"], "error")
        if raw_exportable(run, ann.data, str(ann.document_id)):
            raw = _per_document_raw(value["data"], run, str(ann.document_id))
            if raw is not None:
                raw_counts["included"] += 1
            else:
                raw_counts[f"unavailable:{_missing_raw_reason(value)}"] += 1
        else:
            keyed = isinstance(run.raw_json, dict) and run.raw_json.get(str(ann.document_id))
            if value["data"].get("raw_output") is not None or keyed is not None:
                raw_counts["withheld"] += 1
            else:
                raw_counts[f"unavailable:{_missing_raw_reason(value)}"] += 1
            if "raw_output" in value["data"]:
                _fingerprint_fields(value["data"], "raw_output")
                value["data"]["raw_output_withheld"] = RAW_WITHHELD
            if isinstance(value["data"].get("validation"), dict):
                value["data"]["validation"] = _withhold_validation_text(value["data"]["validation"])
            # Q11a Round 2: the parsed model text too (an accepted summary_en copied a gold
            # batchmate's sentence): a string survives only as the document's own text.
            source = docs[str(ann.document_id)]
            own = own_text_of_doc.get(source["id"])
            if own is None:
                own = own_text_of_doc[source["id"]] = _OwnText(
                    source["title"], source["clean_text"]
                )
            own_text[str(ann.id)] = own
            text_counts["summaries"] += _withhold_strings(value, ("summary_en",), own)
            value["model_text_withheld"] = RAW_WITHHELD
        value["join_keys"] = {
            "document_id": value["document_id"],
            "content_version": value["content_version"],
        }
        if "provenance" in value["data"]:
            value["data"]["provenance"] = _safe_provenance(value["data"]["provenance"])
        value["provider"] = run.provider
        value["seat"] = str(run.provenance.get("seat") or ann.seat_revision)
        value["current_revision"] = (
            ann.content_version == docs[str(ann.document_id)]["content_version"]
        )
        value["entities"] = []
        annotations[str(ann.id)] = value
    for entity in session.scalars(
        select(AnnotationEntity).order_by(AnnotationEntity.annotation_id, AnnotationEntity.ordinal)
    ):
        key = str(entity.annotation_id)
        if key in annotations:
            annotation = annotations[key]
            parsed = annotation["data"].get("annotation") or {}
            entities = parsed.get("entities") or []
            value = row(entity)
            value["target_masked"] = entity.target_id is None
            if entity.ordinal < len(entities):
                item = entities[entity.ordinal]
                item["resolved_target_id"] = entity.target_id
                item["target_masked"] = value["target_masked"]
                if annotation["schema_version"] == "v4":
                    value["signal_type"] = item.get("signal_type")
                    value["measure"] = item.get("measure")
            if key in own_text:
                text_fields = (*_ENTITY_ROW_TEXT, "measure")
                if entity.canonical_id != entity.target_id:
                    text_fields += ("canonical_id",)
                text_counts["entity_strings"] += _withhold_strings(
                    value, text_fields, own_text[key]
                )
            annotations[key]["entities"].append(value)
    by_doc = defaultdict(list)
    for key, value in annotations.items():
        if key in own_text:
            _withhold_parsed_text(value["data"].get("annotation"), own_text[key])
        by_doc[value["document_id"]].append(value)
    # Q11a: every worth-annotating decision (pre-filter and triage seats), skips included.
    triage = defaultdict(list)
    triage_counts = Counter()
    triage_roles = Counter()
    prefilter_reasons = Counter()
    triage_raw = Counter()
    from mi.annotation.selection import DEFAULT_TRIAGE_GATE

    for decision, triage_run in triage_rows:
        if str(decision.document_id) not in exported:
            continue
        value = row(decision)
        policy = decision.provenance.get("policy") or {}
        value["role"] = (
            "prefilter"
            if decision.stage == "prefilter"
            else decision.provenance.get("role")
            or (
                "gate"
                if decision.seat == policy.get("triage_gate", DEFAULT_TRIAGE_GATE)
                else "audit"
            )
        )
        triage_roles[value["role"]] += 1
        if decision.stage == "prefilter" and decision.reason:
            prefilter_reasons[decision.reason.split(":", 1)[0]] += 1
        if value["error"] is not None:
            _fingerprint_fields(value, "error")
        if decision.stage == "llm" and not raw_exportable(
            triage_run, decision.provenance, str(decision.document_id)
        ):
            # The decision's free text (its reason) can quote any document of the call, like
            # its raw output: both become fingerprints; the labels themselves stay.
            if value["raw_output"] is not None:
                triage_raw["withheld"] += 1
                value["raw_output_withheld"] = RAW_WITHHELD
            _fingerprint_fields(value, "raw_output", "reason")
        elif decision.stage == "llm":
            triage_raw["included" if value["raw_output"] is not None else "unavailable"] += 1
        value["join_keys"] = {
            "document_id": value["document_id"],
            "content_version": value["content_version"],
        }
        value["current_revision"] = (
            decision.content_version == exported[str(decision.document_id)]["content_version"]
        )
        triage[value["document_id"]].append(value)
        triage_counts[f"{decision.stage}:{decision.status}:worth={decision.worth_annotating}"] += 1
        if decision.doc_class:
            triage_counts[f"class:{decision.doc_class}"] += 1
    records = []
    for key, sightings in sorted(stories.items()):
        # The canonical sighting is the earliest document with text (a textless one only for a
        # story without text).
        sightings.sort(key=lambda d: (not d["clean_text"], d["split_at"], d["id"]))
        document = sightings[0]
        split, reasons = story_split[key], story_reasons[key]
        for doc in sightings:
            doc["annotations"] = by_doc[doc["id"]]
            doc["triage"] = triage[doc["id"]]
            doc["overlap"] = _overlap_coverage(doc)
            doc["reaction_labels"] = sorted(labels[doc["id"]], key=canonical)
            doc["split_at"] = doc["split_at"].astimezone(UTC).isoformat()
            # Explicitly report memorisation risk instead of presenting late labels as live.
            for ann in doc["annotations"]:
                anchors = [
                    label["anchor"]
                    for label in doc["reaction_labels"]
                    if label["current_revision"] and label["prospective"] and label["anchor"]
                ]
                ann["timing"] = (
                    "prospective"
                    if (
                        ann["current_revision"]
                        and not doc["backfill"]
                        and anchors
                        and max(ann["created_at"], ann["run"]["created_at"]) <= min(anchors)
                    )
                    else "retrospective"
                )
        records.append(
            {
                "id": document["id"],
                "story_cluster_id": document["story_cluster_id"],
                "story_id": key,
                "split": split,
                "exclusion_reasons": reasons,
                "document": document,
                "sightings": sightings[1:],
                "consensus": consensus(
                    document["annotations"], content_version=document["content_version"]
                ),
            }
        )
    if not any(r["split"] == "train" for r in records) or not any(
        r["split"] == "test" for r in records
    ):
        raise ValueError("leakage safeguards leave an empty train or test split")
    seats = {
        canonical(
            {
                k: a[k]
                for k in (
                    "provider",
                    "seat",
                    "seat_revision",
                    "effort",
                    "requested_model",
                    "resolved_model",
                    "cli_version",
                    "template_sha",
                    "schema_version",
                )
            }
        )
        for a in annotations.values()
    }
    coverage = Counter()
    missing = Counter()
    support = Counter(
        dict.fromkeys(
            (
                "labels",
                "current_revision_labels",
                "evaluated",
                "matured",
                "raw_present",
                "excess_present",
                "scaled_present",
            ),
            0,
        )
    )
    for values in labels.values():
        for label in values:
            key = f"{label['asset']}|h={label['horizon']}|prospective={label['prospective']}"
            coverage[key] += 1
            evaluation = label["evaluation"]
            support["labels"] += 1
            support["current_revision_labels"] += label["current_revision"]
            support["evaluated"] += evaluation is not None
            support["matured"] += bool(evaluation and evaluation["matured"])
            for field in ("raw", "excess", "scaled"):
                support[f"{field}_present"] += bool(evaluation and evaluation[field] is not None)
                reason = evaluation[f"{field}_reason"] if evaluation else "not_evaluated"
                if reason:
                    missing[f"{field}:{reason}"] += 1
    import json

    flags = Counter()
    for value in annotations.values():
        selection = value["data"].get("selection") if isinstance(value["data"], dict) else None
        if isinstance(selection, dict):
            flags["audit"] += bool(selection.get("audit"))
            flags["overlap_sample"] += _sampled(selection)
            flags["gold"] += bool(selection.get("gold"))
            flags["with_selection_record"] += 1
        validation = value["data"].get("validation") if isinstance(value["data"], dict) else None
        if isinstance(validation, dict):
            flags[f"validated_{value['schema_version']}"] += 1
            flags["dropped_entities"] += int(validation.get("dropped_entities") or 0)
    card = {
        "contract": "mi.dataset",
        # 2 (Q11a): triage records, raw outputs of single-partition calls, validation
        # outcomes, audit/overlap flags and explicit join keys (docs/dataset.md).
        "schema_version": 2,
        "consensus_policy": "equal-seat-v1",
        "test_fraction": test_fraction,
        "split_cutoff": cutoff.isoformat(),
        "split_clock": "max(prospective_available_at, document.updated_at), UTC date",
        "seats": [json.loads(s) for s in sorted(seats)],
        "template_hashes": sorted({a["template_sha"] for a in annotations.values()}),
        "prompt_hashes": sorted({a["run"]["prompt_sha"] for a in annotations.values()}),
        "gold_sets": sorted(
            [
                {
                    "gold_version": g.gold_version,
                    "sha256": sha256(canonical(g.model_dump(mode="json")).encode()).hexdigest(),
                }
                for g in gold
            ],
            key=canonical,
        ),
        "gold_documents_and_reposts_excluded": excluded_gold,
        "missing_text_excluded": len(allowed) - len(exported),
        # Q11a: textless documents exported for their triage records (pre-filter skips).
        "textless_documents_with_triage": len(textless),
        "reposts_collapsed": len(docs) - len(records),
        "outcome_purged_stories": purged,
        "date_range": {
            "start": min(d["split_at"] for d in docs.values()),
            "end": max(d["split_at"] for d in docs.values()),
        },
        "split_counts": dict(Counter(r["split"] for r in records)),
        "annotation_timing": dict(Counter(a["timing"] for a in annotations.values())),
        "label_coverage": dict(sorted(coverage.items())),
        "label_support": {
            "documents": len(docs),
            "documents_with_labels": sum(bool(labels[d]) for d in docs),
            "documents_without_labels": sum(not labels[d] for d in docs),
            **dict(sorted(support.items())),
        },
        "missing_label_reasons": dict(sorted(missing.items())),
        "distillation": {
            "purpose": (
                "Teacher data for a future small student model: (a) worth-annotating triage "
                "and (b) direction and confidence, trained against realised reactions."
            ),
            "triage_records": sum(len(v) for v in triage.values()),
            "triage_counts": dict(sorted(triage_counts.items())),
            "triage_roles": dict(sorted(triage_roles.items())),
            "prefilter_reasons": dict(sorted(prefilter_reasons.items())),
            "annotation_schema_versions": dict(
                sorted(Counter(value["schema_version"] for value in annotations.values()).items())
            ),
            "annotation_flags": dict(sorted(flags.items())),
            "annotations_excluded_all_entities_dropped": excluded_all_dropped,
            "annotation_exclusions": (
                "The exclusion count covers whole-attempt discards and annotations that "
                "lost every emitted entity. Genuine empty annotations remain eligible."
            ),
            # Cross-model agreement labels as they are, from the stored annotations: a sampled
            # document counts as covered only with successful current-revision annotations
            # from two model families.
            "overlap": dict(
                sorted(
                    Counter(
                        key
                        for doc in docs.values()
                        for key, hit in (
                            ("documents_cross_family", doc["overlap"]["cross_family"]),
                            ("sampled_documents", doc["overlap"]["sampled"]),
                            (
                                "sampled_without_second_family",
                                doc["overlap"]["sampled"] and not doc["overlap"]["cross_family"],
                            ),
                        )
                        if hit
                    ).items()
                )
            ),
            # Annotation attempts: raw output exported (same-split calls), withheld (a call
            # crossing the export boundary; ordinary batches of mixed partitions land here) and
            # unavailable (no reply, e.g. a provider failure, or nothing tied to the document).
            "raw_outputs": {
                "included": raw_counts["included"],
                "withheld": raw_counts["withheld"],
                "unavailable": sum(v for k, v in raw_counts.items() if k.startswith("unavailable")),
                "unavailable_by_reason": {
                    k.split(":", 1)[1]: v
                    for k, v in sorted(raw_counts.items())
                    if k.startswith("unavailable:")
                },
            },
            "triage_raw_outputs": {
                k: triage_raw[k] for k in ("included", "withheld", "unavailable")
            },
            # Parsed model text of boundary-crossing calls that is not the document's own text
            # (summaries, labels, ungrounded surface text and ids): fingerprints, never text.
            "model_text_withheld": {
                "annotations": len(own_text),
                "summaries": text_counts["summaries"],
                "entity_strings": text_counts["entity_strings"],
            },
            "join_keys": {
                "annotation": ["document_id", "content_version"],
                "triage": ["document_id", "content_version"],
                "reaction_label": ["document_id", "document_revision"],
            },
            "confidence": (
                "Model-reported confidence estimates directional certainty. V4 validation "
                "caps forecast, guidance and positioning confidence at 0.75, flags "
                "direction-zero confidence of 0.50 or higher and records conflicting_calls "
                "on opposing security calls at the same horizon. These labels should be "
                "calibrated against reactions and cross-model agreement."
            ),
        },
    }
    if include_access:
        rows = [doc for record in records for doc in (record["document"], *record["sightings"])]
        card["document_access"] = {
            "premium_bodies": "allow",
            "license_class": dict(Counter(doc["license_class"] for doc in rows)),
            "full_text_access": dict(
                Counter(doc["full_text_access"] or "unspecified" for doc in rows)
            ),
        }
    return records, card
