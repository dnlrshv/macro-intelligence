"""Deterministic matched teacher-trial suggestions from eligible document revisions."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import Text, case, cast, func, select
from sqlalchemy.orm import Session

from mi.annotation.selection import SelectionPolicy
from mi.annotation.sources import Tier1List, source_filter
from mi.annotation.triage import gate_decision, has_information, in_triage_audit_sample
from mi.collectors.premium import awaiting_premium_full_text
from mi.core.guard import check_data_root
from mi.core.redistribution import redistributable_body, withholds_premium_body
from mi.db.models import AnnotationTriage, Document, LicenseClass, Source
from mi.llm.sandbox import private_dir, write_private


def suggest_trial_set(
    session: Session,
    *,
    seed: int,
    limit: int,
    policy: SelectionPolicy | None = None,
    tier1: Tier1List | None = None,
) -> list[UUID]:
    """Round-robin over available strata, using a stable seed within each stratum."""
    policy = policy or SelectionPolicy()
    category = gate_decision(policy, AnnotationTriage.doc_class, template_sha=None)
    worth = gate_decision(policy, AnnotationTriage.worth_annotating, template_sha=None)
    chars = func.char_length(Document.clean_text)
    stratum = case(
        ((worth.is_(False)) | (category == "stub"), 6),
        (category == "forecast_or_house_view", 1),
        (category == "data_release", 2),
        ((category == "filing") | Document.doc_type.in_(("filing", "disclosure")), 3),
        ((Source.license_class == LicenseClass.PREMIUM) & source_filter("tier1", tier1=tier1), 4),
        (
            (chars >= 1500)
            & (
                (category == "analysis")
                | Document.doc_type.in_(("pdf", "research", "report", "house_view", "outlook"))
            ),
            0,
        ),
        ((chars <= 600) & (category.in_(("news", "data_release")) | worth.is_(True)), 5),
        else_=None,
    )
    candidates = (
        select(Document.id, stratum.label("stratum"))
        .join(Source, Source.id == Document.source_id)
        .where(
            has_information(policy),
            redistributable_body(Document.meta),
            ~awaiting_premium_full_text(session),
        )
        .subquery()
    )
    ranked = (
        select(
            candidates.c.id,
            candidates.c.stratum,
            func.row_number()
            .over(
                partition_by=candidates.c.stratum,
                order_by=(func.md5(cast(candidates.c.id, Text) + f"|{seed}"), candidates.c.id),
            )
            .label("rank"),
        )
        .where(candidates.c.stratum.is_not(None))
        .subquery()
    )
    return list(
        session.scalars(select(ranked.c.id).order_by(ranked.c.rank, ranked.c.stratum).limit(limit))
    )


def export_triage_trial(engine: Any, run_id: str, directory: Path) -> int:
    """Export one trial's isolated decisions in the format consumed by rescore."""
    import json
    from uuid import UUID

    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from mi.db.models import ExtractionRun

    UUID(run_id)  # Reject a malformed or accidentally broad selector.
    root = check_data_root()
    directory = directory if directory.is_absolute() else root / directory
    if ".." in directory.parts or not directory.is_relative_to(root):
        raise ValueError("export directory must be beneath MI_DATA_ROOT")
    if any(p.is_symlink() for p in (directory, *directory.parents) if p.is_relative_to(root)):
        raise ValueError("export directory must not contain symlinks")
    with Session(engine) as session:
        runs = session.scalars(
            select(ExtractionRun)
            .where(
                ExtractionRun.task == "annotation_triage_trial",
                ExtractionRun.provenance["trial_run_id"].astext == run_id,
            )
            .order_by(ExtractionRun.created_at, ExtractionRun.id)
        ).all()
        records = [
            (dict(decision), run.provenance.get("policy", {}))
            for run in runs
            for decision in run.provenance["trial_decisions"]
        ]
        gates = {}
        for decision, policy in records:
            if decision.get("role") == "gate" and decision.get("status") == "ok":
                gates[(str(decision["document_id"]), decision["content_version"])] = (
                    decision,
                    policy,
                )
        for decision, _ in records:
            gate_pair = gates.get((str(decision["document_id"]), decision["content_version"]))
            if gate_pair is None:
                continue
            gate, policy = gate_pair
            sampled = not gate["worth_annotating"] and in_triage_audit_sample(
                str(gate["document_id"]),
                gate["content_version"],
                policy.get("triage_audit_fraction", 0.1),
            )
            review = dict(decision.get("review") or {})
            review["sampled_gate_no"] = sampled
            if decision.get("role") != "gate" and decision.get("status") == "ok":
                review["gate_decision_id"] = gate["decision_id"]
                review["disagreement"] = decision["worth_annotating"] != gate[
                    "worth_annotating"
                ] or decision.get("doc_class") != gate.get("doc_class")
            decision["review"] = review
        records = [decision for decision, _ in records]
        document_ids = {UUID(str(decision["document_id"])) for decision in records}
        metadata = dict(
            session.execute(
                select(Document.id, Document.meta).where(Document.id.in_(document_ids))
            ).all()
        )
        if any(
            UUID(str(decision["document_id"])) not in metadata
            or withholds_premium_body(metadata[UUID(str(decision["document_id"]))])
            or withholds_premium_body(decision.get("input_meta"))
            for decision in records
        ):
            raise ValueError("trial contains missing or withheld document bodies")
    if not records:
        raise ValueError(f"no triage decisions for trial {run_id}")
    directory = private_dir(root, *directory.relative_to(root).parts)
    if any(directory.glob("*.json")):
        raise ValueError("export directory already contains JSON files; use an empty directory")
    for decision in records:
        record = {
            "doc_id": decision["document_id"],
            "content_version": decision["content_version"],
            "clean_text": decision["input_lead"],
            "triage": decision,
        }
        decision_id = str(UUID(str(decision["decision_id"])))
        write_private(
            root,
            str((directory / f"{decision_id}.json").relative_to(root)),
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        )
    return len(records)
