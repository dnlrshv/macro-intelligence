from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import event, select

from mi.db import migrate
from mi.db.models import (
    Annotation,
    AnnotationEntity,
    Document,
    ExtractionRun,
    PriceVintage,
    ReactionContract,
    ReactionEvaluation,
    ReactionLabel,
    ReactionReturn,
    Source,
    Target,
)
from mi.grading.data import build_report, load_observations
from tests.grading.test_engine import calendar, plan

pytestmark = pytest.mark.db


def seed(session):
    opens = calendar()
    vintage_id = uuid4()
    cfg = plan(vintage_id=vintage_id)
    session.add(
        PriceVintage(id=vintage_id, source="test", cutoff=cfg.evaluated_at - timedelta(days=5))
    )
    session.add(
        ReactionContract(
            policy_version="test",
            calendar_version="test",
            manifest={
                "calendar": {
                    "start": "2026-01-01",
                    "end": "2027-01-31",
                    "timezone": "UTC",
                    "opens": [o.isoformat() for o in opens],
                }
            },
        )
    )
    source = Source(slug=uuid4().hex, name="test", source_type="rss")
    session.add(source)
    session.flush()
    docs = []
    windows = []
    for i, (pos, asset) in enumerate(
        ((13, "A0"), (13, "A1"), (13, "A2"), (14, "SPX"), (27, "A0"), (92, "A0"))
    ):
        doc = Document(
            source_id=source.id,
            story_cluster_id=f"story-{i}",
            clean_text="quoted evidence",
            content_version=2,
            backfill=False,
            published_at=opens[pos] - timedelta(days=1),
        )
        session.add(doc)
        session.flush()
        context = asset == "SPX"
        dimensions = {
            "asset": asset,
            "anchor": opens[pos],
            "horizon": 3,
            "policy_version": "test",
            "calendar_version": "test",
            "vintage_id": vintage_id,
        }
        window = ReactionReturn(
            **dimensions,
            inputs={"data": {"asset": {"kind": "price" if asset == "SPX" else "equity"}}},
        )
        session.add(window)
        session.flush()
        session.add(
            ReactionLabel(
                document_id=doc.id,
                document_revision=2,
                prospective=True,
                **dimensions,
                return_id=window.id,
                inputs={
                    "target_id": "INDEX.SPX" if context else asset,
                    "selection": {
                        "selection": "market_context" if context else "deterministic_registry"
                    },
                },
            )
        )
        session.add(
            ReactionEvaluation(
                return_id=window.id,
                evaluated_at=cfg.evaluated_at,
                unit="fraction",
                matured=True,
                raw=float(i) + 10.0,
                excess=float(i),
                scaled=0.1,
                sigma=1.0,
                final=True,
            )
        )
        docs.append(doc)
        windows.append(window)
    for target_id in ("A0", "A1", "A2", "INDEX.SPX"):
        session.add(Target(id=target_id, name=target_id, kind="stock"))
    session.flush()
    return cfg, docs, windows


def annotate(
    session,
    doc,
    cfg,
    *,
    revision=2,
    seat="rev",
    template=None,
    schema="v1",
    created_at=None,
    ok=True,
    direction=-1,
    sentiment=-0.5,
    target_id="A0",
    surprise=2.0,
):
    run = ExtractionRun(
        document_id=doc.id,
        task="annotation",
        provider="test",
        mode="cli",
        raw_json="{}",
        model="model",
        prompt_sha="a" * 64,
        schema_version=schema,
        provenance={"seat": "seat"},
    )
    session.add(run)
    session.flush()
    annotation = Annotation(
        extraction_run_id=run.id,
        document_id=doc.id,
        content_version=revision,
        input_signature=uuid4().hex * 2,
        seat_revision=seat,
        template_sha=template or "a" * 64,
        schema_version=schema,
        effort="high",
        requested_model="model",
        resolved_model="model",
        cli_version="1",
        ok=ok,
        status="ok" if ok else "failed",
        error=None if ok else "abstain",
        event_type="other",
        is_new_information=True,
        surprise=surprise,
        summary_en="Summary.",
        created_at=created_at or calendar()[0],
    )
    session.add(annotation)
    session.flush()
    if ok:
        session.add(
            AnnotationEntity(
                annotation_id=annotation.id,
                document_id=doc.id,
                extraction_run_id=run.id,
                ordinal=0,
                kind="ticker",
                target_id=target_id,
                direction=direction,
                magnitude=3.0,
                sentiment=sentiment,
                expected_horizon="days",
                confidence=0.9,
                evidence_quote="quoted",
                char_start=0,
                char_end=6,
            )
        )
    session.flush()
    return annotation


def test_pinned_revision_prompt_schema_seat_asof_and_abstention_denominator(session):
    cfg, docs, _windows = seed(session)
    # A wrong revision/prompt/schema/seat may never fill a declared cell.
    annotate(session, docs[0], cfg, revision=1)
    annotate(session, docs[0], cfg, template="b" * 64)
    annotate(session, docs[0], cfg, schema="v2")
    annotate(session, docs[0], cfg, seat="unselected")
    annotate(session, docs[0], cfg, ok=False)
    invalid_rows, _ = load_observations(session, cfg)
    assert all(r["surprise"] is None for r in invalid_rows)
    # The successful cell gives direction*magnitude=-3, not a confidence-weighted score.
    annotate(session, docs[1], cfg, created_at=cfg.evaluated_at + timedelta(days=1))
    successful = annotate(session, docs[0], cfg)
    rows, _ = load_observations(session, cfg)
    first = next(
        r for r in rows if r["document_id"] == str(docs[0].id) and r["stratum"] == "prospective"
    )
    assert (
        first["direction_magnitude"] == -3.0
        and first["sentiment"] == -0.5
        and first["surprise"] == 2.0
    )
    assert first["outcome"] == 0.0  # equity excess, not raw=10
    missing = [r for r in rows if r["document_id"] in {str(docs[1].id), str(docs[2].id)}]
    assert missing and all(r["surprise"] is None for r in missing)
    assert len(rows) == 9  # 5 prospective + 4 retrospective; the pre-anchor-only cell is excluded
    assert successful.content_version == 2


def test_late_and_backfill_annotations_are_retrospective_and_context_uses_raw(session):
    cfg, docs, _ = seed(session)
    annotate(session, docs[0], cfg, created_at=calendar()[13] + timedelta(seconds=1))
    docs[1].backfill = True
    annotate(session, docs[1], cfg)
    annotate(session, docs[3], cfg)
    original = session.scalar(select(ReactionLabel).filter_by(document_id=docs[1].id))
    session.add(
        ReactionLabel(
            **{
                column.name: getattr(original, column.name)
                for column in ReactionLabel.__table__.columns
                if column.name != "prospective"
            },
            prospective=False,
        )
    )
    session.flush()
    rows, _ = load_observations(session, cfg)
    late = {r["stratum"]: r for r in rows if r["document_id"] == str(docs[0].id)}
    assert late["prospective"]["surprise"] is None
    assert late["retrospective"]["surprise"] == 2.0
    backfill = {r["stratum"]: r for r in rows if r["document_id"] == str(docs[1].id)}
    assert set(backfill) == {"retrospective"}
    assert backfill["retrospective"]["surprise"] == 2.0
    context = next(r for r in rows if r["asset"] == "SPX" and r["stratum"] == "prospective")
    assert context["outcome"] == 13.0 and context["context"]
    # Entity signal is asset-specific; do not transfer A0 sentiment onto SPX.
    assert context["sentiment"] is None and context["surprise"] == 2.0


def test_loader_never_fetches_sealed_or_split_crossing_outcomes_and_selects_asof(session):
    cfg, docs, windows = seed(session)
    earlier = cfg.evaluated_at - timedelta(days=1)
    session.add(
        ReactionEvaluation(
            return_id=windows[0].id,
            evaluated_at=earlier,
            unit="fraction",
            matured=True,
            raw=99.0,
            excess=88.0,
            scaled=77.0,
            sigma=1.0,
            final=False,
        )
    )
    session.flush()
    requested = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        if "FROM reaction_evaluations" in statement:
            requested.append((statement, parameters))

    event.listen(session.bind, "before_cursor_execute", capture)
    try:
        rows, _ = load_observations(session, cfg)
        earlier_rows, _ = load_observations(
            session, cfg.model_copy(update={"evaluated_at": earlier})
        )
    finally:
        event.remove(session.bind, "before_cursor_execute", capture)
    assert requested
    params = str(requested)
    assert str(windows[0].id) in params
    assert str(windows[4].id) not in params and str(windows[5].id) not in params
    assert all(r["anchor"].month < 10 for r in rows)
    assert next(r for r in rows if r["document_id"] == str(docs[0].id))["outcome"] == 0.0
    assert next(r for r in earlier_rows if r["document_id"] == str(docs[0].id))["outcome"] == 88.0
    # No evaluated vintage available at this earlier clock: fail closed.
    with pytest.raises(ValueError, match="vintage"):
        load_observations(
            session, cfg.model_copy(update={"evaluated_at": earlier - timedelta(days=10)})
        )


def test_report_reads_existing_schema_without_writes_and_keeps_one_migration_head(session):
    cfg, docs, _ = seed(session)
    annotate(session, docs[0], cfg)
    statements = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(session.bind, "before_cursor_execute", capture)
    try:
        result = build_report(session, cfg)
    finally:
        event.remove(session.bind, "before_cursor_execute", capture)
    assert result["metrics"] and result["holdout"] == "sealed"
    assert all(s.lstrip().upper().startswith("SELECT") for s in statements)
    assert len(migrate.heads()) == 1


def test_database_to_report_preserves_nontrivial_daily_ic_and_neutral_predictions(session):
    cfg, docs, _windows = seed(session)
    for asset_number, doc in enumerate(docs[:3]):
        annotate(
            session,
            doc,
            cfg,
            target_id=f"A{asset_number}",
            direction=asset_number - 1,
            sentiment=(asset_number - 1) / 2,
            surprise=asset_number - 1,
        )
    for pos in (14, 15):
        for asset_number in range(3):
            doc = Document(
                source_id=docs[0].source_id,
                story_cluster_id=f"new-{pos}-{asset_number}",
                clean_text="quoted evidence",
                content_version=2,
                backfill=False,
            )
            session.add(doc)
            session.flush()
            dimensions = {
                "asset": f"A{asset_number}",
                "anchor": calendar()[pos],
                "horizon": 3,
                "policy_version": "test",
                "calendar_version": "test",
                "vintage_id": cfg.vintage_id,
            }
            window = ReactionReturn(**dimensions, inputs={"data": {"asset": {"kind": "equity"}}})
            session.add(window)
            session.flush()
            session.add(
                ReactionLabel(
                    document_id=doc.id,
                    document_revision=2,
                    prospective=True,
                    **dimensions,
                    return_id=window.id,
                    inputs={
                        "target_id": f"A{asset_number}",
                        "selection": {"selection": "deterministic_registry"},
                    },
                )
            )
            session.add(
                ReactionEvaluation(
                    return_id=window.id,
                    evaluated_at=cfg.evaluated_at,
                    unit="fraction",
                    matured=True,
                    raw=2.0 - asset_number,
                    excess=float(asset_number),
                    scaled=0.1,
                    sigma=1.0,
                    final=True,
                )
            )
            annotate(
                session,
                doc,
                cfg,
                target_id=f"A{asset_number}",
                direction=asset_number - 1,
                sentiment=(asset_number - 1) / 2,
                surprise=asset_number - 1,
            )
    session.flush()
    report = build_report(session, cfg)
    metrics = [
        m
        for m in report["metrics"]
        if m["kind"] == "cross_section" and m["stratum"] == "prospective"
    ]
    assert len(metrics) == 3
    assert all(
        m["score"] == 1.0 and m["n_dates"] == 3 and m["coverage"] == 1.0 and m["eligible"]
        for m in metrics
    )
    assert all(m["predictions"] == 9 and m["abstentions"] == 0 for m in metrics)
    assert len(report["daily_ic"]) == 9
    assert sum(d["stratum"] == "prospective" for d in report["daily_ic"]) == 9
    assert sum(d["stratum"] == "retrospective" for d in report["daily_ic"]) == 0
    assert all(d["n_assets"] == 3 and d["ic"] == 1.0 for d in report["daily_ic"])


def test_reaction_join_excludes_other_price_vintages_policies_and_calendars(session):
    cfg, docs, _windows = seed(session)
    other_vintage = uuid4()
    session.add(PriceVintage(id=other_vintage, source="other", cutoff=cfg.evaluated_at))
    contract = session.get(ReactionContract, ("test", "test"))
    for policy, calendar_version in (("other-policy", "test"), ("test", "other-calendar")):
        session.add(
            ReactionContract(
                policy_version=policy, calendar_version=calendar_version, manifest=contract.manifest
            )
        )
    session.flush()
    for vintage_id, policy, calendar_version in (
        (other_vintage, "test", "test"),
        (cfg.vintage_id, "other-policy", "test"),
        (cfg.vintage_id, "test", "other-calendar"),
    ):
        dimensions = {
            "asset": "A0",
            "anchor": calendar()[13],
            "horizon": 3,
            "policy_version": policy,
            "calendar_version": calendar_version,
            "vintage_id": vintage_id,
        }
        window = ReactionReturn(**dimensions, inputs={"data": {"asset": {"kind": "equity"}}})
        session.add(window)
        session.flush()
        session.add(
            ReactionLabel(
                document_id=docs[0].id,
                document_revision=2,
                prospective=True,
                **dimensions,
                return_id=window.id,
                inputs={"target_id": "A0"},
            )
        )
        session.add(
            ReactionEvaluation(
                return_id=window.id,
                evaluated_at=cfg.evaluated_at,
                unit="fraction",
                matured=True,
                raw=-999.0,
                excess=-999.0,
                scaled=-999.0,
                sigma=1.0,
                final=True,
            )
        )
    session.flush()
    observations, _ = load_observations(session, cfg)
    assert len(observations) == 10
    assert all(r["outcome"] != -999.0 for r in observations)
    assert all(r["calendar"] == "test" for r in observations)


@pytest.mark.parametrize("historical_offset", [None, -3, 3])
@pytest.mark.parametrize("annotation_offset", [-1, 0, 1])
def test_live_tracks_classify_annotations_by_prospective_anchor(
    session, historical_offset, annotation_offset
):
    cfg, docs, windows = seed(session)
    anchor = windows[0].anchor
    if historical_offset is not None:
        original = session.scalar(select(ReactionLabel).filter_by(document_id=docs[0].id))
        dimensions = {
            key: getattr(original, key)
            for key in ("asset", "horizon", "policy_version", "calendar_version", "vintage_id")
        }
        historical_anchor = anchor + timedelta(days=historical_offset)
        historical_window = ReactionReturn(
            **dimensions,
            anchor=historical_anchor,
            inputs=windows[0].inputs,
        )
        session.add(historical_window)
        session.flush()
        session.add(
            ReactionLabel(
                **dimensions,
                document_id=docs[0].id,
                document_revision=2,
                prospective=False,
                anchor=historical_anchor,
                return_id=historical_window.id,
                inputs=original.inputs,
            )
        )
    # The exact prospective anchor is retrospective. A historical label must
    # never change that boundary, regardless of which side of it an annotation lies.
    annotate(
        session, docs[0], cfg, created_at=anchor + timedelta(seconds=annotation_offset), surprise=2
    )
    observations, _ = load_observations(session, cfg)
    tracks = {r["stratum"]: r for r in observations if r["document_id"] == str(docs[0].id)}
    assert tracks["prospective"]["anchor"] == anchor
    if annotation_offset < 0:
        assert set(tracks) == {"prospective"}
        selected = tracks["prospective"]
    else:
        assert set(tracks) == {"prospective", "retrospective"}
        assert tracks["prospective"]["surprise"] is None
        assert tracks["prospective"]["direction_magnitude"] is None
        assert tracks["prospective"]["sentiment"] is None
        assert tracks["retrospective"]["anchor"] == anchor + timedelta(days=historical_offset or 0)
        selected = tracks["retrospective"]
    assert selected["surprise"] == 2
    assert selected["direction_magnitude"] == -3
    assert selected["sentiment"] == -0.5


def test_pre_anchor_only_live_cells_are_excluded_from_retrospective_denominator_per_cohort(session):
    from mi.grading.schema import Cohort

    cfg, docs, _ = seed(session)
    cfg = cfg.model_copy(
        update={
            "cohorts": (
                *cfg.cohorts,
                Cohort(
                    name="absent",
                    seat_revision="absent",
                    template_sha="a" * 64,
                    schema_version="v1",
                ),
            )
        }
    )
    annotate(session, docs[0], cfg)
    annotate(session, docs[1], cfg, schema="wrong")
    annotate(session, docs[2], cfg, ok=False)
    observations, _ = load_observations(session, cfg)
    assert not any(
        r["document_id"] == str(docs[0].id)
        and r["cohort"] == "seat"
        and r["stratum"] == "retrospective"
        for r in observations
    )
    report = build_report(session, cfg)
    metrics = {
        (m["cohort"], m["stratum"]): m
        for m in report["metrics"]
        if m["kind"] == "cross_section" and m["field"] == "surprise"
    }
    assert metrics["seat", "prospective"]["opportunities"] == 3
    assert metrics["seat", "prospective"]["predictions"] == 1
    assert metrics["seat", "prospective"]["coverage"] == pytest.approx(1 / 3)
    assert metrics["seat", "retrospective"]["opportunities"] == 2
    assert metrics["seat", "retrospective"]["predictions"] == 0
    assert metrics["seat", "retrospective"]["abstentions"] == 2
    assert metrics["seat", "retrospective"]["coverage"] == 0
    for stratum in ("prospective", "retrospective"):
        assert metrics["absent", stratum]["opportunities"] == 3
        assert metrics["absent", stratum]["abstentions"] == 3
    assert report["family_size"] == 24  # No pooled third stratum.


def test_live_historical_only_label_cannot_substitute_for_prospective_timing_boundary(session):
    from mi.grading.report import markdown

    cfg, docs, _ = seed(session)
    original = session.scalar(select(ReactionLabel).filter_by(document_id=docs[0].id))
    historical_only = Document(
        source_id=docs[0].source_id,
        clean_text="quoted evidence",
        content_version=2,
        backfill=False,
    )
    session.add(historical_only)
    session.flush()
    session.add(
        ReactionLabel(
            **{
                column.name: getattr(original, column.name)
                for column in ReactionLabel.__table__.columns
                if column.name not in {"document_id", "prospective"}
            },
            document_id=historical_only.id,
            prospective=False,
        )
    )
    annotate(session, historical_only, cfg)
    diagnostics = {}
    observations, _ = load_observations(session, cfg, diagnostics=diagnostics)
    assert not any(r["document_id"] == str(historical_only.id) for r in observations)
    assert diagnostics["live_without_prospective_anchors"] == 1
    assert "1 live label cells" in markdown(build_report(session, cfg))
