"""Exercise the real Q3c materializer, including both persisted anchor variants."""

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import event, select

from mi.core.settings import get_settings
from mi.db.models import ReactionContract, ReactionEvaluation, ReactionLabel, ReactionReturn
from mi.grading.data import build_report, load_observations
from mi.grading.engine import aggregate
from mi.grading.report import markdown
from mi.labels.build import CALENDARS
from mi.labels.calendars import US_2025_2026
from mi.labels.policy import DEFAULT_POLICY
from mi.ops import window
from mi.registry.loader import load_registry
from tests.db.test_q3c_labels import build, document, labels, price_points, vintage
from tests.grading.test_data_db import annotate, seed
from tests.grading.test_engine import plan
from tests.work_window_clock import host_work_clock  # noqa: F401

pytestmark = pytest.mark.db


def materialized_plan(v, **updates):
    return plan(
        vintage_id=v.id,
        policy_version=DEFAULT_POLICY.version,
        calendar_versions=tuple(c.version for c in CALENDARS.values()),
        horizons=(1,),
        min_train_sessions=10,
        test_sessions=180,
        **updates,
    )


@pytest.mark.parametrize("outside", ["clock", "configuration"])
def test_real_label_build_respects_scoped_host_admission(session, monkeypatch, outside):
    """Admit fixture work at night while preserving the real pre-I/O daytime gate."""
    load_registry(session)
    doc = document(session, lang="en")
    v = vintage(session)
    settings = get_settings()
    night = window.utc_now()
    configured = window.runtime_window()
    assert window.allowed()
    assert not window.override_active()
    assert window.execution_deadline() is None

    statements = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    with monkeypatch.context() as daytime:
        if outside == "clock":
            daytime.setattr(window, "utc_now", lambda: datetime(2026, 11, 15, 12, tzinfo=UTC))
        else:
            daytime.setenv("MI_WINDOW_START", "12:00")
            daytime.setenv("MI_WINDOW_END", "13:00")
            daytime.setenv("MI_WINDOW_TIMEZONE", "UTC")
        event.listen(session.bind, "before_cursor_execute", capture)
        try:
            # A night-time evaluation timestamp cannot admit daytime host work.
            with pytest.raises(window.WindowClosed):
                build(session, settings, v, [doc], at=night)
        finally:
            event.remove(session.bind, "before_cursor_execute", capture)
    assert statements == []
    assert window.utc_now() == night
    assert window.runtime_window() == configured
    assert window.execution_deadline() is None

    # Restoring the fixture clock/config admits the same real materializer.
    build(session, settings, v, [doc])
    assert labels(session, doc, asset="SPX", horizon=1)
    assert window.execution_deadline() is None
    assert not window.override_active()


@pytest.mark.parametrize("selection", ["deterministic_registry", "annotation_consensus"])
def test_bilingual_context_identity_survives_real_label_build(session, selection):
    load_registry(session)
    text = "Brent crude oil" if selection == "deterministic_registry" else "Unrelated news"
    english = document(session, lang="en", text="Unrelated news")
    russian = document(session, lang="ru", text=text)
    v = vintage(session, price_points("Brent", market="US"))
    cfg = materialized_plan(v, context_assets=("Brent",))
    for doc in (english, russian):
        annotate(
            session,
            doc,
            cfg,
            revision=1,
            target_id="CMDTY.BRENT",
            created_at=doc.published_at,
            surprise=1,
        )
    build(session, get_settings(), v, [english, russian])
    assert (
        labels(session, english, asset="Brent", horizon=1)[0].inputs["selection"]["selection"]
        == "market_context"
    )
    assert (
        labels(session, russian, asset="Brent", horizon=1)[0].inputs["selection"]["selection"]
        == selection
    )
    observations, _ = load_observations(session, cfg)
    brent = [r for r in observations if r["asset"] == "Brent"]
    assert len(brent) == 2  # Pre-anchor annotations supply only prospective cells.
    assert all(r["context"] and r["outcome"] is not None for r in brent)
    assert len({r["outcome"] for r in brent}) == 1
    assert len(aggregate(brent)) == 1
    report = build_report(session, cfg)
    assert all(m["opportunities"] == 0 for m in report["metrics"] if m["kind"] == "cross_section")
    assert sum(m["opportunities"] for m in report["metrics"] if m["asset"] == "Brent") == 6


@pytest.mark.parametrize("target", ["FX.CNYRUB", "INDEX.MCFTR", "INDEX.RGBI", "US.GOVT_YIELD.2Y"])
def test_non_equities_never_enter_excess_denominators_even_when_outcomes_missing(session, target):
    load_registry(session)
    doc = document(session, lang="en" if target.startswith("US.") else "ru")
    v = vintage(session)
    cfg = materialized_plan(v)
    annotate(session, doc, cfg, revision=1, target_id=target, created_at=doc.published_at)
    build(session, get_settings(), v, [doc])
    assert labels(session, doc, asset=target, horizon=1)
    observations, _ = load_observations(session, cfg)
    target_rows = [r for r in observations if r["asset"] == target]
    assert target_rows and all(r["context"] for r in target_rows)
    assert all(r["unit"] == ("bp" if target.startswith("US.") else "fraction") for r in target_rows)
    report = build_report(session, cfg)
    assert all(
        m["opportunities"] == m["predictions"] == m["abstentions"] == m["missing_outcomes"] == 0
        for m in report["metrics"]
        if m["kind"] == "cross_section"
    )


def test_live_late_backfill_and_both_label_variants_have_correct_coverage_and_anchors(session):
    load_registry(session)
    opens = [at for at in US_2025_2026.opens if at.year == 2026]
    docs = []
    for i in range(11):
        published = opens[40 + i] - timedelta(hours=1)
        ingestion = published if i < 5 else opens[90 + i] - timedelta(hours=1)
        doc = document(
            session,
            lang="en",
            at=published,
            first_seen_at=ingestion,
            ingested_at=ingestion,
            backfill=i >= 5,
        )
        docs.append(doc)
    v = vintage(session, price_points("SPX", market="US"))
    cfg = materialized_plan(v)
    for i, doc in enumerate(docs):
        annotate(
            session,
            doc,
            cfg,
            revision=1,
            target_id="INDEX.SPX",
            surprise=float(i % 3),
            created_at=doc.published_at if i < 3 else opens[120 + i],
        )
    build(session, get_settings(), v, docs)
    partial = build_report(session, cfg)
    prospective = next(
        m
        for m in partial["metrics"]
        if m["asset"] == "SPX"
        and m["stratum"] == "prospective"
        and m["field"] == "surprise"
        and m["opportunities"] > 0
    )
    assert prospective["opportunities"] == 5 and prospective["predictions"] == 3
    assert prospective["coverage"] == 0.6 and prospective["eligible"]
    assert partial["label_support"]["backfill_without_retrospective_labels"] == 24
    assert "24 backfill label cells" in markdown(partial)
    # Add the explicit historical variant after the prospective variant. Neither
    # insertion/SQL order nor a same-anchor tie may create duplicate opportunities.
    build(session, get_settings(), v, docs, prospective=False)
    observations, _ = load_observations(session, cfg)
    assert len(observations) == 52  # (5 prospective + 2 late live + 6 backfill) x 4 assets
    identities = [
        (r["document_id"], r["stratum"], r["asset"], r["calendar"], r["horizon"])
        for r in observations
    ]
    assert len(identities) == len(set(identities))
    for doc in docs[5:]:
        historical = labels(session, doc, prospective=False, asset="SPX", horizon=1)[0]
        ingested = labels(session, doc, prospective=True, asset="SPX", horizon=1)[0]
        assert historical.anchor < ingested.anchor
        selected = [
            r for r in observations if r["document_id"] == str(doc.id) and r["asset"] == "SPX"
        ]
        assert len(selected) == 1 and selected[0]["stratum"] == "retrospective"
        assert selected[0]["anchor"] == historical.anchor and selected[0]["surprise"] is not None
    complete = build_report(session, cfg)
    assert complete["label_support"]["backfill_without_retrospective_labels"] == 0
    metrics = [
        m
        for m in complete["metrics"]
        if m["asset"] == "SPX"
        and m["field"] == "surprise"
        and m["calendar"] == US_2025_2026.version
    ]
    assert {m["stratum"]: m["coverage"] for m in metrics} == {
        "prospective": 0.6,
        "retrospective": 1.0,
    }
    assert all(m["eligible"] and m["score"] is not None for m in metrics)
    assert {m["stratum"]: m["opportunities"] for m in metrics} == {
        "prospective": 5,
        "retrospective": 8,
    }


def test_retrospective_story_excludes_pre_anchor_original_and_uses_late_repost(session):
    cfg, docs, _ = seed(session)
    docs[1].story_cluster_id = docs[0].story_cluster_id
    # Same asset on an original and a later repost, with timely and late annotations.
    original = session.scalar(select(ReactionLabel).filter_by(document_id=docs[0].id))
    repost_window = ReactionReturn(
        **{
            key: getattr(original, key)
            for key in ("asset", "horizon", "policy_version", "calendar_version", "vintage_id")
        },
        anchor=original.anchor + timedelta(days=3),
        inputs={"data": {"asset": {"kind": "equity"}}},
    )
    session.add(repost_window)
    session.flush()
    for prospective in (False, True):
        session.add(
            ReactionLabel(
                **{
                    column.name: getattr(original, column.name)
                    for column in ReactionLabel.__table__.columns
                    if column.name not in {"document_id", "prospective", "anchor", "return_id"}
                },
                document_id=docs[1].id,
                prospective=prospective,
                anchor=repost_window.anchor,
                return_id=repost_window.id,
            )
        )
    annotate(session, docs[0], cfg, surprise=1)
    annotate(session, docs[1], cfg, surprise=2, created_at=original.anchor + timedelta(days=4))
    observations, _ = load_observations(session, cfg)
    cell = next(
        r
        for r in aggregate(observations)
        if r["story"] == docs[0].story_cluster_id
        and r["stratum"] == "retrospective"
        and r["asset"] == "A0"
    )
    assert cell["surprise"] == 2
    assert cell["surprise_count"] == 1


@pytest.mark.parametrize(
    "zone,hour,minute", [("America/New_York", 23, 30), ("Pacific/Kiritimati", 0, 30)]
)
def test_loader_holdout_cutoff_and_evaluation_queries_use_pinned_local_dates(
    session, zone, hour, minute
):
    cfg, _, _ = seed(session)
    zoneinfo = ZoneInfo(zone)
    opens = [
        datetime(2026, 9, 20, hour, minute, tzinfo=zoneinfo) + timedelta(days=i) for i in range(15)
    ]
    session.add(
        ReactionContract(
            policy_version="test",
            calendar_version="night",
            manifest={
                "calendar": {
                    "start": "2026-01-01",
                    "end": "2027-01-31",
                    "timezone": zone,
                    "opens": [at.isoformat() for at in opens],
                }
            },
        )
    )
    session.flush()
    windows = []
    for pos in (9, 10, 11):  # Sep 29, Sep 30, sealed Oct 1
        window = ReactionReturn(
            asset="SPX",
            anchor=opens[pos],
            horizon=1,
            policy_version="test",
            calendar_version="night",
            vintage_id=cfg.vintage_id,
            inputs={"data": {"asset": {"kind": "price"}}},
        )
        session.add(window)
        session.flush()
        # Separate documents keep each label's composite key distinct.
        doc = document(session, at=opens[pos] - timedelta(hours=1))
        session.add(
            ReactionLabel(
                document_id=doc.id,
                document_revision=1,
                prospective=True,
                asset="SPX",
                anchor=opens[pos],
                horizon=1,
                policy_version="test",
                calendar_version="night",
                vintage_id=cfg.vintage_id,
                return_id=window.id,
                inputs={},
            )
        )
        session.add(
            ReactionEvaluation(
                return_id=window.id,
                evaluated_at=cfg.evaluated_at,
                unit="fraction",
                matured=True,
                raw=0.1,
                excess=None,
                excess_reason="not_applicable",
                scaled=None,
                scaled_reason="insufficient_history",
                sigma=None,
                final=True,
            )
        )
        windows.append(window)
    session.flush()
    requested = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        if "FROM reaction_evaluations" in statement:
            requested.append(str(parameters))

    event.listen(session.bind, "before_cursor_execute", capture)
    try:
        observations, _ = load_observations(
            session,
            cfg.model_copy(
                update={
                    "calendar_versions": ("night",),
                    "horizons": (1,),
                    "min_train_sessions": 1,
                    "test_sessions": 30,
                }
            ),
        )
    finally:
        event.remove(session.bind, "before_cursor_execute", capture)
    assert len(observations) == 4
    assert {r["anchor"].date() for r in observations} == {date(2026, 9, 29), date(2026, 9, 30)}
    assert all(r["outcome"] == 0.1 for r in observations if r["anchor"].day == 29)
    assert str(windows[0].id) in str(requested)
    assert all(str(window.id) not in str(requested) for window in windows[1:])


@pytest.mark.parametrize("historical_first", [False, True])
@pytest.mark.parametrize("annotation_pos", [39, 50, 60])
def test_live_label_variant_choice_is_independent_of_insertion_order(
    session, historical_first, annotation_pos
):
    load_registry(session)
    opens = [at for at in US_2025_2026.opens if at.year == 2026]
    published, ingestion = opens[40] - timedelta(hours=1), opens[60] - timedelta(hours=1)
    doc = document(session, lang="en", at=published, first_seen_at=ingestion, ingested_at=ingestion)
    v = vintage(session)
    cfg = materialized_plan(v)
    annotate(session, doc, cfg, revision=1, created_at=opens[annotation_pos], target_id="INDEX.SPX")
    for prospective in (not historical_first, historical_first):
        build(session, get_settings(), v, [doc], prospective=prospective)
    observations, _ = load_observations(session, cfg)
    spx = {r["stratum"]: r for r in observations if r["asset"] == "SPX"}
    assert spx["prospective"]["anchor"] == opens[60]
    if annotation_pos < 60:
        # Even a prediction after the historical anchor is prospective when it
        # precedes the ingestion-based prospective anchor. Never pool it.
        assert len(observations) == 4
        assert set(spx) == {"prospective"}
        assert all(r["surprise"] == 2 for r in observations)
    else:
        assert len(observations) == 8
        assert spx["prospective"]["surprise"] is None
        assert spx["retrospective"]["anchor"] == opens[40]
        assert spx["retrospective"]["surprise"] == 2
