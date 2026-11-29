"""Q3c persistence, joins and incremental materialization acceptance tests."""

import pytest
from sqlalchemy import inspect

from mi.db import migrate


@pytest.mark.db
def test_q3c_single_head_and_materialization_schema(engine):
    assert migrate.heads() == ("0023",)
    assert {
        "reaction_contracts",
        "reaction_returns",
        "reaction_evaluations",
        "reaction_labels",
    } <= set(inspect(engine).get_table_names())


@pytest.mark.db
def test_q3c_migration_roundtrip_preserves_supported_existing_schema(scratch_dsn):
    from sqlalchemy import text

    from mi.db.engine import make_engine

    migrate.upgrade(scratch_dsn, "0015")
    eng = make_engine(scratch_dsn)
    try:
        with eng.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO sources (slug, name, source_type) VALUES ('q3c-control', 'Control', 'web')"
                )
            )
            before = conn.execute(text("SELECT * FROM sources")).all()
        for revision in ("0016", "0015", "0016"):
            if revision == "0015":
                migrate.downgrade(scratch_dsn, revision)
            else:
                migrate.upgrade(scratch_dsn, revision)
            with eng.connect() as conn:
                assert conn.execute(text("SELECT * FROM sources")).all() == before
            assert ("reaction_labels" in inspect(eng).get_table_names()) == (revision == "0016")
    finally:
        eng.dispose()


@pytest.fixture
def scenario(engine, tmp_path, monkeypatch):
    """One rollback-only transaction; no external data, caches, or provider calls."""
    import httpx
    from sqlalchemy.orm import Session

    from mi.core.settings import Settings
    from mi.registry.loader import load_registry

    def no_network(*args, **kwargs):
        raise AssertionError("network is forbidden in label tests")

    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    settings = Settings(data_root=tmp_path / "data", allow_any_data_root=True)
    with Session(engine) as session:
        load_registry(session)
        yield session, settings
        session.rollback()


def document(session, *, text="Unrelated news", lang="ru", regions=(), at=None, **overrides):
    import uuid
    from datetime import UTC, datetime

    from mi.db.models import Document, Source

    at = at or datetime(2026, 3, 9, 7, tzinfo=UTC)
    source = Source(
        slug=f"labels-{uuid.uuid4().hex}",
        name="Fixture",
        source_type="web",
        region_tags=list(regions),
    )
    session.add(source)
    session.flush()
    values = {
        "source_id": source.id,
        "lang": lang,
        "clean_text": text,
        "title": "Fixture",
        "published_at": at,
        "first_seen_at": at,
        "ingested_at": at,
        "available_at": at,
        "published_at_confidence": "high",
        "published_at_tz": "UTC",
        "content_version": 1,
    }
    values.update(overrides)
    doc = Document(**values)
    session.add(doc)
    session.flush()
    return doc


def vintage(session, points=(), *, cutoff=None):
    from datetime import UTC, datetime

    from mi.marketdata.q3b import new_vintage, persist_prices

    result = new_vintage(
        "fixture", cutoff or datetime(2026, 12, 30, tzinfo=UTC), {"source": "offline-fixture"}
    )
    persist_prices(session, list(points), result)
    return result


def build(session, settings, v, docs, *, at=None, **options):
    from datetime import UTC, datetime

    from mi.labels.build import build_labels

    return build_labels(
        session,
        vintage_id=v.id,
        evaluated_at=at or datetime(2026, 12, 30, tzinfo=UTC),
        document_ids=[doc.id for doc in docs],
        settings=settings,
        **options,
    )


def labels(session, doc, **filters):
    from sqlalchemy import select

    from mi.db.models import ReactionLabel

    return list(session.scalars(select(ReactionLabel).filter_by(document_id=doc.id, **filters)))


def result(session, doc, **filters):
    from datetime import UTC, datetime

    from mi.labels.build import label_results

    return label_results(
        session,
        evaluated_at=filters.pop("at", datetime(2026, 12, 30, tzinfo=UTC)),
        document_id=doc.id,
        **filters,
    )


def price_points(
    asset="IMOEX", *, market="MOEX", kind="price", missing=(), revision=False, known_at=None
):
    import math
    from datetime import UTC, datetime

    from mi.labels.build import CALENDARS
    from mi.marketdata.q3b import PricePoint

    calendar = CALENDARS[market]
    points = []
    for index, at in enumerate(calendar.opens):
        if index in missing:
            continue
        value = (
            (10 + index * 0.01 + (index % 3) * 0.03)
            if kind == "yield"
            else 100 * math.exp(index * 0.001 + (index % 3) * 0.002)
        )
        params = {"basis": "main_open", "session": "main", "asset_type": "index", "market": market}
        field = "open"
        if kind == "equity":
            field = "adjusted_open"
            params.update(
                asset_type="equity",
                adjustment_factor=1,
                adjustment_vendor="fixture-actions",
                adjustment_method="fixture-v1",
                cash_dividends_adjusted=True,
                corporate_action_coverage="splits_and_cash_dividends",
            )
        if kind == "yield":
            field = "yield"
            params.update(asset_type="yield", unit="percentage_points")
        known = known_at or datetime(2026, 3, 11, tzinfo=UTC)
        points.append(PricePoint(asset, field, at, value, known, **params))
        if revision:
            points.append(
                PricePoint(asset, field, at, value * 2, datetime(2026, 4, 1, tzinfo=UTC), **params)
            )
    return points


@pytest.mark.db
@pytest.mark.parametrize(
    "lang,regions,expected",
    [
        ("ru", (), {"IMOEX", "USD/RUB", "OFZ10y"}),
        ("ru-RU", (), {"IMOEX", "USD/RUB", "OFZ10y"}),
        ("en", ("RU",), {"IMOEX", "USD/RUB", "OFZ10y"}),
        ("en", (), {"SPX", "UST10y", "DXY", "Brent"}),
    ],
)
def test_context_and_exact_horizons_without_annotations(scenario, lang, regions, expected):
    session, settings = scenario
    doc = document(session, lang=lang, regions=regions)
    v = vintage(session)
    report = build(session, settings, v, [doc])
    rows = labels(session, doc)
    assert {row.asset for row in rows} == expected
    assert {row.horizon for row in rows} == {1, 3, 5, 10, 20, 60}
    assert len(rows) == len(expected) * 6 == report.labels_added
    assert all(row.inputs["selection"]["selection"] == "market_context" for row in rows)


@pytest.mark.db
@pytest.mark.parametrize(
    "text,expected,excluded",
    [
        ("SBER SBERP", {"EQ.MOEX.SBER", "EQ.MOEX.SBERP"}, set()),
        ("Новости Норникелю", {"EQ.MOEX.GMKN"}, set()),
        ("YDEX T", {"EQ.MOEX.YDEX", "EQ.MOEX.T"}, set()),
        (
            "YNDX TCSG Сбербанк",
            set(),
            {"EQ.MOEX.YDEX", "EQ.MOEX.T", "EQ.MOEX.SBER", "EQ.MOEX.SBERP"},
        ),
    ],
)
def test_deterministic_registry_matches_without_annotations(scenario, text, expected, excluded):
    session, settings = scenario
    doc = document(session, text=text)
    report = build(session, settings, vintage(session), [doc])
    assets = {row.asset for row in labels(session, doc)}
    assert expected <= assets
    assert not (excluded & assets)
    assert report.labels_added >= 18


@pytest.mark.db
def test_deduplicated_returns_and_incremental_rerun(scenario):
    from sqlalchemy import func, select

    from mi.db.models import ReactionEvaluation, ReactionReturn

    session, settings = scenario
    docs = [document(session), document(session)]
    v = vintage(session, price_points())
    first = build(session, settings, v, docs)
    assert (first.labels_added, first.returns_added, first.evaluations_added) == (36, 18, 18)
    assert {row.return_id for row in labels(session, docs[0])} == {
        row.return_id for row in labels(session, docs[1])
    }
    second = build(session, settings, v, docs)
    assert (second.labels_added, second.returns_added, second.evaluations_added) == (0, 0, 0)
    third = document(session)
    assert build(session, settings, v, [third]).labels_added == 18
    assert session.scalar(select(func.count()).select_from(ReactionReturn)) == 18
    assert session.scalar(select(func.count()).select_from(ReactionEvaluation)) == 18


@pytest.mark.db
def test_maturation_retains_anchor_and_matured_missing_endpoint(scenario):
    from datetime import UTC, datetime

    session, settings = scenario
    doc = document(session)
    v = vintage(session, price_points(missing=(45,)), cutoff=datetime(2026, 3, 11, tzinfo=UTC))
    build(session, settings, v, [doc], at=datetime(2026, 3, 10, 8, tzinfo=UTC))
    original = labels(session, doc, asset="IMOEX", horizon=1)[0]
    old_anchor = original.anchor
    early = result(session, doc, asset="IMOEX", horizon=1, at=datetime(2026, 3, 10, 8, tzinfo=UTC))[
        0
    ]
    assert early["matured"] is False and early["raw_reason"] == "not_matured"
    build(session, settings, v, [doc], at=datetime(2026, 3, 12, tzinfo=UTC))
    late = result(session, doc, asset="IMOEX", horizon=1)[0]
    assert late["label"].anchor == old_anchor
    assert late["matured"] is True
    # A different context asset with no prints stays explicitly missing after maturity.
    absent = result(session, doc, asset="USD/RUB", horizon=1)[0]
    assert absent["matured"] is True and absent["raw_reason"] == "reference_fixing_missing"
    assert (
        result(session, doc, asset="IMOEX", horizon=1, at=datetime(2026, 3, 10, 8, tzinfo=UTC))[0][
            "matured"
        ]
        is False
    )


@pytest.mark.db
def test_session_horizon_missing_price_does_not_shift_endpoint(scenario):
    from datetime import UTC, datetime

    from mi.labels.calendars import MOEX_2026

    session, settings = scenario
    at = MOEX_2026.opens[50]
    doc = document(session, at=at)
    v = vintage(session, price_points(missing=(52,)))
    build(session, settings, v, [doc])
    row = result(session, doc, asset="IMOEX", horizon=1)[0]
    assert row["label"].anchor == MOEX_2026.opens[51]
    assert row["matured"] is True and row["raw_reason"] == "end_missing"
    assert row["evaluation"].raw is None
    # Advancing evaluation cannot replace a permanently missing endpoint.
    report = build(session, settings, v, [doc], at=datetime(2026, 12, 31, tzinfo=UTC))
    assert report.evaluations_added == 0


@pytest.mark.db
@pytest.mark.parametrize("uncertain", ["date_only", "low", "unknown"])
def test_q1a_strict_after_uncertainty_and_prospective_floors(scenario, uncertain):
    from datetime import UTC, datetime

    from mi.labels.calendars import MOEX_2026, US_2025_2026

    session, settings = scenario
    published = datetime(2026, 3, 9, 0, tzinfo=UTC)
    kwargs = (
        {"published_at_confidence": "high", "meta": {"published_at_date_only": True}}
        if uncertain == "date_only"
        else {"published_at_confidence": uncertain}
    )
    doc = document(session, at=published, ingested_at=datetime(2026, 3, 11, tzinfo=UTC), **kwargs)
    v = vintage(session)
    build(session, settings, v, [doc])
    build(session, settings, v, [doc], prospective=False)
    assert (
        labels(session, doc, asset="IMOEX", horizon=1, prospective=True)[0]
        .anchor.date()
        .isoformat()
        == "2026-03-12"
    )
    assert (
        labels(session, doc, asset="IMOEX", horizon=1, prospective=False)[0]
        .anchor.date()
        .isoformat()
        == "2026-03-10"
    )
    # Equality with a main open always skips that open.
    exact = document(session, at=MOEX_2026.opens[50])
    build(session, settings, v, [exact])
    assert labels(session, exact, asset="IMOEX", horizon=1)[0].anchor == MOEX_2026.opens[51]
    # Market timezone recomputation: ingestion date differs in NY and Moscow.
    global_doc = document(
        session, lang="en", at=published, ingested_at=datetime(2026, 3, 11, 1, tzinfo=UTC), **kwargs
    )
    build(session, settings, v, [global_doc])
    assert labels(session, global_doc, asset="SPX", horizon=1)[0].anchor == next(
        at for at in US_2025_2026.opens if at.date().isoformat() == "2026-03-11"
    )


@pytest.mark.db
def test_calendar_out_of_range_persists_explicit_unknown_maturity(scenario):
    from datetime import UTC, datetime

    session, settings = scenario
    doc = document(session, at=datetime(2025, 12, 1, tzinfo=UTC))
    build(session, settings, vintage(session), [doc])
    for row in result(session, doc):
        assert row["label"].return_id is None
        assert row["matured"] is None
        assert (
            row["raw_reason"]
            == row["excess_reason"]
            == row["scaled_reason"]
            == "calendar_out_of_range"
        )


@pytest.mark.db
def test_raw_excess_scaling_and_strict_trailing_vintage(scenario):
    import math

    import numpy as np

    from mi.labels.calendars import MOEX_2026

    session, settings = scenario
    at = MOEX_2026.opens[70]
    doc = document(session, at=at, text="SBER")
    points = price_points("SBER", kind="equity") + price_points()
    # Change the anchor and endpoint only; no anchor jump may enter volatility.
    from dataclasses import replace

    points = [
        replace(
            p, value=p.value * (1.3 if p.symbol == "SBER" and p.as_of >= MOEX_2026.opens[71] else 1)
        )
        for p in points
    ]
    v = vintage(session, points)
    build(session, settings, v, [doc])
    measurement = result(session, doc, asset="EQ.MOEX.SBER", horizon=3)[0]["evaluation"]
    levels = {p.as_of: p.value for p in points if p.symbol == "SBER"}
    expected_sigma = np.std(np.diff(np.log([levels[x] for x in MOEX_2026.opens[10:71]])), ddof=1)
    raw = levels[MOEX_2026.opens[74]] / levels[MOEX_2026.opens[71]] - 1
    assert measurement.raw == pytest.approx(raw)
    assert measurement.excess == pytest.approx(0)
    assert measurement.sigma == pytest.approx(expected_sigma)
    assert measurement.scaled == pytest.approx(measurement.excess / (expected_sigma * math.sqrt(3)))
    assert measurement.raw_reason is measurement.excess_reason is measurement.scaled_reason is None


@pytest.mark.db
@pytest.mark.parametrize("benchmark", ["missing", "close", "off_instant"])
def test_benchmark_missing_or_wrong_basis_preserves_raw(scenario, benchmark):
    from dataclasses import replace
    from datetime import timedelta

    session, settings = scenario
    doc = document(session, text="SBER")
    points = price_points("SBER", kind="equity")
    if benchmark == "close":
        points += [
            replace(p, field="close", basis="daily_aggregate", session="daily_aggregate")
            for p in price_points()
        ]
    elif benchmark == "off_instant":
        points += [
            replace(
                p,
                as_of=p.as_of + timedelta(minutes=1),
                basis="daily_aggregate",
                session="daily_aggregate",
            )
            for p in price_points()
        ]
    build(session, settings, vintage(session, points), [doc])
    measured = result(session, doc, asset="EQ.MOEX.SBER", horizon=1)[0]["evaluation"]
    assert measured.raw is not None and measured.raw_reason is None
    assert measured.excess is measured.scaled is None
    assert measured.excess_reason == measured.scaled_reason
    assert measured.excess_reason in {"benchmark_missing", "benchmark_mismatch"}


@pytest.mark.db
def test_yield_bp_units_and_reference_fixing_availability(scenario):
    from datetime import UTC, datetime, timedelta

    from mi.labels.calendars import MOEX_2026
    from mi.marketdata.q3b import PricePoint

    session, settings = scenario
    doc = document(session, at=MOEX_2026.opens[70])
    points = price_points("OFZ10y", kind="yield")
    for i, at in enumerate(MOEX_2026.opens):
        points.append(
            PricePoint(
                "USD/RUB",
                "close",
                at - timedelta(hours=1),
                80 + i * 0.01,
                datetime(2026, 3, 11, tzinfo=UTC),
                published_at=at - timedelta(minutes=5),
                valid_until=at + timedelta(hours=10),
                basis="reference_fixing",
                session="reference_fx",
            )
        )
    build(session, settings, vintage(session, points), [doc])
    measured = result(session, doc, asset="OFZ10y", horizon=1)[0]["evaluation"]
    levels = {p.as_of: p.value for p in points if p.symbol == "OFZ10y"}
    assert measured.unit == "bp"
    assert measured.raw == pytest.approx(
        (levels[MOEX_2026.opens[72]] - levels[MOEX_2026.opens[71]]) * 100
    )
    assert measured.excess_reason == "not_applicable"
    assert measured.scaled is not None
    fx = result(session, doc, asset="USD/RUB", horizon=1)[0]["evaluation"]
    assert fx.raw == pytest.approx((80 + 72 * 0.01) / (80 + 71 * 0.01) - 1)
    assert fx.scaled is not None


@pytest.mark.db
def test_revision_policy_calendar_vintage_identities_and_immutable_manifests(scenario):
    from dataclasses import replace
    from datetime import timedelta

    from sqlalchemy import select

    from mi.db.models import ReactionContract, ReactionReturn
    from mi.labels.build import CALENDARS
    from mi.labels.calendars import MOEX_2026
    from mi.labels.policy import LabelPolicy

    session, settings = scenario
    doc = document(session, at=MOEX_2026.opens[50])
    first_vintage = vintage(session, price_points())
    build(session, settings, first_vintage, [doc])
    old = labels(session, doc, asset="IMOEX", horizon=1)[0]
    doc.content_version = 2
    doc.edited_at = MOEX_2026.opens[55] + timedelta(minutes=1)
    session.flush()
    build(session, settings, first_vintage, [doc])
    revised = labels(session, doc, document_revision=2, asset="IMOEX", horizon=1)[0]
    assert old.anchor == MOEX_2026.opens[51] and revised.anchor == MOEX_2026.opens[56]
    assert old.return_id != revised.return_id
    second_vintage = vintage(session, price_points())
    build(session, settings, second_vintage, [doc])
    new_policy = LabelPolicy("reaction-label/test-2")
    build(session, settings, first_vintage, [doc], policy=new_policy)
    new_calendar = replace(MOEX_2026, version="moex-main/test-2")
    build(session, settings, first_vintage, [doc], calendars={**CALENDARS, "MOEX": new_calendar})
    windows = list(
        session.scalars(
            select(ReactionReturn).where(
                ReactionReturn.asset == "IMOEX", ReactionReturn.horizon == 1
            )
        )
    )
    assert len(windows) == 5
    assert (
        len(
            {
                (r.asset, r.anchor, r.horizon, r.policy_version, r.calendar_version, r.vintage_id)
                for r in windows
            }
        )
        == 5
    )
    contract = session.get(ReactionContract, (old.policy_version, old.calendar_version))
    assert contract.manifest["calendar"]["sources"]
    assert old.inputs["availability"]["content_version"] == 1
    assert revised.inputs["availability"]["content_version"] == 2
    assert windows[0].inputs["data"]["vintage_id"] == str(first_vintage.id)
    with pytest.raises(ValueError, match="different immutable contents"):
        build(
            session,
            settings,
            first_vintage,
            [doc],
            calendars={**CALENDARS, "MOEX": replace(MOEX_2026, sources=("changed-source",))},
        )


@pytest.mark.db
def test_explicit_evaluation_as_known_at_and_out_of_order_replay(scenario):
    from dataclasses import replace
    from datetime import UTC, datetime

    from mi.labels.calendars import MOEX_2026

    session, settings = scenario
    doc = document(session)
    points = price_points()
    anchor_at = next(x for x in MOEX_2026.opens if x.date().isoformat() == "2026-03-10")
    original = next(p for p in points if p.as_of == anchor_at)
    points += [
        replace(original, value=original.value * 2, known_at=datetime(2026, 4, 1, tzinfo=UTC))
    ]
    v = vintage(session, points, cutoff=datetime(2026, 4, 2, tzinfo=UTC))
    build(session, settings, v, [doc], at=datetime(2026, 4, 3, tzinfo=UTC))
    late = result(session, doc, asset="IMOEX", horizon=1)[0]["evaluation"]
    build(session, settings, v, [doc], at=datetime(2026, 3, 12, tzinfo=UTC))
    early = result(session, doc, asset="IMOEX", horizon=1, at=datetime(2026, 3, 12, tzinfo=UTC))[0][
        "evaluation"
    ]
    assert late.raw == pytest.approx((early.raw + 1) / 2 - 1)
    assert early.final is False and late.final is True
    assert result(session, doc, asset="IMOEX", horizon=1)[0]["evaluation"].raw == late.raw
    # Before the feed was retrieved, mature endpoint data is explicitly unknown.
    unknown_vintage = vintage(
        session,
        price_points(known_at=datetime(2026, 4, 1, tzinfo=UTC)),
        cutoff=datetime(2026, 4, 2, tzinfo=UTC),
    )
    build(session, settings, unknown_vintage, [doc], at=datetime(2026, 3, 12, tzinfo=UTC))
    unknown = result(session, doc, asset="IMOEX", horizon=1, vintage_id=unknown_vintage.id)[0][
        "evaluation"
    ]
    assert unknown.matured is True and unknown.raw_reason == "not_known_at_vintage"


@pytest.mark.db
@pytest.mark.parametrize(
    "history,reason",
    [
        ("gap", "volatility_history_missing"),
        ("short", "insufficient_volatility_history"),
        ("constant", "volatility_zero_or_undefined"),
    ],
)
def test_scaling_missingness_never_discards_measured_raw(scenario, history, reason):
    from dataclasses import replace

    from mi.labels.calendars import MOEX_2026

    session, settings = scenario
    pos = 5 if history == "short" else 70
    doc = document(session, at=MOEX_2026.opens[pos])
    points = price_points(missing=(50,) if history == "gap" else ())
    if history == "constant":
        points = [
            replace(p, value=100) if p.as_of < MOEX_2026.opens[pos + 1] else p for p in points
        ]
    build(session, settings, vintage(session, points), [doc])
    measured = result(session, doc, asset="IMOEX", horizon=1)[0]["evaluation"]
    assert measured.raw is not None and measured.raw_reason is None
    assert measured.scaled is None and measured.scaled_reason == reason
    assert measured.excess is None and measured.excess_reason == "not_applicable"


@pytest.mark.db
def test_suspensions_and_unknown_endpoint_coverage_are_preserved(scenario):
    from dataclasses import replace
    from datetime import timedelta

    from mi.labels.build import CALENDARS
    from mi.labels.calendars import MOEX_2026, Suspension

    session, settings = scenario
    doc = document(session, at=MOEX_2026.opens[70])
    calendar = replace(
        MOEX_2026,
        version="moex-main/suspensions-test",
        suspensions=(
            Suspension(
                "IMOEX", MOEX_2026.opens[72], MOEX_2026.opens[72] + timedelta(hours=1), "halt"
            ),
        ),
    )
    v = vintage(session, price_points())
    build(session, settings, v, [doc], calendars={**CALENDARS, "MOEX": calendar})
    row = result(session, doc, asset="IMOEX", horizon=1)[0]
    assert row["label"].anchor == MOEX_2026.opens[71]
    assert row["matured"] is True and row["raw_reason"] == "suspended"
    near_end = document(session, at=MOEX_2026.opens[-3])
    build(session, settings, v, [near_end], calendars={**CALENDARS, "MOEX": calendar})
    row = result(session, near_end, asset="IMOEX", horizon=60)[0]
    assert row["label"].return_id is not None
    assert row["matured"] is None and row["raw_reason"] == "calendar_out_of_range"


@pytest.mark.db
def test_global_persisted_inputs_and_same_instant_spx_benchmark(scenario):
    from mi.db.models import SeriesBinding, Target
    from mi.labels.calendars import US_2025_2026

    session, settings = scenario
    target_id = "EQ.US.Q3CFIXTURE"
    session.add(
        Target(
            id=target_id,
            name="Q3CFIXTURE",
            kind="stock",
            region="US",
            meta={"aliases": ["Q3CFIXTURE"]},
        )
    )
    session.flush()
    session.add(
        SeriesBinding(
            target_id=target_id, vendor="fixture", symbol="Q3CFIXTURE", calc="adjusted_open"
        )
    )
    session.flush()
    doc = document(session, lang="en", text="Q3CFIXTURE", at=US_2025_2026.opens[300])
    points = (
        price_points("SPX", market="US")
        + price_points("Q3CFIXTURE", market="US", kind="equity")
        + price_points("UST10y", market="US", kind="yield")
    )
    build(session, settings, vintage(session, points), [doc])
    row = result(session, doc, asset=target_id, horizon=1)[0]
    assert row["label"].anchor == US_2025_2026.opens[301]
    assert row["evaluation"].raw is not None and row["evaluation"].excess == pytest.approx(0)
    assert result(session, doc, asset="UST10y", horizon=1)[0]["evaluation"].unit == "bp"


@pytest.mark.db
def test_current_revision_consensus_adds_entities_without_gating_context(scenario):
    from datetime import UTC, datetime

    from mi.db.models import Annotation, AnnotationEntity, ExtractionRun

    session, settings = scenario
    doc = document(session)
    v = vintage(session)
    build(session, settings, v, [doc])

    def cell(seat, target_ids, *, revision=1, when=None, template="a", ok=True):
        when = when or datetime(2026, 3, 12, tzinfo=UTC)
        run = ExtractionRun(
            task="annotation",
            provider="fixture",
            mode="cli",
            model="fixture",
            prompt_sha="a" * 64,
            schema_version="1",
            document_id=doc.id,
            raw_json={},
            provenance={"seat": seat},
        )
        session.add(run)
        session.flush()
        ann = Annotation(
            extraction_run_id=run.id,
            document_id=doc.id,
            content_version=revision,
            input_signature="b" * 64,
            seat_revision=f"{seat}:{template}",
            template_sha=template * 64,
            schema_version="1",
            effort="high",
            requested_model="fixture",
            resolved_model="fixture",
            cli_version="1",
            ok=ok,
            status="ok" if ok else "failed",
            error=None if ok else "offline failure",
            event_type="other",
            is_new_information=True,
            surprise=0,
            summary_en="Fixture",
            created_at=when,
            data={},
        )
        session.add(ann)
        session.flush()
        for index, target_id in enumerate(target_ids if ok else ()):
            session.add(
                AnnotationEntity(
                    annotation_id=ann.id,
                    document_id=doc.id,
                    extraction_run_id=run.id,
                    ordinal=index,
                    kind="ticker",
                    target_id=target_id,
                    direction=1,
                    magnitude=1,
                    sentiment=1,
                    expected_horizon="days",
                    confidence=1,
                    evidence_quote="news",
                    char_start=10,
                    char_end=14,
                    text_sha256="c" * 64,
                )
            )
        session.flush()

    cell("one", ["EQ.MOEX.SBER", "EQ.MOEX.GMKN"])
    cell("two", ["EQ.MOEX.SBER"])
    cell("one", ["EQ.MOEX.GMKN"], when=datetime(2026, 3, 11, tzinfo=UTC), template="c")
    cell("failed", [], ok=False)
    cell("failed-two", [], ok=False)
    cell("failed-three", [], ok=False)
    cell("stale", ["EQ.MOEX.SBERP"], revision=2)
    cell("future", ["EQ.MOEX.SBERP"], when=datetime(2027, 1, 1, tzinfo=UTC))
    report = build(session, settings, v, [doc])
    assets = {row.asset for row in labels(session, doc)}
    assert "EQ.MOEX.SBER" in assets
    assert not (assets & {"EQ.MOEX.SBERP", "EQ.MOEX.GMKN"})
    assert report.labels_added == 6
    selected = labels(session, doc, asset="EQ.MOEX.SBER", horizon=1)[0]
    assert selected.inputs["selection"]["selection"] == "annotation_consensus"
    assert len(selected.inputs["selection"]["annotation_ids"]) == 2


@pytest.mark.db
def test_guard_blocks_builder_before_any_sql_or_filesystem_write(scenario, tmp_path):
    from datetime import UTC, datetime
    from uuid import uuid4

    from mi.core.guard import DataRootError
    from mi.core.settings import Settings
    from mi.labels.build import build_labels

    class NoSQL:
        def execute(self, *args, **kwargs):
            pytest.fail("SQL attempted before data-root guard")

    unsafe = Settings(data_root=tmp_path / "unmounted", allow_any_data_root=False)
    with pytest.raises(DataRootError):
        build_labels(
            NoSQL(),
            vintage_id=uuid4(),
            evaluated_at=datetime(2026, 12, 30, tzinfo=UTC),
            settings=unsafe,
        )
    assert not unsafe.data_root.exists()


@pytest.mark.db
def test_maturation_updates_old_revisions_and_future_ingestion_is_excluded(scenario):
    from datetime import UTC, datetime

    session, settings = scenario
    doc = document(session)
    future = document(session, ingested_at=datetime(2026, 4, 1, tzinfo=UTC))
    v = vintage(session, price_points())
    build(session, settings, v, [doc, future], at=datetime(2026, 3, 10, 8, tzinfo=UTC))
    assert not labels(session, future)
    old_return = labels(session, doc, asset="IMOEX", horizon=1)[0].return_id
    doc.content_version = 2
    doc.edited_at = datetime(2026, 3, 12, 12, tzinfo=UTC)
    session.flush()
    build(session, settings, v, [doc], at=datetime(2026, 4, 2, tzinfo=UTC))
    old = result(session, doc, asset="IMOEX", horizon=1, document_revision=1)[0]
    assert old["label"].return_id == old_return and old["matured"] is True


@pytest.mark.db
@pytest.mark.parametrize(
    "unit,factor", [("percentage_points", 100), ("fractional_rate", 10000), ("basis_points", 1)]
)
def test_persisted_negative_and_zero_yield_units(scenario, unit, factor):
    from dataclasses import replace

    from mi.labels.calendars import MOEX_2026

    session, settings = scenario
    doc = document(session, at=MOEX_2026.opens[70])
    points = [
        replace(p, value=0 if p.as_of == MOEX_2026.opens[71] else -0.2, unit=unit)
        for p in price_points("OFZ10y", kind="yield")
    ]
    build(session, settings, vintage(session, points), [doc])
    measured = result(session, doc, asset="OFZ10y", horizon=1)[0]["evaluation"]
    assert measured.raw == pytest.approx(-0.2 * factor)
    assert measured.unit == "bp"
    assert measured.scaled_reason == "volatility_zero_or_undefined"


@pytest.mark.db
@pytest.mark.parametrize(
    "case,reason",
    [
        ("no_interval", "reference_fixing_missing"),
        ("no_publication", "reference_availability_unknown"),
        ("late_publication", "reference_not_available"),
        ("not_known", "not_known_at_vintage"),
        ("expired", "reference_fixing_missing"),
    ],
)
def test_persisted_reference_fx_independent_missing_reasons(scenario, case, reason):
    from datetime import UTC, datetime, timedelta

    from mi.labels.calendars import MOEX_2026
    from mi.marketdata.q3b import PricePoint

    session, settings = scenario
    doc = document(session, at=MOEX_2026.opens[70])
    at = MOEX_2026.opens[71]
    published_at = (
        None
        if case == "no_publication"
        else at + timedelta(minutes=1)
        if case == "late_publication"
        else at - timedelta(minutes=1)
    )
    points = (
        []
        if case == "no_interval"
        else [
            PricePoint(
                "USD/RUB",
                "close",
                at - timedelta(hours=1),
                80,
                datetime(2026, 12, 30, tzinfo=UTC)
                if case == "not_known"
                else datetime(2026, 3, 11, tzinfo=UTC),
                published_at=published_at,
                valid_until=at if case == "expired" else at + timedelta(days=20),
                basis="reference_fixing",
                session="reference_fx",
            )
        ]
    )
    v = vintage(session, points)
    build(session, settings, v, [doc], at=datetime(2026, 11, 1, tzinfo=UTC))
    measured = result(session, doc, asset="USD/RUB", horizon=1)[0]["evaluation"]
    assert measured.matured is True and measured.raw is measured.excess is measured.scaled is None
    assert measured.raw_reason == measured.excess_reason == measured.scaled_reason == reason


@pytest.mark.db
def test_reference_sampling_retains_earlier_published_revision(scenario):
    from datetime import UTC, datetime, timedelta

    from mi.labels.calendars import MOEX_2026
    from mi.marketdata.q3b import PricePoint

    session, settings = scenario
    doc = document(session, at=MOEX_2026.opens[70])
    at, end = MOEX_2026.opens[71:73]
    known = datetime(2026, 11, 1, tzinfo=UTC)
    points = [
        PricePoint(
            "USD/RUB",
            "close",
            at - timedelta(hours=1),
            80,
            known,
            published_at=at - timedelta(minutes=1),
            valid_until=end + timedelta(hours=1),
            basis="reference_fixing",
            session="reference_fx",
        ),
        PricePoint(
            "USD/RUB",
            "close",
            at - timedelta(hours=1),
            88,
            known + timedelta(days=1),
            published_at=at + timedelta(minutes=1),
            valid_until=end + timedelta(hours=1),
            basis="reference_fixing",
            session="reference_fx",
        ),
    ]
    build(session, settings, vintage(session, points), [doc])
    measured = result(session, doc, asset="USD/RUB", horizon=1)[0]["evaluation"]
    assert measured.raw == pytest.approx(0.1)
    assert measured.scaled_reason == "volatility_history_missing"


@pytest.mark.db
def test_unadjusted_equity_and_adjusted_close_are_not_combined(scenario):
    from dataclasses import replace

    session, settings = scenario
    doc = document(session, text="SBER")
    points = [
        replace(p, field="close", basis="daily_aggregate", session="daily_aggregate")
        for p in price_points("SBER")
    ]
    build(session, settings, vintage(session, points), [doc])
    measured = result(session, doc, asset="EQ.MOEX.SBER", horizon=1)[0]["evaluation"]
    assert measured.matured is True
    assert measured.raw is None and measured.raw_reason == "corporate_action_basis_unavailable"


@pytest.mark.db
def test_dated_binding_does_not_use_prices_after_security_window(scenario):
    from datetime import date

    from mi.db.models import SeriesBinding, Target
    from mi.labels.calendars import MOEX_2026

    session, settings = scenario
    target_id = "EQ.MOEX.Q3C_WINDOW"
    session.add(Target(id=target_id, name="Q3C_WINDOW", kind="stock", region="RU", meta={}))
    session.flush()
    session.add(
        SeriesBinding(
            target_id=target_id,
            vendor="moex",
            symbol="Q3C_WINDOW",
            calc="close",
            valid_from=date(2026, 1, 1),
            valid_to=MOEX_2026.opens[72].date(),
        )
    )
    session.flush()
    doc = document(session, text="Q3C_WINDOW", at=MOEX_2026.opens[70])
    v = vintage(session, price_points("Q3C_WINDOW", kind="equity") + price_points())
    build(session, settings, v, [doc])
    measured = result(session, doc, asset=target_id, horizon=3)[0]["evaluation"]
    assert measured.raw is None and measured.raw_reason == "end_missing"


@pytest.mark.db
def test_append_only_evaluations_and_full_return_key_join_constraints(scenario):
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    session, settings = scenario
    doc = document(session)
    v = vintage(session)
    build(session, settings, v, [doc])
    for table in (
        "reaction_contracts",
        "reaction_returns",
        "reaction_labels",
        "reaction_evaluations",
    ):
        for query in (
            f"UPDATE {table} SET "
            + (
                "manifest = '{}'::jsonb"
                if table == "reaction_contracts"
                else "inputs = '{}'::jsonb"
                if table in {"reaction_returns", "reaction_labels"}
                else "raw = 1"
            ),
            f"DELETE FROM {table}",
            f"TRUNCATE {table} CASCADE",
        ):
            with pytest.raises(DBAPIError, match="append-only"), session.begin_nested():
                session.execute(text(query))
    row = labels(session, doc, asset="IMOEX", horizon=1)[0]
    columns = {col.name: getattr(row, col.name) for col in row.__table__.columns}
    columns["document_revision"] = 9
    columns["horizon"] = 3
    with pytest.raises(DBAPIError, match="foreign key"), session.begin_nested():
        session.execute(row.__table__.insert().values(**columns))
    measurement = result(session, doc, asset="IMOEX", horizon=1)[0]["evaluation"]
    invalid = {col.name: getattr(measurement, col.name) for col in measurement.__table__.columns}
    from datetime import timedelta

    invalid.update(evaluated_at=measurement.evaluated_at + timedelta(seconds=1), raw=1)
    with pytest.raises(DBAPIError, match="check constraint"), session.begin_nested():
        session.execute(measurement.__table__.insert().values(**invalid))


@pytest.mark.db
def test_cli_materializes_and_reruns_against_postgres(engine, tmp_path, monkeypatch):
    import json

    from sqlalchemy.orm import Session
    from typer.testing import CliRunner

    from mi.cli import app
    from mi.core.settings import Settings
    from mi.labels.calendars import MOEX_2026

    settings = Settings(
        data_root=tmp_path / "data", allow_any_data_root=True, pg_dsn=str(engine.url)
    )
    monkeypatch.setattr("mi.core.settings.get_settings", lambda: settings)
    with Session(engine) as session, session.begin():
        doc = document(session, at=MOEX_2026.opens[70])
        v = vintage(session)
        doc_id = doc.id
    args = [
        "labels",
        "build",
        "--vintage",
        str(v.id),
        "--evaluated-at",
        "2026-12-30T00:00:00Z",
        "--document",
        str(doc_id),
    ]
    runner = CliRunner()
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    assert json.loads(first.output)["labels_added"] == 18
    second = runner.invoke(app, args)
    assert second.exit_code == 0, second.output
    assert json.loads(second.output)["evaluations_added"] == 0


@pytest.mark.db
def test_stored_availability_and_missing_publication_use_q1a_floors(scenario):
    from mi.labels.calendars import MOEX_2026

    session, settings = scenario
    doc = document(session, at=MOEX_2026.opens[50], available_at=MOEX_2026.opens[52])
    missing_pub = document(
        session, at=MOEX_2026.opens[50], published_at=None, published_at_confidence="unknown"
    )
    v = vintage(session)
    build(session, settings, v, [doc, missing_pub], prospective=False)
    assert labels(session, doc, asset="IMOEX", horizon=1)[0].anchor == MOEX_2026.opens[53]
    assert labels(session, missing_pub, asset="IMOEX", horizon=1)[0].anchor == MOEX_2026.opens[51]


@pytest.mark.db
def test_context_symbol_case_and_spx_never_uses_spy_proxy(scenario):
    from dataclasses import replace

    session, settings = scenario
    doc = document(session, lang="en")
    points = [replace(p, symbol="SPY") for p in price_points("SPX", market="US")]
    points += price_points("BRENT", market="US")
    build(session, settings, vintage(session, points), [doc])
    assert result(session, doc, asset="SPX", horizon=1)[0]["evaluation"].raw is None
    assert result(session, doc, asset="Brent", horizon=1)[0]["evaluation"].raw is not None


@pytest.mark.db
def test_ambiguous_price_sources_and_incomplete_vintages_fail_explicitly(scenario):
    from mi.db.models import Price
    from mi.labels.calendars import MOEX_2026
    from mi.labels.inputs import VintageInputs

    session, settings = scenario
    doc = document(session)
    v = vintage(session, price_points())
    from sqlalchemy import select

    row = session.scalar(select(Price).where(Price.vintage_id == v.id).limit(1))
    values = {col.name: getattr(row, col.name) for col in row.__table__.columns}
    values["vendor"] = "second-vendor"
    session.add(Price(**values))
    session.flush()
    with pytest.raises(ValueError, match="immutable source manifest"):
        build(session, settings, v, [doc])
    # A declared multi-vendor snapshot is valid, but source choice must be unambiguous.

    from mi.labels.assets import CONTEXT
    from mi.marketdata.q3b import new_vintage, persist_prices

    # Use a separate complete vintage and explicit vendor override for the source loader.
    other = new_vintage("fixture", v.cutoff, {"source": "two-streams"})
    persist_prices(session, price_points(), other)
    # Verify stream ambiguity using the read-only catalogue; immutable DB inputs stay intact.
    catalogue = VintageInputs(session, other.id)
    first_key = next(iter(catalogue.streams))
    catalogue.streams[("other", first_key[1], first_key[2])] = catalogue.streams[first_key]
    with pytest.raises(ValueError, match="ambiguous price streams"):
        catalogue.describe(CONTEXT["IMOEX"], MOEX_2026.opens[50].date())


@pytest.mark.db
def test_binding_provenance_order_cannot_change_return_identity(scenario):
    from mi.db.models import SeriesBinding, Target
    from mi.labels.assets import target_plan
    from mi.labels.calendars import MOEX_2026
    from mi.labels.inputs import VintageInputs

    session, _ = scenario
    session.add(
        SeriesBinding(
            target_id="EQ.MOEX.SBER", vendor="fixture", symbol="SBER", calc="adjusted_open"
        )
    )
    session.flush()
    v = vintage(session, price_points("SBER", kind="equity"))
    catalogue = VintageInputs(session, v.id)
    plan = target_plan(session.get(Target, "EQ.MOEX.SBER"))
    first = catalogue.describe(plan, MOEX_2026.opens[50].date())
    assert len(first["bindings"]) >= 2
    catalogue.bindings.reverse()
    second = catalogue.describe(plan, MOEX_2026.opens[50].date())
    assert first == second


@pytest.mark.db
def test_linked_cny_rub_uses_registry_reference_fixing_contract(scenario):
    from datetime import UTC, datetime, timedelta

    from mi.labels.calendars import MOEX_2026
    from mi.marketdata.q3b import PricePoint

    session, settings = scenario
    doc = document(session, text="CNY/RUB", at=MOEX_2026.opens[70])
    start, end = MOEX_2026.opens[71:73]
    points = [
        PricePoint(
            "CNY/RUB",
            "close",
            at - timedelta(hours=1),
            value,
            datetime(2026, 11, 1, tzinfo=UTC),
            published_at=at - timedelta(minutes=1),
            valid_until=at + timedelta(hours=1),
            basis="reference_fixing",
            session="reference_fx",
        )
        for at, value in ((start, 10), (end, 11))
    ]
    build(session, settings, vintage(session, points), [doc])
    measured = result(session, doc, asset="FX.CNYRUB", horizon=1)[0]["evaluation"]
    assert measured.raw == pytest.approx(0.1)
    assert measured.unit == "fraction"
    assert measured.scaled_reason == "volatility_history_missing"


@pytest.mark.db
def test_ofz_context_uses_existing_dated_registry_symbol(scenario):
    from mi.labels.calendars import MOEX_2026

    session, settings = scenario
    doc = document(session, at=MOEX_2026.opens[70])
    build(session, settings, vintage(session, price_points("RUOFZ10Y", kind="yield")), [doc])
    measured = result(session, doc, asset="OFZ10y", horizon=1)[0]["evaluation"]
    assert measured.raw is not None and measured.unit == "bp"


@pytest.mark.db
@pytest.mark.parametrize(
    "lang,prose",
    [
        ("en", "Fed officials don't expect inflation data to head lower"),
        ("en", "Real life borrowing costs rose after banks lent less."),
        ("en", "Officials don’t expect data to head lower; it isn't a surprise."),
        ("en", "DON'T expect changes. Officials DON’T expect changes either."),
        ("ru", "Рост экспорта газа поддержал флот в Приморье. Свет и займ стали дороже."),
        ("ru", "Центры обработки данных обсуждают рост цен и поставки газа, т. е. спрос."),
    ],
)
def test_ordinary_prose_never_materializes_equity_joins(scenario, lang, prose):
    session, settings = scenario
    # Exercise both title and clean_text, including apostrophe token boundaries.
    doc = document(session, lang=lang, text=prose, title=prose)
    build(session, settings, vintage(session), [doc])
    expected = {"IMOEX", "USD/RUB", "OFZ10y"} if lang == "ru" else {"SPX", "UST10y", "DXY", "Brent"}
    assert {row.asset for row in labels(session, doc)} == expected


@pytest.mark.db
def test_explicit_tickers_ids_and_native_aliases_still_link(scenario):
    session, settings = scenario
    doc = document(
        session,
        title="'SBER', ‘SBERP’ and T.",
        text="Новости Норникелю. Газпром и Норильский никель. EQ.MOEX.LKOH; $DATA.",
    )
    build(session, settings, vintage(session), [doc])
    assert {row.asset for row in labels(session, doc)} == {
        "IMOEX",
        "USD/RUB",
        "OFZ10y",
        "EQ.MOEX.SBER",
        "EQ.MOEX.SBERP",
        "EQ.MOEX.T",
        "EQ.MOEX.GMKN",
        "EQ.MOEX.GAZP",
        "EQ.MOEX.LKOH",
        "EQ.MOEX.DATA",
    }


@pytest.mark.db
@pytest.mark.parametrize("text", ["Акции PRMB подорожали.", "Банк «Приморье» увеличил капитал."])
def test_qualified_bank_alias_and_explicit_ticker_still_link(scenario, text):
    session, settings = scenario
    doc = document(session, text=text)
    build(session, settings, vintage(session), [doc])
    assert {row.asset for row in labels(session, doc)} == {
        "IMOEX",
        "USD/RUB",
        "OFZ10y",
        "EQ.MOEX.PRMB",
    }


@pytest.mark.db
@pytest.mark.parametrize("actual_brent", [True, False])
def test_brent_excludes_bno_total_return_proxy(scenario, actual_brent):
    from dataclasses import replace
    from datetime import UTC, datetime

    from mi.db.models import ReactionReturn
    from mi.marketdata.q3b import new_vintage, persist_prices

    session, settings = scenario
    doc = document(session, lang="en")
    points = [replace(p, value=p.value * 3) for p in price_points("BNO", market="US")]
    if actual_brent:
        points += price_points("Brent", market="US")
    else:
        points = [
            replace(p, field="close", basis="daily_aggregate", session="daily") for p in points
        ]
    v = new_vintage("yahoo", datetime(2026, 12, 30, tzinfo=UTC), {"source": "offline"})
    persist_prices(session, points, v)
    build(session, settings, v, [doc])
    row = result(session, doc, asset="Brent", horizon=1)[0]
    description = session.get(ReactionReturn, row["label"].return_id).inputs["data"]
    assert description["bindings"] == []
    if actual_brent:
        assert description["stream"] == ["yahoo", "Brent", "open"]
        assert row["evaluation"].raw is not None
    else:
        assert description["stream"] is None
        assert row["raw_reason"] == "anchor_missing"


@pytest.mark.db
@pytest.mark.parametrize(
    "asset,symbol,binding_symbol,kind",
    [
        ("OFZ10y", "ruofz10y", "RUOFZ10Y", "yield"),
        ("OFZ10y", "OFZ10y", "RUOFZ10Y", "yield"),
        ("UST10y", "UST10y", "DGS10", "yield"),
        ("EQ.MOEX.SBER", "EQ.MOEX.SBER", "SBER", "equity"),
        ("EQ.MOEX.SBER", "sber", "SBER", "equity"),
    ],
)
@pytest.mark.parametrize("direction", ["direct", "inverse"])
def test_stream_aliases_retain_direction_and_dated_bindings(
    scenario, asset, symbol, binding_symbol, kind, direction
):
    from datetime import date

    from sqlalchemy import select

    from mi.db.models import SeriesBinding, Target
    from mi.labels.assets import CONTEXT, target_plan
    from mi.labels.inputs import VintageInputs

    session, _ = scenario
    plan = CONTEXT[asset] if asset in CONTEXT else target_plan(session.get(Target, asset))
    binding = session.scalar(
        select(SeriesBinding).filter_by(target_id=plan.target_id, symbol=binding_symbol)
    )
    binding.valid_from, binding.valid_to = date(2026, 1, 20), date(2026, 2, 1)
    binding.quote_direction = direction
    session.flush()
    points = price_points(symbol, market=plan.market, kind=kind)
    catalogue = VintageInputs(session, vintage(session, points).id)
    if direction == "inverse":
        with pytest.raises(ValueError, match="direct-quote"):
            catalogue.describe(plan, binding.valid_from)
    else:
        description = catalogue.describe(plan, binding.valid_from)
        assert {b["id"] for b in description["bindings"]} == {str(binding.id)}
        series = catalogue.series(description)
        assert sorted(p.at for p in series.points) == sorted(
            p.as_of for p in points if binding.valid_from <= p.as_of.date() <= binding.valid_to
        )


@pytest.mark.db
def test_casefolded_binding_stream_keeps_vendor_preference(scenario):
    from sqlalchemy import select

    from mi.db.models import SeriesBinding
    from mi.labels.assets import CONTEXT
    from mi.labels.calendars import MOEX_2026
    from mi.labels.inputs import VintageInputs

    session, _ = scenario
    binding = session.scalar(select(SeriesBinding).filter_by(symbol="RUOFZ10Y"))
    binding.vendor = "fixture"
    session.flush()
    catalogue = VintageInputs(session, vintage(session, price_points("ruofz10y", kind="yield")).id)
    key = next(iter(catalogue.streams))
    catalogue.streams[("other", key[1], key[2])] = catalogue.streams[key]
    description = catalogue.describe(CONTEXT["OFZ10y"], MOEX_2026.opens[50].date())
    assert description["stream"] == list(key)
    assert [b["id"] for b in description["bindings"]] == [str(binding.id)]


@pytest.mark.db
@pytest.mark.parametrize("timezone", ["UTC", "Europe/Moscow"])
def test_reference_binding_bounds_use_effective_moscow_dates(scenario, timezone):
    from datetime import UTC, date, datetime, timedelta

    from sqlalchemy import select, text

    from mi.db.models import SeriesBinding
    from mi.labels.assets import AssetPlan
    from mi.labels.inputs import VintageInputs
    from mi.marketdata.q3b import parse_cbr_xml

    session, _ = scenario
    binding = session.scalar(select(SeriesBinding).filter_by(target_id="FX.CNYRUB", vendor="cbr"))
    binding.valid_from, binding.valid_to = date(2026, 3, 10), date(2026, 3, 11)
    session.flush()
    points = []
    for day in range(9, 13):
        effective = datetime(2026, 3, day, 21, tzinfo=UTC) - timedelta(days=1)
        parsed, _ = parse_cbr_xml(
            f'<ValCurs Date="{day:02}.03.2026"><Valute><CharCode>CNY</CharCode>'
            f"<Nominal>1</Nominal><Value>{day}</Value></Valute></ValCurs>".encode(),
            retrieved_at=datetime(2026, 3, 20, tzinfo=UTC),
            published_at=effective - timedelta(hours=1),
            valid_until=effective + timedelta(days=1),
        )
        points += parsed
    v = vintage(session, points)
    session.execute(text(f"SET LOCAL TIME ZONE '{timezone}'"))
    session.expire_all()
    catalogue = VintageInputs(session, v.id)
    description = catalogue.describe(
        AssetPlan("FX.CNYRUB", "MOEX", "price", "FX.CNYRUB", "FX.CNYRUB"), binding.valid_from
    )
    assert sorted(f.value for f in catalogue.series(description).fixings) == [10, 11]


@pytest.mark.db
@pytest.mark.parametrize("first_timezone", ["UTC", "Europe/Moscow"])
def test_shared_window_rerun_is_independent_of_session_timezone(scenario, first_timezone):
    from sqlalchemy import text

    from mi.db.models import ReactionReturn

    session, settings = scenario
    docs = [document(session), document(session)]
    v = vintage(session, price_points())
    session.execute(text(f"SET LOCAL TIME ZONE '{first_timezone}'"))
    session.expire_all()
    first = build(session, settings, v, [docs[0]])
    assert first.returns_added == 18
    other_timezone = "Europe/Moscow" if first_timezone == "UTC" else "UTC"
    session.execute(text(f"SET LOCAL TIME ZONE '{other_timezone}'"))
    session.expire_all()
    # A new document forces comparison of inputs on the same existing return key.
    second = build(session, settings, v, docs)
    assert (second.labels_added, second.returns_added, second.evaluations_added) == (18, 0, 0)
    row = labels(session, docs[1], asset="IMOEX", horizon=1)[0]
    assert session.get(ReactionReturn, row.return_id).inputs["data"]["cutoff"] == (
        "2026-12-30T00:00:00+00:00"
    )
