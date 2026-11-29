"""Pure-Python parts of mi.retrieval (no database)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime

import pytest

from mi.retrieval import (
    EMBEDDINGS_ENV,
    DissentSpec,
    RetrievalConfig,
    SearchFilters,
    embeddings_enabled,
)
from mi.retrieval.stance import labels_for, opposing_signs, stance_sign


def test_filters_coerce_from_mapping_and_normalise_scalars():
    f = SearchFilters.coerce(
        {"region": "EU", "asset_class": ["rates", "fx", "rates"], "source_tier": 1, "my_pick": True}
    )
    assert f.region == ("EU",)
    assert f.asset_class == ("rates", "fx")
    assert f.source_tier == (1,)
    assert f.my_pick is True
    assert SearchFilters.coerce(None) == SearchFilters()
    assert SearchFilters.coerce(f) is f


def test_filters_reject_unknown_keys_and_bad_tiers():
    with pytest.raises(ValueError, match="unknown search filters"):
        SearchFilters.coerce({"regionn": "EU"})
    with pytest.raises(ValueError):
        SearchFilters(source_tier=[0])
    with pytest.raises(ValueError):
        SearchFilters(max_tier=6)


def test_filter_predicates_cover_every_requested_dimension():
    f = SearchFilters(
        region="EU",
        asset_class="fx",
        sector="banks",
        date_from=date(2026, 1, 1),
        date_to=date(2026, 2, 1),
        source_tier=[1, 2],
        doc_type="note",
        forecaster="Jim Reid",
        my_pick=True,
        owner_id="a",
    )
    sql, params = f.predicates()
    joined = " ".join(sql)
    for needle in (
        "region_tags",
        "asset_tags",
        "sector_tags",
        "published_at",
        "s.tier",
        "doc_type",
        "forecast_sightings",
        "my_pick",
    ):
        assert needle in joined
    assert {p.key for p in params} >= {
        "f_region",
        "f_asset",
        "f_sector",
        "f_date_from",
        "f_date_to",
        "f_tiers",
        "f_doc_type",
        "f_fc",
        "f_owner",
    }
    # a date upper bound is inclusive of the whole day
    to = next(p for p in params if p.key == "f_date_to")
    assert to.value == datetime(2026, 2, 2, tzinfo=UTC)


def test_stance_vocabulary():
    assert stance_sign("Bullish") == 1
    assert stance_sign(" bearish ") == -1
    assert stance_sign("neutral") == 0
    assert stance_sign("-1") == -1
    assert stance_sign("gibberish") is None
    assert opposing_signs("bullish") == (-1,)
    assert opposing_signs(-1) == (1,)
    assert opposing_signs(0) == (-1, 1)
    assert "bearish" in labels_for((-1,)) and "bullish" not in labels_for((-1,))
    with pytest.raises(ValueError):
        opposing_signs("gibberish")
    with pytest.raises(ValueError):
        stance_sign(2)


def test_dissent_spec_validates():
    with pytest.raises(ValueError):
        DissentSpec(stance="gibberish")
    with pytest.raises(ValueError):
        DissentSpec(stance=1, min_slots=-1)


def test_config_validation():
    with pytest.raises(ValueError):
        RetrievalConfig(recency_half_life_days=0)
    with pytest.raises(ValueError):
        RetrievalConfig(tier_weight=-1)
    with pytest.raises(ValueError):
        RetrievalConfig(max_chunks_per_doc=0)
    assert RetrievalConfig().neutral_to_source().tier_weight == 0.0


@pytest.mark.parametrize("rrf_k", [-1, -60, -0.5, math.inf, math.nan])
def test_config_rejects_rrf_k_that_breaks_rank_fusion(rrf_k: float):
    # rank fusion divides by rrf_k + rank (rank >= 1) and by rrf_k + 1: -1 divided by zero
    with pytest.raises(ValueError, match="rrf_k"):
        RetrievalConfig(rrf_k=rrf_k)  # type: ignore[arg-type]


def test_config_accepts_rrf_k_zero():
    assert RetrievalConfig(rrf_k=0).rrf_k == 0


@pytest.mark.parametrize(
    ("value", "expected"), [("1", True), ("true", True), ("ON", True), ("", False), ("0", False)]
)
def test_embeddings_flag(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool):
    monkeypatch.setenv(EMBEDDINGS_ENV, value)
    assert embeddings_enabled() is expected


def test_embeddings_flag_defaults_off(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(EMBEDDINGS_ENV, raising=False)
    assert embeddings_enabled() is False
