"""Registry sync, conservative name matching, unresolved clusters and FIGI lookup."""

from __future__ import annotations

import json
from datetime import date

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.db.models import (
    Affiliation,
    AnnotationEntityKind,
    ExpectedHorizon,
    OpenFigiCache,
    Person,
    SeriesBinding,
    Target,
    UnmappedEntity,
)
from mi.registry.entities import record_unmapped, review_clusters
from mi.registry.loader import load_registry
from mi.registry.matching import match_entity, resolve_target, resolve_target_name
from mi.registry.openfigi import (
    FigiResult,
    OpenFigiClient,
    OpenFigiProviderError,
    ensure_stock_target,
)


@pytest.mark.db
def test_yaml_loader_is_idempotent_and_preserves_dated_affiliations(engine) -> None:
    first = load_registry(engine)
    second = load_registry(engine)
    assert first == second
    assert first["people"] >= 30 and first["institutions"] >= 30 and first["targets"] >= 150
    with Session(engine) as session:
        jim = session.scalar(select(Person).where(Person.slug == "jim-reid"))
        assert jim is not None
        assert (
            session.scalar(
                select(func.count()).select_from(Affiliation).where(Affiliation.person_id == jim.id)
            )
            == 1
        )
        jeff = session.scalar(select(Person).where(Person.slug == "jeff-currie"))
        assert (
            session.scalar(
                select(func.count())
                .select_from(Affiliation)
                .where(Affiliation.person_id == jeff.id)
            )
            == 2
        )
        assert session.get(Target, "FX.USDRUB").sign_convention
        assert session.scalar(select(func.count()).select_from(SeriesBinding)) >= 50


@pytest.mark.db
def test_people_and_institution_names_match_fuzzily_but_targets_do_not_guess(engine) -> None:
    load_registry(engine)
    with Session(engine) as session:
        person = match_entity(session, "Jim  Reid", "person")
        institution = match_entity(session, "Deutsche Bank Group International", "institution")
        assert person is not None and person.slug == "jim-reid"
        assert institution is None
        institution = match_entity(session, "Deutsche Bank", "institution")
        assert institution is not None and institution.slug == "deutsche-bank"
        assert resolve_target(session, "US.CPI.YOY") is not None
        assert resolve_target(session, "US CPI") is None


@pytest.mark.db
def test_legacy_target_writer_can_omit_registry_metadata(engine) -> None:
    with Session(engine) as session, session.begin():
        target = Target(id="TEST.MISSING_METADATA", kind="macro", name="Legacy target")
        session.add(target)
        session.flush()
        assert target.unit is target.sign_convention is target.reference_period is None


@pytest.mark.db
def test_unmapped_entities_cluster_and_only_five_plus_sightings_surface(engine) -> None:
    with Session(engine) as session, session.begin():
        for _ in range(4):
            record_unmapped(session, "person", "New Voice")
        for _ in range(5):
            record_unmapped(session, "institution", "Unknown Macro House")
        assert [row.normalized_name for row in review_clusters(session)] == ["unknown macro house"]
        row = session.scalar(
            select(UnmappedEntity).where(UnmappedEntity.normalized_name == "new voice")
        )
        assert row is not None and row.sightings == 4


@pytest.mark.db
def test_russian_target_resolver_handles_inflections_transliteration_confusables_and_level(
    engine,
) -> None:
    load_registry(engine)
    with Session(engine) as session, session.begin():
        session.add_all(
            [
                Target(
                    id="TEST.AMBIGUOUS.A",
                    kind="stock",
                    name="Ambiguous security A",
                    meta={"aliases": ["Ambiguous RU name"], "issuer_vs_security": "security"},
                ),
                Target(
                    id="TEST.AMBIGUOUS.B",
                    kind="stock",
                    name="Ambiguous security B",
                    meta={"aliases": ["Ambiguous RU name"], "issuer_vs_security": "security"},
                ),
            ]
        )
        session.flush()
        assert resolve_target_name(session, "Сбера").id == "EQ.MOEX.SBER.ISSUER"
        assert resolve_target_name(session, "Норникелю").id == "EQ.MOEX.GMKN"
        assert resolve_target_name(session, "СBER") is None
        assert resolve_target_name(session, "СBER", kind="issuer").id == "EQ.MOEX.SBER.ISSUER"
        assert resolve_target_name(session, "YNDX", as_of=date(2023, 5, 1)).id == "EQ.MOEX.YDEX"
        assert resolve_target_name(session, "YNDX", as_of=date(2025, 1, 1)) is None
        assert resolve_target_name(session, "YNDХ", kind="security", as_of=date(2025, 1, 1)) is None
        assert resolve_target_name(session, "YNDX") is None
        assert resolve_target_name(session, "TCSG", as_of=date(2024, 10, 1)).id == "EQ.MOEX.T"
        assert resolve_target_name(session, "SOLID", as_of=date(2025, 1, 1)) is None
        assert (
            resolve_target_name(session, "Sberbank ordinary", kind="security").id == "EQ.MOEX.SBER"
        )
        assert resolve_target_name(session, "Сбер", kind="security") is None
        assert resolve_target_name(session, "Сбер", kind="issuer").id == "EQ.MOEX.SBER.ISSUER"
        assert resolve_target_name(session, "неизвестный эмитент") is None
        assert resolve_target_name(session, "Ambiguous RU name") is None


@pytest.mark.db
def test_dated_moex_rename_resolution_is_point_in_time_and_unmapped_kinds_are_general(
    engine,
) -> None:
    from mi.annotation.store import _resolve_target_candidate, resolve_annotation_entity_target
    from mi.extraction.contracts import AnnotationEntityPayload

    load_registry(engine)
    with Session(engine) as session, session.begin():
        assert _resolve_target_candidate(session, "YNDX", as_of=date(2023, 5, 1)) == "EQ.MOEX.YDEX"
        assert _resolve_target_candidate(session, "YDEX", as_of=date(2023, 5, 1)) is None
        assert _resolve_target_candidate(session, "YNDX", as_of=date(2025, 1, 1)) is None
        assert _resolve_target_candidate(session, "YNDХ", as_of=date(2025, 1, 1)) is None
        assert resolve_annotation_entity_target(
            session,
            AnnotationEntityPayload(
                kind=AnnotationEntityKind.TICKER,
                unresolved_text="YNDХ",
                direction=0,
                magnitude=0.0,
                sentiment=0.0,
                expected_horizon=ExpectedHorizon.DAYS,
                confidence=0.5,
                evidence_quote="YNDХ",
            ),
            as_of=date(2025, 1, 1),
        ) == (None, "YNDХ")
        assert resolve_target_name(session, "DSKY", as_of=date(2023, 5, 1)).id == "EQ.MOEX.DSKY"
        record_unmapped(session, "ticker", "AMBIGUOUS-RU-NAME")
        assert [
            row.display_name
            for row in review_clusters(session, minimum_sightings=1)
            if row.entity_kind == "ticker"
        ] == ["AMBIGUOUS-RU-NAME"]


@pytest.mark.db
@pytest.mark.parametrize(
    ("kind", "value", "request_body"),
    [
        ("isin", "US0378331005", [{"idType": "ID_ISIN", "idValue": "US0378331005"}]),
        ("ticker", "AAPL", [{"idType": "TICKER", "idValue": "AAPL"}]),
        ("name", "Apple Inc", {"query": "Apple Inc"}),
    ],
)
def test_openfigi_supports_isin_ticker_and_name_lookups_and_caches_matches(
    engine, kind, value, request_body
) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        stock = {
            "figi": "BBG000B9XRY4",
            "ticker": "AAPL",
            "name": "Apple Inc",
            "exchCode": "US",
            "marketSector": "Equity",
            "securityType": "Common Stock",
        }
        return httpx.Response(
            200,
            json={"data": [stock]} if request.url.path.endswith("/search") else [{"data": [stock]}],
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with Session(engine) as session, session.begin():
        cached = session.get(OpenFigiCache, f"{kind}:{value.strip().casefold()}")
        if cached:
            session.delete(cached)
            session.flush()
        figi = OpenFigiClient(session, client=client)
        result = figi.lookup(kind, value)
        assert result == FigiResult(
            "BBG000B9XRY4", "AAPL", "Apple Inc", "US", "Equity", "Common Stock"
        )
        assert json.loads(calls[0].content) == request_body
        assert calls[0].url.path.endswith("/search") is (kind == "name")
        assert figi.lookup(kind, value) == result
        assert len(calls) == 1
    client.close()


@pytest.mark.db
@pytest.mark.parametrize("kind", ["isin", "ticker", "name"])
@pytest.mark.parametrize("identity", ["both", "composite-only", "share-class-only"])
@pytest.mark.parametrize("include_composite", [True, False])
def test_openfigi_resolves_multiple_venues_to_one_stock(
    engine, kind, identity, include_composite
) -> None:
    stock = {
        "ticker": "AAPL",
        "name": "APPLE INC",
        "marketSector": "Equity",
        "securityType": "Common Stock",
    }
    if identity != "share-class-only":
        stock["compositeFIGI"] = "BBG000B9XRY4"
    if identity != "composite-only":
        stock["shareClassFIGI"] = "BBG001S5N8V8"
    rows = [
        dict(stock, figi="BBG000B9XZ83", exchCode="UR"),
        dict(stock, figi="BBG000B9XZ56", exchCode="UW"),
    ]
    if include_composite:
        rows.insert(1, dict(stock, figi="BBG000B9XRY4", exchCode="US"))
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        payload = {"data": rows}
        return httpx.Response(200, json=payload if kind == "name" else [payload])

    value = {"isin": "US0378331005", "ticker": "AAPL", "name": "Apple Inc"}[kind]
    query_key = f"{kind}:{value.casefold()}"
    expected_figi = (
        "BBG000B9XZ56"
        if identity == "share-class-only" and not include_composite
        else "BBG000B9XRY4"
    )
    expected_exchange = (
        "US" if include_composite else "UW" if identity == "share-class-only" else None
    )
    expected = FigiResult(
        expected_figi, "AAPL", "APPLE INC", expected_exchange, "Equity", "Common Stock"
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client, Session(engine) as session:
        cached = session.get(OpenFigiCache, query_key)
        if cached is not None:
            session.delete(cached)
            session.flush()
        lookup = OpenFigiClient(session, client=client)
        first = lookup.lookup(kind, value)
        assert first == expected
        assert lookup.lookup(kind, value) == expected
        assert len(calls) == 1
        cached = session.get(OpenFigiCache, query_key)
        assert cached is not None and cached.figi == expected_figi
        target = ensure_stock_target(session, first)
        assert target.id == f"STOCK:{expected_figi}"

        session.delete(cached)
        session.flush()
        rows.reverse()
        second = lookup.lookup(kind, value)
        assert second == expected
        assert ensure_stock_target(session, second) is target
        assert len(calls) == 2


@pytest.mark.db
@pytest.mark.parametrize("kind", ["isin", "ticker", "name"])
@pytest.mark.parametrize("ambiguity", ["issuer", "share-class"])
def test_openfigi_rejects_distinct_stocks_even_when_each_has_multiple_venues(
    engine, kind, ambiguity
) -> None:
    rows = []
    for share_class, composite, name in [
        ("BBG001S5N8V8", "BBG000B9XRY4", "APPLE INC"),
        (
            "BBG009S39JY5",
            "BBG009S39JX6",
            "ALPHABET INC" if ambiguity == "issuer" else "APPLE INC",
        ),
    ]:
        for venue in ("UW", "UR"):
            rows.append(
                {
                    "figi": f"{composite}-{venue}",
                    "compositeFIGI": composite,
                    "shareClassFIGI": share_class,
                    "name": name,
                    "ticker": "AMBIG",
                    "exchCode": venue,
                    "marketSector": "Equity",
                    "securityType": "Common Stock",
                }
            )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = {"data": rows}
        return httpx.Response(200, json=payload if kind == "name" else [payload])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client, Session(engine) as session:
        lookup = OpenFigiClient(session, client=client)
        assert lookup.lookup(kind, "AMBIG") is None
        assert session.get(OpenFigiCache, f"{kind}:ambig") is None


@pytest.mark.db
def test_openfigi_maps_single_security_caches_result_and_creates_canonical_stock_target(
    engine,
) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json=[
                {
                    "data": [
                        {
                            "figi": "BBG000B9XRY4",
                            "ticker": "AAPL",
                            "name": "Apple Inc",
                            "exchCode": "US",
                            "marketSector": "Equity",
                            "securityType": "Common Stock",
                        }
                    ]
                }
            ],
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with Session(engine) as session, session.begin():
        cached = session.get(OpenFigiCache, "ticker:aapl")
        if cached:
            session.delete(cached)
            session.flush()
        figi = OpenFigiClient(session, client=client)
        first = figi.lookup("ticker", "AAPL")
        second = figi.lookup("ticker", "AAPL")
        assert (
            first
            == second
            == FigiResult("BBG000B9XRY4", "AAPL", "Apple Inc", "US", "Equity", "Common Stock")
        )
        assert len(calls) == 1
        assert session.get(OpenFigiCache, "ticker:aapl") is not None
        target = ensure_stock_target(session, first)
        assert target.id == "STOCK:BBG000B9XRY4"
        assert target.kind == "stock" and target.unit and target.reference_period
    client.close()


@pytest.mark.db
@pytest.mark.parametrize(
    "rows",
    [
        [
            {"figi": "BBG000B9XRY4", "marketSector": "Equity", "securityType": "Common Stock"},
            {"figi": "BBG000B9XRY5", "marketSector": "Equity", "securityType": "Common Stock"},
        ],
        [{"figi": "BBG009R4CLR3", "marketSector": "Govt", "securityType": "US GOVERNMENT"}],
        [{"figi": "BBG000B9XRY4", "marketSector": "Equity", "securityType": "Equity Option"}],
    ],
    ids=["multiple-stocks", "bond", "equity-option"],
)
def test_openfigi_does_not_cache_or_create_ambiguous_or_nonstock_results(engine, rows) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            return httpx.Response(200, json={"data": rows})
        return httpx.Response(200, json=[{"data": rows}])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with Session(engine) as session, session.begin():
        lookup = OpenFigiClient(session, client=client)
        assert lookup.lookup("ticker", "AMBIG") is None
        assert session.get(OpenFigiCache, "ticker:ambig") is None
        with pytest.raises(ValueError, match="common stock"):
            ensure_stock_target(
                session,
                FigiResult("BBG009R4CLR3", "T", "Treasury", "US", "Govt", "US GOVERNMENT"),
            )
        assert session.get(Target, "STOCK:BBG009R4CLR3") is None
    client.close()


@pytest.mark.db
def test_openfigi_name_search_uses_search_api_and_paginates_before_caching(engine) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, json.loads(request.content)))
        if len(calls) == 1:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "figi": "BBG000B9XRY4",
                            "marketSector": "Equity",
                            "securityType": "Common Stock",
                        }
                    ],
                    "next": "page-2",
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "figi": "BBG000B9XRY5",
                        "marketSector": "Equity",
                        "securityType": "Common Stock",
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with Session(engine) as session, session.begin():
        lookup = OpenFigiClient(session, client=client)
        assert lookup.lookup("name", "Acme Corporation") is None
        assert calls == [
            ("/v3/search", {"query": "Acme Corporation"}),
            ("/v3/search", {"query": "Acme Corporation", "start": "page-2"}),
        ]
        assert session.get(OpenFigiCache, "name:acme corporation") is None
    client.close()


@pytest.mark.db
def test_openfigi_provider_error_object_is_distinguished_from_no_match(engine) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": "Invalid API key"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with Session(engine) as session, session.begin():
        lookup = OpenFigiClient(session, client=client)
        with pytest.raises(OpenFigiProviderError, match="Invalid API key"):
            lookup.lookup("ticker", "ERR")
        assert session.get(OpenFigiCache, "ticker:err") is None
    client.close()


@pytest.mark.db
def test_unvalidated_legacy_cache_entry_is_refetched(engine) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        row = {
            "figi": "BBG000B9XRY4",
            "ticker": "AAPL",
            "name": "Apple Inc",
            "exchCode": "US",
            "marketSector": "Equity",
            "securityType": "Common Stock",
        }
        return httpx.Response(200, json=[{"data": [row]}])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with Session(engine) as session, session.begin():
        cached = session.get(OpenFigiCache, "ticker:aapl")
        if cached is not None:
            session.delete(cached)
            session.flush()
        session.add(
            OpenFigiCache(
                query_key="ticker:aapl",
                figi="BBG009R4CLR3",
                ticker="T",
                name="Treasury",
                exchange="US",
            )
        )
        session.flush()
        result = OpenFigiClient(session, client=client).lookup("ticker", "AAPL")
        assert result is not None and result.is_common_stock
        assert len(calls) == 1
    client.close()
