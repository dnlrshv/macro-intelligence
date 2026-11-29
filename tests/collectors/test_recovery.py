"""Inclusive health scope and in-place source recovery; fixtures and scratch DB only."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.collectors import recovery
from mi.db.models import Event, Source

from .conftest import add_source


def decision(status="disabled"):
    return {
        "name": "Research",
        "probe_url": "https://research.example/catalog",
        "classification": "bot_wall" if status == "disabled" else "feed_or_sitemap_available",
        "status": status,
        "reason": "verified fixture decision",
        "checked_at": "2026-11-15",
        "recheck_on": "2026-12-15",
        "url": "https://research.example/feed.xml",
        "source_type": "rss",
        "config": {
            "feed_url": "https://research.example/feed.xml",
            "access_mode": "public_http",
            "fetch_full_text": False,
        },
    }


def test_scope_unions_all_non_ok_runtime_sources_with_missing_legacy(monkeypatch):
    names = ["healthy", "broken", "partial", "blocked", "unvisited", "zero_yield", "disabled_error"]
    health = [
        SimpleNamespace(
            slug=slug,
            enabled=slug != "disabled_error",
            last_success_at=None if slug == "unvisited" else datetime.now(UTC),
            documents_window=0 if slug == "zero_yield" else 1,
        )
        for slug in names
    ]
    cov = [
        SimpleNamespace(
            slug=slug,
            enabled=slug != "disabled_error",
            last_status={
                "broken": "error",
                "partial": "partial",
                "blocked": "blocked",
                "unvisited": None,
                "disabled_error": "error",
            }.get(slug, "ok"),
        )
        for slug in names
    ]
    monkeypatch.setattr(recovery, "collect_health", lambda e: SimpleNamespace(sources=health))
    monkeypatch.setattr(recovery, "coverage_rows", lambda e: cov)
    monkeypatch.setattr(
        recovery,
        "recovery_catalogue",
        lambda: {"missing": {}, "healthy": {}, "historical_not_present": {"legacy": False}},
    )
    rows = {r.slug: r for r in recovery.recovery_scope(None)}
    assert set(rows) == (set(names) - {"outside_ok"}) | {"missing"}
    assert rows["missing"].present is False
    assert rows["missing"].health_reasons == ("absent_from_registry",)
    assert rows["healthy"].health_reasons == () and rows["healthy"].legacy
    assert rows["disabled_error"].enabled is False
    assert rows["partial"].health_reasons == ("last_status=partial",)
    assert rows["zero_yield"].health_reasons == ("zero_window_yield",)


def test_catalogue_accounts_for_every_named_legacy_source():
    expected = {
        "bofa_institute",
        "ft_markets",
        "ft_the_big_read",
        "isw_research",
        "lawfare_media",
        "marginal_revolution",
        "veles_cap",
        "cbr_analytics",
        "istories_media",
        "citi_gps",
        "dws_insights",
        "fred_blog",
        "goldman_sachs_public",
        "hermes_investment_insights",
        "imf_publications",
        "lazard_research",
        "man_group_insights",
        "nuveen_insights",
        "wsj_finance",
    }
    assert {
        slug for slug, entry in recovery.recovery_catalogue().items() if entry["legacy"]
    } == expected
    assert recovery.legacy_source("missing") is None
    assert recovery.legacy_source("ft_markets").license_class.value == "premium"


@pytest.mark.db
@pytest.mark.parametrize("status", ["recovered", "disabled", "needs-owner"])
def test_recovery_preserves_source_identity_config_history_notes_and_events(
    engine: Engine, monkeypatch, status
):
    ref = add_source(
        engine,
        "research",
        "https://research.example/old",
        config={
            "request_headers": {"X-Test": "SYNTHETIC-SECRET"},
            "legacy": {"issue_refs": ["#123"]},
        },
    )
    with Session(engine) as s, s.begin():
        s.get(Source, ref.id).notes = "Original history #123"
    monkeypatch.setattr(recovery, "recovery_catalogue", lambda: {"research": decision(status)})
    assert recovery.apply_recovery(engine) == {"research": status}
    recovery.apply_recovery(engine)
    with Session(engine) as s:
        row = s.scalar(select(Source).where(Source.slug == "research"))
        assert row.id == ref.id
        assert row.enabled is (status == "recovered")
        assert row.config["legacy"] == {"issue_refs": ["#123"]}
        assert row.config["request_headers"]["X-Test"] == "SYNTHETIC-SECRET"
        assert len(row.config["recovery_history"]) == 1
        assert row.config["recovery_history"][0]["url"] == ref.url
        assert "Original history #123" in row.notes and "recheck 2026-12-15" in row.notes
        events = list(
            s.scalars(
                select(Event).where(
                    Event.kind == "collector.source_recovery", Event.entity_id == str(ref.id)
                )
            )
        )
        assert len(events) == 1
        assert "SYNTHETIC-SECRET" not in json.dumps(events[0].payload)
        if status == "recovered":
            assert row.source_type == "rss" and row.url.endswith("/feed.xml")


@pytest.mark.db
def test_missing_and_needs_owner_sources_are_explicitly_quarantined(engine: Engine, monkeypatch):
    monkeypatch.setattr(
        recovery,
        "recovery_catalogue",
        lambda: {"missing": decision(), "pending": decision("needs-owner")},
    )
    assert recovery.apply_recovery(engine) == {"missing": "disabled", "pending": "needs-owner"}
    with Session(engine) as s:
        row = s.scalar(select(Source).where(Source.slug == "missing"))
        assert row is not None and not row.enabled
        assert "absent" in row.notes and row.config["source_recovery"]["recheck_on"]
        pending = s.scalar(select(Source).where(Source.slug == "pending"))
        assert pending is not None and pending.enabled is False
        assert pending.config["source_recovery"]["status"] == "needs-owner"
        assert pending.config["source_recovery"]["recheck_on"] == "2026-12-15"


@pytest.mark.db
def test_recovery_rejects_unknown_slug_without_partial_mutation(engine: Engine):
    with pytest.raises(ValueError, match="no reviewed recovery decision"):
        recovery.apply_recovery(engine, ["unknown"])


@pytest.mark.db
def test_url_move_does_not_rebind_old_origin_credentials_or_browser_settings(
    engine: Engine, monkeypatch
):
    ref = add_source(
        engine,
        "moved",
        "https://old.example/catalog",
        config={
            "access_mode": "public_cffi",
            "impersonate": "chrome",
            "verify_tls": False,
            "tls_trust": {
                "domains": ["old.example"],
                "ca_bundle": "synthetic_ca",
                "fingerprints_sha256": ["ab" * 32],
                "provenance": "synthetic",
            },
            "request_headers": {"Authorization": "SYNTHETIC-SECRET"},
            "metadata": {"storage_state_path": "secrets/old.json", "topic": "macro"},
        },
    )
    monkeypatch.setattr(recovery, "recovery_catalogue", lambda: {"moved": decision("recovered")})
    recovery.apply_recovery(engine)
    with Session(engine) as s:
        row = s.get(Source, ref.id)
        assert "request_headers" not in row.config
        assert "impersonate" not in row.config
        assert row.config["verify_tls"] is True
        assert "tls_trust" not in row.config
        assert row.config["recovery_history"][0]["config"]["tls_trust"]["domains"] == [
            "old.example"
        ]
        assert row.config["metadata"] == {"topic": "macro"}
        assert (
            row.config["recovery_history"][0]["config"]["request_headers"]["Authorization"]
            == "SYNTHETIC-SECRET"
        )
        assert recovery.SourceRef.from_row(row).crawl_config().access_mode == "public_http"


@pytest.mark.db
@pytest.mark.parametrize(
    "change",
    [
        {"status": "invented"},
        {"classification": "invented"},
        {"reason": ""},
        {"recheck_on": ""},
    ],
)
def test_invalid_decisions_fail_before_mutating_registry(engine: Engine, monkeypatch, change):
    entry = {**decision(), **change}
    monkeypatch.setattr(recovery, "recovery_catalogue", lambda: {"invalid": entry})
    with pytest.raises(ValueError):
        recovery.apply_recovery(engine)
    with Session(engine) as s:
        assert s.scalar(select(Source).where(Source.slug == "invalid")) is None


@pytest.mark.db
def test_complete_reviewed_catalogue_preserves_documents_and_quarantines_unverified_sources(
    engine: Engine,
):
    from datetime import date

    from mi.collectors.scheduler import schedule_day
    from mi.db.models import Document

    ref = add_source(engine, "bofa_institute", "https://old.example/catalog")
    with Session(engine) as s, s.begin():
        doc = Document(
            source_id=ref.id,
            title="Historical document",
            clean_text="Preserve original text",
            authors=[],
            meta={"original": True},
        )
        s.add(doc)
        s.flush()
        doc_id = doc.id
    catalogue = recovery.recovery_catalogue()
    result = recovery.apply_recovery(engine)
    recovery.apply_recovery(engine)
    assert set(result) == set(catalogue)
    with Session(engine) as s:
        sources = {row.slug: row for row in s.scalars(select(Source))}
        assert set(sources) == set(catalogue)
        assert sources["bofa_institute"].id == ref.id
        doc = s.get(Document, doc_id)
        assert (
            doc.source_id == ref.id
            and doc.clean_text == "Preserve original text"
            and doc.meta == {"original": True}
        )
        for slug, entry in catalogue.items():
            row = sources[slug]
            assert row.enabled is (entry["status"] == "recovered"), slug
            assert row.config["source_recovery"]["reason"] == entry["reason"]
            assert row.config["source_recovery"]["recheck_on"] == entry["recheck_on"]
            assert len(row.config["recovery_history"]) == 1
    scheduled = schedule_day(engine, date(2026, 11, 15), enabled_kinds=["web", "rss", "telegram"])
    assert len(scheduled.enqueued) == sum(
        entry["status"] == "recovered" for entry in catalogue.values()
    )
    assert not scheduled.unsupported


@pytest.mark.db
def test_changed_quarantine_metadata_replaces_applied_recovery_without_losing_history(
    engine: Engine, monkeypatch
):
    """Same checked_at/recheck date must not let an old decision mask a new quarantine."""
    from mi.db.models import Document

    ref = add_source(engine, "research", "https://research.example/old")
    with Session(engine) as session, session.begin():
        row = session.get(Source, ref.id)
        row.notes = "Original source notes"
        document = Document(
            source_id=ref.id,
            title="Historical research",
            clean_text="Original publication text",
            authors=[],
            meta={"preserve": True},
        )
        session.add(document)
        session.flush()
        doc_id = document.id
    entry = decision("recovered")
    monkeypatch.setattr(recovery, "recovery_catalogue", lambda: {"research": entry})
    recovery.apply_recovery(engine)
    entry = {**entry, "status": "needs-owner", "reason": "Recorded destination is a category"}
    recovery.apply_recovery(engine)
    recovery.apply_recovery(engine)
    # Refine metadata with the same status and dates after it was already quarantined.
    entry = {**entry, "reason": "Recorded category lacks substantive publication discovery"}
    recovery.apply_recovery(engine)
    recovery.apply_recovery(engine)
    with Session(engine) as session:
        row = session.get(Source, ref.id)
        assert row.enabled is False and row.id == ref.id
        assert row.config["source_recovery"]["reason"] == entry["reason"]
        assert row.config["source_recovery"]["status"] == "needs-owner"
        assert row.config["source_recovery"]["recheck_on"] == "2026-12-15"
        history = row.config["recovery_history"]
        assert len(history) == 3
        assert history[0]["url"] == ref.url
        assert history[1]["enabled"] is True
        assert history[1]["config"]["source_recovery"]["status"] == "recovered"
        assert history[2]["enabled"] is False
        assert history[2]["config"]["source_recovery"]["reason"] == (
            "Recorded destination is a category"
        )
        assert "Original source notes" in row.notes
        assert "Recorded destination is a category" in row.notes
        assert entry["reason"] in row.notes
        document = session.get(Document, doc_id)
        assert document.source_id == ref.id
        assert document.clean_text == "Original publication text"
        assert document.meta == {"preserve": True}
        events = list(
            session.scalars(
                select(Event)
                .where(Event.kind == "collector.source_recovery", Event.entity_id == str(ref.id))
                .order_by(Event.id)
            )
        )
        assert [event.payload["status"] for event in events] == [
            "recovered",
            "needs-owner",
            "needs-owner",
        ]
        assert events[-1].payload["reason"] == entry["reason"]
