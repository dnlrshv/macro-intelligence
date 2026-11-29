"""Tests for polite e-disclosure collector, jitter, stop-on-challenge, dual-class
deduplication, Q1a revision/time/chunking/clustering contracts, data-root guard, and CLI."""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import types
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors.safepaths import UnsafePathError
from mi.core.guard import DataRootError
from mi.core.settings import Settings, get_settings
from mi.db import migrate
from mi.db.engine import make_engine
from mi.db.models import (
    Blob,
    Chunk,
    DisclosureScore,
    Document,
    Event,
    PublishedAtConfidence,
    SourceCoverage,
    Target,
)
from mi.edisclosure import (
    FetchedPage,
    PlaywrightEdisclosureFetcher,
    collect_edisclosure,
    resolve_headless,
)
from mi.edisclosure.collector import _save_unparsed_sample
from tests.db.conftest import pg_dsn, scratch_dsn  # noqa: F401

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "edisclosure"
runner = CliRunner()


def _fixture_text(name: str) -> str:
    return (FIXTURE_DIR / name).read_text(encoding="utf-8")


@pytest.fixture
def pg(scratch_dsn: str) -> Iterator[Engine]:  # noqa: F811
    migrate.upgrade(scratch_dsn)
    eng = make_engine(scratch_dsn)
    yield eng
    eng.dispose()


@pytest.fixture
def guarded_settings(tmp_path: Path) -> Settings:
    root = tmp_path / "mi_data_root"
    root.mkdir()
    (root / ".mi-data-root").write_text("", encoding="utf-8")
    return Settings(data_root=root, allow_any_data_root=True)


class _RecordingFetcher:
    """Deterministic offline page fetcher backed by recorded/synthetic HTML fixtures."""

    def __init__(self, routes: dict[str, FetchedPage | Exception]) -> None:
        self.routes = dict(routes)
        self.requested_urls: list[str] = []
        self.closed = False

    def fetch(self, url: str) -> FetchedPage:
        self.requested_urls.append(url)
        outcome = self.routes.get(url)
        if outcome is None:
            raise RuntimeError(f"unmocked URL: {url}")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Polite jittered collection + Q1a / Q2b end-to-end integration
# ---------------------------------------------------------------------------


@pytest.mark.db
def test_polite_collector_applies_jitter_and_persists_q1a_q2b_records(
    pg: Engine, guarded_settings: Settings
) -> None:
    company_url = "https://e-disclosure.ru/portal/company.aspx?id=3043"
    evt1_url = "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf01"
    evt2_url = "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf02"

    board_html = _fixture_text("event_page_board_dividend_recommendation.html").replace(
        "Рекомендовать Общему собранию акционеров ПАО Сбербанк выплатить дивиденды",
        "Совет директоров рекомендует дивиденды ПАО Сбербанк выплатить",
    )
    fetcher = _RecordingFetcher(
        {
            "https://e-disclosure.ru/": FetchedPage(
                requested_url="https://e-disclosure.ru/",
                final_url="https://e-disclosure.ru/",
                status_code=200,
                html="<html><body>e-disclosure home</body></html>",
            ),
            company_url: FetchedPage(
                requested_url=company_url,
                final_url=company_url,
                status_code=200,
                html=_fixture_text("company_page_legacy_dom.html"),
            ),
            evt1_url: FetchedPage(
                requested_url=evt1_url,
                final_url=evt1_url,
                status_code=200,
                html=board_html,
            ),
            evt2_url: FetchedPage(
                requested_url=evt2_url,
                final_url=evt2_url,
                status_code=200,
                html=board_html,
            ),
        }
    )

    with Session(pg) as session, session.begin():
        session.add(
            Target(
                id="RU.MOEX.SBER",
                kind="equity",
                name="Sberbank Common",
                region="RU",
                asset_class="equity",
                meta={"ticker": "SBER"},
            )
        )

    sleeps: list[float] = []
    now = datetime(2026, 6, 25, 10, 0, tzinfo=UTC)
    res = collect_edisclosure(
        pg,
        settings=guarded_settings,
        issuer_mapping={"SBER": 3043},
        since_date=date(2026, 6, 10),
        delay_seconds=1.5,
        jitter_seconds=1.0,
        fetcher=fetcher,
        sleep_fn=sleeps.append,
        rng=random.Random(12345),
        now=now,
    )

    assert res.status == "ok"
    assert res.stopped_on_challenge is False
    assert res.aborted is False
    assert res.tickers_attempted == 1
    assert res.tickers_fetched == 1
    assert res.tickers_with_filings == 1
    assert res.total_records == 4
    assert res.documents_new == 4
    assert res.scores_created == 4
    assert res.event_pages_fetched == 2

    # Polite delay + random jitter between requests: 3 sleeps (before company page + 2 event pages)
    assert len(sleeps) == 3
    assert all(1.5 <= s <= 2.5 for s in sleeps)
    assert len({round(s, 6) for s in sleeps}) > 1  # non-constant jitter

    with Session(pg) as session:
        docs = list(session.scalars(select(Document).order_by(Document.published_at.desc())))
        assert len(docs) == 4
        top_doc = docs[0]
        assert top_doc.meta["untrusted_content"] is True
        assert top_doc.meta["collector"] == "edisclosure"
        assert top_doc.published_at == datetime(2026, 6, 24, 15, 5, tzinfo=UTC)
        assert top_doc.published_at_tz == "Europe/Moscow"
        assert top_doc.published_at_confidence == PublishedAtConfidence.HIGH
        assert top_doc.first_seen_at == now
        assert top_doc.ingested_at == now
        assert top_doc.available_at == now
        assert top_doc.story_cluster_id is not None
        assert "Совет директоров рекомендует дивиденды" in (top_doc.clean_text or "")

        # Chunks and content-addressed blobs are persisted under guarded MI_DATA_ROOT
        doc_chunks = list(session.scalars(select(Chunk).where(Chunk.document_id == top_doc.id)))
        assert len(doc_chunks) >= 1
        blob = session.get(Blob, top_doc.blob_sha)
        assert blob is not None
        assert (guarded_settings.data_root / blob.uri).is_file()

        # Scores are linked to RU.MOEX.SBER with scorer='rules' and version 'rules_v1'
        scores = list(session.scalars(select(DisclosureScore)))
        assert len(scores) == 4
        by_key = {s.filing_key: s for s in scores}
        assert by_key["SBER_AbCdEf02"].scorer == "rules"
        assert by_key["SBER_AbCdEf02"].scorer_version == "rules_v1"
        assert by_key["SBER_AbCdEf02"].target_id == "RU.MOEX.SBER"
        assert by_key["SBER_AbCdEf02"].sentiment == pytest.approx(0.75)
        assert by_key["SBER_AbCdEf02"].dividend_recommendation is True

        # Source coverage & append-only events
        cov = session.scalar(select(SourceCoverage))
        assert cov is not None and cov.last_status == "ok"
        evts = list(session.scalars(select(Event).where(Event.kind == "collect.edisclosure")))
        assert len(evts) == 1


# ---------------------------------------------------------------------------
# 2. Immediate stop-on-challenge on home, company, or event page
# ---------------------------------------------------------------------------


@pytest.mark.db
def test_stop_on_challenge_halts_immediately_on_home_company_or_event_page(
    pg: Engine, guarded_settings: Settings
) -> None:
    captcha_html = _fixture_text("servicepipe_rotated_captcha_2026-09-30.html")
    blocked_sber = _fixture_text("2026-11-10_blocked_SBER.html")
    legacy_html = _fixture_text("company_page_legacy_dom.html")

    # Case A: Challenge on warmup home page -> zero company pages requested
    home_fetcher = _RecordingFetcher(
        {
            "https://e-disclosure.ru/": FetchedPage(
                requested_url="https://e-disclosure.ru/",
                final_url="https://e-disclosure.ru/xpvnsulc/?back_location=https://e-disclosure.ru/",
                status_code=200,
                html=captcha_html,
            ),
            "https://e-disclosure.ru/portal/company.aspx?id=3043": FetchedPage(
                requested_url="https://e-disclosure.ru/portal/company.aspx?id=3043",
                final_url="https://e-disclosure.ru/portal/company.aspx?id=3043",
                status_code=200,
                html=legacy_html,
            ),
        }
    )
    res_home = collect_edisclosure(
        pg,
        settings=guarded_settings,
        issuer_mapping={"SBER": 3043, "GAZP": 934},
        delay_seconds=0.0,
        jitter_seconds=0.0,
        fetcher=home_fetcher,
        now=datetime(2026, 11, 10, 12, 0, tzinfo=UTC),
    )
    assert res_home.stopped_on_challenge is True
    assert res_home.aborted is True
    assert res_home.status == "error"
    assert res_home.challenge_vendor == "servicepipe"
    assert home_fetcher.requested_urls == ["https://e-disclosure.ru/"]
    assert len(res_home.unparsed_samples_saved) == 1
    assert Path(res_home.unparsed_samples_saved[0]).is_file()
    assert Path(res_home.unparsed_samples_saved[0]).is_relative_to(guarded_settings.data_root)

    # Case B: Challenge on first company page -> stops immediately, never fetches second company page
    comp_fetcher = _RecordingFetcher(
        {
            "https://e-disclosure.ru/": FetchedPage(
                requested_url="https://e-disclosure.ru/",
                final_url="https://e-disclosure.ru/",
                status_code=200,
                html="<html><body>ok</body></html>",
            ),
            "https://e-disclosure.ru/portal/company.aspx?id=3043": FetchedPage(
                requested_url="https://e-disclosure.ru/portal/company.aspx?id=3043",
                final_url="https://e-disclosure.ru/xpvnsulc/?back_location=/portal/company.aspx?id=3043",
                status_code=200,
                html=blocked_sber,
            ),
            "https://e-disclosure.ru/portal/company.aspx?id=934": FetchedPage(
                requested_url="https://e-disclosure.ru/portal/company.aspx?id=934",
                final_url="https://e-disclosure.ru/portal/company.aspx?id=934",
                status_code=200,
                html=legacy_html,
            ),
        }
    )
    res_comp = collect_edisclosure(
        pg,
        settings=guarded_settings,
        issuer_mapping={"SBER": 3043, "GAZP": 934, "LKOH": 5},
        delay_seconds=0.0,
        jitter_seconds=0.0,
        fetcher=comp_fetcher,
        now=datetime(2026, 11, 10, 12, 5, tzinfo=UTC),
    )
    assert res_comp.stopped_on_challenge is True
    assert res_comp.aborted is True
    assert comp_fetcher.requested_urls == [
        "https://e-disclosure.ru/",
        "https://e-disclosure.ru/portal/company.aspx?id=3043",
    ]

    # Case C: Challenge on first event detail page -> stops immediately without fetching second event page
    evt_fetcher = _RecordingFetcher(
        {
            "https://e-disclosure.ru/portal/company.aspx?id=3043": FetchedPage(
                requested_url="https://e-disclosure.ru/portal/company.aspx?id=3043",
                final_url="https://e-disclosure.ru/portal/company.aspx?id=3043",
                status_code=200,
                html=legacy_html,
            ),
            "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf01": FetchedPage(
                requested_url="https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf01",
                final_url="https://e-disclosure.ru/xpvnsulc/?back_location=/portal/event.aspx?EventId=AbCdEf01",
                status_code=200,
                html=blocked_sber,
            ),
            "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf02": FetchedPage(
                requested_url="https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf02",
                final_url="https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf02",
                status_code=200,
                html=_fixture_text("event_page_board_dividend_recommendation.html"),
            ),
        }
    )
    res_evt = collect_edisclosure(
        pg,
        settings=guarded_settings,
        issuer_mapping={"SBER": 3043},
        since_date=date(2026, 6, 20),
        warmup=False,
        delay_seconds=0.0,
        jitter_seconds=0.0,
        fetcher=evt_fetcher,
        now=datetime(2026, 11, 10, 12, 10, tzinfo=UTC),
    )
    assert res_evt.stopped_on_challenge is True
    assert res_evt.aborted is True
    assert (
        "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf02"
        not in evt_fetcher.requested_urls
    )

    with Session(pg) as session:
        challenge_events = list(
            session.scalars(select(Event).where(Event.kind == "edisclosure.challenge_stopped"))
        )
        assert len(challenge_events) == 3


# ---------------------------------------------------------------------------
# 3. Dual-class deduplication & Section-2 revision / keep_known_bodies
# ---------------------------------------------------------------------------


@pytest.mark.db
def test_dual_class_tickers_fetch_once_and_revision_preserves_availability_and_bodies(
    pg: Engine, guarded_settings: Settings
) -> None:
    company_url = "https://e-disclosure.ru/portal/company.aspx?id=3043"
    evt1_url = "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf01"
    evt2_url = "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf02"
    board_html = _fixture_text("event_page_board_dividend_recommendation.html").replace(
        "Рекомендовать Общему собранию акционеров ПАО Сбербанк выплатить дивиденды",
        "Совет директоров рекомендует дивиденды ПАО Сбербанк выплатить",
    )

    # Step A: Collect SBER and SBERP (both emitent_id=3043) at t0 WITHOUT event bodies
    t0 = datetime(2026, 6, 24, 16, 0, tzinfo=UTC)
    fetcher_t0 = _RecordingFetcher(
        {
            company_url: FetchedPage(
                requested_url=company_url,
                final_url=company_url,
                status_code=200,
                html=_fixture_text("company_page_legacy_dom.html"),
            ),
        }
    )
    res_t0 = collect_edisclosure(
        pg,
        settings=guarded_settings,
        issuer_mapping={"SBER": 3043, "SBERP": 3043},
        since_date=date(2026, 6, 23),
        warmup=False,
        fetch_event_bodies=False,
        delay_seconds=0.0,
        jitter_seconds=0.0,
        fetcher=fetcher_t0,
        now=t0,
    )
    # Company page fetched only ONCE for both SBER and SBERP!
    assert fetcher_t0.requested_urls == [company_url]
    assert res_t0.emitents_fetched == 1
    assert res_t0.tickers_fetched == 2
    assert res_t0.total_records == 4  # 2 filings * 2 tickers
    assert res_t0.documents_new == 2  # 2 canonical documents
    assert res_t0.scores_created == 4  # 2 documents * 2 tickers (SBER, SBERP)

    # Step B: Re-collect at t1 = t0 + 2h WITH event bodies recovered
    t1 = t0 + timedelta(hours=2)
    fetcher_t1 = _RecordingFetcher(
        {
            company_url: FetchedPage(
                requested_url=company_url,
                final_url=company_url,
                status_code=200,
                html=_fixture_text("company_page_legacy_dom.html"),
            ),
            evt1_url: FetchedPage(
                requested_url=evt1_url,
                final_url=evt1_url,
                status_code=200,
                html=board_html,
            ),
            evt2_url: FetchedPage(
                requested_url=evt2_url,
                final_url=evt2_url,
                status_code=200,
                html=board_html,
            ),
        }
    )
    res_t1 = collect_edisclosure(
        pg,
        settings=guarded_settings,
        issuer_mapping={"SBER": 3043, "SBERP": 3043},
        since_date=date(2026, 6, 23),
        warmup=False,
        fetch_event_bodies=True,
        delay_seconds=0.0,
        jitter_seconds=0.0,
        fetcher=fetcher_t1,
        now=t1,
    )
    assert res_t1.documents_updated == 2
    # Event pages fetched only once per EventId across SBER and SBERP
    assert fetcher_t1.requested_urls == [company_url, evt1_url, evt2_url]
    # Enriched body changes input_signature, appending 4 new score rows
    assert res_t1.scores_created == 4

    with Session(pg) as session:
        doc = session.scalar(
            select(Document).where(
                Document.meta["external_id"].astext == "edisclosure:emitent:3043:AbCdEf02"
            )
        )
        assert doc is not None
        assert doc.content_version == 2
        assert doc.first_seen_at == t0  # upstream first_seen_at preserved
        assert doc.available_at == t1  # recovered text available at t1, NOT prospectively at t0!
        assert len(doc.meta["revisions"]) == 1
        assert doc.meta["revisions"][0]["version"] == 1
        assert doc.meta["tickers"] == ["SBER", "SBERP"]
        assert doc.meta["dividend_recommendation"] is True

    # Step C: Re-collect at t2 = t1 + 1h with fetch_event_bodies=False -> keep_known_bodies
    # must NOT overwrite the stored Section-2 body with empty text!
    t2 = t1 + timedelta(hours=1)
    res_t2 = collect_edisclosure(
        pg,
        settings=guarded_settings,
        issuer_mapping={"SBER": 3043, "SBERP": 3043},
        since_date=date(2026, 6, 23),
        warmup=False,
        fetch_event_bodies=False,
        delay_seconds=0.0,
        jitter_seconds=0.0,
        fetcher=fetcher_t0,
        now=t2,
    )
    assert res_t2.documents_updated == 0
    assert res_t2.documents_unchanged == 2
    assert res_t2.scores_created == 0
    assert res_t2.scores_existing == 4

    with Session(pg) as session:
        doc_after = session.scalar(
            select(Document).where(
                Document.meta["external_id"].astext == "edisclosure:emitent:3043:AbCdEf02"
            )
        )
        assert doc_after is not None
        assert doc_after.content_version == 2
        assert "Совет директоров рекомендует дивиденды" in doc_after.meta["body"]


# ---------------------------------------------------------------------------
# 4. Guarded data-root enforcement, Playwright fetcher, and CLI
# ---------------------------------------------------------------------------


@pytest.mark.db
def test_collector_refuses_unmounted_data_root(pg: Engine, tmp_path: Path) -> None:
    unmounted = tmp_path / "unmounted_drive"
    bad_settings = Settings(data_root=unmounted, allow_any_data_root=False)
    with pytest.raises(DataRootError):
        collect_edisclosure(
            pg,
            settings=bad_settings,
            issuer_mapping={"SBER": 3043},
        )
    assert not unmounted.exists()


def test_playwright_fetcher_headless_and_guarded_browser_dir(
    monkeypatch: pytest.MonkeyPatch, guarded_settings: Settings
) -> None:
    monkeypatch.delenv("MI_EDISCLOSURE_HEADLESS", raising=False)
    monkeypatch.delenv("EDISCLOSURE_HEADLESS", raising=False)
    assert resolve_headless(None) is True
    monkeypatch.setenv("MI_EDISCLOSURE_HEADLESS", "0")
    assert resolve_headless(None) is False
    assert resolve_headless(True) is True

    # Simulate macOS launchd / user shell where TMPDIR is already set to the internal boot disk
    # and PLAYWRIGHT_BROWSERS_PATH is unset.
    monkeypatch.setenv("TMPDIR", "/var/folders/internal-boot-disk")
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)

    launched_kwargs: list[dict[str, Any]] = []
    context_kwargs: list[dict[str, Any]] = []
    observed_env_at_launch: list[dict[str, str | None]] = []

    class _FakePage:
        url = "https://e-disclosure.ru/"

        def goto(self, url: str, **_kw: Any) -> Any:
            self.url = url
            return types.SimpleNamespace(status=200, headers={"content-type": "text/html"})

        def wait_for_timeout(self, _ms: int) -> None:
            return None

        def wait_for_load_state(self, *_a: Any, **_kw: Any) -> None:
            return None

        def content(self) -> str:
            return "<html><body>fake playwright</body></html>"

    class _FakeBrowser:
        def new_context(self, **kw: Any) -> Any:
            context_kwargs.append(kw)
            return types.SimpleNamespace(new_page=_FakePage, close=lambda: None)

        def close(self) -> None:
            return None

    class _FakePlaywrightCM:
        def __enter__(self) -> Any:
            def _launch(**kw: Any) -> _FakeBrowser:
                observed_env_at_launch.append(
                    {
                        "TMPDIR": os.environ.get("TMPDIR"),
                        "MAC_CHROMIUM_TMPDIR": os.environ.get("MAC_CHROMIUM_TMPDIR"),
                        "PLAYWRIGHT_BROWSERS_PATH": os.environ.get("PLAYWRIGHT_BROWSERS_PATH"),
                    }
                )
                launched_kwargs.append(kw)
                return _FakeBrowser()

            return types.SimpleNamespace(chromium=types.SimpleNamespace(launch=_launch))

        def __exit__(self, *_exc: Any) -> None:
            return None

    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = _FakePlaywrightCM  # type: ignore[attr-defined]
    pw_mod = types.ModuleType("playwright")
    pw_mod.sync_api = sync_api  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "playwright", pw_mod)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)

    pw_fetcher = PlaywrightEdisclosureFetcher(settings=guarded_settings, headless=True, settle_ms=0)
    try:
        fetched = pw_fetcher.fetch("https://e-disclosure.ru/")
    finally:
        pw_fetcher.close()

    assert fetched.status_code == 200
    assert "fake playwright" in fetched.html
    assert len(launched_kwargs) == 1
    assert launched_kwargs[0]["headless"] is True
    assert Path(launched_kwargs[0]["downloads_path"]).is_relative_to(guarded_settings.data_root)
    assert context_kwargs[0]["locale"] == "ru-RU"
    assert context_kwargs[0]["timezone_id"] == "Europe/Moscow"

    # pinned_environment overrides pre-existing TMPDIR and sets PLAYWRIGHT_BROWSERS_PATH under data_root
    # (TMPDIR is the run's own directory in it, as BrowserClient's: a stop or a crash then has one
    # directory to clean, tests/collectors/test_browser_stop_handshake.py)
    (seen,) = observed_env_at_launch
    browser_tmp = guarded_settings.data_root / "browser-tmp"
    assert Path(seen["TMPDIR"] or "").parent == browser_tmp
    assert Path(seen["TMPDIR"] or "").name.startswith("playwright-artifacts-mi-")
    assert seen["MAC_CHROMIUM_TMPDIR"] == seen["TMPDIR"]  # Chromium's own (macOS) temp dir too
    assert seen["PLAYWRIGHT_BROWSERS_PATH"] == str(
        guarded_settings.data_root / "playwright-browsers"
    )
    assert not Path(seen["TMPDIR"] or "").exists()  # removed with the browser, at close
    # Process-wide os.environ is restored after launch
    assert os.environ.get("TMPDIR") == "/var/folders/internal-boot-disk"
    assert "PLAYWRIGHT_BROWSERS_PATH" not in os.environ


def test_playwright_fetcher_and_unparsed_sample_refuse_symlink_escape(
    tmp_path: Path, guarded_settings: Settings
) -> None:
    outside = tmp_path / "outside_secret"
    outside.mkdir()

    # 1. Symlinked browser directory under MI_DATA_ROOT is rejected by private_dir / check_not_escaping
    (guarded_settings.data_root / "browser").symlink_to(outside, target_is_directory=True)
    pw_fetcher = PlaywrightEdisclosureFetcher(settings=guarded_settings, headless=True, settle_ms=0)
    with pytest.raises(UnsafePathError):
        pw_fetcher.fetch("https://e-disclosure.ru/")
    assert list(outside.iterdir()) == []
    (guarded_settings.data_root / "browser").unlink()

    # 2. Symlinked edisclosure/unparsed directory is rejected by _save_unparsed_sample
    edisc_dir = guarded_settings.data_root / "edisclosure"
    edisc_dir.mkdir()
    (edisc_dir / "unparsed").symlink_to(outside, target_is_directory=True)
    with pytest.raises(UnsafePathError):
        _save_unparsed_sample(
            guarded_settings,
            run_date=date(2026, 11, 10),
            status="blocked",
            label="SBER",
            html="<html>blocked</html>",
        )
    assert list(outside.iterdir()) == []


@pytest.mark.db
def test_playwright_launch_failure_exits_driver_and_aborts_without_leaking_processes(
    pg: Engine, monkeypatch: pytest.MonkeyPatch, guarded_settings: Settings
) -> None:
    enter_count = 0
    exit_count = 0

    class _FailingPlaywrightCM:
        def __enter__(self) -> Any:
            nonlocal enter_count
            enter_count += 1
            self._connection = None  # as Playwright's manager once it has started its driver

            def _fail_launch(**_kw: Any) -> Any:
                raise RuntimeError("Executable doesn't exist at /ms-playwright/chromium")

            return types.SimpleNamespace(chromium=types.SimpleNamespace(launch=_fail_launch))

        def __exit__(self, *_exc: Any) -> None:
            nonlocal exit_count
            exit_count += 1

    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = _FailingPlaywrightCM  # type: ignore[attr-defined]
    pw_mod = types.ModuleType("playwright")
    pw_mod.sync_api = sync_api  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "playwright", pw_mod)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)

    pw_fetcher = PlaywrightEdisclosureFetcher(settings=guarded_settings, headless=True, settle_ms=0)
    res = collect_edisclosure(
        pg,
        settings=guarded_settings,
        issuer_mapping={"SBER": 3043, "GAZP": 934, "LKOH": 5},
        warmup=False,
        delay_seconds=0.0,
        jitter_seconds=0.0,
        fetcher=pw_fetcher,
        now=datetime(2026, 11, 10, 12, 0, tzinfo=UTC),
    )
    # Must exit the Playwright context manager on failure and abort after the first emitent
    assert enter_count == 1
    assert exit_count == 1
    assert res.aborted is True
    assert res.status == "error"
    assert len(res.error_messages) == 1
    assert res.emitents_fetched == 0


@pytest.mark.db
def test_collector_rejects_ssrf_event_urls_and_ignores_passive_servicepipe_and_section1_only_pages(
    pg: Engine, guarded_settings: Settings
) -> None:
    company_url = "https://e-disclosure.ru/portal/company.aspx?id=3043"
    valid_evt_url = "https://e-disclosure.ru/portal/event.aspx?EventId=ValidEvt01"
    ssrf_evt_url = "http://127.0.0.1:8000/admin/secret?EventId=SsrfEvt02"

    # Company page contains:
    # 1. Passive servicepipe.ru script in <head> (must NOT trigger challenge stop)
    # 2. One valid relative event link whose detail page mentions servicepipe.ru in filing text
    #    and has only Section 1 (no Section 2)
    # 3. One SSRF http://127.0.0.1:8000 link (must be rejected and never fetched)
    company_html = f"""
    <html>
      <head><script src="https://servicepipe.ru/static/metrika.js"></script></head>
      <body>
        <div id="cont_wrap">
          <table>
            <tr>
              <td>23.06.2026</td>
              <td>23.06.2026 12:00</td>
              <td><a href="/portal/event.aspx?EventId=ValidEvt01">Решения совета директоров (наблюдательного совета)</a></td>
            </tr>
            <tr>
              <td>24.06.2026</td>
              <td>24.06.2026 15:05</td>
              <td><a href="{ssrf_evt_url}">Сообщение о существенном факте</a></td>
            </tr>
          </table>
        </div>
      </body>
    </html>
    """
    # Event page with Section 1 only (no Section 2 header) and passive servicepipe.ru mention
    section1_only_event_html = """
    <html>
      <head><script src="https://servicepipe.tech/pixel.js"></script></head>
      <body>
        <div id="cont_wrap">
          <h2>Решения совета директоров (наблюдательного совета)</h2>
          <p>1. Общие сведения</p>
          <p>1.1. Полное фирменное наименование эмитента: ПАО Сбербанк (защита DDoS servicepipe.ru)</p>
          <p>3. Подпись</p>
        </div>
      </body>
    </html>
    """

    fetcher = _RecordingFetcher(
        {
            "https://e-disclosure.ru/": FetchedPage(
                requested_url="https://e-disclosure.ru/",
                final_url="https://e-disclosure.ru/",
                status_code=200,
                html='<html><head><script src="https://servicepipe.ru/probe.js"></script></head><body>home</body></html>',
            ),
            company_url: FetchedPage(
                requested_url=company_url,
                final_url=company_url,
                status_code=200,
                html=company_html,
            ),
            valid_evt_url: FetchedPage(
                requested_url=valid_evt_url,
                final_url=valid_evt_url,
                status_code=200,
                html=section1_only_event_html,
            ),
        }
    )

    t0 = datetime(2026, 6, 25, 10, 0, tzinfo=UTC)
    res = collect_edisclosure(
        pg,
        settings=guarded_settings,
        issuer_mapping={"SBER": 3043},
        since_date=date(2026, 6, 20),
        delay_seconds=0.0,
        jitter_seconds=0.0,
        fetcher=fetcher,
        now=t0,
    )
    assert res.status == "ok"
    assert res.stopped_on_challenge is False
    assert res.aborted is False
    # SSRF URL was never requested!
    assert ssrf_evt_url not in fetcher.requested_urls
    assert fetcher.requested_urls == [
        "https://e-disclosure.ru/",
        company_url,
        valid_evt_url,
    ]

    with Session(pg) as session:
        # Section-1-only event page produced body == "" (no fallback_lines pollution)
        doc_v1 = session.scalar(
            select(Document).where(
                Document.meta["external_id"].astext == "edisclosure:emitent:3043:ValidEvt01"
            )
        )
        assert doc_v1 is not None
        assert doc_v1.meta["body"] == ""
        assert doc_v1.content_version == 1

        # SSRF row stored event_url="" and was never fetched
        doc_ssrf = session.scalar(
            select(Document).where(
                Document.meta["external_id"].astext != "edisclosure:emitent:3043:ValidEvt01"
            )
        )
        assert doc_ssrf is not None
        assert doc_ssrf.meta["event_url"] == ""


@pytest.mark.db
def test_out_of_bounds_published_at_and_concurrent_advisory_lock(
    pg: Engine, guarded_settings: Settings
) -> None:
    company_url = "https://e-disclosure.ru/portal/company.aspx?id=3043"
    # Contains one future-dated typo ("24.06.2028 18:05") and one valid filing ("24.06.2026 15:05")
    company_html = """
    <html>
      <body>
        <div id="cont_wrap">
          <table>
            <tr>
              <td>24.06.2028</td>
              <td>24.06.2028 18:05</td>
              <td><a href="/portal/event.aspx?EventId=FutureTypo01">Решения совета директоров (наблюдательного совета)</a></td>
            </tr>
            <tr>
              <td>24.06.2026</td>
              <td>24.06.2026 15:05</td>
              <td><a href="/portal/event.aspx?EventId=ValidNow02">Сообщение о существенном факте</a></td>
            </tr>
          </table>
        </div>
      </body>
    </html>
    """

    def _make_fetcher() -> _RecordingFetcher:
        return _RecordingFetcher(
            {
                company_url: FetchedPage(
                    requested_url=company_url,
                    final_url=company_url,
                    status_code=200,
                    html=company_html,
                )
            }
        )

    now = datetime(2026, 6, 25, 10, 0, tzinfo=UTC)
    barrier = threading.Barrier(2)
    results: list[Any] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            from mi.ops.window import override_window

            # This thread test exercises the advisory lock; process workers enforce
            # their main-thread deadline in the separate lifecycle tests.
            with override_window():
                r = collect_edisclosure(
                    pg,
                    settings=guarded_settings,
                    issuer_mapping={"SBER": 3043},
                    warmup=False,
                    fetch_event_bodies=False,
                    delay_seconds=0.0,
                    jitter_seconds=0.0,
                    fetcher=_make_fetcher(),
                    now=now,
                )
            results.append(r)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)

    assert errors == []
    assert len(results) == 2
    assert all(r.status == "ok" for r in results)

    with Session(pg) as session:
        docs = list(session.scalars(select(Document)))
        assert len(docs) == 2
        by_ext = {d.meta["external_id"]: d for d in docs}

        future_doc = by_ext["edisclosure:emitent:3043:FutureTypo01"]
        assert future_doc.published_at is None
        assert future_doc.published_at_confidence == PublishedAtConfidence.UNKNOWN
        assert future_doc.published_at_tz is None
        assert future_doc.available_at == now
        assert future_doc.meta["pub_date_raw"] == "24.06.2028 18:05"
        assert future_doc.meta["published_at_raw"] == "2028-06-24T15:05:00+00:00"

        valid_doc = by_ext["edisclosure:emitent:3043:ValidNow02"]
        assert valid_doc.published_at == datetime(2026, 6, 24, 12, 5, tzinfo=UTC)
        assert valid_doc.published_at_confidence == PublishedAtConfidence.HIGH

        scores = list(session.scalars(select(DisclosureScore)))
        assert len(scores) == 2


@pytest.mark.db
def test_cli_collect_edisclosure_score_and_diagnose_commands(
    pg: Engine,
    scratch_dsn: str,  # noqa: F811
    guarded_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    monkeypatch.setenv("MI_DATA_ROOT", str(guarded_settings.data_root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    get_settings.cache_clear()
    try:
        # 1. Diagnose CLI on saved *_blocked_*.html fixture
        diag_res = runner.invoke(
            app,
            [
                "collect",
                "diagnose-edisclosure",
                str(FIXTURE_DIR / "2026-11-10_blocked_SBER.html"),
                "--json",
            ],
        )
        assert diag_res.exit_code == 0, diag_res.output
        diag_payload = json.loads(diag_res.stdout)
        assert diag_payload[0]["failure_category"] == "challenge_interstitial"
        assert diag_payload[0]["vendor"] == "servicepipe"

        # 2. Collect CLI with monkeypatched fetcher
        company_url = "https://e-disclosure.ru/portal/company.aspx?id=3043"
        fake_fetcher = _RecordingFetcher(
            {
                "https://e-disclosure.ru/": FetchedPage(
                    requested_url="https://e-disclosure.ru/",
                    final_url="https://e-disclosure.ru/",
                    status_code=200,
                    html="<html><body>home</body></html>",
                ),
                company_url: FetchedPage(
                    requested_url=company_url,
                    final_url=company_url,
                    status_code=200,
                    html=_fixture_text("company_page_legacy_dom.html"),
                ),
                "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf01": FetchedPage(
                    requested_url="https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf01",
                    final_url="https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf01",
                    status_code=200,
                    html=_fixture_text("event_page_board_dividend_recommendation.html"),
                ),
                "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf02": FetchedPage(
                    requested_url="https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf02",
                    final_url="https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf02",
                    status_code=200,
                    html=_fixture_text("event_page_board_dividend_recommendation.html"),
                ),
            }
        )
        monkeypatch.setattr(
            "mi.edisclosure.collector.PlaywrightEdisclosureFetcher",
            lambda **_kw: fake_fetcher,
        )

        collect_res = runner.invoke(
            app,
            [
                "collect",
                "edisclosure",
                "--ticker",
                "SBER",
                "--since",
                "2026-06-20",
                "--delay",
                "0",
                "--jitter",
                "0",
                "--json",
            ],
        )
        assert collect_res.exit_code == 0, collect_res.output
        collect_payload = json.loads(collect_res.stdout)
        assert collect_payload["status"] == "ok"
        assert collect_payload["documents_new"] == 3
        assert collect_payload["scores_created"] == 3

        # 3. Score-disclosures CLI with a new scorer version
        score_res = runner.invoke(
            app,
            [
                "collect",
                "score-disclosures",
                "--ticker",
                "SBER",
                "--scorer-version",
                "rules_v2",
                "--json",
            ],
        )
        assert score_res.exit_code == 0, score_res.output
        score_payload = json.loads(score_res.stdout)
        assert score_payload == {
            "documents_scanned": 3,
            "scores_created": 3,
            "scores_existing": 0,
        }
    finally:
        get_settings.cache_clear()
