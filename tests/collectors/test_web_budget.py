"""Q10a: every scheduled web visit is bounded and resumes from a persisted cursor."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors.blobs import BlobStore
from mi.collectors.budget import VisitBudget, resolve_visit_budget
from mi.collectors.http import HttpResponse, PoliteClient, limit_to_deadline
from mi.collectors.scheduler import collect_now, schedule_day, work
from mi.collectors.sources import SourceConfigError
from mi.collectors.urls import canonical_url
from mi.collectors.web import WebCollector
from mi.core.settings import Settings, get_settings
from mi.db import migrate
from mi.db.models import Document, Event, FetchState, Job, SourceCoverage, WebFrontier
from mi.ops.window import WindowExpired

from .conftest import Site, add_source, make_pdf

pytestmark = pytest.mark.db

DAY = date(2026, 11, 19)
BASE = "https://research.example"


class FixtureClient:
    def __init__(self, routes, clock=None, step=0):
        self.routes, self.clock, self.step = routes, clock or [0.0], step
        self.seen: list[str] = []

    def get(self, url, *args, **kwargs):
        self.seen.append(url)
        self.clock[0] += self.step
        body, ctype = self.routes[url]
        return HttpResponse(
            url, url, 200, {"content-type": ctype}, body.encode() if isinstance(body, str) else body
        )

    def close(self):
        pass


PAGES_ONLY = VisitBudget(seconds=None, new_documents=None, pages=100)


def deep_site(n: int = 5) -> FixtureClient:
    links = "".join(f'<a href="/{i}.pdf">r{i}</a>' for i in range(n))
    return FixtureClient(
        {
            BASE + "/catalog": (links, "text/html"),
            **{BASE + f"/{i}.pdf": (make_pdf(f"Report {i}"), "application/pdf") for i in range(n)},
        }
    )


def frontier(engine, source_id):
    """The persisted resume cursor (a mutable row; the events carry counts only)."""
    with Session(engine) as s:
        return s.get(WebFrontier, source_id).state


def visit(engine, ref, settings, client, **kw):
    return WebCollector(engine, ref, BlobStore(settings), client=client, **kw).run()


def test_new_document_budget_stops_the_visit_and_the_next_one_resumes(
    engine: Engine, settings: Settings
) -> None:
    ref = add_source(engine, "deep", BASE + "/catalog")
    client = deep_site(5)
    budget = VisitBudget(seconds=None, new_documents=2, pages=None)
    first = visit(engine, ref, settings, client, budget=budget)
    assert first.status == "partial" and first.stats.documents_new == 2
    assert first.stats.budget_stop and "new-document budget" in first.stats.budget_stop
    assert first.stats.errors == []  # a spent budget is not a failed URL
    assert [t["url"] for t in frontier(engine, ref.id)["pending"]] == [
        BASE + f"/{i}.pdf" for i in (2, 3, 4)
    ]
    second = visit(engine, ref, settings, client, budget=budget)
    assert second.status == "partial" and second.stats.documents_new == 2
    third = visit(engine, ref, settings, client, budget=budget)
    assert third.status == "ok" and third.stats.documents_new == 1
    assert third.stats.budget_stop is None
    assert frontier(engine, ref.id)["pending"] == []
    assert Counter(client.seen)[BASE + "/catalog"] == 1  # resumed, never re-crawled
    assert all(n == 1 for url, n in Counter(client.seen).items())
    with Session(engine) as s:
        assert len(list(s.scalars(select(Document).where(Document.source_id == ref.id)))) == 5


def test_page_budget_bounds_fetches(engine: Engine, settings: Settings) -> None:
    ref = add_source(engine, "pages", BASE + "/catalog")
    client = deep_site(6)
    first = visit(
        engine, ref, settings, client, budget=VisitBudget(seconds=None, new_documents=None, pages=3)
    )
    assert first.status == "partial" and first.stats.pages_fetched == 3
    assert "page budget" in (first.stats.budget_stop or "")
    assert len(frontier(engine, ref.id)["pending"]) == 4  # catalog + 2 docs fetched, 4 left


def test_wall_time_budget_bounds_the_visit(engine: Engine, settings: Settings) -> None:
    ref = add_source(engine, "slow", BASE + "/catalog")
    client = deep_site(5)
    client.step = 2
    result = visit(
        engine,
        ref,
        settings,
        client,
        budget=VisitBudget(seconds=3, new_documents=None, pages=None),
        monotonic=lambda: client.clock[0],
    )
    assert result.status == "partial" and "time budget" in (result.stats.budget_stop or "")
    assert 0 < result.stats.documents_new < 5
    # the clock only moves while a fetch runs: nothing may start once the limit is spent
    assert result.stats.pages_fetched == 2 and result.stats.documents_new == 1
    assert client.clock[0] == 4


def test_unbudgeted_visit_is_unchanged(engine: Engine, settings: Settings) -> None:
    ref = add_source(engine, "plain", BASE + "/catalog")
    result = visit(engine, ref, settings, deep_site(5))
    assert result.status == "ok" and result.stats.documents_new == 5
    with Session(engine) as s:
        assert s.scalar(select(Event).where(Event.entity_id == str(ref.id))) is None


def test_source_visit_budget_overrides_the_global_one_and_zero_lifts_it(
    engine: Engine, settings: Settings
) -> None:
    tight = add_source(
        engine, "tight", BASE + "/catalog", config={"visit_budget": {"new_documents": 1}}
    )
    open_ = add_source(
        engine, "open", BASE + "/catalog", config={"visit_budget": {"new_documents": 0}}
    )
    global_budget = VisitBudget(seconds=None, new_documents=3, pages=100)
    a = visit(engine, tight, settings, deep_site(5), budget=global_budget)
    b = visit(engine, open_, settings, deep_site(5), budget=global_budget)
    assert a.stats.documents_new == 1 and a.status == "partial"
    assert b.stats.documents_new == 5 and b.status == "ok"


@pytest.mark.parametrize(
    "raw", [{"seconds": -1}, {"pages": 1.5}, {"bogus": 1}, {"pages": True}, "10", {"seconds": "x"}]
)
def test_invalid_source_visit_budget_is_a_config_error(
    engine: Engine, settings: Settings, raw
) -> None:
    ref = add_source(engine, "bad", BASE + "/catalog", config={"visit_budget": raw})
    result = visit(engine, ref, settings, deep_site(1), budget=VisitBudget())
    assert result.status == "error" and (result.error or "").startswith("config:")


def test_owner_settings_configure_the_default_budget() -> None:
    default = VisitBudget.from_settings(Settings())
    assert default.bounded and default.seconds and default.new_documents and default.pages
    custom = VisitBudget.from_settings(
        Settings(web_visit_seconds=60, web_visit_new_documents=7, web_visit_pages=0)
    )
    assert (custom.seconds, custom.new_documents, custom.pages) == (60, 7, None)
    assert not VisitBudget(None, None, None).bounded
    with pytest.raises(SourceConfigError):
        VisitBudget().overridden({"seconds": float("nan")}, where="x")


def test_env_variables_feed_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MI_WEB_VISIT_NEW_DOCUMENTS", "11")
    monkeypatch.setenv("MI_WEB_VISIT_SECONDS", "90")
    budget = VisitBudget.from_settings(Settings())
    assert (budget.new_documents, budget.seconds) == (11, 90.0)


def test_root_catalog_validators_are_saved_once_the_cycle_drains(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.page("/cat/", *[f"/f/{i}.pdf" for i in range(3)], etag='"cat-1"')
    for i in range(3):
        site.add(f"/f/{i}.pdf", make_pdf(f"Doc {i}"), content_type="application/pdf")
    ref = add_source(engine, "etag", site.url("/cat/"))
    budget = VisitBudget(seconds=None, new_documents=2, pages=None)
    assert visit(engine, ref, settings, None, budget=budget).status == "partial"
    with Session(engine) as s:  # mid-cycle: no parent validators yet
        assert (
            s.scalar(
                select(FetchState).where(
                    FetchState.source_id == ref.id, FetchState.document_id.is_(None)
                )
            )
            is None
        )
    assert visit(engine, ref, settings, None, budget=budget).status == "ok"
    with Session(engine) as s:
        root = s.scalar(
            select(FetchState).where(
                FetchState.source_id == ref.id, FetchState.document_id.is_(None)
            )
        )
        assert root is not None and root.etag == '"cat-1"'
    before = len(site.hits("/cat/"))
    quiet = visit(engine, ref, settings, None, budget=budget)
    assert quiet.status == "ok" and quiet.stats.not_modified == 1 and quiet.stats.pages_fetched == 1
    assert len(site.hits("/cat/")) == before + 1 and site.hits("/cat/")[-1].status == 304


def test_failed_url_in_a_cycle_keeps_the_catalog_unsaved_so_it_is_retried(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.page("/cat/", "/f/0.pdf", "/f/1.pdf", etag='"cat-1"')
    site.add("/f/0.pdf", make_pdf("Doc 0"), content_type="application/pdf")
    site.add("/f/1.pdf", "x", status=500)
    ref = add_source(engine, "flaky", site.url("/cat/"))
    budget = VisitBudget(seconds=None, new_documents=None, pages=50)
    result = visit(engine, ref, settings, None, budget=budget)
    assert result.status == "partial" and result.stats.errors
    with Session(engine) as s:
        assert (
            s.scalar(
                select(FetchState).where(
                    FetchState.source_id == ref.id, FetchState.document_id.is_(None)
                )
            )
            is None
        )


def test_work_bounds_each_visit_and_completes_the_job_instead_of_retrying(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.page("/cat/", *[f"/f/{i}.pdf" for i in range(5)])
    for i in range(5):
        site.add(f"/f/{i}.pdf", make_pdf(f"Doc {i}"), content_type="application/pdf")
    ref = add_source(engine, "backfill", site.url("/cat/"))
    schedule_day(engine, DAY)
    budget = VisitBudget(seconds=None, new_documents=2, pages=None)
    out = work(engine, settings=settings, budget=budget)
    assert [r.status for r in out.results] == ["partial"]
    with Session(engine) as s:
        [job] = list(s.scalars(select(Job).where(Job.kind == "collect.web")))
        assert job.state.value == "done" and job.attempts == 1
        assert job.result["documents_new"] == 2 and job.result["budget_stop"]
        cov = s.get(SourceCoverage, ref.id)
        assert cov.last_status == "partial" and cov.consecutive_failures == 0
        assert cov.last_success_at is not None
    # the next night's job resumes the cursor (five documents over three nights)
    for day in (date(2026, 11, 20), date(2026, 11, 21)):
        schedule_day(engine, day)
        work(engine, settings=settings, budget=budget)
    with Session(engine) as s:
        assert len(list(s.scalars(select(Document).where(Document.source_id == ref.id)))) == 5
    assert Counter(site.paths())["/cat/"] == 1


def test_a_deep_source_does_not_starve_the_others_in_one_window(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.page("/deep/", *[f"/d/{i}.pdf" for i in range(8)])
    site.page("/small/", "/s/0.pdf")
    for i in range(8):
        site.add(f"/d/{i}.pdf", make_pdf(f"Deep {i}"), content_type="application/pdf")
    site.add("/s/0.pdf", make_pdf("Small"), content_type="application/pdf")
    add_source(engine, "a_deep", site.url("/deep/"))
    small = add_source(engine, "z_small", site.url("/small/"))
    schedule_day(engine, DAY)
    out = work(
        engine, settings=settings, budget=VisitBudget(seconds=None, new_documents=3, pages=None)
    )
    assert sorted(r.slug for r in out.results) == ["a_deep", "z_small"]
    with Session(engine) as s:
        assert len(list(s.scalars(select(Document).where(Document.source_id == small.id)))) == 1


# -- the budget cannot be bypassed ------------------------------------------------------


def test_ad_hoc_collect_now_applies_the_source_and_global_budget(
    engine: Engine, settings: Settings
) -> None:
    add_source(engine, "adhoc", BASE + "/catalog", config={"visit_budget": {"new_documents": 1}})
    add_source(engine, "global", BASE + "/catalog")
    client = deep_site(5)
    results = collect_now(
        engine,
        ["adhoc"],
        settings=settings,
        client_factory=lambda ref: client,
        budget=VisitBudget(seconds=None, new_documents=None, pages=100),
    )
    assert results[0].stats.documents_new == 1 and results[0].status == "partial"
    capped = collect_now(
        engine,
        ["global"],
        settings=settings,
        client_factory=lambda ref: deep_site(5),
        budget=VisitBudget(seconds=None, new_documents=2, pages=None),
    )
    assert capped[0].stats.documents_new == 2 and capped[0].status == "partial"
    # no explicit budget: the MI_WEB_VISIT_* defaults still bound the visit
    default = collect_now(
        engine, ["global"], settings=settings, client_factory=lambda ref: deep_site(5)
    )
    assert default[0].stats.budget_stop is None and default[0].stats.documents_new == 3


def test_collect_web_cli_takes_visit_budget_options(
    engine: Engine, site: Site, data_root: Path, scratch_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    get_settings.cache_clear()
    site.page("/cat/", *[f"/f/{i}.pdf" for i in range(4)])
    for i in range(4):
        site.add(f"/f/{i}.pdf", make_pdf(f"Doc {i}"), content_type="application/pdf")
    ref = add_source(engine, "cli", site.url("/cat/"))
    out = CliRunner().invoke(
        app, ["collect", "web", "--source", "cli", "--visit-new-documents", "2"]
    )
    assert out.exit_code == 0, out.output
    assert "cli: partial new=2" in out.output
    with Session(engine) as s:
        assert len(list(s.scalars(select(Document).where(Document.source_id == ref.id)))) == 2
    lifted = CliRunner().invoke(
        app,
        [
            "collect",
            "web",
            "--visit-seconds",
            "0",
            "--visit-new-documents",
            "0",
            "--visit-pages",
            "0",
        ],
    )
    assert lifted.exit_code != 0 and "unlimited" in lifted.output
    work_lifted = CliRunner().invoke(
        app,
        [
            "collect",
            "work",
            "--visit-seconds",
            "0",
            "--visit-new-documents",
            "0",
            "--visit-pages",
            "0",
        ],
    )
    assert work_lifted.exit_code != 0


@pytest.mark.parametrize(
    "raw",
    [
        {"seconds": 0, "new_documents": 0, "pages": 0},
        {"seconds": None, "new_documents": None, "pages": None},
    ],
)
def test_a_budget_with_every_limit_lifted_is_a_config_error(
    engine: Engine, settings: Settings, raw: dict
) -> None:
    with pytest.raises(SourceConfigError, match="unlimited"):
        VisitBudget().overridden(raw, where="x")
    with pytest.raises(SourceConfigError):
        VisitBudget.from_settings(
            Settings(web_visit_seconds=0, web_visit_new_documents=0, web_visit_pages=0)
        )
    with pytest.raises(SourceConfigError):
        resolve_visit_budget(VisitBudget(None, None, None))
    ref = add_source(engine, "lifted", BASE + "/catalog", config={"visit_budget": raw})
    result = visit(engine, ref, settings, deep_site(2), budget=VisitBudget())
    assert result.status == "error" and (result.error or "").startswith("config:")
    assert result.stats.documents_new == 0


def test_a_source_cannot_lift_the_only_bounded_dimension(
    engine: Engine, settings: Settings
) -> None:
    ref = add_source(engine, "only", BASE + "/catalog", config={"visit_budget": {"pages": 0}})
    result = visit(
        engine,
        ref,
        settings,
        deep_site(2),
        budget=VisitBudget(seconds=None, new_documents=None, pages=5),
    )
    assert result.status == "error" and (result.error or "").startswith("config:")


def test_work_refuses_an_unbounded_budget(engine: Engine, settings: Settings) -> None:
    with pytest.raises(SourceConfigError):
        work(engine, settings=settings, budget=VisitBudget(None, None, None))


def test_legacy_crawl_budget_seconds_never_loosens_a_tighter_visit_limit(
    engine: Engine, settings: Settings
) -> None:
    ref = add_source(engine, "legacy", BASE + "/catalog", config={"crawl_budget_seconds": 100})
    client = deep_site(5)
    client.step = 2
    result = visit(
        engine,
        ref,
        settings,
        client,
        budget=VisitBudget(seconds=3, new_documents=None, pages=None),
        monotonic=lambda: client.clock[0],
    )
    assert result.status == "partial" and "time budget" in (result.stats.budget_stop or "")
    assert result.stats.documents_new < 5
    # and the legacy limit still tightens a looser configured one
    other = add_source(engine, "legacy2", BASE + "/catalog", config={"crawl_budget_seconds": 3})
    client2 = deep_site(5)
    client2.step = 2
    tight = visit(
        engine,
        other,
        settings,
        client2,
        budget=VisitBudget(seconds=1200, new_documents=None, pages=None),
        monotonic=lambda: client2.clock[0],
    )
    assert tight.status == "partial" and tight.stats.documents_new < 5


# -- one fetch cannot outlive the visit -------------------------------------------------


def test_the_fetcher_receives_the_remaining_visit_time(engine: Engine, settings: Settings) -> None:
    seen: list[float] = []

    class Probe(FixtureClient):
        def get(self, url, *args, **kwargs):
            seen.append(limit_to_deadline(1e9))  # what a real fetcher caps its timeout to
            return super().get(url, *args, **kwargs)

    ref = add_source(engine, "probe", BASE + "/catalog")
    client = Probe(deep_site(2).routes)
    result = visit(
        engine,
        ref,
        settings,
        client,
        budget=VisitBudget(seconds=60, new_documents=None, pages=None),
        monotonic=lambda: client.clock[0],
    )
    assert result.status == "ok" and seen and all(0 < remaining <= 60 for remaining in seen)
    unbudgeted = Probe(deep_site(1).routes)
    other = add_source(engine, "probe2", BASE + "/catalog")
    seen.clear()
    visit(engine, other, settings, unbudgeted)
    assert seen and all(remaining == 1e9 for remaining in seen)  # no deadline outside a budget


def test_a_slow_fetch_is_cut_at_the_visit_deadline_and_retried_next_visit(
    engine: Engine, settings: Settings
) -> None:
    clock = [0.0]
    served: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        served.append(str(request.url))
        clock[0] += 2.09  # a fetch that takes far longer than the whole 50 ms budget
        return httpx.Response(
            200, headers={"content-type": "text/html"}, content=b"<html><body>hi</body></html>"
        )

    ref = add_source(engine, "slow", BASE + "/catalog")

    def client() -> PoliteClient:
        return PoliteClient(
            transport=httpx.MockTransport(handler),
            delay_seconds=0,
            retries=0,
            monotonic=lambda: clock[0],
        )

    first = visit(
        engine,
        ref,
        settings,
        client(),
        budget=VisitBudget(seconds=0.05, new_documents=None, pages=None),
        monotonic=lambda: clock[0],
    )
    assert first.status == "partial" and "time budget" in (first.stats.budget_stop or "")
    assert first.stats.errors == [] and first.stats.documents_new == 0
    assert [t["url"] for t in frontier(engine, ref.id)["pending"]] == [BASE + "/catalog"]
    second = visit(
        engine,
        ref,
        settings,
        client(),
        budget=VisitBudget(seconds=60, new_documents=None, pages=None),
        monotonic=lambda: clock[0],
    )
    assert second.status == "ok" and frontier(engine, ref.id)["pending"] == []


def test_under_a_millisecond_left_stops_the_visit_without_failing_its_urls(
    engine: Engine, settings: Settings
) -> None:
    """No fetcher can use half a millisecond (curl would read it as no timeout at all), so the
    visit stops there as at its limit: what is left is checkpointed, not failed."""

    class Capped(FixtureClient):
        def get(self, url, *args, **kwargs):
            limit_to_deadline(30)  # a real fetcher caps its timeout before it sends anything
            return super().get(url, *args, **kwargs)

    clock = [0.0]
    client = Capped(deep_site(2).routes, clock=clock, step=0.9995)  # 0.5 ms left after one
    ref = add_source(engine, "sub-ms", BASE + "/catalog")
    result = visit(
        engine,
        ref,
        settings,
        client,
        budget=VisitBudget(seconds=1, new_documents=None, pages=None),
        monotonic=lambda: clock[0],
    )
    assert result.status == "partial" and "time budget" in (result.stats.budget_stop or "")
    assert result.stats.errors == [] and client.seen == [BASE + "/catalog"]
    assert [t["url"] for t in frontier(engine, ref.id)["pending"]] == [
        BASE + "/0.pdf",
        BASE + "/1.pdf",
    ]


def test_failed_fetches_count_against_the_page_budget(engine: Engine, settings: Settings) -> None:
    class Missing(FixtureClient):
        def get(self, url, *args, **kwargs):
            if url.endswith(".pdf"):
                self.seen.append(url)
                request = httpx.Request("GET", url)
                raise httpx.HTTPStatusError(
                    "404", request=request, response=httpx.Response(404, request=request)
                )
            return super().get(url, *args, **kwargs)

    ref = add_source(engine, "dead", BASE + "/catalog")
    client = Missing(deep_site(4).routes)
    result = visit(
        engine,
        ref,
        settings,
        client,
        budget=VisitBudget(seconds=None, new_documents=None, pages=2),
    )
    assert len(client.seen) == 2  # the catalog and one dead link, not five requests
    assert result.stats.pages_fetched == 2 and "page budget" in (result.stats.budget_stop or "")


# -- a night-window cutoff keeps the crawl progress -------------------------------------


class Cutoff(FixtureClient):
    """Serves ``allowed`` document fetches, then the night window closes."""

    def __init__(self, routes, allowed: int):
        super().__init__(routes)
        self.allowed = allowed

    def get(self, url, *args, **kwargs):
        if url.endswith(".pdf"):
            if self.allowed <= 0:
                raise WindowExpired()
            self.allowed -= 1
        return super().get(url, *args, **kwargs)


def test_window_cutoff_checkpoints_the_frontier_and_the_next_window_resumes(
    engine: Engine, settings: Settings
) -> None:
    ref = add_source(engine, "cutoff", BASE + "/catalog")
    interrupted = Cutoff(deep_site(5).routes, allowed=2)
    with pytest.raises(WindowExpired):
        visit(engine, ref, settings, interrupted, budget=PAGES_ONLY)
    with Session(engine) as s:
        assert len(list(s.scalars(select(Document).where(Document.source_id == ref.id)))) == 2
    saved = frontier(engine, ref.id)
    # the interrupted document stays at the head: it is replayed, nothing is skipped
    assert [t["url"] for t in saved["pending"]] == [BASE + f"/{i}.pdf" for i in (2, 3, 4)]
    resumed = deep_site(5)
    result = visit(engine, ref, settings, resumed, budget=PAGES_ONLY)
    assert result.status == "ok" and result.stats.documents_new == 3
    assert sorted(resumed.seen) == [BASE + f"/{i}.pdf" for i in (2, 3, 4)]  # no root, no replay
    assert frontier(engine, ref.id)["pending"] == []


def test_window_cutoff_inside_work_defers_the_job_with_the_cursor_saved(
    engine: Engine, settings: Settings
) -> None:
    ref = add_source(engine, "cutwork", BASE + "/catalog")
    schedule_day(engine, DAY)
    client = Cutoff(deep_site(5).routes, allowed=2)
    out = work(engine, settings=settings, client_factory=lambda r: client, budget=PAGES_ONLY)
    assert out.results == []
    with Session(engine) as s:
        [job] = list(s.scalars(select(Job).where(Job.kind == "collect.web")))
        assert job.state.value == "queued"  # deferred to the next window, not failed
    assert frontier(engine, ref.id)["pending"][0]["url"] == BASE + "/2.pdf"


# -- a direct PDF source keeps its document identity ------------------------------------


class Versioned(FixtureClient):
    def get(self, url, *args, **kwargs):
        self.seen.append(url)
        body, ctype, etag = self.routes[url]
        return HttpResponse(url, url, 200, {"content-type": ctype, "etag": etag}, body)


def test_direct_pdf_source_updates_one_document_across_versions(
    engine: Engine, settings: Settings
) -> None:
    url = BASE + "/outlook.pdf"
    ref = add_source(engine, "rolling", url)
    client = Versioned({url: (make_pdf("Outlook one"), "application/pdf", '"v1"')})
    first = visit(engine, ref, settings, client, budget=PAGES_ONLY)
    assert first.status == "ok" and first.stats.documents_new == 1
    with Session(engine) as s:
        state = s.scalar(select(FetchState).where(FetchState.source_id == ref.id))
        assert state is not None and state.document_id is not None  # not blanked at cycle end
    client.routes[url] = (make_pdf("Outlook two, revised"), "application/pdf", '"v2"')
    second = visit(engine, ref, settings, client, budget=PAGES_ONLY)
    assert second.stats.documents_updated == 1 and second.stats.documents_new == 0
    with Session(engine) as s:
        [doc] = list(s.scalars(select(Document).where(Document.source_id == ref.id)))
        assert doc.content_version == 2


# -- URL credentials stay out of the append-only event log ------------------------------


def test_frontier_events_hold_no_url_credentials_yet_the_crawl_resumes_with_them(
    engine: Engine, settings: Settings
) -> None:
    secret = "tok-8f3a91c2"
    links = (
        f'<a href="/a.pdf?token={secret}">a</a>'
        f'<a href="/b.pdf?api_key={secret}">b</a>'
        f'<a href="/page?session={secret}">p</a>'
    )
    routes = {
        BASE + "/catalog": (links, "text/html"),
        f"{BASE}/a.pdf?token={secret}": (make_pdf("A"), "application/pdf"),
        f"{BASE}/b.pdf?api_key={secret}": (make_pdf("B"), "application/pdf"),
        f"{BASE}/page?session={secret}": ("<html><body>x</body></html>", "text/html"),
    }
    ref = add_source(engine, "creds", BASE + "/catalog")
    client = FixtureClient(routes)
    budget = VisitBudget(seconds=None, new_documents=1, pages=None)
    first = visit(engine, ref, settings, client, budget=budget)
    assert first.status == "partial" and first.stats.documents_new == 1
    with Session(engine) as s:
        events = list(
            s.scalars(
                select(Event).where(
                    Event.kind == "collector.web.frontier", Event.entity_id == str(ref.id)
                )
            )
        )
    assert events and secret not in repr([e.payload for e in events])
    assert events[-1].payload["pending_count"] == 2
    second = visit(engine, ref, settings, client, budget=budget)  # the cursor still has the URLs
    assert second.stats.documents_new == 1
    assert f"{BASE}/b.pdf?api_key={secret}" in client.seen


# -- a URL the time limit keeps cutting cannot strand the cursor ------------------------


class Stuck(FixtureClient):
    """``slow.pdf`` never answers within what is left of the visit; the rest is served."""

    def __init__(self, routes, clock):
        super().__init__(routes)
        self.time = clock

    def get(self, url, *args, **kwargs):
        if url.endswith("/slow.pdf"):
            self.seen.append(url)
            self.time[0] += limit_to_deadline(30)  # the request runs until the visit ends
            raise httpx.ReadTimeout("fixture never sends its body")
        return super().get(url, *args, **kwargs)


def test_a_url_the_time_limit_keeps_cutting_cannot_strand_the_rest_of_the_cursor(
    engine: Engine, settings: Settings
) -> None:
    clock = [0.0]
    routes = {
        BASE + "/catalog": ('<a href="/slow.pdf">slow</a><a href="/ok.pdf">ok</a>', "text/html"),
        BASE + "/ok.pdf": (make_pdf("Healthy"), "application/pdf"),
    }
    ref = add_source(engine, "stuck", BASE + "/catalog")
    client = Stuck(routes, clock)
    budget = VisitBudget(seconds=1, new_documents=None, pages=None)

    def run():
        return visit(engine, ref, settings, client, budget=budget, monotonic=lambda: clock[0])

    first = run()
    assert first.status == "partial" and "time budget" in (first.stats.budget_stop or "")
    assert first.stats.errors == []  # one cut is not yet a failed URL
    # the cut URL now waits behind the one that was queued after it
    assert [(t["url"], t.get("cuts")) for t in frontier(engine, ref.id)["pending"]] == [
        (BASE + "/ok.pdf", None),
        (BASE + "/slow.pdf", 1),
    ]
    second = run()
    assert second.stats.documents_new == 1  # the healthy PDF is no longer stranded
    # cut twice in one cycle, the slow URL fails for the cycle: an error the coverage reports
    assert second.status == "partial"
    assert [e for e in second.stats.errors if "slow.pdf" in e and "cut this fetch 2 times" in e]
    assert frontier(engine, ref.id)["pending"] == []
    with Session(engine) as s:
        cov = s.get(SourceCoverage, ref.id)
        assert cov.last_status == "partial" and "slow.pdf" in (cov.last_error or "")
    # an unclean cycle saves no root validators: the next one re-crawls and retries the URL
    run()
    assert client.seen.count(BASE + "/catalog") == 2 and client.seen.count(BASE + "/slow.pdf") == 3
    assert clock[0] == 3.0  # three one-second visits, none overran


def test_a_source_whose_only_url_keeps_timing_out_shows_as_failing(
    engine: Engine, settings: Settings
) -> None:
    clock = [0.0]
    routes = {BASE + "/catalog": ('<a href="/slow.pdf">slow</a>', "text/html")}
    ref = add_source(engine, "stalled", BASE + "/catalog")
    budget = VisitBudget(seconds=1, new_documents=None, pages=None)
    client = Stuck(routes, clock)
    for _ in range(2):
        last = visit(engine, ref, settings, client, budget=budget, monotonic=lambda: clock[0])
    assert last.status == "error" and "cut this fetch 2 times" in (last.error or "")
    with Session(engine) as s:
        cov = s.get(SourceCoverage, ref.id)
        assert cov.consecutive_failures == 1 and cov.last_status == "error"


def test_a_retry_after_cannot_stretch_a_cffi_visit_past_its_time_limit(
    engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through curl_cffi: a 503 asking for 120 s while one second is left is cut at
    the visit's limit, and its URL moves behind the healthy one."""
    from mi.collectors.cffi import CffiClient

    monkeypatch.setattr(
        "mi.collectors.cffi.resolve_public_addresses", lambda _host, _port: ("8.8.8.8",)
    )
    clock = [0.0]
    pages = {
        BASE + "/catalog": (200, "text/html", b'<a href="/busy.pdf">b</a><a href="/ok.pdf">o</a>'),
        BASE + "/busy.pdf": (503, "text/plain", b"busy"),
        BASE + "/ok.pdf": (200, "application/pdf", make_pdf("Fine")),
    }
    requested: list[str] = []

    class Reply:
        def __init__(self, url: str) -> None:
            self.status_code, ctype, self.content = pages[url]
            self.headers = httpx.Headers({"content-type": ctype, "retry-after": "120"})
            self.encoding = "utf-8"

    class Session:
        def __init__(self, **_kw):
            pass

        def get(self, url, **_kw):
            requested.append(url)
            return Reply(url)

        def close(self):
            pass

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    def client() -> CffiClient:
        return CffiClient(
            delay_seconds=0, session_factory=Session, sleep=sleep, monotonic=lambda: clock[0]
        )

    ref = add_source(engine, "busy", BASE + "/catalog")
    budget = VisitBudget(seconds=1, new_documents=None, pages=None)
    first = visit(engine, ref, settings, client(), budget=budget, monotonic=lambda: clock[0])
    assert clock[0] == 1.0  # not 120 s (nor 3 x 120 s of retries)
    assert first.status == "partial" and "time budget" in (first.stats.budget_stop or "")
    assert requested == [BASE + "/catalog", BASE + "/busy.pdf"]
    assert [t["url"] for t in frontier(engine, ref.id)["pending"]] == [
        BASE + "/ok.pdf",
        BASE + "/busy.pdf",
    ]
    second = visit(engine, ref, settings, client(), budget=budget, monotonic=lambda: clock[0])
    assert clock[0] == 2.0 and second.stats.documents_new == 1


# -- the cursor survives untrusted labels, and its values stay out of the logs -----------

MARKER = "synthetic-fixture-marker"


def labelled_site() -> FixtureClient:
    links = (
        f'<a href="/one.pdf">one</a><a href="/two.pdf?opaque={MARKER}">untrusted\x00label\x07</a>'
    )
    return FixtureClient(
        {
            BASE + "/catalog": (links, "text/html"),
            BASE + "/one.pdf": (make_pdf("One"), "application/pdf"),
            f"{BASE}/two.pdf?opaque={MARKER}": (make_pdf("Two"), "application/pdf"),
        }
    )


def test_an_untrusted_link_label_is_normalized_before_it_reaches_the_cursor(
    engine: Engine, settings: Settings
) -> None:
    ref = add_source(engine, "nul-label", BASE + "/catalog")
    client = labelled_site()
    budget = VisitBudget(seconds=None, new_documents=1, pages=None)
    first = visit(engine, ref, settings, client, budget=budget)
    assert first.status == "partial" and "new-document budget" in (first.error or "")
    [task] = frontier(engine, ref.id)["pending"]
    assert task["url"] == f"{BASE}/two.pdf?opaque={MARKER}" and task["text"] == "untrustedlabel"
    second = visit(engine, ref, settings, client, budget=budget)
    assert second.status == "ok" and second.stats.documents_new == 1
    with Session(engine) as s:
        doc = s.scalar(select(Document).where(Document.url == f"{BASE}/two.pdf?opaque={MARKER}"))
        assert doc is not None and doc.meta["link_text"] == "untrustedlabel"


def test_a_cursor_the_database_rejects_stays_out_of_the_log_and_the_error(
    engine: Engine,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Should a value PostgreSQL rejects still reach the cursor, neither the statement's
    parameters nor PostgreSQL's quote of the JSON (cursor URLs, credentials) is logged."""
    import mi.collectors.web as web_mod

    def poisoned(state):
        # A NUL right behind the marked URL: PostgreSQL rejects the JSON and quotes the ~50
        # characters before the bad escape, i.e. the URL (``raising=False``: the pre-fix code
        # has no sanitizer to replace, and there the NUL label itself does the same).
        pending = [
            {**task, "url": task["url"] + "\x00"} if MARKER in task["url"] else task
            for task in state["pending"]
        ]
        return {**state, "pending": pending}

    monkeypatch.setattr(web_mod, "_jsonb_safe", poisoned, raising=False)
    ref = add_source(engine, "rejected", BASE + "/catalog")
    budget = VisitBudget(seconds=None, new_documents=1, pages=None)
    with caplog.at_level("DEBUG"):
        result = visit(engine, ref, settings, labelled_site(), budget=budget)
    assert result.status == "error" and "resume cursor" in (result.error or "")
    for text in (result.error or "", caplog.text):
        assert "fixture-marker" not in text and "opaque=" not in text
    assert "visit of rejected failed" in caplog.text  # the failure itself is still logged
    with Session(engine) as s:  # the document stored before the checkpoint stays
        assert s.scalar(select(Document).where(Document.source_id == ref.id)) is not None


# -- a night-window cutoff while the cursor is saved -------------------------------------


def interrupt_first_save(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    real = WebCollector._save_frontier
    calls: list[str | None] = []

    def save(self, **kwargs):
        calls.append(kwargs.get("interrupted"))
        if len(calls) == 1:
            raise WindowExpired()
        return real(self, **kwargs)

    monkeypatch.setattr(WebCollector, "_save_frontier", save)
    return calls


def test_a_window_cutoff_while_the_cursor_is_saved_still_checkpoints_it(
    engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = interrupt_first_save(monkeypatch)
    ref = add_source(engine, "cut-save", BASE + "/catalog")
    budget = VisitBudget(seconds=None, new_documents=1, pages=None)
    with pytest.raises(WindowExpired):
        visit(engine, ref, settings, deep_site(2), budget=budget)
    assert calls == [None, "window"]  # saved again in the reserved recovery time
    with Session(engine) as s:
        assert len(list(s.scalars(select(Document).where(Document.source_id == ref.id)))) == 1
    assert [t["url"] for t in frontier(engine, ref.id)["pending"]] == [BASE + "/1.pdf"]


def test_a_window_cutoff_while_a_finished_cycle_is_saved_keeps_its_root_validators(
    engine: Engine, site: Site, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.page("/cat/", "/f/0.pdf", etag='"cat-1"')
    site.add("/f/0.pdf", make_pdf("Doc 0"), content_type="application/pdf")
    ref = add_source(engine, "cut-root", site.url("/cat/"))
    calls = interrupt_first_save(monkeypatch)
    with pytest.raises(WindowExpired):
        visit(engine, ref, settings, None, budget=PAGES_ONLY)
    assert calls == [None, "window"] and frontier(engine, ref.id)["pending"] == []
    quiet = visit(engine, ref, settings, None, budget=PAGES_ONLY)
    assert quiet.status == "ok" and quiet.stats.not_modified == 1 and quiet.stats.pages_fetched == 1


def test_a_window_cutoff_while_a_page_schedules_its_links_loses_none_of_them(
    engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = WebCollector._schedule_document
    scheduled: list[str] = []

    def cut_once(self, link, **kwargs):
        scheduled.append(link.url)
        if len(scheduled) == 2:  # the window closes halfway through the catalog's links
            raise WindowExpired()
        return real(self, link, **kwargs)

    monkeypatch.setattr(WebCollector, "_schedule_document", cut_once)
    ref = add_source(engine, "cut-links", BASE + "/catalog")
    with pytest.raises(WindowExpired):
        visit(engine, ref, settings, deep_site(4), budget=PAGES_ONLY)
    # the interrupted catalog stays at the head, without the links it had half-scheduled
    assert [t["url"] for t in frontier(engine, ref.id)["pending"]] == [BASE + "/catalog"]
    resumed = deep_site(4)
    result = visit(engine, ref, settings, resumed, budget=PAGES_ONLY)
    assert result.status == "ok" and result.stats.documents_new == 4  # none lost for the cycle


def test_a_window_cutoff_right_after_a_link_is_marked_visited_loses_none_of_them(
    engine: Engine, settings: Settings
) -> None:
    """The window's signal can land between any two steps, also right after a link's key has
    entered the visited set: the checkpoint must not keep that key, which no task would fetch."""
    cut_key = canonical_url(BASE + "/1.pdf")  # the second link of the catalog

    class ClosesAfterSecondLink(set):
        def add(self, key: str) -> None:
            super().add(key)
            if key == cut_key:
                raise WindowExpired()

    class Interrupted(WebCollector):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._visited = ClosesAfterSecondLink()

    ref = add_source(engine, "cut-visited", BASE + "/catalog")
    with pytest.raises(WindowExpired):
        Interrupted(engine, ref, BlobStore(settings), client=deep_site(3), budget=PAGES_ONLY).run()
    saved = frontier(engine, ref.id)
    assert [t["url"] for t in saved["pending"]] == [BASE + "/catalog"]
    assert saved["visited"] == [canonical_url(BASE + "/catalog")]  # neither link stays marked
    result = visit(engine, ref, settings, deep_site(3), budget=PAGES_ONLY)
    assert result.status == "ok" and result.stats.documents_new == 3  # none lost for the cycle


# -- a dead pagination page cannot strand the pages after it -----------------------------


def test_a_dead_pagination_page_cannot_strand_the_pages_after_it(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.add("/catalog", '<nav><a href="/page/2">2</a><a href="/page/3">3</a></nav>', etag='"c1"')
    site.add("/page/3", '<a href="/healthy.pdf">report</a>')  # /page/2 is not served: 404
    site.add("/healthy.pdf", make_pdf("Healthy report"), content_type="application/pdf")
    config = {
        "crawl_budget_seconds": 120,
        # only PDFs are crawl links: the nav links are reached through pagination alone
        "extract": {"pagination_selector": "nav a", "link_allow": [r".+\.pdf"]},
    }
    ref = add_source(engine, "dead-page", site.url("/catalog"), config=config)
    first = visit(engine, ref, settings, None, budget=PAGES_ONLY)
    # the dead page is one failed URL; the crawl goes on to the page after it
    assert first.status == "partial" and first.stats.documents_new == 1
    assert "/page/2" in (first.error or "") and "404" in (first.error or "")
    assert site.paths() == ["/catalog", "/page/2", "/page/3", "/healthy.pdf"]
    assert frontier(engine, ref.id)["pending"] == []
    # the next visit starts the next cycle: it gets the whole catalog again (a paginated
    # catalog keeps no ETag, so no 304) and retries the dead page
    second = visit(engine, ref, settings, None, budget=PAGES_ONLY)
    assert second.status == "partial" and len(site.hits("/page/2")) == 2
    assert [hit.status for hit in site.hits("/catalog")] == [200, 200]
    # a dead root is still the whole visit failing
    dead_root = add_source(engine, "dead-root", site.url("/page/2"), config=config)
    failed = visit(engine, dead_root, settings, None, budget=PAGES_ONLY)
    assert failed.status == "error" and (failed.error or "").startswith("catalog ")


# -- an unchanged first page does not hide what later catalog pages gained ---------------

PAGINATED = {
    "crawl_budget_seconds": 120,
    # only PDFs are crawl links: page 2 is reached through pagination alone
    "extract": {"pagination_selector": "nav a", "link_allow": [r".+\.pdf"]},
}


@pytest.mark.parametrize("mode", ["recovered", "scheduled"])
def test_an_unchanged_first_page_still_reaches_what_page_two_gained(
    engine: Engine, site: Site, settings: Settings, mode: str
) -> None:
    """Later catalog pages change on their own: page 2 gains a PDF while the first page keeps
    its ETag. After a completed cycle, that unchanged first page must not end the next cycle
    with a 304 before page 2 is read; the documents keep their conditional GETs."""
    site.add("/catalog", '<nav><a href="/page/2">2</a></nav>', etag='"catalog-v1"')
    site.page("/page/2", "/one.pdf")
    site.add("/one.pdf", make_pdf("One"), content_type="application/pdf", etag='"one"')
    site.add("/two.pdf", make_pdf("Two"), content_type="application/pdf", etag='"two"')
    budget = VisitBudget() if mode == "scheduled" else None
    ref = add_source(engine, f"paginated-{mode}", site.url("/catalog"), config=PAGINATED)
    first = visit(engine, ref, settings, None, budget=budget)
    assert (first.status, first.stats.documents_new) == ("ok", 1)
    assert frontier(engine, ref.id) == {"pending": [], "visited": [], "root": None, "clean": True}

    site.page("/page/2", "/one.pdf", "/two.pdf")  # page 2 gains a PDF; the first page does not
    second = visit(engine, ref, settings, None, budget=budget)
    assert (second.status, second.error, second.stats.budget_stop) == ("ok", None, None)
    s = second.stats
    assert (s.pages_fetched, s.not_modified, s.documents_seen, s.documents_new) == (4, 1, 2, 1)
    # both catalog pages are read in full; the known PDF is a conditional GET (304)
    assert [(hit.path, hit.status) for hit in site.hits()] == [
        ("/catalog", 200),
        ("/page/2", 200),
        ("/one.pdf", 200),
        ("/catalog", 200),
        ("/page/2", 200),
        ("/one.pdf", 304),
        ("/two.pdf", 200),
    ]
    assert "if-none-match" not in site.hits("/catalog")[-1].headers
    assert frontier(engine, ref.id)["pending"] == []
    with Session(engine) as db:
        coverage = db.get(SourceCoverage, ref.id)
        assert coverage is not None and (coverage.last_status, coverage.runs) == ("ok", 2)
        assert (coverage.last_pages_fetched, coverage.last_not_modified) == (4, 1)
        assert (coverage.last_documents_new, coverage.total_documents_new) == (1, 2)
        # only the documents keep validators; no catalog page has any to answer 304 with
        assert sorted(
            (row.url_key, row.etag)
            for row in db.scalars(select(FetchState).where(FetchState.source_id == ref.id))
        ) == [
            (canonical_url(site.url("/one.pdf")), '"one"'),
            (canonical_url(site.url("/two.pdf")), '"two"'),
        ]

    quiet = visit(engine, ref, settings, None, budget=budget)  # nothing new: every PDF is a 304
    assert (quiet.status, quiet.stats.documents_new, quiet.stats.not_modified) == ("ok", 0, 2)
    assert [(hit.path, hit.status) for hit in site.hits()[7:]] == [
        ("/catalog", 200),
        ("/page/2", 200),
        ("/one.pdf", 304),
        ("/two.pdf", 304),
    ]


def test_a_stored_root_etag_cannot_end_a_paginated_catalogs_cycle(
    engine: Engine, site: Site, settings: Settings
) -> None:
    """A root ETag on record (the collector used to save a completed cycle's root validators
    for paginated catalogs too) must not answer the first page with a 304: it is read in full,
    so the pages after it are found."""
    site.add("/catalog", '<nav><a href="/page/2">2</a></nav>', etag='"catalog-v1"')
    site.page("/page/2", "/new.pdf")
    site.add("/new.pdf", make_pdf("New"), content_type="application/pdf")
    ref = add_source(engine, "paginated-stored", site.url("/catalog"), config=PAGINATED)
    with Session(engine) as s, s.begin():  # the root's validators, under the current config
        s.add(
            FetchState(
                source_id=ref.id,
                url_key=canonical_url(site.url("/catalog")),
                etag='"catalog-v1"',
                config_sha=ref.crawl_config().fingerprint(ref.url),
                last_status_code=200,
                last_fetched_at=datetime.now(UTC),
            )
        )
    result = visit(engine, ref, settings, None, budget=VisitBudget())
    assert (result.status, result.stats.documents_new) == ("ok", 1)
    assert [(hit.path, hit.status) for hit in site.hits()] == [
        ("/catalog", 200),
        ("/page/2", 200),
        ("/new.pdf", 200),
    ]


# -- an unchanged recovery catalog does not hide what the pages it links gained ----------

RECOVERY = {"crawl_budget_seconds": 120}


def recovery_catalog(site: Site, root: str) -> None:
    """The source's catalog, an HTML page or a sitemap URL set, with an ETag that never
    changes; it links one report page."""
    if root == "urlset":
        site.add(
            "/catalog",
            f"<urlset><url><loc>{site.url('/reports/latest')}</loc></url></urlset>",
            content_type="application/xml",
            etag='"catalog-v1"',
        )
    else:
        site.page("/catalog", "/reports/latest", etag='"catalog-v1"')


@pytest.mark.parametrize("mode", ["recovered", "scheduled"])
@pytest.mark.parametrize("root", ["html", "urlset"])
def test_an_unchanged_recovery_catalog_still_reaches_what_its_report_page_gained(
    engine: Engine, site: Site, settings: Settings, root: str, mode: str
) -> None:
    """The report page a recovery crawl's catalog links gains a PDF while the catalog keeps its
    ETag. After a completed cycle, the unchanged catalog must not end the next cycle with a 304
    before that page is read: as before Q10a, every cycle reads the catalog and the report page
    in full, and the documents keep their conditional GETs. ``recovered`` is a direct visit,
    ``scheduled`` a scheduled job run by the worker."""
    recovery_catalog(site, root)
    site.page("/reports/latest", "/one.pdf")
    site.add("/one.pdf", make_pdf("One"), content_type="application/pdf", etag='"one"')
    site.add("/two.pdf", make_pdf("Two"), content_type="application/pdf", etag='"two"')
    ref = add_source(engine, f"recovery-{root}-{mode}", site.url("/catalog"), config=RECOVERY)
    days = iter([DAY, date(2026, 11, 20), date(2026, 11, 21)])

    def crawl():
        if mode == "recovered":
            return visit(engine, ref, settings, None)
        assert schedule_day(engine, next(days), enabled_kinds={"web"}).enqueued == [ref.slug]
        [result] = work(engine, settings=settings, kinds=["collect.web"]).results
        return result

    first = crawl()
    assert (first.status, first.stats.documents_new) == ("ok", 1)
    assert frontier(engine, ref.id)["pending"] == []  # the crawl cycle completed

    site.page("/reports/latest", "/one.pdf", "/two.pdf")  # gains a PDF; the catalog does not
    second = crawl()
    assert (second.status, second.error, second.stats.budget_stop) == ("ok", None, None)
    s = second.stats
    assert (s.pages_fetched, s.not_modified, s.documents_seen, s.documents_new) == (4, 1, 2, 1)
    # the catalog and the report page are read in full; the known PDF is a conditional GET
    assert [(hit.path, hit.status) for hit in site.hits()] == [
        ("/catalog", 200),
        ("/reports/latest", 200),
        ("/one.pdf", 200),
        ("/catalog", 200),
        ("/reports/latest", 200),
        ("/one.pdf", 304),
        ("/two.pdf", 200),
    ]
    assert "if-none-match" not in site.hits("/catalog")[-1].headers
    assert frontier(engine, ref.id)["pending"] == []
    with Session(engine) as db:
        coverage = db.get(SourceCoverage, ref.id)
        assert coverage is not None and (coverage.last_status, coverage.runs) == ("ok", 2)
        assert (coverage.last_pages_fetched, coverage.last_not_modified) == (4, 1)
        assert (coverage.last_documents_new, coverage.total_documents_new) == (1, 2)
        # only the documents keep validators; neither page has any to answer 304 with
        assert sorted(
            (row.url_key, row.etag)
            for row in db.scalars(select(FetchState).where(FetchState.source_id == ref.id))
        ) == [
            (canonical_url(site.url("/one.pdf")), '"one"'),
            (canonical_url(site.url("/two.pdf")), '"two"'),
        ]

    quiet = crawl()  # nothing new: both pages are read again, every PDF is a 304
    assert (quiet.status, quiet.stats.documents_new, quiet.stats.not_modified) == ("ok", 0, 2)
    assert [(hit.path, hit.status) for hit in site.hits()[7:]] == [
        ("/catalog", 200),
        ("/reports/latest", 200),
        ("/one.pdf", 304),
        ("/two.pdf", 304),
    ]


@pytest.mark.parametrize("root", ["html", "urlset"])
def test_a_stored_catalog_etag_cannot_end_a_recovery_crawls_cycle(
    engine: Engine, site: Site, settings: Settings, root: str
) -> None:
    """A catalog ETag on record (the collector used to save a completed recovery cycle's root
    validators) must not answer the catalog with a 304: it is read in full, so the report page
    it links and the PDF that page gained are read too."""
    recovery_catalog(site, root)
    site.page("/reports/latest", "/new.pdf")
    site.add("/new.pdf", make_pdf("New"), content_type="application/pdf")
    ref = add_source(engine, f"recovery-stored-{root}", site.url("/catalog"), config=RECOVERY)
    with Session(engine) as s, s.begin():  # the catalog's validators, under the current config
        s.add(
            FetchState(
                source_id=ref.id,
                url_key=canonical_url(site.url("/catalog")),
                etag='"catalog-v1"',
                config_sha=ref.crawl_config().fingerprint(ref.url),
                last_status_code=200,
                last_fetched_at=datetime.now(UTC),
            )
        )
    result = visit(engine, ref, settings, None, budget=VisitBudget())
    assert (result.status, result.stats.documents_new) == ("ok", 1)
    assert [(hit.path, hit.status) for hit in site.hits()] == [
        ("/catalog", 200),
        ("/reports/latest", 200),
        ("/new.pdf", 200),
    ]


def test_a_rolling_document_at_a_recovery_sources_url_stays_a_conditional_get(
    engine: Engine, site: Site, settings: Settings
) -> None:
    """Only the catalog of a recovery crawl is read in full every cycle: a document served at
    the source URL itself keeps its validators, so an unchanged one is a 304."""
    site.add("/outlook.pdf", make_pdf("Outlook"), content_type="application/pdf", etag='"v1"')
    ref = add_source(engine, "recovery-rolling", site.url("/outlook.pdf"), config=RECOVERY)
    first = visit(engine, ref, settings, None)
    assert (first.status, first.stats.documents_new) == ("ok", 1)
    second = visit(engine, ref, settings, None)
    s = second.stats
    assert (second.status, s.not_modified, s.documents_seen, s.documents_new) == ("ok", 1, 1, 0)
    assert [hit.status for hit in site.hits("/outlook.pdf")] == [200, 304]
    assert site.hits("/outlook.pdf")[-1].headers.get("if-none-match") == '"v1"'


# -- an unchanged sitemap index does not hide what its children gained -------------------


@pytest.mark.parametrize("mode", ["recovered", "scheduled", "unbounded"])
def test_an_unchanged_sitemap_index_still_walks_its_children(
    engine: Engine, site: Site, settings: Settings, mode: str
) -> None:
    child = site.url("/posts.xml")
    site.add(
        "/sitemap.xml",
        f"<sitemapindex><sitemap><loc>{child}</loc></sitemap></sitemapindex>",
        content_type="application/xml",
        etag='"index-v1"',
    )

    def listed(*paths: str) -> None:
        locs = "".join(f"<url><loc>{site.url(p)}</loc></url>" for p in paths)
        site.add(
            "/posts.xml",
            f"<urlset>{locs}</urlset>",
            content_type="application/xml",
            etag=f'"posts-{len(paths)}"',
        )

    listed("/one.pdf")
    site.add("/one.pdf", make_pdf("One"), content_type="application/pdf")
    site.add("/two.pdf", make_pdf("Two"), content_type="application/pdf")
    config = {"crawl_budget_seconds": 120} if mode == "recovered" else {}
    budget = VisitBudget() if mode == "scheduled" else None
    ref = add_source(engine, f"index-{mode}", site.url("/sitemap.xml"), config=config)
    first = visit(engine, ref, settings, None, budget=budget)
    assert first.status == "ok" and first.stats.documents_new == 1
    listed("/one.pdf", "/two.pdf")  # a child sitemap gains a PDF; the index is unchanged
    second = visit(engine, ref, settings, None, budget=budget)
    assert second.status == "ok" and second.stats.documents_new == 1
    assert [hit.status for hit in site.hits("/sitemap.xml")] == [200, 200]  # never a stale 304


def test_the_upgrade_clears_validators_a_sitemap_index_kept_before_q10a(
    engine: Engine, site: Site, settings: Settings
) -> None:
    """Before Q10a every clean unbounded visit stored a sitemap index's validators, and the
    crawl config fingerprint did not change since: migration 0018 clears them, so the first
    visit after the upgrade walks the children instead of stopping at the index's 304."""
    index = site.url("/sitemap.xml")
    site.add(
        "/sitemap.xml",
        f"<sitemapindex><sitemap><loc>{site.url('/posts.xml')}</loc></sitemap></sitemapindex>",
        content_type="application/xml",
        etag='"index-v1"',
    )
    site.add(
        "/posts.xml",
        f"<urlset><url><loc>{site.url('/new.pdf')}</loc></url></urlset>",
        content_type="application/xml",
    )
    site.add("/new.pdf", make_pdf("New child document"), content_type="application/pdf")
    ref = add_source(engine, "legacy-index", index)
    dsn = engine.url.render_as_string(hide_password=False)
    migrate.downgrade(dsn, "0017")
    try:  # what a visit on main left behind: the index root's validators, current config
        with Session(engine) as s, s.begin():
            s.add(
                FetchState(
                    source_id=ref.id,
                    url_key=canonical_url(index),
                    etag='"index-v1"',
                    config_sha=ref.crawl_config().fingerprint(ref.url),
                    last_status_code=200,
                    last_fetched_at=datetime.now(UTC),
                )
            )
    finally:
        migrate.upgrade(dsn)
    result = visit(engine, ref, settings, None, budget=VisitBudget())
    assert result.status == "ok" and result.stats.documents_new == 1
    assert site.paths() == ["/sitemap.xml", "/posts.xml", "/new.pdf"]
    assert [hit.status for hit in site.hits("/sitemap.xml")] == [200]
