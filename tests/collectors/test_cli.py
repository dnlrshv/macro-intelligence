"""``mi collect ...`` through the Typer app."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import get_settings
from mi.db.models import Document, Source

from .conftest import Site, add_source, make_pdf

runner = CliRunner()
DATA = Path(__file__).parent / "data"


def test_collect_help_lists_the_commands() -> None:
    result = runner.invoke(app, ["collect", "--help"])
    assert result.exit_code == 0
    for command in (
        "web",
        "rss",
        "sync-rss",
        "schedule",
        "work",
        "import-sources",
        "coverage",
        "email",
        "login",
        "import-session",
        "telegram",
        "telegram-login",
        "edisclosure",
        "score-disclosures",
        "diagnose-edisclosure",
        "probe-sessions",
    ):
        assert command in result.output
    web_help = runner.invoke(app, ["collect", "web", "--help"])
    assert "--source" in web_help.output


def test_collectors_preserve_the_shared_cli_commands() -> None:
    """RSS, Telegram and e-disclosure coexist with the shared collection/DB commands."""
    assert len([group for group in app.registered_groups if group.name == "collect"]) == 1
    top = runner.invoke(app, ["--help"])
    assert top.exit_code == 0, top.output
    for command in ("db", "import", "health", "collect", "ops", "version"):
        assert command in top.output
    for path in (
        ["db", "upgrade"],
        ["db", "current"],
        ["db", "export"],
        ["import", "jsonl"],
        ["import", "legacy"],
        ["import", "news-unified"],
        ["ops"],
        ["health"],
        ["version"],
        *[
            ["collect", name]
            for name in (
                "web",
                "rss",
                "sync-rss",
                "schedule",
                "work",
                "import-sources",
                "coverage",
                "email",
                "login",
                "import-session",
                "telegram",
                "telegram-login",
                "edisclosure",
                "score-disclosures",
                "diagnose-edisclosure",
            )
        ],
    ):
        result = runner.invoke(app, [*path, "--help"])
        assert result.exit_code == 0, (path, result.output)


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, data_root: Path, scratch_dsn: str) -> None:
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    get_settings.cache_clear()


@pytest.mark.db
def test_collect_web_source_end_to_end(engine: Engine, site: Site, cli_env: None) -> None:
    site.page("/cat/", "/files/a.pdf")
    site.add("/files/a.pdf", make_pdf("CLI report"), content_type="application/pdf")
    add_source(engine, "clisrc", site.url("/cat/"))
    add_source(engine, "other", site.url("/cat/"))
    result = runner.invoke(app, ["collect", "web", "--source", "clisrc"])
    assert result.exit_code == 0, result.output
    assert "clisrc: ok new=1" in result.output and "visited 1 source(s), 0 failed" in result.output
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(Document)) == 1


@pytest.mark.db
def test_collect_web_without_source_visits_every_enabled_source(
    engine: Engine, site: Site, cli_env: None
) -> None:
    site.page("/cat/", "/files/a.pdf")
    site.add("/files/a.pdf", make_pdf("CLI all"), content_type="application/pdf")
    add_source(engine, "one", site.url("/cat/"))
    add_source(engine, "two", site.url("/cat/"))
    add_source(engine, "off", site.url("/cat/"), enabled=False)
    result = runner.invoke(app, ["collect", "web"])
    assert result.exit_code == 0, result.output
    assert "visited 2 source(s)" in result.output and "off:" not in result.output


@pytest.mark.db
def test_collect_web_exit_codes(engine: Engine, site: Site, cli_env: None) -> None:
    site.add("/down/", "x", status=500)
    add_source(engine, "down", site.url("/down/"))
    failed = runner.invoke(app, ["collect", "web", "--source", "down"])
    assert failed.exit_code == 1 and "down: error" in failed.output
    unknown = runner.invoke(app, ["collect", "web", "--source", "missing"])
    assert unknown.exit_code == 2 and "missing" in unknown.output


@pytest.mark.db
def test_collect_web_output_and_coverage_never_show_url_credentials(
    engine: Engine, site: Site, cli_env: None
) -> None:
    from mi.db.models import SourceCoverage

    site.add("/private/", "x", status=404)
    url = site.url("/private/").replace("http://", "http://reader:SYNTHETIC-PASSWORD@")
    ref = add_source(engine, "userinfo", url)
    result = runner.invoke(app, ["collect", "web", "--source", "userinfo"])
    assert result.exit_code == 1 and "userinfo: error" in result.output
    assert "404" in result.output and "SYNTHETIC-PASSWORD" not in result.output
    with Session(engine) as session:
        coverage = session.get(SourceCoverage, ref.id)
        assert coverage is not None and "SYNTHETIC-PASSWORD" not in (coverage.last_error or "")
    listing = runner.invoke(app, ["collect", "coverage"])
    assert "SYNTHETIC-PASSWORD" not in listing.output


@pytest.mark.db
def test_collect_web_output_never_shows_ipv6_url_credentials(engine: Engine, cli_env: None) -> None:
    from mi.db.models import SourceCoverage

    url = "http://reader:SYNTHETIC-PASSWORD@[::1]:1/feed?api_key=SYNTHETIC-IPV6-KEY"
    ref = add_source(engine, "ipv6", url, config={"request_timeout_seconds": 2})
    result = runner.invoke(app, ["collect", "web", "--source", "ipv6"])
    assert result.exit_code == 1 and "ipv6: error" in result.output and "[::1]" in result.output
    for secret in ("SYNTHETIC-PASSWORD", "SYNTHETIC-IPV6-KEY"):
        assert secret not in result.output
    with Session(engine) as session:
        coverage = session.get(SourceCoverage, ref.id)
        assert coverage is not None and "SYNTHETIC-IPV6-KEY" not in (coverage.last_error or "")


@pytest.mark.db
def test_collect_web_refuses_an_unsafe_data_root(
    engine: Engine, site: Site, monkeypatch: pytest.MonkeyPatch, scratch_dsn: str, tmp_path: Path
) -> None:
    site.page("/cat/")
    add_source(engine, "guard", site.url("/cat/"))
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "unmounted"))
    monkeypatch.delenv("MI_ALLOW_ANY_DATA_ROOT", raising=False)
    get_settings.cache_clear()
    result = runner.invoke(app, ["collect", "web", "--source", "guard"])
    assert result.exit_code == 2 and "data root refused" in result.output
    assert site.requests == [] and not (tmp_path / "unmounted").exists()
    get_settings.cache_clear()


def test_collect_web_requires_a_database(monkeypatch: pytest.MonkeyPatch, data_root: Path) -> None:
    monkeypatch.delenv("MI_PG_DSN", raising=False)
    get_settings.cache_clear()
    result = runner.invoke(app, ["collect", "web"])
    assert result.exit_code == 2 and "MI_PG_DSN" in result.output


@pytest.mark.db
def test_schedule_work_and_coverage_commands(engine: Engine, site: Site, cli_env: None) -> None:
    site.page("/cat/", "/files/a.pdf")
    site.add("/files/a.pdf", make_pdf("CLI sched"), content_type="application/pdf")
    add_source(engine, "sched", site.url("/cat/"), region_tags=["russia"])
    first = runner.invoke(app, ["collect", "schedule", "--day", "2026-10-28"])
    assert first.exit_code == 0 and "enqueued 1" in first.output
    again = runner.invoke(app, ["collect", "schedule", "--day", "2026-10-28"])
    assert "enqueued 0, already queued 1" in again.output
    assert runner.invoke(app, ["collect", "schedule", "--day", "nonsense"]).exit_code == 2
    ran = runner.invoke(app, ["collect", "work"])
    assert ran.exit_code == 0 and "ran 1 job(s), 0 failed" in ran.output
    cov = runner.invoke(app, ["collect", "coverage"])
    assert "sched: ok" in cov.output and "new=1/1" in cov.output
    by_region = runner.invoke(app, ["collect", "coverage", "--by", "region"])
    assert "russia: sources=1 visited=1 new=1" in by_region.output
    assert runner.invoke(app, ["collect", "coverage", "--by", "bogus"]).exit_code == 2


@pytest.mark.db
def test_schedule_and_work_cli_kind_flags(engine: Engine, site: Site, cli_env: None) -> None:
    site.add("/files/r.pdf", make_pdf("CLI rss"), content_type="application/pdf")
    site.add(
        "/rss.xml",
        f'<?xml version="1.0"?><rss version="2.0"><channel>'
        f"<item><link>{site.url('/files/r.pdf')}</link></item></channel></rss>",
        content_type="application/rss+xml",
    )
    add_source(engine, "web_cli", site.url("/files/r.pdf"), source_type="web")
    add_source(engine, "rss_cli", site.url("/rss.xml"), source_type="rss")

    rss_sched = runner.invoke(app, ["collect", "schedule", "--day", "2026-10-29", "--kind", "rss"])
    assert rss_sched.exit_code == 0, rss_sched.output
    assert "enqueued 1, already queued 0, unsupported 1" in rss_sched.output

    rss_work = runner.invoke(app, ["collect", "work", "--kind", "rss"])
    assert rss_work.exit_code == 0, rss_work.output
    assert "ran 1 job(s), 0 failed" in rss_work.output

    bad_kind = runner.invoke(app, ["collect", "schedule", "--kind", "bogus"])
    assert bad_kind.exit_code == 2 and "unknown collector kind" in bad_kind.output


@pytest.mark.db
def test_import_sources_command(engine: Engine, cli_env: None) -> None:
    result = runner.invoke(
        app,
        [
            "collect",
            "import-sources",
            str(DATA / "registry_sample.yaml"),
            "--tiers",
            str(DATA / "tiers_sample.yaml"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (
        "imported 10 sources (10 new, 0 updated; 1 matched a tier, 2 tier-only stubs)"
        in result.output
    )
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(Source)) == 10


@pytest.mark.parametrize(
    "status,failed,skipped,exit_code", [("skipped", 0, 1, 0), ("error", 1, 0, 1)]
)
def test_work_reports_deferred_and_real_errors(monkeypatch, status, failed, skipped, exit_code):
    from types import SimpleNamespace

    from mi.collectors import scheduler

    monkeypatch.setattr("mi.collectors.cli._engine", lambda: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr(
        scheduler,
        "work",
        lambda *a, **kw: scheduler.WorkResult(results=[SimpleNamespace(status=status)], skipped=[]),
    )
    result = runner.invoke(app, ["collect", "work"])
    assert result.exit_code == exit_code
    assert f"ran 1 job(s), {failed} failed, {skipped} skipped" in result.output
