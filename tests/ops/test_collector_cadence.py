"""Rendered daily triggers -> guarded mi-service -> real CLI and scheduler Postgres queue."""

import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.db import migrate
from mi.db.engine import make_engine
from mi.db.models import Job
from mi.ops import OPS_DIR
from mi.ops.config import COLLECTOR_KINDS, parse_config
from mi.ops.render import render
from tests.collectors.conftest import add_source
from tests.ops.conftest import FakeHost, fake_host_config, install_rendered, host1_raw, write_exe
from tests.ops.test_render import load_plist


@pytest.mark.parametrize("explicit", [False, True], ids=["defaults", "host1"])
def test_all_collector_plists_have_window_trigger_and_only_light_have_hourly_polls(
    tmp_path: Path, explicit: bool
) -> None:
    raw = host1_raw()
    if not explicit:
        raw.pop("collectors")
    raw.setdefault("collectors", {})
    for kind in COLLECTOR_KINDS:
        raw["collectors"].setdefault(kind, {})["enabled"] = True
    cfg = parse_config(raw)
    render(cfg, tmp_path / "out", root=tmp_path)
    for kind in COLLECTOR_KINDS:
        plist = load_plist(tmp_path / "out", f"collect-{kind}")
        assert (
            (plist.get("StartInterval") == 3600)
            if kind in {"rss", "telegram"}
            else ("StartInterval" not in plist)
        )
        assert plist["StartCalendarInterval"] == {
            "Hour": int(cfg.window.start[:2]),
            "Minute": int(cfg.window.start[3:]),
        }
        assert "RunAtLoad" not in plist and "KeepAlive" not in plist


@pytest.mark.db
def test_daily_launch_agents_schedule_once_per_utc_day_and_keep_challenges_day_scoped(
    fake_host: FakeHost, new_database
) -> None:
    dsn = new_database()
    migrate.upgrade(dsn)
    engine = make_engine(dsn)
    cfg = fake_host_config(
        fake_host.base,
        fake_host.stub_bin,
        collectors={kind: {"enabled": True, "daytime": "off"} for kind in COLLECTOR_KINDS},
    )
    out = fake_host.base / "cadence-rendered"
    install_rendered(cfg, out)
    # The wrapper is addressed by the actual rendered plist inside the isolated checkout.
    (cfg.repo / "ops").symlink_to(OPS_DIR, target_is_directory=True)
    # Use the real CLI/scheduler/queue. Replace collector execution at its runner seam;
    # this test concerns cadence, and must never contact an upstream source.
    write_exe(
        cfg.mi_bin,
        f"""#!{sys.executable}
import os
from datetime import UTC, datetime
from functools import partial
from mi.collectors import scheduler
from mi.collectors.coverage import VisitOutcome, record_visit
from mi.collectors.web import CollectResult, VisitStats
from mi.db.engine import make_engine
from mi.cli import app
os.environ["MI_PG_DSN"] = os.environ["TEST_PG_DSN"]
instant = datetime.fromisoformat(os.environ["TEST_TIME"]).astimezone(UTC)
class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return instant.astimezone(tz)
scheduler.datetime = Clock
from mi.ops import window
window.utc_now = lambda: instant
scheduler.utc_now = lambda: instant
engine = make_engine()
def run(ref):
    blocked = ref.slug == "daily_web" and instant.day == 14
    status = "blocked" if blocked else "ok"
    error = "bot challenge (datadome)" if blocked else None
    record_visit(engine, ref.id, VisitOutcome(
        status=status, started_at=instant, finished_at=instant, pages_fetched=1,
        not_modified=0, documents_seen=0, documents_new=0, error=error))
    return CollectResult(ref.slug, status, instant, instant, VisitStats(), error)
scheduler.work = partial(scheduler.work, runners={{k: run for k in scheduler.COLLECTOR_KINDS}})
app()
""",
    )
    try:
        for kind in COLLECTOR_KINDS:
            add_source(
                engine,
                f"daily_{kind}",
                f"https://{kind}.example.test/",
                config={"collector_kind": kind},
            )
        # Two local dates within one UTC day, then the following UTC day.
        for instant, count in [
            ("2026-11-14T01:15:00+01:00", 5),
            ("2026-11-14T02:15:00+01:00", 5),
            ("2026-11-15T01:15:00+01:00", 10),
        ]:
            for kind in COLLECTOR_KINDS:
                plist = load_plist(out, f"collect-{kind}")
                assert "StartInterval" not in plist
                assert set(plist["StartCalendarInterval"]) == {"Hour", "Minute"}
                env = fake_host.env(MI_ALLOW_ANY_DATA_ROOT="1", TEST_PG_DSN=dsn, TEST_TIME=instant)
                env.update(plist["EnvironmentVariables"])
                result = subprocess.run(
                    plist["ProgramArguments"], env=env, capture_output=True, text=True
                )
                log = (cfg.log_dir / f"collect-{kind}.log").read_text()
                expected = (
                    1
                    if kind == "web" and count == 5 and "01:15" in instant and "11-14" in instant
                    else 0
                )
                assert result.returncode == expected, result.stderr + log
            with Session(engine) as session:
                jobs = list(session.scalars(select(Job)))
                assert len(jobs) == count
                assert all(j.attempts == 1 for j in jobs)
                assert sum(j.state.value == "blocked" for j in jobs) == 1
                assert all(j.state.value in {"blocked", "done"} for j in jobs)
                assert {j.idempotency_key for j in jobs} == {
                    f"collect.{kind}:daily_{kind}:{day}"
                    for kind in COLLECTOR_KINDS
                    for day in (["2026-11-14"] if count == 5 else ["2026-11-14", "2026-11-15"])
                }
        # The repeated UTC-day wakeup observes both completed and blocked jobs.
        assert "already queued 1" in (cfg.log_dir / "collect-rss.log").read_text()
        assert "blocked 1" in (cfg.log_dir / "collect-web.log").read_text()
    finally:
        engine.dispose()


@pytest.mark.db
def test_rendered_imap_launch_agent_reads_private_config_without_shell_credentials(
    fake_host: FakeHost, new_database
) -> None:
    dsn = new_database()
    migrate.upgrade(dsn)
    engine = make_engine(dsn)
    cfg = fake_host_config(
        fake_host.base, fake_host.stub_bin, collectors={"imap": {"enabled": True}}
    )
    out = fake_host.base / "imap-rendered"
    install_rendered(cfg, out)
    (cfg.repo / "ops").symlink_to(OPS_DIR, target_is_directory=True)
    secret = cfg.data_root / "secrets/imap.env"
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text(
        "MI_IMAP_HOST=imap.example.test\nMI_IMAP_USER=private-user@example.test\n"
        "MI_IMAP_PASSWORD=private-scheduled-imap-password\n"
    )
    secret.chmod(0o600)
    allowlist = cfg.data_root / "config/imap_allowlist.yaml"
    allowlist.parent.mkdir(parents=True, exist_ok=True)
    allowlist.write_text("senders:\n  research@example.test:\n    source: scheduled-inbox\n")
    # Only the mailbox transport is mocked: run rendered plist -> wrapper -> CLI -> default runner.
    write_exe(
        cfg.mi_bin,
        f"""#!{sys.executable}
import os
from unittest.mock import Mock
from mi.cli import app
from mi.collectors.email.imap import ReadOnlyMailbox
from datetime import UTC, datetime
from mi.ops import window
window.utc_now = lambda: datetime(2026, 11, 15, 2, tzinfo=UTC)
os.environ["MI_PG_DSN"] = os.environ["TEST_PG_DSN"]
def open_mailbox(imap, factory=None):
    assert imap.user == "private-user@example.test"
    assert imap.password == "private-scheduled-imap-password"
    assert imap.allowlist_path == __import__("pathlib").Path(os.environ["MI_DATA_ROOT"]) / "config/imap_allowlist.yaml"
    box = Mock()
    box.examine.return_value = 1
    box.uids_from.return_value = []
    return box
ReadOnlyMailbox.open = open_mailbox
app()
""",
    )
    try:
        add_source(
            engine, "scheduled-inbox", None, source_type="email", config={"access_mode": "imap"}
        )
        plist = load_plist(out, "collect-imap")
        env = fake_host.env(MI_ALLOW_ANY_DATA_ROOT="1", TEST_PG_DSN=dsn)
        env.update(plist["EnvironmentVariables"])
        assert not any(k.startswith("MI_IMAP_") for k in env)
        # Re-rendering cannot overwrite the separately provisioned credentials or allowlist.
        install_rendered(cfg, out)
        for rendered in out.rglob("*"):
            if rendered.is_file():
                text = rendered.read_text()
                assert "private-scheduled-imap-password" not in text
                assert "private-user@example.test" not in text
        result = subprocess.run(plist["ProgramArguments"], env=env, capture_output=True, text=True)
        log = (cfg.log_dir / "collect-imap.log").read_text()
        assert result.returncode == 0, result.stderr + log
        with Session(engine) as session:
            from mi.db.models import SourceCoverage

            [job] = session.scalars(select(Job)).all()
            assert job.kind == "collect.imap" and job.state.value == "done"
            [cov] = session.scalars(select(SourceCoverage)).all()
            assert cov.last_status == "ok" and cov.last_error is None
        assert "private-scheduled-imap-password" not in log
        assert "private-user@example.test" not in log
    finally:
        engine.dispose()
