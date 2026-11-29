from __future__ import annotations

import json
from dataclasses import replace

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session
from typer.main import get_command
from typer.testing import CliRunner

from mi.cli import app
from mi.db.models import Job, JobAttempt, JobState, LeaderboardCell
from mi.resolution.jobs import enqueue, run_job, work_one
from mi.scoring import DEFAULT_POLICY
from tests.resolution.conftest import forecast, prices, target


@pytest.mark.parametrize("args", [["resolve", "--help"], ["leaderboard", "build", "--help"]])
def test_cli_registers_resolve_and_leaderboard_build(args):
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0 and "--as-of" in result.output


def test_resolution_registration_preserves_main_commands():
    commands = get_command(app).commands
    assert {
        "db",
        "extract",
        "eval",
        "import",
        "collect",
        "health",
        "ops",
        "registry",
        "serve",
        "llm",
        "brief",
        "watchlist",
        "thesis",
        "resolve",
        "leaderboard",
        "version",
    } <= set(commands)
    assert {"api", "mcp", "telegram"} <= set(commands["serve"].commands)
    for args in (["extract", "--help"], ["serve", "telegram", "--help"]):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output


def test_cli_rejects_bad_cutoff_without_touching_database(monkeypatch):
    def forbidden():
        raise AssertionError("database must not be opened")

    monkeypatch.setattr("mi.db.engine.make_engine", forbidden)
    result = CliRunner().invoke(app, ["resolve", "--as-of", "not-a-date"])
    assert result.exit_code == 2 and "--as-of" in result.output


@pytest.mark.db
def test_cli_runs_real_resolution_and_materialization(db, monkeypatch):
    t = target(db)
    forecast(db, t)
    prices(db, t)
    monkeypatch.setattr("mi.db.engine.make_engine", lambda: db)
    disposed = []
    monkeypatch.setattr(db, "dispose", lambda: disposed.append(True), raising=False)
    runner = CliRunner()
    result = runner.invoke(app, ["resolve", "--as-of", "2020-04-02"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["resolved"] == 1
    built = runner.invoke(app, ["leaderboard", "build", "--as-of", "2020-04-02"])
    assert built.exit_code == 0, built.output
    assert json.loads(built.output)["cells"] > 0
    with Session(db) as s:
        assert s.scalar(select(LeaderboardCell)) is not None
    assert len(disposed) == 2


@pytest.mark.db
@pytest.mark.parametrize("kind", ["resolution.resolve", "resolution.leaderboard"])
def test_queued_jobs_are_idempotent_with_generous_attempts_and_audited_completion(db, kind):
    first = enqueue(db, kind, as_of="2020-04-02")
    second = enqueue(db, kind, as_of="2020-04-02")
    assert first.created and not second.created and first.job_id == second.job_id
    with Session(db) as s:
        assert s.get(Job, first.job_id).max_attempts >= 200
    assert work_one(db, kind)
    assert not work_one(db, kind)
    with Session(db) as s:
        job = s.get(Job, first.job_id)
        attempt = s.scalar(select(JobAttempt).where(JobAttempt.job_id == first.job_id))
        assert job.state == JobState.DONE and job.result is not None
        assert attempt.outcome.value == "done"
        assert (attempt.lease_until - attempt.started_at).total_seconds() >= 7 * 3600


@pytest.mark.db
def test_cli_enqueue_uses_job_kind_and_worker_records_failures(db, monkeypatch):
    monkeypatch.setattr("mi.db.engine.make_engine", lambda: db)
    monkeypatch.setattr(db, "dispose", lambda: None, raising=False)
    result = CliRunner().invoke(app, ["resolve", "--as-of", "2020-04-02", "--enqueue"])
    assert result.exit_code == 0 and json.loads(result.output)["created"] is True

    def failure(*args):
        raise RuntimeError("test failure")

    monkeypatch.setattr("mi.resolution.jobs.run_job", failure)
    with pytest.raises(RuntimeError, match="test failure"):
        work_one(db, "resolution.resolve")
    with Session(db) as s:
        job = s.scalar(select(Job).where(Job.kind == "resolution.resolve"))
        assert job.state == JobState.QUEUED and job.attempts == 1
        assert job.last_error == "RuntimeError: resolution job failed"


def test_jobs_reject_unknown_kinds():
    with pytest.raises(ValueError, match="unknown resolution job"):
        run_job(None, "other", {})


@pytest.mark.db
def test_queue_payload_pins_policy_and_versions_have_distinct_idempotency_keys(db):
    other = replace(DEFAULT_POLICY, policy_version="resolution/queued-v2")
    old = enqueue(db, "resolution.leaderboard", as_of="2020-04-02")
    new = enqueue(db, "resolution.leaderboard", as_of="2020-04-02", policy=other)
    assert old.created and new.created and old.job_id != new.job_id
    assert work_one(db, "resolution.leaderboard")
    assert work_one(db, "resolution.leaderboard")
    with Session(db) as s:
        for job_id, policy in [(old.job_id, DEFAULT_POLICY), (new.job_id, other)]:
            job = s.get(Job, job_id)
            assert job.payload["policy"]["policy_version"] == policy.policy_version
            assert job.result["policy_version"] == policy.policy_version
