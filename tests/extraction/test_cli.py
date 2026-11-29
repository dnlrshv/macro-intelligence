import json

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.db.models import Job
from mi.extraction import pipeline
from mi.llm.router import Routing

runner = CliRunner()


def test_cli_registration_limit_and_window_validation():
    result = runner.invoke(app, ["extract", "--help"])
    assert result.exit_code == 0 and "triage" in result.output and "forecasts" in result.output
    for args in (["triage", "--limit", "0"], ["forecasts", "--window-days", "-1"]):
        assert runner.invoke(app, ["extract", *args]).exit_code == 2
    for stage in ("triage", "forecasts"):
        help_result = runner.invoke(app, ["extract", stage, "--help"])
        assert help_result.exit_code == 0 and "--spare-quota" in help_result.output


def test_default_routes_use_different_models_for_cheap_triage_and_strong_extraction():
    routing = Routing.load()
    assert routing.route("triage")[0].model == "gpt-6-luna"
    assert routing.route("extraction")[0].model == "gpt-6.1-sol"


@pytest.mark.db
def test_cli_runs_queue_jobs_and_honors_limit(engine, corpus, monkeypatch):
    import mi.db.engine

    _, provider = corpus
    monkeypatch.setattr(mi.db.engine, "make_engine", lambda: engine)
    monkeypatch.setattr(pipeline.llm, "Router", lambda: provider)
    for args in (["triage", "--limit", "2"], ["forecasts", "--limit", "1"]):
        result = runner.invoke(app, ["extract", *args])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["completed"] == (2 if args[0] == "triage" else 1)
    with Session(engine) as s:
        jobs = list(s.scalars(select(Job)))
        assert len(jobs) == 3 and all(j.state.value == "done" for j in jobs)
    result = runner.invoke(
        app, ["extract", "forecasts", "--limit", "1", "--reextract", "--window-days", "3"]
    )
    assert result.exit_code == 0 and json.loads(result.output)["completed"] == 1
