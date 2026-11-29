import json

from typer.testing import CliRunner

from mi.backfill.cli import backfill_app


class EngineStub:
    disposed = False

    def dispose(self):
        self.disposed = True


def test_anchor_cli_selects_verified_documents_and_passes_host_limits(monkeypatch):
    from mi.backfill import anchors, cli

    engine = EngineStub()
    calls = []
    monkeypatch.setattr(cli, "_engine", lambda: engine)
    monkeypatch.setattr(
        anchors, "import_anchors", lambda db, **kwargs: calls.append((db, kwargs)) or []
    )
    result = CliRunner().invoke(
        backfill_app, ["anchors", "--source", "snb", "--limit", "1", "--host-delay", "www.snb.ch=5"]
    )
    assert result.exit_code == 0, result.output
    [(db, kwargs)] = calls
    assert db is engine and engine.disposed
    assert [entry.source for entry in kwargs["anchors"]] == ["snb"]
    assert kwargs["host_delays"] == {"www.snb.ch": 5.0}


def test_anchor_cli_rejects_invalid_host_limits_before_opening_db(monkeypatch):
    from mi.backfill import cli

    monkeypatch.setattr(cli, "_engine", lambda: (_ for _ in ()).throw(AssertionError("DB opened")))
    for delay in ("host=0", "host=nan", "host=inf", "host", "=3"):
        result = CliRunner().invoke(backfill_app, ["anchors", "--host-delay", delay])
        assert result.exit_code == 2 and "error:" in result.output


def test_coverage_cli_returns_read_only_json(monkeypatch):
    from mi.backfill import cli, coverage

    engine = EngineStub()
    monkeypatch.setattr(cli, "_engine", lambda: engine)
    monkeypatch.setattr(
        coverage, "coverage_report", lambda db: {"documents": 0, "coverage": [], "seeds": []}
    )
    result = CliRunner().invoke(backfill_app, ["coverage"])
    assert result.exit_code == 0 and engine.disposed
    assert json.loads(result.output) == {"documents": 0, "coverage": [], "seeds": []}
