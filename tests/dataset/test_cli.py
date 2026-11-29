import json

from typer.testing import CliRunner

from mi.cli import app
from mi.eval.schema import write_eval_set
from tests.dataset.test_export_db import gold, seed

runner = CliRunner()


def test_dataset_export_cli_registration_and_help():
    result = runner.invoke(app, ["dataset", "export", "--help"])
    assert result.exit_code == 0, result.output
    assert "--frozen-gold" in result.output and "--test-fraction" in result.output


def test_dataset_export_cli_real_database(engine, offline_data, monkeypatch):
    seed(engine)
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    from mi.core.settings import get_settings

    get_settings.cache_clear()
    path = offline_data / "eval" / "gold.yaml"
    write_eval_set(gold(), path)
    result = runner.invoke(
        app, ["dataset", "export", "--frozen-gold", "eval/gold.yaml", "--test-fraction", "0.5"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["dataset_id"] and report["directory"].startswith(str(offline_data))


def test_dataset_export_cli_requires_gold_and_reports_invalid_inputs(monkeypatch):
    result = runner.invoke(app, ["dataset", "export"])
    assert result.exit_code == 2 and "--frozen-gold" in result.output
    monkeypatch.delenv("MI_PG_DSN", raising=False)
    result = runner.invoke(app, ["dataset", "export", "--frozen-gold", "missing.yaml"])
    assert result.exit_code == 2 and "MI_PG_DSN is not set" in result.output


def test_dataset_export_cli_disposes_engine_on_failure(monkeypatch):
    from mi.core.settings import get_settings
    from mi.db import engine as db_engine
    from mi.db import export

    class Engine:
        disposed = False

        def dispose(self):
            self.disposed = True

    engine = Engine()
    monkeypatch.setenv("MI_PG_DSN", "postgresql://test@localhost:55433/unused")
    get_settings.cache_clear()
    monkeypatch.setattr(db_engine, "make_engine", lambda _: engine)

    def fail(*args, **kwargs):
        raise ValueError("invalid frozen gold")

    monkeypatch.setattr(export, "export_dataset", fail)
    result = runner.invoke(app, ["dataset", "export", "--frozen-gold", "gold.yaml"])
    assert result.exit_code == 2 and "invalid frozen gold" in result.output
    assert engine.disposed
