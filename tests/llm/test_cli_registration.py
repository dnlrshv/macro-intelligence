from pathlib import Path

from llm_fakes import write_routing
from typer.testing import CliRunner

from mi.cli import app


def test_mi_llm_preflight_registered_on_main_cli(fake_bin, data_root, tmp_path: Path) -> None:
    path = write_routing(tmp_path / "r.yaml", {"default": [["claude", "sonnet", "cli"]]})
    result = CliRunner().invoke(app, ["llm", "preflight", "--routing", str(path)])
    assert "claude\tsonnet\tcli\tNOT_CONFIGURED" in result.output


def test_main_commands_preserved_with_llm_registration() -> None:
    from typer.main import get_command

    assert {"version", "db", "import", "collect", "health", "llm"} <= set(get_command(app).commands)
