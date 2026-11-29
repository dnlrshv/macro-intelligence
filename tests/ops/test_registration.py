"""`mi ops` is registered on the top-level CLI."""

from typer.testing import CliRunner

from mi.cli import app


def test_mi_ops_is_registered() -> None:
    result = CliRunner().invoke(app, ["ops", "--help"])
    assert result.exit_code == 0, result.output
    for cmd in ("render", "preflight", "dump", "backup", "verify-dump", "restore-drill",
                "restore", "migrate"):  # fmt: skip
        assert cmd in result.output
