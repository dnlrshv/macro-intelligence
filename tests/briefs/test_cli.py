from typer.main import get_command
from typer.testing import CliRunner

from mi.cli import app


def test_brief_watchlist_and_thesis_commands_are_registered():
    commands = get_command(app).commands
    assert {"brief", "watchlist", "thesis"} <= set(commands)
    assert commands["brief"].callback is not None


def test_watchlist_and_thesis_crud_commands_are_registered():
    commands = get_command(app).commands
    assert {"add", "list", "rm"} <= set(commands["watchlist"].commands)
    assert {"add", "list", "close"} <= set(commands["thesis"].commands)
    thesis_help = CliRunner().invoke(app, ["thesis", "add", "--help"])
    assert thesis_help.exit_code == 0
    assert "--target" in thesis_help.output and "--direction" in thesis_help.output


def test_brief_command_exposes_topic_watchlist_delta_and_json_modes():
    result = CliRunner().invoke(app, ["brief", "--help"])
    assert result.exit_code == 0
    assert "--watchlist" in result.output
    assert "--since-last" in result.output
    assert "--format" in result.output


def test_brief_cli_syntax_with_topic_and_flags():
    runner = CliRunner()
    # Running `mi brief "Switzerland" --since-last` must not fail with "No such command '--since-last'"
    result = runner.invoke(app, ["brief", "Switzerland", "--since-last"])
    assert "No such command '--since-last'" not in result.output
    assert "set MI_OWNER_ID or pass --owner" in result.output

    # Running with options in arbitrary order should parse options properly
    result_opts = runner.invoke(
        app,
        ["brief", "Switzerland", "--since-last", "--format", "json", "--owner", "alice", "--help"],
    )
    assert result_opts.exit_code == 0
    assert "Create a cited brief for TOPIC" in result_opts.output
