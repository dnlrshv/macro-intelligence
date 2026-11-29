"""Review 8 regressions: per-call agy policy and preflight before document batches."""

import json
from pathlib import Path

from llm_fakes import SCHEMA, VALID, headless_ok

from mi.llm.providers import AgyCLI


def test_agy_completion_and_probe_leave_user_settings_unchanged(fake_cli, user_home, data_root):
    settings = user_home / ".gemini/antigravity-cli/settings.json"
    settings.parent.mkdir(parents=True)
    original = b'{"permissions":{"allow":["command(*)"]},"trustedWorkspaces":["/" ]}\n'
    settings.write_bytes(original)
    cli = fake_cli("agy", headless_ok(VALID), headless_ok('{"ok":true}'))
    provider = AgyCLI("gemini-test")
    provider.complete("t", "p", SCHEMA)
    assert provider.probe() == "OK"
    assert settings.read_bytes() == original
    assert sorted(p.name for p in settings.parent.iterdir()) == ["settings.json"]
    configs = []
    for call in cli.calls:
        assert call["env"]["HOME"] == str(user_home)
        argv = call["argv"]
        config = Path(argv[argv.index("--gemini_dir") + 1])
        assert config.is_relative_to(data_root)
        assert not config.exists()  # removed after both success and probe
        configs.append(config)
        assert argv[argv.index("--input-format") + 1] == "stream-json"
        assert argv[argv.index("--output-format") + 1] == "stream-json"
        assert '"type":"object"' in json.loads(call["stdin"])["message"]["content"]
        assert argv[argv.index("--mode") + 1] == "plan"
        assert "-p" not in argv
    assert len(set(configs)) == 2


def test_agy_with_actual_home_writes_only_under_data_root(fake_cli, data_root, monkeypatch):
    """No HOME redirection: guard the actual write boundary before a write can happen."""
    from mi.llm import sandbox

    original_home = Path.home()
    write = sandbox.write_private
    writes = []

    def inside_data_root(root, relpath, text):
        assert root.is_relative_to(data_root), f"write outside data root: {root / relpath}"
        writes.append(root / relpath)
        return write(root, relpath, text)

    monkeypatch.setattr(sandbox, "write_private", inside_data_root)
    cli = fake_cli("agy", headless_ok(VALID))
    AgyCLI("gemini-test").complete("t", "p", SCHEMA)
    assert writes
    assert cli.calls[0]["env"]["HOME"] == str(original_home)


def test_agy_file_login_is_reused_in_temporary_config(user_home, data_root):
    from mi.llm import sandbox
    from mi.llm.providers.agy import LOGIN

    token = user_home / ".gemini" / LOGIN
    token.parent.mkdir(parents=True)
    token.write_text('{"refresh_token":"existing login"}')
    with sandbox.workspace() as ws:
        argv, _ = AgyCLI("gemini-test").build_argv(ws, "p", SCHEMA)
        config = Path(argv[argv.index("--gemini_dir") + 1])
        assert (config / LOGIN).read_text() == token.read_text()
        (config / LOGIN).write_text("temporary refreshed login")
    assert not config.exists()
    assert token.read_text() == '{"refresh_token":"existing login"}'
