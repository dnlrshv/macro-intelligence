"""Provider runtime state is separate from the unchanged normal session HOME/login."""

import json
import os
import stat
import subprocess
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from llm_fakes import SCHEMA, VALID, claude_ok, codex_ok, headless_ok

from mi.llm import rawlog, sandbox
from mi.llm.providers import ClaudeCLI, CodexCLI, QwenCLI, login
from mi.llm.types import AuthExpired

CASES = [
    (CodexCLI, "CODEX_HOME", ".codex", "auth.json", codex_ok(VALID)),
    (ClaudeCLI, "CLAUDE_CONFIG_DIR", ".claude", ".credentials.json", claude_ok(VALID)),
    (QwenCLI, "QWEN_HOME", ".qwen", "oauth_creds.json", headless_ok(VALID)),
]


@pytest.mark.parametrize(("cls", "variable", "dirname", "filename", "reply"), CASES)
@pytest.mark.parametrize("custom", [False, True], ids=["default-login", "custom-login"])
def test_login_snapshot_confines_refreshes_and_native_state(
    cls, variable, dirname, filename, reply, custom, user_home, data_root, fake_cli, monkeypatch
):
    source = user_home / ("custom" if custom else dirname)
    source.mkdir()
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.delenv(variable, raising=False)
    if custom:
        monkeypatch.setenv(variable, str(source))
    credential = (
        '{"claudeAiOauth":{"accessToken":"only-this-record"}}'
        if cls is ClaudeCLI
        else '{"existing_login":"only-this-record"}'
    )
    (source / filename).write_text(credential)
    (source / "settings.json").write_text('{"hooks":"must not be imported"}')
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    writes = [f"${variable}/{filename}", f"${variable}/native-state"]
    if cls is QwenCLI:
        writes.append("$QWEN_HOME/usage_record.jsonl")
    login_path = f"${variable}/{filename}"
    cli = fake_cli(cls.name, {**reply, "read": [login_path], "write": writes})
    modes = []
    remove = sandbox._remove_tree

    def inspect(root):
        state = root / "runtime" / cls.name
        assert stat.S_IMODE(state.stat().st_mode) == 0o700
        modes.append(stat.S_IMODE((state / filename).stat().st_mode))
        assert not (state / "settings.json").exists()
        remove(root)

    monkeypatch.setattr(sandbox, "_remove_tree", inspect)
    cls("m").complete("t", "p", SCHEMA)
    (call,) = cli.calls
    assert call["env"]["HOME"] == str(user_home)
    assert call["uid"] == os.getuid()
    if cls is ClaudeCLI:
        assert call["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "only-this-record"
    assert call["reads"] == {login_path: credential}
    assert call["writes"] == dict.fromkeys(writes, "ok")
    for key in (
        variable,
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
    ):
        state = Path(call["env"][key])
        assert state.is_relative_to(data_root) and not state.exists()
    if cls is QwenCLI:
        assert call["env"]["QWEN_RUNTIME_DIR"] == call["env"]["QWEN_HOME"]
        assert Path(call["env"]["QWEN_HOME"]) != source
    assert modes == [0o600]
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original
    assert "only-this-record" not in json.dumps(list(rawlog.read(rawlog.log_path())))


@pytest.mark.parametrize("cls", [CodexCLI, ClaudeCLI])
@pytest.mark.parametrize("custom", [False, True])
def test_existing_keychain_login_is_snapshotted_without_changing_namespace(
    cls, custom, user_home, data_root, monkeypatch
):
    variable, dirname, filename = {
        CodexCLI: ("CODEX_HOME", ".codex", "auth.json"),
        ClaudeCLI: ("CLAUDE_CONFIG_DIR", ".claude", ".credentials.json"),
    }[cls]
    source = user_home / ("custom" if custom else dirname)
    source.mkdir()
    monkeypatch.delenv(variable, raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    if custom:
        monkeypatch.setenv(variable, str(source))
    seen = []
    credential = (
        {"claudeAiOauth": {"accessToken": "existing_keychain_login"}}
        if cls is ClaudeCLI
        else {"existing_keychain_login": True}
    )

    def read(service, account, ws):
        seen.append((service, account))
        return json.dumps(credential)

    monkeypatch.setattr(login, "keychain_read", read)
    with sandbox.workspace() as ws:
        env = cls("m").runtime_env(ws)
        assert json.loads((Path(env[variable]) / filename).read_text()) == credential
        if cls is ClaudeCLI:
            assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "existing_keychain_login"
    if cls is CodexCLI:
        assert seen == [
            ("Codex Auth", "cli|" + sha256(str(source.resolve()).encode()).hexdigest()[:16])
        ]
    else:
        suffix = "-" + sha256(str(source).encode()).hexdigest()[:8] if custom else ""
        assert seen == [("Claude Code-credentials" + suffix, os.environ.get("USER", ""))]
    assert list(source.iterdir()) == []


@pytest.mark.parametrize("returncode", [0, 44, 36])
def test_keychain_reader_scrubs_environment_and_does_not_report_secret_output(
    data_root, user_home, monkeypatch, returncode
):
    # Bypass the non-network fixture's stub to test only the read-only security invocation.
    from importlib import reload

    reload(login)
    monkeypatch.setattr(login.sys, "platform", "darwin")
    monkeypatch.setenv("UNRELATED_TOKEN", "secret")
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=returncode, stdout="credential-bytes\n", stderr="private")

    monkeypatch.setattr(subprocess, "run", run)
    with sandbox.workspace() as ws:
        if returncode == 36:
            with pytest.raises(AuthExpired) as failure:
                login.keychain_read("provider", "account", ws)
            assert "credential-bytes" not in str(failure.value)
            assert "private" not in str(failure.value)
        else:
            assert login.keychain_read("provider", "account", ws) == (
                "credential-bytes" if returncode == 0 else None
            )
    ((argv, kwargs),) = calls
    assert argv == [
        "/usr/bin/security",
        "find-generic-password",
        "-s",
        "provider",
        "-a",
        "account",
        "-w",
    ]
    assert kwargs["env"]["HOME"] == str(user_home)
    assert "UNRELATED_TOKEN" not in kwargs["env"]
    assert Path(kwargs["env"]["TMPDIR"]).is_relative_to(data_root)
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["start_new_session"] is True
