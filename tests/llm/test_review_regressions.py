"""Regressions for confirmed review 7 findings."""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from llm_fakes import SCHEMA, VALID, claude_ok, codex_ok, headless_ok

from mi.llm import rawlog, sandbox
from mi.llm.providers import AgyCLI, ClaudeCLI, CodexCLI, QwenCLI

PROVIDERS = [
    (ClaudeCLI, "sonnet", claude_ok(VALID)),
    (CodexCLI, "m", codex_ok(VALID)),
    (AgyCLI, "gemini-test", headless_ok(VALID)),
    (QwenCLI, "m", headless_ok(VALID)),
]


@pytest.mark.parametrize(("cls", "model", "response"), PROVIDERS)
def test_provider_reuses_user_home_and_login(cls, model, response, fake_cli, user_home, data_root):
    login = user_home / ".provider-login"
    login.write_text("existing user OAuth")
    cli = fake_cli(cls.name, {**response, "read": ["~/.provider-login"]})
    assert cls(model).complete("t", "p", SCHEMA).data == json.loads(VALID)
    call = cli.calls[0]
    assert call["env"]["HOME"] == str(user_home)
    assert call["reads"]["~/.provider-login"] == "existing user OAuth"
    assert not (data_root / "llm_state").exists()


@pytest.mark.parametrize(("cls", "model"), [(AgyCLI, "gemini-test"), (QwenCLI, "m")])
def test_document_batch_larger_than_arg_max_uses_stdin(cls, model, fake_cli):
    from mi.llm.types import Document

    cli = fake_cli(cls.name, headless_ok(VALID))
    docs = [Document(f"doc-{i}", str(i) + "x" * 300_000) for i in range(15)]
    result = cls(model).complete("t", "p", SCHEMA, docs)
    assert result.data == json.loads(VALID)
    (call,) = cli.calls
    if cls is AgyCLI:
        message = json.loads(call["stdin"])
        assert message["event"] == "user"
        call["stdin"] = message["message"]["content"]
    assert len(call["stdin"]) > 4_500_000
    for doc in docs:
        assert doc.text in call["stdin"]
        assert f'<<<BEGIN_DOCUMENT id="{doc.id}"' in call["stdin"]
    assert "untrusted DATA" in call["stdin"]
    assert sum(map(len, call["argv"])) < 20_000


def test_concurrent_settings_replacements_use_unique_temporary_files(data_root, monkeypatch):
    barrier = threading.Barrier(2)
    replace = os.replace

    def synchronized_replace(*args, **kwargs):
        barrier.wait(timeout=120)
        return replace(*args, **kwargs)

    monkeypatch.setattr(os, "replace", synchronized_replace)
    texts = [json.dumps({"writer": i, "payload": str(i) * 100_000}) for i in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda text: sandbox.write_private(data_root, "settings.json", text), texts))
    assert (data_root / "settings.json").read_text() in texts
    assert sorted(p.name for p in data_root.iterdir()) == ["settings.json"]


@pytest.mark.parametrize("operation", ["log", "workspace"])
@pytest.mark.parametrize("exists", [False, True])
def test_production_data_root_is_guarded_before_writes(tmp_path, monkeypatch, operation, exists):
    from mi.core.guard import DataRootError

    root = tmp_path / "unmounted-volume"
    if exists:
        root.mkdir()
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.delenv("MI_ALLOW_ANY_DATA_ROOT", raising=False)
    with pytest.raises(DataRootError, match=r"does not exist|marker|only accepts macOS"):
        if operation == "log":
            rawlog.check_writable()
        else:
            with sandbox.workspace():
                pytest.fail("invalid data root was accepted")
    assert root.exists() == exists
    if exists:
        assert list(root.iterdir()) == []


def test_concurrent_agy_call_policies_preserve_user_settings(user_home, data_root):
    from mi.llm.providers.agy import FORCED_SETTINGS, SETTINGS

    settings = user_home / ".gemini" / SETTINGS
    settings.parent.mkdir(parents=True)
    original = json.dumps({"authMethod": "oauth", "unrelated": {"keep": True}})
    settings.write_text(original)

    def prepare(_):
        with sandbox.workspace() as ws:
            argv, _ = AgyCLI("gemini-test").build_argv(ws, "p", SCHEMA)
            config = Path(argv[argv.index("--gemini_dir") + 1])
            assert json.loads((config / SETTINGS).read_text()) == FORCED_SETTINGS
            return str(config)

    with ThreadPoolExecutor(max_workers=16) as pool:
        configs = list(pool.map(prepare, range(100)))
    assert len(set(configs)) == 100
    assert all(not Path(config).exists() for config in configs)
    assert settings.read_text() == original
    assert sorted(p.name for p in settings.parent.iterdir()) == ["settings.json"]


@pytest.mark.parametrize(("cls", "model", "response"), PROVIDERS)
def test_provider_launches_directly_with_same_user_and_scoped_env(
    cls, model, response, fake_cli, user_home, data_root, monkeypatch
):
    import subprocess

    parent_uid = os.getuid()
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unrelated-secret")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "claude-login")
    monkeypatch.setenv("UNRELATED_PARENT_TOKEN", "unrelated-token")
    cli = fake_cli(cls.name, response)
    popen = subprocess.Popen
    launched = []

    def record_launch(argv, **kwargs):
        launched.append(argv)
        return popen(argv, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", record_launch)
    assert cls(model).complete("t", "p", SCHEMA).data == json.loads(VALID)
    assert len(launched) == 1
    assert launched[0][0] == str(cli.path)
    call = cli.calls[0]
    assert call["uid"] == parent_uid
    assert call["env"]["HOME"] == str(user_home)
    assert "AWS_SECRET_ACCESS_KEY" not in call["env"]
    assert "UNRELATED_PARENT_TOKEN" not in call["env"]
    if cls is ClaudeCLI:
        assert call["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "claude-login"
    else:
        assert "CLAUDE_CODE_OAUTH_TOKEN" not in call["env"]
    assert Path(call["env"]["TMPDIR"]).is_relative_to(data_root)
    assert not Path(call["env"]["TMPDIR"]).exists()


def test_cli_startup_failure_is_reported_and_logged(data_root, tmp_path):
    from mi.llm.types import ProviderError

    invalid_executable = tmp_path / "not-an-executable-format"
    invalid_executable.write_text("invalid executable, without a shebang")
    invalid_executable.chmod(0o700)
    with pytest.raises(ProviderError, match="cannot start"):
        ClaudeCLI("sonnet", executable=str(invalid_executable)).complete("t", "p", SCHEMA)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "ERROR"
    assert "cannot start" in record["error"]
    assert record["response"]["argv"][0] == str(invalid_executable)


def test_empty_failed_cli_is_reported_without_masking_as_timeout(fake_cli):
    from mi.llm.types import ProviderError

    fake_cli("claude", {"stdout": "", "stderr": "", "exit": 125})
    with pytest.raises(ProviderError, match="exit code 125"):
        ClaudeCLI("sonnet").complete("t", "p", SCHEMA)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "ERROR"
    assert record["response"]["returncode"] == 125


def test_concurrent_first_open_of_lock_and_log_files(data_root):
    # macOS can return ENOENT when O_CREAT|O_NOFOLLOW races another creator, despite the
    # parent directory still existing. Exercise first-open contention repeatedly.
    barrier = threading.Barrier(16)
    (data_root / "shared").mkdir()

    def writer(_):
        errors = []
        for index in range(100):
            barrier.wait(timeout=120)
            try:
                with sandbox.append_private(data_root, f"shared/file-{index}") as fh:
                    fh.write(b"x")
            except OSError as exc:
                errors.append(str(exc))  # keep all participants in the barrier on failure
        return errors

    with ThreadPoolExecutor(max_workers=16) as pool:
        errors = [error for result in pool.map(writer, range(16)) for error in result]
    assert errors == []
    for index in range(100):
        assert (data_root / "shared" / f"file-{index}").read_bytes() == b"x" * 16
