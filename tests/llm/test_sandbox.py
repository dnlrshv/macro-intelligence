import contextlib
import errno
import json
import os
import signal
import threading
import time
from pathlib import Path

import pytest
from llm_fakes import SCHEMA, VALID, codex_error, codex_ok

from mi.llm import rawlog, sandbox
from mi.llm.providers import CodexCLI
from mi.llm.types import LLMTimeout, NotConfigured, QuotaExceeded, SandboxError


def _dead(pid: int, within_s: float = 5.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_subprocess_runs_in_own_group_with_empty_cwd_and_scrubbed_env(
    fake_cli, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("MI_TEST_PG_DSN", "postgresql://u:p@h/db")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tg")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/tmp/claude-config")
    monkeypatch.setenv("__CF_USER_TEXT_ENCODING", "0x1F5:0x0:0x0")
    cli = fake_cli("claude", {"stdout": "hello"})
    with sandbox.workspace() as ws:
        result = sandbox.run(
            [str(cli.path)],
            ws=ws,
            stdin="in",
            timeout_s=30,
            env_keep=("CLAUDE_CONFIG_DIR",),
        )
        cwd = ws.cwd
    assert result.returncode == 0 and result.stdout == "hello"
    call = cli.calls[0]
    # own session and process group, separate from the test runner
    assert call["pgid"] == call["pid"] == call["sid"]
    assert call["pgid"] != os.getpgid(0)
    # empty temporary working directory under MI_DATA_ROOT, removed afterwards
    assert call["cwd_listing"] == []
    assert Path(call["cwd"]).resolve() == cwd.resolve()
    assert cwd.resolve().is_relative_to(data_root.resolve())
    assert not cwd.exists()
    # environment scrubbed of unrelated secrets; explicitly kept vars pass through
    env = call["env"]
    for secret in (
        "AWS_SECRET_ACCESS_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "MI_TEST_PG_DSN",
        "TELEGRAM_BOT_TOKEN",
        "MI_DATA_ROOT",
    ):
        assert secret not in env
    assert env["CLAUDE_CONFIG_DIR"] == "/tmp/claude-config"
    assert env["__CF_USER_TEXT_ENCODING"] == "0x1F5:0x0:0x0"
    assert env["HOME"] == os.environ["HOME"]
    assert Path(env["TMPDIR"]).resolve().is_relative_to(data_root.resolve())
    assert call["stdin"] == "in"


def test_timeout_kills_whole_process_group(fake_cli, data_root: Path, expire_after_start) -> None:
    cli = fake_cli("codex", {"sleep": 3600, "spawn_child": True})
    expire_after_start(lambda: bool(cli.calls))
    started = time.monotonic()
    # generous enough for the fake to start and record itself on a loaded machine
    with sandbox.workspace() as ws, pytest.raises(LLMTimeout):
        sandbox.run([str(cli.path)], ws=ws, stdin=None, timeout_s=120)
    assert time.monotonic() - started < 40
    assert cli.calls, "fake CLI did not start before the timeout"
    call = cli.calls[0]
    assert _dead(call["pid"])
    assert _dead(call["child_pid"]), "grandchild in the CLI's process group must be killed"


def test_leftover_children_reaped_after_normal_exit(fake_cli, data_root: Path) -> None:
    cli = fake_cli("agy", {"stdout": "done", "spawn_child": True})
    with sandbox.workspace() as ws:
        result = sandbox.run([str(cli.path)], ws=ws, stdin=None, timeout_s=30)
    assert result.stdout == "done"
    assert _dead(cli.calls[0]["child_pid"])


def test_missing_executable_is_not_configured(data_root: Path) -> None:
    with sandbox.workspace() as ws, pytest.raises(NotConfigured):
        sandbox.run(["/nonexistent/claude"], ws=ws, stdin=None, timeout_s=5)


def test_workspace_requires_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MI_DATA_ROOT", raising=False)
    with pytest.raises(NotConfigured), sandbox.workspace():
        pass


def _run_bounded(cli, timeout_s: float, within_s: float) -> tuple[bool, list[BaseException]]:
    """Call sandbox.run in a thread; report whether it was still blocked after `within_s`."""
    outcome: list[BaseException] = []

    def target() -> None:
        try:
            with sandbox.workspace() as ws:
                sandbox.run([str(cli.path)], ws=ws, stdin="in", timeout_s=timeout_s)
        except BaseException as exc:  # surfaced to the test below
            outcome.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(within_s)
    blocked = thread.is_alive()
    for call in cli.calls:  # let a blocked old implementation finish instead of leaking
        with contextlib.suppress(ProcessLookupError):
            os.kill(call["detached_pid"], signal.SIGKILL)
    thread.join(30)
    return blocked, outcome


@pytest.mark.parametrize(
    ("scenario", "timeout_s", "error"),
    [
        ({"stdout": "done", "spawn_detached": True}, 30.0, None),  # leader exits at once
        # leader hangs; generous enough for the fake to start its helper on a loaded host
        ({"sleep": 3600, "spawn_detached": True}, 120.0, LLMTimeout),
    ],
)
def test_detached_helper_holding_pipes_cannot_stall_run(
    fake_cli,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    expire_after_start,
    scenario,
    timeout_s,
    error,
) -> None:
    monkeypatch.setattr(sandbox, "KILL_GRACE_S", 0.5)
    monkeypatch.setattr(sandbox, "DRAIN_S", 0.5)
    cli = fake_cli("codex", scenario)
    if error is LLMTimeout:
        expire_after_start(lambda: bool(cli.calls))
    blocked, outcome = _run_bounded(cli, timeout_s, within_s=timeout_s + 30)
    assert cli.calls and cli.calls[0]["detached_pid"], "fake CLI never started its helper"
    assert not blocked, "run() blocked on pipes held by a helper outside the process group"
    assert [type(e) for e in outcome] == ([error] if error else [])


def test_output_after_leader_exit_is_drained(fake_cli, data_root: Path) -> None:
    big = "x" * 1_000_000  # far beyond a pipe buffer: must be read while the CLI runs
    cli = fake_cli("claude", {"stdout": big, "stderr": "warn"})
    with sandbox.workspace() as ws:
        result = sandbox.run([str(cli.path)], ws=ws, stdin="y" * 1_000_000, timeout_s=30)
    assert result.stdout == big and result.stderr == "warn"
    assert cli.calls[0]["stdin"] == "y" * 1_000_000


@pytest.mark.parametrize("link", ["tmp/llm", "tmp"])
def test_state_symlinked_out_of_data_root_is_refused(
    fake_cli, data_root: Path, user_home: Path, link: str
) -> None:
    # A link here would make the sandbox open (or us create) a directory outside MI_DATA_ROOT.
    outside = user_home / "elsewhere"
    outside.mkdir()
    (data_root / link).parent.mkdir(parents=True, exist_ok=True)
    (data_root / link).symlink_to(outside)
    cli = fake_cli("codex", codex_ok(VALID))
    with pytest.raises(SandboxError):
        CodexCLI("gpt-5.6").complete("t", "p", SCHEMA)
    assert cli.calls == []
    assert list(outside.iterdir()) == []


def test_codex_output_symlinked_by_cli_is_not_followed(
    fake_cli, data_root: Path, user_home: Path
) -> None:
    # Refuse to follow a link planted by the CLI when reading its output.
    secret = user_home / "secret"
    secret.write_text("FAKE_SSH_KEY")
    response = {**codex_ok(VALID), "stdout": "", "last_message_link": str(secret)}
    del response["last_message"]
    fake_cli("codex", response)
    with pytest.raises(SandboxError):
        CodexCLI("gpt-5.6").complete("t", "p", SCHEMA)
    (record,) = rawlog.read(rawlog.log_path())
    assert "FAKE_SSH_KEY" not in json.dumps(record)


def test_codex_output_fifo_from_cli_does_not_block(fake_cli, data_root: Path) -> None:
    response = {**codex_ok(VALID), "stdout": "", "last_message_fifo": True}
    del response["last_message"]
    fake_cli("codex", response)
    outcome: list[BaseException] = []

    def call() -> None:
        try:
            CodexCLI("gpt-5.6").complete("t", "p", SCHEMA)
        except BaseException as exc:  # surfaced below
            outcome.append(exc)

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(60)
    blocked = thread.is_alive()
    for fifo in (data_root / "tmp" / "llm").glob("call-*/io/last-message.txt"):
        with contextlib.suppress(OSError):  # let a blocked reader see EOF, so it can finish
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
    thread.join(60)
    assert not blocked, "reading codex's output blocked on a FIFO the CLI left there"
    assert [type(e) for e in outcome] == [SandboxError]


def test_workspace_is_removed_even_if_cli_locks_it(fake_cli, data_root: Path) -> None:
    writes = ["./a/b/c.txt", "$TMPDIR/d/e.txt"]
    locks = {"./a/b": 0, "./a": 0o500, "$TMPDIR/d": 0, ".": 0o500}
    fake_cli("codex", {**codex_ok(VALID), "write": writes, "chmod": locks})
    assert CodexCLI("gpt-5.6").complete("t", "p", SCHEMA).data["score"] == 2
    assert list((data_root / "tmp" / "llm").iterdir()) == []


def test_workspace_that_cannot_be_removed_is_reported(
    fake_cli, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(path, ignore_errors=False, **kwargs):  # type: ignore[no-untyped-def]
        if not ignore_errors:  # like rmtree, which can be told to swallow the error
            raise OSError(errno.EIO, "I/O error", str(path))

    monkeypatch.setattr(sandbox.shutil, "rmtree", fail)
    fake_cli("codex", codex_ok(VALID))
    with pytest.raises(SandboxError, match="was not removed"):
        CodexCLI("gpt-5.6").complete("t", "p", SCHEMA)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "ERROR" and record["response"]["returncode"] == 0
    # A failed call keeps its own error (so failover still works) and carries the cleanup one.
    fake_cli("codex", codex_error("You've hit your usage limit. Try again in 3 days."))
    with pytest.raises(QuotaExceeded) as quota:
        CodexCLI("gpt-5.6").complete("t", "p", SCHEMA)
    assert any("was not removed" in note for note in quota.value.__notes__)
