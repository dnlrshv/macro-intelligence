"""Real lifecycle signals at the OS-spawn/ownership boundaries of sandbox.run."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

from mi.llm import sandbox
from mi.llm.types import LLMTimeout, NotConfigured, ProviderError
from mi.ops.window import execution_budget

WORKER = r'''
import inspect
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from mi.llm import sandbox
from mi.ops import window

root, phase, cancellation = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
pidfile = root / 'provider.json'
provider = """
import json, os, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-B', '-S', '-c', 'import time; time.sleep(3600)'])
pending = Path(sys.argv[1] + '.tmp')
pending.write_text(json.dumps([os.getpid(), child.pid]))
pending.rename(sys.argv[1])
time.sleep(3600)
"""
if phase == 'during_popen':
    target = subprocess.Popen._execute_child.__code__
    lines, first = inspect.getsourcelines(subprocess.Popen._execute_child)
    boundary = next(i for i, line in enumerate(lines, first)
                    if 'errpipe_data = bytearray()' in line)
elif phase == 'post_popen':
    target = sandbox.run.__code__
    lines, first = inspect.getsourcelines(sandbox.run)
    boundary = next(i for i, line in enumerate(lines, first)
                    if line.strip() == 'def stop_all() -> None:')
else:
    target = window.deadline_process_group.__wrapped__.__code__
    lines, first = inspect.getsourcelines(window.deadline_process_group)
    boundary = next(i for i, line in enumerate(lines, first)
                    if 'os.write(budget.watchdog_fd, f"+' in line)

def interrupt(frame, event, arg):
    if event == 'line' and frame.f_code is target and frame.f_lineno == boundary:
        sys.settrace(None)
        # Let the real child and its grandchild start while the worker is held at
        # the exact boundary. The lifecycle's absolute hard deadline stays armed.
        while not pidfile.exists():
            time.sleep(0.005)
        pids = json.loads(pidfile.read_text())
        # Include any independent owner in the cleanup assertion, too. This uses
        # only a local process-table read; no fake process or network is involved.
        table = subprocess.check_output(['/bin/ps', '-axo', 'pid=,ppid='], text=True)
        pids += [int(row.split()[0]) for row in table.splitlines()
                 if int(row.split()[1]) == pids[0] and int(row.split()[0]) not in pids]
        (root / 'owned.json').write_text(json.dumps(pids))
        if cancellation == 'soft':
            os.kill(os.getpid(), signal.SIGALRM)
        else:
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            if cancellation == 'owner_deadline':
                # Isolate the provider owner's hard deadline from the worker's
                # watchdog and EOF. Stop only this worker's known watchdog.
                table = subprocess.check_output(
                    ['/bin/ps', '-axo', 'pid=,ppid=,command='], text=True)
                watchdog = next(int(row.split(None, 2)[0]) for row in table.splitlines()
                                if int(row.split(None, 2)[1]) == os.getpid()
                                and '_deadline_watchdog.py' in row.split(None, 2)[2])
                (root / 'watchdog.pid').write_text(str(watchdog))
                os.kill(watchdog, signal.SIGSTOP)
            print('boundary', flush=True)
            time.sleep(3600)
    return interrupt

started = time.monotonic()
try:
    with window.execution_budget(12):
        (root / 'deadline.txt').write_text(str(window.execution_deadline()))
        sys.settrace(interrupt)
        try:
            with sandbox.workspace() as ws:
                sandbox.run([sys.executable, '-B', '-S', '-c', provider, str(pidfile)],
                            ws=ws, stdin=None, timeout_s=3600)
        finally:
            sys.settrace(None)
except window.WindowExpired:
    print('soft', flush=True)
print('elapsed', time.monotonic() - started, flush=True)
'''


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _terminated(pids: list[int]) -> bool:
    # A paused worker cannot reap its provider yet. A zombie is stopped; the
    # normal disappearance/reaping assertions still run after the worker exits.
    result = subprocess.run(
        ["/bin/ps", "-p", ",".join(map(str, pids)), "-o", "stat="],
        capture_output=True,
        text=True,
        check=False,
    )
    return all(state.startswith("Z") for state in result.stdout.split())


@pytest.mark.parametrize("phase", ["during_popen", "post_popen", "registration"])
@pytest.mark.parametrize(
    "cancellation", ["soft", "hard_deadline", "worker_death", "owner_deadline"]
)
def test_startup_cancellation_owns_provider_and_every_child(
    data_root: Path, phase: str, cancellation: str
):
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", WORKER, str(data_root), phase, cancellation],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pids = []
    try:
        assert process.stdout is not None
        first = process.stdout.readline().strip()
        if first != ("soft" if cancellation == "soft" else "boundary"):
            stdout, stderr = process.communicate(timeout=8 * 60 * 60)
            pytest.fail(f"worker never reached cancellation boundary: {first!r} {stdout} {stderr}")
        pids = json.loads((data_root / "owned.json").read_text())
        started = time.monotonic()
        if cancellation == "worker_death":
            assert first == "boundary"
            process.kill()  # Abrupt death before registration, earlier than the deadline.
        elif cancellation == "owner_deadline":
            until = float((data_root / "deadline.txt").read_text()) + 0.5
            while time.monotonic() < until and not _terminated(pids):
                time.sleep(0.01)
            assert process.poll() is None, "worker watchdog was not held for owner-deadline proof"
            assert _terminated(pids), "provider owner failed to enforce the original hard deadline"
            assert time.monotonic() <= until, "provider startup extended the lifecycle deadline"
            os.kill(int((data_root / "watchdog.pid").read_text()), signal.SIGCONT)
            started = time.monotonic()
        # Stay on the same buffered reader after readline(): communicate() can
        # bypass bytes it already buffered (including the elapsed-time line).
        stdout = process.stdout.read()
        _, stderr = process.communicate(timeout=8 * 60 * 60)
        if cancellation == "soft":
            assert first == "soft", stderr
            assert process.returncode == 0, stderr
            assert float(stdout.split()[-1]) < 12
        else:
            assert first == "boundary", stderr
            assert process.returncode == -signal.SIGKILL, stderr
            assert time.monotonic() - started < (1 if cancellation == "worker_death" else 12.5)
        until = time.monotonic() + 1
        while time.monotonic() < until and any(not _gone(pid) for pid in pids):
            time.sleep(0.01)
        assert all(_gone(pid) for pid in pids), (
            "provider or owned child survived cancellation",
            [pid for pid in pids if not _gone(pid)],
            stderr,
        )
    finally:
        watchdog_file = data_root / "watchdog.pid"
        if watchdog_file.exists():
            with suppress(ProcessLookupError):
                os.kill(int(watchdog_file.read_text()), signal.SIGCONT)
        if process.poll() is None:
            process.kill()
        process.wait()
        # Also clean every reproduction child on the unfixed source (red run).
        for name in ("owned.json", "provider.json"):
            path = data_root / name
            if path.exists():
                pids.extend(json.loads(path.read_text()))
        for pid in set(pids):
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()


@pytest.mark.parametrize("phase", ["during_popen", "post_popen", "registration"])
@pytest.mark.parametrize("owner_signal", [None, signal.SIGTERM, signal.SIGKILL])
def test_owner_loss_before_worker_registration_keeps_original_deadline(
    data_root: Path, phase: str, owner_signal: int | None
):
    worker = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            WORKER.replace("execution_budget(12)", "execution_budget(4)"),
            str(data_root),
            phase,
            "owner_death",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pids = []
    try:
        assert worker.stdout.readline().strip() == "boundary"
        providers = json.loads((data_root / "provider.json").read_text())
        pids = json.loads((data_root / "owned.json").read_text())
        owners = set(pids) - set(providers)
        assert len(owners) == 1
        if owner_signal is not None:
            os.kill(owners.pop(), owner_signal)
        # The real lifecycle watchdog is never stopped, replaced or killed.
        deadline = float((data_root / "deadline.txt").read_text())
        until = deadline + 0.5
        while time.monotonic() < until and not _terminated(providers):
            time.sleep(0.01)
        assert _terminated(providers), "owner loss orphaned executing provider work beyond grace"
        assert time.monotonic() <= until, "startup granted a fresh deadline"
        while time.monotonic() < until and worker.poll() is None:
            time.sleep(0.01)
        assert worker.poll() is not None, "watchdog failed to stop the stalled worker by grace"
        _, stderr = worker.communicate(timeout=8 * 60 * 60)
        assert worker.returncode == -signal.SIGKILL, stderr
        until = time.monotonic() + 5
        while time.monotonic() < until and any(not _gone(pid) for pid in pids):
            time.sleep(0.01)
        assert all(_gone(pid) for pid in pids), "terminated startup work was not reaped"
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.wait()
        for name in ("owned.json", "provider.json"):
            path = data_root / name
            if path.exists():
                pids.extend(json.loads(path.read_text()))
        for pid in set(pids):
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        for stream in (worker.stdout, worker.stderr):
            stream.close()


def test_owned_startup_preserves_session_environment_io_and_exit_status(fake_cli, data_root):
    big = "x" * 1_000_000
    cli = fake_cli("codex", {"stdout": big, "stderr": "warn", "exit": 23})
    original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    with execution_budget(30), sandbox.workspace() as ws:
        result = sandbox.run(
            [str(cli.path)], ws=ws, stdin=big, timeout_s=20, env_extra={"OWNER_TEST": "kept"}
        )
    assert result.argv == [str(cli.path)]
    assert result.stdout == big and result.stderr == "warn" and result.returncode == 23
    assert signal.pthread_sigmask(signal.SIG_BLOCK, set()) == original_mask
    call = cli.calls[0]
    assert call["pid"] == call["pgid"] == call["sid"]
    assert call["pgid"] != os.getpgid(0)
    assert call["stdin"] == big and call["env"]["OWNER_TEST"] == "kept"
    assert "MI_TEST_PG_DSN" not in call["env"]
    assert Path(call["cwd"]).resolve().is_relative_to(data_root)
    assert not Path(call["cwd"]).exists()


@pytest.mark.parametrize("failure", ["missing", "not_executable", "exec_format", "too_large"])
def test_owned_startup_preserves_launch_error_contract(data_root, failure):
    executable = data_root / "provider"
    executable.write_text("invalid executable format")
    executable.chmod(0o700 if failure == "exec_format" else 0o600)
    argv = [str(executable)]
    if failure == "missing":
        executable.unlink()
    elif failure == "too_large":
        argv.append("x" * 2_000_000)
    original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    error = NotConfigured if failure == "missing" else ProviderError
    with execution_budget(30), sandbox.workspace() as ws, pytest.raises(error):
        sandbox.run(argv, ws=ws, stdin=None, timeout_s=20)
    assert signal.pthread_sigmask(signal.SIG_BLOCK, set()) == original_mask


def test_owned_startup_timeout_still_kills_provider_group(fake_cli, data_root, expire_after_start):
    cli = fake_cli("codex", {"sleep": 3600, "spawn_child": True})
    expire_after_start(lambda: bool(cli.calls))
    with execution_budget(30), sandbox.workspace() as ws, pytest.raises(LLMTimeout):
        sandbox.run([str(cli.path)], ws=ws, stdin=None, timeout_s=120)
    assert cli.calls
    assert _gone(cli.calls[0]["pid"])
    until = time.monotonic() + 1
    while time.monotonic() < until and not _gone(cli.calls[0]["child_pid"]):
        time.sleep(0.01)
    assert _gone(cli.calls[0]["child_pid"])


def test_provider_does_not_inherit_lifecycle_signal_mask(data_root):
    with execution_budget(30), sandbox.workspace() as ws:
        result = sandbox.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-c",
                "import signal; print(signal.SIGALRM in signal.pthread_sigmask(signal.SIG_BLOCK, set()))",
            ],
            ws=ws,
            stdin=None,
            timeout_s=20,
        )
    assert result.returncode == 0 and result.stdout.strip() == "False"


def test_owned_startup_preserves_native_signal_exit_status(data_root):
    with execution_budget(30), sandbox.workspace() as ws:
        result = sandbox.run(
            ["/bin/sh", "-c", "kill -PIPE $$; printf survived"],
            ws=ws,
            stdin=None,
            timeout_s=20,
        )
    assert result.returncode == -signal.SIGPIPE
    assert result.stdout == ""
