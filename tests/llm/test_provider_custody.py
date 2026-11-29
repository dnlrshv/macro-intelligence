"""Real pre-exec custody transactions; injected faults stay inside fresh watchdogs."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest
from tests.llm.test_provider_startup import _gone, _terminated

WATCHDOG = r"""
import json, os, runpy, sys, time
from pathlib import Path
root, mode, script = Path(ROOT), MODE, SCRIPT
original_write, original_read = os.write, os.read

def write(fd, data):
    if data == b'1':
        group = sys._getframe(1).f_locals['group']
        pending = root / 'ack.tmp'
        pending.write_text(json.dumps(dict(
            group=group, watchdog=os.getpid(), deadline=float(sys.argv[3]))))
        pending.rename(root / 'ack.json')
        if mode == 'failure':
            os._exit(23)
        if mode == 'eof':
            return 1  # register's finally closes the only reply writer, without ack.
        if mode == 'negative':
            return original_write(fd, b'0')
        while not (root / 'release').exists():
            time.sleep(0.005)
    return original_write(fd, data)

def read(fd, size):
    data = original_read(fd, size)
    for line in data.splitlines():
        if line.startswith(b'-'):
            group = int(line[1:])
            try:
                os.kill(group, 0)
                reaped = False
            except ProcessLookupError:
                reaped = True
            with (root / 'deregistered.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(group=group, reaped=reaped)) + '\n')
    return data

os.write, os.read = write, read
sys.argv[0] = script
runpy.run_path(script, run_name='__main__')
"""

TRANSACTION_WORKER = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path
from mi.llm import sandbox
from mi.ops import window
root, mode = Path(sys.argv[1]), sys.argv[2]
original_popen = subprocess.Popen

def popen(command, **kwargs):
    if any(str(arg).endswith('_deadline_watchdog.py') for arg in command):
        script = command[3]
        wrapper = WATCHDOG.replace('ROOT', repr(str(root))).replace('MODE', repr(mode)).replace('SCRIPT', repr(script))
        command = [sys.executable, '-B', '-S', '-c', wrapper, *command[4:]]
        proc = original_popen(command, **kwargs)
        if mode == 'unavailable':
            proc.kill()
            proc.wait()
        return proc
    if any(str(arg).endswith('_provider_start.py') for arg in command):
        if mode == 'late_start':
            wrapper = "import runpy, sys, time; time.sleep(4.3); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
            command = [sys.executable, '-I', '-B', '-S', '-c', wrapper, *command[4:]]
        proc = original_popen(command, **kwargs)
        pending = root / 'spawn.tmp'
        pending.write_text(json.dumps(dict(group=proc.pid)))
        pending.rename(root / 'spawn.json')
        return proc
    return original_popen(command, **kwargs)

subprocess.Popen = popen
provider = """
import json, os, sys
from pathlib import Path
fds = []
for fd in range(3, 256):
    try: os.fstat(fd); fds.append(fd)
    except OSError: pass
Path(sys.argv[1]).write_text(json.dumps(dict(pid=os.getpid(), fds=fds)))
print(sys.stdin.read(), end='')
print('provider stderr', file=sys.stderr)
"""
setup_started = time.monotonic()
time.sleep(float(sys.argv[3]))
# Fixture preparation is not the custody transaction. Cold interpreter/workspace
# setup may take longer than its deliberately short adversarial lifecycle.
with sandbox.workspace() as ws:
    pending = root / 'ready.tmp'
    pending.write_text(json.dumps(dict(deadline=window.execution_deadline(),
                                      setup_elapsed=time.monotonic() - setup_started)))
    pending.rename(root / 'ready.json')
    while not (root / 'start').exists():
        time.sleep(0.005)
    # Arm exactly once, before spawning any provider/bootstrap. All real startup,
    # ACK waits, lifeline handling and process cleanup consume this same deadline.
    with window.execution_budget(4):
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        (root / 'deadline.txt').write_text(str(window.execution_deadline()))
        try:
            result = sandbox.run([sys.executable, '-B', '-S', '-c', provider, str(root / 'executed.json')],
                                 ws=ws, stdin='provider stdin', timeout_s=3600)
            print(json.dumps(dict(code=result.returncode, out=result.stdout, err=result.stderr)), flush=True)
        except sandbox.ProviderError:
            print('rejected', flush=True)
'''.replace("WATCHDOG", repr(WATCHDOG))


def _await_file(path: Path, worker: subprocess.Popen, deadline: float) -> None:
    while time.monotonic() < deadline and not path.exists() and worker.poll() is None:
        time.sleep(0.005)
    # A live worker may be waiting for the parent's start/ACK barrier. Do not
    # block in diagnostics: let the test's finally kill and reap it on failure.
    assert path.exists(), (
        f"worker never reached {path.name}: "
        f"{worker.communicate(timeout=8 * 60 * 60) if worker.poll() is not None else 'still running'}"
    )


@pytest.mark.parametrize(
    ("mode", "setup_delay"),
    [
        pytest.param(mode, 0, id=mode)
        for mode in (
            "accepted",
            "failure",
            "eof",
            "negative",
            "delay",
            "worker_death",
            "unavailable",
            "late_start",
        )
    ]
    + [
        pytest.param(mode, 5, id=f"{mode}-cold-setup") for mode in ("accepted", "eof", "late_start")
    ],
)
def test_pre_exec_custody_requires_live_ack_within_original_budget(data_root, mode, setup_delay):
    worker = subprocess.Popen(
        [sys.executable, "-B", "-c", TRANSACTION_WORKER, str(data_root), mode, str(setup_delay)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    group = None
    owned = []
    try:
        setup_until = time.monotonic() + 8 * 60 * 60
        _await_file(data_root / "ready.json", worker, setup_until)
        ready = json.loads((data_root / "ready.json").read_text())
        assert ready["deadline"] is None, "fixture setup consumed the custody lifecycle budget"
        assert ready["setup_elapsed"] >= setup_delay
        assert not (data_root / "deadline.txt").exists()
        assert not (data_root / "spawn.json").exists()
        assert not (data_root / "executed.json").exists()
        (data_root / "start").touch()
        # This is a setup/readiness timeout only. The worker arms the real 4s
        # budget before Popen; every deadline/termination assertion below uses it.
        _await_file(data_root / "spawn.json", worker, setup_until)
        group = json.loads((data_root / "spawn.json").read_text())["group"]
        deadline = float((data_root / "deadline.txt").read_text())
        if mode not in {"unavailable", "late_start"}:
            _await_file(data_root / "ack.json", worker, deadline)
            ack = json.loads((data_root / "ack.json").read_text())
            assert ack["group"] == group and ack["deadline"] == deadline
            table = subprocess.check_output(["/bin/ps", "-axo", "pid=,ppid="], text=True)
            owned = [
                int(row.split()[0]) for row in table.splitlines() if int(row.split()[1]) == group
            ]
            assert not (data_root / "executed.json").exists(), "provider ran before custody ack"
            if mode == "worker_death":
                worker.kill()
                worker.wait()
                until = time.monotonic() + 0.5
                while time.monotonic() < until and not _terminated([group, *owned]):
                    time.sleep(0.005)
                assert _terminated([group, *owned]), "copied registration FD hid worker EOF"
            elif mode == "delay":
                while time.monotonic() < deadline + 0.2:
                    time.sleep(0.005)
                assert not (data_root / "executed.json").exists()
                assert _terminated([group, *owned]), "ack delay extended the original deadline"
            (data_root / "release").touch()
        stdout, stderr = worker.communicate(timeout=8 * 60 * 60)
        assert time.monotonic() < deadline + 1, "startup reset the absolute lifecycle budget"
        if mode == "accepted":
            assert worker.returncode == 0, stderr
            result = json.loads(stdout)
            assert result == {"code": 0, "out": "provider stdin", "err": "provider stderr\n"}
            executed = json.loads((data_root / "executed.json").read_text())
            assert executed == {"pid": group, "fds": []}, "provider inherited custody/control FDs"
            deregistered = [
                json.loads(line)
                for line in (data_root / "deregistered.jsonl").read_text().splitlines()
            ]
            assert deregistered == [{"group": group, "reaped": True}], (
                "custody released before reap"
            )
        else:
            assert not (data_root / "executed.json").exists(), (
                f"{mode} failed open: {stdout} {stderr}"
            )
            assert worker.returncode in {0, -signal.SIGKILL}, stderr
        until = time.monotonic() + 5
        while time.monotonic() < until and any(not _gone(pid) for pid in [group, *owned]):
            time.sleep(0.01)
        assert all(_gone(pid) for pid in [group, *owned]), "startup processes were not reaped"
    finally:
        (data_root / "release").touch()
        if worker.poll() is None:
            worker.kill()
        worker.wait()
        if group is not None:
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
        for pid in owned:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        for stream in (worker.stdout, worker.stderr):
            stream.close()
