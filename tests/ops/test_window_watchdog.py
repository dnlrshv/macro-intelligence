"""Actual process deadlines, including native cleanup that holds the Python GIL."""

import array
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

from mi.ops import _deadline_watchdog


@pytest.mark.parametrize("blocked_phase", ["cleanup", "checkpoint", "native"])
def test_independent_watchdog_stops_a_worker_ignoring_soft_cancellation(blocked_phase):
    code = """
import ctypes
import signal
import time
from mi.ops.window import execution_budget, checkpoint_work, WindowExpired

with execution_budget(0.3):
    print('armed', flush=True)
    if PHASE == 'native':
        # PyDLL holds the GIL, preventing a Python watchdog thread from running.
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        ctypes.PyDLL(None).sleep(2)
    elif PHASE == 'checkpoint':
        with checkpoint_work():
            time.sleep(2)
    else:
        try:
            time.sleep(2)
        finally:
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            time.sleep(2)
""".replace("PHASE", repr(blocked_phase))
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "armed"
        started = time.monotonic()
        _, stderr = process.communicate(timeout=8 * 60 * 60)
        assert process.returncode == -signal.SIGKILL, stderr
        assert time.monotonic() - started < 0.8
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_watchdog_cancels_registered_provider_groups_even_when_worker_is_killed(tmp_path):
    pid_file = tmp_path / "provider.pid"
    code = """
import signal
import subprocess
import sys
import time
from pathlib import Path
from mi.ops.window import execution_budget, deadline_process_group

with execution_budget(0.3):
    provider = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(2)'],
                                start_new_session=True)
    with deadline_process_group(provider.pid):
        Path(PID_FILE).write_text(str(provider.pid))
        print('armed', flush=True)
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        time.sleep(2)
""".replace("PID_FILE", repr(str(pid_file)))
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    provider_pid = None
    try:
        assert process.stdout.readline().strip() == "armed"
        provider_pid = int(pid_file.read_text())
        _, stderr = process.communicate(timeout=8 * 60 * 60)
        assert process.returncode == -signal.SIGKILL, stderr
        # launchd/init may need a moment to reap the orphaned, killed provider.
        until = time.monotonic() + 5
        while time.monotonic() < until:
            try:
                os.kill(provider_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            pytest.fail("provider process survived the worker lifecycle")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if provider_pid is not None:
            with suppress(ProcessLookupError):
                os.killpg(provider_pid, signal.SIGKILL)


@pytest.mark.parametrize("lost_reply", [False, True])
def test_pre_exec_custody_survives_duplicate_registration_lost_ack_and_worker_eof(lost_reply):
    reader, writer = os.pipe()
    receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    watchdog = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-S",
            str(Path(_deadline_watchdog.__file__)),
            str(reader),
            "0",
            str(time.monotonic() + 60),
            str(receiver.fileno()),
        ],
        pass_fds=(reader, receiver.fileno()),
    )
    os.close(reader)
    receiver.close()
    providers = []
    try:
        # The second ack is a barrier proving both requests have been consumed,
        # including the first transaction whose reply receiver may have died.
        for index in range(2):
            provider = subprocess.Popen(
                [sys.executable, "-B", "-S", "-c", "import time; time.sleep(3600)"],
                start_new_session=True,
            )
            providers.append(provider)
            reply, ack = os.pipe()
            try:
                if lost_reply and index == 0:
                    os.close(reply)
                    reply = None
                sender.sendmsg(
                    [str(provider.pid).encode()],
                    [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [ack]))],
                )
                os.close(ack)
                ack = None
                if reply is not None:
                    assert os.read(reply, 1) == b"1"
                os.write(writer, f"+{provider.pid}\n".encode())
            finally:
                for fd in (reply, ack):
                    if fd is not None:
                        os.close(fd)
        os.close(writer)
        writer = None
        # Keep the registration endpoint open: it must not conceal worker EOF.
        watchdog.wait(timeout=8 * 60 * 60)
        assert watchdog.returncode == 0
        for provider in providers:
            provider.wait(timeout=8 * 60 * 60)
            assert provider.returncode == -signal.SIGKILL
    finally:
        if writer is not None:
            os.close(writer)
        sender.close()
        if watchdog.poll() is None:
            watchdog.kill()
        watchdog.wait()
        for provider in providers:
            if provider.poll() is None:
                provider.kill()
            provider.wait()
