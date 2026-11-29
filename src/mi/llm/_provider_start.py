"""Exec a window-limited provider only after an independent owner is watching it.

Invoked in a fresh, single-threaded interpreter; keep this file stdlib-only. The
provider keeps this process's PID/session/group and inherits no control descriptors.
The owner leaves that group before acknowledging startup, watches the worker's
lifeline and original absolute deadline, and kills the group on either boundary.
The existing lifecycle watchdog must also acknowledge group custody before exec,
so owner loss during a stalled Popen/handoff cannot orphan executing provider work.
"""

import array
import os
import select
import signal
import socket
import sys
import time
from contextlib import suppress


def stopped(reader: int, deadline: float) -> bool:
    return time.monotonic() >= deadline or bool(select.select([reader], [], [], 0)[0])


def own(reader: int, ready: int, errors: int, group: int, deadline: float) -> None:
    # No provider has executed yet. Acknowledge only after we can safely kill its
    # group without killing ourselves. Do not retain the provider's output pipes.
    os.setsid()
    for fd in (0, 1, 2, errors):
        os.close(fd)
    try:
        if not stopped(reader, deadline):
            os.write(ready, b"1")
            os.close(ready)
            select.select([reader], [], [], max(0.0, deadline - time.monotonic()))
    finally:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(group, signal.SIGKILL)


def acknowledge(reader: int, reply: int, deadline: float) -> None:
    ready = select.select([reader, reply], [], [], max(0.0, deadline - time.monotonic()))[0]
    if stopped(reader, deadline) or reply not in ready or os.read(reply, 1) != b"1":
        raise OSError("provider custody failed before startup")


def register(reader: int, custody_fd: int, deadline: float) -> None:
    """Transfer custody before exec; every wait consumes the original deadline."""
    with socket.socket(fileno=custody_fd) as custody:
        custody.setblocking(False)
        reply, writer = os.pipe()
        try:
            try:
                ready, writable, _ = select.select(
                    [reader], [custody], [], max(0.0, deadline - time.monotonic())
                )
                if ready or not writable or stopped(reader, deadline):
                    raise OSError("provider custody unavailable before startup")
                custody.sendmsg(
                    [str(os.getpid()).encode()],
                    [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [writer]))],
                )
            finally:
                # Only the watchdog may keep the reply writer. Its death before
                # ack yields EOF, rather than a successful local-write handoff.
                os.close(writer)
            acknowledge(reader, reply, deadline)
        finally:
            os.close(reply)


def start(reader: int, errors: int, deadline: float, custody: int, argv: list[str]) -> None:
    # If startup was scheduled after cancellation/deadline, never execute a CLI.
    if stopped(reader, deadline):
        return
    group = os.getpid()
    ready_reader, ready_writer = os.pipe()
    if os.fork() == 0:
        try:
            os.close(ready_reader)
            os.close(custody)  # The fallback owner must not retain a watchdog endpoint.
            own(reader, ready_writer, errors, group, deadline)
        finally:
            os._exit(0)
    os.close(ready_writer)
    try:
        acknowledge(reader, ready_reader, deadline)
    finally:
        os.close(ready_reader)
    register(reader, custody, deadline)
    if stopped(reader, deadline):
        raise OSError("provider lifecycle ended before startup")
    os.close(reader)
    os.set_inheritable(errors, False)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    # Match Popen(restore_signals=True). This bootstrap's Python interpreter
    # ignores these signals; a native CLI must receive their original defaults.
    for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
        if (sig := getattr(signal, name, None)) is not None:
            signal.signal(sig, signal.SIG_DFL)
    os.execvpe(argv[0], argv, os.environ)


if __name__ == "__main__":
    try:
        start(
            int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
        )
    except OSError as exc:
        # Match Popen's startup-error contract without mixing diagnostics into the
        # provider's stdout/stderr. The owner closed its copy before acknowledging.
        os.write(int(sys.argv[2]), f"{exc.errno or 0}\n{str(exc)[:4096]}".encode())
        sys.exit(127)
