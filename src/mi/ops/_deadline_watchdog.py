"""Independent POSIX deadline with worker liveness and pre-exec custody channels.

Keep this stdlib-only so it starts without loading the application, clients or config.
"""

import array
import os
import select
import signal
import socket
import sys
import time
from contextlib import suppress


def register(custody: socket.socket, groups: set[int], deadline: float) -> None:
    """Accept a group and acknowledge on its private, one-use reply pipe."""
    rights = array.array("i")
    data, ancillary, flags, _ = custody.recvmsg(64, socket.CMSG_SPACE(rights.itemsize))
    for level, kind, value in ancillary:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            rights.frombytes(value)
    try:
        if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(rights) != 1:
            return
        group = int(data)
        if group <= 1 or time.monotonic() >= deadline:
            return
        groups.add(group)
        # Custody is retained even when the sender dies before reading the ack.
        with suppress(BrokenPipeError):
            os.write(rights[0], b"1")
    finally:
        for fd in rights:
            os.close(fd)


def watch(reader: int, parent: int, deadline: float, custody_fd: int) -> None:
    groups: set[int] = set()
    pending = b""
    expired = False
    custody = socket.socket(fileno=custody_fd)
    try:
        while True:
            remaining = max(0.0, deadline - time.monotonic())
            # Observe completed lifecycles (EOF) even if the OS scheduled us late.
            ready = select.select([reader, custody], [], [], remaining)[0]
            if not ready:
                expired = True
                break
            # This pipe has ONLY the worker's writer. Bootstrap/owner copies of
            # the registration socket must never conceal worker death (EOF).
            if reader in ready:
                data = os.read(reader, 65536)
                if not data:
                    break
                pending += data
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    group = int(line[1:])
                    if line[:1] == b"+":
                        groups.add(group)
                    else:
                        groups.discard(group)
            if time.monotonic() >= deadline:
                expired = True
                break
            if custody in ready:
                register(custody, groups, deadline)
    finally:
        custody.close()
        for group in groups:
            # The fallback owner can kill the same group concurrently. macOS
            # may report EPERM for a group containing only unreaped zombies.
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        if expired and os.getppid() == parent:
            os.kill(parent, signal.SIGKILL)


if __name__ == "__main__":
    watch(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]))
