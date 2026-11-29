"""Provider CLI runner: same user/login, allowlisted env, process group, temporary cwd.

Model tools are disabled by each adapter. This module deliberately adds no filesystem or
process-visibility boundary: the owner's ruling accepts same-user access and login reuse.
"""

from __future__ import annotations

import contextlib
import errno
import os
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from mi.core.guard import check_data_root
from mi.core.settings import Settings
from mi.llm.types import LLMTimeout, NotConfigured, ProviderError, SandboxError

# Only explicitly allowed session/provider variables reach child processes.
BASE_ENV_KEYS = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "TERM",
    "__CF_USER_TEXT_ENCODING",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "https_proxy",
    "http_proxy",
    "no_proxy",
)
KILL_GRACE_S = 5.0
DRAIN_S = 2.0
_POLL_S = 0.05
_CHUNK = 65536


def data_root() -> Path:
    if not os.environ.get("MI_DATA_ROOT"):
        raise NotConfigured("MI_DATA_ROOT is not set")
    # Settings is fresh: an unavailable/reconfigured volume must never use a cached root.
    return check_data_root(Settings())


def scrubbed_env(
    keep: Iterable[str] = (), extra: Mapping[str, str] | None = None
) -> dict[str, str]:
    env = {k: os.environ[k] for k in (*BASE_ENV_KEYS, *keep) if k in os.environ}
    env.update(extra or {})
    return env


@dataclass(frozen=True)
class Workspace:
    """`cwd` is empty and is the subprocess working dir; `io` holds our schema/output files."""

    cwd: Path
    io: Path
    tmp: Path

    @property
    def root(self) -> Path:
        return self.cwd.parent


@contextlib.contextmanager
def workspace() -> Iterator[Workspace]:
    """A fresh workspace under MI_DATA_ROOT/tmp/llm, removed afterwards.

    If it cannot be removed the caller hears about it: SandboxError after a successful call,
    a note on the exception otherwise (its type is kept, so failover still works).
    """
    base = private_dir(data_root(), "tmp", "llm")
    root = Path(tempfile.mkdtemp(prefix="call-", dir=base))
    try:
        ws = Workspace(cwd=root / "cwd", io=root / "io", tmp=root / "tmp")
        for p in (ws.cwd, ws.io, ws.tmp):
            p.mkdir(mode=0o700)
        yield ws
    except BaseException as exc:
        try:
            _remove_tree(root)
        except OSError as cleanup:
            exc.add_note(f"workspace {root} was not removed: {cleanup}")
        raise
    else:
        try:
            _remove_tree(root)
        except OSError as cleanup:
            raise SandboxError(f"workspace {root} was not removed: {cleanup}") from cleanup


def _remove_tree(root: Path) -> None:
    """Delete `root` even where the CLI made directories read-only. Never follows symlinks;
    raises OSError if something still cannot be removed."""
    if not os.path.lexists(root):  # the CLI may already have removed it
        return
    if root.is_symlink():  # or replaced it with a link
        root.unlink()
        return
    pending = [root]
    while pending:
        directory = pending.pop()
        os.chmod(directory, 0o700)  # a real directory: scandir said so and the CLI is gone
        with os.scandir(directory) as entries:
            pending += [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]
    shutil.rmtree(root)


# Keep workspace outputs and raw logs beneath their intended root; refuse symlinks and FIFOs.


def private_dir(root: Path, *parts: str) -> Path:
    """`root`/parts as plain directories, created (0700) where missing."""
    os.close(_open_dirs(root, parts, create=True))
    return root.joinpath(*parts)


def read_private(root: Path, relpath: str) -> str | None:
    """Text of the regular file `root`/relpath, or None if it does not exist."""
    data = read_private_bytes(root, relpath)
    return None if data is None else data.decode("utf-8")


def read_private_bytes(root: Path, relpath: str) -> bytes | None:
    """Bytes of the regular file, without following symlinks below the root."""
    *dirs, name = Path(relpath).parts
    try:
        dir_fd = _open_dirs(root, dirs, create=False)
    except FileNotFoundError:
        return None
    try:
        fd = _open_below(dir_fd, name, os.O_RDONLY | os.O_NONBLOCK)  # a FIFO must not block us
    except FileNotFoundError:
        return None
    finally:
        os.close(dir_fd)
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise SandboxError(f"{root / relpath} is not a regular file")
        return fh.read()


def append_private(root: Path, relpath: str) -> BinaryIO:
    """The regular file `root`/relpath opened for appending, created (0600) with its
    directories where missing."""
    *dirs, name = Path(relpath).parts
    dir_fd = _open_dirs(root, dirs, create=True)
    try:
        flags = os.O_WRONLY | os.O_APPEND | os.O_NONBLOCK  # nor block on a FIFO
        try:
            fd = _open_below(dir_fd, name, flags | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            # On macOS concurrent O_CREAT|O_NOFOLLOW opens can spuriously fail with ENOENT.
            # Separate exclusive creation from opening an existing file; neither follows links.
            fd = _open_below(dir_fd, name, flags)
        fh = os.fdopen(fd, "ab")
    finally:
        os.close(dir_fd)
    if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
        fh.close()
        raise SandboxError(f"{root / relpath} is not a regular file")
    return fh


def write_private(root: Path, relpath: str, text: str, *, durable: bool = False) -> None:
    """Replace `root`/relpath with `text`, creating its directories. A symlink in its place is
    replaced, not followed."""
    *dirs, name = Path(relpath).parts
    dir_fd = _open_dirs(root, dirs, create=True)
    temp = f".{name}.{uuid.uuid4().hex}.tmp"
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        with os.fdopen(_open_below(dir_fd, temp, flags), "wb") as fh:
            fh.write(text.encode("utf-8"))
            if durable:
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(temp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        if durable:
            os.fsync(dir_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp, dir_fd=dir_fd)
        os.close(dir_fd)


def _open_dirs(root: Path, parts: Iterable[str], *, create: bool) -> int:
    if create:
        root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts:
            if create:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=fd)
            parent, fd = fd, _open_below(fd, part, os.O_RDONLY | os.O_DIRECTORY)
            os.close(parent)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_below(dir_fd: int, name: str, flags: int, mode: int = 0o600) -> int:
    try:
        return os.open(name, flags | os.O_NOFOLLOW, mode, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):  # a symlink, or a file where a dir belongs
            raise SandboxError(f"refusing to follow {name!r}: not a plain file or dir") from exc
        raise


@dataclass(frozen=True)
class ProcResult:
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    latency_ms: int


def _kill_group(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


@contextlib.contextmanager
def _provider_process(
    argv: list[str], ws: Workspace, env: Mapping[str, str], stdin: str | None
) -> Iterator[tuple[subprocess.Popen[bytes], int | None]]:
    from mi.ops.window import execution_custody_fd, execution_deadline

    deadline = execution_deadline()
    proc = None
    descriptors: list[int] = []
    previous_mask = None
    try:
        if deadline is not None:
            # Establish the lifeline and retain Popen's handle before delivering
            # soft cancellation. Forced death is covered independently: kernel EOF
            # on the lifeline and the original deadline both stop the child owner.
            previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
            reader, writer = os.pipe()
            descriptors.extend((reader, writer))
            errors, error_writer = os.pipe()
            descriptors.extend((errors, error_writer))
            custody = os.dup(execution_custody_fd())
            descriptors.append(custody)
            command = [
                sys.executable,
                "-I",
                "-B",
                "-S",
                str(Path(__file__).with_name("_provider_start.py")),
                str(reader),
                str(error_writer),
                str(deadline),
                str(custody),
                *argv,
            ]
            inherited = (reader, error_writer, custody)
        else:
            # Direct callers retain the original executable and Popen contract.
            command, inherited, errors = argv, (), None
        proc = subprocess.Popen(
            command,
            cwd=ws.cwd,
            env=env,
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            pass_fds=inherited,
        )
        for fd in inherited:
            os.close(fd)
            descriptors.remove(fd)
        if previous_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        yield proc, errors
    finally:
        # This try was entered before process creation, and its handle is retained
        # before unmasking. Closing the lifeline also stops startup if exec has not
        # happened yet. Never release ownership before killing/reaping the leader.
        for fd in descriptors:
            os.close(fd)
        if proc is not None:
            _kill_group(proc.pid, signal.SIGKILL)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
            proc.wait()
        if previous_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


def run(
    argv: list[str],
    *,
    ws: Workspace,
    stdin: str | None,
    timeout_s: float,
    env_keep: Iterable[str] = (),
    env_extra: Mapping[str, str] | None = None,
) -> ProcResult:
    """Run as the same user, with an allowlisted environment and an empty working directory.

    Kill remaining processes in the call's group on exit or timeout. A helper that leaves
    that group cannot block output collection: pipe draining is bounded by DRAIN_S.
    """
    env = scrubbed_env(env_keep, {**(env_extra or {}), "TMPDIR": str(ws.tmp)})
    started = time.monotonic()
    from mi.ops.window import deadline_process_group

    try:
        with _provider_process(argv, ws, env, stdin) as (proc, errors):

            def stop_all() -> None:
                _kill_group(proc.pid, signal.SIGKILL)

            with deadline_process_group(proc.pid):
                out, err, timed_out = _communicate(
                    proc,
                    None if stdin is None else stdin.encode("utf-8"),
                    started + timeout_s,
                    stop_all,
                )
                stop_all()
                proc.wait()
                if errors is not None and (error := os.read(errors, 8192)):
                    number, _, message = error.decode("utf-8", errors="replace").partition("\n")
                    raise OSError(int(number), message)
    except FileNotFoundError as exc:
        raise NotConfigured(f"executable not found: {argv[0]}") from exc
    except OSError as exc:  # e.g. E2BIG when a prompt passed as an argument is too long
        raise ProviderError(f"cannot start {Path(argv[0]).name}: {exc}") from exc
    result = ProcResult(
        argv=list(argv),
        returncode=proc.returncode,
        stdout=out.decode("utf-8", errors="replace"),
        stderr=err.decode("utf-8", errors="replace"),
        latency_ms=int((time.monotonic() - started) * 1000),
    )
    name = Path(argv[0]).name
    if timed_out:
        raise _with_output(LLMTimeout(f"{name} timed out after {timeout_s:g}s"), result)
    return result


def _with_output(error: ProviderError, proc: ProcResult) -> ProviderError:
    """`error` carrying `proc`, what the CLI wrote before it failed, for the raw log."""
    error.proc = proc  # type: ignore[attr-defined]
    return error


def _communicate(
    proc: subprocess.Popen[bytes],
    data: bytes | None,
    deadline: float,
    stop_all: Callable[[], None],
) -> tuple[bytes, bytes, bool]:
    """Feed stdin and collect stdout/stderr until the leader is gone and the pipes drained.

    Returns (stdout, stderr, timed_out). Every wait is bounded by `deadline`, KILL_GRACE_S,
    and DRAIN_S; nothing here blocks on a pipe.
    """
    assert proc.stdout is not None and proc.stderr is not None
    pgid = proc.pid  # start_new_session makes the child its own group leader
    chunks: dict[int, list[bytes]] = {proc.stdout.fileno(): [], proc.stderr.fileno(): []}
    sel = selectors.DefaultSelector()
    for fd in chunks:
        os.set_blocking(fd, False)
        sel.register(fd, selectors.EVENT_READ)
    pending = memoryview(data or b"")
    if proc.stdin is not None:
        if pending:
            os.set_blocking(proc.stdin.fileno(), False)
            sel.register(proc.stdin.fileno(), selectors.EVENT_WRITE)
        else:
            proc.stdin.close()
    timed_out = False
    stop_at: float | None = None  # set once the group is dead: read what is left until then
    try:
        while True:
            now = time.monotonic()
            if stop_at is None:
                if proc.poll() is not None:
                    stop_all()  # the CLI is gone: kill whatever it left behind
                    stop_at = time.monotonic() + DRAIN_S
                elif now >= deadline and not timed_out:
                    timed_out = True
                    _kill_group(pgid, signal.SIGTERM)
                    deadline = now + KILL_GRACE_S
                elif now >= deadline:
                    stop_all()
                    proc.wait()
                    continue
            elif now >= stop_at or not sel.get_map():
                break
            if not sel.get_map():
                time.sleep(_POLL_S)
                continue
            for key, _ in sel.select(_POLL_S):
                fd = key.fd
                if key.events & selectors.EVENT_WRITE:
                    try:
                        pending = pending[os.write(fd, pending[:_CHUNK]) :]
                    except BlockingIOError:
                        continue
                    except OSError:  # EPIPE: the CLI stopped reading
                        pending = pending[:0]
                    if not pending:
                        sel.unregister(fd)
                        proc.stdin.close()  # type: ignore[union-attr]
                    continue
                try:
                    chunk = os.read(fd, _CHUNK)
                except BlockingIOError:
                    continue
                if chunk:
                    chunks[fd].append(chunk)
                else:
                    sel.unregister(fd)
    finally:
        sel.close()
    out, err = (b"".join(chunks[f.fileno()]) for f in (proc.stdout, proc.stderr))
    return out, err, timed_out
