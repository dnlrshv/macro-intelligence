"""Q10d: the stop path through the LaunchAgent wrapper.

``launchctl stop`` / ``kickstart -k`` sends SIGTERM to ``mi-service``, which forwards it to the
service (as SIGTERM) and waits; launchd SIGKILLs the job after ``ExitTimeOut`` (60 s for the jobs
that can have a browser open, tests/ops/test_browser_job_exit_timeout.py). A collector with a
browser open must close Chromium and delete its profile in that time.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from mi.ops import OPS_DIR
from tests.collectors.fake_browser_processes import wait_until_dead
from tests.collectors.test_browser_stop_path import STOP_CHILD
from tests.ops.conftest import FakeHost, write_exe
from tests.ops.test_service_start_resilience import service_log

REPO = Path(__file__).resolve().parents[2]


def log_text(host: FakeHost) -> str:
    try:
        return service_log(host, "session-probes")
    except FileNotFoundError:
        return ""  # the wrapper has not opened its log yet


def test_launchd_stop_closes_the_collectors_chromium_and_deletes_its_profile(
    fake_host: FakeHost, tmp_path: Path
) -> None:
    """mi-service session-probes (a browser service) running a client with Chromium open gets
    SIGTERM: Chromium is asked to close, the profile and the per-run directory are gone, the
    stop is logged as a stop, not as a failure."""
    cfg = fake_host.cfg
    closed = tmp_path / "closed"
    closed.mkdir()
    child = tmp_path / "child.py"
    child.write_text(STOP_CHILD)
    write_exe(
        cfg.mi_bin,
        "#!/bin/bash\n"
        f"cd {REPO}\n"
        f"export MI_FAKE_CLOSED_DIR={closed} MI_BROWSER_MIN_FREE_MB=0 PYTHONPATH={REPO}\n"
        f"exec {sys.executable} {child} {cfg.data_root}\n",
    )
    proc = subprocess.Popen(
        [
            "/bin/bash",
            str(OPS_DIR / "bin" / "mi-service"),
            "session-probes",
            str(fake_host.env_file),
        ],
        env=fake_host.env(),
        start_new_session=True,
    )
    group = 0
    try:
        deadline = time.monotonic() + 60
        ready: list[str] = []
        while time.monotonic() < deadline and not ready:
            lines = [ln for ln in log_text(fake_host).splitlines() if "READY" in ln]
            ready = lines[-1].split()[-3:] if lines else []
            time.sleep(0.1)
        assert ready, log_text(fake_host)
        group, profile = int(ready[1]), Path(ready[2])
        assert profile.is_dir()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=45) == 128 + signal.SIGTERM
        assert wait_until_dead(group) == []
        assert len(list(closed.glob("closed-*"))) == 1  # closed, not killed
        assert not profile.exists()
        base = cfg.data_root / "browser-tmp"
        assert [p.name for p in base.glob("playwright*")] == []
        log = service_log(fake_host, "session-probes")
        assert "stopped by a signal" in log and "exited with status" not in log
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        if group:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
