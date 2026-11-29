"""Q10d round 1: the launch breaker holds across processes, not only inside one.

``collect work`` drains the jobs that are due and exits; launchd starts a fresh interpreter 60 s
later (``KeepAlive`` with a throttle). A breaker that counted in memory began again with every
worker: a replay of 27 queued web visits made 27 driver starts over nine workers. These tests run
real, fresh Python processes that share one data root, each doing what a worker does for a visit
(``BrowserClient.get``) against a driver that dies at start, and count how many drivers were
started in total (one line per start in a file).

Concurrency: processes that start together queue on the global browser slot; the breaker is asked
again once a process has the slot, so launches queued behind failing ones do not start a driver.
After the cooldown exactly one process probes; the others stay suspended.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

DRIVER_DIED = "Connection.init: Connection closed while reading from the driver"

# argv: data root, counter file, visits, wall-clock offset (s), mode (dead|healthy), start delay (s)
WORKER = textwrap.dedent(
    f"""
    import os, sys, time
    from pathlib import Path
    from mi.collectors.browser import BrowserClient, BrowserSettings
    from mi.collectors.browser_guard import (
        BrowserLaunchSuspendedError, BrowserLimits, BrowserUnavailableError,
    )
    from tests.collectors.fake_browser_processes import ProcessLauncher
    from tests.collectors.test_browser import HEALTHY, URL

    root, counter = Path(sys.argv[1]), Path(sys.argv[2])
    visits, offset, mode, delay = int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], float(sys.argv[6])

    class DeadDriver:
        def __call__(self):
            return self
        def __enter__(self):
            with open(counter, "a") as handle:
                handle.write(f"{{os.getpid()}}\\n")
            time.sleep(delay)
            raise RuntimeError({DRIVER_DIED!r})
        def __exit__(self, *exc):
            return None

    launcher = ProcessLauncher()
    launcher.world.page(URL, HEALTHY)
    if mode == "healthy":
        inner = launcher.factory
        def factory():
            with open(counter, "a") as handle:
                handle.write(f"{{os.getpid()}}\\n")
            return inner()
    else:
        factory = DeadDriver()

    for _ in range(visits):
        client = BrowserClient(
            BrowserSettings(
                data_root=root, delay_seconds=0, timeout_seconds=2.0,
                limits=BrowserLimits.from_env(),  # what a worker has: the knobs of its environment
            ),
            playwright_factory=factory,
            hop_transport=launcher.world.hop_transport(),
            sleep=lambda _s: None,
            wall_clock=lambda: time.time() + offset,
        )
        try:
            client.get(URL)
            print("ok", flush=True)
        except BrowserLaunchSuspendedError:
            print("suspended", flush=True)
        except BrowserUnavailableError:
            print("failed", flush=True)
        finally:
            client.close()
    launcher.cleanup()
    """
)


def spawn(
    root: Path,
    counter: Path,
    *,
    visits: int = 1,
    offset: float = 0.0,
    mode: str = "dead",
    delay: float = 0.0,
    failures: int = 3,
) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            WORKER,
            str(root),
            str(counter),
            str(visits),
            str(offset),
            mode,
            str(delay),
        ],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={
            **os.environ,
            "MI_BROWSER_MIN_FREE_MB": "0",
            "MI_BROWSER_SLOT_WAIT_SECONDS": "60",
            "MI_BROWSER_START_FAILURES": str(failures),
            "MI_BROWSER_START_COOLDOWN_SECONDS": "600",
        },
    )


def outcomes(proc: subprocess.Popen) -> list[str]:
    out, err = proc.communicate(timeout=120)
    assert proc.returncode == 0, err
    return out.split()


def starts(counter: Path) -> int:
    return len(counter.read_text().split()) if counter.exists() else 0


def test_the_worker_restart_pattern_makes_three_driver_starts_not_twenty_seven(
    tmp_path: Path,
) -> None:
    """Nine workers one after the other, each draining three queued visits and exiting."""
    counter = tmp_path / "starts"
    seen: list[str] = []
    for _ in range(9):
        seen += outcomes(spawn(tmp_path / "root", counter, visits=3))
    assert starts(counter) == 3
    assert seen == ["failed"] * 3 + ["suspended"] * 24


def test_processes_started_together_start_no_more_drivers_than_the_limit_allows(
    tmp_path: Path,
) -> None:
    """Six workers begin at once on one data root, the driver of each takes a moment to die. They
    queue on the one browser slot; once the first two have failed, the rest are suspended after
    their wait, before any driver is started."""
    counter = tmp_path / "starts"
    procs = [spawn(tmp_path / "root", counter, delay=0.4, failures=2) for _ in range(6)]
    seen = [outcome for proc in procs for outcome in outcomes(proc)]
    assert starts(counter) == 2
    assert sorted(seen) == ["failed"] * 2 + ["suspended"] * 4


def test_after_the_cooldown_exactly_one_process_probes(tmp_path: Path) -> None:
    root, counter = tmp_path / "root", tmp_path / "starts"
    assert outcomes(spawn(root, counter, visits=3)) == ["failed"] * 3
    assert outcomes(spawn(root, counter, offset=300)) == ["suspended"]  # still cooling down
    assert starts(counter) == 3
    # ten minutes later, four workers begin together: one makes the probe, whose driver also dies
    procs = [spawn(root, counter, offset=601, delay=0.5) for _ in range(4)]
    seen = [outcome for proc in procs for outcome in outcomes(proc)]
    assert starts(counter) == 4
    assert sorted(seen) == ["failed", "suspended", "suspended", "suspended"]
    # and its failure suspended launching again at once, for another cooldown
    assert outcomes(spawn(root, counter, offset=602)) == ["suspended"]
    assert starts(counter) == 4


def test_a_probe_that_succeeds_in_another_process_reopens_launching_for_all(
    tmp_path: Path,
) -> None:
    root, counter = tmp_path / "root", tmp_path / "starts"
    assert outcomes(spawn(root, counter, visits=3)) == ["failed"] * 3
    assert outcomes(spawn(root, counter, offset=601, mode="healthy")) == ["ok"]
    # the next worker needs no cooldown: the breaker is closed, and its count began again
    assert outcomes(spawn(root, counter, visits=4, offset=602)) == ["failed"] * 3 + ["suspended"]
    assert starts(counter) == 3 + 1 + 3


def test_the_data_roots_do_not_share_a_breaker(tmp_path: Path) -> None:
    counter = tmp_path / "starts"
    assert outcomes(spawn(tmp_path / "a", counter, visits=3)) == ["failed"] * 3
    assert outcomes(spawn(tmp_path / "b", counter, visits=1)) == ["failed"]
