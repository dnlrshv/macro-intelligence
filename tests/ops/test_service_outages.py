"""Q10c: volume outages through the LaunchAgent entry point as rendered (review round 2).

Every plist runs ``/bin/bash -c LAUNCHER <checkout>/ops/bin/mi-service <service> <env file>``
with its EnvironmentVariables. The checkout and the environment file live on the Postgres volume;
the service logs, the Telegram token and the alert state on the data volume. Here an outage is
what launchd meets: the volume's contents are gone (its mount point is an empty directory left on
the boot disk, or there is none) and the mount table no longer lists it; each command is the
rendered ProgramArguments, run with the rendered environment only.

What holds (docs/ops.md, "exit 78"):

* nothing is written under an unmounted mount point, by the launcher or by mi-service, and the
  launcher writes no file anywhere;
* every refusal reaches syslog as a whole record (time, service, invocation id, reason);
* while either volume is missing no alert can be sent (the watcher's code and configuration are
  on the Postgres volume, its token and state on the data volume), but the first watcher run once
  both are back recovers those refusals from syslog and reports them.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from mi.ops import OPS_DIR
from tests.ops.conftest import FAKE_MI, FakeHost, write_exe
from tests.ops.test_render import load_plist
from tests.ops.test_service_start_resilience import WATCHER, sent_alerts, service_log

# The agents launchd starts during an outage: calendar and interval jobs. The long-running ones
# have PathState on both volumes' markers, so launchd does not start them then.
JOBS = ("backup", "session-probes", "health-watch")


def install_checkout(host: FakeHost) -> None:
    """The checkout on the Postgres volume holds ops/, as deployed."""
    for part in ("bin", "lib"):
        shutil.copytree(OPS_DIR / part, host.cfg.repo / "ops" / part)


def launchd(host: FakeHost, service: str) -> subprocess.CompletedProcess:
    """Run the agent the way launchd does: its ProgramArguments with its EnvironmentVariables
    (and the stubs' mount table)."""
    plist = load_plist(host.base / "rendered", service)
    env = {**plist["EnvironmentVariables"], "STUB_MOUNTS": str(host.mounts)}
    env["HOME"] = os.environ.get("HOME", "/")
    # The first watcher run in a fresh checkout compiles mi's whole CLI (about 30 s on host3):
    # be generous, the agents themselves have no such limit.
    return subprocess.run(
        plist["ProgramArguments"], env=env, capture_output=True, text=True, timeout=900
    )


def take_offline(host: FakeHost, volume: Path, *, mount_point_left: bool) -> Path:
    """The volume is unmounted: its contents gone, its mount point an empty directory (or none),
    and only the other volume in the mount table."""
    away = volume.with_name(volume.name + ".offline")
    volume.rename(away)
    if mount_point_left:
        volume.mkdir()
    other = host.cfg.pg_volume if volume == host.cfg.data_volume else host.cfg.data_volume
    host.mount((other, "apfs"))
    return away


def bring_back(host: FakeHost, volume: Path, away: Path) -> list[str] | None:
    """Remount ``volume``; returns what was written under its mount point meanwhile (``None``:
    the mount point itself was created)."""
    written: list[str] | None = []
    if volume.is_dir() and not volume.is_symlink():
        written = sorted(str(p) for p in volume.rglob("*"))
        shutil.rmtree(volume)
    elif os.path.lexists(volume):
        written = None
    away.rename(volume)
    host.mount_both()
    return written


def tree(path: Path) -> dict[str, int]:
    return {str(p): p.lstat().st_size for p in sorted(path.rglob("*"))}


def syslog_records(host: FakeHost) -> list[str]:
    """The messages the logger stub got (``logger -t TAG -- MESSAGE``)."""
    path = Path(f"{host.mounts}.logger")
    if not path.exists():
        return []
    return [line.partition(" -- ")[2] for line in path.read_text().splitlines()]


@pytest.fixture
def deployed(fake_host: FakeHost) -> FakeHost:
    install_checkout(fake_host)
    write_exe(fake_host.cfg.mi_bin, WATCHER)
    return fake_host


def test_the_rendered_entry_point_runs_mi_service_from_the_checkout(deployed: FakeHost) -> None:
    from mi.ops.render import LAUNCHER

    cfg = deployed.cfg
    write_exe(cfg.mi_bin, FAKE_MI)
    plist = load_plist(deployed.base / "rendered", "workers")
    assert plist["ProgramArguments"][:3] == ["/bin/bash", "-c", LAUNCHER]
    result = launchd(deployed, "workers")
    assert result.returncode == 0, result.stderr
    assert (cfg.pg_root / "mi-args").read_text().split() == cfg.service_args("workers")
    log = service_log(deployed)
    assert "starting workers" in log and "exited cleanly" in log


@pytest.mark.parametrize("mount_point_left", [True, False], ids=["empty-mount-point", "none"])
def test_a_postgres_volume_outage_is_refused_on_record_and_reported_after_it(
    deployed: FakeHost, mount_point_left: bool
) -> None:
    """Review round 2: the rendered watcher command exited 127 without the Postgres volume, as
    every calendar agent did: bash found no wrapper (the checkout is on that volume) and nothing
    recorded why. The launcher now refuses as mi-service does, exit 78 with the whole record in
    syslog, writing nothing; once the volume is back the first watcher run reports it."""
    cfg = deployed.cfg
    data_before = tree(cfg.data_volume)
    away = take_offline(deployed, cfg.pg_volume, mount_point_left=mount_point_left)
    try:
        for service in JOBS:
            for _ in range(3):
                result = launchd(deployed, service)
                assert result.returncode == 78, result.stderr
                assert f"mi-service[{service}:" in result.stderr
                assert "ops/bin/mi-service is missing (is its volume mounted?)" in result.stderr
    finally:
        written = bring_back(deployed, cfg.pg_volume, away)
    assert written == []  # nothing under the unmounted mount point
    assert tree(cfg.data_volume) == data_before  # and the launcher wrote nothing anywhere
    records = syslog_records(deployed)
    assert len(records) == 3 * len(JOBS) and all(" exit 78: refused: " in r for r in records)
    result = launchd(deployed, "health-watch")
    assert result.returncode == 0, result.stderr + service_log(deployed, "health-watch")
    messages = sent_alerts(deployed)
    for service in JOBS:
        assert any(
            m.startswith(f"service {service}: 3 consecutive failed start(s)")
            and "ops/bin/mi-service is missing" in m
            for m in messages
        ), messages


@pytest.mark.parametrize("mount_point_left", [True, False], ids=["empty-mount-point", "none"])
def test_a_data_volume_outage_is_reported_by_the_first_watch_after_it(
    deployed: FakeHost, mount_point_left: bool
) -> None:
    """Review round 2: with the data volume missing, the agents' refusals reached syslog only,
    as they must (no file may be written under the mount point, and the token is on that volume),
    and the first watcher run after the remount reported none of them although docs/ops.md said
    it would. It now recovers them from syslog, keeps them under the data root, and reports."""
    cfg = deployed.cfg
    away = take_offline(deployed, cfg.data_volume, mount_point_left=mount_point_left)
    try:
        for service in JOBS:
            for _ in range(3):
                result = launchd(deployed, service)
                assert result.returncode == 78, result.stderr
                assert "mounted?" in result.stderr
    finally:
        written = bring_back(deployed, cfg.data_volume, away)
    assert written == []  # nothing under the unmounted mount point
    assert len(syslog_records(deployed)) == 3 * len(JOBS)
    result = launchd(deployed, "health-watch")
    assert result.returncode == 0, result.stderr + service_log(deployed, "health-watch")
    messages = sent_alerts(deployed)
    for service in JOBS:
        assert any(
            m.startswith(f"service {service}: 3 consecutive failed start(s)")
            and f"refused: {cfg.data_root} does not exist (is {cfg.data_volume} mounted?)" in m
            for m in messages
        ), messages
    # kept for the next runs, which do not send them again within the repeat interval
    kept = json.loads((cfg.data_root / "health" / "recovered-refusals.json").read_text())
    assert len(kept["records"]) == 3 * len(JOBS)
    assert launchd(deployed, "health-watch").returncode == 0
    assert sent_alerts(deployed) == messages


def test_a_missing_environment_file_is_on_record_and_reported_once_it_is_back(
    deployed: FakeHost,
) -> None:
    """Review round 2 removed the rendered environment with both volumes in place: every agent,
    the watcher too, refused and the service logs stayed empty. The environment file is where
    the data volume, the log directory and the Telegram chats are configured, so without it no
    agent knows where it may write or whom to tell (in a real Postgres-volume outage the checkout
    is gone with it: see above). Its refusals are on record in syslog, and the first watcher run
    with the file back reports them."""
    cfg = deployed.cfg
    saved = cfg.env_file.read_bytes()
    cfg.env_file.unlink()
    for service in JOBS:
        for _ in range(3):
            result = launchd(deployed, service)
            assert result.returncode == 78
            assert "environment file" in result.stderr and "is missing" in result.stderr
    assert not cfg.log_dir.exists() and not (cfg.data_root / "health").exists()
    cfg.env_file.write_bytes(saved)
    result = launchd(deployed, "health-watch")
    assert result.returncode == 0, result.stderr + service_log(deployed, "health-watch")
    messages = sent_alerts(deployed)
    for service in ("backup", "session-probes"):
        assert any(
            m.startswith(f"service {service}: 3 consecutive failed start(s)")
            and f"environment file '{cfg.env_file}' is missing" in m
            for m in messages
        ), messages


def test_the_launcher_never_evaluates_the_paths_it_is_given(tmp_path: Path) -> None:
    from mi.ops.render import LAUNCHER

    stubs = tmp_path / "stubs"
    write_exe(stubs / "logger", f'#!/bin/bash\necho "$*" >>{tmp_path}/logged\n')
    evil = tmp_path / "a$(touch PWNED)`touch PWNED2`;touch PWNED3" / "mi-service"
    result = subprocess.run(
        ["/bin/bash", "-c", LAUNCHER, str(evil), "backup", "env"],
        cwd=tmp_path,
        env={"PATH": f"{stubs}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 78
    assert not list(tmp_path.glob("PWNED*"))
    assert f"refused: {evil} is missing" in (tmp_path / "logged").read_text()
