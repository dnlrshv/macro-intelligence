"""Q10d: launchd gives a job that can have a browser open 60 s (``ExitTimeOut``) to stop.

``launchctl stop`` / ``kickstart -k`` sends SIGTERM and SIGKILLs the job after ``ExitTimeOut``
(launchd's default is 20 s). A collector with a browser open closes Chromium and removes its
profile on SIGTERM (tests/ops/test_browser_stop_path.py) and needs the time to do it.
"""

from __future__ import annotations

import copy
import plistlib

import pytest

from mi.ops import OPS_DIR
from mi.ops.config import COLLECTOR_KINDS, parse_config
from mi.ops.render import render_plists
from tests.ops.conftest import host1_raw


def plists() -> dict[str, dict]:
    raw = copy.deepcopy(host1_raw())
    for kind in COLLECTOR_KINDS:
        raw["collectors"][kind]["enabled"] = True
    cfg = parse_config(raw)
    return {
        name: plistlib.loads(text.encode())
        for name, text in render_plists(cfg, OPS_DIR / "templates").items()
    }


@pytest.mark.parametrize("job", ["collect-web", "collect-rss", "session-probes", "health-watch"])
def test_jobs_that_can_have_a_browser_open_get_a_60_s_exit_timeout(job: str) -> None:
    rendered = plists()
    assert rendered[f"com.mi.{job}.plist"]["ExitTimeOut"] == 60


def test_the_annotation_panel_and_backup_keep_launchd_defaults() -> None:
    rendered = plists()
    assert "ExitTimeOut" not in rendered["com.mi.annotation-panel.plist"]
    assert "ExitTimeOut" not in rendered["com.mi.backup.plist"]
