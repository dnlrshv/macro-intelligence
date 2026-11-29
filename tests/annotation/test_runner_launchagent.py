"""The weekly annotation scheduler must remain an Aqua user LaunchAgent."""

import plistlib

from mi.ops import OPS_DIR
from mi.ops.config import parse_config
from mi.ops.render import render_plists
from tests.ops.conftest import host1_raw


def test_nightly_annotation_launchagent_aqua_guarded_paths_and_no_timeout():
    cfg = parse_config(host1_raw())
    plist = plistlib.loads(
        render_plists(cfg, OPS_DIR / "templates")["com.mi.annotation-panel.plist"].encode()
    )
    root = str(cfg.data_root)
    assert plist["LimitLoadToSessionType"] == "Aqua"
    assert plist["ProgramArguments"][4] == "annotation-panel"
    assert plist["ProgramArguments"][3].endswith("/ops/bin/mi-service")
    assert plist["Nice"] == 15
    assert plist["StartCalendarInterval"] == {"Hour": 0, "Minute": 30}
    env = plist["EnvironmentVariables"]
    for key in ["UV_CACHE_DIR", "XDG_CACHE_HOME", "TMPDIR"]:
        assert env[key].startswith(root + "/")
    assert env["MI_DATA_ROOT"] == root
    assert plist["StandardOutPath"] == plist["StandardErrorPath"] == "/dev/null"
    assert not {"UserName", "RunAtLoad", "ExitTimeOut", "TimeOut"} & plist.keys()
    assert "MI_ALLOW_ANY_DATA_ROOT" not in env
