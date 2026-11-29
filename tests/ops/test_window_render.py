"""Host config drives every rendered process and calendar, without installing jobs."""

import plistlib
import subprocess

import pytest

from mi.ops import OPS_DIR
from mi.ops.config import COLLECTOR_KINDS, ConfigError, parse_config
from mi.ops.render import render_plists
from tests.ops.conftest import FakeHost, fake_host_config, install_rendered, host1_raw, write_exe
from tests.ops.test_render import source_env


def test_host_window_defaults_and_per_kind_daytime_defaults():
    raw = host1_raw()
    raw.pop("window")
    raw.pop("collectors")
    cfg = parse_config(raw)
    assert (cfg.window.start, cfg.window.end, cfg.window.timezone, cfg.window.grace_seconds) == (
        "00:30",
        "07:00",
        "Europe/Zurich",
        600,
    )
    assert {k: v.daytime for k, v in cfg.collectors.items()} == {
        "web": "off",
        "rss": "light",
        "telegram": "light",
        "imap": "off",
        "disclosures": "off",
    }


@pytest.mark.parametrize(
    "section,value",
    [
        ("window", {"start": "25:00"}),
        ("window", {"timezone": "bad/zone"}),
        ("window", {"grace_seconds": -1}),
        ("collectors.web", {"daytime": "light"}),
        ("collectors.rss", {"daytime": "fast"}),
    ],
)
def test_invalid_host_window_or_daytime_config_is_rejected(section, value):
    raw = host1_raw()
    if section.startswith("collectors."):
        raw["collectors"][section.split(".")[1]].update(value)
    else:
        raw[section].update(value)
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_render_batches_at_window_start_light_hourly_services_gate_and_backup_stays_inside(
    fake_host: FakeHost,
) -> None:
    cfg = fake_host_config(
        fake_host.base,
        fake_host.stub_bin,
        window={
            "start": "01:15",
            "end": "06:30",
            "timezone": "Europe/Zurich",
            "grace_seconds": 900,
        },
        collectors={kind: {"enabled": True} for kind in COLLECTOR_KINDS},
        redistribution={"premium_bodies": "allow", "premium_summary_grace_days": 7},
    )
    out = fake_host.base / "window-rendered"
    install_rendered(cfg, out)
    plists = {
        path.name: plistlib.loads(path.read_bytes())
        for path in (out / "LaunchAgents").glob("*.plist")
    }
    for kind in COLLECTOR_KINDS:
        plist = plists[f"com.mi.collect-{kind}.plist"]
        assert plist["StartCalendarInterval"] == {"Hour": 1, "Minute": 15}
        if kind in {"rss", "telegram"}:
            assert plist["StartInterval"] == 3600
        else:
            assert "StartInterval" not in plist
    for name in ["session-probes", "annotation-panel"]:
        assert plists[f"com.mi.{name}.plist"]["StartCalendarInterval"] == {"Hour": 1, "Minute": 15}
    assert plists["com.mi.backup.plist"]["StartCalendarInterval"] == {"Hour": 3, "Minute": 15}
    expected_env = {
        "MI_WINDOW_START": "01:15",
        "MI_WINDOW_END": "06:30",
        "MI_WINDOW_GRACE_SECONDS": "900",
        "MI_WINDOW_TIMEZONE": "Europe/Zurich",
        "MI_COLLECT_DAYTIME_RSS": "light",
        "MI_PREMIUM_BODIES": "allow",
        "MI_PREMIUM_SUMMARY_GRACE_DAYS": "7",
    }
    for plist in plists.values():
        env = plist["EnvironmentVariables"]
        assert {key: env[key] for key in expected_env} == expected_env
        for key in cfg.cache_env:
            assert env[key].startswith(str(cfg.data_root) + "/")
    assert plists["com.mi.workers.plist"]["KeepAlive"]["PathState"]

    print_env = "\n".join(f"printenv {key}" for key in expected_env)
    assert source_env(cfg.env_file, print_env).splitlines() == list(expected_env.values())

    (cfg.repo / "ops").symlink_to(OPS_DIR, target_is_directory=True)
    write_exe(
        cfg.mi_bin,
        f"""#!/bin/bash
set -eu
exec >"$MI_PG_ROOT/rss-$2"
printf '%s\\n' "$@"
{print_env}
""",
    )
    rss = plists["com.mi.collect-rss.plist"]
    result = subprocess.run(
        rss["ProgramArguments"],
        env=fake_host.env(**rss["EnvironmentVariables"]),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + (cfg.log_dir / "collect-rss.log").read_text()
    for phase in ("schedule", "work"):
        assert (cfg.pg_root / f"rss-{phase}").read_text().splitlines() == [
            "collect",
            phase,
            "--kind",
            "rss",
            *expected_env.values(),
        ]


def test_backup_moves_to_start_when_custom_window_excludes_old_time():
    raw = host1_raw()
    raw["window"].update(start="04:15", end="05:00")
    cfg = parse_config(raw)
    backup = plistlib.loads(
        render_plists(cfg, OPS_DIR / "templates")["com.mi.backup.plist"].encode()
    )
    assert backup["StartCalendarInterval"] == {"Hour": 4, "Minute": 15}
