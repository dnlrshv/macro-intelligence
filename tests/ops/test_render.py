"""`mi ops render`: LaunchAgents, service environment, Postgres config, tailscale serve."""

from __future__ import annotations

import copy
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mi.core.guard import DataRootError
from mi.ops.config import LOCALE, SERVICES, load_config, parse_config
from mi.ops.render import LAUNCHER, RenderError, render, render_template, xml_escape
from tests.ops.conftest import HOST1_TOML, host1_raw

DATA_MARKER = "/Volumes/mi-archive/market-intelligence/.mi-data-root"
PG_MARKER = "/Volumes/mi-fast/market-intelligence/.mi-data-root"


@pytest.fixture
def rendered(tmp_path: Path) -> Path:
    render(load_config(HOST1_TOML), tmp_path / "out", root=tmp_path)
    return tmp_path / "out"


def load_plist(rendered: Path, name: str) -> dict:
    return plistlib.loads((rendered / "LaunchAgents" / f"com.mi.{name}.plist").read_bytes())


def source_env(env_file: Path, expr: str) -> str:
    """Evaluate ``expr`` in bash after sourcing ``env_file``."""
    out = subprocess.run(
        ["/bin/bash", "-c", f'set -eu; source "$1"; {expr}', "_", str(env_file)],
        capture_output=True,
        text=True,
        check=True,
        env={"HOME": "/nonexistent"},
    )
    return out.stdout


def test_renders_every_launch_agent(rendered: Path) -> None:
    names = sorted(p.name for p in (rendered / "LaunchAgents").iterdir())
    assert names == sorted(
        f"com.mi.{s}.plist"
        for s in (*SERVICES, "backup", "session-probes", "annotation-panel", "health-watch")
    )
    for svc in ("postgres", "api", "mcp", "telegram", "workers", "scheduler"):
        plist = load_plist(rendered, svc)
        assert plist["Label"] == f"com.mi.{svc}"
        assert plist["LimitLoadToSessionType"] == "Aqua"  # gui/501 user session
        assert plist["ProgramArguments"] == [
            "/bin/bash",
            "-c",
            LAUNCHER,  # runs the next three, or refuses (exit 78) when the checkout is missing
            "/Volumes/mi-fast/market-intelligence/repo/ops/bin/mi-service",
            svc,
            "/Volumes/mi-fast/market-intelligence/etc/mi-ops.env",
        ]
        # KeepAlive only while BOTH volumes' marker files exist.
        assert plist["KeepAlive"] == {"PathState": {DATA_MARKER: True, PG_MARKER: True}}
        assert "RunAtLoad" not in plist
        # launchd itself never opens a file on a data volume (it could be unmounted).
        assert plist["StandardOutPath"] == plist["StandardErrorPath"] == "/dev/null"
        assert "WorkingDirectory" not in plist
    assert load_plist(rendered, "postgres")["ExitTimeOut"] == 300


def test_backup_agent_is_a_nightly_calendar_job(rendered: Path) -> None:
    plist = load_plist(rendered, "backup")
    assert plist["StartCalendarInterval"] == {"Hour": 3, "Minute": 15}
    assert "KeepAlive" not in plist
    assert plist["ProgramArguments"][4] == "backup"


def test_session_probes_agent_runs_daily_independently_of_collector_flags(rendered: Path) -> None:
    plist = load_plist(rendered, "session-probes")
    assert plist["ProgramArguments"][4] == "session-probes"
    assert plist["StartCalendarInterval"] == {"Hour": 0, "Minute": 30}
    assert plist["ProcessType"] == "Background"
    assert plist["LimitLoadToSessionType"] == "Aqua"
    assert plist["ProcessType"] == "Background"
    assert plist["Nice"] == 15


def test_launch_agent_priorities_and_process_types(rendered: Path) -> None:
    for svc in ("workers", "scheduler", "backup"):
        plist = load_plist(rendered, svc)
        assert plist["ProcessType"] == "Background", svc
        assert plist["Nice"] == 15, svc
    for svc in ("postgres", "api", "mcp", "telegram"):
        plist = load_plist(rendered, svc)
        assert plist["ProcessType"] == "Standard", svc
        assert "Nice" not in plist, svc


def test_launch_agents_pin_caches_to_the_data_root(rendered: Path) -> None:
    for svc in (*SERVICES, "backup", "session-probes", "annotation-panel"):
        env = load_plist(rendered, svc)["EnvironmentVariables"]
        for name in ("UV_CACHE_DIR", "PLAYWRIGHT_BROWSERS_PATH", "HF_HOME", "XDG_CACHE_HOME"):
            assert env[name].startswith("/Volumes/mi-archive/market-intelligence/cache/"), name
        assert env["TMPDIR"] == "/Volumes/mi-archive/market-intelligence/tmp"


def test_launch_agents_and_env_file_set_a_utf8_locale(rendered: Path) -> None:
    """launchd passes no LANG/LC_*; without a locale the postmaster refuses to start on macOS
    ("postmaster became multithreaded during startup"). LANG alone covers it: no LC_ALL."""
    assert LOCALE == "en_US.UTF-8"
    for svc in (*SERVICES, "backup", "session-probes", "annotation-panel"):
        env = load_plist(rendered, svc)["EnvironmentVariables"]
        assert env["LANG"] == LOCALE, svc
        assert not [k for k in env if k.startswith("LC_")], svc
    exported = source_env(rendered / "etc" / "mi-ops.env", "env").splitlines()
    assert f"LANG={LOCALE}" in exported  # exported to postgres / mi
    assert not [line for line in exported if line.startswith("LC_")]


@pytest.mark.skipif(sys.platform != "darwin", reason="the locale must exist on the macOS hosts")
def test_rendered_locale_is_installed() -> None:
    available = subprocess.run(["locale", "-a"], capture_output=True, text=True, check=True)
    assert LOCALE in available.stdout.split()


@pytest.mark.skipif(not shutil.which("plutil"), reason="plutil is macOS-only")
def test_plists_pass_plutil_lint(rendered: Path) -> None:
    files = sorted(str(p) for p in (rendered / "LaunchAgents").iterdir())
    result = subprocess.run(["plutil", "-lint", *files], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_env_file_sets_paths_caches_and_service_args(rendered: Path) -> None:
    env_file = rendered / "etc" / "mi-ops.env"
    out = source_env(
        env_file,
        'printf "%s\\n" "$MI_DATA_ROOT" "$MI_PG_DATA" "$MI_PG_DSN" "$UV_CACHE_DIR" '
        '"$PLAYWRIGHT_BROWSERS_PATH" "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "${MI_SVC_API[@]}"',
    ).splitlines()
    assert out[:3] == [
        "/Volumes/mi-archive/market-intelligence",
        "/Volumes/mi-fast/market-intelligence/pg",
        "postgresql+psycopg://mi@/mi?host=/Volumes/mi-fast/market-intelligence/run"
        "&port=5432",
    ]
    for value in out[3:8]:
        assert value.startswith("/Volumes/mi-archive/market-intelligence/"), value
    assert out[8:] == ["serve", "api", "--host", "127.0.0.1", "--port", "8710"]
    exported = source_env(env_file, "env")
    for name in ("UV_CACHE_DIR", "PLAYWRIGHT_BROWSERS_PATH", "HF_HOME", "XDG_CACHE_HOME"):
        assert f"{name}=/Volumes/mi-archive/" in exported  # exported to child processes


def test_postgres_listens_on_localhost_only(rendered: Path) -> None:
    conf = (rendered / "etc" / "postgresql.mi.conf").read_text()
    assert "listen_addresses = 'localhost'" in conf
    assert "unix_socket_directories = '/Volumes/mi-fast/market-intelligence/run'" in conf
    assert "port = 5432" in conf
    assert "shared_buffers = '512MB'" in conf
    assert "work_mem = '16MB'" in conf
    assert "max_connections = 30" in conf
    hba = [
        line.split()
        for line in (rendered / "etc" / "pg_hba.conf").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert hba == [
        ["local", "all", "mi", "peer"],
        ["host", "all", "mi", "127.0.0.1/32", "scram-sha-256"],
        ["host", "all", "mi", "::1/128", "scram-sha-256"],
    ]


def test_postgres_template_renders_custom_tuning(tmp_path: Path) -> None:
    raw = copy.deepcopy(host1_raw())
    raw["postgres"].update(shared_buffers="1GB", work_mem="32MB", max_connections=50)
    render(parse_config(raw), tmp_path / "out", root=tmp_path)
    conf = (tmp_path / "out" / "etc" / "postgresql.mi.conf").read_text()
    assert "shared_buffers = '1GB'" in conf
    assert "work_mem = '32MB'" in conf
    assert "max_connections = 50" in conf


def test_tailscale_serve_publishes_loopback_services_to_the_tailnet_only(rendered: Path) -> None:
    script = rendered / "etc" / "tailscale-serve.sh"
    commands = [
        line for line in script.read_text().splitlines() if line and not line.startswith("#")
    ]
    assert '"$ts" serve --bg --https=443 http://127.0.0.1:8710' in commands
    assert '"$ts" serve --bg --https=8443 http://127.0.0.1:8711' in commands
    assert not any("funnel" in line for line in commands)
    assert script.stat().st_mode & 0o111
    subprocess.run(["/bin/bash", "-n", str(script)], check=True)


def test_bind_exposure_renders_tailscale_ip_and_no_serve_script(tmp_path: Path) -> None:
    raw = copy.deepcopy(host1_raw())
    raw["network"].update(exposure="bind", tailscale_ip="100.64.1.2")
    render(parse_config(raw), tmp_path / "out", root=tmp_path)
    assert not (tmp_path / "out" / "etc" / "tailscale-serve.sh").exists()
    out = source_env(
        tmp_path / "out" / "etc" / "mi-ops.env", 'echo "$MI_BIND_HOST ${MI_SVC_MCP[*]}"'
    )
    assert (
        out.strip()
        == "100.64.1.2 serve mcp --transport streamable-http --host 100.64.1.2 --port 8711"
    )


def test_hostile_values_are_escaped_not_interpreted(tmp_path: Path) -> None:
    raw = copy.deepcopy(host1_raw())
    evil = "/Volumes/mi-fast/a&b<c>'$(touch${IFS}PWNED)\"`id`"
    raw["paths"]["repo"] = evil
    raw["services"]["telegram"]["args"] = ["serve", "telegram", "--note=$(touch PWNED); `id` 'q'"]
    cfg = parse_config(raw)
    render(cfg, tmp_path / "out", root=tmp_path)
    plist = plistlib.loads((tmp_path / "out/LaunchAgents/com.mi.api.plist").read_bytes())
    # the path is an argument of the launcher, never part of its program text
    assert plist["ProgramArguments"][2:4] == [LAUNCHER, f"{evil}/ops/bin/mi-service"]
    out = subprocess.run(
        ["/bin/bash", "-c", 'source "$1"; printf "%s\\n" "$MI_REPO" "${MI_SVC_TELEGRAM[@]}"', "_",
         str(tmp_path / "out/etc/mi-ops.env")],
        capture_output=True, text=True, check=True, cwd=tmp_path,
    )  # fmt: skip
    assert out.stdout.splitlines() == [evil, "serve", "telegram", "--note=$(touch PWNED); `id` 'q'"]
    assert not (tmp_path / "PWNED").exists()


def test_unresolved_placeholders_are_errors() -> None:
    with pytest.raises(RenderError, match="unresolved"):
        render_template("<string>${missing}</string>", {}, xml_escape, set())
    assert render_template("$$x ${a}", {"a": "<&>"}, xml_escape, set()) == "$x &lt;&amp;&gt;"


def test_refuses_to_render_into_launchd_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(RenderError, match="launchd directory"):
        render(load_config(HOST1_TOML), tmp_path / "Library" / "LaunchAgents", root=tmp_path)
    assert not (tmp_path / "Library").exists()


# --- containment: rendering never writes outside the guarded root --------------------------


def test_render_writes_inside_the_root_through_an_inside_symlink(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "real").mkdir(parents=True)
    (root / "rendered").symlink_to(root / "real")  # stays inside the root: fine
    written = render(load_config(HOST1_TOML), root / "rendered", root=root)
    assert written and all(p.resolve().is_relative_to(root / "real") for p in written)
    assert (root / "real" / "etc" / "mi-ops.env").is_file()


@pytest.mark.parametrize("case", ["outside", "out-symlink", "sub-symlink", "dotdot", "root"])
def test_render_refuses_destinations_outside_the_root(tmp_path: Path, case: str) -> None:
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    out = root / "rendered"
    if case == "outside":
        out = outside / "rendered"  # e.g. a mistaken --out on the internal disk
    elif case == "out-symlink":
        out.symlink_to(outside)
    elif case == "sub-symlink":
        out.mkdir()
        (out / "etc").symlink_to(outside)
    elif case == "dotdot":
        out = root / ".." / "outside" / "rendered"
    elif case == "root":
        out = root
    with pytest.raises(DataRootError):
        render(load_config(HOST1_TOML), out, root=root)
    assert list(outside.iterdir()) == []  # nothing created or written outside


def test_render_refuses_a_symlinked_file_before_writing_anything(tmp_path: Path) -> None:
    root, outside = tmp_path / "root", tmp_path / "outside"
    (root / "rendered" / "etc").mkdir(parents=True)
    outside.mkdir()
    victim = outside / "victim"
    victim.write_text("precious")
    (root / "rendered" / "etc" / "mi-ops.env").symlink_to(victim)
    with pytest.raises(DataRootError, match="symlink"):
        render(load_config(HOST1_TOML), root / "rendered", root=root)
    assert victim.read_text() == "precious"
    assert list((root / "rendered" / "LaunchAgents").iterdir()) == []  # checked before writing


def test_render_replaces_existing_files_atomically(tmp_path: Path) -> None:
    out = tmp_path / "out"
    render(load_config(HOST1_TOML), out, root=tmp_path)
    env = out / "etc" / "mi-ops.env"
    before = env.read_text()
    env.write_text("stale")
    render(load_config(HOST1_TOML), out, root=tmp_path)
    assert env.read_text() == before
    assert not [p for p in out.rglob(".*") if p.name.endswith(".tmp")]  # no temp leftovers
    assert env.stat().st_mode & 0o777 == 0o644


def test_render_collector_launch_agents_respect_per_kind_enable_flags(tmp_path: Path) -> None:
    from mi.ops.config import COLLECTOR_KINDS

    raw = copy.deepcopy(host1_raw())
    for kind in COLLECTOR_KINDS:
        raw["collectors"][kind]["enabled"] = kind != "telegram"
    cfg = parse_config(raw)
    out = tmp_path / "out"
    render(cfg, out, root=tmp_path)

    names = {p.name for p in (out / "LaunchAgents").iterdir()}
    for kind in ("web", "rss", "imap", "disclosures"):
        assert f"com.mi.collect-{kind}.plist" in names
        plist = load_plist(out, f"collect-{kind}")
        assert plist["Label"] == f"com.mi.collect-{kind}"
        assert plist["LimitLoadToSessionType"] == "Aqua"
        assert plist["ProgramArguments"][4] == f"collect-{kind}"
        assert plist["ProcessType"] == "Background"
        assert plist["StandardOutPath"] == plist["StandardErrorPath"] == "/dev/null"
        assert plist["StartCalendarInterval"] == {"Hour": 0, "Minute": 30}
        assert (
            (plist.get("StartInterval") == 3600)
            if kind == "rss"
            else ("StartInterval" not in plist)
        )
        assert plist["EnvironmentVariables"][f"MI_COLLECT_ENABLE_{kind.upper()}"] == "1"
        assert plist["EnvironmentVariables"]["LANG"] == LOCALE
    assert "com.mi.collect-telegram.plist" not in names

    if shutil.which("plutil"):
        files = sorted(str(p) for p in (out / "LaunchAgents").iterdir())
        lint = subprocess.run(["plutil", "-lint", *files], capture_output=True, text=True)
        assert lint.returncode == 0, lint.stdout + lint.stderr

    exported = source_env(out / "etc" / "mi-ops.env", "env")
    assert "MI_COLLECT_ENABLE_WEB=1" in exported
    assert "MI_COLLECT_ENABLE_RSS=1" in exported
    assert "MI_COLLECT_ENABLE_IMAP=1" in exported
    assert "MI_COLLECT_ENABLE_DISCLOSURES=1" in exported
    assert "MI_COLLECT_ENABLE_TELEGRAM=0" in exported


@pytest.mark.parametrize("policy", ["allow", "withhold"])
def test_premium_body_policy_survives_launchd(rendered, policy, tmp_path):
    raw = host1_raw()
    raw["redistribution"] = {"premium_bodies": policy}
    out = tmp_path / "policy"
    render(parse_config(raw), out, root=tmp_path)
    assert (
        load_plist(out, "annotation-panel")["EnvironmentVariables"]["MI_PREMIUM_BODIES"] == policy
    )
    assert (
        f"MI_PREMIUM_BODIES={policy}" in source_env(out / "etc" / "mi-ops.env", "env").splitlines()
    )
    assert load_plist(rendered, "api")["EnvironmentVariables"]["MI_PREMIUM_BODIES"] == "allow"


def test_unknown_premium_body_policy_fails_closed_at_startup(monkeypatch):
    from mi.core.settings import Settings
    from mi.ops.config import ConfigError

    monkeypatch.delenv("MI_PREMIUM_BODIES", raising=False)
    assert Settings().premium_bodies == "withhold"
    monkeypatch.setenv("MI_PREMIUM_BODIES", "unexpected")
    with pytest.raises(ValueError, match="premium_bodies"):
        Settings()
    raw = host1_raw()
    raw["redistribution"] = {"premium_bodies": "unexpected"}
    with pytest.raises(ConfigError, match="premium_bodies"):
        parse_config(raw)
