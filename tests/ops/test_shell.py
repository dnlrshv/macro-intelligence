"""ops/bin scripts: shellcheck, the two-volume mount guard, mi-service, pg-init-cluster.

Scripts run under /bin/bash (3.2 on macOS) against fake volumes in a temp dir; stub ``df`` and
``mount`` commands decide which volumes count as mounted. Nothing real is touched.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy import Engine, text

from mi.db.engine import make_engine
from mi.ops import OPS_DIR
from mi.ops.config import load_config
from tests.ops.conftest import (
    HOST1_TOML,
    FakeHost,
    fake_host_config,
    free_port,
    install_rendered,
    write_exe,
)

SCRIPTS = sorted([*(OPS_DIR / "bin").iterdir(), *(OPS_DIR / "lib").iterdir()])


def test_ops_scripts_exist() -> None:
    names = {p.name for p in SCRIPTS}
    assert {"mi-service", "mi-ops", "pg-init-cluster", "volume-guard.sh"} <= names
    for path in (OPS_DIR / "bin").iterdir():
        assert os.access(path, os.X_OK), path


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_bash_syntax(path: Path) -> None:
    subprocess.run(["/bin/bash", "-n", str(path)], check=True)


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck is not installed")
def test_shellcheck(fake_host: FakeHost) -> None:
    from mi.ops.render import LAUNCHER  # the program of every plist (bash -c)

    launcher = fake_host.base / "launcher.sh"
    launcher.write_text("#!/bin/bash\n" + LAUNCHER)
    rendered = [fake_host.env_file, fake_host.etc / "tailscale-serve.sh", launcher]
    result = subprocess.run(
        ["shellcheck", "--shell=bash", "--external-sources", "--severity=style",
         *map(str, SCRIPTS), *map(str, rendered)],
        capture_output=True, text=True, cwd=OPS_DIR.parent,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr


# --- the mount guard -----------------------------------------------------------------------


def guard(host: FakeHost, vol: Path, root: Path, *, real_mounts: bool = False) -> tuple[int, str]:
    lib = OPS_DIR / "lib" / "volume-guard.sh"
    path = "/usr/bin:/bin:/usr/sbin:/sbin" if real_mounts else f"{host.stub_bin}:/usr/bin:/bin"
    result = subprocess.run(
        ["/bin/bash", "-c", 'source "$1"; mi_guard_volume "$2" "$3"', "_", str(lib), str(vol),
         str(root)],
        env=host.env(PATH=path), capture_output=True, text=True,
    )  # fmt: skip
    return result.returncode, result.stdout


def test_guard_accepts_a_mounted_apfs_volume_with_marker(fake_host: FakeHost) -> None:
    cfg = fake_host.cfg
    assert guard(fake_host, cfg.data_volume, cfg.data_root) == (0, "")


def test_guard_refuses_an_unmounted_volume_even_with_a_stale_directory(fake_host: FakeHost) -> None:
    cfg = fake_host.cfg
    fake_host.mount((cfg.pg_volume, "apfs"))  # ARCHIVE "unmounted"; its directory still exists
    rc, out = guard(fake_host, cfg.data_volume, cfg.data_root)
    assert rc == 1 and "not on the volume" in out


def test_guard_refuses_the_real_boot_disk(fake_host: FakeHost) -> None:
    # Real df/mount: the temp dir is on the internal disk, never a mounted data volume.
    cfg = fake_host.cfg
    rc, out = guard(fake_host, cfg.data_volume, cfg.data_root, real_mounts=True)
    assert rc == 1 and "refused" in out


@pytest.mark.parametrize("case", ["internal", "unknown-internal", "nonbool-internal", "boot-container",
                                  "unknown-container", "unknown-boot", "wrong-mount",
                                  "diskutil-failed", "malformed-plist"])  # fmt: skip
def test_guard_refuses_mounted_internal_or_unidentified_storage(
    fake_host: FakeHost, case: str
) -> None:
    """A marked root on a mounted, ownership-enabled APFS volume is insufficient: it
    could be /System/Volumes/Data or another internal APFS volume at the configured path."""
    vol, root = fake_host.cfg.pg_volume, fake_host.cfg.pg_root
    info = {"MountPoint": str(vol), "Internal": False, "APFSContainerReference": "disk10"}
    if case == "internal":
        info["Internal"] = True
    elif case == "unknown-internal":
        del info["Internal"]
    elif case == "nonbool-internal":
        info["Internal"] = "false"
    elif case == "boot-container":
        info["APFSContainerReference"] = "disk3"
    elif case == "unknown-container":
        del info["APFSContainerReference"]
    elif case == "unknown-boot":
        fake_host.disk_info("/", {})
    elif case == "wrong-mount":
        info["MountPoint"] = "/System/Volumes/Data"
    elif case == "diskutil-failed":
        write_exe(fake_host.stub_bin / "diskutil", "#!/bin/bash\nexit 1\n")
    elif case == "malformed-plist":
        write_exe(fake_host.stub_bin / "diskutil", "#!/bin/bash\necho invalid\n")
    fake_host.disk_info(vol, info)
    rc, out = guard(fake_host, vol, root)
    assert rc == 1 and out.startswith("refused:"), out


@pytest.mark.parametrize("script", ["mi-service", "mi-ops", "pg-init-cluster"])
def test_scripts_refuse_mounted_internal_storage_before_writes(
    fake_host: FakeHost, script: str
) -> None:
    cfg = fake_host.cfg
    fake_host.disk_info(
        cfg.pg_volume,
        {"MountPoint": str(cfg.pg_volume), "Internal": True, "APFSContainerReference": "disk3"},
    )
    args = (
        ("postgres", str(fake_host.env_file))
        if script == "mi-service"
        else (
            (str(fake_host.env_file), "preflight")
            if script == "mi-ops"
            else (str(fake_host.env_file), "--apply")
        )
    )
    result = fake_host.run(script, *args)
    assert result.returncode == (2 if script == "pg-init-cluster" else 78), (
        result.stdout + result.stderr
    )
    assert "not an external volume" in result.stderr
    assert not cfg.pgdata.exists()
    assert not (cfg.data_root / "cache").exists()
    if script == "mi-service":
        # The data volume is fine, so mi-service logs the refusal of the other one there (and
        # only that); nothing at all lands on the refused volume.
        assert "not an external volume" in (cfg.log_dir / "postgres.log").read_text()
        assert not (cfg.pg_root / "mi-args").exists()
    else:
        assert not cfg.log_dir.exists()


def test_mi_service_writes_nothing_when_the_data_volume_is_internal_storage(
    fake_host: FakeHost,
) -> None:
    cfg = fake_host.cfg
    fake_host.disk_info(
        cfg.data_volume,
        {"MountPoint": str(cfg.data_volume), "Internal": True, "APFSContainerReference": "disk3"},
    )
    before = sorted(cfg.data_volume.rglob("*"))
    result = fake_host.run("mi-service", "workers", str(fake_host.env_file))
    assert result.returncode == 78 and "not an external volume" in result.stderr
    assert sorted(cfg.data_volume.rglob("*")) == before
    assert not cfg.log_dir.exists()


@pytest.mark.parametrize("case", ["no-marker", "symlink-marker", "no-root", "not-apfs",
                                  "outside", "slash"])  # fmt: skip
def test_guard_refusals(fake_host: FakeHost, case: str, tmp_path: Path) -> None:
    cfg = fake_host.cfg
    vol, root = cfg.data_volume, cfg.data_root
    marker = root / ".mi-data-root"
    if case == "no-marker":
        marker.unlink()
    elif case == "symlink-marker":
        marker.unlink()
        (tmp_path / "m").write_text("")
        marker.symlink_to(tmp_path / "m")
    elif case == "no-root":
        root = vol / "elsewhere"
    elif case == "not-apfs":
        fake_host.mount((cfg.data_volume, "exfat"), (cfg.pg_volume, "apfs"))
    elif case == "outside":
        root = tmp_path
    elif case == "slash":
        vol = Path("/")
    rc, out = guard(fake_host, vol, root)
    assert rc == 1 and out.startswith("refused:"), out


def contained(host: FakeHost, func: str, root: Path, path: Path) -> tuple[int, str]:
    lib = OPS_DIR / "lib" / "volume-guard.sh"
    result = subprocess.run(
        ["/bin/bash", "-c", 'source "$1"; "$2" "$3" "$4"', "_", str(lib), func, str(root),
         str(path)],
        env=host.env(PATH="/usr/bin:/bin"), capture_output=True, text=True,
    )  # fmt: skip
    return result.returncode, result.stdout


def test_contained_dir_creates_real_and_inside_symlinked_dirs(fake_host: FakeHost) -> None:
    root = fake_host.cfg.data_root
    assert contained(fake_host, "mi_contained_dir", root, root / "logs" / "services") == (0, "")
    assert (root / "logs" / "services").is_dir()
    (root / "elsewhere").mkdir()
    (root / "cache").symlink_to(root / "elsewhere")  # a symlink that stays inside is fine
    assert contained(fake_host, "mi_contained_dir", root, root / "cache" / "uv") == (0, "")
    assert (root / "elsewhere" / "uv").is_dir()
    assert contained(fake_host, "mi_contained_file", root, root / "logs" / "a.log") == (0, "")


@pytest.mark.parametrize("case", ["child-symlink", "parent-symlink", "dangling", "dotdot",
                                  "lexically-outside", "file-symlink", "leaf-symlink"])  # fmt: skip
def test_contained_dir_refuses_escapes(fake_host: FakeHost, case: str, tmp_path: Path) -> None:
    root = fake_host.cfg.data_root
    outside = tmp_path / "outside"
    outside.mkdir()
    func, path = "mi_contained_dir", root / "logs" / "services"
    if case == "child-symlink":
        (root / "logs").mkdir()
        (root / "logs" / "services").symlink_to(outside)
    elif case == "parent-symlink":
        (root / "logs").symlink_to(outside)
    elif case == "dangling":
        (root / "logs").symlink_to(outside / "missing")
    elif case == "dotdot":
        path = root / "logs" / ".." / ".." / "x"
    elif case == "lexically-outside":
        path = outside / "logs"
    elif case == "file-symlink":
        (root / "logs" / "services").mkdir(parents=True)
        (outside / "api.log").write_text("")
        (root / "logs" / "services" / "api.log").symlink_to(outside / "api.log")
        func, path = "mi_contained_file", root / "logs" / "services" / "api.log"
    elif case == "leaf-symlink":
        (root / "logs").mkdir()
        (root / "logs" / "services").symlink_to(outside)
        func, path = "mi_contained_file", root / "logs" / "services" / "api.log"
    rc, out = contained(fake_host, func, root, path)
    assert rc == 1 and out.startswith("refused:"), out
    assert sorted(p.name for p in outside.iterdir()) == (["api.log"] if case == "file-symlink"
                                                         else [])  # fmt: skip
    if case == "dangling":
        assert not (outside / "missing").exists()  # mkdir -p never followed it


# --- mi-service ----------------------------------------------------------------------------


def test_service_runs_mi_with_its_args_after_the_guard(fake_host: FakeHost) -> None:
    cfg = fake_host.cfg
    result = fake_host.run("mi-service", "api", str(fake_host.env_file))
    assert result.returncode == 0, result.stderr
    args = (cfg.pg_root / "mi-args").read_text().splitlines()
    assert args == ["serve", "api", "--host", "127.0.0.1", "--port", "8710"]
    env = (cfg.pg_root / "mi-env").read_text()
    assert f"cache={cfg.data_root}/cache/uv" in env and f"tmp={cfg.data_root}/tmp" in env
    assert f"pwd={cfg.repo}" in env
    log = (cfg.log_dir / "api.log").read_text()
    assert "starting api" in log and "fake mi ran" in log


@pytest.mark.parametrize(
    ("svc", "expected"),
    [
        (
            "mcp",
            [
                "serve",
                "mcp",
                "--transport",
                "streamable-http",
                "--host",
                "127.0.0.1",
                "--port",
                "8711",
            ],
        ),
        ("telegram", ["serve", "telegram"]),
        ("workers", ["collect", "work"]),
        ("scheduler", ["collect", "schedule"]),
        ("backup", ["ops", "backup"]),
        ("session-probes", ["collect", "probe-sessions"]),
    ],
)
def test_each_service_command(fake_host: FakeHost, svc: str, expected: list[str]) -> None:
    result = fake_host.run("mi-service", svc, str(fake_host.env_file))
    assert result.returncode == 0, result.stderr
    assert (fake_host.cfg.pg_root / "mi-args").read_text().splitlines() == expected


@pytest.mark.parametrize("kind", ["web", "rss", "telegram", "imap", "disclosures"])
def test_collector_service_respects_enable_flag_and_runs_schedule_then_work(
    fake_host: FakeHost, kind: str
) -> None:
    cfg = fake_host.cfg
    calls_log = cfg.pg_root / "mi-calls"
    write_exe(
        cfg.mi_bin,
        '#!/bin/bash\nprintf "%s\\n" "$*" >>"$MI_PG_ROOT/mi-calls"\n',
    )
    svc = f"collect-{kind}"
    flag = f"MI_COLLECT_ENABLE_{kind.upper()}"

    # Default host1.toml has MI_COLLECT_ENABLE_<KIND>=0 -> mi-service skips cleanly without calling mi:
    disabled_res = fake_host.run("mi-service", svc, str(fake_host.env_file))
    assert disabled_res.returncode == 0, disabled_res.stderr
    assert not calls_log.exists()
    assert "disabled" in (cfg.log_dir / f"{svc}.log").read_text()

    # Flip MI_COLLECT_ENABLE_<KIND>=1 in the env file -> runs `collect schedule --kind <kind>` then `collect work --kind <kind>`:
    env_text = fake_host.env_file.read_text()
    fake_host.env_file.write_text(env_text.replace(f"{flag}=0", f"{flag}=1"))
    enabled_res = fake_host.run("mi-service", svc, str(fake_host.env_file))
    assert enabled_res.returncode == 0, enabled_res.stderr
    assert calls_log.read_text().splitlines() == [
        f"collect schedule --kind {kind}",
        f"collect work --kind {kind}",
    ]


@pytest.mark.parametrize("missing", ["data", "pg"])
def test_service_refuses_when_a_volume_is_missing(fake_host: FakeHost, missing: str) -> None:
    cfg = fake_host.cfg
    keep = cfg.pg_volume if missing == "data" else cfg.data_volume
    fake_host.mount((keep, "apfs"))
    missing_volume = cfg.data_volume if missing == "data" else cfg.pg_volume
    before = sorted(missing_volume.rglob("*"))
    result = fake_host.run("mi-service", "api", str(fake_host.env_file))
    assert result.returncode == 78
    assert "refused" in result.stderr
    assert not (cfg.pg_root / "mi-args").exists()  # the service never ran
    assert "refused" in Path(f"{fake_host.mounts}.logger").read_text()  # reported to syslog
    if missing == "data":
        assert not cfg.log_dir.exists()  # nothing written through the missing mount
    else:
        # The data volume is mounted, so the refusal is also in its service log (the Postgres
        # volume's mount point gets nothing).
        assert "refused" in (cfg.log_dir / "api.log").read_text()
    assert sorted(missing_volume.rglob("*")) == before  # nothing written under the missing one


def test_service_refuses_unknown_service_and_missing_env(fake_host: FakeHost) -> None:
    assert fake_host.run("mi-service", "rm", str(fake_host.env_file)).returncode == 78
    assert fake_host.run("mi-service", "api", "/nonexistent.env").returncode == 78
    assert not (fake_host.cfg.pg_root / "mi-args").exists()


@pytest.mark.parametrize("case", ["logs-services", "logs", "log-file", "tmp"])
def test_service_refuses_symlinks_out_of_the_data_root(
    fake_host: FakeHost, case: str, tmp_path: Path
) -> None:
    cfg = fake_host.cfg
    outside = tmp_path / "outside"
    outside.mkdir()
    if case == "logs-services":
        (cfg.data_root / "logs").mkdir()
        cfg.log_dir.symlink_to(outside)
    elif case == "logs":
        (cfg.data_root / "logs").symlink_to(outside)
    elif case == "log-file":
        cfg.log_dir.mkdir(parents=True)
        (outside / "api.log").write_text("")
        (cfg.log_dir / "api.log").symlink_to(outside / "api.log")
    elif case == "tmp":
        (cfg.data_root / "tmp").symlink_to(outside)
    result = fake_host.run("mi-service", "api", str(fake_host.env_file))
    assert result.returncode == 78, result.stderr
    assert "refused" in result.stderr
    assert not (cfg.pg_root / "mi-args").exists()  # the service never ran
    written = [p for p in outside.rglob("*") if p.stat().st_size or p.is_dir()]
    assert written == []  # nothing written through the symlink


def test_service_follows_a_symlink_that_stays_inside_the_root(fake_host: FakeHost) -> None:
    cfg = fake_host.cfg
    (cfg.data_root / "service-logs").mkdir()
    (cfg.data_root / "logs").symlink_to(cfg.data_root / "service-logs")
    result = fake_host.run("mi-service", "api", str(fake_host.env_file))
    assert result.returncode == 0, result.stderr
    log = cfg.data_root / "service-logs" / "services" / "api.log"
    assert "fake mi ran" in log.read_text()


@pytest.mark.parametrize("case", ["socket-dir", "pgdata"])
def test_postgres_service_refuses_symlinks_out_of_the_pg_root(
    fake_host: FakeHost, case: str, tmp_path: Path
) -> None:
    cfg = fake_host.cfg
    write_exe(cfg.pg_bin / "postgres", FAKE_POSTGRES)
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o755)
    mode = outside.stat().st_mode
    if case == "socket-dir":
        cfg.pgdata.mkdir()
        (cfg.pgdata / "PG_VERSION").write_text("18\n")
        cfg.socket_dir.symlink_to(outside)
    else:
        (outside / "PG_VERSION").write_text("18\n")
        cfg.pgdata.symlink_to(outside)
    # Own process group with a deadline: a regression that starts the server must fail the
    # test, not leave it running.
    proc = subprocess.Popen(
        ["/bin/bash", str(OPS_DIR / "bin" / "mi-service"), "postgres", str(fake_host.env_file)],
        env=fake_host.env(), start_new_session=True,
    )  # fmt: skip
    try:
        rc = proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        pytest.fail("mi-service started postgres through the symlink")
    assert rc == 78
    assert "outside" in (cfg.log_dir / "postgres.log").read_text()
    assert not (cfg.pg_root / "postgres-started").exists()
    assert sorted(p.name for p in outside.iterdir()) == (["PG_VERSION"] if case == "pgdata"
                                                         else [])  # fmt: skip
    assert outside.stat().st_mode == mode  # chmod 700 never reached it


_HOST1 = load_config(HOST1_TOML)
_CACHE_NAMES = " ".join(_HOST1.cache_env)
# Every cache/temp directory of the host config, relative to MI_DATA_ROOT, plus cache/ itself.
CACHE_DIRS = ["cache", *sorted(
    str(Path(v).relative_to(_HOST1.data_root)) for v in _HOST1.cache_env.values()
)]  # fmt: skip
# A worker that fills its caches: one file through every exported cache/temp variable.
CACHE_WRITING_MI = f"""#!/bin/bash
printf '%s\\n' "$@" >"$MI_PG_ROOT/mi-args"
for name in {_CACHE_NAMES}; do
  dir=${{!name:-}}
  if [[ -n $dir ]]; then mkdir -p "$dir" && echo cached >"$dir/written-by-$name"; fi
done
"""
WRAPPERS = {"mi-service": ("workers",), "mi-ops": ("backup",)}


def run_wrapper(host: FakeHost, script: str) -> subprocess.CompletedProcess:
    if script == "mi-service":
        return host.run(script, *WRAPPERS[script], str(host.env_file))
    return host.run(script, str(host.env_file), *WRAPPERS[script])


@pytest.mark.parametrize("script", sorted(WRAPPERS))
def test_wrappers_create_every_cache_inside_the_data_root(fake_host: FakeHost, script: str) -> None:
    cfg = fake_host.cfg
    write_exe(cfg.mi_bin, CACHE_WRITING_MI)
    result = run_wrapper(fake_host, script)
    assert result.returncode == 0, result.stderr
    real_root = cfg.data_root.resolve()
    for name, value in cfg.cache_env.items():
        path = Path(value)
        assert path.resolve().is_relative_to(real_root), name
        assert (path / f"written-by-{name}").read_text() == "cached\n", name


@pytest.mark.parametrize("script", sorted(WRAPPERS))
@pytest.mark.parametrize("link", [*CACHE_DIRS, "cache:dangling"])
def test_wrappers_refuse_caches_that_resolve_outside_the_data_root(
    fake_host: FakeHost, tmp_path: Path, link: str, script: str
) -> None:
    """MI_DATA_ROOT/cache (or one cache directory, or TMPDIR) symlinked off the volume: the
    service would write its caches through it (e.g. a worker via $HF_HOME). Refused, exit 78,
    before the service runs and before anything is written outside."""
    cfg = fake_host.cfg
    write_exe(cfg.mi_bin, CACHE_WRITING_MI)
    outside = tmp_path / "outside"
    outside.mkdir()
    rel, _, dangling = link.partition(":")
    path = cfg.data_root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(outside / "missing" if dangling else outside)
    result = run_wrapper(fake_host, script)
    assert result.returncode == 78, result.stdout + result.stderr
    assert "refused" in result.stderr
    assert not (cfg.pg_root / "mi-args").exists()  # the service never ran
    assert list(outside.rglob("*")) == []  # nothing created or written through the link


# Symlinks below a cache directory, each sending a worker's write elsewhere:
# case -> (link relative to MI_DATA_ROOT, cache variable whose tree holds it).
NESTED_LINKS = {
    "dir": ("cache/huggingface/hub", "HF_HOME"),  # $HF_HOME/hub -> outside
    "deep-dir": ("cache/huggingface/hub/models--x/snapshots/rev", "HF_HOME"),
    "file": ("cache/uv/archive-v0/env/bin/python", "UV_CACHE_DIR"),  # like uv's interpreter
    "dangling": ("cache/xdg/fontconfig/cache", "XDG_CACHE_HOME"),
    "dangling-inside": ("cache/huggingface/hub/model.bin", "HF_HOME"),
    "chain": ("cache/torch/hub", "TORCH_HOME"),  # -> an inside link -> outside
    "via-inside-dir": ("cache/huggingface/hub", "HF_HOME"),  # -> inside dir with an escape
    "newline-dir": ("cache/huggingface/hub", "HF_HOME"),
    "trailing-newline-dir": ("cache/huggingface/hub", "HF_HOME"),
    "loop": ("cache/pip/a", "PIP_CACHE_DIR"),
    "tmp": ("tmp/session/scratch", "TMPDIR"),
}


def nested_link(root: Path, outside: Path, case: str) -> tuple[Path, str]:
    """Create ``case``'s links below MI_DATA_ROOT; return the path a worker writes through
    and the shell command that does it."""
    rel, _ = NESTED_LINKS[case]
    link = root / rel
    link.parent.mkdir(parents=True, exist_ok=True)
    if case == "file":
        (outside / "python").write_text("interpreter\n")
        link.symlink_to(outside / "python")
        return link, f"echo cached >>{link}"
    if case in ("dangling", "dangling-inside"):
        link.symlink_to((root if case == "dangling-inside" else outside) / "missing")
        return link, f"echo cached >{link}"
    if case == "chain":
        (root / "links").mkdir()
        (root / "links" / "hop").symlink_to(outside)
        link.symlink_to("../../links/hop")  # relative, and the first hop stays inside
    elif case == "via-inside-dir":
        (root / "elsewhere").mkdir()
        (root / "elsewhere" / "models").symlink_to(outside)
        link.symlink_to(root / "elsewhere")
        return link / "models", f"mkdir -p {link}/models/m && echo cached >{link}/models/m/w"
    elif case in ("newline-dir", "trailing-newline-dir"):
        # Both lines name existing inside directories. A line-delimited resolver could scan
        # those decoys instead of the real target, missing its escaping models link.
        decoy = root / "decoy"
        decoy.mkdir()
        target = Path(f"{decoy}\n{decoy}" if case == "newline-dir" else f"{decoy}\n")
        target.mkdir(parents=True)
        (target / "models").symlink_to(outside)
        link.symlink_to(target)
        return link / "models", f"mkdir -p {link}/models/m && echo cached >{link}/models/m/w"
    elif case == "loop":
        link.symlink_to("b")
        (link.parent / "b").symlink_to("a")
    else:
        link.symlink_to(outside)
    return link, f"mkdir -p {link}/m && echo cached >{link}/m/w"


def tree(path: Path) -> dict[str, str]:
    return {
        str(p.relative_to(path)): p.read_text() if p.is_file() else "<dir>"
        for p in sorted(path.rglob("*"))
    }


@pytest.mark.parametrize("script", sorted(WRAPPERS))
@pytest.mark.parametrize("case", sorted(NESTED_LINKS))
def test_wrappers_refuse_symlinks_below_a_cache_that_lead_elsewhere(
    fake_host: FakeHost, tmp_path: Path, case: str, script: str
) -> None:
    """A link anywhere below a cache directory (a directory or a file, nested deep, a chain
    whose first hop stays inside, a directory inside the root that holds an escaping link,
    a dangling link, a loop) refuses the service before it runs: nothing is written outside,
    although the cache directory itself lies inside MI_DATA_ROOT."""
    cfg = fake_host.cfg
    outside = tmp_path / "outside"
    outside.mkdir()
    _, write = nested_link(cfg.data_root, outside, case)
    write_exe(cfg.mi_bin, f'#!/bin/bash\nprintf "%s\\n" "$@" >"$MI_PG_ROOT/mi-args"\n{write}\n')
    before = tree(outside)
    result = run_wrapper(fake_host, script)
    assert result.returncode == 78, result.stdout + result.stderr
    assert "refused" in result.stderr
    assert not (cfg.pg_root / "mi-args").exists()  # the service never ran
    assert tree(outside) == before  # nothing created or written through the links


def test_wrappers_follow_symlinks_below_a_cache_that_stay_inside(fake_host: FakeHost) -> None:
    """Hugging Face style links (snapshots -> blobs), a link to a directory elsewhere in the
    root and a link to an ancestor are fine: everything they lead to is on the data volume."""
    cfg = fake_host.cfg
    hub = cfg.data_root / "cache" / "huggingface" / "hub" / "models--x"
    (hub / "blobs").mkdir(parents=True)
    (hub / "blobs" / "abc").write_text("weights")
    (hub / "snapshots" / "rev").mkdir(parents=True)
    (hub / "snapshots" / "rev" / "model.bin").symlink_to("../../blobs/abc")
    (cfg.data_root / "models").mkdir()
    (hub / "shared").symlink_to(cfg.data_root / "models")
    (hub / "up").symlink_to("..")
    write_exe(
        cfg.mi_bin,
        """#!/bin/bash
printf '%s\\n' "$@" >"$MI_PG_ROOT/mi-args"
cat "$HF_HOME/hub/models--x/snapshots/rev/model.bin" >"$HF_HOME/read"
echo cached >"$HF_HOME/hub/models--x/shared/w"
""",
    )
    for script in sorted(WRAPPERS):
        result = run_wrapper(fake_host, script)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (cfg.pg_root / "mi-args").exists()
        (cfg.pg_root / "mi-args").unlink()
    assert (cfg.data_root / "cache" / "huggingface" / "read").read_text() == "weights"
    assert (cfg.data_root / "models" / "w").read_text() == "cached\n"


@pytest.mark.parametrize("script", sorted(WRAPPERS))
def test_wrappers_refuse_dangling_links_when_realpath_accepts_missing_leaves(
    fake_host: FakeHost, script: str
) -> None:
    """GNU realpath's default permits a missing final component, unlike macOS realpath.
    A successful resolution alone must never count as an existing target."""
    cfg = fake_host.cfg
    link, write = nested_link(cfg.data_root, fake_host.base, "dangling-inside")
    target = link.resolve()
    write_exe(fake_host.stub_bin / "realpath", f"#!/bin/bash\nprintf '%s\\n' '{target}'\n")
    write_exe(cfg.mi_bin, f'#!/bin/bash\necho ran >"$MI_PG_ROOT/mi-args"\n{write}\n')
    result = run_wrapper(fake_host, script)
    assert result.returncode == 78, result.stdout + result.stderr
    assert "dangling" in result.stderr
    assert not target.exists()
    assert not (cfg.pg_root / "mi-args").exists()


def test_rendered_env_lists_every_cache_variable(fake_host: FakeHost) -> None:
    out = subprocess.run(
        ["/bin/bash", "-c", 'set -eu; source "$1"; printf "%s\\n" "${MI_CACHE_VARS[@]}"', "_",
         str(fake_host.env_file)],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    assert out == list(fake_host.cfg.cache_env)
    assert {"UV_CACHE_DIR", "PLAYWRIGHT_BROWSERS_PATH", "HF_HOME", "XDG_CACHE_HOME",
            "TMPDIR"} <= set(out)  # fmt: skip


@pytest.mark.parametrize("case", ["unset-list", "unset-variable", "bad-name"])
def test_caches_check_fails_closed_on_a_broken_env_file(fake_host: FakeHost, case: str) -> None:
    env = fake_host.env_file.read_text()
    if case == "unset-list":
        env = env.replace("MI_CACHE_VARS=(", "MI_CACHE_VARS_RENAMED=(")
    elif case == "unset-variable":
        env += "\nunset HF_HOME\n"
    else:
        env += "\nMI_CACHE_VARS=('HF_HOME;x')\n"
    fake_host.env_file.write_text(env)
    for script in sorted(WRAPPERS):
        result = run_wrapper(fake_host, script)
        assert result.returncode == 78, result.stderr
        assert "refused" in result.stderr
        assert not (fake_host.cfg.pg_root / "mi-args").exists()


def test_mi_ops_wrapper_refuses_a_symlinked_tmpdir(fake_host: FakeHost, tmp_path: Path) -> None:
    (fake_host.cfg.data_root / "tmp").symlink_to(tmp_path)
    result = fake_host.run("mi-ops", str(fake_host.env_file), "backup")
    assert result.returncode == 78 and "outside" in result.stderr
    assert not (fake_host.cfg.pg_root / "mi-args").exists()


# Python, not bash: a non-interactive shell's background jobs start with SIGINT ignored, and a
# shell script cannot un-ignore it. Real postgres installs its own handlers, as this does.
FAKE_POSTGRES = """#!{python}
import os, signal, sys, time
root = os.environ["MI_PG_ROOT"]
def stop(signum, frame):
    open(os.path.join(root, "postgres-signal"), "w").write(signal.Signals(signum).name)
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
locale = {k: v for k, v in os.environ.items() if k == "LANG" or k.startswith("LC_")}
open(os.path.join(root, "postgres-locale"), "w").write(repr(sorted(locale.items())))
open(os.path.join(root, "postgres-started"), "w").write(" ".join([str(os.getpid())] + sys.argv[1:]))
while True:
    time.sleep(0.1)
""".replace("{python}", sys.executable)


def test_postgres_service_does_a_fast_shutdown_on_launchd_stop(fake_host: FakeHost) -> None:
    cfg = fake_host.cfg
    write_exe(cfg.pg_bin / "postgres", FAKE_POSTGRES)
    cfg.pgdata.mkdir()
    (cfg.pgdata / "PG_VERSION").write_text("18\n")
    proc = subprocess.Popen(
        ["/bin/bash", str(OPS_DIR / "bin" / "mi-service"), "postgres", str(fake_host.env_file)],
        env=fake_host.env(),
    )
    started = cfg.pg_root / "postgres-started"
    deadline = time.monotonic() + 30
    while not started.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert started.read_text().split()[1:] == ["-D", str(cfg.pgdata)]
    assert (cfg.socket_dir.stat().st_mode & 0o777) == 0o700
    proc.send_signal(signal.SIGTERM)  # what launchctl bootout / stop sends
    assert proc.wait(timeout=30) == 0
    assert (cfg.pg_root / "postgres-signal").read_text() == "SIGINT"  # fast shutdown


def launchd_env(host: FakeHost, svc: str) -> dict[str, str]:
    """The environment launchd gives the agent: its plist's EnvironmentVariables on top of the
    session basics - no LANG/LC_* from the test runner's shell."""
    plist = host.base / "rendered" / "LaunchAgents" / f"{host.cfg.label_prefix}.{svc}.plist"
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "SHELL") if k in os.environ}
    env.update(plistlib.loads(plist.read_bytes())["EnvironmentVariables"])
    env["STUB_MOUNTS"] = str(host.mounts)
    assert not [k for k in env if k.startswith("LC_")]
    return env


def wait_for(predicate: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.1)
    return True


def test_postgres_service_gets_a_utf8_locale_under_launchd(fake_host: FakeHost) -> None:
    cfg = fake_host.cfg
    write_exe(cfg.pg_bin / "postgres", FAKE_POSTGRES)
    cfg.pgdata.mkdir()
    (cfg.pgdata / "PG_VERSION").write_text("18\n")
    mi_service = ["/bin/bash", str(OPS_DIR / "bin" / "mi-service"), "postgres", str(cfg.env_file)]
    proc = subprocess.Popen(mi_service, env=launchd_env(fake_host, "postgres"))
    try:
        assert wait_for((cfg.pg_root / "postgres-started").exists, 30)
        assert (cfg.pg_root / "postgres-locale").read_text() == "[('LANG', 'en_US.UTF-8')]"
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=30)


@pytest.mark.db
@pytest.mark.serial
def test_real_postgres_starts_under_the_launchd_environment(
    short_tmp: Path, pg_bin: Path, fake_host: FakeHost
) -> None:
    """Real postgres via mi-service with only the plist's environment: without LANG it exits
    at once on macOS ("postmaster became multithreaded during startup")."""
    cfg = fake_host_config(
        short_tmp, fake_host.stub_bin, postgres={"bin": str(pg_bin), "port": free_port()}
    )
    install_rendered(cfg, short_tmp / "rendered")
    init = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply", timeout=900)
    assert init.returncode == 0, init.stdout + init.stderr
    log = cfg.log_dir / "postgres.log"

    def log_text() -> str:  # created by mi-service once the guard passed
        return log.read_text(errors="replace") if log.exists() else ""

    mi_service = ["/bin/bash", str(OPS_DIR / "bin" / "mi-service"), "postgres", str(cfg.env_file)]
    proc = subprocess.Popen(mi_service, env=launchd_env(fake_host, "postgres"))
    try:
        ready = wait_for(
            lambda: proc.poll() is not None or "ready to accept connections" in log_text(), 300
        )
        assert ready and proc.poll() is None, log_text()
        assert "multithreaded" not in log_text()
        proc.send_signal(signal.SIGTERM)  # launchd stop: fast shutdown
        assert proc.wait(timeout=300) == 0, log_text()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=60)
        subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(cfg.pgdata), "-m", "immediate", "stop"],
                       capture_output=True)  # fmt: skip


def test_postgres_service_refuses_an_uninitialised_cluster(fake_host: FakeHost) -> None:
    write_exe(fake_host.cfg.pg_bin / "postgres", FAKE_POSTGRES)
    result = fake_host.run("mi-service", "postgres", str(fake_host.env_file))
    assert result.returncode == 78
    assert not (fake_host.cfg.pg_root / "postgres-started").exists()


def test_mi_ops_wrapper_guards_then_runs_mi_ops(fake_host: FakeHost) -> None:
    result = fake_host.run(
        "mi-ops", str(fake_host.env_file), "restore-drill", "--source", "fast"
    )
    assert result.returncode == 0, result.stderr
    args = (fake_host.cfg.pg_root / "mi-args").read_text().splitlines()
    assert args == ["ops", "restore-drill", "--source", "fast"]
    (fake_host.cfg.pg_root / "mi-args").unlink()
    fake_host.mount((fake_host.cfg.pg_volume, "apfs"))
    result = fake_host.run("mi-ops", str(fake_host.env_file), "backup")
    assert result.returncode == 78 and "refused" in result.stderr
    assert not (fake_host.cfg.pg_root / "mi-args").exists()


def test_migrate_host2_interim_script_dry_run_and_apply(fake_host: FakeHost) -> None:
    cfg = fake_host.cfg
    write_exe(
        cfg.mi_bin,
        '#!/bin/bash\nprintf "%s\\n" "$*" >>"$MI_PG_ROOT/mi-calls"\n',
    )
    dry = fake_host.run(
        "migrate-host2-interim", str(fake_host.env_file), "--stamp", "20261201T000000Z-migration"
    )
    assert dry.returncode == 0, dry.stderr
    assert "parity check after cutover:" in dry.stdout
    assert (cfg.pg_root / "mi-calls").read_text().splitlines() == [
        "ops migrate --stamp 20261201T000000Z-migration"
    ]
    (cfg.pg_root / "mi-calls").unlink()

    applied = fake_host.run(
        "migrate-host2-interim",
        str(fake_host.env_file),
        "--stamp",
        "20261201T000000Z-migration",
        "--apply",
    )
    assert applied.returncode == 0, applied.stderr
    assert (cfg.pg_root / "mi-calls").read_text().splitlines() == [
        "ops migrate --stamp 20261201T000000Z-migration --apply",
        f"ops parity-report --dump {cfg.data_root}/backups/pg/20261201T000000Z-migration "
        f"--blob-dir {cfg.data_root}/blobs --source-data-root /Volumes/mi-interim/data",
    ]


@pytest.mark.parametrize("option", ["split", "equals"])
def test_migration_wrapper_passes_source_root_to_parity(fake_host: FakeHost, option: str) -> None:
    cfg = fake_host.cfg
    write_exe(
        cfg.mi_bin,
        '#!/bin/bash\nprintf "%s\\n" "$*" >>"$MI_PG_ROOT/mi-calls"\n',
    )
    args = (
        ["--source-data-root", "/custom/host2/data"]
        if option == "split"
        else ["--source-data-root=/custom/host2/data"]
    )
    result = fake_host.run("migrate-host2-interim", str(cfg.env_file), "--apply", *args)
    assert result.returncode == 0, result.stderr
    calls = (cfg.pg_root / "mi-calls").read_text().splitlines()
    assert len(calls) == 2
    assert calls[0].endswith("--apply " + " ".join(args))
    assert calls[1].endswith("--source-data-root /custom/host2/data")


# --- pg-init-cluster -----------------------------------------------------------------------


FAKE_TOOL_DEFAULTS = {
    # initdb -D DATA ...: leaves a cluster marker behind.
    "initdb": 'mkdir -p "$2" && echo 18 >"$2/PG_VERSION"\n',
    # pg_ctl -D DATA ... start|stop: models the postmaster.pid of a running server.
    "pg_ctl": 'case ${!#} in start) touch "$2/postmaster.pid" ;; stop) rm -f "$2/postmaster.pid" ;; esac\n',
}


def fake_pg_bin(
    host: FakeHost, *, vector: bool = True, extra: dict[str, str] | None = None
) -> None:
    """Stub Postgres tools that log their calls to ``base/calls``; ``extra`` inserts shell
    lines into a tool before its default behaviour (e.g. a failure exit)."""
    share = host.base / "share"
    if vector:
        (share / "extension").mkdir(parents=True)
        (share / "extension" / "vector.control").write_text("")
    for tool in ("initdb", "pg_ctl", "postgres", "createdb", "psql"):
        body = f'#!/bin/bash\necho "{tool} $*" >>"{host.base}/calls"\n'
        body += (extra or {}).get(tool, "") + FAKE_TOOL_DEFAULTS.get(tool, "")
        write_exe(host.cfg.pg_bin / tool, body)
    write_exe(host.cfg.pg_bin / "pg_config", f"#!/bin/bash\necho {share}\n")


def calls(host: FakeHost) -> list[str]:
    path = host.base / "calls"
    return path.read_text().splitlines() if path.exists() else []


def pg_ctl_actions(host: FakeHost) -> list[str]:
    """``start`` / ``stop:<mode>`` for every pg_ctl call, in order."""
    out = []
    for line in calls(host):
        words = line.split()
        if words[0] == "pg_ctl":
            out.append("start" if words[-1] == "start" else f"stop:{words[words.index('-m') + 1]}")
    return out


def test_pg_init_dry_run_prints_the_plan_and_runs_nothing(fake_host: FakeHost) -> None:
    fake_pg_bin(fake_host)
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file))
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "dry run" in out
    initdb = next(line for line in out.splitlines() if "/initdb " in line)
    for flag in ("--data-checksums", "--auth-local=peer", "--auth-host=scram-sha-256",
                 "--locale-provider=builtin", f"-D {fake_host.cfg.pgdata}"):  # fmt: skip
        assert flag in initdb
    assert "CREATE\\ EXTENSION\\ IF\\ NOT\\ EXISTS\\ vector" in out
    assert "start only the Postgres LaunchAgent" in out
    assert "restore first, then mi db upgrade, then start the remaining LaunchAgents" in out
    assert not (fake_host.base / "calls").exists()  # nothing executed
    assert not fake_host.cfg.pgdata.exists()


@pytest.mark.parametrize("case", ["non-empty", "unmounted", "no-vector", "not-rendered"])
def test_pg_init_refusals(fake_host: FakeHost, case: str) -> None:
    fake_pg_bin(fake_host, vector=case != "no-vector")
    pgdata = fake_host.cfg.pgdata
    if case == "non-empty":
        pgdata.mkdir()
        (pgdata / "PG_VERSION").write_text("18\n")
    elif case == "unmounted":
        fake_host.mount((fake_host.cfg.data_volume, "apfs"))
    elif case == "not-rendered":
        (fake_host.etc / "pg_hba.conf").unlink()
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply")
    assert result.returncode == 2, result.stdout
    assert not (fake_host.base / "calls").exists()
    if case == "non-empty":
        assert [p.name for p in pgdata.iterdir()] == ["PG_VERSION"]  # untouched


def test_pg_init_apply_stops_the_server_exactly_once_on_success(fake_host: FakeHost) -> None:
    fake_pg_bin(fake_host)
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply")
    assert result.returncode == 0, result.stderr
    assert pg_ctl_actions(fake_host) == ["start", "stop:fast"]
    assert "stopping the temporary server" not in result.stderr


@pytest.mark.parametrize("failing", ["createdb", "psql"])
def test_pg_init_failure_after_start_stops_the_server(fake_host: FakeHost, failing: str) -> None:
    fake_pg_bin(fake_host, extra={failing: "exit 42\n"})
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply")
    assert result.returncode == 42, result.stdout + result.stderr
    assert pg_ctl_actions(fake_host) == ["start", "stop:fast"]
    assert calls(fake_host)[-1].startswith("pg_ctl ")  # nothing ran after the failure
    assert "partially initialised" in result.stderr


def test_pg_init_failed_start_still_stops_a_server_that_came_up(fake_host: FakeHost) -> None:
    # pg_ctl -w start can time out while the postmaster is up.
    fake_pg_bin(fake_host, extra={
        "pg_ctl": 'if [[ ${!#} == start ]]; then touch "$2/postmaster.pid"; exit 1; fi\n',
    })  # fmt: skip
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply")
    assert result.returncode == 1
    assert pg_ctl_actions(fake_host) == ["start", "stop:fast"]
    assert not any(c.startswith("createdb") for c in calls(fake_host))
    assert not (fake_host.cfg.pgdata / "postmaster.pid").exists()


def test_pg_init_failed_start_without_a_server_needs_no_stop(fake_host: FakeHost) -> None:
    fake_pg_bin(fake_host, extra={"pg_ctl": "[[ ${!#} == start ]] && exit 1\n"})
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply")
    assert result.returncode == 1
    assert pg_ctl_actions(fake_host) == ["start"]
    assert "no server is running" in result.stderr
    assert "could not stop" not in result.stderr
    assert "partially initialised" in result.stderr


def test_pg_init_falls_back_to_immediate_stop_and_reports_a_stuck_server(
    fake_host: FakeHost,
) -> None:
    fake_pg_bin(fake_host, extra={
        "createdb": "exit 42\n",
        "pg_ctl": "[[ ${!#} == stop ]] && exit 1\n",
    })  # fmt: skip
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply")
    assert result.returncode == 42
    assert pg_ctl_actions(fake_host) == ["start", "stop:fast", "stop:immediate"]
    assert "could not stop the server" in result.stderr


def test_pg_init_failing_final_stop_is_retried(fake_host: FakeHost) -> None:
    marker = fake_host.base / "stopped-once"
    fake_pg_bin(fake_host, extra={
        "pg_ctl": f'if [[ ${{!#}} == stop && ! -e {marker} ]]; then touch {marker}; exit 1; fi\n',
    })  # fmt: skip
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply")
    assert result.returncode == 1
    assert pg_ctl_actions(fake_host) == ["start", "stop:fast", "stop:fast"]


def test_pg_init_interrupted_by_sigterm_stops_the_server(fake_host: FakeHost) -> None:
    fake_pg_bin(fake_host, extra={"psql": "sleep 2\n"})
    proc = subprocess.Popen(
        ["/bin/bash", str(OPS_DIR / "bin" / "pg-init-cluster"), str(fake_host.env_file),
         "--apply"],
        env=fake_host.env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    deadline = time.monotonic() + 30
    while not any(c.startswith("psql") for c in calls(fake_host)):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    proc.send_signal(signal.SIGTERM)
    _, err = proc.communicate(timeout=30)
    assert proc.returncode == 143, err
    assert pg_ctl_actions(fake_host) == ["start", "stop:fast"]


@pytest.mark.parametrize("case", ["pgdata", "pgdata-parent", "socket-dir", "log-dir", "log-file"])
def test_pg_init_refuses_symlinks_out_of_the_roots(
    fake_host: FakeHost, case: str, tmp_path: Path
) -> None:
    fake_pg_bin(fake_host)
    cfg = fake_host.cfg
    outside = tmp_path / "outside"
    outside.mkdir()
    if case == "pgdata":
        cfg.pgdata.symlink_to(outside)  # an empty directory: passes the "not empty" check
    elif case == "pgdata-parent":
        cfg.pgdata.symlink_to(outside / "pg")  # dangling
    elif case == "socket-dir":
        cfg.socket_dir.symlink_to(outside)
    elif case == "log-dir":
        (cfg.data_root / "logs").symlink_to(outside)
    elif case == "log-file":
        cfg.log_dir.mkdir(parents=True)
        (outside / "init.log").write_text("")
        (cfg.log_dir / "pg-init-cluster.log").symlink_to(outside / "init.log")
    for args in ((), ("--apply",)):
        result = fake_host.run("pg-init-cluster", str(fake_host.env_file), *args)
        assert result.returncode == 2, result.stdout + result.stderr
        assert "refused" in result.stderr
    assert calls(fake_host) == []
    if case == "log-file":
        assert [p.name for p in outside.iterdir()] == ["init.log"]
        assert (outside / "init.log").read_text() == ""  # never appended to
    else:
        assert list(outside.iterdir()) == []


@pytest.mark.db
@pytest.mark.serial
def test_pg_init_apply_creates_a_cluster_with_pgvector(
    short_tmp: Path, pg_bin: Path, fake_host: FakeHost
) -> None:
    cfg = fake_host_config(
        short_tmp, fake_host.stub_bin, postgres={"bin": str(pg_bin), "port": free_port()}
    )
    install_rendered(cfg, short_tmp / "rendered")  # same paths, real Postgres tools
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply", timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "pgvector " in result.stdout
    assert (cfg.pgdata / "PG_VERSION").is_file()
    assert "include 'mi.conf'" in (cfg.pgdata / "postgresql.conf").read_text()
    assert "listen_addresses = 'localhost'" in (cfg.pgdata / "mi.conf").read_text()
    control = subprocess.run(
        [str(pg_bin / "pg_controldata"), str(cfg.pgdata)], capture_output=True, text=True
    ).stdout
    assert "Data page checksum version:           1" in control
    assert "shut down" in control  # left stopped for launchd
    # A second run refuses: the cluster is never re-initialised.
    again = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply")
    assert again.returncode == 2 and "refusing" in again.stderr


def real_pg_bin_with(short_tmp: Path, pg_bin: Path, **replace: str) -> Path:
    """A bin dir of symlinks to the real Postgres tools, with some tools replaced by scripts."""
    bindir = short_tmp / "pgbin-real"
    bindir.mkdir()
    for tool in pg_bin.iterdir():
        (bindir / tool.name).symlink_to(tool)
    for name, body in replace.items():
        (bindir / name).unlink()
        write_exe(bindir / name, body)
    return bindir


@pytest.mark.db
@pytest.mark.serial
def test_pg_init_failed_extension_creation_leaves_no_server_running(
    short_tmp: Path, pg_bin: Path, fake_host: FakeHost
) -> None:
    bindir = real_pg_bin_with(short_tmp, pg_bin, psql="#!/bin/bash\necho boom >&2\nexit 3\n")
    cfg = fake_host_config(
        short_tmp, fake_host.stub_bin, postgres={"bin": str(bindir), "port": free_port()}
    )
    install_rendered(cfg, short_tmp / "rendered")
    try:
        result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply", timeout=900)
        assert result.returncode == 3, result.stdout + result.stderr
        assert "stopping the temporary server" in result.stderr
        assert (cfg.pgdata / "PG_VERSION").is_file()  # the partial cluster is kept
        assert not (cfg.pgdata / "postmaster.pid").exists()
        status = subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(cfg.pgdata), "status"],
                                capture_output=True, text=True)  # fmt: skip
        assert status.returncode == 3, status.stdout  # no server running
    finally:
        subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(cfg.pgdata), "-m", "immediate", "stop"],
                       capture_output=True)  # fmt: skip


@pytest.mark.db
@pytest.mark.serial
def test_freshly_initialised_cluster_passes_preflight_and_takes_a_restore(
    short_tmp: Path, pg_bin: Path, fake_host: FakeHost, source: tuple[str, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    """Cutover: start only Postgres -> empty preflight -> restore -> upgrade -> check head.
    No application service or backup job is started until after this sequence."""
    from typer.testing import CliRunner

    from mi.cli import app
    from mi.ops.backup import dump_database
    from mi.ops.cli import ops_app
    from tests.ops.conftest import counts

    _, src_engine = source
    cfg = fake_host_config(
        short_tmp, fake_host.stub_bin, postgres={"bin": str(pg_bin), "port": free_port()}
    )
    install_rendered(cfg, short_tmp / "rendered")
    result = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply", timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    pg_ctl = [str(pg_bin / "pg_ctl"), "-D", str(cfg.pgdata), "-w", "-t", "300"]
    subprocess.run([*pg_ctl, "-l", str(short_tmp / "pg.log"), "start"], check=True,
                   capture_output=True)  # fmt: skip
    try:
        monkeypatch.setenv("MI_PG_DSN", cfg.pg_dsn)
        monkeypatch.setenv("MI_DATA_ROOT", str(cfg.data_root))
        monkeypatch.setenv("MI_PG_ROOT", str(cfg.pg_root))
        monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
        runner = CliRunner()
        pre = runner.invoke(ops_app, ["preflight", "--require-empty-db"])
        assert pre.exit_code == 0, pre.output
        assert "database ok: empty" in pre.output

        dump_dir = dump_database(src_engine, short_tmp / "dumps")
        restored = runner.invoke(ops_app, ["restore", "--dump", str(dump_dir),
                                           "--into-production"])  # fmt: skip
        assert restored.exit_code == 0, restored.output
        assert restored.output.startswith("PASS:")
        target = make_engine(cfg.pg_dsn)
        try:
            assert counts(target) == counts(src_engine)
            with target.connect() as conn:
                assert (
                    conn.execute(
                        text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")
                    ).scalar_one()
                    == 1
                )
        finally:
            target.dispose()
        upgraded = runner.invoke(app, ["db", "upgrade"])
        assert upgraded.exit_code == 0, upgraded.output
        current = runner.invoke(app, ["db", "current", "--check"])
        assert current.exit_code == 0 and "(head)" in current.output, current.output
        # Once restored, the database is no longer empty: a second restore is refused.
        again = runner.invoke(ops_app, ["restore", "--dump", str(dump_dir), "--into-production"])
        assert again.exit_code == 2 and "not empty" in again.output
    finally:
        subprocess.run([*pg_ctl, "-m", "fast", "stop"], capture_output=True)
