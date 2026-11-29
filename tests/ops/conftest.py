"""Fixtures for the ops tests.

* Nothing here touches a real volume, LaunchAgent directory or production database: rendered
  files go to temp dirs, shell scripts run against fake volumes whose mount table is served by
  stub ``df``/``mount`` commands, and DB tests use throw-away databases on the MI_TEST_PG_DSN
  server.
* ``short_tmp`` lives under /tmp because Unix socket paths are limited to ~100 bytes.
"""

from __future__ import annotations

import getpass
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import tomllib
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from mi.core.settings import get_settings, normalise_pg_dsn
from mi.db import migrate
from mi.db.engine import make_engine
from mi.ops import OPS_DIR
from mi.ops.config import OpsConfig, parse_config
from mi.ops.render import render
from tests.db.test_export import seed
from tests.work_window_clock import host_work_clock  # noqa: F401

HOST1_TOML = OPS_DIR / "config" / "host1.toml"
_ENV_VARS = (
    "MI_DATA_ROOT",
    "MI_PG_DSN",
    "MI_ALLOW_ANY_DATA_ROOT",
    "MI_PG_ROOT",
    "MI_PG_BIN",
    "MI_SCRATCH_DIR",
    "MI_BIN",
    "MI_DRILL_TARGET_DSN",
)

STUB_DF = r"""#!/bin/bash
# stub `df -P PATH`: the longest mounted volume in $STUB_MOUNTS containing PATH, else the boot
# data volume (where an unmounted /Volumes/<name> directory really lives).
path=${!#}
best=/System/Volumes/Data
while read -r dev vol _; do
  [[ -z $vol ]] && continue
  case $path in "$vol" | "$vol"/*) best=$vol ;; esac
done <"$STUB_MOUNTS"
echo "Filesystem 512-blocks Used Available Capacity Mounted on"
echo "/dev/stub 1000 1 999 1% $best"
"""
STUB_MOUNT = r"""#!/bin/bash
echo "/dev/disk3s1 on /System/Volumes/Data (apfs, local, journaled, nobrowse)"
while read -r dev vol fstype extra; do
  [[ -z $vol ]] && continue
  echo "$dev on $vol ($fstype, local, nodev, nosuid, journaled${extra:+, $extra})"
done <"$STUB_MOUNTS"
"""
STUB_LOGGER = """#!/bin/bash
echo "logger $*" >>"$STUB_MOUNTS.logger"
"""
# stub `log show --style ndjson --last <N>m ...` (the macOS unified log): the messages the logger
# stub recorded, as the real command prints them (one JSON event per line, then a summary).
# Records older than --last, by the UTC time they start with, are left out.
STUB_LOG = f"""#!{sys.executable}
import json, os, re, sys
from datetime import UTC, datetime, timedelta
args = sys.argv[1:]
if args[:1] != ["show"] or args[args.index("--style") + 1] != "ndjson":
    sys.exit(64)
last = re.fullmatch(r"(\\d+)([mhd])", args[args.index("--last") + 1])
unit = {{"m": "minutes", "h": "hours", "d": "days"}}[last[2]]
since = datetime.now(UTC) - timedelta(**{{unit: int(last[1])}})
try:
    with open(os.environ["STUB_MOUNTS"] + ".logger") as fh:
        lines = fh.read().splitlines()
except FileNotFoundError:
    lines = []
count = 0
for line in lines:
    _, sep, message = line.partition(" -- ")  # "logger -t TAG -- MESSAGE"
    stamp = re.match(r"\\d{{4}}-\\d\\d-\\d\\dT\\d\\d:\\d\\d:\\d\\dZ", message)
    at = stamp and datetime.strptime(stamp[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    if not sep or (at and at < since):
        continue
    print(json.dumps({{"processImagePath": "/usr/bin/logger", "messageType": "Default",
                      "eventMessage": message}}))
    count += 1
print(json.dumps({{"count": count, "finished": 1}}))
"""
STUB_DISKUTIL = f"""#!{sys.executable}
import json, os, plistlib, sys
from pathlib import Path
info = json.loads(Path(os.environ['STUB_MOUNTS'] + '.diskutil').read_text())
if sys.argv[1:3] != ['info', '-plist'] or sys.argv[3] not in info:
    sys.exit(1)
sys.stdout.buffer.write(plistlib.dumps(info[sys.argv[3]]))
"""
FAKE_MI = """#!/bin/bash
printf '%s\\n' "$@" >"$MI_PG_ROOT/mi-args"
echo "cache=$UV_CACHE_DIR tmp=$TMPDIR pwd=$PWD" >"$MI_PG_ROOT/mi-env"
echo "fake mi ran"
"""


@pytest.fixture(autouse=True)
def _isolate_mi_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def umask_022() -> Iterator[None]:
    """The common default umask, under which plain mkdir/open would make files world-readable."""
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


def mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def assert_private_tree(path: Path) -> None:
    """``path`` and everything under it: directories 0700, files 0600."""
    assert mode(path) == 0o700, f"{path}: {oct(mode(path))}"
    for child in path.rglob("*"):
        want = 0o700 if child.is_dir() else 0o600
        assert mode(child) == want, f"{child}: {oct(mode(child))}"


def host1_raw() -> dict[str, Any]:
    with HOST1_TOML.open("rb") as fh:
        return tomllib.load(fh)


@pytest.fixture
def short_tmp() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="miops", dir="/tmp")).resolve()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def write_exe(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


@dataclass
class FakeHost:
    """Two fake volumes in a temp dir, a rendered environment pointing at them, and a stub
    mount table that says which volumes are 'mounted'."""

    base: Path
    cfg: OpsConfig
    env_file: Path
    etc: Path
    mounts: Path
    stub_bin: Path

    def mount(self, *volumes: tuple[Path, str] | tuple[Path, str, str]) -> None:
        """Each volume as (mount point, fs type[, extra mount options, e.g. "noowners"])."""
        self.mounts.write_text(
            "".join(f"/dev/disk{9 + i}s1 {' '.join(map(str, v))}\n" for i, v in enumerate(volumes))
        )

    def mount_both(self) -> None:
        self.mount((self.cfg.data_volume, "apfs"), (self.cfg.pg_volume, "apfs"))

    def disk_info(self, target: str | Path, info: dict[str, Any]) -> None:
        """Replace diskutil evidence for a mount, independently of the mount table."""
        path = Path(f"{self.mounts}.diskutil")
        disks = json.loads(path.read_text()) if path.exists() else {}
        disks[str(target)] = info
        path.write_text(json.dumps(disks))

    def env(self, **extra: str) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MI_", "PG"))}
        env.update(STUB_MOUNTS=str(self.mounts), **extra)
        return env

    def run(self, script: str, *args: str, timeout: float = 120) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["/bin/bash", str(OPS_DIR / "bin" / script), *args],
            env=self.env(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )


def fake_host_config(base: Path, stub_bin: Path, **overrides: Any) -> OpsConfig:
    raw = host1_raw()
    data_vol, pg_vol = base / "Volumes" / "archive", base / "Volumes" / "fast"
    raw["volumes"] = {"data": str(data_vol), "pg": str(pg_vol)}
    raw["paths"] = {
        "data_root": str(data_vol / "market-intelligence"),
        "pg_root": str(pg_vol / "market-intelligence"),
        "pgdata": str(pg_vol / "market-intelligence" / "pg"),
        "repo": str(pg_vol / "market-intelligence" / "repo"),
    }
    raw["host"]["os_user"] = getpass.getuser()
    raw["env"] = {"path": f"{stub_bin}:/usr/bin:/bin:/usr/sbin:/sbin"}
    for section, values in overrides.items():
        raw.setdefault(section, {}).update(values)
    return parse_config(raw, require_volumes=False)


def install_rendered(cfg: OpsConfig, out: Path) -> None:
    """Render (``out``'s parent stands in for the guarded root), then copy etc/ to where the
    plists expect it (the documented install step)."""
    render(cfg, out, root=out.parent)
    shutil.copytree(out / "etc", cfg.etc_dir, dirs_exist_ok=True)


@pytest.fixture
def fake_host(short_tmp: Path) -> FakeHost:
    stub_bin = short_tmp / "stubbin"
    write_exe(stub_bin / "df", STUB_DF)
    write_exe(stub_bin / "mount", STUB_MOUNT)
    write_exe(stub_bin / "logger", STUB_LOGGER)
    write_exe(stub_bin / "diskutil", STUB_DISKUTIL)
    write_exe(stub_bin / "log", STUB_LOG)
    if sys.platform != "darwin":
        # macOS tests exercise real plutil; Linux CI uses the same plist extraction contract.
        write_exe(
            stub_bin / "plutil",
            f"""#!{sys.executable}
import plistlib, sys
try:
    value = plistlib.load(sys.stdin.buffer)[sys.argv[2]]
    expected = sys.argv[sys.argv.index('-expect') + 1]
    if type(value) is not {{'bool': bool, 'string': str}}[expected]:
        sys.exit(1)
except Exception:
    sys.exit(1)
print(str(value).lower() if isinstance(value, bool) else value)
""",
        )
    cfg = fake_host_config(short_tmp, stub_bin, postgres={"bin": str(short_tmp / "pgbin")})
    for root in (cfg.data_root, cfg.pg_root):
        root.mkdir(parents=True)
        (root / ".mi-data-root").write_text("")
    cfg.repo.mkdir(parents=True)
    write_exe(cfg.mi_bin, FAKE_MI)
    install_rendered(cfg, short_tmp / "rendered")
    mounts = short_tmp / "mounts"
    host = FakeHost(short_tmp, cfg, cfg.env_file, cfg.etc_dir, mounts, stub_bin)
    host.mount_both()
    host.disk_info("/", {"APFSContainerReference": "disk3"})
    for i, vol in enumerate((cfg.data_volume, cfg.pg_volume)):
        host.disk_info(
            vol,
            {"MountPoint": str(vol), "Internal": False, "APFSContainerReference": f"disk{9 + i}"},
        )
    return host


# --- Postgres ------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def pg_dsn() -> str:
    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MI_TEST_PG_DSN is not set")
    return normalise_pg_dsn(dsn)


@pytest.fixture
def new_database(pg_dsn: str) -> Iterator[Callable[..., str]]:
    """Factory of brand-new empty databases on the test server (a unique name, or the given
    one), dropped afterwards."""
    url = make_url(pg_dsn)
    admin = make_engine(pg_dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    created: list[str] = []

    def quoted(name: str) -> str:
        return '"' + name.replace('"', '""') + '"'

    def create(name: str | None = None) -> str:
        name = name or f"{url.database}_ops_{uuid.uuid4().hex[:8]}"
        with admin.connect() as conn:
            conn.exec_driver_sql(f"CREATE DATABASE {quoted(name)}")  # no bind-parameter parsing
        created.append(name)
        return url.set(database=name).render_as_string(hide_password=False)

    try:
        yield create
    finally:
        with admin.connect() as conn:
            for name in created:
                conn.exec_driver_sql(f"DROP DATABASE IF EXISTS {quoted(name)} WITH (FORCE)")
        admin.dispose()


@pytest.fixture(scope="session")
def pg_bin() -> Path:
    """Directory of local Postgres server tools with pgvector (initdb, pg_ctl, ...)."""
    explicit = os.environ.get("MI_TEST_PG_BIN")
    if explicit:
        bindir = Path(explicit)
    else:
        pg_config = shutil.which("pg_config")
        if not pg_config:
            pytest.skip("no local Postgres installation (pg_config) for cluster tests")
        bindir = Path(
            subprocess.run([pg_config, "--bindir"], capture_output=True, text=True).stdout.strip()
        )
    pg_config = bindir / "pg_config"
    if not (bindir / "initdb").exists() or not pg_config.exists():
        pytest.skip(f"no initdb/pg_config in {bindir}")
    share = subprocess.run([str(pg_config), "--sharedir"], capture_output=True, text=True)
    if not (Path(share.stdout.strip()) / "extension" / "vector.control").exists():
        pytest.skip(f"pgvector is not installed for {bindir}")
    return bindir


def counts(engine: Engine) -> dict[str, int]:
    with engine.connect() as conn:
        names = conn.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        ).scalars()
        return {
            f"public.{n}": conn.execute(text(f'SELECT count(*) FROM "{n}"')).scalar_one()
            for n in names
        }


@pytest.fixture
def source(new_database: Callable[[], str]) -> Iterator[tuple[str, Engine]]:
    """A migrated, seeded source database."""
    dsn = new_database()
    migrate.upgrade(dsn)
    engine = make_engine(dsn, poolclass=NullPool)
    seed(engine)
    seed(engine)
    try:
        yield dsn, engine
    finally:
        engine.dispose()
