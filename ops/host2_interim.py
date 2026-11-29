"""Prepare the host2 interim configuration; invoked through the guarded shell entrypoint."""

from __future__ import annotations

import ipaddress
import os
import plistlib
import shlex
import subprocess
from pathlib import Path

VOLUME = Path("/Volumes/mi-interim")
REPO = VOLUME / "repo"
DATA = VOLUME / "data"
STATE = VOLUME / "state"
ETC = VOLUME / "etc"
PREFIX = "com.mi.interim"
USER_ROOT = Path("/Users/me/mi-interim")


def tailscale_ipv4() -> str:
    """Return the node's single Tailscale IPv4 address, or fail closed."""
    try:
        result = subprocess.run(
            ["tailscale", "ip", "-4"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(
            "Cannot obtain Tailscale IPv4 address; refusing to prepare interim"
        ) from exc
    lines = result.stdout.splitlines()
    if len(lines) != 1:
        raise SystemExit(
            "Tailscale did not return exactly one IPv4 address; refusing to prepare interim"
        )
    try:
        address = ipaddress.IPv4Address(lines[0].strip())
    except ipaddress.AddressValueError as exc:
        raise SystemExit(
            "Tailscale returned an invalid IPv4 address; refusing to prepare interim"
        ) from exc
    if address not in ipaddress.IPv4Network("100.64.0.0/10"):
        raise SystemExit("Tailscale address is outside its IPv4 range; refusing to prepare interim")
    return str(address)


def write(path: Path, content: str | bytes, mode: int = 0o600) -> None:
    """Create once; never replace an operator's configuration."""
    root = USER_ROOT if path.is_relative_to(USER_ROOT) else VOLUME
    if not path.resolve().is_relative_to(root.resolve()):
        raise SystemExit(f"Refusing output outside {root}: {path}")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as handle:
        handle.write(content.encode() if isinstance(content, str) else content)


def prepare() -> None:
    if os.getuid() != 501:
        raise SystemExit("host2 interim must run as uid 501")
    bind_host = tailscale_ipv4()
    if (ETC / "mi.env").exists():
        raise SystemExit("mi.env already exists; refusing to overwrite operator configuration")
    from mi.core.guard import check_data_root
    from mi.core.settings import Settings

    check_data_root(Settings(data_root=DATA, allow_any_data_root=False))
    check_data_root(Settings(data_root=STATE, allow_any_data_root=False))
    caches = {
        "UV_CACHE_DIR": DATA / "cache/uv",
        "UV_PYTHON_INSTALL_DIR": DATA / "python",
        "PLAYWRIGHT_BROWSERS_PATH": DATA / "cache/ms-playwright",
        "HF_HOME": DATA / "cache/huggingface",
        "XDG_CACHE_HOME": DATA / "cache/xdg",
        "PIP_CACHE_DIR": DATA / "cache/pip",
        "TORCH_HOME": DATA / "cache/torch",
        "npm_config_cache": DATA / "cache/npm",
        "CARGO_HOME": DATA / "cache/cargo",
        "RUSTUP_HOME": DATA / "cache/rustup",
        "TMPDIR": DATA / "tmp",
    }
    for directory in [*caches.values(), STATE / "run", DATA / "logs/services"]:
        if not directory.resolve().is_relative_to(VOLUME.resolve()):
            raise SystemExit(f"Refusing directory outside {VOLUME}: {directory}")
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    values = {
        "MI_HOST_NAME": "host2-interim",
        "MI_DATA_VOLUME": VOLUME,
        "MI_PG_VOLUME": VOLUME,
        "MI_DATA_ROOT": DATA,
        "MI_PG_ROOT": STATE,
        "MI_PG_DATA": STATE / "pg",
        "MI_PG_BIN": VOLUME / "opt/postgresql17/bin",
        "MI_PG_PORT": "55440",
        "MI_PG_USER": "mi",
        "MI_PG_DATABASE": "mi",
        "MI_PG_SOCKET_DIR": STATE / "run",
        "MI_PG_DSN": f"postgresql+psycopg://mi@/mi?host={STATE}/run&port=55440",
        "MI_SCRATCH_DIR": VOLUME / "scratch",
        "MI_ETC_DIR": ETC,
        "MI_REPO": REPO,
        "MI_BIN": REPO / ".venv/bin/mi",
        "MI_LOG_DIR": DATA / "logs/services",
        "MI_BIND_HOST": bind_host,
        "MI_OWNER_ID": "mi",
        "MI_LLM_ROUTING": REPO / "ops/config/host2-interim-routing.yaml",
        "MI_TELEGRAM_TOKEN_FILE": "secrets/telegram-token",
        "MI_TELEGRAM_ALLOWED_CHAT_IDS": "[]",
        "MI_RETRIEVAL_EMBEDDINGS": "false",
        "PATH": "/Users/me/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "LANG": "en_US.UTF-8",
        **caches,
    }
    env = (
        "# Private host2 interim configuration. No credentials.\n"
        "unset MI_ALLOW_ANY_DATA_ROOT MI_API_TOKEN MI_TELEGRAM_BOT_TOKEN\n"
    )
    env += "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in values.items()) + "\n"
    env += "MI_CACHE_VARS=(" + " ".join(caches) + ")\n"
    env += f"MI_SVC_API=(serve api --host {bind_host} --port 8710)\n"
    env += f"MI_SVC_MCP=(serve mcp --transport streamable-http --host {bind_host} --port 8711)\n"
    env += "MI_SVC_TELEGRAM=(serve telegram)\n"
    write(ETC / "mi.env", env)
    write(
        ETC / "alembic.ini",
        f"[alembic]\nscript_location = {REPO}/src/mi/db/migrations\n",
    )
    write(
        ETC / "postgresql.mi.conf",
        f"""listen_addresses = '127.0.0.1'
port = 55440
unix_socket_directories = '{STATE}/run'
unix_socket_permissions = 0700
shared_buffers = '128MB'
max_connections = 30
work_mem = '4MB'
maintenance_work_mem = '64MB'
max_parallel_workers_per_gather = 0
logging_collector = off
log_line_prefix = '%m [%p] %q%u@%d '
log_timezone = 'UTC'
timezone = 'UTC'
""",
    )
    write(
        ETC / "pg_hba.conf",
        """local all mi peer
host all mi 127.0.0.1/32 scram-sha-256
""",
    )
    # No secret is generated or accessed by this setup script. The owner/deployer creates
    # data/keychain/api-token separately without printing it. Telegram stays unconfigured.
    launch = VOLUME / "prepared/LaunchAgents"
    base = {
        "RunAtLoad": True,
        "Nice": 15,
        # Nice 15 supplies the requested background CPU priority. Darwin background I/O
        # can indefinitely starve page-ins from this disk image on a busy shared host.
        "ProcessType": "Standard",
        "Umask": 0o077,
        "LimitLoadToSessionType": "Aqua",
        "StandardOutPath": "/dev/null",
        "StandardErrorPath": "/dev/null",
        "EnvironmentVariables": {"LANG": "en_US.UTF-8"},
    }
    for service in ("postgres", "api", "mcp", "telegram"):
        plist = {
            **base,
            "Label": f"{PREFIX}.{service}",
            "ProgramArguments": [
                "/bin/bash",
                str(REPO / "ops/bin/mi-service"),
                service,
                str(ETC / "mi.env"),
            ],
            "KeepAlive": {"PathState": {str(DATA / ".mi-data-root"): True}},
            "ThrottleInterval": 60,
            "ExitTimeOut": 600,
        }
        write(launch / f"{PREFIX}.{service}.plist", plistlib.dumps(plist))
    attach = """#!/bin/bash
set -euo pipefail
volume=/Volumes/mi-interim
if /sbin/mount | /usr/bin/grep -Fq " on $volume ("; then
  # Never attach over another mount or write through an unmounted directory.
  source /Volumes/mi-interim/repo/ops/lib/volume-guard.sh
  mi_guard_volume "$volume" "$volume/data"
  exit $?
fi
exec /usr/bin/hdiutil attach -owners on -nobrowse -mountpoint "$volume" \\
  /Users/me/mi-interim/mi-data.sparsebundle
"""
    write(USER_ROOT / "bin/attach-data", attach, 0o700)
    # The image helper outlives hdiutil and inherits its policy. Keep its nice 15 without
    # additional Darwin background I/O, which would affect every client of the image.
    write(
        launch / f"{PREFIX}.mount.plist",
        plistlib.dumps(
            {
                **base,
                "Label": f"{PREFIX}.mount",
                "ProgramArguments": ["/bin/bash", str(USER_ROOT / "bin/attach-data")],
            }
        ),
    )
    print(f"Prepared {ETC} and {launch}; no agents loaded.")


if __name__ == "__main__":
    prepare()
