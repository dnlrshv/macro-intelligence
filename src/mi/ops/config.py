"""Host configuration for the ops templates (``ops/config/<host>.toml``).

The configuration is validated fail-closed before anything is rendered:

* both data volumes are ``/Volumes/<name>`` mount points, and every runtime path (data root,
  Postgres root, PGDATA, checkout, caches, logs, sockets) lies strictly inside one of them;
* services listen on loopback (``exposure = "serve"``, published to the tailnet by
  ``tailscale serve``) or on a Tailscale address (``exposure = "bind"``), never on a wildcard or
  public address.
"""

from __future__ import annotations

import ipaddress
import json
import re
import string
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from mi.core.redistribution import (
    DEFAULT_PREMIUM_BODIES,
    DEFAULT_PREMIUM_SUMMARY_GRACE_DAYS,
    PremiumBodyPolicy,
    validate_premium_body_policy,
)
from mi.ops.window import NightWindow

APP_SERVICES = ("api", "mcp", "telegram", "workers", "scheduler")
SERVICES = ("postgres", *APP_SERVICES)  # long-running LaunchAgents (KeepAlive + PathState)
JOBS = ("backup", "session-probes", "annotation-panel", "health-watch")  # periodic LaunchAgents
HEALTH_WATCH_INTERVAL_SECONDS = 600  # com.mi.health-watch: `mi health-watch` every 10 minutes
BACKGROUND_SERVICES = ("workers", "scheduler")
BACKGROUND_NICE = 15
VALID_CLI_COMMANDS = frozenset(
    {
        ("serve", "api"),
        ("serve", "mcp"),
        ("serve", "telegram"),
        ("serve", "dashboard"),
        ("collect", "work"),
        ("collect", "schedule"),
        ("collect", "web"),
        ("collect", "email"),
        ("extract", "triage"),
        ("extract", "forecasts"),
    }
)
COLLECTOR_KINDS = ("web", "rss", "telegram", "imap", "disclosures")
_DEFAULT_COLLECTOR_SCHEDULES: dict[str, dict[str, Any]] = {
    "web": {"enabled": False, "hour": 5, "minute": 0},
    "rss": {"enabled": False, "hour": 5, "minute": 30},
    "telegram": {"enabled": False, "hour": 6, "minute": 0},
    "imap": {"enabled": False, "hour": 6, "minute": 30},
    "disclosures": {"enabled": False, "hour": 7, "minute": 0},
}
MARKER_NAME = ".mi-data-root"  # same marker as mi.core.guard, on both volumes
# launchd starts agents with no LANG/LC_*; without a valid locale the postmaster can refuse to
# start on macOS ("postmaster became multithreaded during startup"). LANG covers every LC_*
# category while none is set, so LC_ALL is left alone. en_US.UTF-8 ships with every macOS.
LOCALE = "en_US.UTF-8"

# Tailscale assigns IPv4 addresses from the CGNAT range and IPv6 from this ULA prefix.
TAILSCALE_NETS = (
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("fd7a:115c:a1e0::/48"),
)
_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*$")
_PG_MEM = re.compile(r"^[1-9][0-9]*\s*(?:kB|MB|GB|TB)$")
_ARG_FIELDS = frozenset({"bind_host", "api_port", "mcp_port"})


class ConfigError(ValueError):
    """The ops configuration is unsafe or malformed."""


@dataclass(frozen=True)
class CollectorSchedule:
    kind: str
    enabled: bool = False
    hour: int | None = None
    minute: int | None = None
    daytime: str = "off"


@dataclass(frozen=True)
class OpsConfig:
    host: str
    uid: int
    os_user: str
    label_prefix: str
    data_volume: Path
    pg_volume: Path
    data_root: Path
    pg_root: Path
    pgdata: Path
    repo: Path
    pg_bin: Path
    pg_port: int
    pg_database: str
    exposure: Literal["serve", "bind"]
    tailscale_ip: str | None
    tailscale_bin: Path
    api_port: int
    mcp_port: int
    backup_hour: int
    backup_minute: int
    session_probe_hour: int
    session_probe_minute: int
    path_env: str
    pg_shared_buffers: str = "512MB"
    pg_work_mem: str = "16MB"
    pg_max_connections: int = 30
    telegram_owner_id: str = ""
    telegram_allowed_chat_ids: tuple[int, ...] = ()
    services: dict[str, list[str]] = field(default_factory=dict)
    collectors: dict[str, CollectorSchedule] = field(default_factory=dict)
    window: NightWindow = field(default_factory=NightWindow)
    premium_bodies: PremiumBodyPolicy = DEFAULT_PREMIUM_BODIES
    premium_summary_grace_days: int = DEFAULT_PREMIUM_SUMMARY_GRACE_DAYS

    @property
    def redistribution_env(self) -> dict[str, str]:
        return {
            "MI_PREMIUM_BODIES": self.premium_bodies,
            "MI_PREMIUM_SUMMARY_GRACE_DAYS": str(self.premium_summary_grace_days),
        }

    # --- derived paths ---------------------------------------------------------------------

    @property
    def etc_dir(self) -> Path:
        return self.pg_root / "etc"

    @property
    def env_file(self) -> Path:
        return self.etc_dir / "mi-ops.env"

    @property
    def socket_dir(self) -> Path:
        return self.pg_root / "run"

    @property
    def scratch_dir(self) -> Path:
        return self.pg_root / "scratch"

    @property
    def log_dir(self) -> Path:
        return self.data_root / "logs" / "services"

    @property
    def data_marker(self) -> Path:
        return self.data_root / MARKER_NAME

    @property
    def pg_marker(self) -> Path:
        return self.pg_root / MARKER_NAME

    @property
    def mi_bin(self) -> Path:
        return self.repo / ".venv" / "bin" / "mi"

    @property
    def bind_host(self) -> str:
        return "127.0.0.1" if self.exposure == "serve" else str(self.tailscale_ip)

    @property
    def pg_dsn(self) -> str:
        """Unix-socket DSN with peer authentication: no password anywhere."""
        return (
            f"postgresql+psycopg://{self.os_user}@/{self.pg_database}"
            f"?host={self.socket_dir}&port={self.pg_port}"
        )

    @property
    def cache_env(self) -> dict[str, str]:
        """Every cache/temp directory pinned under the data root (ARCHIVE)."""
        cache = self.data_root / "cache"
        return {
            "UV_CACHE_DIR": str(cache / "uv"),
            "PLAYWRIGHT_BROWSERS_PATH": str(cache / "ms-playwright"),
            "HF_HOME": str(cache / "huggingface"),
            "XDG_CACHE_HOME": str(cache / "xdg"),
            "PIP_CACHE_DIR": str(cache / "pip"),
            "TORCH_HOME": str(cache / "torch"),
            "npm_config_cache": str(cache / "npm"),
            "TMPDIR": str(self.data_root / "tmp"),
        }

    @property
    def telegram_env(self) -> dict[str, str]:
        return {
            "MI_OWNER_ID": self.telegram_owner_id,
            "MI_TELEGRAM_ALLOWED_CHAT_IDS": json.dumps(self.telegram_allowed_chat_ids),
        }

    @property
    def collector_enable_env(self) -> dict[str, str]:
        return {
            **self.window.env,
            **{
                f"MI_COLLECT_DAYTIME_{kind.upper()}": self.collectors.get(
                    kind,
                    CollectorSchedule(
                        kind, daytime="light" if kind in {"rss", "telegram"} else "off"
                    ),
                ).daytime
                for kind in COLLECTOR_KINDS
            },
            **{
                f"MI_COLLECT_ENABLE_{kind.upper()}": (
                    "1" if self.collectors.get(kind, CollectorSchedule(kind)).enabled else "0"
                )
                for kind in COLLECTOR_KINDS
            },
        }

    def service_args(self, service: str) -> list[str]:
        values = {
            "bind_host": self.bind_host,
            "api_port": str(self.api_port),
            "mcp_port": str(self.mcp_port),
        }
        return [arg.format_map(values) for arg in self.services[service]]


def load_config(path: Path, *, require_volumes: bool = True) -> OpsConfig:
    """Load and validate ``path``. ``require_volumes=False`` (tests only, not exposed on the
    CLI) allows runtime paths outside ``/Volumes`` so scripts can be exercised in temp dirs."""
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return parse_config(raw, require_volumes=require_volumes)


def _get(raw: dict[str, Any], section: str, key: str, typ: type, default: Any = ...) -> Any:
    value = raw.get(section, {}).get(key, default)
    if value is ...:
        raise ConfigError(f"[{section}] {key} is required")
    if not isinstance(value, typ) or (typ is int and isinstance(value, bool)):
        raise ConfigError(f"[{section}] {key} must be {typ.__name__}, got {value!r}")
    return value


def _abs(raw: dict[str, Any], section: str, key: str, default: Any = ...) -> Path:
    value = _get(raw, section, key, str, default)
    p = PurePosixPath(value)
    if not p.is_absolute() or ".." in p.parts or any(c.isspace() for c in value):
        raise ConfigError(f"[{section}] {key} must be an absolute path without '..' or spaces")
    return Path(p)


def _port(raw: dict[str, Any], section: str, key: str) -> int:
    value = _get(raw, section, key, int)
    if not 1024 <= value <= 65535:
        raise ConfigError(f"[{section}] {key} must be in 1024..65535")
    return value


def _inside(path: Path, root: Path) -> bool:
    return path != root and path.is_relative_to(root)


def parse_config(raw: dict[str, Any], *, require_volumes: bool = True) -> OpsConfig:
    try:
        window = NightWindow(**raw.get("window", {}))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"[window] {exc}") from exc
    host = _get(raw, "host", "name", str)
    label_prefix = _get(raw, "host", "label_prefix", str, "com.mi")
    if not _LABEL.match(host) or not _LABEL.match(label_prefix):
        raise ConfigError("[host] name / label_prefix may only use letters, digits, '.', '-'")
    os_user = _get(raw, "host", "os_user", str)
    database = _get(raw, "postgres", "database", str, "mi")
    for name, value in (("os_user", os_user), ("database", database)):
        if not _IDENT.match(value):
            raise ConfigError(f"{name} {value!r} must be a lower-case SQL identifier")

    data_volume = _abs(raw, "volumes", "data")
    pg_volume = _abs(raw, "volumes", "pg")
    data_root = _abs(raw, "paths", "data_root")
    pg_root = _abs(raw, "paths", "pg_root")
    pgdata = _abs(raw, "paths", "pgdata", str(pg_root / "pg"))
    repo = _abs(raw, "paths", "repo")
    if (
        data_volume == pg_volume
        or data_volume.is_relative_to(pg_volume)
        or pg_volume.is_relative_to(data_volume)
    ):
        raise ConfigError("the data and Postgres volumes must be two different mount points")
    if require_volumes:
        for name, vol in (("data", data_volume), ("pg", pg_volume)):
            if len(vol.parts) != 3 or vol.parts[:2] != ("/", "Volumes"):
                raise ConfigError(f"[volumes] {name} must be a /Volumes/<name> mount point")
    for name, path, vol in (
        ("data_root", data_root, data_volume),
        ("pg_root", pg_root, pg_volume),
        ("pgdata", pgdata, pg_volume),
        ("repo", repo, pg_volume),
    ):
        if not _inside(path, vol):
            raise ConfigError(
                f"[paths] {name} {str(path)!r} must be inside the volume {str(vol)!r}"
            )
    if not _inside(pgdata, pg_root):
        raise ConfigError("[paths] pgdata must be inside pg_root")

    exposure = _get(raw, "network", "exposure", str, "serve")
    if exposure not in ("serve", "bind"):
        raise ConfigError('[network] exposure must be "serve" or "bind"')
    ts_ip = _get(raw, "network", "tailscale_ip", str, "") or None
    if exposure == "bind":
        try:
            ip = ipaddress.ip_address(ts_ip or "")
        except ValueError as exc:
            raise ConfigError('[network] exposure = "bind" needs a valid tailscale_ip') from exc
        if not any(ip in net for net in TAILSCALE_NETS):
            raise ConfigError(f"[network] tailscale_ip {ts_ip!r} is not a Tailscale address")

    ports = {
        "pg": _port(raw, "postgres", "port"),
        "api": _port(raw, "network", "api_port"),
        "mcp": _port(raw, "network", "mcp_port"),
    }
    if len(set(ports.values())) != len(ports):
        raise ConfigError("postgres, api and mcp ports must differ")

    shared_buffers = _get(raw, "postgres", "shared_buffers", str, "512MB")
    work_mem = _get(raw, "postgres", "work_mem", str, "16MB")
    for key, val in (("shared_buffers", shared_buffers), ("work_mem", work_mem)):
        if not _PG_MEM.match(val):
            raise ConfigError(
                f"[postgres] {key} {val!r} must be a positive memory size (kB/MB/GB/TB)"
            )
    max_connections = _get(raw, "postgres", "max_connections", int, 30)
    if not 5 <= max_connections <= 1000:
        raise ConfigError("[postgres] max_connections must be in 5..1000")

    hour = _get(raw, "backup", "hour", int, 3)
    minute = _get(raw, "backup", "minute", int, 15)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ConfigError("[backup] hour/minute out of range")

    path_env = _get(raw, "env", "path", str, "/usr/bin:/bin:/usr/sbin:/sbin")
    if any(not PurePosixPath(p).is_absolute() for p in path_env.split(":")):
        raise ConfigError("[env] path entries must be absolute")

    services_raw = raw.get("services", {})
    if set(services_raw) != set(APP_SERVICES):
        raise ConfigError(f"[services] must define exactly {', '.join(APP_SERVICES)}")
    services: dict[str, list[str]] = {}
    for name in APP_SERVICES:
        args = services_raw[name].get("args") if isinstance(services_raw[name], dict) else None
        if not isinstance(args, list) or not args or not all(isinstance(a, str) for a in args):
            raise ConfigError(f"[services.{name}] args must be a non-empty list of strings")
        for arg in args:
            fields = {f for _, f, _, _ in string.Formatter().parse(arg) if f is not None}
            if not fields <= _ARG_FIELDS:
                raise ConfigError(f"[services.{name}] unknown placeholder in {arg!r}")
            if "\n" in arg:
                raise ConfigError(f"[services.{name}] arguments must be single-line")
        if len(args) < 2 or (args[0], args[1]) not in VALID_CLI_COMMANDS:
            raise ConfigError(
                f"[services.{name}] unknown mi command {' '.join(args[:2])!r}; "
                "must match a valid mi CLI subcommand"
            )
        services[name] = list(args)

    collectors_raw = raw.get("collectors", {})
    if not isinstance(collectors_raw, dict):
        raise ConfigError("[collectors] must be a table")
    unknown_collectors = sorted(set(collectors_raw) - set(COLLECTOR_KINDS))
    if unknown_collectors:
        raise ConfigError(
            f"[collectors] unknown collector kind(s): {', '.join(unknown_collectors)}"
        )
    collectors: dict[str, CollectorSchedule] = {}
    for kind in COLLECTOR_KINDS:
        entry = collectors_raw.get(kind, _DEFAULT_COLLECTOR_SCHEDULES[kind])
        if not isinstance(entry, dict):
            raise ConfigError(f"[collectors.{kind}] must be a table")
        unknown_keys = sorted(set(entry) - {"enabled", "hour", "minute", "daytime"})
        if unknown_keys:
            raise ConfigError(
                f"[collectors.{kind}] unknown key(s): {', '.join(unknown_keys)}; use daily hour/minute"
            )
        enabled = entry.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ConfigError(f"[collectors.{kind}] enabled must be bool")
        c_hour = entry.get("hour")
        c_minute = entry.get("minute")
        if c_hour is None and c_minute is None:
            defaults = _DEFAULT_COLLECTOR_SCHEDULES[kind]
            c_hour, c_minute = defaults["hour"], defaults["minute"]
        if (
            not isinstance(c_hour, int)
            or isinstance(c_hour, bool)
            or not isinstance(c_minute, int)
            or isinstance(c_minute, bool)
            or not (0 <= c_hour <= 23 and 0 <= c_minute <= 59)
        ):
            raise ConfigError(f"[collectors.{kind}] hour/minute out of range")
        daytime = entry.get("daytime", "light" if kind in {"rss", "telegram"} else "off")
        if daytime not in {"light", "off"} or (
            daytime == "light" and kind not in {"rss", "telegram"}
        ):
            raise ConfigError(
                f"[collectors.{kind}] daytime must be off (or light for rss/telegram)"
            )
        collectors[kind] = CollectorSchedule(
            kind=kind, enabled=enabled, hour=c_hour, minute=c_minute, daytime=daytime
        )

    owner = _get(raw, "telegram", "owner_id", str, "").strip()
    chats = _get(raw, "telegram", "allowed_chat_ids", list, [])
    if any(not isinstance(chat, int) or isinstance(chat, bool) or chat == 0 for chat in chats):
        raise ConfigError("[telegram] allowed_chat_ids must contain nonzero integer chat IDs")
    if bool(owner) != bool(chats):
        raise ConfigError("[telegram] owner_id and allowed_chat_ids must be configured together")

    try:
        premium_bodies = validate_premium_body_policy(
            _get(raw, "redistribution", "premium_bodies", str, DEFAULT_PREMIUM_BODIES)
        )
    except ValueError as exc:
        raise ConfigError(f"[redistribution] {exc}") from exc
    grace = _get(
        raw, "redistribution", "premium_summary_grace_days", int, DEFAULT_PREMIUM_SUMMARY_GRACE_DAYS
    )
    if grace < 0:
        raise ConfigError("[redistribution] premium_summary_grace_days must be >= 0")

    cfg = OpsConfig(
        premium_bodies=premium_bodies,
        premium_summary_grace_days=grace,
        window=window,
        host=host,
        uid=_get(raw, "host", "uid", int),
        os_user=os_user,
        label_prefix=label_prefix,
        data_volume=data_volume,
        pg_volume=pg_volume,
        data_root=data_root,
        pg_root=pg_root,
        pgdata=pgdata,
        repo=repo,
        pg_bin=_abs(raw, "postgres", "bin"),
        pg_port=ports["pg"],
        pg_database=database,
        exposure=exposure,
        tailscale_ip=ts_ip,
        tailscale_bin=_abs(raw, "network", "tailscale_bin", "/usr/local/bin/tailscale"),
        api_port=ports["api"],
        mcp_port=ports["mcp"],
        backup_hour=hour,
        backup_minute=minute,
        session_probe_hour=4,
        session_probe_minute=0,
        path_env=path_env,
        pg_shared_buffers=shared_buffers,
        pg_work_mem=work_mem,
        pg_max_connections=max_connections,
        telegram_owner_id=owner,
        telegram_allowed_chat_ids=tuple(chats),
        services=services,
        collectors=collectors,
    )
    # Unix sockets are limited to 104 bytes (sun_path) on macOS.
    if len(str(cfg.socket_dir / f".s.PGSQL.{cfg.pg_port}.lock")) > 100:
        raise ConfigError(f"socket path under {str(cfg.socket_dir)!r} is too long")
    for name, value in cfg.cache_env.items():
        if not _inside(Path(value), data_root):
            raise ConfigError(f"{name} must be inside the data root")  # pragma: no cover
    return cfg
