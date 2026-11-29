"""Render ``ops/templates`` for one host into a directory. Installs nothing.

Templates use ``string.Template`` placeholders (``${name}``; ``$$`` is a literal ``$``). Every
value is escaped for the file it lands in (XML for plists, shell quoting for the environment
file and scripts, single quotes for postgresql.conf); a missing or unresolved placeholder is an
error (``Template.substitute``), and rendered plists are parsed back to check they are well-formed.

``<out>`` must lie inside a guarded data root (the host's MI_PG_ROOT or MI_DATA_ROOT, checked
by the caller): every directory is resolved inside it before anything is written, and every
file is written atomically, never through a symlink (:mod:`mi.ops.safefs`).

Output layout::

    <out>/LaunchAgents/<label>.plist    -> ~/Library/LaunchAgents   (install time)
    <out>/etc/mi-ops.env                -> <pg_root>/etc/           (install time)
    <out>/etc/postgresql.mi.conf        -> used by ops/bin/pg-init-cluster
    <out>/etc/pg_hba.conf               -> used by ops/bin/pg-init-cluster
    <out>/etc/tailscale-serve.sh        -> run by hand ("serve" exposure only)
"""

from __future__ import annotations

import plistlib
import shlex
from collections.abc import Callable
from pathlib import Path
from string import Template
from xml.sax.saxutils import escape as _xml_escape

from mi.ops import OPS_DIR
from mi.ops.config import (
    APP_SERVICES,
    BACKGROUND_NICE,
    BACKGROUND_SERVICES,
    COLLECTOR_KINDS,
    HEALTH_WATCH_INTERVAL_SECONDS,
    JOBS,
    LOCALE,
    SERVICES,
    CollectorSchedule,
    OpsConfig,
)
from mi.ops.safefs import check_leaf, contained_dir, relative_parts, write_file

# launchd's ExitTimeOut (SIGTERM, then SIGKILL after this many seconds) of every job that can have a
# browser open: collectors and session-probes. Their SIGTERM handler closes Chromium and removes
# its profile (browser_guard.kill_all_live: a few seconds), well inside it.
BROWSER_JOB_EXIT_TIMEOUT = 60

Escape = Callable[[str], str]

# The program of every LaunchAgent: ``/bin/bash -c LAUNCHER <mi-service> <service> <env file>``
# (bash makes ``<mi-service>`` its $0). It runs ops/bin/mi-service from the checkout. The
# checkout and the environment file live on the Postgres volume, so without that volume there is
# nothing to run: instead of bash's silent exit 127 the launcher refuses the way mi-service does,
# exit 78 with the whole record in syslog, where health-watch recovers it once it can run again
# (mi.health.syslog_recovery). It writes no file anywhere.
LAUNCHER = """\
if [[ -f $0 && -r $0 ]]; then exec /bin/bash "$0" "$@"; fi
line="$(date -u +%Y-%m-%dT%H:%M:%SZ) mi-service[$1:$(date +%s)-$$]: exit 78: refused: $0 is \
missing (is its volume mounted?)"
logger -t "mi-service[$1]" -- "$line" 2>/dev/null
echo "$line" >&2
exit 78
"""


class RenderError(RuntimeError):
    """A template could not be rendered safely."""


def xml_escape(value: str) -> str:
    return _xml_escape(value, {'"': "&quot;", "'": "&apos;"})


def pg_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def render_template(text: str, values: dict[str, str], escape: Escape, raw: set[str]) -> str:
    """Substitute ``values`` into ``text``; keys in ``raw`` are inserted verbatim (pre-escaped
    fragments or validated integers), all others through ``escape``."""
    escaped = {k: (v if k in raw else escape(v)) for k, v in values.items()}
    try:
        out = Template(text).substitute(escaped)
    except (KeyError, ValueError) as exc:
        raise RenderError(f"unresolved placeholder {exc}") from exc
    return out


def label(cfg: OpsConfig, service: str) -> str:
    return f"{cfg.label_prefix}.{service}"


def _base_values(cfg: OpsConfig) -> dict[str, str]:
    return {
        "host": cfg.host,
        "uid": str(cfg.uid),
        "os_user": cfg.os_user,
        "data_volume": str(cfg.data_volume),
        "pg_volume": str(cfg.pg_volume),
        "data_root": str(cfg.data_root),
        "pg_root": str(cfg.pg_root),
        "pgdata": str(cfg.pgdata),
        "pg_bin": str(cfg.pg_bin),
        "pg_port": str(cfg.pg_port),
        "pg_database": cfg.pg_database,
        "pg_shared_buffers": cfg.pg_shared_buffers,
        "pg_work_mem": cfg.pg_work_mem,
        "pg_max_connections": str(cfg.pg_max_connections),
        "pg_dsn": cfg.pg_dsn,
        "socket_dir": str(cfg.socket_dir),
        "scratch_dir": str(cfg.scratch_dir),
        "etc_dir": str(cfg.etc_dir),
        "env_file": str(cfg.env_file),
        "repo": str(cfg.repo),
        "mi_bin": str(cfg.mi_bin),
        "mi_service": str(cfg.repo / "ops" / "bin" / "mi-service"),
        "launcher": LAUNCHER,
        "log_dir": str(cfg.log_dir),
        "bind_host": cfg.bind_host,
        "path_env": cfg.path_env,
        "telegram_owner_id": cfg.telegram_owner_id,
        "telegram_allowed_chat_ids": cfg.telegram_env["MI_TELEGRAM_ALLOWED_CHAT_IDS"],
        "data_marker": str(cfg.data_marker),
        "pg_marker": str(cfg.pg_marker),
        "tailscale_bin": str(cfg.tailscale_bin),
        "api_port": str(cfg.api_port),
        "mcp_port": str(cfg.mcp_port),
        "lang": LOCALE,
    }


def _plist_environment(cfg: OpsConfig, extra: dict[str, str] | None = None) -> str:
    env = {
        "MI_DATA_ROOT": str(cfg.data_root),
        "MI_PG_ROOT": str(cfg.pg_root),
        "PATH": cfg.path_env,
        "LANG": LOCALE,
        **cfg.cache_env,
        **cfg.collector_enable_env,
        **cfg.redistribution_env,
        **(extra or {}),
    }
    return "\n".join(
        f"    <key>{xml_escape(k)}</key>\n    <string>{xml_escape(v)}</string>"
        for k, v in env.items()
    )


def _collector_schedule_xml(sched: CollectorSchedule) -> str:
    return (
        "  <key>StartCalendarInterval</key>\n"
        "  <dict>\n"
        "    <key>Hour</key>\n"
        f"    <integer>{sched.hour}</integer>\n"
        "    <key>Minute</key>\n"
        f"    <integer>{sched.minute}</integer>\n"
        "  </dict>"
    )


def _shell_assignments(cfg: OpsConfig) -> tuple[str, str, str, str]:
    caches = "\n".join(f"{k}={shlex.quote(v)}" for k, v in cfg.cache_env.items())
    args = "\n".join(
        f"MI_SVC_{name.upper()}=({' '.join(shlex.quote(a) for a in cfg.service_args(name))})"
        for name in APP_SERVICES
    )
    collector_flags = "\n".join(
        f"{k}={shlex.quote(v)}" for k, v in cfg.collector_enable_env.items()
    )
    collector_flag_names = " ".join(cfg.collector_enable_env)
    return caches, args, collector_flags, collector_flag_names


def render_plists(cfg: OpsConfig, templates: Path) -> dict[str, str]:
    base = _base_values(cfg)
    environment = _plist_environment(cfg)
    service_tmpl = (templates / "launchd" / "service.plist.tmpl").read_text(encoding="utf-8")
    job_tmpl = (templates / "launchd" / "backup.plist.tmpl").read_text(encoding="utf-8")
    raw = {
        "environment",
        "exit_timeout",
        "exit_timeout_xml",
        "hour",
        "minute",
        "nice",
        "nice_xml",
        "uid",
    }
    collector_tmpl_path = templates / "launchd" / "collector.plist.tmpl"
    raw |= {"schedule_xml"}
    out: dict[str, str] = {}
    for service in SERVICES:
        is_bg = service in BACKGROUND_SERVICES
        values = {
            **base,
            "service": service,
            "label": label(cfg, service),
            "environment": environment,
            # postgres gets a fast shutdown from mi-service; give it time to finish.
            "exit_timeout": "300" if service == "postgres" else "60",
            "nice_xml": (
                f"  <key>Nice</key>\n  <integer>{BACKGROUND_NICE}</integer>\n" if is_bg else ""
            ),
            "process_type": "Background" if is_bg else "Standard",
        }
        out[f"{label(cfg, service)}.plist"] = render_template(service_tmpl, values, xml_escape, raw)
    for job in JOBS:
        if job == "health-watch":
            # Not a night job: it checks the agents and collection all day, whatever the window.
            values = {
                **base,
                "service": job,
                "label": label(cfg, job),
                "environment": environment,
                "schedule_xml": (
                    "  <key>StartInterval</key>\n"
                    f"  <integer>{HEALTH_WATCH_INTERVAL_SECONDS}</integer>"
                ),
                "process_type": "Background",
                "exit_timeout": str(BROWSER_JOB_EXIT_TIMEOUT),
            }
            collector_tmpl = collector_tmpl_path.read_text(encoding="utf-8")
            out[f"{label(cfg, job)}.plist"] = render_template(
                collector_tmpl, values, xml_escape, raw
            )
            continue
        hour, minute = (
            (cfg.backup_hour, cfg.backup_minute)
            if job == "backup"
            else (cfg.session_probe_hour, cfg.session_probe_minute)
        )
        # launchd calendars use the host timezone. Runtime gates use the explicit IANA zone.
        # Keep backup's established time when inside the window; otherwise move it to start.
        from datetime import datetime
        from zoneinfo import ZoneInfo

        if job != "backup" or not cfg.window.contains(
            datetime(2026, 1, 15, hour, minute, tzinfo=ZoneInfo(cfg.window.timezone))
        ):
            hour, minute = map(int, cfg.window.start.split(":"))
        values = {
            **base,
            "service": job,
            "label": label(cfg, job),
            "environment": environment,
            "hour": str(hour),
            "minute": str(minute),
            "nice": str(BACKGROUND_NICE),
            "process_type": "Background",
            # session-probes launches a browser: launchd must give its SIGTERM cleanup (Chromium
            # closed, profile removed) the time it needs before it SIGKILLs. The other jobs keep
            # launchd's default (the annotation panel is deliberately left alone).
            "exit_timeout_xml": (
                f"  <key>ExitTimeOut</key>\n  <integer>{BROWSER_JOB_EXIT_TIMEOUT}</integer>\n"
                if job == "session-probes"
                else ""
            ),
        }
        out[f"{label(cfg, job)}.plist"] = render_template(job_tmpl, values, xml_escape, raw)
    enabled_collectors = [
        cfg.collectors[kind]
        for kind in COLLECTOR_KINDS
        if kind in cfg.collectors and cfg.collectors[kind].enabled
    ]
    if enabled_collectors:
        collector_tmpl = collector_tmpl_path.read_text(encoding="utf-8")
        for sched in enabled_collectors:
            svc_name = f"collect-{sched.kind}"
            c_env = _plist_environment(cfg, {f"MI_COLLECT_ENABLE_{sched.kind.upper()}": "1"})
            values = {
                **base,
                "service": svc_name,
                "label": label(cfg, svc_name),
                "environment": c_env,
                "schedule_xml": (
                    (
                        "  <key>StartInterval</key><integer>3600</integer>\n"
                        if sched.daytime == "light"
                        else ""
                    )
                    + _collector_schedule_xml(
                        CollectorSchedule(
                            sched.kind,
                            hour=int(cfg.window.start[:2]),
                            minute=int(cfg.window.start[3:]),
                        )
                    )
                ),
                "process_type": "Background",
                "exit_timeout": str(BROWSER_JOB_EXIT_TIMEOUT),
            }
            out[f"{label(cfg, svc_name)}.plist"] = render_template(
                collector_tmpl, values, xml_escape, raw
            )
    for name, text in out.items():
        try:
            plistlib.loads(text.encode("utf-8"))
        except Exception as exc:
            raise RenderError(f"{name} is not a valid plist: {exc}") from exc
    return out


def render_etc(cfg: OpsConfig, templates: Path) -> dict[str, str]:
    base = _base_values(cfg)
    caches, args, collector_flags, collector_flag_names = _shell_assignments(cfg)
    env_values = {
        **base,
        **cfg.redistribution_env,
        "cache_env": caches,
        "service_args": args,
        "cache_names": " ".join(cfg.cache_env),
        "collector_flags": collector_flags,
        "collector_flag_names": collector_flag_names,
    }
    out = {
        "mi-ops.env": render_template(
            (templates / "mi-ops.env.tmpl").read_text(encoding="utf-8"),
            env_values,
            shlex.quote,
            {"cache_env", "service_args", "cache_names", "collector_flags", "collector_flag_names"},
        ),
        "postgresql.mi.conf": render_template(
            (templates / "postgresql.mi.conf.tmpl").read_text(encoding="utf-8"),
            base,
            pg_quote,
            {"host", "pg_port", "pg_max_connections"},
        ),
        # pg_hba fields are validated identifiers (os_user) and the host name in a comment.
        "pg_hba.conf": render_template(
            (templates / "pg_hba.conf.tmpl").read_text(encoding="utf-8"),
            base,
            lambda v: v,
            set(),
        ),
    }
    if cfg.exposure == "serve":
        out["tailscale-serve.sh"] = render_template(
            (templates / "tailscale-serve.sh.tmpl").read_text(encoding="utf-8"),
            base,
            shlex.quote,
            {"host", "api_port", "mcp_port"},
        )
    return out


def _forbidden_out(out: Path) -> bool:
    resolved = out.resolve()
    agents = (Path.home() / "Library" / "LaunchAgents").resolve()
    daemons = (Path("/Library/LaunchDaemons"), Path("/Library/LaunchAgents"))
    return resolved.is_relative_to(agents) or any(resolved.is_relative_to(d) for d in daemons)


def render(cfg: OpsConfig, out: Path, *, root: Path, templates: Path | None = None) -> list[Path]:
    """Render every file for ``cfg`` under ``out``; returns the written paths. ``out`` must be
    inside ``root`` (an already guarded data root) after resolving every symlink, and no
    destination file may be a symlink; all of this is checked before any file is written. Refuses
    to write into a launchd directory: rendering never installs."""
    templates = templates or OPS_DIR / "templates"
    if _forbidden_out(out):
        raise RenderError(f"refusing to render into launchd directory {str(out)!r}")
    parts = relative_parts(root, out.absolute())
    plists = render_plists(cfg, templates)
    etc = render_etc(cfg, templates)
    targets: list[tuple[Path, str, int]] = []
    for sub, files in (("LaunchAgents", plists), ("etc", etc)):
        target = contained_dir(root, *parts, sub)
        for name, text in files.items():
            path = target / name
            check_leaf(path)
            targets.append((path, text, 0o755 if name.endswith(".sh") else 0o644))
    for path, text, mode in targets:
        write_file(path, text.encode("utf-8"), mode)
    return [path for path, _, _ in targets]
