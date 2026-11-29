"""ops/config/<host>.toml validation: fail closed on anything unsafe."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.ops.config import APP_SERVICES, ConfigError, load_config, parse_config
from tests.ops.conftest import HOST1_TOML, host1_raw


def bad(**changes: dict[str, Any]) -> dict[str, Any]:
    raw = copy.deepcopy(host1_raw())
    for section, values in changes.items():
        raw.setdefault(section, {}).update(values)
    return raw


def test_host1_config_matches_the_design() -> None:
    cfg = load_config(HOST1_TOML)
    assert cfg.pgdata == Path("/Volumes/mi-fast/market-intelligence/pg")
    assert cfg.data_root == Path("/Volumes/mi-archive/market-intelligence")
    assert cfg.repo.is_relative_to("/Volumes/mi-fast")  # the checkout lives on fast
    assert cfg.pg_bin == Path("/opt/homebrew/opt/postgresql@17/bin")
    assert cfg.pg_shared_buffers == "512MB"
    assert cfg.pg_work_mem == "16MB"
    assert cfg.pg_max_connections == 30
    assert cfg.uid == 501
    assert cfg.exposure == "serve" and cfg.bind_host == "127.0.0.1"
    assert "@/" in cfg.pg_dsn and ":" not in cfg.pg_dsn.split("//")[1].split("@")[0]  # no pw
    assert set(cfg.services) == set(APP_SERVICES)
    assert cfg.service_args("api") == ["serve", "api", "--host", "127.0.0.1", "--port", "8710"]
    assert cfg.service_args("mcp") == [
        "serve",
        "mcp",
        "--transport",
        "streamable-http",
        "--host",
        "127.0.0.1",
        "--port",
        "8711",
    ]
    assert cfg.service_args("telegram") == ["serve", "telegram"]
    assert cfg.service_args("workers") == ["collect", "work"]
    assert cfg.service_args("scheduler") == ["collect", "schedule"]


@pytest.mark.parametrize("service", APP_SERVICES)
def test_host1_service_commands_exist_in_mi_cli(service: str) -> None:
    cfg = load_config(HOST1_TOML)
    runner = CliRunner()
    result = runner.invoke(app, [*cfg.service_args(service), "--help"])
    assert result.exit_code == 0, f"{service}: {result.output}"


def test_caches_are_pinned_under_the_data_root() -> None:
    cfg = load_config(HOST1_TOML)
    env = cfg.cache_env
    for name in ("UV_CACHE_DIR", "PLAYWRIGHT_BROWSERS_PATH", "HF_HOME", "XDG_CACHE_HOME"):
        assert Path(env[name]).is_relative_to(cfg.data_root), name
    assert all(Path(v).is_relative_to(cfg.data_root) for v in env.values())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"volumes": {"data": "/Users/me/archive"}}, "/Volumes/<name>"),
        ({"volumes": {"pg": "/Volumes/mi-archive"}}, "two different mount points"),
        ({"paths": {"data_root": "/Users/me/mi"}}, "inside the volume"),
        ({"paths": {"data_root": "/Volumes/mi-archive"}}, "inside the volume"),
        ({"paths": {"pgdata": "/Volumes/mi-archive/market-intelligence/pg"}}, "pgdata"),
        ({"paths": {"repo": "/Users/me/market-intelligence"}}, "repo"),
        ({"paths": {"data_root": "relative/path"}}, "absolute"),
        ({"paths": {"data_root": "/Volumes/mi-archive/../x"}}, "absolute"),
        ({"paths": {"data_root": "/Volumes/mi-archive/with space"}}, "absolute"),
        ({"network": {"exposure": "public"}}, "exposure"),
        ({"network": {"exposure": "bind", "tailscale_ip": "0.0.0.0"}}, "not a Tailscale"),
        ({"network": {"exposure": "bind", "tailscale_ip": "192.0.2.5"}}, "not a Tailscale"),
        ({"network": {"exposure": "bind", "tailscale_ip": ""}}, "valid tailscale_ip"),
        ({"network": {"api_port": 5432}}, "ports must differ"),
        ({"network": {"mcp_port": 80}}, "1024..65535"),
        ({"host": {"os_user": "x; drop"}}, "identifier"),
        ({"postgres": {"database": "Mi-DB"}}, "identifier"),
        ({"host": {"label_prefix": "com mi"}}, "label_prefix"),
        ({"backup": {"hour": 24}}, "out of range"),
        ({"env": {"path": "/usr/bin:bin"}}, "absolute"),
        ({"services": {"api": {"args": ["api", "{secret}"]}}}, "unknown placeholder"),
        ({"services": {"api": {"args": ["api", "serve"]}}}, "unknown mi command"),
        ({"services": {"workers": {"args": ["worker", "run"]}}}, "unknown mi command"),
        ({"services": {"api": {"args": []}}}, "non-empty"),
        ({"services": {"cron": {"args": ["x"]}}}, "exactly"),
        ({"postgres": {"shared_buffers": "0MB"}}, "memory size"),
        ({"postgres": {"work_mem": "16MB; drop"}}, "memory size"),
        ({"postgres": {"max_connections": 2}}, "5..1000"),
    ],
)
def test_unsafe_configs_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_config(bad(**changes))


def test_bind_exposure_uses_the_tailscale_address() -> None:
    cfg = parse_config(bad(network={"exposure": "bind", "tailscale_ip": "100.64.102.103"}))
    assert cfg.bind_host == "100.64.102.103"
    assert "100.64.102.103" in cfg.service_args("mcp")
    v6 = parse_config(bad(network={"exposure": "bind", "tailscale_ip": "fd7a:115c:a1e0::1"}))
    assert v6.bind_host == "fd7a:115c:a1e0::1"


def test_socket_path_length_is_checked() -> None:
    long_root = "/Volumes/mi-fast/" + "x" * 90
    with pytest.raises(ConfigError, match="too long"):
        parse_config(bad(paths={"pg_root": long_root, "pgdata": long_root + "/pg"}))


def test_host1_defines_all_five_collectors_with_per_kind_enable_flags() -> None:
    from mi.ops.config import COLLECTOR_KINDS

    assert COLLECTOR_KINDS == ("web", "rss", "telegram", "imap", "disclosures")
    cfg = load_config(HOST1_TOML)
    assert tuple(cfg.collectors) == COLLECTOR_KINDS
    # Pre-December host1 has recurring ingestion disabled until cutover:
    assert all(cfg.collectors[k].enabled is False for k in COLLECTOR_KINDS)

    raw = copy.deepcopy(host1_raw())
    raw["collectors"]["rss"]["enabled"] = True
    raw["collectors"]["web"]["enabled"] = True
    enabled_cfg = parse_config(raw)
    assert enabled_cfg.collectors["rss"].enabled is True
    assert enabled_cfg.collectors["web"].enabled is True
    assert enabled_cfg.collectors["telegram"].enabled is False

    bad_kind = copy.deepcopy(host1_raw())
    bad_kind["collectors"]["twitter"] = {"enabled": True, "interval_minutes": 15}
    with pytest.raises(ConfigError, match="collectors"):
        parse_config(bad_kind)

    bad_sched = copy.deepcopy(host1_raw())
    bad_sched["collectors"]["rss"] = {
        "enabled": True,
        "hour": 4,
        "minute": 0,
        "interval_minutes": 15,
    }
    with pytest.raises(ConfigError, match=r"collectors\.rss"):
        parse_config(bad_sched)


def test_telegram_recipients_are_nonsecret_ops_configuration() -> None:
    raw = host1_raw()
    raw["telegram"] = {"owner_id": "synthetic-owner", "allowed_chat_ids": [101, -202]}
    cfg = parse_config(raw)
    assert cfg.telegram_env == {
        "MI_OWNER_ID": "synthetic-owner",
        "MI_TELEGRAM_ALLOWED_CHAT_IDS": "[101, -202]",
    }
    for invalid in (
        {"owner_id": "owner", "allowed_chat_ids": []},
        {"owner_id": "", "allowed_chat_ids": [101]},
        {"owner_id": "owner", "allowed_chat_ids": [True]},
        {"owner_id": "owner", "allowed_chat_ids": [0]},
    ):
        raw["telegram"] = invalid
        with pytest.raises(ConfigError, match="telegram"):
            parse_config(raw)


def test_collector_subdaily_intervals_are_rejected() -> None:
    raw = host1_raw()
    raw["collectors"]["rss"] = {"enabled": True, "interval_minutes": 15}
    with pytest.raises(ConfigError, match="daily hour/minute"):
        parse_config(raw)
