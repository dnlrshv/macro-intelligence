from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ops import host2_interim


def test_tailscale_ipv4_requires_one_valid_tailnet_address(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(argv)
        assert kwargs["check"] is True
        assert kwargs["timeout"] == 10
        return SimpleNamespace(stdout="100.64.237.123\n")

    monkeypatch.setattr(host2_interim.subprocess, "run", run)
    assert host2_interim.tailscale_ipv4() == "100.64.237.123"
    assert calls == [["tailscale", "ip", "-4"]]


@pytest.mark.parametrize("stdout", ["", "not-an-ip\n", "192.0.2.2\n", "100.64.1.2\n100.64.1.3\n"])
def test_tailscale_ipv4_fails_closed_on_invalid_output(
    monkeypatch: pytest.MonkeyPatch, stdout: str
) -> None:
    monkeypatch.setattr(
        host2_interim.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=stdout),
    )
    with pytest.raises(SystemExit, match="Tailscale"):
        host2_interim.tailscale_ipv4()


def test_tailscale_ipv4_fails_closed_when_command_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise subprocess.CalledProcessError(1, "tailscale")

    monkeypatch.setattr(host2_interim.subprocess, "run", fail)
    with pytest.raises(SystemExit, match="Cannot obtain Tailscale"):
        host2_interim.tailscale_ipv4()


def test_prepare_binds_api_and_mcp_to_tailscale_ip_and_prepares_telegram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    volume = tmp_path / "volume"
    user_root = tmp_path / "user"
    repo = volume / "repo"
    data = volume / "data"
    state = volume / "state"
    etc = volume / "etc"
    prepared = volume / "prepared" / "LaunchAgents"
    for name, value in {
        "VOLUME": volume,
        "USER_ROOT": user_root,
        "REPO": repo,
        "DATA": data,
        "STATE": state,
        "ETC": etc,
    }.items():
        monkeypatch.setattr(host2_interim, name, value)
    monkeypatch.setattr(host2_interim.os, "getuid", lambda: 501)
    monkeypatch.setattr(host2_interim, "tailscale_ipv4", lambda: "100.64.237.123")
    monkeypatch.setattr("mi.core.guard.check_data_root", lambda settings: None)
    host2_interim.prepare()

    env = (etc / "mi.env").read_text()
    assert "export MI_BIND_HOST=100.64.237.123" in env
    assert "MI_SVC_API=(serve api --host 100.64.237.123 --port 8710)" in env
    assert (
        "MI_SVC_MCP=(serve mcp --transport streamable-http --host 100.64.237.123 --port 8711)"
        in env
    )
    assert "--host 0.0.0.0" not in env and "--host 127.0.0.1" not in env
    assert (prepared / "com.mi.interim.telegram.plist").is_file()
    assert "MI_TELEGRAM_TOKEN_FILE=secrets/telegram-token" in env


def test_interim_runbook_documents_bind_serve_admin_and_reused_telegram_bot() -> None:
    doc = Path("docs/interim-host2.md").read_text()
    assert "`exposure=bind`" in doc
    assert "tailscale ip -4" in doc
    assert "100.64.237.123:8710" in doc
    assert "100.64.237.123:8711/mcp" in doc
    assert "Serve is optional" in doc
    assert "tailnet admin" in doc
    assert "loaded" in doc.lower()
    assert "existing send-only trading-bot notifier bot" in doc
    assert "data/secrets/telegram-token" in doc


def test_interim_routing_keeps_only_configured_non_claude_fallbacks() -> None:
    from mi.llm.router import Routing

    routing = Routing.load("ops/config/host2-interim-routing.yaml")
    providers = [(entry.provider, entry.model, entry.mode) for entry in routing.route("default")]
    assert providers == [
        ("codex", "gpt-6.1-sol", "cli"),
        ("agy", "gemini-3.8-flash-high", "cli"),
        ("baba", "qwen3.8-max", "cli"),
    ]


def test_interim_runbook_documents_owner_approved_baba_credential_loader() -> None:
    doc = Path("docs/interim-host2.md").read_text()
    owner_setup = doc.split("5. For a fresh Qwen setup,", 1)[1].split("## Review follow-ups", 1)[0]
    assert "`/Volumes/mi-interim/data/secrets/baba-api-key`, mode `0600`" in owner_setup
    assert "owner-approved file is already installed" in owner_setup
    assert "temporary CLI process" in owner_setup
    assert "copy of the interim environment" in owner_setup
    assert (
        'export BABA_API_KEY="$(cat /Volumes/mi-interim/data/secrets/baba-api-key)"' in owner_setup
    )
    assert (
        "live service environment `/Volumes/mi-interim/etc/mi.env` already contains" in owner_setup
    )
    assert "`BABA_API_KEY` from the environment only and never opens the secret file" in owner_setup
    assert "Never display, print or log its contents" in owner_setup
    assert "Keep shell tracing (`set -x`) disabled" in owner_setup
    assert "Live Qwen acceptance remains" in owner_setup
    assert "Qwen is pending the owner credential" not in doc


def test_serve_upstreams_require_listener_reconfiguration() -> None:
    doc = Path("docs/interim-host2.md").read_text()
    switch = doc.index("During an owner-operated switch")
    publish = doc.index("tailscale serve --bg --https=443 http://127.0.0.1:8710")
    assert switch < publish
    instructions = doc[switch:publish]
    assert "MI_BIND_HOST=127.0.0.1" in instructions
    assert "MI_SVC_API" in instructions and "MI_SVC_MCP" in instructions
    assert "`--host`" in instructions and "Restart only" in instructions
    assert "verify their token-authenticated loopback" in instructions
