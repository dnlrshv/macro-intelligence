"""Session alerts use the same non-interactive environment as the rendered LaunchAgent."""

import json
import os
from datetime import UTC, datetime

import httpx
import pytest

from mi.collectors.probe import ProbeReport, SessionProbeResult, deliver_session_alerts
from mi.core.settings import Settings
from mi.llm.sandbox import write_private
from mi.telegram.config import TelegramSettings
from tests.ops.conftest import FakeHost, fake_host_config, install_rendered
from tests.ops.test_render import load_plist, source_env


def test_session_alert_delivery_with_real_settings_from_rendered_ops_environment(
    fake_host: FakeHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = fake_host_config(
        fake_host.base,
        fake_host.stub_bin,
        telegram={"owner_id": "synthetic-owner", "allowed_chat_ids": [101, 202]},
    )
    out = fake_host.base / "alerts-rendered"
    install_rendered(cfg, out)
    plist = load_plist(out, "session-probes")
    assert plist["ProgramArguments"][4:] == ["session-probes", str(cfg.env_file)]
    # Source with an empty inherited environment, exactly as launchd's wrapper does.
    exported = dict(
        item.split("=", 1) for item in source_env(cfg.env_file, "env -0").split("\0") if item
    )
    for key in list(os.environ):
        if key == "MI_OWNER_ID" or key.startswith("MI_TELEGRAM_"):
            monkeypatch.delenv(key)
    for key, value in exported.items():
        monkeypatch.setenv(key, value)
    config = TelegramSettings()
    assert config.owner_id == "synthetic-owner"
    assert config.allowed_chat_ids == frozenset({101, 202})
    settings = Settings(data_root=cfg.data_root, allow_any_data_root=True)
    write_private(cfg.data_root, "secrets/telegram-token", "SYNTHETIC-TEST-TOKEN")
    sent = []

    def handle(_transport, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.telegram.org"
        assert request.url.path.endswith("/sendMessage")
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {}})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    report = ProbeReport(
        datetime.now(UTC),
        (
            SessionProbeResult(
                "ft", "https://www.ft.com/content/test", True, True, days_remaining=2
            ),
            SessionProbeResult(
                "wsj", "https://www.wsj.com/test", False, True, reason="probe failed"
            ),
        ),
    )
    assert deliver_session_alerts(report, settings=settings) == 2
    assert [payload["chat_id"] for payload in sent] == [101, 202]
    assert all("ft" in p["text"] and "wsj" in p["text"] for p in sent)
    assert "SYNTHETIC-TEST-TOKEN" not in cfg.env_file.read_text()
