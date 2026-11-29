from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mi.api.app import create_app
from mi.api.security import bind_host, load_token
from mi.api.service import OPERATIONS
from mi.cli import app
from mi.core.guard import DataRootError
from mi.core.settings import Settings
from mi.mcp.server import create_http_app, create_server, run_stdio


@pytest.mark.parametrize("authorization", [None, "Bearer wrong", "Basic test-secret", "Bearer", ""])
def test_api_requires_auth_for_all_routes_and_discovery(settings, authorization):
    service = Mock()
    headers = {"Authorization": authorization} if authorization is not None else {}
    with TestClient(create_app(settings=settings, service=service)) as client:
        for operation in OPERATIONS:
            response = client.request(
                operation.method, operation.path or f"/v1/{operation.name}", headers=headers
            )
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "Bearer"
        for path in ("/openapi.json", "/docs", "/redoc"):
            assert client.get(path, headers=headers).status_code == 401
    service.execute.assert_not_called()


def test_auth_uses_constant_time_comparison_and_rejects_duplicate_headers(settings, monkeypatch):
    from mi.api import security

    compare = Mock(wraps=security.hmac.compare_digest)
    monkeypatch.setattr(security.hmac, "compare_digest", compare)
    with TestClient(create_app(settings=settings, service=Mock())) as client:
        assert (
            client.get("/openapi.json", headers={"Authorization": "bEaReR test-secret"}).status_code
            == 200
        )
        assert (
            client.get(
                "/openapi.json",
                headers=[
                    ("Authorization", "Bearer test-secret"),
                    ("Authorization", "Bearer wrong"),
                ],
            ).status_code
            == 401
        )
    assert compare.call_args_list[0].args == (b"test-secret", b"test-secret")


@pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
def test_mcp_http_requires_auth_before_protocol_dispatch(settings, method):
    service = Mock(settings=settings)
    with TestClient(create_http_app(settings=settings, service=service)) as client:
        assert client.request(method, "/mcp").status_code == 401
        assert (
            client.request(method, "/mcp", headers={"Authorization": "Bearer wrong"}).status_code
            == 401
        )
    service.execute.assert_not_called()


def test_token_environment_keychain_and_escape_guard(settings, monkeypatch, tmp_path):
    root = settings.data_root
    assert load_token(settings) == "test-secret"
    monkeypatch.delenv("MI_API_TOKEN")
    with pytest.raises(RuntimeError, match="MI_API_TOKEN"):
        load_token(settings)
    keychain = root / "keychain"
    keychain.mkdir()
    token_file = keychain / "api-token"
    token_file.write_text("file-secret\n")
    assert load_token(settings) == "file-secret"
    token_file.write_text("  \n")
    with pytest.raises(RuntimeError, match="nonempty"):
        load_token(settings)
    token_file.unlink()
    outside = tmp_path / "outside-secret"
    outside.write_text("outside")
    token_file.symlink_to(outside)
    with pytest.raises(DataRootError, match="escapes"):
        load_token(settings)
    monkeypatch.setenv("MI_API_TOKEN", "env-secret")
    assert load_token(settings) == "env-secret"
    assert sorted(p.name for p in root.iterdir()) == ["keychain"]


@pytest.mark.anyio
async def test_services_refuse_missing_volume_before_creating_files_or_db(tmp_path, monkeypatch):
    missing = tmp_path / "missing-volume" / "data"
    settings = Settings(data_root=missing, allow_any_data_root=False)
    monkeypatch.setenv("MI_API_TOKEN", "secret")
    for factory in (create_app, create_http_app):
        with pytest.raises(DataRootError):
            factory(settings=settings)
    with pytest.raises(DataRootError):
        create_server(SimpleNamespace(settings=settings))
    with pytest.raises(DataRootError):
        await run_stdio(settings)
    assert not missing.parent.exists()


def test_bind_defaults_to_tailscale_or_loopback_and_rejects_public_interfaces(monkeypatch):
    monkeypatch.setattr(
        "mi.api.security.subprocess.run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="100.64.102.103\n"),
    )
    assert bind_host() == "100.64.102.103"
    monkeypatch.setattr("mi.api.security.subprocess.run", Mock(side_effect=FileNotFoundError))
    assert bind_host() == "127.0.0.1"
    for host in ("127.0.0.1", "::1", "100.64.0.1", "fd7a:115c:a1e0::1"):
        assert bind_host(host) == host
    for host in ("0.0.0.0", "::"):
        with pytest.raises(ValueError, match="allow-wildcard"):
            bind_host(host)
        assert bind_host(host, allow_wildcard=True) == host
    for host in ("8.8.8.8", "192.0.2.2", "example.com"):
        with pytest.raises(ValueError, match="Bind host"):
            bind_host(host, allow_wildcard=True)


def test_serve_commands_registered_and_use_private_bind(settings, monkeypatch):
    runner = CliRunner()
    for command in ([], ["api"], ["mcp"]):
        assert runner.invoke(app, ["serve", *command, "--help"]).exit_code == 0
    monkeypatch.setattr("mi.api.app.create_app", lambda: "api-app")
    monkeypatch.setattr("mi.mcp.server.create_http_app", lambda: "mcp-app")
    run = Mock()
    monkeypatch.setattr("uvicorn.run", run)
    assert runner.invoke(app, ["serve", "api", "--host", "100.64.1.2"]).exit_code == 0
    run.assert_called_with("api-app", host="100.64.1.2", port=8000, proxy_headers=False)
    assert (
        runner.invoke(
            app, ["serve", "mcp", "--transport", "streamable-http", "--host", "127.0.0.1"]
        ).exit_code
        == 0
    )
    run.assert_called_with("mcp-app", host="127.0.0.1", port=8001, proxy_headers=False)
    assert runner.invoke(app, ["serve", "api", "--host", "0.0.0.0"]).exit_code != 0
    assert (
        runner.invoke(app, ["serve", "api", "--host", "0.0.0.0", "--allow-wildcard"]).exit_code == 0
    )


@pytest.mark.parametrize("factory", [create_app, create_http_app])
def test_volume_guard_is_rechecked_at_server_startup(settings, monkeypatch, factory):
    from mi.api import security

    app = factory(settings=settings, service=Mock(settings=settings))
    monkeypatch.setattr(security, "check_data_root", Mock(side_effect=DataRootError("volume gone")))
    with pytest.raises(DataRootError, match="volume gone"), TestClient(app):
        pass
