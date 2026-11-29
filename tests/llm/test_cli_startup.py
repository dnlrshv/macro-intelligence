"""The real CLIs start in the user session: each runs against a loopback mock backend.

Marked `network` (real CLIs run only in network tests, never in CI) and opt-in via
MI_LLM_NETWORK_TESTS=1 like the other real-CLI tests. Nothing leaves the machine and no quota
is spent: each CLI is pointed at a local server that records the request and answers 400, so
getting a request there proves the CLI started in its workspace (canonicalized its paths, read its
config) and reached the network. agy has no endpoint override, so it is not covered here.
"""

import json
import os
import shutil
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mi.llm.providers import BabaCLI, ClaudeCLI, CodexCLI, QwenCLI
from mi.llm.providers.base import PROBE_SCHEMA
from mi.llm.types import LLMError

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("MI_LLM_NETWORK_TESTS") != "1", reason="set MI_LLM_NETWORK_TESTS=1"
    ),
]


@pytest.fixture
def backend() -> Iterator[SimpleNamespace]:
    seen: list[str] = []
    auth: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(f"{self.command} {self.path}")
            auth.append(self.headers.get("Authorization"))
            body = b'{"error": {"message": "loopback backend stops here", "type": "invalid"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}", seen=seen, auth=auth)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def temporary_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    return tmp_path / "data"


def _reaches_backend(provider: Any, backend: SimpleNamespace) -> None:
    if shutil.which(provider.exe) is None:
        pytest.skip(f"{provider.name} CLI not installed")
    with pytest.raises(LLMError) as failure:  # the backend answers 400: never a valid reply
        provider.complete("startup", 'Reply with {"ok": true}.', PROBE_SCHEMA)
    assert backend.seen, f"{provider.name} never reached the backend: {failure.value!r}"


@pytest.mark.parametrize("existing_login", [False, True])
def test_codex_starts_in_user_session(
    backend: SimpleNamespace,
    temporary_data_root: Path,
    native_write_audit,
    monkeypatch,
    existing_login,
) -> None:
    from mi.llm.providers import login

    if existing_login:
        monkeypatch.setattr(
            login, "keychain_read", lambda *args: '{"OPENAI_API_KEY":"sk-loopback-existing"}'
        )

    class LoopbackCodex(CodexCLI):
        def build_argv(self, ws, prompt_text, json_schema):  # type: ignore[no-untyped-def]
            argv, stdin = super().build_argv(ws, prompt_text, json_schema)
            provider = {
                "name": "loopback",
                "base_url": f"{backend.url}/v1",
                "wire_api": "responses",
                "requires_openai_auth": existing_login,
            }
            config = {"model_provider": "loopback"}
            config.update({f"model_providers.loopback.{k}": v for k, v in provider.items()})
            argv[-1:-1] = [a for k, v in config.items() for a in ("-c", f"{k}={json.dumps(v)}")]
            return argv, stdin

    _reaches_backend(LoopbackCodex("gpt-5.6", timeout_s=180, max_repairs=0), backend)
    assert any(path.endswith("state_5.sqlite") for path in native_write_audit)
    assert any(path.endswith("logs_2.sqlite") for path in native_write_audit)
    if existing_login:
        assert "Bearer sk-loopback-existing" in backend.auth


def test_claude_starts_in_user_session(
    backend: SimpleNamespace, temporary_data_root: Path, native_write_audit
) -> None:
    class LoopbackClaude(ClaudeCLI):
        @classmethod
        def state_env(cls, home: Path) -> dict[str, str]:
            return {
                **super().state_env(home),
                "ANTHROPIC_BASE_URL": backend.url,
                "ANTHROPIC_API_KEY": "sk-ant-loopback",
            }

    _reaches_backend(LoopbackClaude("haiku", timeout_s=180, max_repairs=0), backend)
    assert any(path.endswith(".claude.json") for path in native_write_audit)


def test_qwen_starts_in_user_session(
    backend: SimpleNamespace, temporary_data_root: Path, native_write_audit
) -> None:
    class LoopbackQwen(QwenCLI):
        @classmethod
        def state_env(cls, home: Path) -> dict[str, str]:
            return {
                **super().state_env(home),
                "OPENAI_BASE_URL": f"{backend.url}/v1",
                "OPENAI_API_KEY": "sk-loopback",
                "OPENAI_MODEL": "loopback-model",
            }

        def build_argv(self, ws, prompt_text, json_schema):  # type: ignore[no-untyped-def]
            argv, stdin = super().build_argv(ws, prompt_text, json_schema)
            return [argv[0], "--auth-type", "openai", *argv[1:]], stdin

    _reaches_backend(LoopbackQwen("loopback-model", timeout_s=180, max_repairs=0), backend)
    assert any(path.endswith("usage_record.jsonl") for path in native_write_audit)


def test_token_plan_starts_without_openai_login(
    backend, temporary_data_root, native_write_audit, monkeypatch
):
    from mi.llm.providers import login

    monkeypatch.setenv("BABA_API_KEY", "synthetic-token-plan-key")
    monkeypatch.setattr(login, "keychain_read", lambda *args: pytest.fail("no OpenAI login"))

    class LoopbackBaba(BabaCLI):
        def build_argv(self, ws, prompt_text, json_schema):
            argv, stdin = super().build_argv(ws, prompt_text, json_schema)
            argv[-1:-1] = ["-c", f'model_providers.baba.base_url="{backend.url}/v1"']
            return argv, stdin

    _reaches_backend(LoopbackBaba("qwen3.8-max", timeout_s=7200, max_repairs=0), backend)
    assert "Bearer synthetic-token-plan-key" in backend.auth
    assert any("/v1/responses" in path for path in backend.seen)
    assert any(path.startswith("runtime/baba/") for path in native_write_audit)


@pytest.fixture(autouse=True)
def native_write_audit(tmp_path, monkeypatch, temporary_data_root):
    """Use disposable login sources, never the operator's real settings or credentials."""
    from mi.llm import sandbox

    outside = tmp_path / "existing-provider-state"
    outside.mkdir()
    for variable in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "QWEN_HOME"):
        source = outside / variable
        source.mkdir()
        monkeypatch.setenv(variable, str(source))
    for variable in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        source = outside / variable
        source.mkdir()
        monkeypatch.setenv(variable, str(source))
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    original_home = os.environ.get("HOME")
    observed = []
    remove_tree = sandbox._remove_tree

    def inspect_then_remove(root):
        observed.extend(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        remove_tree(root)

    monkeypatch.setattr(sandbox, "_remove_tree", inspect_then_remove)
    yield observed
    assert os.environ.get("HOME") == original_home
    assert sorted(p.relative_to(outside).as_posix() for p in outside.rglob("*")) == sorted(
        (
            "CODEX_HOME",
            "CLAUDE_CONFIG_DIR",
            "QWEN_HOME",
            "XDG_CONFIG_HOME",
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            "XDG_STATE_HOME",
        )
    ), "native CLI wrote into the existing login/cache directories outside MI_DATA_ROOT"
    assert not list((temporary_data_root / "tmp" / "llm").glob("call-*"))


def test_claude_uses_existing_oauth_login_with_relocated_state(
    backend, native_write_audit, monkeypatch
):
    from mi.llm.providers import login

    credential = json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": "loopback-existing-oauth",
                "refreshToken": "loopback-refresh",
                "expiresAt": 4_000_000_000_000,
                "scopes": ["user:inference", "user:profile"],
                "subscriptionType": "max",
                "rateLimitTier": "default_claude_max_5x",
            }
        }
    )
    monkeypatch.setattr(login, "keychain_read", lambda *args: credential)

    class LoopbackClaude(ClaudeCLI):
        @classmethod
        def state_env(cls, home):
            return {**super().state_env(home), "ANTHROPIC_BASE_URL": backend.url}

    _reaches_backend(LoopbackClaude("haiku", timeout_s=180, max_repairs=0), backend)
    assert "Bearer loopback-existing-oauth" in backend.auth
    assert any("/v1/messages" in path for path in backend.seen)
    assert any(path.endswith(".claude.json") for path in native_write_audit)
