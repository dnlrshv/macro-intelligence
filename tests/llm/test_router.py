import errno
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from llm_fakes import (
    SCHEMA,
    VALID,
    claude_error,
    claude_ok,
    codex_error,
    codex_ok,
    headless_ok,
    write_routing,
)

import mi.llm
from mi.llm import rawlog, sandbox
from mi.llm.providers import REGISTRY, Provider
from mi.llm.router import Router, Routing
from mi.llm.types import (
    AllProvidersFailed,
    ProviderError,
    QuotaExceeded,
    RawResponse,
    SchemaValidationError,
)


def test_packaged_routing_loads_with_default_route() -> None:
    routing = Routing.load()
    entries = routing.route("anything")
    assert [e.provider for e in entries][:2] == ["claude", "codex"]
    assert all(e.mode in ("cli", "api") for e in entries)


def test_yaml_routing_per_task_ordered_entries(tmp_path: Path) -> None:
    path = write_routing(
        tmp_path / "r.yaml",
        {
            "triage": [
                ["agy", "gemini-3.1-flash", "cli"],
                {"provider": "claude", "model": "haiku", "mode": "cli", "timeout_s": 60},
            ],
            "default": [["codex", "gpt-5.6", "cli"]],
        },
        timeout_s=900,
        max_repairs=1,
    )
    routing = Routing.load(path)
    triage = routing.route("triage")
    assert [(e.provider, e.model, e.mode) for e in triage] == [
        ("agy", "gemini-3.1-flash", "cli"),
        ("claude", "haiku", "cli"),
    ]
    assert triage[0].options == {"timeout_s": 900, "max_repairs": 1}
    assert triage[1].options["timeout_s"] == 60
    assert routing.route("extract")[0].provider == "codex"  # falls back to default
    built = triage[1].build()
    assert (built.timeout_s, built.max_repairs) == (60, 1)


def test_routing_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_routing(tmp_path / "r.yaml", {"default": [["qwen", "coder-model", "cli"]]})
    monkeypatch.setenv("MI_LLM_ROUTING", str(path))
    assert Routing.load().route("x")[0].provider == "qwen"


@pytest.mark.parametrize(
    "entry",
    [["nope", "m", "cli"], ["claude", "sonnet", "api"], ["claude", "sonnet"], {"provider": "x"}],
)
def test_invalid_entries_rejected(entry) -> None:
    with pytest.raises(ValueError):
        Routing.from_mapping({"tasks": {"t": [entry]}})


def test_no_route_without_default() -> None:
    routing = Routing.from_mapping({"tasks": {"t": [["claude", "sonnet", "cli"]]}})
    with pytest.raises(KeyError):
        routing.route("other")


def _router(tmp_path: Path, *entries: list[str]) -> Router:
    return Router(Routing.load(write_routing(tmp_path / "r.yaml", {"default": list(entries)})))


def test_failover_on_quota(fake_cli, tmp_path: Path) -> None:
    claude = fake_cli("claude", claude_error("Claude AI usage limit reached|1761660000"))
    codex = fake_cli("codex", codex_ok(VALID))
    result = _router(tmp_path, ["claude", "sonnet", "cli"], ["codex", "gpt-5.6", "cli"]).complete(
        "triage", "p", SCHEMA
    )
    assert result.provenance.provider == "codex"
    assert len(claude.calls) == 1 and len(codex.calls) == 1


def test_failover_on_auth_and_not_configured(fake_cli, tmp_path: Path) -> None:
    fake_cli("codex", codex_error("Not logged in. Please run codex login"))
    agy = fake_cli("agy", headless_ok(VALID))
    router = _router(
        tmp_path,
        ["qwen", "coder-model", "cli"],  # not installed -> NotConfigured
        ["openai_compat", "deepseek-chat", "api"],  # no key -> NotConfigured
        ["codex", "gpt-5.6", "cli"],  # auth expired
        ["agy", "gemini-3.1-pro", "cli"],
    )
    result = router.complete("t", "p", SCHEMA)
    assert result.provenance.provider == "agy"
    assert len(agy.calls) == 1


def test_all_failed_reports_each_provider(fake_cli, tmp_path: Path) -> None:
    fake_cli("claude", claude_error("rate limit exceeded"))
    fake_cli("codex", codex_error("Your access token expired, please log in again"))
    with pytest.raises(AllProvidersFailed) as exc:
        _router(tmp_path, ["claude", "sonnet", "cli"], ["codex", "m", "cli"]).complete(
            "t", "p", SCHEMA
        )
    statuses = [why.split(":")[0] for _, why in exc.value.failures]
    assert statuses == ["QUOTA", "AUTH_EXPIRED"]


def test_no_failover_on_other_errors(fake_cli, tmp_path: Path) -> None:
    fake_cli("claude", {"stdout": "", "stderr": "boom", "exit": 2})
    codex = fake_cli("codex", codex_ok(VALID))
    with pytest.raises(ProviderError):
        _router(tmp_path, ["claude", "sonnet", "cli"], ["codex", "m", "cli"]).complete(
            "t", "p", SCHEMA
        )
    assert codex.calls == []


def test_no_failover_on_schema_failure(fake_cli, tmp_path: Path) -> None:
    fake_cli("claude", claude_ok("not json"))
    codex = fake_cli("codex", codex_ok(VALID))
    with pytest.raises(SchemaValidationError):
        _router(tmp_path, ["claude", "sonnet", "cli"], ["codex", "m", "cli"]).complete(
            "t", "p", SCHEMA
        )
    assert codex.calls == []


def test_module_level_complete_uses_env_routing(
    fake_cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cli("claude", claude_ok(VALID))
    path = write_routing(tmp_path / "r.yaml", {"default": [["claude", "haiku", "cli"]]})
    monkeypatch.setenv("MI_LLM_ROUTING", str(path))
    result = mi.llm.complete("t", "p", SCHEMA, [{"id": "a", "text": "x"}])
    assert result.provenance.model == "haiku"


class _QuotaWithStuckWorkspace(Provider):
    name = "test_stuck"

    def check_configured(self) -> None:
        pass

    def _call(self, prompt_text: str, json_schema: Mapping[str, Any]) -> RawResponse:
        with sandbox.workspace():
            raise QuotaExceeded("rate limit exceeded")


class _Answers(Provider):
    name = "test_answers"

    def check_configured(self) -> None:
        pass

    def _call(self, prompt_text: str, json_schema: Mapping[str, Any]) -> RawResponse:
        return RawResponse(text=VALID)


@pytest.fixture
def stuck_workspaces(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(path: Path) -> None:
        raise OSError(errno.EBUSY, "synthetic cleanup failure", str(path))

    monkeypatch.setattr(sandbox, "_remove_tree", fail)
    for cls in (_QuotaWithStuckWorkspace, _Answers):
        monkeypatch.setitem(REGISTRY, cls.name, cls)


def _routing(*providers: type[Provider]) -> Routing:
    return Routing.from_mapping({"tasks": {"default": [[p.name, "m", "cli"] for p in providers]}})


def test_cleanup_failure_is_logged_when_failover_succeeds(stuck_workspaces) -> None:
    router = Router(_routing(_QuotaWithStuckWorkspace, _Answers))
    assert router.complete("t", "p", SCHEMA).data["score"] == 2
    failed, answered = rawlog.read(rawlog.log_path())
    assert failed["status"] == "QUOTA" and "synthetic cleanup failure" in failed["error"]
    assert answered["status"] == "OK"


def test_cleanup_failure_is_in_the_failover_record(stuck_workspaces) -> None:
    with pytest.raises(AllProvidersFailed) as exc:
        Router(_routing(_QuotaWithStuckWorkspace)).complete("t", "p", SCHEMA)
    ((_, why),) = exc.value.failures
    assert why.startswith("QUOTA: rate limit exceeded")
    assert "synthetic cleanup failure" in why
