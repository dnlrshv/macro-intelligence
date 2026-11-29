"""Q2d routing regressions: every seat and independent Antigravity pools."""

import pytest

from mi.llm.preflight import run_preflight
from mi.llm.providers.agy import AgyCLI
from mi.llm.router import RouteEntry, Router, Routing
from mi.llm.types import ProviderError, QuotaExceeded


@pytest.mark.parametrize("family", ["claude-opus-5-5", "claude-sonnet-5-5"])
@pytest.mark.parametrize("effort", ["low", "medium", "high", "max"])
def test_agy_claude_effort_resolves_to_model_id(family, effort):
    assert AgyCLI(family, effort=effort).model == f"{family}-{effort}"
    assert AgyCLI(f"{family}-{effort}").model == f"{family}-{effort}"


def test_agy_claude_capability_keeps_gpt_oss_and_other_models_deferred():
    assert AgyCLI("claude-sonnet-5-5", effort="high").model == "claude-sonnet-5-5-high"
    for model in ["gpt-oss-120b", "gpt-6-luna", "claude-fable-5-1"]:
        with pytest.raises(ValueError):
            AgyCLI(model)


@pytest.mark.parametrize("first_status", ["OK", "AUTH_EXPIRED", "NOT_CONFIGURED", "QUOTA"])
def test_router_preflight_independent_agy_pools(monkeypatch, first_status):
    calls = []

    def probe(self):
        calls.append(self.model)
        return first_status if self.model.startswith("gemini-") else "OK"

    monkeypatch.setattr(AgyCLI, "probe", probe)
    entries = tuple(
        RouteEntry("agy", model, "cli")
        for model in ["gemini-4-argon-high", "claude-opus-5-5-high", "claude-sonnet-5-5-high"]
    )
    routing = Routing({"annotation": entries})
    selected = Router(routing).preflight("annotation")
    assert "claude-opus-5-5-high" in calls
    assert [e.model for e in selected.routing.route("annotation")][-2:] == [
        "claude-opus-5-5-high",
        "claude-sonnet-5-5-high",
    ]
    calls.clear()
    assert len(run_preflight(routing)) == 2
    assert calls == ["gemini-4-argon-high", "claude-opus-5-5-high"]


@pytest.mark.parametrize("failure", [None, QuotaExceeded("quota"), ProviderError("broken")])
def test_panel_runs_every_seat_without_first_success_fallback(monkeypatch, failure):
    calls = []

    def complete(self, *args, **kwargs):
        calls.append(self.model)
        if failure and self.model == "gemini-4-argon-high":
            raise failure
        return self.model

    monkeypatch.setattr(AgyCLI, "complete", complete)
    entries = tuple(
        RouteEntry("agy", model, "cli")
        for model in ["gemini-4-argon-high", "claude-opus-5-5-high", "claude-sonnet-5-5-high"]
    )
    results = Router(Routing({"annotation": entries})).complete_panel("annotation", "p", {})
    assert calls == [entry.model for entry in entries]
    assert len(results) == 3
    assert results[0].error is failure
    assert results[-1].result == "claude-sonnet-5-5-high"


@pytest.mark.parametrize("family", ["claude-opus-5-5", "claude-sonnet-5-5"])
def test_agy_claude_uses_existing_no_tools_sandbox_and_raw_logs(
    family,
    fake_cli,
    data_root,
    user_home,
    monkeypatch,
):
    import json
    from pathlib import Path

    from llm_fakes import SCHEMA, VALID, headless_ok

    from mi.llm import rawlog, sandbox
    from mi.llm.providers.agy import FORCED_SETTINGS, SETTINGS

    writes = []
    original_write = sandbox.write_private

    def guarded_write(root, relpath, value):
        assert root.is_relative_to(data_root)
        writes.append((relpath, value))
        return original_write(root, relpath, value)

    monkeypatch.setattr(sandbox, "write_private", guarded_write)
    cli = fake_cli("agy", headless_ok(VALID))
    AgyCLI(family, effort="high").complete(
        "annotation", "p", SCHEMA, [{"id": "d", "text": "untrusted"}]
    )
    call = cli.calls[0]
    argv = call["argv"]
    assert argv[argv.index("--model") + 1] == family + "-high"
    assert argv[argv.index("--mode") + 1] == "plan"
    assert (SETTINGS, json.dumps(FORCED_SETTINGS)) in writes
    assert all(
        call["env"][key].startswith(str(data_root))
        for key in [
            "TMPDIR",
            "XDG_CONFIG_HOME",
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            "XDG_STATE_HOME",
        ]
    )
    assert Path(call["cwd"]).is_relative_to(data_root)
    assert "BEGIN_DOCUMENT" in json.loads(call["stdin"])["message"]["content"]
    assert next(rawlog.read(rawlog.log_path()))["model"] == family + "-high"


def test_cli_version_discovery_uses_guarded_runtime_and_does_not_send_documents(
    fake_cli, data_root
):
    cli = fake_cli("agy", {"stdout": "agy 1.4.12\n"})
    assert AgyCLI("claude-opus-5-5-high").cli_version() == "agy 1.4.12"
    call = cli.calls[0]
    assert call["argv"][-1] == "--version"
    assert not call["stdin"]
    assert all(
        call["env"][key].startswith(str(data_root))
        for key in [
            "TMPDIR",
            "XDG_CONFIG_HOME",
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            "XDG_STATE_HOME",
        ]
    )


def test_codex_panel_effort_reaches_native_cli(fake_cli, data_root):
    from llm_fakes import SCHEMA

    from mi.llm import sandbox
    from mi.llm.providers.codex import CodexCLI

    with sandbox.workspace() as ws:
        argv, _ = CodexCLI("gpt-6-luna", effort="high").build_argv(ws, "p", SCHEMA)
    assert 'model_reasoning_effort="high"' in argv
