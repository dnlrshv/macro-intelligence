import json
from pathlib import Path

import httpx
from api_fakes import write_budgets, write_key, write_prices
from llm_fakes import claude_ok, codex_error, headless_ok, write_routing
from typer.testing import CliRunner

from mi.llm import rawlog
from mi.llm.context import call_context
from mi.llm.preflight import app, run_preflight
from mi.llm.router import Routing


def _routing(tmp_path: Path) -> Path:
    return write_routing(
        tmp_path / "r.yaml",
        {
            "triage": [["claude", "haiku", "cli"], ["codex", "gpt-5.6", "cli"]],
            "default": [
                ["claude", "sonnet", "cli"],  # same provider: probed once
                ["agy", "gemini-3.1-pro", "cli"],
                ["qwen", "qwen3-coder-plus", "cli"],
                ["openai_compat", "deepseek-chat", "api"],
            ],
        },
    )


def test_preflight_probes_each_provider_once(fake_cli, tmp_path: Path) -> None:
    claude = fake_cli("claude", claude_ok(json.dumps({"ok": True})))
    codex = fake_cli("codex", codex_error("You've hit your usage limit, try again in 5 hours"))
    agy = fake_cli("agy", {"stdout": "", "stderr": "Please sign in to continue", "exit": 1})
    results = run_preflight(Routing.load(_routing(tmp_path)))
    got = {r.provider: r.status for r in results}
    assert len(results) == len(got) == 5
    assert got == {
        "claude": "OK",
        "codex": "QUOTA",
        "agy": "AUTH_EXPIRED",
        "qwen": "NOT_CONFIGURED",
        "openai_compat": "NOT_CONFIGURED",
    }
    # cheap: one tiny call per provider, no repair retries, no documents
    for cli in (claude, codex, agy):
        (call,) = cli.calls
        prompt = call["stdin"] or call["argv"][-1]
        assert len(prompt) < 1500 and "BEGIN_DOCUMENT" not in prompt
    tasks = {r["task"] for r in rawlog.read(rawlog.log_path())}
    assert tasks == {"preflight"}


def test_preflight_cli_reports_statuses(fake_cli, tmp_path: Path) -> None:
    fake_cli("claude", claude_ok(json.dumps({"ok": True})))
    fake_cli("codex", codex_error("rate limit reached"))
    fake_cli("agy", {"stdout": "", "stderr": "OAuth token has expired", "exit": 1})
    fake_cli("qwen", headless_ok(json.dumps({"ok": True})))
    result = CliRunner().invoke(app, ["preflight", "--routing", str(_routing(tmp_path))])
    assert result.exit_code == 0, result.output
    lines = {tuple(line.split("\t")[::3]) for line in result.output.splitlines()}
    assert ("claude", "OK") in lines
    assert ("codex", "QUOTA") in lines
    assert ("agy", "AUTH_EXPIRED") in lines
    assert ("qwen", "OK") in lines


def test_preflight_cli_fails_when_nothing_ok(fake_bin, data_root, tmp_path: Path) -> None:
    path = write_routing(tmp_path / "r.yaml", {"default": [["claude", "sonnet", "cli"]]})
    result = CliRunner().invoke(app, ["preflight", "--routing", str(path)])
    assert result.exit_code == 1
    assert "NOT_CONFIGURED" in result.output


def test_preflight_probes_each_api_backend(data_root, engine) -> None:
    # Q9b: API keys come from 0600 files under secrets/ and every paid probe needs the ledger.
    write_key(data_root, "deepseek-key", "sk-deepseek-0123456789abcdef")
    write_key(data_root, "openrouter-key", "sk-openrouter-expired-0123456789")
    # Generic routes bill to accounts of their own, never to a first-party provider's.
    write_budgets(data_root, {"compat-deepseek": 1, "openrouter": 1})
    free = {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0}
    write_prices(
        data_root,
        {
            "compat-deepseek": {"deepseek-chat": free, "deepseek-reasoner": free},
            "openrouter": {"or-model": free},
        },
    )
    seen: list[str] = []

    def backend(status: int) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            body = {"choices": [{"message": {"content": json.dumps({"ok": True})}}]}
            return httpx.Response(status, json=body if status == 200 else {"error": "bad key"})

        return httpx.MockTransport(handler)

    deepseek = {
        "key_file": "deepseek-key",
        "account": "compat-deepseek",
        "base_url": "https://api.deepseek.test/v1",
    }
    openrouter = {
        "key_file": "openrouter-key",
        "account": "openrouter",
        "base_url": "https://openrouter.test/api/v1",
    }
    api = {"provider": "openai_compat", "mode": "api"}
    routing = Routing.from_mapping(
        {
            "tasks": {
                "triage": [
                    {**api, "model": "deepseek-chat", **deepseek, "transport": backend(200)},
                    {**api, "model": "or-model", **openrouter, "transport": backend(401)},
                ],
                # same backend as triage's first entry, another model: probed once
                "default": [
                    {**api, "model": "deepseek-reasoner", **deepseek, "transport": backend(200)}
                ],
            }
        }
    )
    with call_context(engine=engine):
        results = run_preflight(routing)
    assert [(r.model, r.status) for r in results] == [
        ("deepseek-chat", "OK"),
        ("or-model", "AUTH_EXPIRED"),
    ]
    assert seen == [
        "https://api.deepseek.test/v1/chat/completions",
        "https://openrouter.test/api/v1/chat/completions",
    ]
    # without the cost ledger (`mi llm preflight`) the probe is a local readiness check: key,
    # price and budget are present, so OK, and nothing is sent (Gemini review)
    assert [r.status for r in run_preflight(routing)] == ["OK", "OK"]
    assert len(seen) == 2


def test_preflight_probes_each_cli_executable(fake_cli, tmp_path: Path) -> None:
    fake_cli("claude", claude_ok(json.dumps({"ok": True})))
    work = fake_cli("claude-work", {"stdout": "", "stderr": "Please run /login", "exit": 1})
    path = write_routing(
        tmp_path / "r.yaml",
        {
            "default": [
                ["claude", "sonnet", "cli"],
                {
                    "provider": "claude",
                    "model": "opus",
                    "mode": "cli",
                    "executable": str(work.path),
                },
                ["claude", "haiku", "cli"],  # same CLI as the first entry
            ]
        },
    )
    results = run_preflight(Routing.load(path))
    assert [(r.model, r.status) for r in results] == [("sonnet", "OK"), ("opus", "AUTH_EXPIRED")]


def test_login_uses_normal_provider_cli_instead_of_private_home_command(data_root: Path) -> None:
    result = CliRunner().invoke(app, ["login", "codex"])
    assert result.exit_code != 0
    assert "No such command" in result.output
    assert not (data_root / "llm_state").exists()
