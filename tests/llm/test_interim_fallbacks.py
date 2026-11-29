"""P7 regressions for the installed print CLI and Alibaba subscription seat contracts."""

import json
from pathlib import Path

import pytest
from llm_fakes import SCHEMA, VALID, codex_ok
from typer.testing import CliRunner

from mi.llm import rawlog
from mi.llm.preflight import app
from mi.llm.providers import REGISTRY, AgyCLI, login
from mi.llm.types import NotConfigured, ProviderError


def test_agy_print_contract_delivers_complete_request(fake_cli, user_home):
    cli = fake_cli("agy")
    # agy 1.4.12 consumes stdin only with stream-json; it requires this user-event
    # shape and matching output format. Enforce the contract before returning a result.
    cli.path.write_text(
        cli.path.read_text().splitlines()[0]
        + """
import json, sys
args = sys.argv[1:]
assert "-p" not in args
assert args[args.index("--input-format") + 1] == "stream-json"
assert args[args.index("--output-format") + 1] == "stream-json"
message = json.loads(sys.stdin.read())
assert message["event"] == "user"
assert message["message"]["role"] == "user"
prompt = message["message"]["content"]
assert args[args.index("--mode") + 1] == "plan"
assert "Summarise marker-729." in prompt
assert "document-729" in prompt and "rates marker-729" in prompt
assert '"score"' in prompt
print(json.dumps({"event":"result", "result":{"status":"SUCCESS",
      "structured_output":{"answer":"yes","score":2},
      "response":'{"answer":"yes","score":2}'}}))
"""
    )
    result = AgyCLI("gemini-3.8-flash-high").complete(
        "triage",
        "Summarise marker-729.",
        SCHEMA,
        [{"id": "document-729", "text": "rates marker-729"}],
    )
    assert result.data == {"answer": "yes", "score": 2}
    (record,) = rawlog.read(rawlog.log_path())
    assert "-p" not in record["response"]["argv"]
    assert "marker-729" not in json.dumps(record["response"]["argv"])


def test_token_plan_cli_uses_seat_endpoint_and_isolated_no_tools(
    fake_cli, data_root, user_home, monkeypatch
):
    monkeypatch.setenv("BABA_API_KEY", "synthetic-subscription-key")
    monkeypatch.setenv("OPENAI_API_KEY", "foreign-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "foreign-key")
    monkeypatch.setattr(login, "keychain_read", lambda *args: pytest.fail("no Codex login needed"))
    cli = fake_cli("codex", codex_ok(VALID))
    provider = REGISTRY["baba"]("qwen3.8-max")
    assert provider.complete("t", "p", SCHEMA).data["score"] == 2
    (call,) = cli.calls
    argv = call["argv"]
    configs = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-c"]
    assert 'model_provider="baba"' in configs
    assert (
        'model_providers.baba.base_url="https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"'
        in configs
    )
    assert 'model_providers.baba.env_key="BABA_API_KEY"' in configs
    assert 'model_providers.baba.wire_api="responses"' in configs
    assert "model_providers.baba.requires_openai_auth=false" in configs
    assert argv[argv.index("-m") + 1] == "qwen3.8-max"
    assert argv[argv.index("--sandbox") + 1] == "read-only"
    assert "--ignore-user-config" in argv and "--ignore-rules" in argv
    assert "shell_tool" in argv and "multi_agent" in argv
    assert "--output-schema" in argv and "--ephemeral" in argv
    assert "p" in call["stdin"]
    assert call["env"]["HOME"] == str(user_home)
    assert Path(call["env"]["CODEX_HOME"]).is_relative_to(data_root)
    assert not Path(call["env"]["CODEX_HOME"]).exists()
    assert call["env"]["BABA_API_KEY"] == "synthetic-subscription-key"
    assert "OPENAI_API_KEY" not in call["env"] and "ANTHROPIC_API_KEY" not in call["env"]
    assert "synthetic-subscription-key" not in json.dumps(list(rawlog.read(rawlog.log_path())))


@pytest.mark.parametrize("returncode", [0, 1])
def test_agy_stream_error_is_not_a_successful_structured_reply(fake_cli, user_home, returncode):
    event = {
        "event": "result",
        "result": {
            "status": "ERROR",
            "error": "model unavailable",
            "structured_output": {"answer": "yes", "score": 2},
        },
    }
    fake_cli("agy", {"stdout": json.dumps(event), "exit": returncode})
    with pytest.raises(ProviderError, match="model unavailable"):
        AgyCLI("gemini-test").complete("t", "p", SCHEMA)


def test_token_plan_missing_key_fails_before_spending_call(fake_cli, monkeypatch):
    monkeypatch.delenv("BABA_API_KEY", raising=False)
    cli = fake_cli("codex", codex_ok(VALID))
    with pytest.raises(NotConfigured, match="BABA_API_KEY"):
        REGISTRY["baba"]("qwen3.8-max").complete("t", "p", SCHEMA)
    assert cli.calls == []


def test_token_plan_rejects_tools(fake_cli, monkeypatch):
    monkeypatch.setenv("BABA_API_KEY", "synthetic-subscription-key")
    reply = codex_ok(VALID)
    reply["stdout"] = (
        json.dumps(
            {"type": "item.completed", "item": {"type": "command_execution", "command": "pwd"}}
        )
        + "\n"
        + reply["stdout"]
    )
    fake_cli("codex", reply)
    with pytest.raises(ProviderError, match="used tools"):
        REGISTRY["baba"]("qwen3.8-max").complete("t", "p", SCHEMA)


def test_token_plan_preflight_cli(tmp_path, fake_cli, monkeypatch):
    monkeypatch.setenv("BABA_API_KEY", "synthetic-subscription-key")
    fake_cli("codex", codex_ok('{"ok":true}'))
    route = tmp_path / "routing.yaml"
    route.write_text("tasks:\n  default:\n    - [baba, qwen3.8-max, cli]\n")
    result = CliRunner().invoke(app, ["preflight", "--routing", str(route)])
    assert result.exit_code == 0, result.output
    assert "baba\tqwen3.8-max\tcli\tOK" in result.output
