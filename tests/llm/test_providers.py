import dataclasses
import json
from pathlib import Path

import pytest
from jsonschema.exceptions import SchemaError
from llm_fakes import (
    SCHEMA,
    VALID,
    claude_error,
    claude_ok,
    codex_error,
    codex_ok,
    headless_ok,
)
from referencing.exceptions import Unresolvable
from test_batching import EQUIVALENT

from mi.llm import rawlog
from mi.llm.batching import batch_schema
from mi.llm.prompt import sha256_hex
from mi.llm.providers import AgyCLI, ClaudeCLI, CodexCLI, QwenCLI, base
from mi.llm.providers.codex import strict_schema
from mi.llm.types import (
    AuthExpired,
    Document,
    LLMTimeout,
    NotConfigured,
    ProviderError,
    QuotaExceeded,
    SandboxError,
    SchemaValidationError,
)
from mi.llm.validate import check_schema, validation_errors

DOCS = [Document("doc-1", "Fed holds rates at 4.25%."), Document("doc-2", "ECB cuts by 25bp.")]


def _flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_claude_adapter_runs_print_mode_json_with_no_tools_and_no_mcp(fake_cli) -> None:
    cli = fake_cli("claude", claude_ok(VALID))
    result = ClaudeCLI("sonnet").complete("triage", "Summarise.", SCHEMA, DOCS)
    assert result.data == {"answer": "yes", "score": 2}
    argv = cli.calls[0]["argv"]
    assert argv[0] == "-p"
    assert _flag(argv, "--model") == "sonnet"
    assert _flag(argv, "--output-format") == "json"
    assert _flag(argv, "--tools") == ""  # "" disables every built-in tool
    assert "Bash" in _flag(argv, "--disallowedTools")
    assert "--strict-mcp-config" in argv
    assert json.loads(_flag(argv, "--mcp-config")) == {"mcpServers": {}}
    assert not any("dangerously" in a for a in argv)
    # documents travel on stdin, inside delimited blocks after the injection warning
    stdin = cli.calls[0]["stdin"]
    assert "untrusted DATA" in stdin
    assert '<<<BEGIN_DOCUMENT id="doc-1"' in stdin and "Fed holds rates" in stdin


def test_codex_adapter_uses_exec_read_only_sandbox_and_output_schema(fake_cli) -> None:
    cli = fake_cli("codex", codex_ok(VALID))
    result = CodexCLI("gpt-5.6").complete("triage", "Summarise.", SCHEMA, DOCS)
    assert result.data["score"] == 2
    assert (result.provenance.input_tokens, result.provenance.output_tokens) == (20, 5)
    call = cli.calls[0]
    argv = call["argv"]
    assert argv[0] == "exec"
    assert _flag(argv, "-m") == "gpt-5.6"
    assert _flag(argv, "--sandbox") == "read-only"
    schema_arg = _flag(argv, "--output-schema")
    # strict structured outputs reject annotation keywords like $id; the rest is passed through
    assert json.loads(call["files"][schema_arg]) == {k: v for k, v in SCHEMA.items() if k != "$id"}
    assert "--ignore-user-config" in argv and "--skip-git-repo-check" in argv
    assert argv[-1] == "-"  # prompt on stdin
    assert "doc-2" in call["stdin"]
    # the schema/output files live outside the (empty) working directory
    assert not Path(schema_arg).resolve().is_relative_to(Path(call["cwd"]).resolve())


def test_agy_adapter_print_mode_with_json_schema(fake_cli) -> None:
    cli = fake_cli("agy", headless_ok(VALID))
    result = AgyCLI("gemini-3.1-pro").complete("triage", "Summarise.", SCHEMA, DOCS)
    assert result.provenance.provider == "agy"
    call = cli.calls[0]
    argv = call["argv"]
    assert _flag(argv, "--model") == "gemini-3.1-pro"
    assert _flag(argv, "--output-format") == "stream-json"
    assert _flag(argv, "--input-format") == "stream-json"
    assert json.loads(call["files"][_flag(argv, "--json-schema")]) == SCHEMA
    message = json.loads(call["stdin"])
    assert message["event"] == message["message"]["role"] == "user"
    assert "Fed holds rates" in message["message"]["content"]
    assert '<<<BEGIN_DOCUMENT id="doc-1"' in message["message"]["content"]
    assert _flag(argv, "--mode") == "plan"
    assert "-p" not in argv
    assert not any("dangerously" in a for a in argv)


def test_agy_structured_output_object_accepted(fake_cli) -> None:
    envelope = {"type": "result", "is_error": False, "structured_output": json.loads(VALID)}
    fake_cli("agy", {"stdout": json.dumps(envelope)})
    assert AgyCLI("gemini-3.1-pro").complete("t", "p", SCHEMA).data["answer"] == "yes"


def test_agy_requires_gemini_model() -> None:
    with pytest.raises(ValueError, match="gemini"):
        AgyCLI("gpt-5")


def test_qwen_adapter_blocks_tools_and_mcp(fake_cli) -> None:
    cli = fake_cli("qwen", headless_ok(VALID))
    assert QwenCLI("coder-model").complete("t", "p", SCHEMA, DOCS).data["score"] == 2
    argv = cli.calls[0]["argv"]
    assert _flag(argv, "--max-tool-calls") == "0"
    assert _flag(argv, "--output-format") == "json"
    assert _flag(argv, "--json-schema").startswith("@")
    assert _flag(argv, "-p") == "Read and follow the complete request provided on standard input."
    assert cli.calls[0]["stdin"]
    assert "--safe-mode" in argv
    assert "--allowed-mcp-server-names" in argv
    assert "--yolo" not in argv


def test_qwen_leaves_shared_settings_unchanged_and_confines_runtime(
    fake_cli, data_root: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = user_home / ".qwen" / "settings.json"
    settings.parent.mkdir(parents=True)
    original = '{"security":{"auth":{"selectedType":"openai"}}}'
    settings.write_text(original)
    monkeypatch.setenv("QWEN_HOME", str(settings.parent))
    cli = fake_cli("qwen", headless_ok(VALID))

    QwenCLI("qwen3-coder-plus").complete("t", "p", SCHEMA)
    (call,) = cli.calls
    assert Path(call["env"]["QWEN_HOME"]).is_relative_to(data_root)
    assert Path(call["env"]["QWEN_RUNTIME_DIR"]).is_relative_to(data_root)
    assert call["env"]["QWEN_RUNTIME_DIR"] == call["env"]["QWEN_HOME"]
    assert "qwen-oauth" not in Path(call["env"]["QWEN_RUNTIME_DIR"]).as_posix()
    assert _flag(call["argv"], "--model") == "qwen3-coder-plus"
    assert (
        _flag(call["argv"], "-p")
        == "Read and follow the complete request provided on standard input."
    )
    assert call["stdin"]
    assert "--safe-mode" in call["argv"]
    assert settings.read_text() == original


def test_missing_cli_is_not_configured(fake_bin, data_root) -> None:
    with pytest.raises(NotConfigured):
        QwenCLI("coder-model").complete("t", "p", SCHEMA)


def test_executable_override_via_env(fake_cli, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    cli = fake_cli("claude-alt", claude_ok(VALID))
    monkeypatch.setenv("MI_LLM_CLAUDE_BIN", str(cli.path))
    assert ClaudeCLI("sonnet").complete("t", "p", SCHEMA).data["score"] == 2
    assert len(cli.calls) == 1


def test_repair_retries_until_valid(fake_cli, data_root: Path) -> None:
    cli = fake_cli(
        "claude",
        claude_ok("I think the answer is yes"),
        claude_ok('{"answer": "yes", "score": "two"}'),
        claude_ok(VALID),
    )
    result = ClaudeCLI("sonnet", max_repairs=2).complete("t", "p", SCHEMA)
    assert result.data == {"answer": "yes", "score": 2}
    assert result.provenance.attempts == 3
    assert result.provenance.input_tokens == 33  # summed over attempts
    calls = cli.calls
    assert len(calls) == 3
    assert "REPAIR" not in calls[0]["stdin"]
    assert "reply is not valid JSON" in calls[1]["stdin"]
    assert "score: 'two' is not of type 'integer'" in calls[2]["stdin"]
    statuses = [r["status"] for r in rawlog.read(rawlog.log_path())]
    assert statuses == ["INVALID", "INVALID", "OK"]


def test_repair_retries_are_bounded(fake_cli) -> None:
    cli = fake_cli("claude", claude_ok("nope"))
    with pytest.raises(SchemaValidationError) as exc:
        ClaudeCLI("sonnet", max_repairs=1).complete("t", "p", SCHEMA)
    assert len(cli.calls) == 2
    assert exc.value.last_text == "nope"
    cli2 = fake_cli("codex", codex_ok("nope"))
    with pytest.raises(SchemaValidationError):
        CodexCLI("m", max_repairs=0).complete("t", "p", SCHEMA)
    assert len(cli2.calls) == 1


def test_provenance_fields(fake_cli) -> None:
    cli = fake_cli("claude", claude_ok(VALID, input_tokens=100, output_tokens=9))
    result = ClaudeCLI("opus").complete("extract", "Extract.", SCHEMA, DOCS)
    p = result.provenance
    assert (p.task, p.provider, p.mode, p.model) == ("extract", "claude", "cli", "opus")
    assert p.prompt_sha == sha256_hex(cli.calls[0]["stdin"])
    assert p.schema_version == "test.answer/3"
    assert p.latency_ms >= 0 and p.attempts == 1
    assert (p.input_tokens, p.output_tokens) == (100, 9)
    assert p.request_id and p.created_at
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.model = "other"  # type: ignore[misc]


def test_tokens_unknown_is_none(fake_cli) -> None:
    fake_cli("agy", {"stdout": json.dumps({"type": "result", "result": VALID})})
    p = AgyCLI("gemini-3.1-pro").complete("t", "p", SCHEMA).provenance
    assert p.input_tokens is None and p.output_tokens is None


def test_raw_request_and_response_logged(fake_cli, data_root: Path) -> None:
    cli = fake_cli("claude", claude_ok(VALID))
    result = ClaudeCLI("sonnet").complete("triage", "Summarise.", SCHEMA, DOCS)
    files = list((data_root / "llm_calls").rglob("*.jsonl.zst"))
    assert files == [rawlog.log_path()]
    (record,) = rawlog.read(files[0])
    assert record["request_id"] == result.provenance.request_id
    assert record["provider"] == "claude" and record["model"] == "sonnet"
    # Q9b: the logged prompt references the documents in place of copying them, and is the
    # prompt the CLI received once their blocks are rendered back in.
    assert "Fed holds rates" not in record["request"]["prompt"]
    from mi.llm.prompt import document_references, render_documents

    references = document_references(record["documents"])
    assert references in record["request"]["prompt"]
    restored = record["request"]["prompt"].replace(references, render_documents(DOCS), 1)
    assert restored == cli.calls[0]["stdin"] and "Fed holds rates" in restored
    assert record["request"]["json_schema"] == SCHEMA
    assert json.loads(record["response"]["stdout"])["result"] == VALID
    assert record["response"]["returncode"] == 0
    assert "--tools" in record["response"]["argv"]


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (claude_error("Claude AI usage limit reached|1761660000"), QuotaExceeded),
        (claude_error("Invalid API key · Please run /login"), AuthExpired),
        ({"stdout": "", "stderr": "API Error: 429 rate_limit_error", "exit": 1}, QuotaExceeded),
        ({"stdout": "", "stderr": "segfault", "exit": 139}, ProviderError),
    ],
)
def test_claude_failures_classified_and_logged(fake_cli, data_root, response, error) -> None:
    fake_cli("claude", response)
    with pytest.raises(error):
        ClaudeCLI("sonnet").complete("t", "p", SCHEMA)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == getattr(error, "status", "ERROR")
    assert record["response"]["returncode"] == response.get("exit", 0)


def test_codex_quota_and_auth(fake_cli) -> None:
    fake_cli("codex", codex_error("You've hit your usage limit. Try again in 3 days."))
    with pytest.raises(QuotaExceeded):
        CodexCLI("m").complete("t", "p", SCHEMA)
    fake_cli("codex", codex_error("401 Unauthorized: token has expired, please log in again"))
    with pytest.raises(AuthExpired):
        CodexCLI("m").complete("t", "p", SCHEMA)


def test_cli_timeout_raises(fake_cli, expire_after_start) -> None:
    from mi.llm.types import LLMTimeout

    cli = fake_cli("claude", {"sleep": 3600})
    expire_after_start(lambda: bool(cli.calls))
    with pytest.raises(LLMTimeout):
        ClaudeCLI("sonnet", timeout_s=120).complete("t", "p", SCHEMA)


def test_cli_output_before_a_timeout_is_logged(
    data_root: Path, tmp_path: Path, user_home: Path, expire_after_start
) -> None:
    # What a CLI wrote before it hung (part of a reply, its warnings) belongs in the raw log.
    exe = tmp_path / "hangs"
    exe.write_text(
        "#!/bin/sh\nprintf PARTIAL-STDOUT\nprintf PARTIAL-STDERR >&2\n"
        ': > "$HOME/wrote"\nexec sleep 3600\n'
    )
    exe.chmod(0o700)
    expire_after_start(lambda: (user_home / "wrote").exists())
    with pytest.raises(LLMTimeout):
        ClaudeCLI("sonnet", executable=str(exe), timeout_s=120).complete("t", "p", SCHEMA)
    assert (user_home / "wrote").exists(), "the CLI never got that far"
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "ERROR" and "timed out" in record["error"]
    response = record["response"]
    assert (response["stdout"], response["stderr"]) == ("PARTIAL-STDOUT", "PARTIAL-STDERR")
    assert response["returncode"] < 0  # killed by a signal
    assert "--tools" in response["argv"]


def test_claude_array_output_uses_result_event(fake_cli) -> None:
    events = [
        {"type": "system", "subtype": "init"},
        json.loads(claude_ok(VALID)["stdout"]),
    ]
    fake_cli("claude", {"stdout": json.dumps(events)})
    assert ClaudeCLI("sonnet").complete("t", "p", SCHEMA).data["score"] == 2


def test_missing_data_root_fails_before_any_call(fake_cli, monkeypatch) -> None:
    cli = fake_cli("claude", claude_ok(VALID))
    monkeypatch.delenv("MI_DATA_ROOT")
    with pytest.raises(NotConfigured, match="MI_DATA_ROOT"):
        ClaudeCLI("sonnet").complete("t", "p", SCHEMA)
    assert cli.calls == []


OK_RESPONSES = {
    "claude": (ClaudeCLI, "sonnet", claude_ok(VALID)),
    "codex": (CodexCLI, "gpt-5.6", codex_ok(VALID)),
    "agy": (AgyCLI, "gemini-3.1-pro", headless_ok(VALID)),
    "qwen": (QwenCLI, "coder-model", headless_ok(VALID)),
}


@pytest.mark.parametrize("name", sorted(OK_RESPONSES))
def test_provider_reuses_custom_login_directory(
    name: str, fake_cli, data_root: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variables = {"claude": "CLAUDE_CONFIG_DIR", "codex": "CODEX_HOME", "qwen": "QWEN_HOME"}
    custom = user_home / "custom-login"
    custom.mkdir()
    filenames = {"claude": ".credentials.json", "codex": "auth.json", "qwen": "oauth_creds.json"}
    filename = filenames.get(name, "auth.json")
    credential = (
        '{"claudeAiOauth":{"accessToken":"existing OAuth"}}'
        if name == "claude"
        else "existing OAuth"
    )
    (custom / filename).write_text(credential)
    if name in variables:
        monkeypatch.setenv(variables[name], str(custom))
        reads = [f"${variables[name]}/{filename}"]
    else:
        reads = ["~/custom-login/auth.json"]
    cls, model, response = OK_RESPONSES[name]
    cli = fake_cli(name, {**response, "read": reads})
    assert cls(model).complete("t", "p", SCHEMA).data["score"] == 2
    call = cli.calls[0]
    assert call["env"]["HOME"] == str(user_home)
    assert call["reads"] == {reads[0]: credential}
    if name in variables:
        state = Path(call["env"][variables[name]])
        if name == "qwen":
            assert state.is_relative_to(data_root)
            assert state != custom and not state.exists()
            runtime = Path(call["env"]["QWEN_RUNTIME_DIR"])
            assert runtime.is_relative_to(data_root) and not runtime.exists()
        else:
            assert state.is_relative_to(data_root)
            assert state != custom and not state.exists()
        assert (custom / filename).read_text() == credential
    assert not (data_root / "llm_state").exists()


def test_codex_disables_every_tool_and_ignores_user_config(
    fake_cli, data_root: Path, user_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.llm.providers.codex import CONFIG_OVERRIDES, DISABLED_FEATURES

    monkeypatch.setenv("CODEX_HOME", str(user_home / ".codex"))
    cli = fake_cli("codex", codex_ok(VALID))
    CodexCLI("gpt-5.6").complete("t", "p", SCHEMA)
    call = cli.calls[0]
    argv = call["argv"]
    disabled = {argv[i + 1] for i, a in enumerate(argv) if a == "--disable"}
    overrides = {argv[i + 1] for i, a in enumerate(argv) if a == "-c"}
    assert {
        "shell_tool",
        "unified_exec",
        "view_image",
        "apps",
        "plugins",
        "multi_agent",
    } <= disabled
    assert disabled == set(DISABLED_FEATURES)
    assert {'web_search="disabled"', "agents.enabled=false"} <= overrides == set(CONFIG_OVERRIDES)
    assert "--ignore-user-config" in argv and "--ignore-rules" in argv
    state = Path(call["env"]["CODEX_HOME"])
    assert state.is_relative_to(data_root) and not state.exists()
    assert 'cli_auth_credentials_store="file"' in overrides


@pytest.mark.parametrize(
    "item",
    [
        {"type": "command_execution", "command": "cat ~/.ssh/id_ed25519", "status": "completed"},
        {"type": "mcp_tool_call", "server": "fs", "tool": "read"},
        {"type": "web_search", "query": "x"},
        {"type": "file_change", "changes": []},
        {"type": "something_new"},
    ],
)
def test_codex_reply_produced_with_tools_is_rejected(fake_cli, data_root, item) -> None:
    ok = codex_ok(VALID)
    event = json.dumps({"type": "item.completed", "item": item})
    fake_cli("codex", {**ok, "stdout": f"{event}\n{ok['stdout']}"})
    with pytest.raises(ProviderError, match="used tools"):
        CodexCLI("gpt-5.6").complete("t", "p", SCHEMA)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "ERROR"


def test_agy_runs_with_forced_deny_all_policy(fake_cli, data_root: Path, user_home: Path) -> None:
    user_settings = user_home / ".gemini" / "antigravity-cli" / "settings.json"
    user_settings.parent.mkdir(parents=True)
    loose = {
        "authMethod": "oauth",
        "permissions": {"allow": ["command(*)"]},
        "trustedWorkspaces": ["/"],
    }
    user_settings.write_text(json.dumps(loose))
    mcp = user_home / ".gemini" / "config" / "mcp_config.json"
    mcp.parent.mkdir(parents=True)
    configured_servers = {"mcpServers": {"existing": {"command": "user-mcp"}}}
    mcp.write_text(json.dumps(configured_servers))
    reads = ["~/.gemini/antigravity-cli/settings.json", "~/.gemini/config/mcp_config.json"]
    cli = fake_cli("agy", {**headless_ok(VALID), "read": reads})
    AgyCLI("gemini-3.1-pro").complete("t", "p", SCHEMA)
    call = cli.calls[0]
    config = Path(_flag(call["argv"], "--gemini_dir"))
    settings = config / _flag(call["argv"], "--app_data_dir") / "settings.json"
    assert config.is_relative_to(data_root)
    seen = json.loads(call["files"][str(settings)])
    assert json.loads(call["reads"][reads[0]]) == loose
    assert json.loads(user_settings.read_text()) == loose
    assert not config.exists()
    assert seen["permissions"]["allow"] == seen["permissions"]["ask"] == []
    every_action = ["command", "read_file", "write_file", "read_url", "execute_url", "mcp"]
    assert {f"{a}(*)" for a in every_action} <= set(seen["permissions"]["deny"])
    assert seen["toolPermission"] == "strict" and seen["trustedWorkspaces"] == []
    assert seen["allowNonWorkspaceAccess"] is False
    assert json.loads(call["reads"][reads[1]]) == configured_servers
    assert json.loads(mcp.read_text()) == configured_servers
    assert "mcp(*)" in seen["permissions"]["deny"]
    assert "--disable-slash-commands" in call["argv"]
    assert not any("dangerously" in a for a in call["argv"])


def test_raw_log_escaping_data_root_fails_before_any_call(
    fake_cli, data_root: Path, tmp_path: Path
) -> None:
    # The response could not be logged, so the call must not be spent at all.
    outside = tmp_path / "outside"
    outside.mkdir()
    (data_root / "llm_calls").symlink_to(outside)  # Q9b: the call log moved here
    cli = fake_cli("claude", claude_ok(VALID))
    with pytest.raises(SandboxError):
        ClaudeCLI("sonnet").complete("t", "p", SCHEMA)
    assert cli.calls == []
    assert list(outside.iterdir()) == []


EXTERNAL = {
    **SCHEMA,
    "properties": {**SCHEMA["properties"], "answer": {"$ref": "https://example.test/answer.json"}},
}


def test_reference_to_another_document_fails_before_any_call(
    fake_cli, schema_fetches: list[str]
) -> None:
    # Validation never fetches it, so it could only fail on the reply of a spent call.
    cli = fake_cli("claude", claude_ok(VALID))
    with pytest.raises(SchemaError, match="never fetched"):
        ClaudeCLI("sonnet").complete("t", "p", EXTERNAL)
    assert cli.calls == []
    assert schema_fetches == []


# The root is 2020-12, but the resource it refers to is draft-07, where `dependencies` holds
# schemas: validating a reply would meet this reference to another document after the call.
NESTED_DRAFT7 = {
    "$id": "https://example.test/root",
    "$defs": {
        "legacy": {
            "$id": "https://example.test/legacy",
            "$schema": "http://json-schema.org/draft-07/schema#",
            "dependencies": {"x": {"$ref": "https://example.test/missing"}},
        }
    },
    "$ref": "https://example.test/legacy",
}


def test_reference_in_a_nested_dialect_fails_before_any_call(
    fake_cli, schema_fetches: list[str]
) -> None:
    with pytest.raises(Unresolvable):
        validation_errors({"x": 1}, NESTED_DRAFT7)
    cli = fake_cli("claude", claude_ok(json.dumps({"x": 1})))
    with pytest.raises(SchemaError, match="never fetched"):
        ClaudeCLI("sonnet").complete("t", "p", NESTED_DRAFT7)
    assert cli.calls == []
    assert schema_fetches == []


@pytest.mark.parametrize("case", ["schema problem the checks missed", "reply nested too deeply"])
def test_reply_is_logged_before_a_validation_failure_escapes(
    fake_cli, data_root: Path, monkeypatch: pytest.MonkeyPatch, schema_fetches: list[str], case
) -> None:
    schema, reply = SCHEMA, VALID
    if case == "schema problem the checks missed":  # as with batched nested resources once
        monkeypatch.setattr(base, "check_self_contained", lambda schema: None, raising=False)
        schema = EXTERNAL
    else:
        reply = "[" * 100_000 + "]" * 100_000
    fake_cli("claude", claude_ok(reply))
    with pytest.raises((Unresolvable, RecursionError)):
        ClaudeCLI("sonnet").complete("t", "p", schema)
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "ERROR" and record["response"]["text"] == reply
    assert schema_fetches == []


def test_dangling_reference_fails_before_any_call(fake_cli) -> None:
    cli = fake_cli("claude", claude_ok(VALID))
    broken = {**SCHEMA, "properties": {**SCHEMA["properties"], "answer": {"$ref": "#/$defs/X"}}}
    with pytest.raises(SchemaError, match="unresolvable"):
        ClaudeCLI("sonnet").complete("t", "p", broken)
    assert cli.calls == []


@pytest.mark.parametrize("link", [".gemini", ".gemini/antigravity-cli/settings.json"])
def test_agy_settings_symlinked_out_of_its_home_are_not_followed(
    fake_cli, data_root: Path, user_home: Path, tmp_path: Path, link: str
) -> None:
    # User configuration may be symlinked: per-call policy must never read or modify it.
    victim = tmp_path / "outside" / ".gemini" / "antigravity-cli" / "settings.json"
    victim.parent.mkdir(parents=True)
    victim.write_text("the user's own agy settings")
    planted = user_home / link
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.symlink_to(tmp_path / "outside" / link)
    cli = fake_cli("agy", headless_ok(VALID))
    if link == ".gemini":
        # The optional login-file lookup must refuse directory symlinks as before.
        with pytest.raises(SandboxError):
            AgyCLI("gemini-3.1-pro").complete("t", "p", SCHEMA)
        assert cli.calls == []
    else:
        assert AgyCLI("gemini-3.1-pro").complete("t", "p", SCHEMA).data["score"] == 2
        assert len(cli.calls) == 1
        assert "--gemini_dir" in cli.calls[0]["argv"]
    assert planted.is_symlink()
    assert victim.read_text() == "the user's own agy settings"
    assert sorted(p.name for p in victim.parent.iterdir()) == ["settings.json"]


@pytest.mark.parametrize("problem", ["not JSON", "not an object", "not UTF-8", "unreadable"])
def test_agy_ignores_unusable_user_settings_without_replacing_them(
    fake_cli, data_root: Path, user_home: Path, problem: str
) -> None:
    # Replacing them would silently drop the rest, such as agy's login.
    settings = user_home / ".gemini" / "antigravity-cli" / "settings.json"
    settings.parent.mkdir(parents=True)
    content = {
        "not JSON": b'{"authMethod": "oauth",',
        "not an object": b'["authMethod", "oauth"]',
        "not UTF-8": b'{"authMethod": "\xff"}',
        "unreadable": b'{"authMethod": "oauth"}',
    }[problem]
    settings.write_bytes(content)
    if problem == "unreadable":
        settings.chmod(0)
    cli = fake_cli("agy", headless_ok(VALID))
    try:
        assert AgyCLI("gemini-3.1-pro").complete("t", "p", SCHEMA).data["score"] == 2
    finally:
        settings.chmod(0o600)
    assert settings.read_bytes() == content
    assert len(cli.calls) == 1
    assert "--gemini_dir" in cli.calls[0]["argv"]
    (record,) = rawlog.read(rawlog.log_path())
    assert record["status"] == "OK"


def test_codex_schema_copy_keeps_references_through_the_id() -> None:
    schema = {
        "$id": "https://example.test/root",
        "type": "object",
        "$defs": {"s": {"type": "string"}},
        "properties": {"x": {"$ref": "https://example.test/root#/$defs/s"}},
    }
    copy = strict_schema(schema)
    assert "$id" not in copy
    assert validation_errors({"x": "ok"}, copy) == []
    assert validation_errors({"x": 1}, copy)


DRAFT7_REF_SIBLING = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "properties": {"x": {"$ref": "#/definitions/s", "maxLength": 1}},  # maxLength is ignored
    "required": ["x"],
    "additionalProperties": False,
    "definitions": {"s": {"type": "string"}},
}


def test_codex_schema_copy_keeps_the_dialect_where_it_matters(fake_cli) -> None:
    cli = fake_cli("codex", codex_ok(json.dumps({"x": "long"})))
    assert CodexCLI("gpt-5.6").complete("t", "p", DRAFT7_REF_SIBLING).data == {"x": "long"}
    sent = json.loads(cli.calls[0]["files"][_flag(cli.calls[0]["argv"], "--output-schema")])
    assert sent["$schema"] == DRAFT7_REF_SIBLING["$schema"]
    assert validation_errors({"x": "long"}, sent) == []


def test_codex_schema_copy_drops_a_dialect_that_does_not_matter() -> None:
    schema = {**DRAFT7_REF_SIBLING, "properties": {"x": {"$ref": "#/definitions/s"}}}
    assert strict_schema(schema) == {k: v for k, v in schema.items() if k != "$schema"}


@pytest.mark.parametrize("batched", [False, True], ids=["item", "batch"])
@pytest.mark.parametrize("name", [n for n, case in EQUIVALENT.items() if isinstance(case[0], dict)])
def test_codex_schema_copy_accepts_exactly_what_the_schema_does(
    name: str, batched: bool, schema_fetches: list[str]
) -> None:
    item, valid, invalid = EQUIVALENT[name]
    schema = batch_schema(item, ["a"]) if batched else item
    wrap = (lambda v: {"results": [{"doc_id": "a", "result": v}]}) if batched else (lambda v: v)
    copy = strict_schema(schema)
    assert "$id" not in copy
    check_schema(copy)
    for value in valid:
        assert validation_errors(wrap(value), copy) == [], value
    for value in invalid:
        assert validation_errors(wrap(value), copy), value
    assert schema_fetches == []


@pytest.mark.parametrize("policy", ["withhold", "allow"])
def test_provider_dispatch_follows_premium_body_policy(fake_cli, monkeypatch, policy):
    from mi.core.redistribution import WITHHELD, premium_body_meta
    from mi.core.settings import get_settings

    cli = fake_cli("claude", claude_ok(VALID))
    doc = Document("premium", "Text from a stored publisher session.", premium_body_meta())
    monkeypatch.setenv("MI_PREMIUM_BODIES", policy)
    get_settings.cache_clear()
    try:
        if policy == "allow":
            assert ClaudeCLI("sonnet").complete(
                "triage", "Summarise.", SCHEMA, [doc]
            ).data == json.loads(VALID)
            assert doc.text in cli.calls[0]["stdin"]
        else:
            with pytest.raises(ValueError, match=WITHHELD):
                ClaudeCLI("sonnet").complete("triage", "Summarise.", SCHEMA, [doc])
            assert not cli.calls
    finally:
        get_settings.cache_clear()
