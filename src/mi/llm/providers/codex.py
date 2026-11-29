"""Codex CLI: `codex exec -m M --sandbox read-only --output-schema FILE`, prompt on stdin.

Every model-callable tool we can switch off is disabled. Replies whose event streams show
any tool call are rejected. The user's existing login is read into per-call state beneath MI_DATA_ROOT.
"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.validators import validator_for

from mi.llm import sandbox
from mi.llm.batching import drop_root_id
from mi.llm.providers import login
from mi.llm.providers.base import CLIProvider, envelope_error, json_or_none, write_schema
from mi.llm.types import ProviderError, RawResponse
from mi.llm.usage import CLIUsage
from mi.llm.validate import dialect_matters

# Root annotations OpenAI strict structured outputs may reject (as $id and $schema, which
# strict_schema drops only where that keeps the meaning).
_ROOT_ANNOTATIONS = ("x-schema-version", "version", "$comment")


# Feature flags that add model-callable tools (or detached helpers), from `codex features list`.
# Unknown names only warn, so flags removed by a later codex release do not break the call.
DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "view_image",
    "request_permissions_tool",
    "deferred_executor",
    "image_generation",
    "standalone_web_search",
    "web_search_request",
    "web_search_cached",
    "multi_agent",
    "multi_agent_v2",
    "apps",
    "plugins",
    "remote_plugin",
    "tool_suggest",
    "goals",
    "sleep_tool",
    "memories",
    "send_message_to_user_async",
    "agent_message_board",
    "code_mode",
    "hooks",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "in_app_browser",
    "skill_search",
    "skill_mcp_dependency_install",
    "shell_snapshot",
    "workspace_dependencies",
    "worktrees",
    "daemon_auto_start",
)
# Config switches for tools that are not feature flags, plus no AGENTS.md or history.
CONFIG_OVERRIDES = (
    'web_search="disabled"',
    "tools.experimental_request_user_input.enabled=false",
    "tools.update_plan.enabled=false",
    "agents.enabled=false",
    'approval_policy="never"',
    "project_doc_max_bytes=0",
    'history.persistence="none"',
    'cli_auth_credentials_store="file"',
)
# `codex exec --json` item types that are not a tool call.
NON_TOOL_ITEMS = frozenset({"agent_message", "reasoning", "error"})


def strict_schema(json_schema: Mapping[str, Any]) -> dict[str, Any]:
    """The copy of `json_schema` codex constrains its reply with: no root annotations, `$id` or
    `$schema`, accepting exactly the same replies. The reply is validated against the full
    schema afterwards, so a copy that meant something else would only cost rejected replies
    and repairs.

    References through the `$id` become pointers. The `$schema` stays where dropping it (so
    that 2020-12 applies) could change what is valid, the `$id` where references cannot be
    rewritten without it.
    """
    try:
        schema, dialect = drop_root_id(json_schema)
    except ValueError:  # e.g. draft-03: left as it is
        schema = {k: v for k, v in json_schema.items() if k != "$schema"}
        dialect = json_schema.get("$schema")
    annotations = set(_ROOT_ANNOTATIONS)
    if validator_for(json_schema, default=Draft202012Validator).ID_OF({"$id": ""}) is None:
        annotations.add("$id")  # draft-03/04 identify with `id`: `$id` means nothing there
    if dialect is not None and dialect_matters({"$schema": dialect, **schema}):
        schema = {"$schema": dialect, **schema}
    return {k: v for k, v in schema.items() if k not in annotations}


class CodexCLI(CLIProvider):
    name = "codex"
    executable = "codex"

    def runtime_env(self, ws: sandbox.Workspace) -> dict[str, str]:
        source = login.source_dir("CODEX_HOME", ".codex")
        state = sandbox.private_dir(ws.root, "runtime", "codex")
        auth = sandbox.read_private(source, "auth.json")
        if auth is None:
            account = "cli|" + sha256(str(source.resolve()).encode()).hexdigest()[:16]
            auth = login.keychain_read("Codex Auth", account, ws)
        if auth is not None:
            sandbox.write_private(state, "auth.json", auth)
        return {**super().runtime_env(ws), "CODEX_HOME": str(state)}

    def build_argv(
        self, ws: sandbox.Workspace, prompt_text: str, json_schema: Mapping[str, Any]
    ) -> tuple[list[str], str | None]:
        argv = [
            self.exe,
            "exec",
            "-m",
            self.model,
            "--sandbox",
            "read-only",
            "--output-schema",
            str(write_schema(ws, strict_schema(json_schema))),
            "--output-last-message",
            str(ws.io / "last-message.txt"),
            "--skip-git-repo-check",
            "--ephemeral",
            # No user config: no MCP servers, profiles or extra tools from config.toml or rules.
            "--ignore-user-config",
            "--ignore-rules",
            *(arg for feature in DISABLED_FEATURES for arg in ("--disable", feature)),
            *(arg for override in CONFIG_OVERRIDES for arg in ("-c", override)),
            "--json",
            "-C",
            str(ws.cwd),
            "-",
        ]
        if effort := self.options.get("effort"):
            if effort not in {"low", "medium", "high", "max"}:
                raise ValueError(f"invalid Codex effort {effort!r}")
            argv[-1:-1] = ["-c", f'model_reasoning_effort="{effort}"']
        return argv, prompt_text

    def parse(self, proc: sandbox.ProcResult, ws: sandbox.Workspace) -> RawResponse:
        events = [e for e in map(json_or_none, proc.stdout.splitlines()) if isinstance(e, dict)]
        errors = [_event_error(e) for e in events]
        error_text = "\n".join(e for e in errors if e)
        if proc.returncode != 0:
            raise self.fail(proc, f"{error_text}\n{proc.stderr}")
        tools = sorted(
            {
                str(item.get("type"))
                for e in events
                if isinstance(item := e.get("item"), dict)
                and item.get("type") not in NON_TOOL_ITEMS
            }
        )
        if tools:  # fail closed: a reply produced with tools may carry what they read
            raise ProviderError(f"{self.name}: model used tools {tools} despite no-tools policy")
        # Written by codex: a symlink or FIFO in its place is refused, not followed.
        text = sandbox.read_private(ws.root, f"{ws.io.name}/last-message.txt")
        if text is None:
            text = next(
                (
                    item.get("text")
                    for e in reversed(events)
                    if isinstance(item := e.get("item"), dict)
                    and item.get("type") == "agent_message"
                ),
                None,
            )
        if not text:
            # Transient "error" events can precede a success; they only matter without a reply.
            if error_text:
                raise self.fail(proc, error_text)
            raise envelope_error(proc, self.name, "no final message")
        usage: dict[str, Any] = {}
        thread: str | None = None
        reasoning: list[dict[str, Any]] = []
        for e in events:
            if e.get("type") == "turn.completed" and isinstance(e.get("usage"), dict):
                usage = e["usage"]
            elif e.get("type") == "thread.started" and isinstance(e.get("thread_id"), str):
                thread = e["thread_id"] or None
            elif (
                e.get("type") == "item.completed"
                and isinstance(item := e.get("item"), dict)
                and item.get("type") == "reasoning"
            ):
                reasoning.append(item)  # the reasoning summary codex prints, kept verbatim
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        return RawResponse(
            text=text,
            input_tokens=input_tokens if isinstance(input_tokens, int) else None,
            output_tokens=output_tokens if isinstance(output_tokens, int) else None,
            usage=_usage(usage),
            # The reasoning setting sent (the -c override in build_argv); none without effort.
            reasoning_settings=(
                {"model_reasoning_effort": effort} if (effort := self.options.get("effort")) else {}
            ),
            provider_request_id=thread,  # codex's id of this invocation
            reasoning=tuple(reasoning),
        )


def _usage(usage: Mapping[str, Any]) -> CLIUsage | None:
    """Codex's turn usage: ``input_tokens`` includes ``cached_input_tokens``, and
    ``reasoning_output_tokens`` (where printed) is part of ``output_tokens``. Codex prints no
    cache writes, and does not print the model that served the call."""
    total = usage.get("input_tokens")
    cached = usage.get("cached_input_tokens")
    split = isinstance(total, int) and isinstance(cached, int) and 0 <= cached <= total
    return CLIUsage.of(
        input=total - cached if split else total,
        cache_read=cached if split else None,
        output=usage.get("output_tokens"),
        reasoning=usage.get("reasoning_output_tokens"),
    )


def _event_error(event: dict[str, Any]) -> str | None:
    if event.get("type") == "error":
        return str(event.get("message", "error"))
    if event.get("type") == "turn.failed":
        err = event.get("error")
        return str(err.get("message") if isinstance(err, dict) else err)
    return None
