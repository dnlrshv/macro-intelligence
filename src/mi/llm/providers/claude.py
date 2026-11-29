"""Claude Code CLI: `claude -p --model M --output-format json` with every tool and MCP disabled."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any
from unicodedata import normalize

from mi.llm import sandbox
from mi.llm.providers import login
from mi.llm.providers.base import CLIProvider, envelope_error, final_event, json_or_none
from mi.llm.types import AuthExpired, RawResponse
from mi.llm.usage import CLIUsage

# Belt and braces next to `--tools ""`: deny the built-in tools by name as well.
DISALLOWED_TOOLS = (
    "Bash,BashOutput,KillShell,Edit,MultiEdit,Write,Read,NotebookEdit,NotebookRead,Glob,Grep,"
    "LS,WebFetch,WebSearch,Task,TodoWrite,ExitPlanMode,SlashCommand,Skill"
)
EMPTY_MCP_CONFIG = json.dumps({"mcpServers": {}})


class ClaudeCLI(CLIProvider):
    name = "claude"
    executable = "claude"
    env_keep = ("CLAUDE_CODE_OAUTH_TOKEN",)

    def runtime_env(self, ws: sandbox.Workspace) -> dict[str, str]:
        source = login.source_dir("CLAUDE_CONFIG_DIR", ".claude")
        state = sandbox.private_dir(ws.root, "runtime", "claude")
        env = {**super().runtime_env(ws), "CLAUDE_CONFIG_DIR": str(state)}
        if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
            configured = os.environ.get("CLAUDE_CONFIG_DIR")
            suffix = (
                "-" + sha256(normalize("NFC", configured).encode()).hexdigest()[:8]
                if configured
                else ""
            )
            # Match Claude's keychain-first precedence; an old file fallback may be stale.
            auth = login.keychain_read(
                f"Claude Code-credentials{suffix}", os.environ.get("USER", ""), ws
            )
            if auth is None:
                auth = sandbox.read_private(source, ".credentials.json")
            if auth is not None:
                sandbox.write_private(state, ".credentials.json", auth)
                record = json_or_none(auth)
                oauth = record.get("claudeAiOauth") if isinstance(record, dict) else None
                token = oauth.get("accessToken") if isinstance(oauth, dict) else None
                if not isinstance(token, str) or not token:
                    raise AuthExpired("claude: stored OAuth login has no access token")
                # Claude otherwise persists refreshes to the macOS keychain even with a
                # relocated config dir. Env-token auth uses the session login read-only.
                env["CLAUDE_CODE_OAUTH_TOKEN"] = token
        return env

    @classmethod
    def state_env(cls, home: Path) -> dict[str, str]:
        return {
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1",
        }

    def build_argv(
        self, ws: sandbox.Workspace, prompt_text: str, json_schema: Mapping[str, Any]
    ) -> tuple[list[str], str | None]:
        argv = [
            self.exe,
            "-p",
            "--model",
            self.model,
            "--output-format",
            "json",
            "--tools",
            "",
            "--disallowedTools",
            DISALLOWED_TOOLS,
            "--strict-mcp-config",
            "--mcp-config",
            EMPTY_MCP_CONFIG,
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        return argv, prompt_text

    def parse(self, proc: sandbox.ProcResult, ws: sandbox.Workspace) -> RawResponse:
        envelope = final_event(proc.stdout)
        if envelope is None:
            if proc.returncode != 0:
                raise self.fail(proc, f"{proc.stderr}\n{proc.stdout}")
            raise envelope_error(proc, self.name, "stdout is not a JSON object")
        result = envelope.get("result")
        if (
            envelope.get("is_error")
            or proc.returncode != 0
            or envelope.get("subtype")
            not in (
                None,
                "success",
            )
        ):
            raise self.fail(proc, f"{result or ''}\n{proc.stderr}\n{envelope.get('subtype', '')}")
        if not isinstance(result, str):
            raise envelope_error(proc, self.name, "JSON envelope has no string 'result'")
        usage = envelope.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        input_tokens = None
        if isinstance(usage.get("input_tokens"), int):
            input_tokens = sum(
                int(usage.get(k) or 0)
                for k in (
                    "input_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                )
            )
        output_tokens = usage.get("output_tokens")
        # The model that served the call; with several (e.g. a helper model) it is not guessed.
        models = envelope.get("modelUsage")
        served = next(iter(models)) if isinstance(models, dict) and len(models) == 1 else None
        session = envelope.get("session_id")
        return RawResponse(
            text=result,
            input_tokens=input_tokens,
            output_tokens=output_tokens if isinstance(output_tokens, int) else None,
            raw={"cost_usd": envelope.get("total_cost_usd")},
            # Messages API counters: input_tokens excludes the prompt-cache reads and writes.
            # Claude Code prints no thinking-token count and no thinking in its JSON result.
            usage=CLIUsage.of(
                input=usage.get("input_tokens"),
                cache_read=usage.get("cache_read_input_tokens"),
                cache_write=usage.get("cache_creation_input_tokens"),
                output=usage.get("output_tokens"),
            ),
            resolved_model=served if isinstance(served, str) and served else None,
            # Claude Code's id of this invocation; the API request ids are not printed.
            provider_request_id=session if isinstance(session, str) and session else None,
        )
