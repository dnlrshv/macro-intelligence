"""Qwen Code CLI: `qwen -p PROMPT --model M --output-format json --json-schema @FILE`.

`--max-tool-calls 0` aborts the run on the first tool call (the schema's synthetic
`structured_output` tool is exempt), and no MCP server is allowed. The user's existing login is copied into per-call state beneath MI_DATA_ROOT.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mi.llm import sandbox
from mi.llm.providers import login
from mi.llm.providers.agy import parse_headless_json
from mi.llm.providers.base import CLIProvider, write_schema
from mi.llm.types import RawResponse

PROMPT_HINT = "Read and follow the complete request provided on standard input."


class QwenCLI(CLIProvider):
    name = "qwen"
    executable = "qwen"

    def runtime_env(self, ws: sandbox.Workspace) -> dict[str, str]:
        source = login.source_dir("QWEN_HOME", ".qwen")
        state = sandbox.private_dir(ws.root, "runtime", "qwen")
        # QWEN_RUNTIME_DIR alone does not relocate usage records or OAuth refresh writes.
        # Never import shared settings, hooks or .env files. The interim subscription route
        # uses BabaCLI, independently of this standalone CLI's discontinued free OAuth tier.
        login.copy_login(source, state, "oauth_creds.json")
        return {
            **super().runtime_env(ws),
            "QWEN_HOME": str(state),
            "QWEN_RUNTIME_DIR": str(state),
        }

    @classmethod
    def state_env(cls, home: Path) -> dict[str, str]:
        return {"QWEN_USAGE_STATISTICS_ENABLED": "false"}

    def build_argv(
        self, ws: sandbox.Workspace, prompt_text: str, json_schema: Mapping[str, Any]
    ) -> tuple[list[str], str | None]:
        argv = [
            self.exe,
            "-p",
            PROMPT_HINT,
            "--model",
            self.model,
            "--output-format",
            "json",
            "--json-schema",
            f"@{write_schema(ws, json_schema)}",
            "--max-tool-calls",
            "0",
            "--allowed-mcp-server-names",
            "__none__",
            "--approval-mode",
            "default",
            "--chat-recording",
            "false",
            "--safe-mode",
            "--input-format",
            "text",
        ]
        return argv, prompt_text

    def parse(self, proc: sandbox.ProcResult, ws: sandbox.Workspace) -> RawResponse:
        return parse_headless_json(self, proc)
