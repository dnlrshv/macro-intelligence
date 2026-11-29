"""Antigravity print mode with a temporary no-tools configuration and normal user login.

The native --gemini_dir and --app_data_dir flags relocate configuration/state, not HOME or
keychain access. Never normalize, merge, lock, or overwrite the user's settings.json.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mi.llm import sandbox
from mi.llm.providers.base import CLIProvider, envelope_error, final_event, write_schema
from mi.llm.types import RawResponse
from mi.llm.usage import CLIUsage

SETTINGS = "antigravity-cli/settings.json"
LOGIN = "antigravity-cli/antigravity-oauth-token"
# Written only inside this call's temporary Gemini directory.
# Deny beats ask and allow, and covers every permission action agy has.
FORCED_SETTINGS: dict[str, Any] = {
    "permissions": {
        "allow": [],
        "ask": [],
        "deny": [
            "command(*)",
            "read_file(*)",
            "write_file(*)",
            "read_url(*)",
            "execute_url(*)",
            "mcp(*)",
            "unsandboxed(*)",
        ],
    },
    "toolPermission": "strict",
    "allowNonWorkspaceAccess": False,
    "disableSlashCommands": True,
    "trustedWorkspaces": [],
}


class AgyCLI(CLIProvider):
    name = "agy"
    executable = "agy"

    @classmethod
    def state_env(cls, home: Path) -> dict[str, str]:
        return {"AGY_CLI_DISABLE_AUTO_UPDATE": "1"}

    def __init__(self, model: str, mode: str | None = None, **kwargs: Any) -> None:
        if not (
            model.startswith("gemini-")
            or re.fullmatch(r"claude-(?:opus|sonnet)-5-5(?:-[a-z0-9-]+)?", model)
        ):
            raise ValueError(
                f"agy model must be gemini-* or claude-(opus|sonnet)-5-5-*, got {model!r}"
            )
        effort = kwargs.get("effort")  # kept in the options: the call log records it
        if effort is not None:
            if effort not in {"low", "medium", "high", "max"}:
                raise ValueError(f"invalid agy effort {effort!r}")
            model = _EFFORT_SUFFIX.sub("", model) + f"-{effort}"
        super().__init__(model, mode, **kwargs)

    def version_argv(self, ws: sandbox.Workspace) -> list[str]:
        # agy uses native config flags rather than XDG for its Gemini directory.
        config = sandbox.private_dir(ws.io, "gemini")
        sandbox.write_private(config, SETTINGS, json.dumps(FORCED_SETTINGS))
        return [
            self.exe,
            "--gemini_dir",
            str(config),
            "--app_data_dir",
            "antigravity-cli",
            "--version",
        ]

    def build_argv(
        self, ws: sandbox.Workspace, prompt_text: str, json_schema: Mapping[str, Any]
    ) -> tuple[list[str], str | None]:
        config = ws.io / "gemini"
        sandbox.write_private(config, SETTINGS, json.dumps(FORCED_SETTINGS))
        # macOS uses the same user's login keychain. Also reuse the existing file fallback
        # where present; refreshes stay temporary and never change the source login file.
        login = sandbox.read_private(Path.home(), f".gemini/{LOGIN}")
        if login is not None:
            sandbox.write_private(config, LOGIN, login)
        argv = [
            self.exe,
            "--gemini_dir",
            str(config),
            "--app_data_dir",
            "antigravity-cli",
            "--input-format",
            "stream-json",
            "--model",
            self.model,
            "--output-format",
            "stream-json",
            "--json-schema",
            str(write_schema(ws, json_schema)),
            "--disable-slash-commands",
            "--mode",
            "plan",
        ]
        # Text print mode ignores stdin, while putting documents in -p exceeds ARG_MAX.
        # agy 1.4.12 stream input enters print mode without -p and consumes one user event.
        message = {"event": "user", "message": {"role": "user", "content": prompt_text}}
        return argv, json.dumps(message, ensure_ascii=False) + "\n"

    def parse(self, proc: sandbox.ProcResult, ws: sandbox.Workspace) -> RawResponse:
        response = parse_headless_json(self, proc)
        # agy has no effort flag: the effort is sent as the model variant (``--model M-high``).
        variant = _EFFORT_SUFFIX.search(self.model)
        if variant is None:
            return response
        return dataclasses.replace(
            response, reasoning_settings={"model_effort_variant": variant.group(1)}
        )


_EFFORT_SUFFIX = re.compile(r"-(low|medium|high|max)$")


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def parse_headless_json(provider: CLIProvider, proc: sandbox.ProcResult) -> RawResponse:
    """Parse the claude-style JSON result envelope that agy and qwen print in headless mode."""
    event = final_event(proc.stdout)
    if event is None:
        if proc.returncode != 0:
            raise provider.fail(proc, f"{proc.stderr}\n{proc.stdout}")
        raise envelope_error(proc, provider.name, "stdout is not a JSON result")
    if event.get("event") == "result" and isinstance(event.get("result"), dict):
        event = event["result"]  # agy stream-json wraps its native result envelope
    error = event.get("error")
    subtype = str(event.get("subtype") or "")
    if (
        proc.returncode != 0
        or event.get("is_error")
        or error
        or event.get("status") == "ERROR"
        or subtype.startswith("error")
    ):
        detail = error.get("message") if isinstance(error, dict) else error
        raise provider.fail(proc, f"{detail or ''}\n{event.get('result') or ''}\n{proc.stderr}")
    text: Any = None
    for key in ("structured_output", "result", "response"):
        if event.get(key) not in (None, ""):
            text = event[key]
            break
    if text is None:
        raise envelope_error(proc, provider.name, "JSON result has no output")
    if not isinstance(text, str):
        text = json.dumps(text)
    usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
    input_tokens = _int(usage.get("input_tokens", usage.get("prompt_tokens")))
    output_tokens = _int(usage.get("output_tokens", usage.get("completion_tokens")))
    session = event.get("session_id")
    return RawResponse(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        # Only the two totals: no cache split, reasoning count or served model is parsed.
        usage=CLIUsage.of(input=input_tokens, output=output_tokens),
        provider_request_id=session if isinstance(session, str) and session else None,
    )
