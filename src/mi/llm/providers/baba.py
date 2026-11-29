"""Alibaba Token Plan subscription seat via Codex CLI, matching seat.sh's baba backend.

Use the inherited no-tools/structured-output contract, with a private CODEX_HOME and
only the explicitly supplied BABA_API_KEY. Never source the trading-bot .env, invoke its
adapter (which writes a shared usage ledger), or copy OpenAI account credentials.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from mi.llm import sandbox
from mi.llm.providers.base import CLIProvider
from mi.llm.providers.codex import CodexCLI
from mi.llm.types import NotConfigured


class BabaCLI(CodexCLI):
    name = "baba"
    executable = "codex"
    env_keep = ("BABA_API_KEY",)

    def check_configured(self) -> None:
        super().check_configured()
        if not os.environ.get("BABA_API_KEY"):
            raise NotConfigured("baba: supply BABA_API_KEY for the existing Alibaba Token Plan")

    def runtime_env(self, ws: sandbox.Workspace) -> dict[str, str]:
        return {
            **CLIProvider.runtime_env(self, ws),
            "CODEX_HOME": str(sandbox.private_dir(ws.root, "runtime", "baba")),
        }

    def build_argv(
        self, ws: sandbox.Workspace, prompt_text: str, json_schema: Mapping[str, Any]
    ) -> tuple[list[str], str | None]:
        argv, stdin = super().build_argv(ws, prompt_text, json_schema)
        overrides = (
            'model_provider="baba"',
            'model_providers.baba.name="Baba Token Plan"',
            'model_providers.baba.base_url="https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"',
            'model_providers.baba.env_key="BABA_API_KEY"',
            'model_providers.baba.wire_api="responses"',
            "model_providers.baba.requires_openai_auth=false",
        )
        argv[-1:-1] = [arg for override in overrides for arg in ("-c", override)]
        return argv, stdin
