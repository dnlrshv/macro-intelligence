"""Provider adapters, keyed by the `provider` name used in routing YAML.

CLI seats: claude, codex, agy (Gemini and agy-hosted models), qwen, baba.
Paid API seats (Q9b, behind the USD money guard): anthropic, openai, deepseek, and the generic
openai_compat (base_url + key file) for future OpenAI-compatible servers.
"""

from __future__ import annotations

from mi.llm.providers.agy import AgyCLI
from mi.llm.providers.anthropic_api import AnthropicAPI
from mi.llm.providers.api_base import APIProvider
from mi.llm.providers.baba import BabaCLI
from mi.llm.providers.base import CLIProvider, Provider
from mi.llm.providers.claude import ClaudeCLI
from mi.llm.providers.codex import CodexCLI
from mi.llm.providers.openai_api import OpenAIAPI
from mi.llm.providers.openai_compat import DeepSeekAPI, OpenAICompatAPI
from mi.llm.providers.qwen import QwenCLI

REGISTRY: dict[str, type[Provider]] = {
    cls.name: cls
    for cls in (
        ClaudeCLI,
        CodexCLI,
        AgyCLI,
        QwenCLI,
        BabaCLI,
        OpenAICompatAPI,
        AnthropicAPI,
        OpenAIAPI,
        DeepSeekAPI,
    )
}

__all__ = [
    "REGISTRY",
    "APIProvider",
    "AgyCLI",
    "AnthropicAPI",
    "BabaCLI",
    "CLIProvider",
    "ClaudeCLI",
    "CodexCLI",
    "DeepSeekAPI",
    "OpenAIAPI",
    "OpenAICompatAPI",
    "Provider",
    "QwenCLI",
]
