"""Generic OpenAI-compatible chat-completions API, and DeepSeek on top of it (Q9b).

``openai_compat`` is deliberately generic: a seat names ``base_url`` (there is no default
endpoint), ``key_file`` (a file under ``<MI_DATA_ROOT>/secrets/``) and the budget ``account`` it
bills to, so a local model server (opencode, llama.cpp, LM Studio, ...) can later be added as just
another seat with its own price entry. Like every API seat it runs behind the USD money guard: an
account without a budget or a model without a price is refused. It never stands in for a
first-party provider: its account, key file and endpoint must not be a first-party provider's
(``mi.llm.billing``), whose billing stop and monthly budget cover all of that provider.

Usage parsing covers OpenAI-style ``prompt_tokens_details.cached_tokens`` and DeepSeek's
``prompt_cache_hit_tokens``; DeepSeek's ``reasoning_content`` is kept verbatim. Chat
completions has no effort parameter: the seat's effort is recorded but not sent.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mi.llm.providers.api_base import APIProvider, ParsedReply


class OpenAICompatAPI(APIProvider):
    name = "openai_compat"
    account = "openai_compat"
    first_party = False  # generic: each route bills to the account it names
    default_key_file = "openai-compat-api-key"
    default_base_url = ""  # generic: a route names its endpoint

    def sync_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def headers(self, api_key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {api_key}", "content-type": "application/json"}

    def reasoning_settings(self) -> dict[str, Any]:
        return {"effort_sent": False, "seat_effort": self.effort}

    def build_body(self, prompt_text: str, json_schema: Mapping[str, Any]) -> dict[str, Any]:
        prefix, rest = self.split_prompt(prompt_text)
        messages: list[dict[str, Any]] = []
        if prefix:
            messages.append({"role": "system", "content": prefix})
        messages.append({"role": "user", "content": rest or prompt_text})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_output_tokens,
        }
        if self.structured_output:  # JSON mode: the portable subset of compatible servers
            body["response_format"] = {"type": "json_object"}
        return body

    def parse_reply(self, payload: Mapping[str, Any]) -> ParsedReply:
        choice = payload["choices"][0]
        message = choice["message"]
        reasoning: tuple[Mapping[str, Any], ...] = ()
        if message.get("reasoning_content"):
            reasoning = ({"type": "reasoning_content", "text": message["reasoning_content"]},)
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise TypeError("message content must be a string")
        return ParsedReply(
            text=content or "",
            resolved_model=payload.get("model"),
            provider_request_id=payload.get("id"),
            reasoning=reasoning,
            stop_reason=choice.get("finish_reason"),
        )


class DeepSeekAPI(OpenAICompatAPI):
    name = "deepseek"
    first_party = True
    account = "deepseek"
    default_key_file = "deepseek-api-key"
    default_base_url = "https://api.deepseek.com"
