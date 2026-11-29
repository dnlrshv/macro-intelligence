"""Anthropic Messages API seat (Q9b): claude-haiku-5-5 / claude-sonnet-5-5 / claude-opus-5-5.

Raw HTTP over httpx (like every MI provider) so tests run against ``httpx.MockTransport``.

- Prompt caching: the static prefix goes in a ``system`` block with a ``cache_control``
  breakpoint; documents follow in the user message.
- Structured output: ``output_config.format`` with the generalized JSON schema (keywords the
  API rejects are stripped; MI still validates the exact schema client-side). Set the seat
  option ``structured_output: false`` to rely on the prompt contract only.
- Effort: the seat's effort maps to ``output_config.effort`` with adaptive thinking. Current
  Claude models reject fixed thinking budgets (``budget_tokens``); effort is the thinking-depth
  control. ``thinking.display: "summarized"`` asks for readable thinking summaries — the raw
  chain of thought is never returned by the API.
- Thinking blocks (including ``redacted_thinking``) are kept verbatim for the call log.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mi.llm.providers.api_base import APIProvider, ParsedReply, structured_output_schema

ANTHROPIC_VERSION = "2023-06-01"
EFFORTS = {"low": "low", "medium": "medium", "high": "high", "max": "max"}


class AnthropicAPI(APIProvider):
    name = "anthropic"
    account = "anthropic"
    default_key_file = "anthropic-api-key"
    default_base_url = "https://api.anthropic.com/v1"
    usage_kind = "anthropic"

    def sync_url(self) -> str:
        return f"{self.base_url}/messages"

    def headers(self, api_key: str) -> dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

    def reasoning_settings(self) -> dict[str, Any]:
        settings: dict[str, Any] = {"thinking": {"type": "adaptive", "display": "summarized"}}
        if self.effort:
            settings["output_config.effort"] = EFFORTS.get(self.effort, self.effort)
        return settings

    def build_body(self, prompt_text: str, json_schema: Mapping[str, Any]) -> dict[str, Any]:
        prefix, rest = self.split_prompt(prompt_text)
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            # Pin the global (standard-price) geography: a workspace defaulting to US-only
            # inference bills 1.1x, above the rates MI reserves and settles at.
            "inference_geo": "global",
        }
        if prefix:
            body["system"] = [
                {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}
            ]
        body["messages"] = [{"role": "user", "content": rest or prompt_text}]
        body["thinking"] = {"type": "adaptive", "display": "summarized"}
        output_config: dict[str, Any] = {}
        if self.effort:
            output_config["effort"] = EFFORTS.get(self.effort, self.effort)
        if self.structured_output:
            output_config["format"] = {
                "type": "json_schema",
                "schema": structured_output_schema(json_schema),
            }
        if output_config:
            body["output_config"] = output_config
        return body

    def parse_reply(self, payload: Mapping[str, Any]) -> ParsedReply:
        content = payload["content"]
        if not isinstance(content, list):
            raise TypeError("content must be a list")
        texts = [b.get("text", "") for b in content if b.get("type") == "text"]
        reasoning = tuple(
            dict(b) for b in content if b.get("type") in ("thinking", "redacted_thinking")
        )
        return ParsedReply(
            text="".join(texts),
            resolved_model=payload.get("model"),
            provider_request_id=payload.get("id"),
            reasoning=reasoning,
            stop_reason=payload.get("stop_reason"),
            extra={"stop_details": payload.get("stop_details")}
            if payload.get("stop_details")
            else {},
        )
