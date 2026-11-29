"""OpenAI Responses API seat (Q9b): gpt-6.2-sol / gpt-6.1-terra / gpt-6-luna.

- Prompt caching: implicit caching only caches a whole request, so a shared prefix followed by
  different documents would never hit. MI sends the static prefix as the first (developer)
  input item with an explicit ``prompt_cache_breakpoint`` (``prompt_cache_options.mode:
  explicit``) plus a stable ``prompt_cache_key`` per (prompt prefix, schema version). Cache
  writes (``input_tokens_details.cache_write_tokens``) are priced at 1.25x input.
- Effort: the seat's effort maps to ``reasoning.effort`` (``max`` -> ``xhigh``).
- Reasoning: ``reasoning.summary = "auto"`` requests reasoning summaries, and
  ``include: ["reasoning.encrypted_content"]`` (with ``store: false``) returns the encrypted
  reasoning items; both are kept verbatim. OpenAI never returns raw chain of thought.
- Structured output: ``text.format`` json_schema with ``strict: false`` (MI's schemas have
  optional fields, which strict mode forbids); MI validates the exact schema client-side.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from mi.llm.providers.api_base import APIProvider, ParsedReply, structured_output_schema

EFFORTS = {"low": "low", "medium": "medium", "high": "high", "max": "xhigh"}


class OpenAIAPI(APIProvider):
    name = "openai"
    account = "openai"
    default_key_file = "openai-api-key"
    default_base_url = "https://api.openai.com/v1"
    usage_kind = "responses"

    def sync_url(self) -> str:
        return f"{self.base_url}/responses"

    def headers(self, api_key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {api_key}", "content-type": "application/json"}

    def reasoning_settings(self) -> dict[str, Any]:
        reasoning: dict[str, Any] = {"summary": "auto"}
        if self.effort:
            reasoning["effort"] = EFFORTS.get(self.effort, self.effort)
        return {"reasoning": reasoning, "include": ["reasoning.encrypted_content"]}

    def build_body(self, prompt_text: str, json_schema: Mapping[str, Any]) -> dict[str, Any]:
        prefix, rest = self.split_prompt(prompt_text)
        items: list[dict[str, Any]] = []
        explicit = bool(prefix) and supports_explicit_cache(self.model)
        if prefix and not explicit:
            items.append({"role": "developer", "content": prefix})
        if explicit:
            # An explicit breakpoint after the static prefix: implicit caching only caches a whole
            # request, so groups with different documents would never share the prefix.
            items.append(
                {
                    "role": "developer",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prefix,
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        }
                    ],
                }
            )
        items.append({"role": "user", "content": rest or prompt_text})
        body: dict[str, Any] = {
            "model": self.model,
            "input": items,
            "max_output_tokens": self.max_output_tokens,
            "store": False,
            # Pin the Standard processing tier: a project defaulting to a faster (pricier) tier
            # would otherwise be billed above the rates MI reserves and settles at.
            "service_tier": "default",
            **self.reasoning_settings(),
        }
        if explicit:
            body["prompt_cache_options"] = {"mode": "explicit"}
        if prefix:
            body["prompt_cache_key"] = self.cache_key(prefix, json_schema)
        if self.structured_output:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "mi_output",
                    "schema": structured_output_schema(json_schema),
                    "strict": False,
                }
            }
        return body

    def parse_reply(self, payload: Mapping[str, Any]) -> ParsedReply:
        output = payload["output"]
        if not isinstance(output, list):
            raise TypeError("output must be a list")
        texts: list[str] = []
        reasoning: list[Mapping[str, Any]] = []
        refused = False
        for item in output:
            kind = item.get("type")
            if kind == "reasoning":
                reasoning.append(dict(item))
            elif kind == "message":
                for part in item.get("content") or []:
                    if part.get("type") == "output_text":
                        texts.append(part.get("text", ""))
                    elif part.get("type") == "refusal":
                        refused = True
        status = payload.get("status")
        return ParsedReply(
            text="".join(texts),
            resolved_model=payload.get("model"),
            provider_request_id=payload.get("id"),
            reasoning=tuple(reasoning),
            stop_reason="refusal" if refused else status,
            extra=(
                {"incomplete_details": payload.get("incomplete_details")}
                if payload.get("incomplete_details")
                else {}
            ),
        )


_GPT_VERSION = re.compile(r"gpt-(\d+)(?:\.(\d+))?")


def supports_explicit_cache(model: str) -> bool:
    """Explicit prompt-cache breakpoints exist on GPT-5.6 and later; older models (and unknown
    names) get the prefix as a plain developer message with implicit caching."""
    match = _GPT_VERSION.match(model)
    if match is None:
        return False
    return (int(match.group(1)), int(match.group(2) or 0)) >= (5, 6)
