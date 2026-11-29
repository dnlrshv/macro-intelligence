"""Mocked paid-API plumbing for Q9b tests: key files, budgets/prices, httpx MockTransport."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import httpx
import yaml

OPENAI_KEY = "sk-proj-TESTq9bOpenAIkey0123456789abcdef"
ANTHROPIC_KEY = "sk-ant-api03-TESTq9bAnthropicKey0123456789"
DEEPSEEK_KEY = "sk-TESTq9bDeepSeekKey0123456789abcd"
# Not key-shaped: only the loaded-key redaction can catch it.
LOCAL_KEY = "localserver-Q9bplainSecretValue"

KEYS = {
    "openai-api-key": OPENAI_KEY,
    "anthropic-api-key": ANTHROPIC_KEY,
    "deepseek-api-key": DEEPSEEK_KEY,
    "openai-compat-api-key": LOCAL_KEY,
}

BUDGETS = {"openai": 200, "anthropic": 50, "deepseek": 10, "openai_compat": 10}
EXTRA_PRICES = {
    "deepseek": {
        "deepseek-chat": {"input": 0.28, "cache_read": 0.028, "cache_write": 0.28, "output": 0.42}
    },
    "openai_compat": {
        "local-model": {"input": 0.0, "cache_read": 0.0, "cache_write": 0.0, "output": 0.0}
    },
}


def write_key(root: Path, name: str, value: str, mode: int = 0o600) -> Path:
    secrets = root / "secrets"
    secrets.mkdir(mode=0o700, exist_ok=True)
    path = secrets / name
    path.write_text(value + "\n", encoding="utf-8")
    os.chmod(path, mode)
    return path


def write_budgets(root: Path, monthly: Mapping[str, Any]) -> None:
    (root / "etc").mkdir(exist_ok=True)
    (root / "etc" / "llm_budgets.yaml").write_text(
        yaml.safe_dump({"version": 1, "monthly_usd": dict(monthly)})
    )


def write_prices(root: Path, extra: Mapping[str, Mapping[str, Any]]) -> None:
    from importlib import resources

    data = yaml.safe_load(resources.files("mi.llm").joinpath("pricing.yaml").read_text())
    for provider, models in extra.items():
        data["providers"].setdefault(provider, {})
        data["providers"][provider] = {**(data["providers"][provider] or {}), **models}
    (root / "etc").mkdir(exist_ok=True)
    (root / "etc" / "llm_pricing.yaml").write_text(yaml.safe_dump(data))


def setup_paid_root(root: Path) -> Path:
    for name, value in KEYS.items():
        write_key(root, name, value)
    write_budgets(root, BUDGETS)
    write_prices(root, EXTRA_PRICES)
    return root


class Recorder:
    """An httpx MockTransport that records every request and replays scripted replies."""

    def __init__(self, *replies: httpx.Response | Callable[[httpx.Request], httpx.Response]):
        self.requests: list[httpx.Request] = []
        self._replies = list(replies)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self._replies:
            raise AssertionError(f"unexpected request {request.method} {request.url}")
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        return reply(request) if callable(reply) else reply

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


def reply(status: int, body: Any, headers: Mapping[str, str] | None = None) -> httpx.Response:
    if isinstance(body, str):
        return httpx.Response(status, text=body, headers=dict(headers or {}))
    return httpx.Response(status, json=body, headers=dict(headers or {}))


def anthropic_ok(
    text: str,
    *,
    usage: Mapping[str, int] | None = None,
    blocks: Iterable[Mapping[str, Any]] = (),
    stop_reason: str = "end_turn",
    model: str = "claude-sonnet-5-5",
    msg_id: str = "msg_01TEST",
) -> dict[str, Any]:
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [*blocks, {"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "usage": dict(
            usage
            or {
                "input_tokens": 100,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 20,
            }
        ),
    }


def openai_ok(
    text: str,
    *,
    usage: Mapping[str, Any] | None = None,
    reasoning: Iterable[Mapping[str, Any]] = (),
    model: str = "gpt-6.1-terra-2026-10-01",
    resp_id: str = "resp_TEST1",
    refusal: str | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = (
        [{"type": "refusal", "refusal": refusal}]
        if refusal is not None
        else [{"type": "output_text", "text": text, "annotations": []}]
    )
    return {
        "id": resp_id,
        "object": "response",
        "status": "completed",
        "model": model,
        "output": [*reasoning, {"type": "message", "role": "assistant", "content": content}],
        "usage": dict(
            usage
            or {
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 20,
                "output_tokens_details": {"reasoning_tokens": 0},
            }
        ),
    }


def chat_ok(
    text: str,
    *,
    usage: Mapping[str, Any] | None = None,
    reasoning_content: str | None = None,
    model: str = "deepseek-chat",
    finish_reason: str = "stop",
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return {
        "id": "chatcmpl-TEST",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": dict(usage or {"prompt_tokens": 40, "completion_tokens": 6}),
    }
