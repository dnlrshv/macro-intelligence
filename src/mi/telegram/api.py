"""Small httpx Bot API client. No webhook, command execution, or public listener."""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import SecretStr

from mi.telegram.render import message_chunks


class BotAPIError(RuntimeError):
    def __init__(self, *, status: int | None = None, retry_after: int = 1) -> None:
        super().__init__(f"Telegram request failed (status {status or 'unavailable'})")
        self.status = status
        self.retry_after = retry_after


class BotAPI:
    def __init__(self, token: SecretStr, *, base_url: str = "https://api.telegram.org") -> None:
        # httpx INFO and httpcore DEBUG include the token-bearing request URL. Sanitize
        # records before any handlers see them, including handlers installed by a host.
        # Keep this active for the client's lifetime, restoring the host factory on close.
        secret = token.get_secret_value()
        self._previous_factory = logging.getLogRecordFactory()
        previous = self._previous_factory

        def redacted_factory(*args, **kwargs):
            record = previous(*args, **kwargs)
            message = record.getMessage()
            for value in {secret, quote(secret, safe="")}:
                if value:
                    message = message.replace(value, "[REDACTED]")
            record.msg, record.args = message, ()
            return record

        self._factory = redacted_factory
        logging.setLogRecordFactory(self._factory)
        self.token_fingerprint = hashlib.sha256(secret.encode()).hexdigest()[:16]
        self._url = f"{base_url.rstrip('/')}/bot{secret}"
        self._client = httpx.Client(
            timeout=httpx.Timeout(70, connect=30), follow_redirects=False, trust_env=False
        )

    def __enter__(self) -> BotAPI:
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()
        if logging.getLogRecordFactory() is self._factory:
            logging.setLogRecordFactory(self._previous_factory)

    def _request(self, method: str, payload: dict[str, Any]) -> Any:
        # Never propagate httpx exceptions, response descriptions, or request URLs: all
        # may contain the token. Telegram-controlled retry metadata is numeric only.
        failure: BotAPIError | None = None
        try:
            response = self._client.post(f"{self._url}/{method}", json=payload)
            data = response.json()
            if response.is_success and isinstance(data, dict) and data.get("ok") is True:
                return data["result"]
            parameters = data.get("parameters", {}) if isinstance(data, dict) else {}
            retry = parameters.get("retry_after", 1) if isinstance(parameters, dict) else 1
            failure = BotAPIError(
                status=response.status_code,
                retry_after=retry if isinstance(retry, int) and retry > 0 else 1,
            )
        except (httpx.HTTPError, ValueError, KeyError):
            failure = BotAPIError()
        # Raise outside the exception handler so even a traceback cannot reveal a
        # token-bearing httpx exception via implicit exception chaining.
        raise failure

    def get_updates(self, *, offset: int) -> list[dict[str, Any]]:
        result = self._request(
            "getUpdates", {"offset": offset, "timeout": 50, "allowed_updates": ["message"]}
        )
        if not isinstance(result, list):
            raise BotAPIError()
        return result

    def send_text(self, chat_id: int, text: str) -> None:
        for chunk in message_chunks(text):
            payload = {
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": "MarkdownV2",
                "link_preview_options": {"is_disabled": True},
            }
            while True:
                try:
                    self._request("sendMessage", payload)
                    break
                except BotAPIError as error:
                    if error.status != 429:
                        raise
                    # Resume this chunk after Telegram's requested delay. Replaying the
                    # entire update can keep a long reply stuck on its second chunk.
                    time.sleep(error.retry_after)
