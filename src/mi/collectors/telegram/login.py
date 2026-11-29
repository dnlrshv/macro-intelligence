"""Interactive secondary-account login for ``mi collect telegram-login``.

Captures a dedicated secondary Telegram user session on ``host1`` interactively (phone -> code ->
optional 2FA password) under ``<MI_DATA_ROOT>/secrets/telegram_collector_session.json`` (mode
``0600`` in ``0700`` ``secrets/``), holding the exclusive ``fcntl`` session lock throughout.
Secrets (phone, login code, 2FA password, ``api_hash``, ``session_string``) are never logged or
echoed in errors.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from mi.collectors.telegram.client import (
    SyncTelethonRunner,
    TelethonClientFactory,
    default_telethon_client_factory,
    is_session_password_needed,
)
from mi.collectors.telegram.session import (
    SECONDARY_ACCOUNT_ROLE,
    TelegramSessionError,
    mask_phone,
    peek_stored_telegram_user_id,
    redact_telegram_secrets,
    resolve_telegram_session_path,
    save_telegram_session,
    session_lock,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TelegramLoginResult:
    path: Path
    user_id: int
    username: str | None
    phone_hint: str | None
    account_role: str = SECONDARY_ACCOUNT_ROLE
    previous_user_id: int | None = None


def resolve_api_credentials(
    *,
    api_id: int | None = None,
    api_hash: str | None = None,
    prompt_api_id: Callable[[], str] | None = None,
    prompt_api_hash: Callable[[], str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    """Resolve Telegram ``(api_id, api_hash)`` from args, ``MI_TELEGRAM_API_*`` env, or prompts."""
    env = os.environ if environ is None else environ
    resolved_id = api_id
    if resolved_id is None:
        raw_id = env.get("MI_TELEGRAM_API_ID", "").strip()
        if not raw_id and prompt_api_id is not None:
            raw_id = prompt_api_id().strip()
        if not raw_id:
            raise TelegramSessionError(
                "missing Telegram API ID (pass --api-id or set MI_TELEGRAM_API_ID)"
            )
        try:
            resolved_id = int(raw_id)
        except ValueError as exc:
            raise TelegramSessionError("Telegram API ID must be a positive integer") from exc
    if isinstance(resolved_id, bool) or resolved_id <= 0:
        raise TelegramSessionError("Telegram API ID must be a positive integer")

    resolved_hash = (api_hash or "").strip()
    if not resolved_hash:
        resolved_hash = env.get("MI_TELEGRAM_API_HASH", "").strip()
    if not resolved_hash and prompt_api_hash is not None:
        resolved_hash = prompt_api_hash().strip()
    if not resolved_hash:
        raise TelegramSessionError(
            "missing Telegram API hash (set MI_TELEGRAM_API_HASH or enter interactively)"
        )
    return resolved_id, resolved_hash


def interactive_telegram_login(
    data_root: Path,
    *,
    api_id: int | None = None,
    api_hash: str | None = None,
    phone: str | None = None,
    prompt_phone: Callable[[], str] | None = None,
    prompt_code: Callable[[], str] | None = None,
    prompt_password: Callable[[], str] | None = None,
    prompt_api_id: Callable[[], str] | None = None,
    prompt_api_hash: Callable[[], str] | None = None,
    confirm_secondary: Callable[[], bool] | None = None,
    client_factory: TelethonClientFactory | None = None,
    forbid_user_ids: Sequence[int] | None = None,
    environ: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> TelegramLoginResult:
    """Interactively authenticate a dedicated secondary Telegram account and store its session."""
    # Validate path safety before touching prompts or the network.
    resolve_telegram_session_path(data_root)

    if confirm_secondary is not None and not confirm_secondary():
        raise TelegramSessionError(
            "login aborted: dedicated secondary Telegram account was not confirmed "
            "(never use the owner's main account)"
        )

    resolved_api_id, resolved_api_hash = resolve_api_credentials(
        api_id=api_id,
        api_hash=api_hash,
        prompt_api_id=prompt_api_id,
        prompt_api_hash=prompt_api_hash,
        environ=environ,
    )

    raw_phone = (phone if phone is not None else (prompt_phone() if prompt_phone else "")).strip()
    if not raw_phone:
        raise TelegramSessionError("phone number is required for interactive Telegram login")
    if prompt_code is None:
        raise TelegramSessionError("interactive code prompt is required for Telegram login")

    secrets_to_scrub: list[str] = [resolved_api_hash, raw_phone]
    digits_only = "".join(ch for ch in raw_phone if ch.isdigit())
    if len(digits_only) >= 5:
        secrets_to_scrub.append(digits_only)

    factory = client_factory or default_telethon_client_factory

    with session_lock(data_root, now=now):
        runner = SyncTelethonRunner(factory("", resolved_api_id, resolved_api_hash))
        try:
            runner.connect()
            runner.send_code_request(raw_phone)
            code = prompt_code().strip()
            if code:
                secrets_to_scrub.append(code)
            if not code:
                raise TelegramSessionError("login code cannot be empty")
            try:
                runner.sign_in(phone=raw_phone, code=code)
            except BaseException as exc:
                if not is_session_password_needed(exc):
                    raise
                if prompt_password is None:
                    raise TelegramSessionError(
                        "Telegram account requires a 2FA password, but no password prompt was provided"
                    ) from None
                password = prompt_password()
                if password:
                    secrets_to_scrub.append(password)
                if not password:
                    raise TelegramSessionError("2FA password cannot be empty") from None
                runner.sign_in(password=password)

            me = runner.get_me()
            session_string = runner.export_session_string()
            secrets_to_scrub.append(session_string)
            previous_user_id = peek_stored_telegram_user_id(data_root)

            path = save_telegram_session(
                data_root,
                session_string=session_string,
                api_id=resolved_api_id,
                api_hash=resolved_api_hash,
                account_role=SECONDARY_ACCOUNT_ROLE,
                user_id=me.user_id,
                username=me.username,
                phone_hint=mask_phone(raw_phone),
                is_bot=me.is_bot,
                created_at=now,
                forbid_user_ids=forbid_user_ids,
            )
            log.info(
                "authenticated secondary telegram collector account user_id=%s at %s",
                me.user_id,
                path.name,
            )
            return TelegramLoginResult(
                path=path,
                user_id=me.user_id,
                username=me.username,
                phone_hint=mask_phone(raw_phone),
                account_role=SECONDARY_ACCOUNT_ROLE,
                previous_user_id=previous_user_id,
            )
        except TelegramSessionError as exc:
            scrubbed = redact_telegram_secrets(str(exc), secrets_to_scrub)
            raise type(exc)(scrubbed) from None
        except Exception as exc:
            scrubbed = redact_telegram_secrets(f"{type(exc).__name__}: {exc}", secrets_to_scrub)
            raise TelegramSessionError(f"telegram login failed: {scrubbed}") from None
        finally:
            runner.disconnect()
