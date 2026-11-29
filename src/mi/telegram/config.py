"""Telegram configuration and guarded secret loading."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from mi.core.guard import check_data_root
from mi.core.settings import Settings
from mi.llm.sandbox import read_private


class TelegramSettings(BaseSettings):
    owner_id: str = Field(validation_alias="MI_OWNER_ID", min_length=1)
    allowed_chat_ids: frozenset[int] = Field(min_length=1)
    bot_token: SecretStr | None = None
    token_file: str = "secrets/telegram-token"
    daily_call_cap: int = Field(default=100, ge=0)
    cache_ttl_seconds: int = Field(default=900, gt=0)

    # Accept owner_id in Python as well as MI_OWNER_ID in the environment.
    model_config = SettingsConfigDict(
        env_prefix="MI_TELEGRAM_", extra="ignore", frozen=True, populate_by_name=True
    )

    @field_validator("token_file")
    @classmethod
    def _relative_secret(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("token_file must be a relative file beneath MI_DATA_ROOT")
        return str(path)


def load_token(config: TelegramSettings, settings: Settings) -> SecretStr:
    root = check_data_root(settings)
    if config.bot_token and config.bot_token.get_secret_value().strip():
        return config.bot_token
    value = read_private(root, config.token_file)
    if not value or not value.strip():
        raise RuntimeError("set MI_TELEGRAM_BOT_TOKEN or provide the configured token file")
    return SecretStr(value.strip())
