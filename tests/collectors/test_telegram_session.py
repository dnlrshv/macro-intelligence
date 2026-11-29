"""Unit tests for Q1c-telethon secondary session storage, ``fcntl`` lock, and interactive login.

Every test runs offline with mocked Telethon clients and makes zero network calls.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors import safepaths as safepaths_mod
from mi.collectors.telegram.client import TelegramSessionPasswordNeededError
from mi.collectors.telegram.login import interactive_telegram_login, resolve_api_credentials
from mi.collectors.telegram.session import (
    LOCK_FILENAME,
    SECONDARY_ACCOUNT_ROLE,
    SECRETS_DIRNAME,
    SESSION_FILENAME,
    TelegramSessionError,
    TelegramSessionLockError,
    load_telegram_session,
    lock_path,
    mask_phone,
    redact_telegram_secrets,
    resolve_telegram_lock_path,
    resolve_telegram_session_path,
    save_telegram_session,
    secrets_dir,
    session_lock,
    session_path,
)

FAKE_SESSION_STRING = "1BVtsOHwBu7fakeTelethonSessionStringValueForTestingOnly0123456789abcdef"
FAKE_API_ID = 24681012
FAKE_API_HASH = "0123456789abcdef0123456789abcdef"
FAKE_PHONE = "+15558675309"
FAKE_CODE = "94827"
FAKE_2FA_PASSWORD = "correct-horse-battery-staple-2fa"


class FakeLoginTelethonClient:
    """Offline mock Telethon client for interactive login tests."""

    def __init__(
        self,
        *,
        user_id: int = 777001,
        username: str | None = "mi_secondary_reader",
        is_bot: bool = False,
        require_2fa: bool = False,
        session_string: str = FAKE_SESSION_STRING,
        fail_on_sign_in: Exception | None = None,
    ) -> None:
        self.user_id = user_id
        self.username = username
        self.is_bot = is_bot
        self.require_2fa = require_2fa
        self._session_string = session_string
        self._fail_on_sign_in = fail_on_sign_in
        self.connected = False
        self.code_requests: list[str] = []
        self.sign_in_calls: list[dict[str, str | None]] = []
        self._password_authenticated = False
        self.session = SimpleNamespace(save=lambda: self._session_string)

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def is_user_authorized(self) -> bool:
        return bool(self.sign_in_calls) and (not self.require_2fa or self._password_authenticated)

    def send_code_request(self, phone: str) -> None:
        self.code_requests.append(phone)

    def sign_in(
        self,
        *,
        phone: str | None = None,
        code: str | None = None,
        password: str | None = None,
    ) -> SimpleNamespace:
        self.sign_in_calls.append({"phone": phone, "code": code, "password": password})
        if self._fail_on_sign_in is not None:
            raise self._fail_on_sign_in
        if password is not None:
            self._password_authenticated = True
            return SimpleNamespace(id=self.user_id, username=self.username, bot=self.is_bot)
        if self.require_2fa:
            raise TelegramSessionPasswordNeededError("Two-steps verification is enabled")
        return SimpleNamespace(id=self.user_id, username=self.username, bot=self.is_bot)

    def get_me(self) -> SimpleNamespace:
        return SimpleNamespace(
            id=self.user_id,
            username=self.username,
            bot=self.is_bot,
            phone=FAKE_PHONE,
        )


def test_session_stored_under_secrets_with_0600_and_0700_dir(tmp_path: Path) -> None:
    path = save_telegram_session(
        tmp_path,
        session_string=FAKE_SESSION_STRING,
        api_id=FAKE_API_ID,
        api_hash=FAKE_API_HASH,
        user_id=424242,
        username="secondary_collector",
        phone_hint=mask_phone(FAKE_PHONE),
        created_at=datetime(2026, 11, 12, 12, 0, tzinfo=UTC),
    )

    assert path == tmp_path / SECRETS_DIRNAME / SESSION_FILENAME
    assert path == session_path(tmp_path)
    assert path.parent == secrets_dir(tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700

    loaded = load_telegram_session(tmp_path)
    assert loaded.session_string == FAKE_SESSION_STRING
    assert loaded.api_id == FAKE_API_ID
    assert loaded.api_hash == FAKE_API_HASH
    assert loaded.account_role == SECONDARY_ACCOUNT_ROLE
    assert loaded.user_id == 424242
    assert loaded.username == "secondary_collector"
    assert loaded.phone_hint == "+***09"


def test_save_and_load_reject_main_account_and_bot_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Explicit non-secondary role is rejected on save.
    with pytest.raises(TelegramSessionError, match="account_role='secondary'"):
        save_telegram_session(
            tmp_path,
            session_string=FAKE_SESSION_STRING,
            api_id=FAKE_API_ID,
            api_hash=FAKE_API_HASH,
            account_role="main",
            user_id=424242,
        )

    # 2. Bot accounts are rejected on save.
    with pytest.raises(TelegramSessionError, match="bot account"):
        save_telegram_session(
            tmp_path,
            session_string=FAKE_SESSION_STRING,
            api_id=FAKE_API_ID,
            api_hash=FAKE_API_HASH,
            user_id=424242,
            is_bot=True,
        )

    # 3. Owner's main user_id (via MI_TELEGRAM_MAIN_USER_ID or forbid_user_ids) is rejected.
    monkeypatch.setenv("MI_TELEGRAM_MAIN_USER_ID", "111222333")
    with pytest.raises(TelegramSessionError, match="owner's main Telegram account"):
        save_telegram_session(
            tmp_path,
            session_string=FAKE_SESSION_STRING,
            api_id=FAKE_API_ID,
            api_hash=FAKE_API_HASH,
            user_id=111222333,
        )

    # 4. If a tampered file on disk has main user_id, role != secondary, or is_bot=True, load refuses it.
    monkeypatch.delenv("MI_TELEGRAM_MAIN_USER_ID", raising=False)
    path = save_telegram_session(
        tmp_path,
        session_string=FAKE_SESSION_STRING,
        api_id=FAKE_API_ID,
        api_hash=FAKE_API_HASH,
        user_id=111222333,
    )
    monkeypatch.setenv("MI_TELEGRAM_MAIN_USER_ID", "111222333")
    with pytest.raises(TelegramSessionError, match="owner's main Telegram account"):
        load_telegram_session(tmp_path)

    monkeypatch.delenv("MI_TELEGRAM_MAIN_USER_ID", raising=False)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["account_role"] = "primary"
    path.write_text(json.dumps(raw), encoding="utf-8")
    os.chmod(path, 0o600)
    with pytest.raises(TelegramSessionError, match="account_role='secondary'"):
        load_telegram_session(tmp_path)

    raw["account_role"] = SECONDARY_ACCOUNT_ROLE
    raw["is_bot"] = True
    path.write_text(json.dumps(raw), encoding="utf-8")
    os.chmod(path, 0o600)
    with pytest.raises(TelegramSessionError, match="bot"):
        load_telegram_session(tmp_path)


def test_load_refuses_group_or_world_accessible_session_file(tmp_path: Path) -> None:
    path = save_telegram_session(
        tmp_path,
        session_string=FAKE_SESSION_STRING,
        api_id=FAKE_API_ID,
        api_hash=FAKE_API_HASH,
        user_id=999001,
    )
    os.chmod(path, 0o644)
    with pytest.raises(TelegramSessionError, match="0600"):
        load_telegram_session(tmp_path)


def test_no_symlink_and_fifo_safeguards_match_collector_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "data"
    root.mkdir()

    # 1. Symlinked secrets/ directory is refused on save, load, and lock.
    (root / SECRETS_DIRNAME).symlink_to(outside)
    with pytest.raises(TelegramSessionError, match="symlink"):
        resolve_telegram_session_path(root)
    with pytest.raises(TelegramSessionError, match="symlink"):
        save_telegram_session(
            root,
            session_string=FAKE_SESSION_STRING,
            api_id=FAKE_API_ID,
            api_hash=FAKE_API_HASH,
            user_id=12345,
        )
    with pytest.raises(TelegramSessionError, match="symlink"):
        load_telegram_session(root)
    with pytest.raises(TelegramSessionError, match="symlink"), session_lock(root):
        pass
    (root / SECRETS_DIRNAME).unlink()

    # 2. Symlinked session file is refused on both read and write without clobbering target.
    sec = root / SECRETS_DIRNAME
    sec.mkdir(mode=0o700)
    victim = outside / "victim.json"
    victim.write_text("do not touch", encoding="utf-8")
    (sec / SESSION_FILENAME).symlink_to(victim)

    with pytest.raises(TelegramSessionError, match="symlink"):
        load_telegram_session(root)
    with pytest.raises(TelegramSessionError, match="symlink"):
        save_telegram_session(
            root,
            session_string=FAKE_SESSION_STRING,
            api_id=FAKE_API_ID,
            api_hash=FAKE_API_HASH,
            user_id=12345,
        )
    assert victim.read_text(encoding="utf-8") == "do not touch"
    (sec / SESSION_FILENAME).unlink()

    # 3. Symlinked lock file is refused without touching target.
    lock_victim = outside / "victim.lock"
    lock_victim.write_text("keep", encoding="utf-8")
    (sec / LOCK_FILENAME).symlink_to(lock_victim)
    with pytest.raises(TelegramSessionError, match="symlink"):
        resolve_telegram_lock_path(root)
    with pytest.raises(TelegramSessionError, match="symlink"), session_lock(root):
        pass
    assert lock_victim.read_text(encoding="utf-8") == "keep"
    (sec / LOCK_FILENAME).unlink()

    # 4. FIFO at session path or lock path is refused without hanging (O_NONBLOCK + S_ISREG).
    fifo_session = sec / SESSION_FILENAME
    os.mkfifo(fifo_session, 0o600)
    with pytest.raises(TelegramSessionError, match="regular file"):
        load_telegram_session(root)
    fifo_session.unlink()

    fifo_lock = sec / LOCK_FILENAME
    os.mkfifo(fifo_lock, 0o600)
    with pytest.raises(TelegramSessionError, match="regular file"), session_lock(root):
        pass
    fifo_lock.unlink()

    # 5. Directory swapped for a symlink after check_not_escaping is caught by open_dir_nofollow.
    real_check = safepaths_mod.check_not_escaping

    def swap_secrets_to_symlink(r: Path, *parts: str) -> Path:
        target = real_check(r, *parts)
        sdir = r / SECRETS_DIRNAME
        if sdir.exists() and not sdir.is_symlink():
            sdir.rmdir()
        if not sdir.exists() and not sdir.is_symlink():
            sdir.symlink_to(outside)
        return target

    monkeypatch.setattr(
        "mi.collectors.telegram.session.check_not_escaping", swap_secrets_to_symlink
    )
    with pytest.raises(TelegramSessionError, match="symlink"):
        save_telegram_session(
            root,
            session_string=FAKE_SESSION_STRING,
            api_id=FAKE_API_ID,
            api_hash=FAKE_API_HASH,
            user_id=12345,
        )
    assert list(outside.glob("telegram*")) == []


def test_session_fcntl_lock_prevents_concurrent_access(tmp_path: Path) -> None:
    with session_lock(tmp_path) as lpath:
        assert lpath == lock_path(tmp_path)
        assert lpath == tmp_path / SECRETS_DIRNAME / LOCK_FILENAME
        assert stat.S_IMODE(lpath.stat().st_mode) == 0o600
        assert stat.S_IMODE(lpath.parent.stat().st_mode) == 0o700

        with (
            pytest.raises(TelegramSessionLockError, match="already locked"),
            session_lock(tmp_path),
        ):
            pass

    # Once the context exits, acquiring the lock again succeeds.
    with session_lock(tmp_path) as lpath2:
        assert lpath2 == lock_path(tmp_path)


def test_interactive_login_stores_secondary_session_and_never_logs_secrets(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake_client = FakeLoginTelethonClient(user_id=888111, username="mi_tg_secondary")
    created_clients: list[tuple[str, int, str]] = []

    def factory(session_str: str, api_id: int, api_hash: str) -> FakeLoginTelethonClient:
        created_clients.append((session_str, api_id, api_hash))
        # Verify the fcntl lock is held while the client is created & used during login.
        with (
            pytest.raises(TelegramSessionLockError),
            session_lock(tmp_path),
        ):
            pass
        return fake_client

    with caplog.at_level(logging.DEBUG):
        result = interactive_telegram_login(
            tmp_path,
            api_id=FAKE_API_ID,
            api_hash=FAKE_API_HASH,
            confirm_secondary=lambda: True,
            prompt_phone=lambda: FAKE_PHONE,
            prompt_code=lambda: FAKE_CODE,
            client_factory=factory,
            now=datetime(2026, 11, 12, 15, 30, tzinfo=UTC),
        )

    assert created_clients == [("", FAKE_API_ID, FAKE_API_HASH)]
    assert fake_client.code_requests == [FAKE_PHONE]
    assert fake_client.sign_in_calls == [{"phone": FAKE_PHONE, "code": FAKE_CODE, "password": None}]
    assert not fake_client.connected  # disconnected in finally block
    assert result.path == session_path(tmp_path)
    assert result.user_id == 888111
    assert result.username == "mi_tg_secondary"
    assert result.phone_hint == "+***09"
    assert result.account_role == SECONDARY_ACCOUNT_ROLE

    # Verify secrets never appear in log output.
    log_text = "\n".join(caplog.messages)
    for secret in (FAKE_PHONE, "15558675309", FAKE_CODE, FAKE_API_HASH, FAKE_SESSION_STRING):
        assert secret not in log_text


def test_interactive_login_supports_2fa_password_and_scrubs_secrets_on_error(
    tmp_path: Path,
) -> None:
    fake_client = FakeLoginTelethonClient(user_id=888222, require_2fa=True)
    result = interactive_telegram_login(
        tmp_path,
        api_id=FAKE_API_ID,
        api_hash=FAKE_API_HASH,
        phone=FAKE_PHONE,
        confirm_secondary=lambda: True,
        prompt_code=lambda: FAKE_CODE,
        prompt_password=lambda: FAKE_2FA_PASSWORD,
        client_factory=lambda _s, _i, _h: fake_client,
    )
    assert result.user_id == 888222
    assert len(fake_client.sign_in_calls) == 2
    assert fake_client.sign_in_calls[1]["password"] == FAKE_2FA_PASSWORD

    # Now test an error that echoes phone, code, api_hash, and session_string: all must be scrubbed.
    leaky_error = RuntimeError(
        f"RPC failed for phone={FAKE_PHONE} code={FAKE_CODE} "
        f"hash={FAKE_API_HASH} session={FAKE_SESSION_STRING}"
    )
    failing_client = FakeLoginTelethonClient(fail_on_sign_in=leaky_error)
    with pytest.raises(TelegramSessionError) as exc_info:
        interactive_telegram_login(
            tmp_path,
            api_id=FAKE_API_ID,
            api_hash=FAKE_API_HASH,
            phone=FAKE_PHONE,
            confirm_secondary=lambda: True,
            prompt_code=lambda: FAKE_CODE,
            client_factory=lambda _s, _i, _h: failing_client,
        )
    err_msg = str(exc_info.value)
    for secret in (FAKE_PHONE, "15558675309", FAKE_CODE, FAKE_API_HASH, FAKE_SESSION_STRING):
        assert secret not in err_msg
    assert "[redacted]" in err_msg


def test_interactive_login_aborts_if_secondary_not_confirmed(tmp_path: Path) -> None:
    called = False

    def factory(_s: str, _i: int, _h: str) -> FakeLoginTelethonClient:
        nonlocal called
        called = True
        return FakeLoginTelethonClient()

    with pytest.raises(TelegramSessionError, match="secondary Telegram account was not confirmed"):
        interactive_telegram_login(
            tmp_path,
            api_id=FAKE_API_ID,
            api_hash=FAKE_API_HASH,
            phone=FAKE_PHONE,
            confirm_secondary=lambda: False,
            prompt_code=lambda: FAKE_CODE,
            client_factory=factory,
        )
    assert not called
    assert not session_path(tmp_path).exists()


def test_resolve_api_credentials_validates_id_and_hash() -> None:
    api_id, api_hash = resolve_api_credentials(
        environ={"MI_TELEGRAM_API_ID": str(FAKE_API_ID), "MI_TELEGRAM_API_HASH": FAKE_API_HASH}
    )
    assert api_id == FAKE_API_ID
    assert api_hash == FAKE_API_HASH

    with pytest.raises(TelegramSessionError, match="positive integer"):
        resolve_api_credentials(environ={"MI_TELEGRAM_API_ID": "not-an-int"})

    with pytest.raises(TelegramSessionError, match="missing Telegram API hash"):
        resolve_api_credentials(api_id=FAKE_API_ID, environ={})


def test_redact_telegram_secrets_scrubs_known_patterns() -> None:
    raw = (
        f"phone {FAKE_PHONE} api_hash={FAKE_API_HASH} "
        f'session_string="{FAKE_SESSION_STRING}" code={FAKE_CODE}'
    )
    scrubbed = redact_telegram_secrets(raw, [FAKE_CODE])
    for secret in (FAKE_PHONE, FAKE_API_HASH, FAKE_SESSION_STRING, FAKE_CODE):
        assert secret not in scrubbed
    assert "[redacted]" in scrubbed


def test_cli_telegram_login_writes_session_and_never_echoes_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setenv("MI_TELEGRAM_API_ID", str(FAKE_API_ID))
    monkeypatch.setenv("MI_TELEGRAM_API_HASH", FAKE_API_HASH)
    monkeypatch.delenv("MI_PG_DSN", raising=False)

    fake_client = FakeLoginTelethonClient(user_id=555777, username="cli_secondary")
    monkeypatch.setattr(
        "mi.collectors.telegram.login.default_telethon_client_factory",
        lambda _s, _i, _h: fake_client,
    )

    from mi.core.settings import get_settings

    get_settings.cache_clear()
    runner = CliRunner()
    try:
        # User confirms secondary ('y'), enters phone, enters code.
        res = runner.invoke(
            app, ["collect", "telegram-login"], input=f"y\n{FAKE_PHONE}\n{FAKE_CODE}\n"
        )
    finally:
        get_settings.cache_clear()
    assert res.exit_code == 0, res.output
    assert "saved secondary telegram session user_id=555777" in res.output
    for secret in (FAKE_PHONE, "15558675309", FAKE_CODE, FAKE_API_HASH, FAKE_SESSION_STRING):
        assert secret not in res.output

    loaded = load_telegram_session(tmp_path)
    assert loaded.user_id == 555777
    assert stat.S_IMODE(session_path(tmp_path).stat().st_mode) == 0o600
