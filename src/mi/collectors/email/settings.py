"""IMAP connection settings from ``MI_IMAP_*`` environment variables and/or a secrets file.

``MI_IMAP_HOST``          IMAP server (TLS only; there is no plaintext or STARTTLS mode).
``MI_IMAP_PORT``          default 993.
``MI_IMAP_USER``          login name.
``MI_IMAP_PASSWORD``      password or app password.
``MI_IMAP_FOLDERS``       comma-separated folders to collect, default ``INBOX``.
``MI_IMAP_ALLOWLIST``     sender allowlist YAML (see :mod:`mi.collectors.email.allowlist`).
``MI_IMAP_CA_FILE``       optional CA bundle to trust instead of the system store (e.g. a
                          local mail bridge with its own certificate).
``MI_IMAP_TIMEOUT``       socket timeout in seconds, default 60.
``MI_IMAP_MAX_MESSAGE_BYTES``  largest message to collect, default 52428800 (50 MiB, the PDF
                          attachment cap). A larger one is refused on its ``RFC822.SIZE``
                          before its body is fetched, and fails its UID until the limit is raised.
``MI_IMAP_SECRETS_FILE``  optional ``KEY=VALUE`` file (mode 600) holding any of the keys
                          above; a variable set in the environment wins over the file.

Credential values never appear in error messages, ``repr`` or logs.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from mi.collectors.safepaths import UnsafePathError, read_text_nofollow

DEFAULT_PORT = 993
DEFAULT_FOLDERS = ("INBOX",)
DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_MESSAGE_BYTES = 50 * 1024 * 1024
SECRETS_FILE_VAR = "MI_IMAP_SECRETS_FILE"
KEYS = (
    "MI_IMAP_HOST",
    "MI_IMAP_PORT",
    "MI_IMAP_USER",
    "MI_IMAP_PASSWORD",
    "MI_IMAP_FOLDERS",
    "MI_IMAP_ALLOWLIST",
    "MI_IMAP_CA_FILE",
    "MI_IMAP_TIMEOUT",
    "MI_IMAP_MAX_MESSAGE_BYTES",
)


class ImapConfigError(ValueError):
    """IMAP settings are missing or invalid (the message never contains values)."""


@dataclass(frozen=True)
class ImapSettings:
    host: str
    user: str = field(repr=False)
    password: str = field(repr=False)
    port: int = DEFAULT_PORT
    folders: tuple[str, ...] = DEFAULT_FOLDERS
    allowlist_path: Path | None = None
    ca_file: Path | None = None
    timeout: float = DEFAULT_TIMEOUT
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES

    def __post_init__(self) -> None:
        for name in self.folders:
            validate_folder(name)

    @property
    def account_key(self) -> str:
        """Stable id of the mailbox for cursor state; does not reveal the login name."""
        digest = hashlib.sha256(f"{self.host.lower()}:{self.port}:{self.user.lower()}".encode())
        return f"imap-{digest.hexdigest()[:16]}"


def validate_folder(name: str) -> str:
    """Folder names are sent quoted; refuse what cannot be (non-ASCII needs modified UTF-7)."""
    if not name or not name.isascii() or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ImapConfigError("IMAP folder names must be non-empty printable ASCII")
    return name


def read_secrets_file(path: Path, *, data_root: Path | None = None) -> dict[str, str]:
    """Parse a ``KEY=VALUE`` secrets file; refuse files other users could read."""
    try:
        if data_root is not None:
            text = read_text_nofollow(data_root, path, private=True)
        else:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ImapConfigError("secrets file must be a regular file")
            if info.st_mode & 0o077:
                raise ImapConfigError("secrets file is accessible by group/others; chmod 600 it")
            text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, UnsafePathError) as exc:
        # Decoder/OS exceptions may quote credential bytes. Never include their text.
        raise ImapConfigError(
            "secrets file is not readable or unsafe; require a regular UTF-8 file "
            "inside MI_DATA_ROOT, without symlinks, chmod 600"
        ) from exc
    values: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").strip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or key not in KEYS:
            raise ImapConfigError(f"secrets file {str(path)!r} line {lineno}: unknown or bad key")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def load_imap_settings(
    environ: Mapping[str, str] | None = None, *, data_root: Path | None = None
) -> ImapSettings:
    """Environment/file settings. Scheduled runs supply a guarded root for private defaults.

    With ``data_root``, every secrets file read is contained and refuses symlinks. Complete
    environment credentials can be used without a file; explicit environment values win.
    """
    env = os.environ if environ is None else environ
    merged: dict[str, str] = {}
    secrets_path = env.get(SECRETS_FILE_VAR, "").strip()
    if (
        data_root is not None
        and not secrets_path
        and not all(
            env.get(k, "").strip() for k in ("MI_IMAP_HOST", "MI_IMAP_USER", "MI_IMAP_PASSWORD")
        )
    ):
        secrets_path = str(data_root / "secrets" / "imap.env")
    if secrets_path:
        merged.update(read_secrets_file(Path(secrets_path).expanduser(), data_root=data_root))
    merged.update({k: env[k] for k in KEYS if env.get(k, "").strip()})

    missing = [k for k in ("MI_IMAP_HOST", "MI_IMAP_USER", "MI_IMAP_PASSWORD") if not merged.get(k)]
    if missing:
        raise ImapConfigError(
            f"missing IMAP settings: {', '.join(missing)} (environment or {SECRETS_FILE_VAR})"
        )
    try:
        port = int(merged.get("MI_IMAP_PORT", DEFAULT_PORT))
        timeout = float(merged.get("MI_IMAP_TIMEOUT", DEFAULT_TIMEOUT))
        max_message_bytes = int(merged.get("MI_IMAP_MAX_MESSAGE_BYTES", DEFAULT_MAX_MESSAGE_BYTES))
    except ValueError as exc:
        raise ImapConfigError(
            "MI_IMAP_PORT / MI_IMAP_TIMEOUT / MI_IMAP_MAX_MESSAGE_BYTES must be numbers"
        ) from exc
    if not 0 < port < 65536 or timeout <= 0 or max_message_bytes <= 0:
        raise ImapConfigError(
            "MI_IMAP_PORT / MI_IMAP_TIMEOUT / MI_IMAP_MAX_MESSAGE_BYTES out of range"
        )
    folders = tuple(f.strip() for f in merged.get("MI_IMAP_FOLDERS", "").split(",") if f.strip())
    allowlist = merged.get("MI_IMAP_ALLOWLIST")
    if not allowlist and data_root is not None:
        allowlist = str(data_root / "config" / "imap_allowlist.yaml")
    ca_file = merged.get("MI_IMAP_CA_FILE")
    return ImapSettings(
        host=merged["MI_IMAP_HOST"].strip(),
        user=merged["MI_IMAP_USER"],
        password=merged["MI_IMAP_PASSWORD"],
        port=port,
        folders=folders or DEFAULT_FOLDERS,
        allowlist_path=Path(allowlist).expanduser() if allowlist else None,
        ca_file=Path(ca_file).expanduser() if ca_file else None,
        timeout=timeout,
        max_message_bytes=max_message_bytes,
    )
