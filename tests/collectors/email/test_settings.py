"""IMAP credentials from environment variables / a secrets file, never echoed."""

from __future__ import annotations

from pathlib import Path

import pytest

from mi.collectors.email.collector import MAX_ATTACHMENT_BYTES
from mi.collectors.email.settings import ImapConfigError, ImapSettings, load_imap_settings

PASSWORD = "Pa55-w0rd-!x"


def _secrets(tmp_path: Path, body: str, mode: int = 0o600) -> Path:
    path = tmp_path / "imap.env"
    path.write_text(body)
    path.chmod(mode)
    return path


def test_settings_from_environment() -> None:
    s = load_imap_settings(
        {
            "MI_IMAP_HOST": "imap.example.org",
            "MI_IMAP_USER": "inbox@example.org",
            "MI_IMAP_PASSWORD": PASSWORD,
            "MI_IMAP_FOLDERS": "INBOX, Newsletters/DB ,",
            "MI_IMAP_ALLOWLIST": "/x/senders.yaml",
            "MI_IMAP_TIMEOUT": "15",
        }
    )
    assert (s.host, s.port, s.user, s.password) == (
        "imap.example.org", 993, "inbox@example.org", PASSWORD
    )  # fmt: skip
    assert s.folders == ("INBOX", "Newsletters/DB")
    assert s.allowlist_path == Path("/x/senders.yaml")
    assert s.timeout == 15.0
    assert s.ca_file is None


def test_settings_from_secrets_file_with_environment_override(tmp_path: Path) -> None:
    path = _secrets(
        tmp_path,
        "# imap\nexport MI_IMAP_HOST=imap.file.example\nMI_IMAP_USER='u@file.example'\n"
        f'MI_IMAP_PASSWORD="{PASSWORD}"\nMI_IMAP_PORT=1993\n',
    )
    s = load_imap_settings({"MI_IMAP_SECRETS_FILE": str(path)})
    assert (s.host, s.user, s.password, s.port) == (
        "imap.file.example", "u@file.example", PASSWORD, 1993
    )  # fmt: skip
    s = load_imap_settings({"MI_IMAP_SECRETS_FILE": str(path), "MI_IMAP_HOST": "env.example"})
    assert s.host == "env.example" and s.password == PASSWORD


def test_message_size_limit_defaults_to_the_pdf_cap_and_is_configurable(tmp_path: Path) -> None:
    env = {"MI_IMAP_HOST": "h", "MI_IMAP_USER": "u", "MI_IMAP_PASSWORD": PASSWORD}
    default = load_imap_settings(env).max_message_bytes
    assert default == 50 * 1024 * 1024 == MAX_ATTACHMENT_BYTES
    assert ImapSettings(host="h", user="u", password="p").max_message_bytes == default
    limited = load_imap_settings({**env, "MI_IMAP_MAX_MESSAGE_BYTES": "1048576"})
    assert limited.max_message_bytes == 1048576
    path = _secrets(tmp_path, "MI_IMAP_MAX_MESSAGE_BYTES=2048\n")
    from_file = load_imap_settings({**env, "MI_IMAP_SECRETS_FILE": str(path)})
    assert from_file.max_message_bytes == 2048


def test_secrets_file_readable_by_others_is_refused(tmp_path: Path) -> None:
    path = _secrets(tmp_path, f"MI_IMAP_PASSWORD={PASSWORD}\n", mode=0o644)
    with pytest.raises(ImapConfigError, match="chmod 600") as err:
        load_imap_settings({"MI_IMAP_SECRETS_FILE": str(path)})
    assert PASSWORD not in str(err.value)


def test_secrets_file_bad_line_does_not_echo_values(tmp_path: Path) -> None:
    path = _secrets(tmp_path, f"MI_IMAP_PASSWORD={PASSWORD}\nMI_IMAP_PASWORD={PASSWORD}\n")
    with pytest.raises(ImapConfigError, match="line 2") as err:
        load_imap_settings({"MI_IMAP_SECRETS_FILE": str(path)})
    assert PASSWORD not in str(err.value)


def test_secrets_file_missing(tmp_path: Path) -> None:
    with pytest.raises(ImapConfigError, match="not readable"):
        load_imap_settings({"MI_IMAP_SECRETS_FILE": str(tmp_path / "absent.env")})


def test_missing_credentials_are_named_not_shown() -> None:
    with pytest.raises(ImapConfigError) as err:
        load_imap_settings({"MI_IMAP_HOST": "h", "MI_IMAP_USER": "someone@example.org"})
    assert "MI_IMAP_PASSWORD" in str(err.value)
    assert "someone@example.org" not in str(err.value)


@pytest.mark.parametrize(
    "extra",
    [
        {"MI_IMAP_PORT": "x"},
        {"MI_IMAP_PORT": "0"},
        {"MI_IMAP_TIMEOUT": "-1"},
        {"MI_IMAP_FOLDERS": "Входящие"},
        {"MI_IMAP_MAX_MESSAGE_BYTES": "50MiB"},
        {"MI_IMAP_MAX_MESSAGE_BYTES": "0"},
        {"MI_IMAP_MAX_MESSAGE_BYTES": "-1"},
    ],
)
def test_invalid_values(extra: dict[str, str]) -> None:
    env = {"MI_IMAP_HOST": "h", "MI_IMAP_USER": "u", "MI_IMAP_PASSWORD": PASSWORD, **extra}
    with pytest.raises(ImapConfigError) as err:
        load_imap_settings(env)
    assert PASSWORD not in str(err.value)


def test_repr_and_account_key_hide_credentials() -> None:
    s = ImapSettings(host="imap.example.org", user="inbox@example.org", password=PASSWORD)
    for text in (repr(s), str(s), s.account_key):
        assert PASSWORD not in text
        assert "inbox@example.org" not in text
    assert s.account_key.startswith("imap-")
    assert s.account_key == ImapSettings(host="IMAP.example.org", user="Inbox@example.org",
                                         password="other").account_key  # fmt: skip
    assert s.account_key != ImapSettings(host="imap.example.org", user="x@example.org",
                                         password=PASSWORD).account_key  # fmt: skip
