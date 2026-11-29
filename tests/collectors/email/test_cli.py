"""`mi collect email`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mi.cli import app
from tests.collectors.email.conftest import SENDERS, TlsFiles, eml, unique_id
from tests.collectors.email.fake_imap import FakeImapServer, FakeMailState

runner = CliRunner()


def test_collect_email_is_registered() -> None:
    top = runner.invoke(app, ["--help"])
    assert top.exit_code == 0 and "collect" in top.output
    sub = runner.invoke(app, ["collect", "--help"])
    assert sub.exit_code == 0 and "email" in sub.output
    cmd = runner.invoke(app, ["collect", "email", "--help"])
    assert cmd.exit_code == 0
    for opt in ("--folder", "--allowlist", "--limit", "--rescan", "--json"):
        assert opt in cmd.output


def test_missing_credentials_exit_2_without_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MI_IMAP_HOST", "imap.example.org")
    monkeypatch.setenv("MI_IMAP_USER", "who@example.org")
    result = runner.invoke(app, ["collect", "email"])
    assert result.exit_code == 2
    assert "MI_IMAP_PASSWORD" in result.output
    assert "who@example.org" not in result.output


def test_missing_allowlist_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in {"MI_IMAP_HOST": "h", "MI_IMAP_USER": "u", "MI_IMAP_PASSWORD": "p"}.items():
        monkeypatch.setenv(k, v)
    result = runner.invoke(app, ["collect", "email"])
    assert result.exit_code == 2 and "allowlist" in result.output


@pytest.fixture
def cli_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pg_dsn: str,
    engine: object,
    mail: FakeMailState,
    tls_server: FakeImapServer,
    tls_files: TlsFiles,
) -> Path:
    """Credentials in a 0600 secrets file, everything else in the environment."""
    secrets = tmp_path / "imap.env"
    secrets.write_text(
        f"MI_IMAP_HOST=127.0.0.1\nMI_IMAP_PORT={tls_server.port}\n"
        f"MI_IMAP_USER={mail.user}\nMI_IMAP_PASSWORD={mail.password}\n"
    )
    secrets.chmod(0o600)
    senders = tmp_path / "senders.yaml"
    senders.write_text(yaml.safe_dump(SENDERS))
    data = tmp_path / "data"
    monkeypatch.setenv("MI_IMAP_SECRETS_FILE", str(secrets))
    monkeypatch.setenv("MI_IMAP_CA_FILE", str(tls_files.ca))
    monkeypatch.setenv("MI_IMAP_ALLOWLIST", str(senders))
    monkeypatch.setenv("MI_IMAP_TIMEOUT", "10")
    monkeypatch.setenv("MI_PG_DSN", pg_dsn)
    monkeypatch.setenv("MI_DATA_ROOT", str(data))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    return data


@pytest.mark.db
def test_collect_email_end_to_end_over_tls(cli_env: Path, mail: FakeMailState) -> None:
    mail.folder("INBOX").add(eml("db_research_html_pdf.eml", message_id=unique_id()))
    mail.folder("INBOX").add(eml("unlisted_sender.eml", message_id=unique_id()))

    result = runner.invoke(app, ["collect", "email", "--json"])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    (folder,) = summary["folders"]
    assert folder["folder"] == "INBOX"
    assert (folder["documents_created"], folder["skipped_sender"]) == (2, 1)
    assert summary["errors"] == []
    assert any(p.suffix == ".pdf" for p in (cli_env / "blobs").rglob("*"))
    assert mail.password not in result.output and mail.user not in result.output

    again = runner.invoke(app, ["collect", "email"])
    assert again.exit_code == 0, again.output
    assert "INBOX: 0 messages, 0 new documents" in again.output
    assert "EXAMINE" in mail.verbs() and "SELECT" not in mail.verbs()


@pytest.mark.db
def test_collect_email_login_failure_exit_1(
    cli_env: Path, mail: FakeMailState, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_IMAP_PASSWORD", "Wr0ng-pass!")  # environment wins over the file
    result = runner.invoke(app, ["collect", "email"])
    assert result.exit_code == 1
    assert "LOGIN failed" in result.output
    assert "Wr0ng-pass!" not in result.output and mail.user not in result.output


@pytest.mark.db
def test_collect_email_fetch_error_exit_1(cli_env: Path, mail: FakeMailState) -> None:
    mail.folder("INBOX").add(eml("crimson_plain.eml", message_id=unique_id()))
    mail.fetch_fail_uids.add(1)
    result = runner.invoke(app, ["collect", "email", "--folder", "INBOX"])
    assert result.exit_code == 1
    assert "uid 1" in result.output


@pytest.mark.db
def test_collect_email_refuses_bad_data_root(
    cli_env: Path, mail: FakeMailState, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MI_ALLOW_ANY_DATA_ROOT")
    monkeypatch.setenv("MI_DATA_ROOT", str(cli_env.parent / "absent"))
    result = runner.invoke(app, ["collect", "email"])
    assert result.exit_code == 2
    assert "data root refused" in result.output
    assert mail.commands == []
