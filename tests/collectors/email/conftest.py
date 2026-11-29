"""Fixtures for the email collector tests: recorded .eml files, a fake IMAP server (plain and
TLS) and a throwaway data root. DB tests reuse the session database of ``tests/db``."""

from __future__ import annotations

import imaplib
import os
import re
import ssl
import subprocess
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from mi.collectors.email.allowlist import SenderAllowlist, parse_allowlist
from mi.collectors.email.settings import KEYS, SECRETS_FILE_VAR, ImapSettings
from mi.core.settings import Settings, get_settings
from tests.collectors.email.fake_imap import FakeImapServer, FakeMailState
from tests.db.conftest import engine, pg_dsn  # noqa: F401 - fixtures

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "email"


def eml(name: str, *, message_id: str | None = None, drop_message_id: bool = False) -> bytes:
    """A recorded message, optionally with its Message-ID replaced or removed."""
    raw = (FIXTURES / name).read_bytes()
    if drop_message_id:
        return re.sub(rb"(?mi)^Message-ID:[^\r\n]*\r?\n", b"", raw, count=1)
    if message_id is not None:
        raw = re.sub(
            rb"(?mi)^Message-ID:[^\r\n]*", b"Message-ID: " + message_id.encode(), raw, count=1
        )
    return raw


def unique_id(domain: str = "db.com") -> str:
    return f"<{uuid.uuid4().hex}@{domain}>"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (*KEYS, SECRETS_FILE_VAR, "MI_DATA_ROOT", "MI_PG_DSN", "MI_ALLOW_ANY_DATA_ROOT"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def mail() -> FakeMailState:
    return FakeMailState()


@pytest.fixture
def server(mail: FakeMailState) -> Iterator[FakeImapServer]:
    with FakeImapServer(mail) as srv:
        yield srv


def plain_factory(settings: ImapSettings) -> imaplib.IMAP4:
    """Test-only plaintext transport to the fake server (production is TLS-only)."""
    return imaplib.IMAP4(settings.host, settings.port, timeout=10)


@pytest.fixture
def imap_settings(server: FakeImapServer, mail: FakeMailState) -> ImapSettings:
    return ImapSettings(host="127.0.0.1", port=server.port, user=mail.user, password=mail.password)


@pytest.fixture
def mi_settings(tmp_path: Path) -> Settings:
    return Settings(data_root=tmp_path / "data", allow_any_data_root=True)


SENDERS = {
    "senders": {
        "research@db.com": {
            "source": "test-db-research",
            "source_name": "Deutsche Bank Research",
            "institution": "deutsche-bank",
            "author": "Jim Reid",
            "license_class": "premium",
        },
        "@crimsonanalytics.com": {"source": "test-crimson", "authors": ["Crimson Team"]},
    }
}


@pytest.fixture
def allowlist() -> SenderAllowlist:
    return parse_allowlist(SENDERS)


@dataclass(frozen=True)
class TlsFiles:
    ca: Path
    cert: Path
    key: Path

    def server_context(self) -> ssl.SSLContext:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(self.cert, self.key)
        return ctx


def _openssl(*args: str, cwd: Path) -> None:
    subprocess.run(["openssl", *args], cwd=cwd, check=True, capture_output=True, timeout=120)


@pytest.fixture(scope="session")
def tls_files(tmp_path_factory: pytest.TempPathFactory) -> TlsFiles:
    """A throwaway CA and a localhost/127.0.0.1 server certificate (needs the openssl CLI)."""
    d = tmp_path_factory.mktemp("tls")
    ec = ("-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes")
    _openssl("req", "-x509", *ec, "-keyout", "ca.key", "-out", "ca.pem", "-days", "2",
             "-subj", "/CN=mi test CA", "-addext", "basicConstraints=critical,CA:TRUE",
             "-addext", "keyUsage=critical,keyCertSign,cRLSign", cwd=d)  # fmt: skip
    _openssl("req", "-new", *ec, "-keyout", "server.key", "-out", "server.csr",
             "-subj", "/CN=localhost", cwd=d)  # fmt: skip
    (d / "ext.cnf").write_text(
        "subjectAltName=IP:127.0.0.1,DNS:localhost\n"
        "basicConstraints=critical,CA:FALSE\n"
        "keyUsage=critical,digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\n"
        "subjectKeyIdentifier=hash\n"
        "authorityKeyIdentifier=keyid,issuer\n"
    )
    _openssl("x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key",
             "-CAcreateserial", "-out", "server.pem", "-days", "2", "-extfile", "ext.cnf", cwd=d)  # fmt: skip
    for key in ("ca.key", "server.key"):
        os.chmod(d / key, 0o600)
    return TlsFiles(ca=d / "ca.pem", cert=d / "server.pem", key=d / "server.key")


@pytest.fixture
def tls_server(mail: FakeMailState, tls_files: TlsFiles) -> Iterator[FakeImapServer]:
    with FakeImapServer(mail, tls=tls_files.server_context()) as srv:
        yield srv
