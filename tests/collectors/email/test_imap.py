"""Read-only IMAP over TLS against the fake server."""

from __future__ import annotations

import imaplib
import logging
import ssl
from dataclasses import replace
from typing import Any

import pytest

from mi.collectors.email.imap import (
    FETCH_ITEMS,
    SIZE_ITEMS,
    ImapConnectionLost,
    ImapError,
    MessageTooLarge,
    ReadOnlyMailbox,
    tls_client,
    tls_context,
)
from mi.collectors.email.settings import ImapSettings
from tests.collectors.email.conftest import TlsFiles, eml, plain_factory, unique_id
from tests.collectors.email.fake_imap import FakeImapServer, FakeMailState

READ_ONLY_VERBS = {"CAPABILITY", "LOGIN", "EXAMINE", "UID SEARCH", "UID FETCH", "LOGOUT"}


def test_examine_search_fetch_are_read_only_and_peek(
    mail: FakeMailState, imap_settings: ImapSettings
) -> None:
    folder = mail.folder("INBOX")
    folder.uidvalidity = 77
    raw = eml("crimson_plain.eml")
    for _ in range(3):
        folder.add(raw)
    before = mail.flags_snapshot()

    box = ReadOnlyMailbox.open(imap_settings, plain_factory)
    assert box.examine("INBOX") == 77
    assert box.uids_from(2) == [2, 3]
    assert box.fetch(2) == raw
    box.logout()

    assert set(mail.verbs()) <= READ_ONLY_VERBS
    assert "EXAMINE" in mail.verbs() and "SELECT" not in mail.verbs()
    fetches = [c.split(" ", 1)[1] for c in mail.commands if " UID FETCH " in c.upper()]
    # its size, then its body via BODY.PEEK[]; nothing else is fetched
    assert fetches == ["UID FETCH 2 (UID RFC822.SIZE)", "UID FETCH 2 (UID BODY.PEEK[])"]
    assert mail.flags_snapshot() == before  # nothing became \Seen
    assert all("\\Seen" not in flags for flags in before.values())
    assert FETCH_ITEMS == "(UID BODY.PEEK[])"
    assert SIZE_ITEMS == "(UID RFC822.SIZE)"


def test_fake_server_would_mark_a_plain_body_fetch_seen(mail: FakeMailState, server) -> None:
    """Guard for the test above: a non-PEEK fetch does flag the message on this server."""
    mail.folder("INBOX").add(eml("crimson_plain.eml"))
    client = imaplib.IMAP4("127.0.0.1", server.port, timeout=10)
    client.login(mail.user, mail.password)
    client.select('"INBOX"')
    client.uid("FETCH", "1", "(BODY[])")
    client.logout()
    assert mail.flags_snapshot()[("INBOX", 1)] == {"\\Seen"}


def test_mailbox_offers_no_mutating_operations() -> None:
    public = {name for name in dir(ReadOnlyMailbox) if not name.startswith("_")}
    assert public == {"open", "examine", "uids_from", "fetch", "logout"}


def test_uid_search_star_quirk_is_filtered(
    mail: FakeMailState, imap_settings: ImapSettings
) -> None:
    for _ in range(3):
        mail.folder("INBOX").add(eml("crimson_plain.eml"))
    box = ReadOnlyMailbox.open(imap_settings, plain_factory)
    box.examine("INBOX")
    assert box.uids_from(10) == []  # the server answers "10:*" with UID 3
    assert "UID SEARCH UID 10:*" in " ".join(mail.commands)
    box.logout()


def test_folder_names_are_quoted(mail: FakeMailState, imap_settings: ImapSettings) -> None:
    mail.folder('News "DB"\\x').uidvalidity = 5
    box = ReadOnlyMailbox.open(imap_settings, plain_factory)
    assert box.examine('News "DB"\\x') == 5
    with pytest.raises(ImapError, match="EXAMINE"):
        box.examine("Missing")
    box.logout()


def test_fetch_of_vanished_message_returns_none(
    mail: FakeMailState, imap_settings: ImapSettings
) -> None:
    mail.folder("INBOX").add(eml("crimson_plain.eml"))
    mail.vanished_uids.add(1)
    box = ReadOnlyMailbox.open(imap_settings, plain_factory)
    box.examine("INBOX")
    assert box.fetch(1) is None
    box.logout()


def test_fake_server_can_send_the_uid_after_the_body(mail: FakeMailState, server) -> None:
    """Guard for the ordering tests: imaplib then hands the UID over after the literal."""
    raw = eml("crimson_plain.eml")
    mail.folder("INBOX").add(raw)
    mail.uid_last = True
    client = imaplib.IMAP4("127.0.0.1", server.port, timeout=10)
    client.login(mail.user, mail.password)
    client.select('"INBOX"', True)
    reply = client.uid("FETCH", "1", FETCH_ITEMS)
    client.logout()
    assert reply == ("OK", [(b"1 (BODY[] {%d}" % len(raw), raw), b" UID 1)"])


@pytest.mark.parametrize("uid_last", [False, True], ids=["uid-first", "uid-last"])
def test_fetch_finds_the_uid_before_or_after_the_body(
    mail: FakeMailState, imap_settings: ImapSettings, uid_last: bool
) -> None:
    """RFC 3501 fixes no order for FETCH items: UID may follow the body literal."""
    mail.uid_last = uid_last
    raws = [eml("crimson_plain.eml", message_id=unique_id()) for _ in range(2)]
    for raw in raws:
        mail.folder("INBOX").add(raw)
    box = ReadOnlyMailbox.open(imap_settings, plain_factory)
    box.examine("INBOX")
    assert [box.fetch(2), box.fetch(1)] == raws[::-1]
    box.logout()


class _CannedFetch:
    """Answers UID FETCH with ``imaplib``-shaped data, keyed by the items asked for."""

    def __init__(self, replies: dict[str, list[Any]]) -> None:
        self.replies = replies
        self.asked: list[str] = []

    def uid(self, command: str, uid: str, items: str) -> tuple[str, list[Any]]:
        assert command == "FETCH"
        self.asked.append(items)
        return "OK", self.replies[items]


# Message content that looks like protocol data; literals must never be read as responses.
LOOKALIKE = b"Subject: x\r\n\r\nquoting * 9 FETCH (UID 9 BODY[] {3}) and UID 9)\r\n"


def _lit(head: bytes, body: bytes = LOOKALIKE) -> tuple[bytes, bytes]:
    """What imaplib stores for a response line ending in a literal: (text up to {n}, literal)."""
    return head + b" {%d}" % len(body), body


def _canned(body: list[Any]) -> ReadOnlyMailbox:
    """A mailbox whose server sizes message 7 within the limit and answers its body with ``body``."""
    return ReadOnlyMailbox(
        _CannedFetch({SIZE_ITEMS: [b"1 (UID 7 RFC822.SIZE 99)"], FETCH_ITEMS: body})
    )


@pytest.mark.parametrize(
    "data",
    [
        pytest.param([_lit(b"1 (UID 7 BODY[]"), b")"], id="uid-first"),
        pytest.param([_lit(b"1 (BODY[]"), b" UID 7)"], id="uid-last"),
        pytest.param(
            [b"3 (FLAGS (\\Seen) UID 9)", _lit(b"1 (FLAGS (\\Seen $Later) BODY[]"),
             b' INTERNALDATE "27-Oct-2026 07:30:00 +0100" UID 7)'],
            id="flag-update-and-more-items",
        ),
        pytest.param(
            [_lit(b"2 (BODY[]", b"another message"), b" UID 8)", _lit(b"1 (BODY[]"), b" UID 7)"],
            id="another-message-first",
        ),
    ],
)  # fmt: skip
def test_fetch_matches_the_body_to_its_uid_anywhere_in_the_response(data: list[Any]) -> None:
    assert _canned(data).fetch(7) == LOOKALIKE


@pytest.mark.parametrize(
    "data",
    [
        pytest.param([_lit(b"2 (BODY[]", b"another message"), b" UID 8)"], id="another-uid"),
        pytest.param([_lit(b"1 (BODY[]"), b")"], id="no-uid"),
        pytest.param([b"1 (UID 7 BODY[] NIL)"], id="nil-body"),
    ],
)
def test_fetch_without_a_body_for_its_uid_is_an_error(data: list[Any]) -> None:
    with pytest.raises(ImapError, match="UID FETCH 7 returned no message body"):
        _canned(data).fetch(7)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param([_lit(b"1 (UID 7 BODY[]"), b" UID"], id="unterminated"),
        pytest.param([_lit(b"1 (UID 7 BODY[]")], id="cut-after-literal"),
        pytest.param([_lit(b"1 (UID 7 BODY[]"), b") 9"], id="trailing-data"),
    ],
)
def test_malformed_fetch_response_is_an_error_without_its_content(data: list[Any]) -> None:
    with pytest.raises(ImapError, match="UID FETCH 7 returned a malformed response") as err:
        _canned(data).fetch(7)
    assert "quoting" not in str(err.value) and err.value.__cause__ is None


@pytest.mark.parametrize("uid_last", [False, True], ids=["uid-first", "uid-last"])
def test_message_over_the_size_limit_is_refused_before_its_body_is_fetched(
    mail: FakeMailState, imap_settings: ImapSettings, uid_last: bool
) -> None:
    mail.uid_last = uid_last
    raw = eml("crimson_plain.eml")
    for _ in range(2):
        mail.folder("INBOX").add(raw)
    box = ReadOnlyMailbox.open(
        replace(imap_settings, max_message_bytes=len(raw) - 1), plain_factory
    )
    box.examine("INBOX")
    with pytest.raises(MessageTooLarge) as err:
        box.fetch(2)
    box.logout()
    assert str(err.value) == (
        f"IMAP UID FETCH 2: message is {len(raw)} bytes, over the {len(raw) - 1}-byte limit"
        " (MI_IMAP_MAX_MESSAGE_BYTES)"
    )
    fetches = [c.split(" ", 1)[1] for c in mail.commands if " UID FETCH " in c]
    assert fetches == ["UID FETCH 2 (UID RFC822.SIZE)"]  # its body was never requested

    mail.commands.clear()
    box = ReadOnlyMailbox.open(replace(imap_settings, max_message_bytes=len(raw)), plain_factory)
    box.examine("INBOX")
    assert box.fetch(2) == raw  # a message exactly at the limit is collected
    box.logout()


def test_default_size_limit_is_50_mib(mail: FakeMailState, imap_settings: ImapSettings) -> None:
    limit = 50 * 1024 * 1024
    assert imap_settings.max_message_bytes == limit
    raw = eml("crimson_plain.eml")
    for _ in range(2):
        mail.folder("INBOX").add(raw)
    mail.reported_sizes.update({1: limit, 2: limit + 1})  # as large as the server says
    box = ReadOnlyMailbox.open(imap_settings, plain_factory)
    box.examine("INBOX")
    assert box.fetch(1) == raw
    with pytest.raises(MessageTooLarge, match=f"message is {limit + 1} bytes, over the {limit}-"):
        box.fetch(2)
    box.logout()
    fetches = [c.split(" ", 1)[1] for c in mail.commands if " UID FETCH 2 " in c]
    assert fetches == ["UID FETCH 2 (UID RFC822.SIZE)"]  # its body was never requested


def test_body_over_the_limit_is_refused_when_the_server_under_reports_its_size(
    mail: FakeMailState, imap_settings: ImapSettings
) -> None:
    raw = eml("crimson_plain.eml")
    mail.folder("INBOX").add(raw)
    mail.reported_sizes[1] = 100
    box = ReadOnlyMailbox.open(
        replace(imap_settings, max_message_bytes=len(raw) - 1), plain_factory
    )
    box.examine("INBOX")
    with pytest.raises(MessageTooLarge, match=f"message is {len(raw)} bytes"):
        box.fetch(1)
    box.logout()


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param([b"1 (UID 7)"], id="no-size"),
        pytest.param([b"1 (UID 7 RFC822.SIZE NIL)"], id="nil-size"),
        pytest.param([b"2 (UID 8 RFC822.SIZE 99)"], id="another-uid"),
    ],
)
def test_unknown_size_fails_without_fetching_the_body(reply: list[Any]) -> None:
    client = _CannedFetch({SIZE_ITEMS: reply})
    with pytest.raises(ImapError, match="UID FETCH 7 returned no message size"):
        ReadOnlyMailbox(client).fetch(7)
    assert client.asked == [SIZE_ITEMS]


def test_size_of_a_vanished_message_means_it_is_gone() -> None:
    client = _CannedFetch({SIZE_ITEMS: [None]})
    assert ReadOnlyMailbox(client).fetch(7) is None
    assert client.asked == [SIZE_ITEMS]


def test_login_failure_does_not_reveal_credentials(
    mail: FakeMailState, server: FakeImapServer, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    bad = ImapSettings(host="127.0.0.1", port=server.port, user=mail.user, password="wrong-Pw-123")
    with pytest.raises(ImapError) as err:
        ReadOnlyMailbox.open(bad, plain_factory)
    for text in (str(err.value), repr(err.value), caplog.text):
        assert "wrong-Pw-123" not in text
        assert mail.user not in text  # the fake server echoes the login name
    assert "LOGIN failed" in str(err.value)
    # The server's reply (which may echo the login name) is not chained into the traceback.
    assert err.value.__cause__ is None and err.value.__context__ is None


class _ProbeClient:
    """Records the transport calls the mailbox makes; LOGIN and LOGOUT fail as configured."""

    def __init__(self, login_exc: BaseException, logout_exc: BaseException | None = None) -> None:
        self.login_exc, self.logout_exc = login_exc, logout_exc
        self.calls: list[str] = []

    def login(self, user: str, password: str) -> tuple[str, list[Any]]:
        self.calls.append("login")
        raise self.login_exc

    def logout(self) -> tuple[str, list[Any]]:
        self.calls.append("logout")
        if self.logout_exc is not None:
            raise self.logout_exc
        return "BYE", []

    def shutdown(self) -> None:
        self.calls.append("shutdown")


@pytest.mark.parametrize(
    ("login_exc", "raised"),
    [
        (imaplib.IMAP4.abort("socket error: EOF"), ImapConnectionLost),
        (ConnectionResetError(54, "reset by peer"), ImapConnectionLost),
        (TimeoutError("timed out"), ImapConnectionLost),
        (RuntimeError("unexpected"), RuntimeError),
    ],
)
def test_disconnect_during_login_releases_the_transport(
    login_exc: BaseException, raised: type[BaseException]
) -> None:
    client = _ProbeClient(login_exc)
    settings = ImapSettings(host="h", user="u", password="p")
    with pytest.raises(raised):
        ReadOnlyMailbox.open(settings, lambda _s: client)
    assert client.calls[0] == "login"
    assert "shutdown" in client.calls  # the caller never gets a mailbox to clean up


def test_rejected_login_still_releases_the_transport_when_logout_drops() -> None:
    client = _ProbeClient(imaplib.IMAP4.error("NO"), logout_exc=imaplib.IMAP4.abort("EOF"))
    with pytest.raises(ImapError, match="LOGIN failed"):
        ReadOnlyMailbox.open(ImapSettings(host="h", user="u", password="p"), lambda _s: client)
    assert client.calls == ["login", "logout", "shutdown"]


def test_server_dropping_the_connection_at_login_closes_the_socket(
    mail: FakeMailState, imap_settings: ImapSettings
) -> None:
    mail.drop_on_login = True
    clients: list[imaplib.IMAP4] = []

    def factory(settings: ImapSettings) -> imaplib.IMAP4:
        clients.append(plain_factory(settings))
        return clients[-1]

    with pytest.raises(ImapConnectionLost, match="LOGIN"):
        ReadOnlyMailbox.open(imap_settings, factory)
    assert any(c.split()[1:2] == ["LOGIN"] for c in mail.commands)
    assert clients[0].sock.fileno() == -1  # closed, not leaked


def test_tls_context_verifies_certificates() -> None:
    ctx = tls_context(ImapSettings(host="h", user="u", password="p"))
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True
    assert ctx.minimum_version >= ssl.TLSVersion.TLSv1_2


def test_tls_client_reads_over_tls(
    mail: FakeMailState, tls_server: FakeImapServer, tls_files: TlsFiles
) -> None:
    raw = eml("crimson_plain.eml")
    mail.folder("INBOX").add(raw)
    settings = ImapSettings(
        host="127.0.0.1", port=tls_server.port, user=mail.user, password=mail.password,
        ca_file=tls_files.ca, timeout=10,
    )  # fmt: skip
    client = tls_client(settings)
    assert isinstance(client, imaplib.IMAP4_SSL)
    client.logout()
    box = ReadOnlyMailbox.open(settings)  # default transport
    box.examine("INBOX")
    assert box.fetch(1) == raw
    box.logout()


def test_untrusted_certificate_is_refused_before_login(
    mail: FakeMailState, tls_server: FakeImapServer
) -> None:
    settings = ImapSettings(host="127.0.0.1", port=tls_server.port, user=mail.user,
                            password=mail.password, timeout=10)  # fmt: skip
    with pytest.raises(ImapConnectionLost, match="cannot connect"):
        ReadOnlyMailbox.open(settings)  # system trust store does not know the test CA
    assert not any("LOGIN" in c for c in mail.commands)


def test_plaintext_server_is_refused_by_default_transport(
    mail: FakeMailState, server: FakeImapServer
) -> None:
    settings = ImapSettings(host="127.0.0.1", port=server.port, user=mail.user,
                            password=mail.password, timeout=10)  # fmt: skip
    with pytest.raises(ImapConnectionLost):
        ReadOnlyMailbox.open(settings)
    assert not any("LOGIN" in c for c in mail.commands)
