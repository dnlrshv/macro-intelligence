"""Read-only IMAP access over TLS.

:class:`ReadOnlyMailbox` exposes the only operations the collector performs: LOGIN, EXAMINE
(the read-only form of SELECT), ``UID SEARCH`` and ``UID FETCH`` of ``RFC822.SIZE`` and then
``BODY.PEEK[]``, neither of which sets ``\\Seen``. It has no way to STORE flags, COPY, MOVE,
EXPUNGE, DELETE or CLOSE, and it never hands out the underlying client. A message whose
``RFC822.SIZE`` is over the size limit is refused before any of its bytes are requested.
"""

from __future__ import annotations

import imaplib
import logging
import re
import ssl
from collections.abc import Callable, Iterator
from typing import Any

from mi.collectors.email.settings import DEFAULT_MAX_MESSAGE_BYTES, ImapSettings, validate_folder

log = logging.getLogger(__name__)

FETCH_ITEMS = "(UID BODY.PEEK[])"
SIZE_ITEMS = "(UID RFC822.SIZE)"
# One token of a FETCH response line: a parenthesis, a quoted string or an atom. An atom keeps
# its section whole, spaces included: BODY[HEADER.FIELDS (FROM)].
_TOKEN_RE = re.compile(
    rb'\s*(?:(?P<paren>[()])|"(?P<quoted>(?:[^"\\]|\\.)*)"|(?P<atom>(?:[^\s()"\[{]|\[[^\]]*\])+))'
)
_QUOTED_PAIR_RE = re.compile(rb"\\(.)")
_OPEN, _CLOSE = object(), object()

ImapFactory = Callable[[ImapSettings], Any]


class ImapError(RuntimeError):
    """An IMAP operation failed."""


class ImapConnectionLost(ImapError):
    """The connection dropped; nothing more can be read in this run."""


class MessageTooLarge(ImapError):
    """A message is over ``max_message_bytes``; it is not collected."""


def tls_context(settings: ImapSettings) -> ssl.SSLContext:
    """Certificate- and hostname-verifying TLS 1.2+ context."""
    if settings.ca_file is not None:
        ctx = ssl.create_default_context(cafile=str(settings.ca_file))
    else:
        ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def tls_client(settings: ImapSettings) -> imaplib.IMAP4_SSL:
    """Connect with implicit TLS (IMAPS). There is deliberately no plaintext fallback."""
    return imaplib.IMAP4_SSL(
        settings.host, settings.port, ssl_context=tls_context(settings), timeout=settings.timeout
    )


def quote_mailbox(name: str) -> str:
    validate_folder(name)
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


class ReadOnlyMailbox:
    def __init__(self, client: Any, max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> None:
        self.__client = client
        self._max_message_bytes = max_message_bytes

    @classmethod
    def open(cls, settings: ImapSettings, factory: ImapFactory | None = None) -> ReadOnlyMailbox:
        try:
            client = (factory or tls_client)(settings)
        except (OSError, imaplib.IMAP4.error) as exc:
            raise ImapConnectionLost(
                f"cannot connect to IMAP server {settings.host}:{settings.port}: "
                f"{type(exc).__name__}: {exc}"
            ) from None
        mailbox = cls(client, settings.max_message_bytes)
        mailbox._login(settings.user, settings.password)
        return mailbox

    def _call(self, action: str, fn: Callable[..., tuple[str, list[Any]]], *args: Any) -> list[Any]:
        try:
            typ, data = fn(*args)
        except (OSError, imaplib.IMAP4.abort) as exc:
            raise ImapConnectionLost(f"IMAP {action}: connection lost ({exc})") from None
        except imaplib.IMAP4.error as exc:
            raise ImapError(f"IMAP {action} failed: {exc}") from None
        if typ != "OK":
            raise ImapError(f"IMAP {action} failed: {typ} {data!r}")
        return data

    def _login(self, user: str, password: str) -> None:
        try:
            typ, _ = self.__client.login(user, password)
        except (OSError, imaplib.IMAP4.abort):
            self._close_transport()
            raise ImapConnectionLost("IMAP LOGIN: connection lost") from None
        except imaplib.IMAP4.error:
            typ = "NO"
        except BaseException:
            self._close_transport()
            raise
        if typ != "OK":
            # The server's reply can echo the login name; it is not repeated here.
            self.logout()
            raise ImapError("IMAP LOGIN failed (check MI_IMAP_USER / MI_IMAP_PASSWORD)")

    def examine(self, folder: str) -> int:
        """Open ``folder`` read-only (EXAMINE) and return its UIDVALIDITY."""
        self._call("EXAMINE", self.__client.select, quote_mailbox(folder), True)
        code, data = self.__client.response("UIDVALIDITY")
        raw = data[0] if code == "UIDVALIDITY" and data else None
        if isinstance(raw, bytes) and raw.strip().isdigit() and int(raw) > 0:
            return int(raw)
        raise ImapError(f"IMAP EXAMINE {folder!r} returned no valid UIDVALIDITY")

    def uids_from(self, start_uid: int) -> list[int]:
        """UIDs >= ``start_uid`` in the examined folder, ascending.

        ``n:*`` always matches the highest UID even when it is below ``n``, so filter.
        """
        data = self._call("UID SEARCH", self.__client.uid, "SEARCH", "UID", f"{start_uid}:*")
        uids: set[int] = set()
        for chunk in data:
            if isinstance(chunk, bytes):
                uids.update(int(tok) for tok in chunk.split() if tok.isdigit())
        return sorted(u for u in uids if u >= start_uid)

    def fetch(self, uid: int) -> bytes | None:
        """Raw RFC 5322 bytes of message ``uid`` via ``BODY.PEEK[]``; None if it is gone.

        Its ``RFC822.SIZE`` is fetched first: :class:`MessageTooLarge` if it is over the limit,
        before any of its bytes are requested.
        """
        atts = self._fetch_atts(uid, SIZE_ITEMS)
        if atts is None:
            return None
        size = atts.get("RFC822.SIZE")
        if not (isinstance(size, str) and size.isdigit()):
            raise ImapError(f"IMAP UID FETCH {uid} returned no message size")
        self._check_size(uid, int(size))
        atts = self._fetch_atts(uid, FETCH_ITEMS)
        if atts is None:
            return None
        body = atts.get("BODY[]")
        if not isinstance(body, bytes):
            raise ImapError(f"IMAP UID FETCH {uid} returned no message body")
        self._check_size(uid, len(body))  # the server may have under-reported its size
        return body

    def _check_size(self, uid: int, size: int) -> None:
        if size > self._max_message_bytes:
            raise MessageTooLarge(
                f"IMAP UID FETCH {uid}: message is {size} bytes, over the "
                f"{self._max_message_bytes}-byte limit (MI_IMAP_MAX_MESSAGE_BYTES)"
            )

    def _fetch_atts(self, uid: int, items: str) -> dict[str, Any] | None:
        """The data items the server returned for message ``uid``; None if it is gone.

        A response belongs to ``uid`` by its ``UID`` item, which RFC 3501 lets the server put
        anywhere (some send it after the body), so every response is parsed whole first.
        Responses about other messages, such as flag updates, are ignored.
        """
        data = self._call("UID FETCH", self.__client.uid, "FETCH", str(uid), items)
        if all(item is None for item in data):
            return None
        try:
            responses = _fetch_responses(data)
        except (ValueError, RecursionError):
            raise ImapError(f"IMAP UID FETCH {uid} returned a malformed response") from None
        found: dict[str, Any] = {}
        for atts in responses:
            if atts.get("UID") == str(uid):
                found = atts | found  # the first response to carry an item wins
        return found

    def logout(self) -> None:
        try:
            self.__client.logout()
        except Exception as exc:  # dropped mid-LOGOUT: imaplib skips its own shutdown
            log.debug("IMAP LOGOUT failed: %s", type(exc).__name__)
            self._close_transport()

    def _close_transport(self) -> None:
        """Release the socket without talking to the server (the connection is unusable)."""
        try:
            self.__client.shutdown()
        except Exception as exc:  # already closed; nothing left to release
            log.debug("IMAP shutdown failed: %s", type(exc).__name__)


def _fetch_responses(data: list[Any]) -> list[dict[str, Any]]:
    """Each FETCH response in ``data``, as ``imaplib`` returns them, as {ITEM NAME: value}.

    ``imaplib`` splits a response at its literals: a ``(text up to {n}, literal)`` tuple per
    literal, then the rest of the line as bytes. Literals are taken whole and never scanned, so
    message content cannot pass for protocol data. Raises ValueError if a response is malformed.
    """
    responses: list[dict[str, Any]] = []
    tokens: list[object] = []
    for part in data:
        if isinstance(part, tuple) and len(part) == 2 and all(isinstance(p, bytes) for p in part):
            text, literal = part
            tokens += _tokens(text[: text.rindex(b"{")])
            tokens.append(literal)
        elif isinstance(part, bytes):
            tokens += _tokens(part)
            responses.append(_msg_atts(iter(tokens)))
            tokens = []
        elif part is not None:
            raise ValueError("unexpected FETCH data")
    if tokens:
        raise ValueError("FETCH response cut short after a literal")
    return responses


def _tokens(line: bytes) -> Iterator[object]:
    """Atoms (str), quoted strings (bytes) and parentheses of one piece of a response line."""
    pos, end = 0, len(line.rstrip())
    while pos < end:
        match = _TOKEN_RE.match(line, pos)
        if match is None:
            raise ValueError("unexpected character in a FETCH response")
        pos = match.end()
        if match["paren"]:
            yield _OPEN if match["paren"] == b"(" else _CLOSE
        elif match["quoted"] is not None:
            yield _QUOTED_PAIR_RE.sub(rb"\1", match["quoted"])
        else:
            yield match["atom"].decode("ascii", "replace")


def _value(tokens: Iterator[object]) -> Any:
    """The next value: an atom (str), a string (bytes), NIL (None) or a list of values."""
    token = next(tokens, None)
    if token is None:
        raise ValueError("FETCH response cut short")
    if token is _OPEN:
        items = []
        while (item := _value(tokens)) is not _CLOSE:
            items.append(item)
        return items
    if isinstance(token, str) and token.upper() == "NIL":
        return None
    return token


def _msg_atts(tokens: Iterator[object]) -> dict[str, Any]:
    """``seq (NAME value NAME value ...)`` as {NAME: value}."""
    seq, atts = _value(tokens), _value(tokens)
    if not (isinstance(seq, str) and seq.isdigit() and isinstance(atts, list)) or len(atts) % 2:
        raise ValueError("not a FETCH response")
    if next(tokens, None) is not None:
        raise ValueError("data after a FETCH response")
    names, values = atts[::2], atts[1::2]
    if not all(isinstance(name, str) for name in names):
        raise ValueError("FETCH data item without a name")
    return {name.upper(): value for name, value in zip(names, values, strict=True)}
