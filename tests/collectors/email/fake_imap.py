"""A small in-process IMAP4rev1 server for collector tests (plain TCP or TLS).

It implements what ``imaplib`` needs for LOGIN / SELECT / EXAMINE / UID SEARCH / UID FETCH and,
so that tests can catch mailbox mutations, also STORE / COPY / MOVE / EXPUNGE / DELETE / CLOSE
with real effects on its state. Every command is recorded in ``commands``. A FETCH of
``BODY[]`` / ``RFC822`` / ``RFC822.TEXT`` (not ``BODY.PEEK[]`` or ``RFC822.SIZE``) sets ``\\Seen``
like a real server does. FETCH responses put ``UID`` first, or last with ``uid_last`` (RFC 3501
fixes no order); ``RFC822.SIZE`` is the true size unless ``reported_sizes`` claims another.
"""

from __future__ import annotations

import re
import shlex
import socketserver
import ssl
import threading
from dataclasses import dataclass, field
from typing import Any

_SEQ_ITEM_RE = re.compile(r"^(\d+|\*)(?::(\d+|\*))?$")
_BODY_ITEM_RE = re.compile(r"(?<![\w.])(?:BODY(?:\.PEEK)?\[\]|RFC822)(?![\w.])")
_SETS_SEEN_RE = re.compile(r"(?<![\w.])(?:BODY\[|RFC822(?:\.TEXT)?(?![\w.]))")


@dataclass
class FakeMessage:
    uid: int
    raw: bytes
    flags: set[str] = field(default_factory=set)


@dataclass
class FakeFolder:
    uidvalidity: int = 1
    messages: list[FakeMessage] = field(default_factory=list)
    next_uid: int = 1

    def add(self, raw: bytes, uid: int | None = None) -> int:
        uid = uid or self.next_uid
        self.next_uid = max(self.next_uid, uid + 1)
        self.messages.append(FakeMessage(uid=uid, raw=raw))
        self.messages.sort(key=lambda m: m.uid)
        return uid


@dataclass
class FakeMailState:
    user: str = "collector@example.org"
    password: str = "s3cr3t-Pa55word!"
    folders: dict[str, FakeFolder] = field(default_factory=lambda: {"INBOX": FakeFolder()})
    commands: list[str] = field(default_factory=list)
    fetch_fail_uids: set[int] = field(default_factory=set)
    vanished_uids: set[int] = field(default_factory=set)  # SEARCH lists them, FETCH finds none
    drop_on_login: bool = False  # close the connection instead of answering LOGIN
    uid_last: bool = False  # FETCH responses carry UID after the other items, e.g. after BODY[]
    reported_sizes: dict[int, int] = field(default_factory=dict)  # RFC822.SIZE claimed per UID
    lock: threading.Lock = field(default_factory=threading.Lock)

    def folder(self, name: str) -> FakeFolder:
        return self.folders.setdefault(name, FakeFolder())

    def verbs(self) -> list[str]:
        """Command names (``UID FETCH`` etc.) in order, without tags or arguments."""
        out = []
        for line in self.commands:
            parts = line.split()
            verb = parts[1].upper() if len(parts) > 1 else ""
            if verb == "UID" and len(parts) > 2:
                verb = f"UID {parts[2].upper()}"
            out.append(verb)
        return out

    def flags_snapshot(self) -> dict[tuple[str, int], frozenset[str]]:
        return {
            (name, m.uid): frozenset(m.flags)
            for name, f in self.folders.items()
            for m in f.messages
        }


def _uid_set(spec: str, uids: list[int]) -> set[int]:
    """Resolve an IMAP UID set (``1,3:5,7:*``); ``*`` is the highest UID present."""
    top = max(uids) if uids else 0
    wanted: set[int] = set()
    for item in spec.split(","):
        m = _SEQ_ITEM_RE.match(item)
        if not m:
            raise ValueError(item)
        lo = top if m.group(1) == "*" else int(m.group(1))
        hi = lo if m.group(2) is None else (top if m.group(2) == "*" else int(m.group(2)))
        lo, hi = min(lo, hi), max(lo, hi)
        wanted.update(u for u in uids if lo <= u <= hi)
    return wanted


class _Handler(socketserver.StreamRequestHandler):
    server: FakeImapServer

    def send(self, data: bytes | str) -> None:
        self.wfile.write(data.encode() if isinstance(data, str) else data)
        self.wfile.flush()

    def handle(self) -> None:
        state = self.server.state
        selected: FakeFolder | None = None
        readonly = True
        self.send("* OK [CAPABILITY IMAP4rev1] fake ready\r\n")
        while True:
            line = self.rfile.readline()
            if not line:
                return
            text = line.decode("utf-8", "replace").rstrip("\r\n")
            with state.lock:
                state.commands.append(text)
            try:
                tag, rest = text.split(" ", 1)
            except ValueError:
                self.send("* BAD missing command\r\n")
                continue
            parts = shlex.split(rest, posix=True)
            cmd = parts[0].upper()
            args = parts[1:]
            if cmd == "CAPABILITY":
                self.send(f"* CAPABILITY IMAP4rev1\r\n{tag} OK done\r\n")
            elif cmd == "NOOP":
                self.send(f"{tag} OK done\r\n")
            elif cmd == "LOGOUT":
                self.send(f"* BYE bye\r\n{tag} OK done\r\n")
                return
            elif cmd == "LOGIN":
                if state.drop_on_login:
                    return
                if args == [state.user, state.password]:
                    self.send(f"{tag} OK logged in\r\n")
                else:
                    self.send(f"{tag} NO [AUTHENTICATIONFAILED] bad login for {args[0]}\r\n")
            elif cmd in ("SELECT", "EXAMINE"):
                folder = state.folders.get(args[0]) if args else None
                if folder is None:
                    selected = None
                    self.send(f"{tag} NO no such mailbox\r\n")
                    continue
                selected, readonly = folder, cmd == "EXAMINE"
                mode = "READ-ONLY" if readonly else "READ-WRITE"
                self.send(
                    f"* {len(folder.messages)} EXISTS\r\n* 0 RECENT\r\n"
                    f"* FLAGS (\\Seen \\Deleted \\Flagged)\r\n"
                    f"* OK [UIDVALIDITY {folder.uidvalidity}] ok\r\n"
                    f"* OK [UIDNEXT {folder.next_uid}] ok\r\n"
                    f"{tag} OK [{mode}] {cmd} done\r\n"
                )
            elif cmd == "UID" and selected is not None and args:
                self._uid(tag, args[0].upper(), args[1:], selected, readonly)
            elif cmd == "EXPUNGE" and selected is not None:
                selected.messages = [m for m in selected.messages if "\\Deleted" not in m.flags]
                self.send(f"{tag} OK done\r\n")
            elif cmd == "CLOSE" and selected is not None:
                if not readonly:
                    selected.messages = [m for m in selected.messages if "\\Deleted" not in m.flags]
                selected = None
                self.send(f"{tag} OK done\r\n")
            elif cmd == "DELETE" and args:
                state.folders.pop(args[0], None)
                self.send(f"{tag} OK done\r\n")
            else:
                self.send(f"{tag} BAD unsupported\r\n")

    def _uid(self, tag: str, sub: str, args: list[str], folder: FakeFolder, readonly: bool) -> None:
        state = self.server.state
        uids = [m.uid for m in folder.messages]
        by_uid = {m.uid: (i + 1, m) for i, m in enumerate(folder.messages)}
        if sub == "SEARCH":
            spec = args[1] if args and args[0].upper() == "UID" else "1:*"
            found = sorted(_uid_set(spec, uids))
            self.send(
                f"* SEARCH {' '.join(map(str, found))}\r\n{tag} OK done\r\n".replace(" \r", "\r")
            )
        elif sub == "FETCH":
            items = " ".join(args[1:]).upper()
            body = _BODY_ITEM_RE.search(items)
            for uid in sorted(_uid_set(args[0], uids)):
                if uid in state.fetch_fail_uids:
                    self.send(f"{tag} NO fetch failed\r\n")
                    return
                if uid in state.vanished_uids:
                    continue
                seq, msg = by_uid[uid]
                if _SETS_SEEN_RE.search(items):
                    msg.flags.add("\\Seen")
                atts = [f"UID {uid}".encode()]
                if "RFC822.SIZE" in items:
                    atts.append(
                        f"RFC822.SIZE {state.reported_sizes.get(uid, len(msg.raw))}".encode()
                    )
                if body:
                    key = "RFC822" if body[0] == "RFC822" else "BODY[]"
                    atts.append(f"{key} {{{len(msg.raw)}}}\r\n".encode() + msg.raw)
                if state.uid_last:
                    atts.append(atts.pop(0))
                self.send(f"* {seq} FETCH (".encode() + b" ".join(atts) + b")\r\n")
            self.send(f"{tag} OK done\r\n")
        elif sub == "STORE":
            for uid in _uid_set(args[0], uids):
                flags = set(re.findall(r"\\\w+", " ".join(args[2:])))
                if args[1].upper().startswith("+"):
                    by_uid[uid][1].flags |= flags
                elif args[1].upper().startswith("-"):
                    by_uid[uid][1].flags -= flags
                else:
                    by_uid[uid][1].flags = flags
            self.send(f"{tag} OK done\r\n")
        elif sub in ("COPY", "MOVE"):
            target = state.folder(args[1])
            for uid in sorted(_uid_set(args[0], uids)):
                target.add(by_uid[uid][1].raw)
            if sub == "MOVE":
                moved = _uid_set(args[0], uids)
                folder.messages = [m for m in folder.messages if m.uid not in moved]
            self.send(f"{tag} OK done\r\n")
        elif sub == "EXPUNGE":
            folder.messages = [m for m in folder.messages if "\\Deleted" not in m.flags]
            self.send(f"{tag} OK done\r\n")
        else:
            self.send(f"{tag} BAD unsupported\r\n")


class FakeImapServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, state: FakeMailState, tls: ssl.SSLContext | None = None) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.state = state
        self.tls = tls
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    def get_request(self) -> tuple[Any, Any]:
        sock, addr = super().get_request()
        if self.tls is not None:
            sock = self.tls.wrap_socket(sock, server_side=True)
        return sock, addr

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # failed TLS handshakes are expected in some tests

    def __enter__(self) -> FakeImapServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()
        self.server_close()
