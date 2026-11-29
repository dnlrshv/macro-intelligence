"""API key files under ``<MI_DATA_ROOT>/secrets/`` and secret redaction (Q9b).

One file per provider, e.g. ``secrets/openai-api-key``: a regular 0600 file, never a symlink,
read only by the provider that needs it (same pattern as ``secrets/telegram-token``). Keys are
never accepted from TOML, rendered plists, ``mi-ops.env`` or the environment, and every text
that reaches a log, a raw log, an exception or the database passes through :func:`redact`.
"""

from __future__ import annotations

import json
import os
import re
import stat
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mi.llm.sandbox import data_root, read_private
from mi.llm.types import NotConfigured, SandboxError
from mi.llm.validate import normalize_reply_text

SECRETS_DIR = "secrets"
REDACTED = "[REDACTED]"
_KEY_FILE_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")
# Well-known key shapes, redacted even when the key was never loaded in this process.
# Each shape starts at a token boundary and must contain a digit, so ordinary words in document
# text ("task-force-committee-members", "bearer shareholders") are never mangled in the log.
_TOKEN_START = r"(?<![A-Za-z0-9_\-])"
_HAS_DIGIT = r"(?=[A-Za-z0-9._\-]*[0-9])"
_KEY_PATTERNS = (
    re.compile(_TOKEN_START + r"sk-ant-" + _HAS_DIGIT + r"[A-Za-z0-9_\-]{8,}"),
    re.compile(
        _TOKEN_START + r"sk-(?:proj-|svcacct-|admin-)?" + _HAS_DIGIT + r"[A-Za-z0-9_\-]{16,}"
    ),
    re.compile(r"(?i)(\bbearer\s+)" + _HAS_DIGIT + r"[A-Za-z0-9._\-]{12,}"),
    re.compile(r"(?i)(x-api-key[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._\-]{12,}"),
)
_loaded: set[str] = set()
_lock = threading.Lock()


def key_relpath(key_file: str) -> str:
    """``secrets/<key_file>``; ``key_file`` is a bare file name such as ``openai-api-key``."""
    if not _KEY_FILE_RE.fullmatch(key_file or ""):
        raise NotConfigured(f"invalid API key file name {key_file!r}: a bare name under secrets/")
    return f"{SECRETS_DIR}/{key_file}"


def load_api_key(key_file: str, root: Path | None = None) -> str:
    """Read ``<MI_DATA_ROOT>/secrets/<key_file>``. Raises NotConfigured when absent or unsafe."""
    root = root or data_root()
    relpath = key_relpath(key_file)
    try:
        text = read_private(root, relpath)
    except (SandboxError, OSError) as exc:  # a symlink, a directory or another non-file
        raise NotConfigured(f"API key file {relpath} is not a plain file: {exc}") from exc
    if text is None:
        raise NotConfigured(f"API key file {relpath} is missing under MI_DATA_ROOT")
    mode = stat.S_IMODE(os.lstat(root / relpath).st_mode)
    if mode & 0o077:
        raise NotConfigured(f"API key file {relpath} must be mode 0600, is {mode:04o}")
    key = text.strip()
    if not key:
        raise NotConfigured(f"API key file {relpath} is empty")
    with _lock:
        _loaded.add(key)
    return key


def safe_metadata(value: Any) -> str | None:
    """A provider's metadata about a reply (the model that served it, the provider's id of it,
    why it stopped) as MI records, settles and replays it: text that is not blank, with lone
    surrogates (which neither the call log nor PostgreSQL can encode) replaced by U+FFFD as in a
    reply's text, then redacted (which also replaces NUL). Anything else (a JSON object, list,
    number or boolean) is unknown (None), like metadata the provider did not send; so is blank
    text, which cannot name the model an annotation was made by.

    Checked where a reply is parsed, and again where an archived value enters a typed column
    (the call index, a ledger settlement or release), so a record archived before the check can
    stop neither its own replay nor its account's recovery."""
    if not isinstance(value, str) or not value.strip():
        return None
    return redact(normalize_reply_text(value))


def redact(value: Any) -> Any:
    """Return ``value`` with every loaded key and key-shaped token replaced by ``[REDACTED]``.

    Strings, and strings nested in mappings/lists/tuples, are redacted; other values pass through.
    The recursive walk is bounded: a container nested more than ``_MAX_NESTING`` levels deep is
    redacted the same way without recursion and kept as its JSON text (:func:`_as_text`).
    Redaction never raises on deep input (a provider body can decode thousands of levels deep),
    and its result is shallow enough for any recursive walk after it.
    """
    return _redact_value(value, 0)


def _redact_value(value: Any, level: int) -> Any:
    if isinstance(value, str):
        return _redact_text(value, level=level)
    if isinstance(value, Mapping | list | tuple):
        if level >= _MAX_NESTING:
            return _as_text(value)
        if isinstance(value, Mapping):
            # Keys too: a provider can echo a secret as a JSON object key.
            return {
                (_redact_text(k, level=level + 1) if isinstance(k, str) else k): (
                    REDACTED if _secret_field(k) else _redact_value(v, level + 1)
                )
                for k, v in value.items()
            }
        return [_redact_value(v, level + 1) for v in value]
    return value


def _secret_field(name: Any) -> bool:
    return isinstance(name, str) and name.lower() in {
        "authorization",
        "x-api-key",
        "api_key",
        "api-key",
        "openai-api-key",
    }


_JSON_START = ("{", "[", '"')
_MAX_JSON_DEPTH = 4
# How many containers deep the recursive redaction walk descends, counted across JSON texts
# nested in strings. Replies, call records and their schemas are far shallower; a deeper value is
# redacted without recursion and kept as JSON text instead, so a body nested thousands of levels
# deep cannot exhaust the stack (RecursionError) while the outcome of a paid call is noted,
# archived and settled.
_MAX_NESTING = 64
_UNENCODABLE = f"[REDACTED: a value nested over {_MAX_NESTING} levels deep that is not JSON]"
_escaped_key_patterns: dict[str, re.Pattern[str]] = {}


def _escaped_key_pattern(key: str) -> re.Pattern[str]:
    """``key`` with every character optionally written as a JSON escape (\\uXXXX, \\/), at
    one to three backslash levels (JSON nested in JSON), so an echoed key cannot hide."""
    pattern = _escaped_key_patterns.get(key)
    if pattern is None:
        parts = []
        for ch in key:
            alternatives = [re.escape(ch), rf"\\{{1,3}}u{ord(ch):04x}"]
            if ch == "/":
                alternatives.append(r"\\{1,3}/")
            elif ch == '"':
                alternatives.append(r'\\{1,3}"')
            elif ch == "\\":
                alternatives.append(r"\\{1,8}")  # \\ (and nested \\\\) spell one backslash
            parts.append("(?:" + "|".join(alternatives) + ")")
        pattern = re.compile("".join(parts), re.IGNORECASE)
        _escaped_key_patterns[key] = pattern
    return pattern


class _Pairs(list):  # type: ignore[type-arg]
    """A decoded JSON object as its (key, value) pairs: duplicate keys are kept, so a secret in
    an overwritten member is still seen."""


def _redact_text(text: str, depth: int = 0, level: int = 0) -> str:
    """Redact ``text`` without changing what it means.

    Every text gets the plain pass (loaded keys and key-shaped tokens, loaded keys also in
    JSON-escaped spellings). JSON text is additionally decoded (duplicate keys kept), redacted
    value by value (strings that are JSON themselves too) and re-encoded when that finds
    something, so escapes cannot hide a key and a valid reply stays valid JSON. JSON nested
    deeper than the walk descends (``_MAX_NESTING`` levels, from ``level``) is redacted without
    recursion and re-encoded instead (:func:`_as_text`).
    """
    stripped = text.lstrip()
    if depth < _MAX_JSON_DEPTH and stripped[:1] in _JSON_START and len(stripped) > 1:
        try:
            decoded = json.loads(text, object_pairs_hook=_Pairs)
        except (json.JSONDecodeError, ValueError, RecursionError):
            decoded = None
        if isinstance(decoded, list | str):
            if _nested_deeper(decoded, _MAX_NESTING - level):
                return _as_text(decoded, depth + 1)
            try:
                redacted = _redact_json(decoded, depth + 1, level)
                if redacted != decoded:
                    return json.dumps(_plain_json(redacted), ensure_ascii=False)
            except RecursionError:  # bounded above; only a stack already near its limit
                pass
    return _redact_escaped(_redact_plain(text))


def _nested_deeper(value: Any, limit: int) -> bool:
    """Whether decoded JSON ``value`` holds a container ``limit`` or more levels below its top
    (the top is level 0). Checked without recursion."""
    pending = [(value, 0)]
    while pending:
        node, level = pending.pop()
        if isinstance(node, list):  # an array, or an object's _Pairs
            if level >= limit:
                return True
            children = [v for _, v in node] if isinstance(node, _Pairs) else node
            pending.extend((child, level + 1) for child in children)
    return False


def _as_text(value: Any, depth: int = 0) -> str:
    """``value``, a container nested too deep for the recursive walk, redacted value by value
    without recursion (:func:`_walked`) and encoded as JSON text (in C). A value that cannot be
    encoded (e.g. one that contains itself) is withheld whole."""
    try:
        return json.dumps(_walked(value, depth), ensure_ascii=False, default=str)
    except (ValueError, TypeError, RecursionError):
        return _UNENCODABLE


def _walked(value: Any, depth: int) -> Any:
    """``value`` (decoded JSON, ``_Pairs`` included, or mappings and sequences) redacted as the
    recursive walk redacts it: strings and keys redacted, secret fields blanked, an object's last
    duplicate key kept. It is copied with an explicit stack instead of recursion. A container
    met again is copied once, so a value that contains itself stays cyclic (json.dumps then
    refuses it) instead of looping."""
    copies: dict[int, Any] = {}
    pending: list[tuple[Any, Any]] = []

    def copy(node: Any) -> Any:
        if isinstance(node, str):
            return _redact_text(node, depth, _MAX_NESTING)
        if not isinstance(node, Mapping | list | tuple):
            return node
        if id(node) not in copies:
            copies[id(node)] = {} if isinstance(node, Mapping | _Pairs) else []
            pending.append((node, copies[id(node)]))
        return copies[id(node)]

    top = copy(value)
    while pending:
        node, target = pending.pop()
        if isinstance(target, dict):
            for k, v in node if isinstance(node, _Pairs) else node.items():
                key = _redact_text(k, depth, _MAX_NESTING) if isinstance(k, str) else k
                target[key] = REDACTED if _secret_field(k) else copy(v)
        else:
            target.extend(copy(v) for v in node)
    return top


def _redact_escaped(text: str) -> str:
    if "\\" in text:
        with _lock:
            loaded = sorted(_loaded, key=len, reverse=True)
        for key in loaded:
            if key:
                text = _escaped_key_pattern(key).sub(REDACTED, text)
    return text


def _redact_json(value: Any, depth: int, level: int) -> Any:
    """``value`` (decoded JSON at ``level``; :func:`_redact_text` checked its nesting first)
    redacted value by value."""
    if isinstance(value, str):
        return _redact_text(value, depth, level)
    if isinstance(value, _Pairs):
        return _Pairs(
            [
                (
                    _redact_text(k, depth, level + 1),
                    REDACTED if _secret_field(k) else _redact_json(v, depth, level + 1),
                )
                for k, v in value
            ]
        )
    if isinstance(value, list):
        return [_redact_json(v, depth, level + 1) for v in value]
    return value


def _plain_json(value: Any) -> Any:
    """Pairs back to dicts for re-encoding (the last duplicate wins, as in json.loads)."""
    if isinstance(value, _Pairs):
        return {k: _plain_json(v) for k, v in value}
    if isinstance(value, list):
        return [_plain_json(v) for v in value]
    return value


def _redact_plain(text: str) -> str:
    # NUL cannot be stored in PostgreSQL text/JSONB: every redacted (persisted) value drops it.
    text = text.replace("\x00", "\ufffd")
    with _lock:
        loaded = sorted(_loaded, key=len, reverse=True)
    for key in loaded:
        if key and key in text:
            text = text.replace(key, REDACTED)
    for pattern in _KEY_PATTERNS:
        text = pattern.sub(
            lambda m: (m.group(1) if m.re.groups else "") + REDACTED,
            text,
        )
    return text
