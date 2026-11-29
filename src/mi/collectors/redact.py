"""Strip credentials from URLs and error text before they are logged, persisted or printed.

Collector errors end up in logs, ``source_coverage.last_error``, job errors and CLI output. Two
things in them can carry secrets:

* URLs: ``https://user:password@host/`` userinfo, and query (or query-like fragment) parameters
  named like credentials (``?token=...``, ``?api_key=...``, ``#access_token=...``), whatever the
  host is written as (names, IPv4, bracketed IPv6 literals).
* Library exception text: Playwright appends a "Call log" listing every request header it sent
  (``cookie: ...``, ``authorization: ...``); other clients echo header lines too.

:func:`describe_error` is how a library exception is turned into collector error text: only its
first line, never the call log, with :func:`redact_text` applied.

Database errors carry data rather than credentials: SQLAlchemy's text lists the statement's bound
parameters (a document's text among them, a premium article's too) and Postgres repeats the
failing row or the rejected value. :func:`failure_detail` reduces them to their class and driver
diagnostics, and :func:`traceback_frames` logs where a failure happened without any exception text.
"""

from __future__ import annotations

import re
import traceback
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy.exc import SQLAlchemyError, StatementError

REDACTED = "[redacted]"
MAX_DESCRIBED_CHARS = 300
# Query parameter names whose values are credentials (compared lowercased, ``-`` as ``_``).
SENSITIVE_QUERY_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth",
        "client_secret",
        "id_token",
        "key",
        "password",
        "passwd",
        "pwd",
        "refresh_token",
        "secret",
        "session",
        "sessionid",
        "sig",
        "signature",
        "token",
        "x_amz_credential",
        "x_amz_security_token",
        "x_amz_signature",
    }
)
# Header names whose values are credentials.
SENSITIVE_HEADERS = (
    "cookie",
    "set-cookie",
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "x-auth-token",
    "x-csrf-token",
    "x-xsrf-token",
)

# scheme://, optional userinfo, then a bracketed IPv6 literal or a plain host, then the rest
_URL_RE = re.compile(
    r"\b[a-zA-Z][a-zA-Z0-9+.\-]*://"
    r"(?:[^\s'\"<>()\[\]{}/?#@]*@)?"
    r"(?:\[[0-9A-Za-z:.%]+\]|[^\s'\"<>()\[\]{}/?#@]+)"
    r"[^\s'\"<>(){}]*"
)
_USERINFO_RE = re.compile(r"\b([a-zA-Z][a-zA-Z0-9+.\-]*://)[^\s/?#@'\"<>]*@")
_HEADER_LINE_RE = re.compile(
    r"(?i)\b(" + "|".join(re.escape(h) for h in SENSITIVE_HEADERS) + r")(\s*[:=]\s*)[^\r\n]*"
)
# Where library errors start dumping request details (Playwright's call log, its log banners).
_CALL_LOG_MARKERS = ("call log:", "=========================== logs")


def redact_url(url: str) -> str:
    """``url`` without userinfo and with credential-like query values replaced."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return _USERINFO_RE.sub(rf"\1{REDACTED}@", url)
    netloc = parts.netloc
    if "@" in netloc:
        netloc = f"{REDACTED}@{netloc.rpartition('@')[2]}"
    query = _redact_pairs(parts.query)
    fragment = _redact_pairs(parts.fragment) if "=" in parts.fragment else parts.fragment
    if netloc == parts.netloc and query == parts.query and fragment == parts.fragment:
        return url
    return urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def _redact_pairs(query: str) -> str:
    """``query`` with credential-like parameter values replaced (unchanged otherwise)."""
    if not query:
        return query
    pairs = parse_qsl(query, keep_blank_values=True)
    if not any(_sensitive_key(k) for k, _ in pairs):
        return query
    return urlencode([(k, REDACTED if _sensitive_key(k) else v) for k, v in pairs], safe="[]")


def _sensitive_key(key: str) -> bool:
    return key.strip().lower().replace("-", "_") in SENSITIVE_QUERY_KEYS


def redact_text(text: str, secrets: Iterable[str] = ()) -> str:
    """``text`` with URL credentials, credential header values and the given ``secrets``
    (e.g. configured header values) replaced by ``[redacted]``."""
    out = _URL_RE.sub(lambda m: redact_url(m.group(0)), text)
    out = _USERINFO_RE.sub(rf"\1{REDACTED}@", out)  # URLs the pattern above did not delimit
    out = _HEADER_LINE_RE.sub(rf"\1\2{REDACTED}", out)
    for secret in secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, REDACTED)
    return out


def describe_error(exc: BaseException, secrets: Iterable[str] = ()) -> str:
    """A one-line, credential-free description of a library exception."""
    message = str(exc)
    lowered = message.lower()
    for marker in _CALL_LOG_MARKERS:
        index = lowered.find(marker)
        if index != -1:
            message = message[:index]
            lowered = lowered[:index]
    first = next((line.strip() for line in message.splitlines() if line.strip()), "")
    text = f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    return redact_text(text, secrets)[:MAX_DESCRIBED_CHARS]


def driver_diagnostics(orig: BaseException) -> list[str]:
    """Class, SQLSTATE and named table/column/constraint of a database driver error; never its
    message (Postgres quotes values in it: the failing row, the rejected input)."""
    parts = [f"{type(orig).__module__}.{type(orig).__name__}"]
    if sqlstate := getattr(orig, "sqlstate", None):
        parts.append(f"SQLSTATE {sqlstate}")
    diag = getattr(orig, "diag", None)
    for kind in ("table", "column", "constraint"):
        if value := getattr(diag, f"{kind}_name", None):
            parts.append(f"{kind} {value}")
    return parts


def failure_detail(exc: BaseException, secrets: Iterable[str] = ()) -> str:
    """A collector failure for logs and results, without any data its text may quote.

    A database error is named by its class and :func:`driver_diagnostics` only, never its text
    (the statement, its bound parameters, the row or value Postgres quotes); any other SQLAlchemy
    error by its class (e.g. ``PendingRollbackError`` repeats the original error's text, bound
    parameters included). Anything else is :func:`describe_error`."""
    name = type(exc).__name__
    if isinstance(exc, StatementError):  # every DBAPIError too
        orig = exc.orig
        return f"{name} ({', '.join(driver_diagnostics(orig))})" if orig is not None else name
    if _is_driver_error(exc):
        return f"{name} ({', '.join(driver_diagnostics(exc))})"
    if isinstance(exc, SQLAlchemyError):
        return name
    return describe_error(exc, secrets)


def _is_driver_error(exc: BaseException) -> bool:
    try:
        import psycopg
    except ImportError:  # pragma: no cover - the database driver is a dependency
        return False
    return isinstance(exc, psycopg.Error)


def traceback_frames(exc: BaseException) -> str:
    """Where ``exc`` was raised: its traceback's frames only (file, line, code), never its text,
    the text of the exceptions it was raised from, or any locals."""
    frames = "".join(traceback.format_tb(exc.__traceback__))
    return f"Traceback (most recent call last):\n{frames}".rstrip()
