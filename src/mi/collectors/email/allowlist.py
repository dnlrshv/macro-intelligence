"""Sender allowlist: which ``From`` addresses are collected, and how they are attributed.

Only mail from a listed sender becomes a document; everything else is skipped. Format::

    senders:
      research@db.com:               # exact address (case-insensitive)
        source: db-research          # sources.slug; created (source_type=email) if missing
        source_name: Deutsche Bank Research   # optional, used when creating the source
        institution: deutsche-bank   # optional institutions slug or name
        author: Jim Reid             # optional; or ``authors: [..]``
        license_class: premium       # optional, used when creating the source
      "@crimsonanalytics.com":       # every address at exactly this domain ("*@..." also works)
        source: crimson

An exact address wins over its domain entry. Subdomains do not match a domain entry.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from email.utils import parseaddr
from pathlib import Path
from typing import Any

import yaml

from mi.collectors.safepaths import UnsafePathError, read_text_nofollow
from mi.db.models import LicenseClass

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
ADDRESS_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
DOMAIN_RE = re.compile(r"^@[^@\s]+\.[^@\s]+$")
RULE_KEYS = {"source", "source_name", "institution", "author", "authors", "license_class"}


class AllowlistError(ValueError):
    """The allowlist file is missing or malformed."""


@dataclass(frozen=True)
class SenderRule:
    pattern: str  # "user@domain" or "@domain"
    source: str
    source_name: str | None = None
    institution: str | None = None
    authors: tuple[str, ...] = ()
    license_class: LicenseClass = LicenseClass.UNKNOWN


@dataclass(frozen=True)
class SenderAllowlist:
    rules: Mapping[str, SenderRule]

    def match(self, address: str) -> SenderRule | None:
        """The rule for a bare address or a ``From`` header value, else ``None``."""
        addr = parseaddr(address)[1].strip().lower()
        if not ADDRESS_RE.match(addr):
            return None
        return self.rules.get(addr) or self.rules.get("@" + addr.rsplit("@", 1)[1])


def _pattern(key: object) -> str:
    if not isinstance(key, str):
        raise AllowlistError(f"sender key {key!r} must be a string")
    pattern = key.strip().lower()
    if pattern.startswith("*@"):
        pattern = pattern[1:]
    if not (ADDRESS_RE.match(pattern) or DOMAIN_RE.match(pattern)):
        raise AllowlistError(f"sender {key!r} is neither an address nor '@domain'")
    return pattern


def _opt_str(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise AllowlistError(f"{where} must be a non-empty string")
    return value.strip()


def _rule(pattern: str, spec: Any) -> SenderRule:
    if not isinstance(spec, Mapping):
        raise AllowlistError(f"sender {pattern!r}: expected a mapping with at least 'source'")
    unknown = set(spec) - RULE_KEYS
    if unknown:
        raise AllowlistError(f"sender {pattern!r}: unknown keys {sorted(map(str, unknown))}")
    source = _opt_str(spec.get("source"), f"sender {pattern!r}: source")
    if source is None or not SLUG_RE.match(source):
        raise AllowlistError(f"sender {pattern!r}: 'source' must be a lowercase slug")
    if "author" in spec and "authors" in spec:
        raise AllowlistError(f"sender {pattern!r}: use 'author' or 'authors', not both")
    raw_authors = spec.get("authors", [spec["author"]] if "author" in spec else [])
    if not isinstance(raw_authors, list):
        raise AllowlistError(f"sender {pattern!r}: 'authors' must be a list")
    authors = tuple(_opt_str(a, f"sender {pattern!r}: author") or "" for a in raw_authors)
    try:
        license_class = LicenseClass(spec.get("license_class", LicenseClass.UNKNOWN.value))
    except ValueError as exc:
        raise AllowlistError(f"sender {pattern!r}: invalid license_class") from exc
    return SenderRule(
        pattern=pattern,
        source=source,
        source_name=_opt_str(spec.get("source_name"), f"sender {pattern!r}: source_name"),
        institution=_opt_str(spec.get("institution"), f"sender {pattern!r}: institution"),
        authors=authors,
        license_class=license_class,
    )


def parse_allowlist(data: Any) -> SenderAllowlist:
    if not isinstance(data, Mapping) or not isinstance(data.get("senders"), Mapping):
        raise AllowlistError("allowlist must be a mapping with a 'senders' mapping")
    rules: dict[str, SenderRule] = {}
    for key, spec in data["senders"].items():
        pattern = _pattern(key)
        if pattern in rules:
            raise AllowlistError(f"sender {key!r} is listed twice")
        rules[pattern] = _rule(pattern, spec)
    if not rules:
        raise AllowlistError("allowlist has no senders")
    return SenderAllowlist(rules=rules)


def load_allowlist(path: str | Path, *, data_root: Path | None = None) -> SenderAllowlist:
    try:
        text = (
            read_text_nofollow(data_root, Path(path))
            if data_root is not None
            else Path(path).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, UnsafePathError) as exc:
        raise AllowlistError(
            "cannot read sender allowlist: unsafe path or invalid UTF-8 file"
        ) from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise AllowlistError(f"sender allowlist {str(path)!r} is not valid YAML") from exc
    return parse_allowlist(data)
