"""Identifier helpers: UUIDv7 keys and sha256 content ids."""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import BinaryIO

import uuid6

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def uuid7() -> uuid.UUID:
    """A time-ordered UUIDv7 as a plain :class:`uuid.UUID`."""
    return uuid.UUID(int=uuid6.uuid7().int)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """sha256 of the UTF-8 encoding of ``text`` (used for parsed-text hashes)."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_stream(stream: BinaryIO, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    while chunk := stream.read(chunk_size):
        digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: str) -> bool:
    return bool(SHA256_RE.match(value))
