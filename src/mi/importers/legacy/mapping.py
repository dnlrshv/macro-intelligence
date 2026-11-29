"""Pure mapping from legacy records to ``documents`` / ``blobs`` / ``chunks`` values.

Nothing in here touches Postgres; the I/O it does is read-only access to the parsed
``article.json`` / ``article.md`` files (and raw blob sizes) under the archive root.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from mi.core.chunking import chunk_text
from mi.core.chunking import chunk_uuid as chunk_uuid
from mi.core.doc_time import (
    as_utc as _doc_as_utc,
)
from mi.core.doc_time import (
    normalize_timezone_name,
    parse_timestamp_with_provenance,
    provenance_from_aware_datetime,
)
from mi.core.ids import is_sha256, sha256_text
from mi.importers.legacy.reader import LegacyChunk, LegacyDocument, LegacySection

# Publication dates outside these bounds are rejected (the baseline found years 0001 and 2028).
MIN_PUBLISHED_AT = datetime(1990, 1, 1, tzinfo=UTC)
MAX_FUTURE = timedelta(days=2)

HIGH_CONFIDENCE = 0.9
MEDIUM_CONFIDENCE = 0.5
# The legacy collector records its own ``published_at`` with a fixed 0.8 (document_metadata.py).
COLLECTOR_PUBLISHED_AT_CONFIDENCE = 0.8

_NAMESPACE = "mi-legacy-import/v1"


# --- ids ---------------------------------------------------------------------------------


def deterministic_uuid(*parts: str) -> uuid.UUID:
    """A UUID derived from ``parts`` (same input, same id) carrying UUIDv7 version bits.

    The time field is not a timestamp: stable ids are what make re-imports idempotent.
    """
    digest = hashlib.sha256("\x1f".join((_NAMESPACE, *parts)).encode("utf-8")).digest()
    raw = bytearray(digest[:16])
    raw[6] = (raw[6] & 0x0F) | 0x70
    raw[8] = (raw[8] & 0x3F) | 0x80
    return uuid.UUID(bytes=bytes(raw))


def document_uuid(source_id: str, content_hash: str) -> uuid.UUID:
    return deterministic_uuid("document", source_id, content_hash)


# --- publication dates -------------------------------------------------------------------


def as_utc(value: datetime, *, default_tz: str | None = None) -> datetime:
    """Legacy DuckDB timestamps are naive and recorded in UTC unless ``default_tz`` is set."""
    return _doc_as_utc(value, default_tz=default_tz)


def confidence_label(score: float | None) -> str:
    """Map the legacy numeric ``publication_date_confidence`` onto the schema enum."""
    if score is None:
        return "medium"
    if score >= HIGH_CONFIDENCE:
        return "high"
    if score >= MEDIUM_CONFIDENCE:
        return "medium"
    return "low"


@dataclass(frozen=True)
class PublicationDecision:
    published_at: datetime | None
    confidence: str
    rejected: list[dict[str, str]] = field(default_factory=list)
    published_at_tz: str | None = None


def reject_reason(value: datetime, *, now: datetime, first_seen_at: datetime) -> str | None:
    """Why ``value`` cannot be a publication date, or None if it can.

    Beyond the 1990 / now+2 days bounds, the database also refuses a date more than two
    days after ``first_seen_at`` (``ck_documents_published_at_bounds``).
    """
    if value < MIN_PUBLISHED_AT:
        return "before_1990"
    if value > now + MAX_FUTURE:
        return "future"
    if value > first_seen_at + MAX_FUTURE:
        return "after_first_seen"
    return None


def decide_publication(
    candidates: list[tuple[str, datetime | None, float | None]],
    *,
    now: datetime,
    first_seen_at: datetime,
    default_tz: str | None = None,
) -> PublicationDecision:
    """Pick the publication date from ``(origin, value, score)`` candidates, best first.

    * the first candidate that passes the bounds wins, with confidence from its score;
    * if every candidate is rejected, the date falls back to ``first_seen_at`` (the
      collection time) with ``low`` confidence and the rejected values are reported;
    * with no candidate at all the date is unknown.
    """
    rejected: list[dict[str, str]] = []
    tz_override = normalize_timezone_name(default_tz) if default_tz else None
    for origin, raw_value, score in candidates:
        if raw_value is None:
            continue
        is_naive = raw_value.tzinfo is None or raw_value.tzinfo.utcoffset(raw_value) is None
        value = as_utc(raw_value, default_tz=tz_override if is_naive else None)
        reason = reject_reason(value, now=now, first_seen_at=first_seen_at)
        if reason is None:
            prov = (
                tz_override
                if (is_naive and tz_override)
                else provenance_from_aware_datetime(raw_value)
            )
            return PublicationDecision(value, confidence_label(score), rejected, prov)
        rejected.append({"origin": origin, "value": value.isoformat(), "reason": reason})
    if rejected:
        return PublicationDecision(first_seen_at, "low", rejected, "first_seen_fallback")
    return PublicationDecision(None, "unknown", [], None)


# --- paths -------------------------------------------------------------------------------

_MIME_BY_KIND = {
    "pdf": "application/pdf",
    "html": "text/html",
    "htm": "text/html",
    "txt": "text/plain",
    "text": "text/plain",
    "md": "text/markdown",
    "json": "application/json",
    "xml": "application/xml",
    "eml": "message/rfc822",
    "email": "message/rfc822",
}


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(path.expanduser()))


def _resolved_within(root: Path, path: Path, *, strict: bool = False) -> Path | None:
    """``path`` with every symlink resolved, if that lies inside ``root`` (resolved too).

    Lexical containment is not enough: a symlink under the root can lead anywhere. A path
    that cannot be resolved (a symlink loop, a NUL byte) lies nowhere, so callers treat it
    as unusable instead of failing. Unless ``strict``, the path need not exist (yet): the
    part of it that does is resolved.
    """
    try:
        try:
            # strict first: since Python 3.13 a lenient resolve() no longer reports a loop
            resolved = path.resolve(strict=True)
        except (FileNotFoundError, NotADirectoryError):
            if strict:
                return None
            resolved = path.resolve()
        inside = resolved.is_relative_to(_absolute(root).resolve())
    except (OSError, RuntimeError, ValueError):  # RuntimeError: a symlink loop on Python 3.12
        return None
    return resolved if inside else None


def _file_within(root: Path, path: Path) -> Path | None:
    """``path`` with every symlink resolved, if that is a regular file inside ``root``.

    Checked for each file, not just its directory: an ``article.json`` or a raw blob
    symlinked out of the archive must not bring an outside file into the database.
    """
    resolved = _resolved_within(root, path, strict=True)
    try:
        return resolved if resolved is not None and resolved.is_file() else None
    except OSError:  # unreadable
        return None


def raw_blob_path(archive_root: Path, local_path: str, content_hash: str) -> Path | None:
    """Where the raw blob lives under ``archive_root``, or None if nowhere inside it.

    ``local_path`` is relative to the raw root. Absolute or escaping paths (legacy hosts,
    other mount points, symlinks leading out of the root) fall back to the content-addressed
    layout ``aa/bb/<hash>``, which must not escape either. The blob need not exist.
    """
    root = _absolute(archive_root)
    relative = [Path(content_hash[:2], content_hash[2:4], content_hash)]
    if local_path and not Path(local_path).is_absolute():
        relative.insert(0, Path(local_path))
    for path in relative:
        candidate = Path(os.path.abspath(root / path))
        if candidate.is_relative_to(root) and _resolved_within(root, candidate) is not None:
            return candidate
    return None


def guess_mime(document_kind: str | None, local_path: str) -> str | None:
    if document_kind and document_kind.lower() in _MIME_BY_KIND:
        return _MIME_BY_KIND[document_kind.lower()]
    guessed, _ = mimetypes.guess_type(local_path)
    return guessed


def parsed_dir(archive_root: Path, parsed_uri: str | None, content_hash: str) -> Path | None:
    """Locate a parsed-output directory under ``archive_root``.

    ``parsed_uri`` is a ``file://`` URI on the legacy host; its ``parsed/<hash>/...`` tail is
    re-rooted at ``archive_root`` so it resolves wherever ARCHIVE is mounted now. A URI that
    cannot be used (malformed, leading out of the root, a symlink loop) gives None: the
    parsed files are then unreadable and the clone's sections are the fallback.
    """
    if not parsed_uri:
        return None
    try:
        parsed = urlparse(parsed_uri)
    except ValueError:  # e.g. an unbalanced "[" in the host part
        return None
    if parsed.scheme not in ("", "file"):
        return None
    path = Path(unquote(parsed.path) if parsed.scheme == "file" else parsed_uri)
    parts = path.parts
    root = _absolute(archive_root)
    for index, part in enumerate(parts):
        if part == "parsed" and index + 1 < len(parts) and parts[index + 1] == content_hash:
            tail = Path(*parts[index:])
            if ".." in tail.parts:
                return None
            candidate = root / tail
            break
    else:
        # a URI that is not in the legacy layout is only usable if it already lies in the root
        if not path.is_absolute() or ".." in path.parts or not path.exists():
            return None
        candidate = _absolute(path)
    # symlinks must not lead out of the archive either
    return candidate if _resolved_within(root, candidate) is not None else None


# --- parsed text -------------------------------------------------------------------------


def normalize_text(value: str) -> str:
    """The legacy parser's ``normalize_text`` (parsing/base.py)."""
    value = unicodedata.normalize("NFC", value)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", value)).strip()


def strip_nul(value: str) -> str:
    """Postgres text cannot hold NUL."""
    return value.replace("\x00", "")


@dataclass
class ParsedText:
    text: str
    source: str  # article.json | article.md | sections
    legacy_hash: str | None = None
    hash_matches: bool | None = None
    title: str | None = None
    language: str | None = None
    authors: list[str] = field(default_factory=list)
    publication_date: str | None = None
    paths: dict[str, str] = field(default_factory=dict)


def _dicts(value: Any) -> list[dict[str, Any]]:
    """The dict items of a JSON list; anything else in a parsed file is skipped, not fatal."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _clean_text_from_article(article: dict[str, Any], *, captions: bool) -> str:
    parts: list[str] = []
    for section in _dicts(article.get("sections")):
        heading = section.get("heading")
        if isinstance(heading, str) and heading.strip():
            parts.append(heading)
        for block in _dicts(section.get("blocks")):
            block_text = _str(block.get("text"))
            pieces = [block_text]
            caption = _str(block.get("caption"))
            if captions and caption and caption != block_text:
                pieces.append(caption)
            text = "\n".join(piece for piece in pieces if piece)
            if text:
                parts.append(text)
    return normalize_text("\n\n".join(parts))


def _has_text(text: str) -> bool:
    return bool(strip_nul(text).strip())


def read_parsed_text(
    directory: Path | None, *, archive_root: Path | None = None, require_text: bool = False
) -> ParsedText | None:
    """Read parsed text from ``directory`` (``article.json`` first, then ``article.md``).

    The text is rebuilt from ``article.json`` exactly as the legacy parser built
    ``clean_text``; the result is compared with the hash recorded next to it.
    Returns None when neither file is readable. A file whose real location (symlinks
    resolved) is outside ``archive_root`` (default: ``directory``) is not read at all. With
    ``require_text`` a file that yields no text (a valid ``article.json`` whose sections are
    all discarded, an empty ``article.md``) counts as unreadable, so the next source is tried.
    """
    if directory is None:
        return None
    root = directory if archive_root is None else archive_root
    json_path = directory / "article.json"
    md_path = directory / "article.md"
    paths = {
        "article_json": json_path.as_uri(),
        "article_md": md_path.as_uri(),
    }
    json_file = _file_within(root, json_path)
    if json_file is not None:
        try:
            article = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            article = None
        if isinstance(article, dict):
            legacy_hash = article.get("clean_text_hash")
            legacy_hash = legacy_hash if isinstance(legacy_hash, str) else None
            variants = [
                _clean_text_from_article(article, captions=True),
                _clean_text_from_article(article, captions=False),
            ]
            text = variants[0]
            matches: bool | None = None
            if legacy_hash:
                matches = False
                for variant in variants:
                    if sha256_text(variant) == legacy_hash:
                        text, matches = variant, True
                        break
            metadata = article.get("metadata") if isinstance(article.get("metadata"), dict) else {}
            authors = metadata.get("authors")
            if require_text and not _has_text(text):
                return _read_markdown(root, md_path, paths, require_text=True)
            return ParsedText(
                text=text,
                source="article.json",
                legacy_hash=legacy_hash,
                hash_matches=matches,
                title=article.get("title") if isinstance(article.get("title"), str) else None,
                language=metadata.get("language")
                if isinstance(metadata.get("language"), str)
                else None,
                authors=[str(a) for a in authors if str(a).strip()]
                if isinstance(authors, list)
                else [],
                publication_date=metadata.get("publication_date")
                if isinstance(metadata.get("publication_date"), str)
                else None,
                paths=paths,
            )
    return _read_markdown(root, md_path, paths, require_text=require_text)


def _read_markdown(
    root: Path, md_path: Path, paths: dict[str, str], *, require_text: bool
) -> ParsedText | None:
    md_file = _file_within(root, md_path)
    if md_file is None:
        return None
    try:
        text = md_file.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    if require_text and not _has_text(text):
        return None
    return ParsedText(text=text, source="article.md", paths=paths)


def text_from_sections(sections: list[LegacySection]) -> ParsedText | None:
    """Last resort: rebuild the text from the clone's ``research_doc_sections`` rows."""
    parts: list[str] = []
    for section in sorted(sections, key=lambda s: s.section_index):
        if section.heading:
            parts.append(section.heading)
        if section.text:
            parts.append(section.text)
    text = normalize_text("\n\n".join(parts))
    return ParsedText(text=text, source="sections") if _has_text(text) else None


# --- chunk offsets -----------------------------------------------------------------------


def locate_chunk(text: str, chunk: str, cursor: int = 0) -> tuple[int, int] | None:
    """Exact ``(start, end)`` of ``chunk`` inside ``text``, searching from ``cursor`` first.

    Tries the verbatim chunk, then its NFC form, then a whitespace-tolerant match (the
    returned span is still a span of ``text``). Returns None when it does not occur.
    """
    needle = chunk.strip()
    if not needle:
        return None
    for variant in dict.fromkeys((needle, unicodedata.normalize("NFC", needle))):
        for start in (text.find(variant, cursor), text.find(variant)):
            if start >= 0:
                return start, start + len(variant)
    tokens = unicodedata.normalize("NFC", needle).split()
    pattern = re.compile(r"\s+".join(re.escape(token) for token in tokens))
    match = pattern.search(text, cursor) or pattern.search(text)
    return (match.start(), match.end()) if match else None


@dataclass(frozen=True)
class MappedChunk:
    ord: int
    text: str
    char_start: int
    char_end: int


def map_chunks(text: str, chunks: list[LegacyChunk]) -> tuple[list[MappedChunk], int]:
    """Chunks with exact offsets into ``text`` plus the number that could not be located.

    The chunk text stored is the exact slice ``text[char_start:char_end]``.
    """
    mapped: list[MappedChunk] = []
    unlocated = 0
    cursor = 0
    for position, chunk in enumerate(sorted(chunks, key=lambda c: c.chunk_index)):
        span = locate_chunk(text, chunk.text, cursor)
        if span is None:
            unlocated += 1
            continue
        start, end = span
        mapped.append(MappedChunk(position, text[start:end], start, end))
        cursor = end
    return mapped, unlocated


# --- document ----------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """JSON-safe copy of ``value`` without NUL characters (jsonb rejects them)."""
    return json.loads(
        json.dumps(value, default=_json_default, ensure_ascii=False).replace("\\u0000", "")
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _http_url(*candidates: str | None) -> str | None:
    for candidate in candidates:
        if candidate and candidate.lower().startswith(("http://", "https://")):
            return candidate
    return None


def _authors(processed: dict[str, Any] | None, parsed: ParsedText | None) -> list[str]:
    if processed and processed.get("authors_json"):
        try:
            value = json.loads(processed["authors_json"])
        except ValueError:
            value = []
        if isinstance(value, list) and value:
            return [str(a) for a in value if str(a).strip()]
    return parsed.authors if parsed else []


@dataclass
class MappedDocument:
    legacy: LegacyDocument
    id: uuid.UUID
    row: dict[str, Any]  # documents columns except source_id (resolved at write time)
    blob: dict[str, Any] | None
    chunks: list[MappedChunk]
    manages_chunks: bool  # True when this run has text and owns the chunk set
    fingerprint: str
    text_state: str
    rejected_dates: int
    chunks_unlocated: int


def _digest(*values: str | None) -> str:
    """Short stable digest of text values (their content, not just their length)."""
    return hashlib.sha256(
        "\x1f".join(v if v is not None else "\x00" for v in values).encode()
    ).hexdigest()


def fingerprint(
    doc: LegacyDocument,
    *,
    archive_root: Path,
    parsed: ParsedText | None = None,
    blob: dict[str, Any] | None = None,
    source_language: str | None = None,
    salt: str = "",
) -> str:
    """Digest of everything the mapping reads: the clone record, its section and chunk
    contents, and what it found under ``archive_root`` (the parsed text and the raw blob).

    A re-import skips a document whose fingerprint is unchanged, so every input that can
    change the stored row or chunks has to be in here by content. That includes the blob
    as mapped: one whose size only becomes known when its file appears must then be linked.
    """
    payload = {
        "doc": [
            doc.source_id,
            doc.content_hash,
            doc.local_path,
            doc.size_bytes,
            doc.document_kind,
            doc.title,
            doc.provider_document_id,
            doc.source_url,
            doc.published_at,
            doc.collected_at,
            doc.first_collected_at,
            doc.updated_at,
            doc.raw_metadata,
        ],
        "processed": doc.processed,
        "sections": [
            (s.section_id, s.section_index, _digest(s.heading, s.text)) for s in doc.sections
        ],
        "chunks": [(c.chunk_id, c.chunk_index, _digest(c.text), c.updated_at) for c in doc.chunks],
        "parsed": (
            [
                parsed.source,
                _digest(parsed.text),
                parsed.legacy_hash,
                parsed.hash_matches,
                parsed.title,
                parsed.language,
                parsed.authors,
                parsed.publication_date,
            ]
            if parsed
            else None
        ),
        "blob": blob,
        "root": str(archive_root),
        "source_language": source_language,
        "salt": salt,
        "schema": 4,
    }
    encoded = json.dumps(payload, default=_json_default, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _raw_meta_timestamp(
    raw_metadata: dict[str, Any], keys: tuple[str, ...], *, default_tz: str | None = None
) -> datetime | None:
    if not isinstance(raw_metadata, dict):
        return None
    for key in keys:
        val = raw_metadata.get(key)
        if val is not None and not isinstance(val, bool):
            parsed = parse_timestamp_with_provenance(val, default_tz=default_tz)
            if parsed is not None and parsed.value >= MIN_PUBLISHED_AT:
                return parsed.value
    for nested_key in ("forward_origin", "fwd_from", "forward_from"):
        if nested_key in keys:
            nested = raw_metadata.get(nested_key)
            if isinstance(nested, dict):
                for k in ("date", "forward_origin_at", "forward_date", "published_at"):
                    val = nested.get(k)
                    if val is not None and not isinstance(val, bool):
                        parsed = parse_timestamp_with_provenance(val, default_tz=default_tz)
                        if parsed is not None and parsed.value >= MIN_PUBLISHED_AT:
                            return parsed.value
    return None


def map_document(
    doc: LegacyDocument,
    *,
    archive_root: Path,
    now: datetime,
    source_language: str | None = None,
    source_timezone: str | None = None,
    salt: str = "",
) -> MappedDocument:
    processed = doc.processed
    firsts = [
        value
        for value in (
            doc.first_collected_at,
            processed.get("first_collected_at") if processed else None,
        )
        if value is not None
    ]
    first_seen = as_utc(min(firsts) if firsts else doc.collected_at, default_tz=source_timezone)

    # parsed text: article.json / article.md under the archive root, else sections
    directory = parsed_dir(
        archive_root, processed.get("parsed_uri") if processed else None, doc.content_hash
    )
    parsed = read_parsed_text(directory, archive_root=archive_root, require_text=True)
    if parsed is None and processed is not None:
        parsed = text_from_sections(doc.sections)
    expects_text = processed is not None and bool(processed.get("parsed_uri"))
    text_state = "loaded" if parsed else ("missing" if expects_text else "none")

    clean_text = strip_nul(parsed.text) if parsed else None
    text_sha = sha256_text(clean_text) if clean_text else None
    if not clean_text:
        clean_text = None

    # publication date, best candidate first
    score = processed.get("publication_date_confidence") if processed else None
    candidates: list[tuple[str, datetime | None, float | None]] = []
    if processed:
        candidates.append(
            ("research_doc_documents.publication_date", processed.get("publication_date"), score)
        )
        candidates.append(
            (
                "research_doc_documents.published_at",
                processed.get("published_at"),
                COLLECTOR_PUBLISHED_AT_CONFIDENCE,
            )
        )
    candidates.append(
        ("research_documents.published_at", doc.published_at, COLLECTOR_PUBLISHED_AT_CONFIDENCE)
    )
    decision = decide_publication(
        candidates, now=now, first_seen_at=first_seen, default_tz=source_timezone
    )
    edited_at = _raw_meta_timestamp(
        doc.raw_metadata, ("edited_at", "edit_date"), default_tz=source_timezone
    )
    forward_origin_at = _raw_meta_timestamp(
        doc.raw_metadata,
        (
            "forward_origin_at",
            "forward_date",
            "forwarded_at",
            "fwd_date",
            "forward_origin",
            "fwd_from",
            "forward_from",
        ),
        default_tz=source_timezone,
    )

    # blob (referenced by URI, never copied), only at a path whose symlinks stay in the root
    blob_path = (
        raw_blob_path(archive_root, doc.local_path, doc.content_hash)
        if is_sha256(doc.content_hash)
        else None
    )
    blob: dict[str, Any] | None = None
    if blob_path is not None:
        size = doc.size_bytes
        if size is None:
            # the size of the file itself: never of one outside the root, nor of a directory
            blob_file = _file_within(archive_root, blob_path)
            try:
                size = blob_file.stat().st_size if blob_file is not None else None
            except OSError:
                size = None
        if size is not None and size >= 0:
            blob = {
                "sha256": doc.content_hash,
                "uri": blob_path.as_uri(),
                "size_bytes": int(size),
                "mime": guess_mime(doc.document_kind, doc.local_path),
            }

    manages_chunks = bool(clean_text) and doc.is_primary
    mapped_chunks: list[MappedChunk] = []
    unlocated = 0
    if manages_chunks and clean_text:
        if doc.chunks:
            mapped_chunks, unlocated = map_chunks(clean_text, doc.chunks)
        else:
            mapped_chunks = [
                MappedChunk(c.ord, c.text, c.char_start, c.char_end) for c in chunk_text(clean_text)
            ]

    # a secondary observation (same blob, another source) keeps the title its source gave it
    titles = [(processed or {}).get("title"), doc.title]
    if not doc.is_primary:
        titles.reverse()
    title = next((t for t in titles if t), None) or (parsed.title if parsed else None)
    language = (
        (processed or {}).get("language")
        or (parsed.language if parsed else None)
        or source_language
    )
    doc_id = document_uuid(doc.source_id, doc.content_hash)
    print_fp = fingerprint(
        doc,
        archive_root=archive_root,
        parsed=parsed,
        blob=blob,
        source_language=source_language,
        salt=salt,
    )

    legacy_meta: dict[str, Any] = {
        "source_id": doc.source_id,
        "content_hash": doc.content_hash,
        "local_path": doc.local_path,
        "document_kind": doc.document_kind,
        "provider_document_id": doc.provider_document_id,
        "collected_at": doc.collected_at,
        "first_collected_at": doc.first_collected_at,
        "raw_metadata": doc.raw_metadata,
        "primary_observation": doc.is_primary,
        "blob_linked": blob is not None,
        "text_state": text_state,
        "text_source": parsed.source if parsed else None,
        "clean_text_hash_legacy": parsed.legacy_hash if parsed else None,
        "clean_text_hash_match": parsed.hash_matches if parsed else None,
        "parsed_paths": parsed.paths if parsed else {},
        "published_at_raw": {
            "published_at": doc.published_at,
            "publication_date": processed.get("publication_date") if processed else None,
            "publication_date_confidence": score,
        },
        "published_at_rejected": decision.rejected,
        "chunks": {
            "legacy": len(doc.chunks),
            "imported": len(mapped_chunks),
            "unlocated": unlocated,
        },
        "fingerprint": print_fp,
    }
    if processed:
        legacy_meta.update(
            document_id=processed.get("document_id"),
            status=processed.get("status"),
            source_tier=processed.get("source_tier"),
            document_type=processed.get("document_type"),
            availability_quality=processed.get("availability_quality"),
            observed_source_ids=processed.get("observed_source_ids_json"),
            parsed_uri=processed.get("parsed_uri"),
            summary=processed.get("summary"),
        )

    row: dict[str, Any] = {
        "id": doc_id,
        "blob_sha": blob["sha256"] if blob else None,
        "url": _http_url(
            doc.source_url,
            processed.get("source_uri") if processed else None,
            processed.get("canonical_uri") if processed else None,
        ),
        "title": strip_nul(title) if title else None,
        "lang": language,
        "authors": [strip_nul(a) for a in _authors(processed, parsed)],
        "doc_type": (processed or {}).get("document_type"),
        "published_at": decision.published_at,
        "published_at_confidence": decision.confidence,
        "published_at_tz": decision.published_at_tz,
        "first_seen_at": first_seen,
        "ingested_at": now,
        # Upstream discovery is provenance; MI cannot retrieve this text before ingestion.
        "available_at": now,
        "edited_at": edited_at,
        "forward_origin_at": forward_origin_at,
        "content_version": 1,
        "text_sha256": text_sha,
        "clean_text": clean_text,
        "backfill": True,
        "meta": {"legacy": _jsonable(legacy_meta)},
    }
    return MappedDocument(
        legacy=doc,
        id=doc_id,
        row=row,
        blob=blob,
        chunks=mapped_chunks,
        manages_chunks=manages_chunks,
        fingerprint=print_fp,
        text_state=text_state,
        rejected_dates=len(decision.rejected),
        chunks_unlocated=unlocated,
    )
