"""Import the JSONL research archives (Sponsr, Telegram) of the legacy trading-bot.

Record layouts and normalisation follow ``trading-bot/scripts/import_research_archive_jsonl.py``:

    sponsr    id, date, updated_at, title, available, html, url, [level_id, tags, views, ...]
    telegram  id, date, views, text   (url = https://t.me/<channel>/<id>; <channel> comes from
              the registered source url https://t.me/s/<channel>)

The source is always the registered ``--source`` slug; nothing in a record can select another
source. Archive content is untrusted: Telegram text is HTML-escaped, Sponsr HTML is stored as
document content and never executed.

Storage. Each post is rendered to a deterministic HTML page, stored content-addressed under
``<data root>/blobs/sha256/<aa>/<sha256>.html`` (data-root guard, atomic write, never
rewritten when the file is already there) with a ``blobs`` row, and a ``documents`` row holds
the parsed text and metadata.

Idempotency. A post is identified by (source, post id), kept in ``documents.meta['external_id']``
(per-source advisory lock; no schema change). Its content hash is the sha256 of the rendered
blob, i.e. of title and body. Re-importing identical content touches nothing. When the hash of
an existing post changes, the document is updated in place (same id, new blob, text and title)
and the superseded blob/text hashes are appended to ``meta['revisions']``; old blobs stay.
If one file repeats a post id, records apply in file order.
"""

from __future__ import annotations

import html
import json
import os
import tempfile
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlsplit

from sqlalchemy import Engine, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster
from mi.core.doc_time import (
    append_revision,
    build_revision_entry,
    parse_timestamp_with_provenance,
    resolve_publisher_timezone,
)
from mi.core.doc_time import (
    parse_utc as parse_utc,
)
from mi.core.guard import data_dir
from mi.core.ids import sha256_bytes, sha256_text
from mi.core.settings import Settings
from mi.db.events import record_event
from mi.db.models import (
    Blob,
    Document,
    Institution,
    LicenseClass,
    PublishedAtConfidence,
    Source,
)
from mi.ops.window import heavy

FORMATS = ("sponsr", "telegram")
TITLE_MAX_CHARS = 200
ACTOR = "mi.importers.custom"
_TELEGRAM_PREVIEW_PREFIX = "/s/"
_PUBLISHED_AT_MIN = datetime(1900, 1, 1, tzinfo=UTC)
_PUBLISHED_AT_SLACK = timedelta(days=2)  # documents.published_at_bounds
_MAX_REVISIONS = 50


class ImportSourceError(RuntimeError):
    """The requested source is unknown, or cannot be imported with this importer."""


# --- registry of the custom sources ------------------------------------------------------


@dataclass(frozen=True)
class KnownInstitution:
    slug: str
    name: str
    kind: str
    country: str | None = None
    url: str | None = None


@dataclass(frozen=True)
class KnownSource:
    slug: str
    name: str
    url: str
    source_type: str
    fmt: str
    license_class: LicenseClass
    language: str
    authors: tuple[str, ...]
    institution: KnownInstitution
    tier: int = 3
    my_pick: bool = False
    anchor: bool = False  # anchor sources always get tier/my_pick re-applied on seeding
    type_tags: tuple[str, ...] = ()
    region_tags: tuple[str, ...] = ()
    notes: str | None = None


KNOWN_SOURCES: dict[str, KnownSource] = {
    s.slug: s
    for s in (
        KnownSource(
            slug="crimsonanalytics",
            name="Crimson Analytics (Sponsr)",
            url="https://sponsr.ru/crimsonanalytics/",
            source_type="web",
            fmt="sponsr",
            license_class=LicenseClass.PREMIUM,
            language="ru",
            authors=("Crimson Analytics",),
            institution=KnownInstitution(
                slug="crimson-analytics",
                name="Crimson Analytics",
                kind="independent_research",
                country="RU",
                url="https://sponsr.ru/crimsonanalytics/",
            ),
            tier=1,
            my_pick=True,
            anchor=True,
            type_tags=("analysis", "paywall"),
            region_tags=("RU",),
            notes="Anchor source (docs/01): tier 1, my pick. Paid content: citations and short excerpts only.",
        ),
        KnownSource(
            slug="tg_profitking",
            name="@ProfitKing (Telegram)",
            url="https://t.me/s/ProfitKing",
            source_type="telegram",
            fmt="telegram",
            license_class=LicenseClass.PUBLIC,
            language="ru",
            authors=("Роман Дмитриев",),
            institution=KnownInstitution(
                slug="profitking",
                name="ProfitKing",
                kind="independent_research",
                country="RU",
                url="https://t.me/ProfitKing",
            ),
            type_tags=("technical_analysis", "public_channel"),
            region_tags=("RU",),
        ),
    )
}


def _source_config(known: KnownSource) -> dict[str, Any]:
    return {
        "jsonl_format": known.fmt,
        "language": known.language,
        "authors": list(known.authors),
    }


def seed_known_sources(session: Session, slugs: list[str] | None = None) -> list[Source]:
    """Create the custom sources and their institutions if missing; returns the sources.

    Existing rows are only completed (missing institution/config keys); anchor sources get
    ``tier`` and ``my_pick`` re-applied. Never touches rows outside ``KNOWN_SOURCES``.
    """
    sources = []
    for slug in slugs if slugs is not None else sorted(KNOWN_SOURCES):
        known = KNOWN_SOURCES[slug]
        inst = session.scalar(select(Institution).where(Institution.slug == known.institution.slug))
        if inst is None:
            inst = Institution(
                slug=known.institution.slug,
                name=known.institution.name,
                kind=known.institution.kind,
                country=known.institution.country,
                url=known.institution.url,
            )
            session.add(inst)
            session.flush()
        src = session.scalar(select(Source).where(Source.slug == slug))
        if src is None:
            src = Source(
                slug=slug,
                name=known.name,
                url=known.url,
                source_type=known.source_type,
                license_class=known.license_class,
                region_tags=list(known.region_tags),
                asset_tags=[],
                type_tags=list(known.type_tags),
                tier=known.tier,
                my_pick=known.my_pick,
                institution_id=inst.id,
                config=_source_config(known),
                notes=known.notes,
            )
            session.add(src)
        else:
            if src.institution_id is None:
                src.institution_id = inst.id
            config = {**_source_config(known), **(src.config or {})}
            if config != src.config:
                src.config = config
            if known.anchor:
                src.tier, src.my_pick = known.tier, known.my_pick
        session.flush()
        sources.append(src)
    return sources


# --- parsing ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchivePost:
    """One importable post, normalised from an archive record."""

    post_id: str
    published_at: datetime
    title: str
    body_html: str
    clean_text: str
    source_url: str
    metadata: dict[str, Any] = field(default_factory=dict)
    published_at_tz: str | None = "naive_utc"
    published_at_date_only: bool = False
    first_seen_at: datetime | None = None
    edited_at: datetime | None = None
    forward_origin_at: datetime | None = None


@dataclass(frozen=True)
class SourceContext:
    slug: str
    fmt: str
    url: str | None
    language: str | None
    authors: list[str]
    telegram_channel: str | None = None
    default_tz: str | None = None


def _parse_optional_ts(value: object, default_tz: str | None) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    parsed = parse_timestamp_with_provenance(value, default_tz=default_tz)
    if parsed is None or parsed.value < _PUBLISHED_AT_MIN:
        return None
    return parsed.value


def _extract_forward_origin_at(record: dict[str, Any], default_tz: str | None) -> datetime | None:
    for key in ("forward_origin_at", "forward_date", "forwarded_at", "fwd_date"):
        ts = _parse_optional_ts(record.get(key), default_tz)
        if ts is not None:
            return ts
    for nested_key in ("forward_origin", "fwd_from", "forward_from"):
        nested = record.get(nested_key)
        if isinstance(nested, dict):
            for k in ("date", "forward_origin_at", "forward_date", "published_at"):
                ts = _parse_optional_ts(nested.get(k), default_tz)
                if ts is not None:
                    return ts
    return None


def _extract_edited_at(
    record: dict[str, Any], published_at: datetime, default_tz: str | None
) -> datetime | None:
    for key in ("edited_at", "edit_date"):
        ts = _parse_optional_ts(record.get(key), default_tz)
        if ts is not None:
            return ts
    updated_ts = _parse_optional_ts(record.get("updated_at"), default_tz)
    if updated_ts is not None and updated_ts > published_at:
        return updated_ts
    return None


def _extract_first_seen_at(record: dict[str, Any], default_tz: str | None) -> datetime | None:
    for key in ("first_seen_at", "first_collected_at", "collected_at"):
        ts = _parse_optional_ts(record.get(key), default_tz)
        if ts is not None:
            return ts
    return None


def telegram_channel(source_url: str | None) -> str:
    parts = urlsplit(source_url or "")
    path = parts.path
    if parts.hostname != "t.me" or not path.startswith(_TELEGRAM_PREVIEW_PREFIX):
        raise ImportSourceError(f"source url {source_url!r} is not a https://t.me/s/<channel> page")
    channel = path.removeprefix(_TELEGRAM_PREVIEW_PREFIX).strip("/")
    if not channel or "/" in channel:
        raise ImportSourceError(f"source url {source_url!r} does not name a single channel")
    return channel


class _TextExtractor(HTMLParser):
    _SKIP: ClassVar[frozenset[str]] = frozenset({"script", "style", "head", "title"})
    _BREAK: ClassVar[frozenset[str]] = frozenset(
        [
            "p",
            "div",
            "br",
            "li",
            "ul",
            "ol",
            "tr",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "blockquote",
            "pre",
            "table",
            "section",
            "article",
            "hr",
        ]
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in self._BREAK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(body: str) -> str:
    """Plain text of an HTML fragment: tags, scripts and styles dropped, blank lines removed."""
    parser = _TextExtractor()
    parser.feed(body)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


def _same_site(url: str, source_url: str | None) -> bool:
    got, want = urlsplit(url), urlsplit(source_url or "")

    def host(h: str | None) -> str:
        return (h or "").lower().removeprefix("www.")

    return (
        got.scheme in ("http", "https")
        and bool(host(want.hostname))
        and (host(got.hostname) == host(want.hostname))
    )


def sponsr_post(record: dict[str, Any], ctx: SourceContext) -> ArchivePost | None:
    """Sponsr post; ``None`` for unavailable (paywalled for the exporter) or empty posts."""
    body = record.get("html") or ""
    if not isinstance(body, str):
        raise TypeError("html must be a string")
    if not record.get("available") or not body.strip():
        return None
    post_id = str(record["id"]).strip()
    if not post_id:
        raise ValueError("empty id")
    parsed_pub = parse_timestamp_with_provenance(record["date"], default_tz=ctx.default_tz)
    if parsed_pub is None:
        raise ValueError(f"invalid date: {record.get('date')!r}")
    return ArchivePost(
        post_id=post_id,
        published_at=parsed_pub.value,
        title=str(record.get("title") or "").strip(),
        body_html=body,
        clean_text=html_to_text(body),
        source_url=str(record["url"]).strip(),
        metadata={
            "original_updated_at": record.get("updated_at"),
            "level_id": record.get("level_id"),
            "tags": record.get("tags"),
            "views": record.get("views"),
            "content_type": record.get("content_type"),
        },
        published_at_tz=parsed_pub.tz_provenance,
        published_at_date_only=parsed_pub.date_only,
        first_seen_at=_extract_first_seen_at(record, ctx.default_tz),
        edited_at=_extract_edited_at(record, parsed_pub.value, ctx.default_tz),
    )


def telegram_post(record: dict[str, Any], ctx: SourceContext) -> ArchivePost | None:
    """Telegram post; ``None`` for image-only posts (no text)."""
    text_value = str(record.get("text") or "").strip()
    if not text_value:
        return None
    post_id = str(int(record["id"]))
    lines = [line.strip() for line in text_value.splitlines() if line.strip()]
    parsed_pub = parse_timestamp_with_provenance(record["date"], default_tz=ctx.default_tz)
    if parsed_pub is None:
        raise ValueError(f"invalid date: {record.get('date')!r}")
    forward_origin_at = _extract_forward_origin_at(record, ctx.default_tz)
    meta: dict[str, Any] = {"views": record.get("views")}
    for fwd_key in ("forward_from", "forward_origin", "fwd_from"):
        if record.get(fwd_key) is not None:
            meta[fwd_key] = record.get(fwd_key)
    return ArchivePost(
        post_id=post_id,
        published_at=parsed_pub.value,
        title=lines[0][:TITLE_MAX_CHARS],
        body_html="\n".join(f"<p>{html.escape(line)}</p>" for line in lines),
        clean_text="\n".join(lines),
        source_url=f"https://t.me/{ctx.telegram_channel}/{post_id}",
        metadata=meta,
        published_at_tz=parsed_pub.tz_provenance,
        published_at_date_only=parsed_pub.date_only,
        first_seen_at=_extract_first_seen_at(record, ctx.default_tz),
        edited_at=_extract_edited_at(record, parsed_pub.value, ctx.default_tz),
        forward_origin_at=forward_origin_at,
    )


_ADAPTERS: dict[str, Callable[[dict[str, Any], SourceContext], ArchivePost | None]] = {
    "sponsr": sponsr_post,
    "telegram": telegram_post,
}


def render_html(post: ArchivePost, language: str | None) -> bytes:
    """Deterministic minimal HTML page; its sha256 is the post's content hash."""
    lang = f' lang="{html.escape(language)}"' if language else ""
    return (
        f'<!DOCTYPE html>\n<html{lang}>\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(post.title)}</title>\n</head>\n<body>\n<article>\n"
        f"{post.body_html}\n</article>\n</body>\n</html>\n"
    ).encode()


def read_posts(path: Path, ctx: SourceContext, counts: dict[str, int]) -> Iterator[ArchivePost]:
    """Yield importable posts. Blank lines are ignored; malformed lines and empty or
    unavailable posts are counted and skipped."""
    adapter = _ADAPTERS[ctx.fmt]
    with path.open("rb") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            counts["seen"] += 1
            try:
                record = json.loads(raw.decode("utf-8"))
                if not isinstance(record, dict):
                    raise TypeError("record is not a JSON object")
                post = adapter(record, ctx)
            except (KeyError, TypeError, ValueError, OverflowError):
                counts["invalid"] += 1
                continue
            if post is None:
                counts["empty"] += 1
                continue
            if ctx.fmt == "sponsr" and not _same_site(post.source_url, ctx.url):
                counts["rejected"] += 1
                continue
            yield post


# --- storage ---------------------------------------------------------------------------


def blob_relpath(sha256: str) -> str:
    return f"blobs/sha256/{sha256[:2]}/{sha256}.html"


def write_blob(root: Path, sha256: str, data: bytes) -> bool:
    """Store ``data`` at its content address under ``root``; False if already present.

    An existing file only counts as present when its bytes hash to ``sha256``; a corrupt or
    truncated file at the address is atomically replaced.
    """
    rel = Path(blob_relpath(sha256))
    # ``root`` itself may be a symlink (the guard accepts that); everything below it may not.
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ImportSourceError(f"blob path component {str(current)!r} is a symlink")
    target = root / rel
    if (
        target.is_file()
        and target.stat().st_size == len(data)
        and sha256_bytes(target.read_bytes()) == sha256
    ):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.parent.resolve().is_relative_to(root.resolve()):
        raise ImportSourceError(f"blob path {str(target)!r} escapes the data root")
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return True


# --- import ----------------------------------------------------------------------------


def _context(source: Source) -> SourceContext:
    config = source.config or {}
    fmt = config.get("jsonl_format")
    if fmt not in FORMATS:
        raise ImportSourceError(
            f"source {source.slug!r} has no supported JSONL format "
            f"(config.jsonl_format={fmt!r}; supported: {', '.join(FORMATS)})"
        )
    authors = [str(a) for a in config.get("authors") or []]
    return SourceContext(
        slug=source.slug,
        fmt=fmt,
        url=source.url,
        language=config.get("language"),
        authors=authors,
        telegram_channel=telegram_channel(source.url) if fmt == "telegram" else None,
        default_tz=resolve_publisher_timezone(source.slug, config),
    )


def _published(
    post: ArchivePost, now: datetime, first_seen_at: datetime
) -> tuple[datetime | None, PublishedAtConfidence, str | None]:
    """Publication time, confidence, and tz provenance, or none when outside bounds."""
    upper_bound = min(now, first_seen_at) + _PUBLISHED_AT_SLACK
    if _PUBLISHED_AT_MIN <= post.published_at <= upper_bound:
        confidence = (
            PublishedAtConfidence.MEDIUM
            if post.published_at_date_only
            else PublishedAtConfidence.HIGH
        )
        return post.published_at, confidence, post.published_at_tz
    return None, PublishedAtConfidence.UNKNOWN, None


def _doc_meta(post: ArchivePost, fmt: str, provenance: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "external_id": post.post_id,
        "format": fmt,
        "published_at_raw": post.published_at.isoformat(),
        **{k: v for k, v in post.metadata.items() if v is not None},
        "archive_import": provenance,
    }
    if post.published_at_date_only:
        meta["published_at_date_only"] = True
    return meta


@heavy
def import_jsonl(
    engine: Engine,
    settings: Settings,
    path: Path,
    source_slug: str,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Import ``path`` into the registered source ``source_slug``; returns a summary.

    Raises :class:`ImportSourceError` (unknown/unsupported source or unreadable input) and
    ``DataRootError`` (unsafe data root) before anything is written.
    """
    started = now or datetime.now(UTC)
    path = Path(path)
    if not path.is_file():
        raise ImportSourceError(f"input file not found: {str(path)!r}")
    if source_slug not in KNOWN_SOURCES:
        with Session(engine) as probe:
            if probe.scalar(select(Source.id).where(Source.slug == source_slug)) is None:
                raise ImportSourceError(
                    f"unknown source {source_slug!r}; known custom sources: "
                    f"{', '.join(sorted(KNOWN_SOURCES))}"
                )
    blob_root = data_dir("blobs", settings=settings).parent  # guard check; writes go under it
    counts = dict.fromkeys(
        ("seen", "invalid", "empty", "rejected", "new", "updated", "unchanged", "blobs_written"), 0
    )
    run_id = uuid.uuid4().hex
    provenance = {"input_file": path.name, "run_id": run_id, "imported_at": started.isoformat()}

    with Session(engine) as session, session.begin():
        if source_slug in KNOWN_SOURCES:
            seed_known_sources(session, [source_slug])
        source = session.scalar(select(Source).where(Source.slug == source_slug))
        assert source is not None
        ctx = _context(source)
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
            {"k": f"mi.import.jsonl:{source.id}"},
        )
        existing: dict[str, Document] = {
            doc.meta["external_id"]: doc
            for doc in session.scalars(
                select(Document).where(
                    Document.source_id == source.id, Document.meta.has_key("external_id")
                )
            )
        }
        for post in read_posts(path, ctx, counts):
            data = render_html(post, ctx.language)
            blob_sha = sha256_bytes(data)
            doc = existing.get(post.post_id)
            if doc is not None and doc.blob_sha == blob_sha:
                counts["unchanged"] += 1
                continue
            if write_blob(blob_root, blob_sha, data):
                counts["blobs_written"] += 1
            session.execute(
                pg_insert(Blob)
                .values(
                    sha256=blob_sha,
                    uri=blob_relpath(blob_sha),
                    size_bytes=len(data),
                    mime="text/html",
                )
                .on_conflict_do_nothing(index_elements=["sha256"])
            )
            first_seen_at = (
                post.first_seen_at
                if (
                    post.first_seen_at is not None
                    and _PUBLISHED_AT_MIN <= post.first_seen_at <= started + _PUBLISHED_AT_SLACK
                )
                else (doc.first_seen_at if doc is not None else started)
            )
            published_at, confidence, published_at_tz = _published(post, started, first_seen_at)
            story_cluster_id = assign_story_cluster(
                session,
                title=post.title or None,
                clean_text=post.clean_text,
                published_at=published_at,
                forward_origin_at=post.forward_origin_at,
                first_seen_at=first_seen_at,
                ingested_at=started,
                blob_sha=blob_sha,
                exclude_doc_id=doc.id if doc is not None else None,
            )
            fields: dict[str, Any] = {
                "blob_sha": blob_sha,
                "url": post.source_url,
                "title": post.title or None,
                "lang": ctx.language,
                "authors": ctx.authors,
                "doc_type": "post",
                "published_at": published_at,
                "published_at_confidence": confidence,
                "published_at_tz": published_at_tz,
                "edited_at": post.edited_at,
                "forward_origin_at": post.forward_origin_at,
                "text_sha256": sha256_text(post.clean_text),
                "clean_text": post.clean_text,
                "story_cluster_id": story_cluster_id,
                "backfill": True,
            }
            meta = _doc_meta(post, ctx.fmt, provenance)
            if doc is None:
                doc = Document(
                    source_id=source.id,
                    first_seen_at=first_seen_at,
                    ingested_at=started,
                    available_at=started,
                    content_version=1,
                    meta=meta,
                    **fields,
                )
                session.add(doc)
                session.flush()
                sync_document_chunks(session, doc.id, post.clean_text)
                existing[post.post_id] = doc
                counts["new"] += 1
            else:
                prev_version = int(doc.content_version or 1)
                meta["revisions"] = append_revision(
                    doc.meta.get("revisions"),
                    build_revision_entry(
                        version=prev_version,
                        blob_sha=doc.blob_sha,
                        text_sha256=doc.text_sha256,
                        superseded_at=started,
                        published_at=doc.published_at,
                        edited_at=doc.edited_at,
                        ingested_at=doc.ingested_at,
                    ),
                    max_revisions=_MAX_REVISIONS,
                )
                for key, value in fields.items():
                    setattr(doc, key, value)
                doc.edited_at = post.edited_at or started
                doc.ingested_at = started
                doc.available_at = started
                doc.content_version = prev_version + 1
                doc.meta = meta
                session.flush()
                sync_document_chunks(session, doc.id, post.clean_text)
                counts["updated"] += 1
        session.flush()
        record_event(
            session,
            "import.jsonl",
            entity_type="source",
            entity_id=source.id,
            actor=ACTOR,
            payload={"source": source.slug, **provenance, **counts},
        )
        summary = {"source": source.slug, "format": ctx.fmt, "run_id": run_id, **counts}
    return summary
