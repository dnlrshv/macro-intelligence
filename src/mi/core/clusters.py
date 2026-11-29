"""Cross-source story clustering: normalized title + near-duplicate text fingerprint in a time window.

Every source/document sighting stays as its own row in ``documents``. ``story_cluster_id`` groups
reposts across sources (e.g. TASS, RIA, Interfax, Telegram channels) within a configurable time
window so downstream grading and dataset export operate per story without losing sighting provenance.
"""

from __future__ import annotations

import hashlib
import html
import re
import threading
import unicodedata
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Connection, case, func, or_, select
from sqlalchemy.orm import Session

from mi.core.doc_time import as_utc
from mi.db.models import Document

DEFAULT_CLUSTER_WINDOW = timedelta(hours=48)
_BUCKET_SECONDS = int(timedelta(hours=24).total_seconds())
_SKETCH_SIZE = 48
_MAX_DB_CANDIDATES = 250
_FINGERPRINT_CACHE_MAX = 10_000  # ~7 KB per fingerprint; working set is <=250 per window
_FINGERPRINT_CACHE: OrderedDict[tuple[uuid.UUID, str | None, str, str | None], StoryFingerprint] = (
    OrderedDict()
)
_FINGERPRINT_CACHE_LOCK = threading.Lock()

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|t\.me/\S+", re.IGNORECASE)
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_]{3,}")
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:подписывайтесь\s+на|читайте\s+нас\s+в|источник:|source:|фото:|photo:).*$",
    re.IGNORECASE | re.MULTILINE,
)
_LEAD_PREFIX_RE = re.compile(
    r"^(?:\s*(?:\[[^\]]{1,24}\]|⚡+|🔔+|❗️+|🔥+|"
    r"(?:молния|срочно|эксклюзив|обновлено|breaking|update|upd|urgent|"
    r"тасс|риа\s+новости|риа|интерфакс|рбк|коммерсантъ?|ведомости|reuters|bloomberg)"
    r"\s*[:\-—|]))+\s*",
    re.IGNORECASE,
)
_TAIL_ATTRIBUTION_RE = re.compile(
    r"(?:\s*(?:[-—|]\s*(?:тасс|риа\s+новости|риа|интерфакс|рбк|коммерсантъ?|ведомости|"
    r"reuters|bloomberg|прайм|1prime|finmarket|smart-?lab)|"
    r"\((?:[^()]*\b(?:copy|repost|копия|репост)\b[^()]*|тасс|риа\s+новости|интерфакс|рбк|reuters|bloomberg)\)))\s*$",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-zа-я0-9]+", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "and",
        "the",
        "for",
        "with",
        "from",
        "that",
        "this",
        "are",
        "was",
        "were",
        "into",
        "over",
        "after",
        "что",
        "как",
        "для",
        "при",
        "или",
        "это",
        "все",
        "его",
        "она",
        "они",
        "также",
        "об",
        "про",
        "под",
        "над",
        "из",
        "за",
        "по",
        "на",
        "не",
        "от",
        "до",
        "со",
        "во",
        "же",
        "бы",
        "ли",
    }
)


def _fold_text(value: str) -> str:
    text = unicodedata.normalize("NFC", html.unescape(value))
    text = _HTML_TAG_RE.sub(" ", text)
    return text.lower().replace("ё", "е")


def normalize_story_title(title: str | None, clean_text: str | None = None) -> str:
    """Normalize a document title for cross-source story matching."""
    raw = (title or "").strip()
    if not raw and clean_text:
        for line in clean_text.splitlines():
            stripped = line.strip()
            if stripped:
                raw = stripped[:200]
                break
    if not raw:
        return ""
    folded = _fold_text(raw)
    folded = _URL_RE.sub(" ", folded)
    folded = _LEAD_PREFIX_RE.sub("", folded)
    folded = _TAIL_ATTRIBUTION_RE.sub("", folded)
    tokens = _WORD_RE.findall(folded)
    return " ".join(tokens)


def _content_tokens(text: str | None) -> list[str]:
    if not text:
        return []
    folded = _fold_text(text)
    folded = _BOILERPLATE_LINE_RE.sub(" ", folded)
    folded = _URL_RE.sub(" ", folded)
    folded = _HANDLE_RE.sub(" ", folded)
    raw_tokens = _WORD_RE.findall(folded)
    filtered = [
        tok for tok in raw_tokens if (len(tok) >= 2 or tok.isdigit()) and tok not in _STOPWORDS
    ]
    return filtered if filtered else raw_tokens


def _hash64(value: str) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _shingles(tokens: Sequence[str]) -> list[str]:
    n = len(tokens)
    if n == 0:
        return []
    if n < 3:
        return [" ".join(tokens)]
    trigrams = [" ".join(tokens[i : i + 3]) for i in range(n - 2)]
    bigrams = [" ".join(tokens[i : i + 2]) for i in range(min(n - 1, 24))]
    return trigrams + bigrams


def simhash64(features: Iterable[str]) -> int:
    """Compute a 64-bit SimHash integer over string features."""
    weights = [0] * 64
    any_feature = False
    for feat in features:
        any_feature = True
        h = _hash64(feat)
        for bit in range(64):
            if (h >> bit) & 1:
                weights[bit] += 1
            else:
                weights[bit] -= 1
    if not any_feature:
        return 0
    result = 0
    for bit, weight in enumerate(weights):
        if weight > 0:
            result |= 1 << bit
    return result


def simhash_distance(a: int | str, b: int | str) -> int:
    """Hamming distance between two 64-bit SimHash values."""
    ia = int(a, 16) if isinstance(a, str) else int(a)
    ib = int(b, 16) if isinstance(b, str) else int(b)
    return (ia ^ ib).bit_count()


@dataclass(frozen=True)
class StoryFingerprint:
    """Normalized title and near-duplicate text fingerprint of a document."""

    norm_title: str
    title_tokens: tuple[str, ...]
    lead_signature: str
    simhash: str
    shingle_sketch: tuple[str, ...]
    token_sketch: tuple[str, ...]
    blob_sha: str | None = None

    def to_meta(self) -> dict[str, Any]:
        return {
            "norm_title": self.norm_title,
            "title_tokens": list(self.title_tokens),
            "lead_signature": self.lead_signature,
            "simhash": self.simhash,
            "shingle_sketch": list(self.shingle_sketch),
            "token_sketch": list(self.token_sketch),
            "blob_sha": self.blob_sha,
        }

    @classmethod
    def from_meta(cls, data: Mapping[str, Any]) -> StoryFingerprint | None:
        if not isinstance(data, Mapping) or "norm_title" not in data or "simhash" not in data:
            return None
        return cls(
            norm_title=str(data.get("norm_title") or ""),
            title_tokens=tuple(str(x) for x in (data.get("title_tokens") or ())),
            lead_signature=str(data.get("lead_signature") or ""),
            simhash=str(data.get("simhash") or "0" * 16),
            shingle_sketch=tuple(str(x) for x in (data.get("shingle_sketch") or ())),
            token_sketch=tuple(str(x) for x in (data.get("token_sketch") or ())),
            blob_sha=str(data["blob_sha"]) if data.get("blob_sha") else None,
        )


def story_fingerprint(
    title: str | None,
    clean_text: str | None,
    *,
    blob_sha: str | None = None,
) -> StoryFingerprint:
    """Compute a :class:`StoryFingerprint` from ``title`` and ``clean_text``."""
    norm_title = normalize_story_title(title, clean_text)
    title_tokens = tuple(tok for tok in norm_title.split() if tok not in _STOPWORDS) or tuple(
        norm_title.split()
    )
    body_tokens = _content_tokens(clean_text)
    # If clean_text starts with the title itself (e.g. Telegram posts), drop the duplicated title
    # tokens only when enough body tokens remain, while keeping full tokens for short posts.
    effective_tokens = body_tokens if body_tokens else list(title_tokens)
    lead_tokens = effective_tokens[:10]
    lead_sig = f"{_hash64(' '.join(lead_tokens)):016x}" if lead_tokens else "0" * 16
    shingles = _shingles(effective_tokens)
    sim = simhash64(shingles if shingles else effective_tokens)
    shingle_hashes = sorted({f"{_hash64(s):016x}" for s in shingles})[:_SKETCH_SIZE]
    token_hashes = sorted({f"{_hash64(t):016x}" for t in effective_tokens})[:_SKETCH_SIZE]
    return StoryFingerprint(
        norm_title=norm_title,
        title_tokens=title_tokens,
        lead_signature=lead_sig,
        simhash=f"{sim:016x}",
        shingle_sketch=tuple(shingle_hashes),
        token_sketch=tuple(token_hashes),
        blob_sha=blob_sha,
    )


def clear_story_fingerprint_cache() -> None:
    """Clear the process-wide cache of computed DB candidate fingerprints."""
    with _FINGERPRINT_CACHE_LOCK:
        _FINGERPRINT_CACHE.clear()


def _db_candidate_fingerprint(
    document_id: uuid.UUID,
    title: str | None,
    clean_text: str | None,
    text_sha256: str | None,
    blob_sha: str | None,
) -> StoryFingerprint:
    if text_sha256 is None:
        return story_fingerprint(title, clean_text, blob_sha=blob_sha)

    key = (document_id, title, text_sha256, blob_sha)
    with _FINGERPRINT_CACHE_LOCK:
        cached = _FINGERPRINT_CACHE.get(key)
        if cached is not None:
            _FINGERPRINT_CACHE.move_to_end(key)
            return cached

    fingerprint = story_fingerprint(title, clean_text, blob_sha=blob_sha)
    with _FINGERPRINT_CACHE_LOCK:
        _FINGERPRINT_CACHE[key] = fingerprint
        _FINGERPRINT_CACHE.move_to_end(key)
        if len(_FINGERPRINT_CACHE) > _FINGERPRINT_CACHE_MAX:
            _FINGERPRINT_CACHE.popitem(last=False)
    return fingerprint


def _overlap_metrics(a: Sequence[str], b: Sequence[str]) -> tuple[float, float]:
    """Return ``(jaccard, containment)`` for two token/hash sequences."""
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0, 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    min_len = min(len(sa), len(sb))
    return inter / union, inter / min_len


def _titles_compatible(fp_a: StoryFingerprint, fp_b: StoryFingerprint) -> bool:
    if not fp_a.norm_title or not fp_b.norm_title:
        return False
    if fp_a.norm_title == fp_b.norm_title:
        return True
    jaccard, containment = _overlap_metrics(fp_a.title_tokens, fp_b.title_tokens)
    min_tokens = min(len(fp_a.title_tokens), len(fp_b.title_tokens))
    return bool(min_tokens >= 2 and (jaccard >= 0.60 or containment >= 0.80))


def _texts_compatible(fp_a: StoryFingerprint, fp_b: StoryFingerprint) -> bool:
    if fp_a.blob_sha and fp_b.blob_sha and fp_a.blob_sha == fp_b.blob_sha:
        return True
    if not fp_a.token_sketch or not fp_b.token_sketch:
        return False
    if fp_a.lead_signature != "0" * 16 and fp_a.lead_signature == fp_b.lead_signature:
        return True
    tok_jaccard, tok_contain = _overlap_metrics(fp_a.token_sketch, fp_b.token_sketch)
    sh_jaccard, sh_contain = _overlap_metrics(fp_a.shingle_sketch, fp_b.shingle_sketch)
    hamming = simhash_distance(fp_a.simhash, fp_b.simhash)
    if sh_jaccard >= 0.35 or sh_contain >= 0.60:
        return True
    if tok_jaccard >= 0.55 or tok_contain >= 0.75:
        return True
    return bool(hamming <= 14 and tok_jaccard >= 0.35)


def stories_match(
    fp_a: StoryFingerprint,
    fp_b: StoryFingerprint,
    *,
    time_a: datetime | None = None,
    time_b: datetime | None = None,
    window: timedelta = DEFAULT_CLUSTER_WINDOW,
) -> bool:
    """Whether two documents represent the same story within ``window``."""
    if time_a is not None and time_b is not None and abs(as_utc(time_a) - as_utc(time_b)) > window:
        return False
    if not _titles_compatible(fp_a, fp_b):
        return False
    return _texts_compatible(fp_a, fp_b)


def deterministic_cluster_id(
    fp: StoryFingerprint,
    event_time: datetime | None = None,
) -> str:
    """Deterministic ``sc1:<16-hex>`` identifier for a new story cluster seed."""
    bucket = 0
    if event_time is not None:
        bucket = int(as_utc(event_time).timestamp()) // _BUCKET_SECONDS
    seed_title = " ".join(fp.title_tokens[:6]) or fp.norm_title
    raw = f"{seed_title}|{bucket}|{fp.lead_signature}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"sc1:{digest}"


@dataclass(frozen=True)
class StoryCandidate:
    document_id: uuid.UUID | None
    story_cluster_id: str
    event_time: datetime
    fingerprint: StoryFingerprint


def document_event_time(
    *,
    published_at: datetime | None = None,
    forward_origin_at: datetime | None = None,
    first_seen_at: datetime | None = None,
    ingested_at: datetime | None = None,
) -> datetime:
    """Reference event timestamp for time-window story clustering."""
    for candidate in (forward_origin_at, published_at, first_seen_at, ingested_at):
        if candidate is not None:
            return as_utc(candidate)
    return datetime.now(UTC)


def assign_story_cluster(
    target: Session | Connection | None = None,
    *,
    title: str | None,
    clean_text: str | None,
    event_time: datetime | None = None,
    published_at: datetime | None = None,
    forward_origin_at: datetime | None = None,
    first_seen_at: datetime | None = None,
    ingested_at: datetime | None = None,
    blob_sha: str | None = None,
    exclude_doc_id: uuid.UUID | None = None,
    batch_candidates: Sequence[StoryCandidate] | None = None,
    window: timedelta = DEFAULT_CLUSTER_WINDOW,
) -> str:
    """Assign and return a ``story_cluster_id`` for a document sighting.

    Checks ``batch_candidates`` first, then queries existing ``documents`` within ``±window``
    around ``event_time`` when ``target`` is provided.
    """
    ref_time = (
        as_utc(event_time)
        if event_time is not None
        else document_event_time(
            published_at=published_at,
            forward_origin_at=forward_origin_at,
            first_seen_at=first_seen_at,
            ingested_at=ingested_at,
        )
    )
    fp = story_fingerprint(title, clean_text, blob_sha=blob_sha)

    if batch_candidates:
        in_window_batch = [
            cand
            for cand in batch_candidates
            if (exclude_doc_id is None or cand.document_id != exclude_doc_id)
            and abs(as_utc(cand.event_time) - ref_time) <= window
        ]
        in_window_batch.sort(
            key=lambda cand: (
                0
                if (
                    (fp.blob_sha and cand.fingerprint.blob_sha == fp.blob_sha)
                    or (
                        fp.lead_signature != "0" * 16
                        and cand.fingerprint.lead_signature == fp.lead_signature
                    )
                )
                else 1,
                abs(as_utc(cand.event_time) - ref_time),
                as_utc(cand.event_time),
            )
        )
        for cand in in_window_batch:
            if stories_match(
                fp, cand.fingerprint, time_a=ref_time, time_b=cand.event_time, window=window
            ):
                return cand.story_cluster_id

    if target is not None and (fp.norm_title or fp.blob_sha):
        lo = ref_time - window
        hi = ref_time + window
        cand_event_time = func.coalesce(
            Document.forward_origin_at,
            Document.published_at,
            Document.first_seen_at,
        )
        exact_clauses = []
        if fp.blob_sha:
            exact_clauses.append(Document.blob_sha == fp.blob_sha)
        if clean_text:
            text_sha = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
            exact_clauses.append(Document.text_sha256 == text_sha)
        if title:
            exact_clauses.append(Document.title == title)
        time_distance = func.abs(func.extract("epoch", cand_event_time - ref_time))
        order_cols = [
            *([case((or_(*exact_clauses), 0), else_=1).asc()] if exact_clauses else []),
            time_distance.asc(),
            cand_event_time.asc(),
            Document.id.asc(),
        ]
        stmt = (
            select(
                Document.id,
                Document.story_cluster_id,
                Document.title,
                Document.clean_text,
                Document.text_sha256,
                Document.blob_sha,
                Document.published_at,
                Document.forward_origin_at,
                Document.first_seen_at,
                Document.meta,
            )
            .where(cand_event_time.between(lo, hi))
            .order_by(*order_cols)
            .limit(_MAX_DB_CANDIDATES)
        )
        if exclude_doc_id is not None:
            stmt = stmt.where(Document.id != exclude_doc_id)

        rows = target.execute(stmt).all()
        for row in rows:
            (
                cand_id,
                cand_cluster_id,
                cand_title,
                cand_text,
                cand_text_sha256,
                cand_blob_sha,
                cand_pub,
                cand_fwd,
                cand_seen,
                cand_meta,
            ) = row
            cand_time = document_event_time(
                published_at=cand_pub,
                forward_origin_at=cand_fwd,
                first_seen_at=cand_seen,
            )
            stored_fp = None
            if isinstance(cand_meta, Mapping):
                stored_fp = StoryFingerprint.from_meta(cand_meta.get("story_cluster") or {})
            if stored_fp is None:
                stored_fp = _db_candidate_fingerprint(
                    cand_id, cand_title, cand_text, cand_text_sha256, cand_blob_sha
                )
            if stories_match(fp, stored_fp, time_a=ref_time, time_b=cand_time, window=window):
                return cand_cluster_id or deterministic_cluster_id(stored_fp, cand_time)

    return deterministic_cluster_id(fp, ref_time)


__all__ = [
    "DEFAULT_CLUSTER_WINDOW",
    "StoryCandidate",
    "StoryFingerprint",
    "assign_story_cluster",
    "clear_story_fingerprint_cache",
    "deterministic_cluster_id",
    "document_event_time",
    "normalize_story_title",
    "simhash64",
    "simhash_distance",
    "stories_match",
    "story_fingerprint",
]
