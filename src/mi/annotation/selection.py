"""Document selection policy for paid annotation seats (Q11a).

The 2026-11-24 paid-seat trial spent 32% of its documents on non-news: BCS privacy/consent pages
routed to the tier-1 seats and 55-75 character headline stubs. Paid annotation seats are teachers
for a future student model, so selection must be both cheap and unbiased:

* **Pre-filter** (no model call): skips zero-information text and temporarily holds RSS
  summaries still owed a premium body. It records the reason in ``annotation_triage``
  (``stage = 'prefilter'``) before a model call can spend any of the seat's allowance.
* **Triage** (an LLM stage, ``mi.annotation.triage``): a cheap seat decides ``worth_annotating``
  and a ``doc_class`` for every other document. Seats with ``triage: required`` (the default
  for paid API annotation seats) take only documents with a positive decision, plus a
  deterministic **audit sample** (:attr:`SelectionPolicy.audit_fraction`) of negatives,
  flagged ``audit`` so triage recall can be measured and the triage training data has labelled
  negatives. Gold and overlap membership never select a document on their own: the rule holds
  for gold documents and pair completions too, and each stored attempt records its ``basis``.
* **Boilerplate keywords** (privacy, cookie, consent, terms, policy, disclaimer in RU and EN on
  URL/title/text) are a stored *feature* of every triage record, never a silent skip.
* **Panel overlap** (cross-model agreement labels): a deterministic sample
  (:attr:`SelectionPolicy.overlap_fraction`) of documents, plus every gold-set document, is
  annotated by at least two model *families* (:func:`model_family_of`). A sampled or gold
  document that already has a successful current-revision annotation from another family and
  none from a seat's own family is a *pair completion* for that seat: every seat takes its pair
  completions first, ahead of its ordinary backlog, so caps and ordering cannot leave such a
  document with one family. An ``overlap: true`` seat also takes pair completions (and gold
  documents its family lacks) outside its source selector, and a seat whose whole remaining
  backlog is below the batch minimum sends it at once when it owes such coverage (an ordinary
  tail waits for the next tick). Stored attempts record sample
  membership (``overlap_sample``) and the families present at selection; whether a document
  actually has two families is computed from the stored annotations (the Q5 export's
  ``overlap``), never assumed from membership.

The samples hash the document id, so every seat, run and the offline harness agree on them.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

PREFILTER_VERSION = "prefilter-v3"
PREFILTER_SCHEMA_VERSION = "prefilter/1"
# Defaults (owner amendment 2026-11-24): pre-filter only zero-information text (< ~80 chars),
# audit 5% of negative triage decisions, overlap 10% of documents plus the gold set.
DEFAULT_MIN_CHARS = 80
DEFAULT_AUDIT_FRACTION = 0.05
DEFAULT_OVERLAP_FRACTION = 0.10
DEFAULT_LEAD_CHARS = 3000
# 16-bit buckets: fractions resolve to 1/65536.
_BUCKETS = 65536

# Whitespace the pre-filter strips; identical in Python and in SQL (btrim) so both agree.
STRIP_CHARS = " \t\n\r\f\v\u00a0\u202f"

REASON_EMPTY = "empty_text"
REASON_TOO_SHORT = "too_short"
REASON_TITLE_ONLY = "title_only"
REASON_AWAITING_FULL_TEXT = "awaiting_full_text"
DEFAULT_TRIAGE_GATE = "triage-gpt-6-luna"
# Use the same simple pattern in Python and PostgreSQL. A bare date or page number is insufficient.
SHORT_RELEASE_FIGURE = (
    r"[0-9]+([.,][0-9]+)?[ \t  ]*(%|bps([^a-z]|$)|bp([^a-z]|$)|"
    r"млрд([^а-яё]|$)|млн([^а-яё]|$))|[$€£₽][ \t  ]*[0-9]"
)
_SHORT_RELEASE = re.compile(SHORT_RELEASE_FIGURE, re.IGNORECASE)
# Shared by PostgreSQL and Python: headings must end at a line boundary or colon.
FRONT_MATTER_PREFIX = (
    r"^(table of contents|contents|glossary( and abbreviations)?|abbreviations|"
    r"disclaimer|legal disclaimer|copyright|distribution notice|translation notice|title page|"
    r"содержание|оглавление|глоссарий|отказ от ответственности)"
    r"([ \t]*:|[ \t]*\.?[ \t]*(\n|$))"
    r"|^(this (document|publication|material) is not investment advice\.?([ \t]*\n|$)"
    r"|this (document|publication|material) (is|was|has been) (provided|prepared|intended|for) "
    r"[^.\n]*(informational purposes|investment advice)[^.\n]*"
    r"|for information only\.?([ \t]*\n|$)|©|all rights reserved\.?([ \t]*\n|$)"
    r"|not for distribution|for (informational|distribution) purposes)"
)
_FRONT_MATTER_PREFIX = re.compile(FRONT_MATTER_PREFIX, re.IGNORECASE)


class SelectionPolicyError(ValueError):
    """The ``selection`` block of annotation_panel.yaml is invalid."""


@dataclass(frozen=True)
class SelectionPolicy:
    """The panel-wide ``selection`` block of ``etc/annotation_panel.yaml``."""

    min_chars: int = DEFAULT_MIN_CHARS
    audit_fraction: float = DEFAULT_AUDIT_FRACTION
    overlap_fraction: float = DEFAULT_OVERLAP_FRACTION
    lead_chars: int = DEFAULT_LEAD_CHARS
    triage_gate: str = DEFAULT_TRIAGE_GATE
    triage_audit_fraction: float = 0.10
    triage_audit_sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("min_chars", "lead_chars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SelectionPolicyError(f"selection.{name} must be an integer >= 0")
        if self.lead_chars < 200:
            raise SelectionPolicyError("selection.lead_chars must be at least 200")
        if not isinstance(self.triage_gate, str) or not self.triage_gate.strip():
            raise SelectionPolicyError("selection.triage_gate must be a non-empty seat name")
        object.__setattr__(self, "triage_gate", self.triage_gate.strip())
        sources = self.triage_audit_sources
        if not isinstance(sources, (list, tuple)) or not all(
            isinstance(source, str) and source.strip() for source in sources
        ):
            raise SelectionPolicyError("selection.triage_audit_sources must list source slugs")
        object.__setattr__(
            self, "triage_audit_sources", tuple(dict.fromkeys(s.strip() for s in sources))
        )
        for name in ("audit_fraction", "overlap_fraction", "triage_audit_fraction"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or not 0.0 <= float(value) <= 1.0
            ):
                raise SelectionPolicyError(f"selection.{name} must be a number in [0, 1]")
            object.__setattr__(self, name, float(value))

    @classmethod
    def from_mapping(cls, data: Any) -> SelectionPolicy:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise SelectionPolicyError("selection must be a mapping")
        unknown = set(data) - cls.__dataclass_fields__.keys()
        if unknown:
            raise SelectionPolicyError(f"selection: unknown keys {sorted(unknown)}")
        return cls(**dict(data))

    def as_dict(self) -> dict[str, Any]:
        return {
            "min_chars": self.min_chars,
            "audit_fraction": self.audit_fraction,
            "overlap_fraction": self.overlap_fraction,
            "lead_chars": self.lead_chars,
            "triage_gate": self.triage_gate,
            "triage_audit_fraction": self.triage_audit_fraction,
            "triage_audit_sources": list(self.triage_audit_sources),
        }


# --- the deterministic pre-filter ---------------------------------------------------------------


TELEGRAM_SOURCE_ID_PREFIX = "tg_"
TELEGRAM_URL_PREFIXES = ("https://t.me/", "http://t.me/")


def has_synthesized_title(
    *, doc_type: str | None, source_type: str | None, meta: Any, url: str | None
) -> bool:
    """Whether ingestion used the start of the body as the document title."""
    metadata = meta if isinstance(meta, Mapping) else {}
    legacy = metadata.get("legacy")
    legacy_source_id = legacy.get("source_id") if isinstance(legacy, Mapping) else None
    return (
        source_type == "telegram"
        or metadata.get("collector") == "telegram"
        or metadata.get("format") == "telegram"
        or (
            isinstance(legacy_source_id, str)
            and legacy_source_id.startswith(TELEGRAM_SOURCE_ID_PREFIX)
        )
        or (url or "").lower().startswith(TELEGRAM_URL_PREFIXES)
        or (doc_type == "post" and metadata.get("format") != "sponsr")
        or doc_type == "pdf"
    )


def prefilter_reason(
    text: str | None,
    policy: SelectionPolicy,
    *,
    title: str | None = None,
    title_synthesized: bool = False,
) -> str | None:
    """Why the document lacks usable text. A leading line can be a separate headline."""
    body = (text or "").strip(STRIP_CHARS)
    if not body:
        return REASON_EMPTY
    headline = (title or "").strip(STRIP_CHARS)
    allow_short_releases = policy.min_chars <= DEFAULT_MIN_CHARS
    if headline and body.startswith(headline):
        rest = body[len(headline) :]
        if not rest:
            return REASON_TITLE_ONLY
        if not title_synthesized and rest.startswith("\n"):
            excerpt = rest.strip(STRIP_CHARS)
            if len(excerpt) < policy.min_chars and not (
                allow_short_releases and _SHORT_RELEASE.search(excerpt)
            ):
                return REASON_TITLE_ONLY
    if (
        len(body) < policy.min_chars
        and not (allow_short_releases and _SHORT_RELEASE.search(body))
        and not _FRONT_MATTER_PREFIX.search(body)
    ):
        return REASON_TOO_SHORT
    return None


# --- boilerplate keyword features ---------------------------------------------------------------

_BOILERPLATE_TERMS: Mapping[str, tuple[str, ...]] = {
    "privacy": (
        r"privacy",
        r"personal data",
        r"gdpr",
        r"конфиденциальност",
        r"персональных данных",
        r"персональные данные",
    ),
    "cookie": (r"cookie", r"куки", r"файлы cookie"),
    "consent": (r"consent", r"согласи[еяю]", r"soglasie"),
    "terms": (
        r"terms of (?:use|service)",
        r"terms and conditions",
        r"user agreement",
        r"пользовательское соглашение",
        r"условия использования",
        r"оферт[аы]",
    ),
    "policy": (r"\bpolicy\b", r"политик[аиеу]"),
    "disclaimer": (r"disclaimer", r"ограничение ответственности", r"отказ от ответственности"),
}
_COMPILED = {
    name: re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)
    for name, patterns in _BOILERPLATE_TERMS.items()
}
# Only the start of the text is scanned: legal pages say what they are up front, and a long
# article mentioning "privacy" deep in its body is not boilerplate.
_TEXT_SCAN_CHARS = 1500


def boilerplate_features(url: str | None, title: str | None, text: str | None) -> dict[str, Any]:
    """Keyword hits per field (``{"url": [...], "title": [...], "text_head": [...]}``) and a
    ``boilerplate_hit`` flag. A stored feature of every triage record, never a skip by itself."""
    fields = {
        "url": url or "",
        "title": title or "",
        "text_head": (text or "")[:_TEXT_SCAN_CHARS],
    }
    hits = {
        field: sorted(name for name, rx in _COMPILED.items() if rx.search(value))
        for field, value in fields.items()
    }
    return {
        "boilerplate_terms": hits,
        "boilerplate_hit": bool(hits["url"] or hits["title"]),
    }


def document_features(
    url: str | None, title: str | None, text: str | None, policy: SelectionPolicy
) -> dict[str, Any]:
    body = text or ""
    return {
        "text_chars": len(body),
        "text_chars_stripped": len(body.strip(STRIP_CHARS)),
        "min_chars": policy.min_chars,
        **boilerplate_features(url, title, body),
    }


# --- deterministic samples ------------------------------------------------------------------------


def _bucket(document_id: Any, salt: str) -> int:
    digest = hashlib.md5(f"{document_id}|{salt}".encode(), usedforsecurity=False).digest()
    return int.from_bytes(digest[:2], "big")


def in_sample(document_id: Any, salt: str, fraction: float) -> bool:
    """Deterministic membership of ``document_id`` in a ``fraction`` sample named ``salt``."""
    return _bucket(document_id, salt) < round(fraction * _BUCKETS)


def in_audit_sample(document_id: Any, policy: SelectionPolicy) -> bool:
    return in_sample(document_id, "audit", policy.audit_fraction)


def in_overlap_sample(document_id: Any, policy: SelectionPolicy) -> bool:
    return in_sample(document_id, "overlap", policy.overlap_fraction)


def sample_sql(salt: str, fraction: float) -> str:
    """The SQL twin of :func:`in_sample` over ``documents.id`` (same md5 bucket). ``salt`` is
    one of this module's constant names (no colon: ``text()`` would read ``:name`` as a bind)."""
    if not re.fullmatch(r"[a-z_]+", salt):
        raise ValueError(f"invalid sample salt {salt!r}")
    threshold = round(fraction * _BUCKETS)
    return (
        "(get_byte(decode(md5(documents.id::text || '|" + salt + "'), 'hex'), 0) * 256"
        " + get_byte(decode(md5(documents.id::text || '|" + salt + f"'), 'hex'), 1)) < {threshold}"
    )


def in_triage_audit_sample(document_id: Any, revision: int, fraction: float) -> bool:
    """Stable triage audit sample, independent for each document revision."""
    return in_sample(f"{document_id}|{revision}", "triage_audit", fraction)


def triage_audit_sample_sql(fraction: float) -> str:
    """Postgres equivalent of in_triage_audit_sample."""
    key = "documents.id::text || '|' || documents.content_version::text || '|triage_audit'"
    digest = f"decode(md5({key}), 'hex')"
    return f"(get_byte({digest}, 0) * 256 + get_byte({digest}, 1)) < {round(fraction * _BUCKETS)}"


def model_family_of(model: str | None, provider: str | None = None) -> str:
    """The model family of a seat or stored annotation (``mi.eval.workflow.model_family``:
    anthropic, openai, google, ...), independent of the provider hosting the model. An unknown
    model is its own family (``model:<name>``), never merged with another."""
    from types import SimpleNamespace

    from mi.eval.workflow import model_family

    try:
        return model_family(SimpleNamespace(model=str(model or ""), provider=str(provider or "")))  # type: ignore[arg-type]
    except ValueError:
        return f"model:{model}"
