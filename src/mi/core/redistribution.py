"""Owner policy for redistribution of bodies read through stored publisher sessions.

The default is to withhold premium-session bodies from model providers, reader surfaces
(API, MCP, search and briefs), training exports and the prod feed. The owner can allow those
bodies through the deployed `premium_bodies` setting. Local backups are always complete.

The marker records provenance independently of policy. Once a document's body was read
through a premium session, every later revision keeps it (:func:`keep_premium_provenance`),
whichever run or configuration refreshes the document (e.g. a plain ``authenticated_manual`` crawl after
``premium_sections`` was switched off, or an HTML-only change that leaves the text as it was).
The earlier bodies also stay in the document's revisions and blobs. The same holds for a copy:
a body that such a crawl of the same source stores under another row (a new link redirecting to
the article, a page whose HTML changed but whose text did not) is marked too when that source
already holds a premium body with the same text or the same canonical URL. Other sources are
never matched (a public outlet republishing a text keeps its own license), and bodies a plain
crawl reads for the first time keep today's behaviour.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from sqlalchemy import true

PREMIUM_LICENSE = "premium"
ACCESS_KEY = "full_text_access"
PREMIUM_SESSION_ACCESS = "premium_session"
WITHHELD = "premium_body_withheld"
PremiumBodyPolicy = Literal["allow", "withhold"]
DEFAULT_PREMIUM_BODIES: PremiumBodyPolicy = "withhold"
DEFAULT_PREMIUM_SUMMARY_GRACE_DAYS = 3


def validate_premium_body_policy(value: Any) -> PremiumBodyPolicy:
    if value not in ("allow", "withhold"):
        raise ValueError("premium_bodies must be 'allow' or 'withhold'")
    return value


def premium_bodies_allowed() -> bool:
    from mi.core.settings import get_settings

    return get_settings().premium_bodies == "allow"


def withholds_premium_body(meta: Mapping[str, Any] | None) -> bool:
    return is_premium_body(meta) and not premium_bodies_allowed()


def redistributable_body(meta_column: Any) -> Any:
    """SQLAlchemy condition for a body that the owner policy lets consumers use."""
    return true() if premium_bodies_allowed() else not_premium_body(meta_column)


def premium_body_meta() -> dict[str, str]:
    """The ``documents.meta`` keys of a body read through a premium session."""
    return {"license_class": PREMIUM_LICENSE, ACCESS_KEY: PREMIUM_SESSION_ACCESS}


def is_premium_body(meta: Mapping[str, Any] | None) -> bool:
    """Whether a document's text was read through a premium session."""
    return isinstance(meta, Mapping) and meta.get(ACCESS_KEY) == PREMIUM_SESSION_ACCESS


def document_access_fields(
    meta: Mapping[str, Any] | None, source_license: str | None
) -> dict[str, str | None]:
    """Export document provenance, falling back to the source for legacy documents."""
    if is_premium_body(meta):
        return premium_body_meta()
    meta = meta or {}
    return {
        "license_class": meta.get("license_class") or source_license or "unknown",
        ACCESS_KEY: meta.get(ACCESS_KEY),
    }


def keep_premium_provenance(
    previous: Mapping[str, Any] | None, meta: Mapping[str, Any]
) -> dict[str, Any]:
    """``meta`` for a new revision of a document whose meta was ``previous``: a premium body's
    marker (and its ``premium`` license class) is kept, whatever the refreshing run wrote."""
    out = dict(meta)
    if is_premium_body(previous):
        out.update(premium_body_meta())
    return out


def redistributable_body_sql(alias: str) -> str:
    """SQL condition for a redistributable body on a document aliased ``alias``."""
    if not alias.isidentifier():
        raise ValueError(f"invalid SQL alias {alias!r}")
    if premium_bodies_allowed():
        return "TRUE"
    return f"({alias}.meta->>'{ACCESS_KEY}') IS DISTINCT FROM '{PREMIUM_SESSION_ACCESS}'"


def not_premium_body(meta_column: Any) -> Any:
    """SQLAlchemy condition on a ``documents.meta`` column without the premium-session marker."""
    return meta_column[ACCESS_KEY].astext.is_distinct_from(PREMIUM_SESSION_ACCESS)


def premium_body(meta_column: Any) -> Any:
    """SQLAlchemy condition on a ``documents.meta`` column: a body with the premium-session marker."""
    return meta_column[ACCESS_KEY].astext == PREMIUM_SESSION_ACCESS
