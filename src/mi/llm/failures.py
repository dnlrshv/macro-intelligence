"""Classify provider failure text as quota or auth problems (drives failover and preflight)."""

from __future__ import annotations

import re

from mi.llm.secrets import redact
from mi.llm.types import AuthExpired, ProviderError, ProviderUnavailable, QuotaExceeded

# Same idea as the legacy QUOTA regex: usage limit, rate limit, 429, "resets in ...".
QUOTA_RE = re.compile(
    r"usage[ _-]?limit|rate[ _-]?limit(?:ed)?|\b429\b|too many requests|\blimit reached\b"
    r"|resets?\s+(?:in|at)\b|\bresets\s+\d"
    r"|try again in\b|quota (?:exceeded|exhausted|reached)|exceeded (?:your |the )?quota"
    r"|resource[ _]exhausted|out of (?:credits|messages)",
    re.IGNORECASE,
)
AUTH_RE = re.compile(
    r"not (?:logged|signed) in|please (?:log|sign) ?in|(?:log|sign) ?in (?:again|required)"
    r"|/login\b|login (?:required|expired)|(?:session|token|credentials?|oauth|login) "
    r"(?:has |have )?expired|expired (?:token|session|credentials?)|re-?authenticate"
    r"|authentication (?:failed|required|error)|unauthori[sz]ed|\b401\b"
    r"|invalid (?:api[ _-]?key|x-api-key|token|credentials?)|incorrect api key"
    r"|missing (?:api[ _-]?key|credentials)|no (?:api[ _-]?key|credentials) found",
    re.IGNORECASE,
)


def classify(text: str) -> str | None:
    """Return "QUOTA", "AUTH_EXPIRED" or None for a failure message."""
    if QUOTA_RE.search(text):
        return "QUOTA"
    if AUTH_RE.search(text):
        return "AUTH_EXPIRED"
    return None


def failure_error(provider: str, text: str) -> ProviderUnavailable | ProviderError:
    """Build the exception for a failed call; quota/auth become failover-able errors."""
    snippet = " ".join(redact(text).split())[:500]  # redact before cutting a key in half
    kind = classify(text)
    if kind == "QUOTA":
        return QuotaExceeded(f"{provider}: {snippet}")
    if kind == "AUTH_EXPIRED":
        return AuthExpired(f"{provider}: {snippet}")
    return ProviderError(f"{provider}: {snippet}")
