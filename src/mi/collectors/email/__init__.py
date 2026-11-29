"""Email newsletter collector: the dedicated IMAP inbox -> blobs + ``doc_type=newsletter``
documents. Read-only (EXAMINE + ``BODY.PEEK[]``), TLS only, sender-allowlisted, idempotent.
Run it with ``mi collect email``.
"""

from mi.collectors.email.allowlist import SenderAllowlist, SenderRule, load_allowlist
from mi.collectors.email.collector import CollectResult, FolderResult, collect_email
from mi.collectors.email.settings import ImapSettings, load_imap_settings

__all__ = [
    "CollectResult",
    "FolderResult",
    "ImapSettings",
    "SenderAllowlist",
    "SenderRule",
    "collect_email",
    "load_allowlist",
    "load_imap_settings",
]
