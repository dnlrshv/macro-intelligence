"""Core: settings, data-root guard, identifiers, forecast keys, document time, clusters and chunking."""

from typing import Any

from mi.core.forecast_key import forecast_key
from mi.core.guard import DataRootError, check_data_root, data_dir
from mi.core.ids import sha256_bytes, sha256_text, uuid7
from mi.core.settings import Settings, get_settings

_CHUNKING_EXPORTS = {
    "DEFAULT_CHUNK_MAX_CHARS",
    "TextChunk",
    "backfill_chunks",
    "chunk_text",
    "chunk_uuid",
    "sync_document_chunks",
    "sync_document_chunks_batch",
}

_CLUSTER_EXPORTS = {
    "DEFAULT_CLUSTER_WINDOW",
    "StoryCandidate",
    "StoryFingerprint",
    "assign_story_cluster",
    "deterministic_cluster_id",
    "document_event_time",
    "normalize_story_title",
    "simhash64",
    "simhash_distance",
    "stories_match",
    "story_fingerprint",
}

_DOC_TIME_EXPORTS = {
    "RUSSIAN_PUBLISHER_TIMEZONES",
    "TIMEZONE_ALIASES",
    "EffectiveAvailability",
    "ParsedTimestamp",
    "anchor_session_open",
    "append_revision",
    "as_utc",
    "build_revision_entry",
    "effective_availability",
    "is_date_only_provenance",
    "normalize_timezone_name",
    "parse_timestamp_with_provenance",
    "parse_utc",
    "provenance_from_aware_datetime",
    "resolve_publisher_timezone",
    "resolve_tzinfo",
}


def __getattr__(name: str) -> Any:
    if name in _CHUNKING_EXPORTS:
        from mi.core import chunking

        return getattr(chunking, name)
    if name in _CLUSTER_EXPORTS:
        from mi.core import clusters

        return getattr(clusters, name)
    if name in _DOC_TIME_EXPORTS:
        from mi.core import doc_time

        return getattr(doc_time, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_CHUNK_MAX_CHARS",
    "DEFAULT_CLUSTER_WINDOW",
    "RUSSIAN_PUBLISHER_TIMEZONES",
    "TIMEZONE_ALIASES",
    "DataRootError",
    "EffectiveAvailability",
    "ParsedTimestamp",
    "Settings",
    "StoryCandidate",
    "StoryFingerprint",
    "TextChunk",
    "anchor_session_open",
    "append_revision",
    "as_utc",
    "assign_story_cluster",
    "backfill_chunks",
    "build_revision_entry",
    "check_data_root",
    "chunk_text",
    "chunk_uuid",
    "data_dir",
    "deterministic_cluster_id",
    "document_event_time",
    "effective_availability",
    "forecast_key",
    "get_settings",
    "is_date_only_provenance",
    "normalize_story_title",
    "normalize_timezone_name",
    "parse_timestamp_with_provenance",
    "parse_utc",
    "provenance_from_aware_datetime",
    "resolve_publisher_timezone",
    "resolve_tzinfo",
    "sha256_bytes",
    "sha256_text",
    "simhash64",
    "simhash_distance",
    "stories_match",
    "story_fingerprint",
    "sync_document_chunks",
    "sync_document_chunks_batch",
    "uuid7",
]
