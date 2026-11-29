"""Hybrid retrieval over documents and chunks (Postgres full-text, optional pgvector)."""

from mi.retrieval.config import EMBEDDINGS_ENV, RetrievalConfig, embeddings_enabled
from mi.retrieval.embeddings import EmbeddingProvider, get_default_provider, set_default_provider
from mi.retrieval.filters import SearchFilters
from mi.retrieval.search import DissentSpec, dissent_search, search
from mi.retrieval.types import DissentEvidence, DocumentInfo, Hit

__all__ = [
    "EMBEDDINGS_ENV",
    "DissentEvidence",
    "DissentSpec",
    "DocumentInfo",
    "EmbeddingProvider",
    "Hit",
    "RetrievalConfig",
    "SearchFilters",
    "dissent_search",
    "embeddings_enabled",
    "get_default_provider",
    "search",
    "set_default_provider",
]
