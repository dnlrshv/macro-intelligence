"""Embedding provider interface for the optional pgvector path.

The path runs only when ``MI_RETRIEVAL_EMBEDDINGS`` is on *and* a provider is configured
(passed to ``search`` or registered with ``set_default_provider``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Turns texts into vectors. ``model_id`` is stored as ``chunks.embedding_model_id``."""

    model_id: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


_default: EmbeddingProvider | None = None


def set_default_provider(provider: EmbeddingProvider | None) -> None:
    global _default
    _default = provider


def get_default_provider() -> EmbeddingProvider | None:
    return _default
