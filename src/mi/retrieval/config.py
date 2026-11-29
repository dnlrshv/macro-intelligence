"""Ranking weights and the embeddings feature flag."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

EMBEDDINGS_ENV = "MI_RETRIEVAL_EMBEDDINGS"
_TRUE = {"1", "true", "yes", "on"}


def embeddings_enabled() -> bool:
    """Feature flag for the embeddings path (``MI_RETRIEVAL_EMBEDDINGS``), read on each call."""
    return os.environ.get(EMBEDDINGS_ENV, "").strip().lower() in _TRUE


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """``score = relevance * (1 + recency_weight * recency) * (1 + tier_weight * tier_score)``.

    ``recency`` halves every ``recency_half_life_days`` (0 for undated documents); ``tier_score``
    is (5 - tier) / 4.
    """

    recency_weight: float = 0.5
    recency_half_life_days: float = 180.0
    tier_weight: float = 0.3
    title_rank_share: float = 0.3  # share of relevance from the (title-weighted) document rank
    max_chunks_per_doc: int = 3
    rrf_k: int = 60  # reciprocal-rank-fusion constant for the hybrid path
    vector_candidates: int = 50  # minimum ANN candidates per query
    max_k: int = 500

    def __post_init__(self) -> None:
        if self.recency_half_life_days <= 0:
            raise ValueError("recency_half_life_days must be positive")
        if min(self.recency_weight, self.tier_weight) < 0:
            raise ValueError("boost weights must be >= 0")
        if not 0 <= self.title_rank_share <= 1:
            raise ValueError("title_rank_share must be within [0, 1]")
        if self.max_chunks_per_doc < 1:
            raise ValueError("max_chunks_per_doc must be >= 1")
        # rank fusion divides by rrf_k + rank (rank >= 1) and by 2 / (rrf_k + 1)
        if not 0 <= self.rrf_k < math.inf:
            raise ValueError("rrf_k must be a finite number >= 0")

    def neutral_to_source(self) -> RetrievalConfig:
        """Same ranking without the source-tier boost (used for dissent slots)."""
        return replace(self, tier_weight=0.0)
