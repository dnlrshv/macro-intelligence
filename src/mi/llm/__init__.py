"""Model-agnostic LLM layer: subscription CLIs plus an opportunistic OpenAI-compatible API.

Every provider and the router implement `complete(task, prompt, json_schema, documents)`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from mi.llm.batching import BatchItem, complete_batched, pack
from mi.llm.providers import REGISTRY, Provider
from mi.llm.quota import (
    QUOTA_STATUS_SCHEMA,
    BucketReservation,
    BuildLaneConfig,
    QuotaSnapshot,
    QuotaSnapshotError,
    probe_build_lane,
    read_quota_snapshot,
    resolve_quota_pool,
)
from mi.llm.router import PanelResult, Router, Routing
from mi.llm.types import (
    AllProvidersFailed,
    AuthExpired,
    Document,
    LLMError,
    LLMResult,
    LLMTimeout,
    NotConfigured,
    Provenance,
    ProviderError,
    QuotaExceeded,
    SandboxError,
    SchemaValidationError,
)


def complete(
    task: str,
    prompt: str,
    json_schema: Mapping[str, Any],
    documents: Sequence[Document | Mapping[str, Any]] | None = None,
) -> LLMResult:
    """Route `task` through the configured providers (MI_LLM_ROUTING or the packaged YAML)."""
    return Router().complete(task, prompt, json_schema, documents)


__all__ = [
    "QUOTA_STATUS_SCHEMA",
    "REGISTRY",
    "AllProvidersFailed",
    "AuthExpired",
    "BatchItem",
    "BucketReservation",
    "BuildLaneConfig",
    "Document",
    "LLMError",
    "LLMResult",
    "LLMTimeout",
    "NotConfigured",
    "PanelResult",
    "Provenance",
    "Provider",
    "ProviderError",
    "QuotaExceeded",
    "QuotaSnapshot",
    "QuotaSnapshotError",
    "Router",
    "Routing",
    "SandboxError",
    "SchemaValidationError",
    "complete",
    "complete_batched",
    "pack",
    "probe_build_lane",
    "read_quota_snapshot",
    "resolve_quota_pool",
]
