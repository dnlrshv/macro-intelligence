"""How an LLM call is delivered to its provider (Q9b, Q9d).

- ``sync``: one HTTP request per call, answered within its timeout. Every path that makes a
  call directly (a routing entry, a programmatically built route or provider, a call context,
  a bake-off) is synchronous.
- ``batch``: provider Batch APIs (the OpenAI Batch API and Anthropic Message Batches, about
  50% cheaper, results within 24 h; ``mi.llm.batch_api``). Only an annotation panel seat can
  use it: a paid API seat of a provider with a batch adapter (:data:`BATCH_PROVIDERS`). The
  runner submits the seat's documents as a batch job and polling ingests the results.

A ``batch`` delivery on a synchronous path is a configuration error, refused before any
reservation or request, never silently run as a synchronous call.
"""

from __future__ import annotations

from typing import Any

SYNC = "sync"
BATCH = "batch"
DELIVERIES: tuple[str, ...] = (SYNC, BATCH)
# Paid API providers with a Batch API adapter (mi.llm.batch_api.adapter_for).
BATCH_PROVIDERS: tuple[str, ...] = ("openai", "anthropic")


class UnsupportedDelivery(ValueError):
    """A delivery the path cannot use was configured. A configuration error, never a provider
    failure: the router does not fail over on it and no call is made."""


def check_delivery(value: Any, where: str) -> str:
    """``value`` when it is ``sync``, else raise :class:`UnsupportedDelivery` (prefixed with
    ``where``, e.g. ``task 'y' entry 0``): the paths that call a provider directly are
    synchronous, and provider Batch APIs run only through panel seats."""
    if isinstance(value, str) and value.strip().lower() == BATCH:
        raise UnsupportedDelivery(
            f"{where}: delivery 'batch' (provider Batch APIs) runs only through annotation "
            f"panel seats (cli_mode: api, provider one of {BATCH_PROVIDERS}); a direct call is "
            f"synchronous. Use delivery: {SYNC}"
        )
    if value != SYNC:
        raise UnsupportedDelivery(f"{where}: delivery must be {SYNC!r}, got {value!r}")
    return value


def check_seat_delivery(value: Any, where: str, *, api: bool, provider: str) -> str:
    """A panel seat's delivery: ``sync``, or ``batch`` for a paid API seat whose provider has a
    Batch API adapter. Anything else raises :class:`UnsupportedDelivery`."""
    if value not in DELIVERIES:
        raise UnsupportedDelivery(f"{where}: delivery must be one of {DELIVERIES}, got {value!r}")
    if value == BATCH:
        if not api:
            raise UnsupportedDelivery(
                f"{where}: delivery 'batch' is only valid for cli_mode 'api' seats"
            )
        if provider not in BATCH_PROVIDERS:
            raise UnsupportedDelivery(
                f"{where}: provider {provider!r} has no Batch API; delivery 'batch' needs one "
                f"of {BATCH_PROVIDERS}"
            )
    return value
