"""Append-only event log (the table refuses UPDATE, DELETE and TRUNCATE)."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from mi.core.ids import uuid7
from mi.db.engine import Bind, connection_for

_INSERT = text(
    """
    INSERT INTO events (id, kind, entity_type, entity_id, actor, payload)
    VALUES (:id, :kind, :entity_type, :entity_id, :actor, :payload)
    """
).bindparams(bindparam("payload", type_=JSONB))


def record_event(
    bind: Bind,
    kind: str,
    *,
    entity_type: str | None = None,
    entity_id: str | uuid.UUID | None = None,
    actor: str | None = None,
    payload: dict[str, Any] | None = None,
) -> uuid.UUID:
    """Append one event; returns its id (UUIDv7, so ids sort by time)."""
    if not kind:
        raise ValueError("event kind must be non-empty")
    event_id = uuid7()
    with connection_for(bind) as conn:
        conn.execute(
            _INSERT,
            {
                "id": event_id,
                "kind": kind,
                "entity_type": entity_type,
                "entity_id": str(entity_id) if entity_id is not None else None,
                "actor": actor,
                "payload": payload or {},
            },
        )
    return event_id
