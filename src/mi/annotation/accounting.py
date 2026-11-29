"""Process-shared annotation reservations, kept exclusively under the guarded data root."""

from __future__ import annotations

import fcntl
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

from mi.annotation.panel import SeatConfig
from mi.core.guard import check_data_root
from mi.core.settings import Settings
from mi.llm.quota import (
    FUTURE_SKEW_TOLERANCE,
    MAX_SNAPSHOT_AGE,
    UNUSABLE_CONFIDENCES,
    QuotaSnapshot,
)
from mi.llm.sandbox import append_private, read_private, write_private

STATE_FILE = "cache/annotation/quota.json"
LOCK_FILE = "cache/annotation/quota.lock"


@dataclass(frozen=True)
class QuotaIdentity:
    pool: str
    as_of: str
    reset: str

    @classmethod
    def from_snapshot(
        cls,
        seat: SeatConfig,
        snapshot: QuotaSnapshot,
        *,
        now: datetime | None = None,
        max_age: timedelta = MAX_SNAPSHOT_AGE,
    ) -> QuotaIdentity:
        """Resolve a window for lookup, or require a live window when importing usage.

        Existing charges remain readable after freshness expires. Mutations must pass
        their evaluation time so an unusable window cannot consume a baseline or write.
        Quota exhaustion/reservations do not invalidate the window for completed work.
        """
        pool = seat.quota_pool
        status, window_status = snapshot.resolve_pool_status(pool)
        reset = window_status.resets_at if window_status else None
        if now is not None and (
            status is None
            or window_status is None
            or window_status.pct_used is None
            or status.confidence in UNUSABLE_CONFIDENCES
            or reset is None
            or reset <= now
            or min(max_age, MAX_SNAPSHOT_AGE) <= timedelta()
            or not -FUTURE_SKEW_TOLERANCE <= now - status.as_of <= min(max_age, MAX_SNAPSHOT_AGE)
        ):
            return cls(pool.pool_id.casefold(), "", "")
        return cls(
            pool.pool_id.casefold(),
            status.as_of.isoformat() if status else "",
            reset.isoformat() if reset else "",
        )


@dataclass
class Charge:
    seat: str
    pool: str
    as_of: str
    reset: str
    docs: int
    cap: int
    completed_at: str | None = None
    baseline: bool = False


@dataclass
class AccountingState:
    charges: dict[str, Charge] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: str | None) -> AccountingState:
        if raw is None:
            return cls()
        try:
            payload = json.loads(raw)
            if payload["version"] != 1 or not isinstance(payload["charges"], dict):
                raise ValueError("invalid version or charges")
            charges = {}
            for key, value in payload["charges"].items():
                charge = Charge(**value)
                if (
                    any(
                        not isinstance(getattr(charge, name), str) or not getattr(charge, name)
                        for name in ("seat", "pool", "as_of", "reset")
                    )
                    or type(charge.docs) is not int
                    or charge.docs <= 0
                    or type(charge.baseline) is not bool
                    or type(charge.cap) is not int
                    or charge.cap <= 0
                ):
                    raise ValueError("invalid charge")
                for timestamp in (charge.as_of, charge.reset, charge.completed_at):
                    if timestamp is not None:
                        parsed = datetime.fromisoformat(timestamp)
                        if parsed.utcoffset() is None:
                            raise ValueError("naive timestamp")
                charges[key] = charge
            return cls(charges)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid annotation quota accounting state") from exc

    def weekly_used(self, seat: str, identity: QuotaIdentity) -> int:
        return sum(
            c.docs
            for c in self.charges.values()
            if c.seat == seat and c.pool == identity.pool and c.reset == identity.reset
        )

    def pool_share_used(self, identity: QuotaIdentity) -> Fraction:
        return sum(
            (
                Fraction(c.docs, c.cap)
                for c in self.charges.values()
                if not c.baseline
                and c.pool == identity.pool
                and c.reset == identity.reset
                and (
                    c.as_of == identity.as_of
                    or c.completed_at is None
                    or (
                        identity.as_of
                        and datetime.fromisoformat(c.completed_at)
                        >= datetime.fromisoformat(identity.as_of)
                    )
                )
            ),
            Fraction(),
        )

    def seed(self, seat: SeatConfig, identity: QuotaIdentity, count: int) -> bool:
        """Persist imported weekly usage once; it predates this snapshot's allowance."""
        if count <= 0 or not identity.as_of or not identity.reset:
            return False
        key = "baseline:" + json.dumps([seat.name, identity.pool, identity.reset])
        previous = self.charges.get(key)
        if previous and previous.docs >= count:
            return False
        self.charges[key] = Charge(
            seat.name,
            identity.pool,
            identity.as_of,
            identity.reset,
            count,
            max(1, seat.weekly_cap),
            identity.as_of,
            baseline=True,
        )
        return True

    def reserve(self, seat: SeatConfig, identity: QuotaIdentity, count: int) -> str:
        token = uuid4().hex
        self.charges[token] = Charge(
            seat.name, identity.pool, identity.as_of, identity.reset, count, seat.weekly_cap
        )
        return token


class QuotaAccounting:
    """Serialize read/check/reserve with flock; atomic private-file replacement persists charges.

    Pending reservations survive worker death and remain charged through the quota reset.
    Completed charges carry into snapshots taken before the completion. Only processes
    using this same data root and cooperating filesystem locks participate in enforcement.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings

    @contextmanager
    def locked(self) -> Iterator[tuple[Path, AccountingState]]:
        root = check_data_root(self.settings or Settings())
        with append_private(root, LOCK_FILE) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield root, AccountingState.parse(read_private(root, STATE_FILE))
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def save(self, root: Path, state: AccountingState, *, now: datetime) -> None:
        if check_data_root(self.settings or Settings()) != root:
            raise ValueError("annotation data root changed during accounting")
        # Retain the entire live weekly window: replaying an old snapshot must not
        # replenish it. Expired windows cannot authorize work and may be discarded.
        charges = {
            key: charge
            for key, charge in state.charges.items()
            if datetime.fromisoformat(charge.reset) > now
        }
        write_private(
            root,
            STATE_FILE,
            json.dumps(
                {
                    "version": 1,
                    "charges": {key: asdict(charge) for key, charge in charges.items()},
                }
            ),
        )
        state.charges = charges
