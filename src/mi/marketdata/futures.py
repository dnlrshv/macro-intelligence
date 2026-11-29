"""Continuous-futures roll note.

Vendor "continuous" contracts (Yahoo `CL=F`, Stooq `cl.f`) splice successive front-month
contracts WITHOUT back-adjustment: the series jumps by the calendar spread at every roll,
and `adj_close == close`. Daily returns across a roll date are therefore not tradable
returns, and the series is a price proxy, not a total-return (roll-yield-inclusive) index.
"""

from __future__ import annotations

ROLL_NOTE = (
    "continuous front-month futures, unadjusted: price jumps at contract rolls by the "
    "calendar spread; returns spanning a roll are not tradable returns and the series "
    "excludes roll yield (not a total-return index)"
)


def is_continuous_future(symbol: str) -> bool:
    s = symbol.lower()
    return s.endswith("=f") or s.endswith(".f")


def roll_note(symbol: str) -> str | None:
    return ROLL_NOTE if is_continuous_future(symbol) else None
