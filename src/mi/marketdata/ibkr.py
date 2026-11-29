"""IBKR adapter interface — STUB. Implemented in December (see docs/02-implementation-plan.md)."""

from __future__ import annotations

from datetime import date

from mi.marketdata.base import EodAdapter

NOT_IMPLEMENTED = "IBKR adapter is a stub; the implementation lands in December"


class IbkrAdapter(EodAdapter):
    """Interface only. Same `eod` contract as Yahoo/Stooq (see `frames.EOD_COLUMNS`),
    with `source == "ibkr"`."""

    source = "ibkr"

    def eod(self, symbol: str, start: date | str | None = None, end: date | str | None = None):
        raise NotImplementedError(NOT_IMPLEMENTED)
