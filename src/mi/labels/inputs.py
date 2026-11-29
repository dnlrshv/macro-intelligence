"""Translate existing Q3b vintages and dated registry bindings into Q3a inputs."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import UTC, date
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.db.models import SeriesBinding
from mi.labels.assets import AssetPlan
from mi.labels.policy import Asset, LevelSeries, Point, ReferenceFixing
from mi.marketdata.q3b import vintage_points

UNITS = {"percentage_points": "percent", "fractional_rate": "fraction", "basis_points": "bp"}


class VintageInputs:
    def __init__(self, session: Session, vintage_id):
        self.vintage, self.rows = vintage_points(session, vintage_id)
        self.bindings = list(session.scalars(select(SeriesBinding)))
        self.streams = {}
        for row in self.rows:
            self.streams.setdefault((row.vendor, row.symbol, row.field), []).append(row)

    def describe(self, plan: AssetPlan, at: date) -> dict:
        bindings = [
            b
            for b in self.bindings
            if b.target_id == plan.target_id
            and b.calc != "total_return"
            and (b.valid_from is None or b.valid_from <= at)
            and (b.valid_to is None or b.valid_to >= at)
        ]
        if plan.kind == "price" and any(b.calc == "reference_rate" for b in bindings):
            # Q2b declares reference FX explicitly; it has no tradable open.
            if plan.market != "MOEX":
                raise ValueError("reference-rate bindings require the reviewed MOEX sampling clock")
            plan = replace(plan, kind="reference_fx")
        symbols = {plan.symbol, *(b.symbol for b in bindings)}
        field = {"equity": "adjusted_open", "yield": "yield", "reference_fx": "close"}.get(
            plan.kind, "open"
        )
        # Context price levels never inherit ETF/total-return proxy bindings. Other
        # context assets retain the actual dated registry symbols (e.g. RUOFZ10Y).
        if plan.id in {"SPX", "IMOEX", "USD/RUB", "DXY", "Brent"}:
            symbols = {plan.symbol}
            if plan.id == "SPX":
                symbols.add("^GSPC")
            bindings = [
                b for b in bindings if b.symbol.casefold() in {s.casefold() for s in symbols}
            ]
        symbols_folded = {symbol.casefold() for symbol in symbols}

        def stream_bindings(key):
            # The plan symbol is an alias for its target's dated registry streams.
            # Use this identity both for preference and for all binding safeguards.
            return [
                b
                for b in bindings
                if b.symbol.casefold() == key[1].casefold()
                or plan.symbol.casefold() == key[1].casefold()
            ]

        candidates = [
            key for key in self.streams if key[1].casefold() in symbols_folded and key[2] == field
        ]
        preferred = [
            key for key in candidates if any(b.vendor == key[0] for b in stream_bindings(key))
        ]
        candidates = preferred or candidates
        if len(candidates) > 1:
            raise ValueError(
                f"ambiguous price streams for {plan.id}; use an unambiguous vintage/binding"
            )
        stream = candidates[0] if candidates else None
        rows = self.streams.get(stream, [])
        expected = "reference_fixing" if plan.kind == "reference_fx" else "main_open"
        basis = "dividend_adjusted_open" if plan.kind == "equity" else expected
        if not rows:
            # A close/raw equity is evidence of unavailable basis, not an adjusted open.
            other = [r for r in self.rows if r.symbol.casefold() in symbols_folded]
            if other and plan.kind != "reference_fx":
                basis = "unavailable"
        elif any(
            r.basis != expected
            or r.session != ("reference_fx" if plan.kind == "reference_fx" else "main")
            for r in rows
        ):
            basis = "unavailable"
        if plan.kind == "equity" and any(r.adjustment_factor is None for r in rows):
            basis = "unavailable"
        units = {r.unit for r in rows}
        unit = "price"
        if plan.kind == "yield":
            if rows and (len(units) != 1 or next(iter(units)) not in UNITS):
                raise ValueError(f"yield stream {plan.id} requires consistent explicit units")
            unit = UNITS[next(iter(units))] if rows else "percent"
        selected_bindings = [
            {
                "id": str(b.id),
                "vendor": b.vendor,
                "symbol": b.symbol,
                "valid_from": b.valid_from.isoformat() if b.valid_from else None,
                "valid_to": b.valid_to.isoformat() if b.valid_to else None,
                "quote_direction": b.quote_direction,
            }
            for b in (stream_bindings(stream) if stream else [])
        ]
        # SQL row order is not identity: equivalent registry snapshots must rerun.
        selected_bindings.sort(key=lambda binding: binding["id"])
        if any(b["quote_direction"] != "direct" for b in selected_bindings):
            raise ValueError("reaction labels require direct-quote price inputs")
        return {
            "plan": asdict(plan),
            "asset": asdict(Asset(plan.id, plan.kind, unit, basis)),
            "stream": list(stream) if stream else None,
            "bindings": selected_bindings,
            "vintage_id": str(self.vintage.id),
            "cutoff": self.vintage.cutoff.astimezone(UTC).isoformat(),
        }

    def series(self, description: dict) -> LevelSeries:
        asset = Asset(**description["asset"])
        stream = description["stream"]
        rows = self.streams.get(tuple(stream), []) if stream else []
        bindings = description["bindings"]
        market_timezone = ZoneInfo(
            "Europe/Moscow" if description["plan"]["market"] == "MOEX" else "America/New_York"
        )
        if bindings:
            # Dated bindings constrain every endpoint/history sample, not just anchor lookup.
            rows = [
                r
                for r in rows
                if any(
                    (
                        b["valid_from"] is None
                        or r.as_of.astimezone(market_timezone).date()
                        >= date.fromisoformat(b["valid_from"])
                    )
                    and (
                        b["valid_to"] is None
                        or r.as_of.astimezone(market_timezone).date()
                        <= date.fromisoformat(b["valid_to"])
                    )
                    for b in bindings
                )
            ]
        if asset.kind == "reference_fx":
            return LevelSeries(
                asset,
                fixings=tuple(
                    ReferenceFixing(
                        r.as_of.astimezone(UTC),
                        r.valid_until.astimezone(UTC),
                        r.value,
                        r.published_at.astimezone(UTC) if r.published_at else None,
                        r.known_at.astimezone(UTC),
                    )
                    for r in rows
                    if r.valid_until is not None
                ),
            )
        return LevelSeries(
            asset,
            points=tuple(
                Point(r.as_of.astimezone(UTC), r.value, r.known_at.astimezone(UTC)) for r in rows
            ),
        )
