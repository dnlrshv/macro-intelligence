"""Commands for importing and fetching Q3b price vintages."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

import typer

marketdata_app = typer.Typer(no_args_is_help=True, help="Load bitemporal market data.")


def _store(points, source: str, manifest: dict, *, vendor: str | None = None) -> int:
    from sqlalchemy.orm import Session

    from mi.core.guard import check_data_root
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.marketdata.q3b import new_vintage, persist_prices, record_backfill_range

    settings = get_settings()
    check_data_root(settings)
    cutoff = datetime.now(UTC)
    manifest = {**manifest, "source": source, "vintage_created_at": cutoff.isoformat()}
    vintage = new_vintage(source, cutoff, manifest)
    source_key = f"{source}:{','.join(sorted({point.symbol for point in points}))}"
    engine = make_engine(settings.require_pg_dsn())
    try:
        with Session(engine) as session, session.begin():
            written = persist_prices(session, points, vintage, vendor=vendor)
            checkpoint = record_backfill_range(
                session,
                source_key=source_key,
                points=points,
                manifest=vintage.manifest,
                completed_at=cutoff,
            )
            backfill_range = (
                [checkpoint.date_from.isoformat(), checkpoint.date_to.isoformat()]
                if checkpoint is not None
                else None
            )
    finally:
        engine.dispose()
    typer.echo(
        json.dumps(
            {
                "vintage_id": str(vintage.id),
                "points": written,
                "source": source,
                "backfill_range": backfill_range,
            }
        )
    )
    return written


@marketdata_app.command("import-prices")
def import_prices_cmd(
    path: Annotated[Path, typer.Argument(help="CSV or Parquet export inside MI_DATA_ROOT.")],
) -> None:
    """Import a trading-bot prices_all export as an immutable bitemporal vintage."""
    from mi.marketdata.q3b import read_export

    points, manifest = read_export(path, imported_at=datetime.now(UTC))
    _store(points, "prices_all", manifest)


@marketdata_app.command("moex")
def moex_cmd(
    symbol: Annotated[str, typer.Argument(help="MOEX security or index symbol.")],
    start: Annotated[str | None, typer.Option(help="First date, YYYY-MM-DD.")] = None,
    end: Annotated[str | None, typer.Option(help="Last date, YYYY-MM-DD.")] = None,
    market: Annotated[str, typer.Option(help="MOEX market: shares or index.")] = "shares",
) -> None:
    """Fetch paced MOEX ISS daily OHLCV bars (aggregate bars are not main opens)."""
    from mi.core.guard import check_data_root
    from mi.marketdata.q3b import MoexIssAdapter

    if market not in {"shares", "index"}:
        raise typer.BadParameter(
            "market must be shares or index; use the ofz command for OFZ yields"
        )
    start_date = _parse_cli_date(start) if start else None
    end_date = _parse_cli_date(end) if end else None
    check_data_root()
    with MoexIssAdapter() as adapter:
        points, manifest = adapter.daily_bars(symbol, start=start_date, end=end_date, market=market)
    _store(points, "moex_iss", manifest, vendor="moex_iss")


@marketdata_app.command("ofz")
def ofz_cmd(
    symbol: Annotated[str, typer.Argument(help="MOEX ISS OFZ security or benchmark symbol.")],
    start: Annotated[str | None, typer.Option(help="First date, YYYY-MM-DD.")] = None,
    end: Annotated[str | None, typer.Option(help="Last date, YYYY-MM-DD.")] = None,
) -> None:
    """Fetch daily MOEX ISS OFZ yields with explicit percentage-point units."""
    from mi.core.guard import check_data_root
    from mi.marketdata.q3b import MoexIssAdapter

    start_date = _parse_cli_date(start) if start else None
    end_date = _parse_cli_date(end) if end else None
    check_data_root()
    with MoexIssAdapter() as adapter:
        points, manifest = adapter.ofz_yields(symbol, start=start_date, end=end_date)
    _store(points, "moex_iss", manifest, vendor="moex_iss")


@marketdata_app.command("cbr-fixing")
def cbr_fixing_cmd(
    day: Annotated[str, typer.Argument(help="CBR effective date, YYYY-MM-DD.")],
    valid_until: Annotated[
        str,
        typer.Option(
            "--valid-until",
            help="Exclusive end of the fixing interval, with timezone (for example 2026-11-16T00:00:00+03:00).",
        ),
    ],
) -> None:
    """Fetch USD/RUB and CNY/RUB reference fixings for an explicit validity interval."""
    from mi.core.guard import check_data_root
    from mi.marketdata.q3b import CbrAdapter

    day_date = _parse_cli_date(day)
    try:
        until_at = datetime.fromisoformat(valid_until)
    except ValueError as exc:
        raise typer.BadParameter("--valid-until must be an ISO timestamp") from exc
    if until_at.tzinfo is None or until_at.utcoffset() is None:
        raise typer.BadParameter("--valid-until must include a timezone")
    check_data_root()
    with CbrAdapter() as adapter:
        points, manifest = adapter.daily_fixings(day_date, valid_until=until_at)
    _store(points, "cbr", manifest, vendor="cbr")


def _parse_cli_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(f"invalid date {value!r}; expected YYYY-MM-DD") from exc
