from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.db.models import Forecast, ForecastType, Person, Price, SeriesBinding, Target
from tests.db.conftest import engine, pg_dsn, scratch_dsn  # noqa: F401


@pytest.fixture
def db(engine):  # noqa: F811
    with engine.connect() as conn, conn.begin() as transaction:
        yield conn
        transaction.rollback()


def target(db, *, kind="commodity", **kw):
    uid = uuid.uuid4().hex
    values = {
        "id": f"TEST.{uid}",
        "kind": kind,
        "name": "Fixture target",
        "region": "US",
        "asset_class": "energy",
        "unit": "index",
        "sign_convention": "direct",
        "reference_period": "monthly",
    }
    values.update(kw)
    with Session(db) as s, s.begin():
        t = Target(**values)
        s.add(t)
        s.flush()
        s.add(
            SeriesBinding(
                target_id=t.id,
                vendor="fixture",
                symbol=t.id,
                calc="first_print" if kind == "macro" else "total_return",
                unit=t.unit,
            )
        )
        s.flush()
        s.expunge(t)
    return t


def forecast(db, t, *, made="2020-01-01", end="2020-04-01", **kw):
    with Session(db) as s, s.begin():
        if "person_id" not in kw and "institution_id" not in kw:
            p = Person(name="Fixture analyst")
            s.add(p)
            s.flush()
            kw["person_id"] = p.id
        values = {
            "forecast_key": "fk1:" + uuid.uuid4().hex * 2,
            "target_id": t.id,
            "forecast_type": ForecastType.DIRECTION,
            "direction": 1,
            "made_at": pd.Timestamp(made, tz="UTC"),
            "horizon_end": None if end is None else pd.Timestamp(end, tz="UTC"),
            "horizon_explicit": end is not None,
        }
        values.update(kw)
        f = Forecast(**values)
        s.add(f)
        s.flush()
        s.expunge(f)
    return f


def level_conversion(db, t, *, factor=1.0):
    """Explicitly map fixture target levels to one dated outcome binding's scale."""
    with Session(db) as s, s.begin():
        binding = s.scalar(select(SeriesBinding).where(SeriesBinding.target_id == t.id))
        conversion = {"source_unit": t.unit, "factor": factor}
        s.get(Target, t.id).meta = {
            **t.meta,
            "price_level_conversions": {str(binding.id): conversion},
        }
        return str(binding.id)


def prices(
    db,
    t,
    *,
    start="2017-01-01",
    end="2024-01-02",
    anchors=None,
    rising=False,
    seed=7,
    vendor="fixture",
    symbol=None,
    missing_dates=(),
):
    dates = pd.date_range(start, end, tz="UTC")
    rng = np.random.default_rng(seed)
    if rising:
        # Strictly positive but varying returns: permabull hit rate and base rate = 1.
        values = 100 * np.exp(np.cumsum(rng.uniform(0.0001, 0.001, len(dates))))
    else:
        values = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, len(dates))))
    series = pd.Series(values, index=dates)
    if anchors:
        for day, value in anchors.items():
            series.loc[pd.Timestamp(day, tz="UTC")] = value
    series = series.drop([pd.Timestamp(day, tz="UTC") for day in missing_dates])
    with Session(db) as s, s.begin():
        s.add_all(
            [
                Price(
                    vendor=vendor,
                    symbol=t.id if symbol is None else symbol,
                    field="total_return",
                    as_of=at.to_pydatetime(),
                    known_at=at.to_pydatetime(),
                    value=value,
                )
                for at, value in series.items()
            ]
        )
    return series


def quote(db, t, *, kind="forward", value=105, made="2019-12-31", end="2020-04-01"):
    with Session(db) as s, s.begin():
        b = SeriesBinding(
            target_id=t.id, vendor="fixture", symbol=f"{t.id}.{kind}", calc=kind, unit=t.unit
        )
        s.add(b)
        s.add(
            Price(
                vendor="fixture",
                symbol=b.symbol,
                field=kind,
                value=value,
                known_at=pd.Timestamp(made, tz="UTC"),
                as_of=pd.Timestamp(end, tz="UTC"),
            )
        )
