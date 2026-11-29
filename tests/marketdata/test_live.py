"""Live provider smoke tests. Never run in CI (`-m "not network"`); run manually."""

import os

import pytest

from mi.marketdata import (
    EcbAdapter,
    FredAdapter,
    ImfAdapter,
    OecdAdapter,
    SnbAdapter,
    StooqAdapter,
    YahooAdapter,
)

pytestmark = pytest.mark.network


def test_live_yahoo():
    assert not YahooAdapter().eod("SPY", "2025-01-02", "2025-01-10").empty


def test_live_stooq():
    assert not StooqAdapter().eod("spy.us", "2025-01-02", "2025-01-10").empty


def test_live_ecb():
    assert not EcbAdapter().series("EXR", "D.USD.EUR.SP00.A", "2025-01-02", "2025-01-10").empty


def test_live_snb():
    assert not SnbAdapter().cube("devkum", "2025-01", "2025-02").empty


def test_live_oecd():
    assert (
        not OecdAdapter()
        .dataset("OECD.SDD.STES,DSD_STES@DF_CLI", "USA.M.LI...AA...H", "2024-01", "2024-03")
        .empty
    )


def test_live_imf():
    assert not ImfAdapter().series("IMF.STA,CPI", "USA.CPI.CP01.IX.M", "2024-01", "2024-03").empty


@pytest.mark.skipif(not os.environ.get("FRED_API_KEY"), reason="FRED_API_KEY not set")
def test_live_fred_first_print():
    assert not FredAdapter().first_print("GDPC1", "2024-01-01", "2024-06-30").empty
