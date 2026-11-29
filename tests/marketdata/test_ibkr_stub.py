import pytest

from mi.marketdata import IbkrAdapter
from mi.marketdata.base import EodAdapter


def test_ibkr_is_an_interface_stub():
    a = IbkrAdapter()
    assert isinstance(a, EodAdapter) and a.source == "ibkr"
    with pytest.raises(NotImplementedError, match="December"):
        a.eod("SPY")
