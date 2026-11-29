import pandas as pd
import pytest

from mi.marketdata import total_return_index


def idx(*d):
    return pd.to_datetime(list(d))


def test_total_return_reinvests_dividends_on_ex_date():
    close = pd.Series([100.0, 98.0, 99.0], index=idx("2024-01-02", "2024-01-03", "2024-01-04"))
    div = pd.Series([2.0], index=idx("2024-01-03"))
    tr = total_return_index(close, div)
    # day 2: (98 + 2) / 100 = 1.0 -> flat; day 3: 99/98
    assert tr.iloc[0] == pytest.approx(100.0)
    assert tr.iloc[1] == pytest.approx(100.0)
    assert tr.iloc[2] == pytest.approx(100.0 * 99 / 98)


def test_without_dividends_equals_price_return():
    close = pd.Series([50.0, 55.0, 44.0], index=idx("2024-01-02", "2024-01-03", "2024-01-04"))
    tr = total_return_index(close, None, base=1.0)
    assert list(tr) == pytest.approx([1.0, 1.1, 0.88])


def test_dividend_outside_index_ignored_and_base_scales():
    close = pd.Series([10.0, 10.0], index=idx("2024-01-02", "2024-01-03"))
    div = pd.Series([1.0], index=idx("2023-06-01"))
    assert list(total_return_index(close, div, base=200.0)) == [200.0, 200.0]


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        total_return_index(pd.Series([1.0, 0.0], index=idx("2024-01-02", "2024-01-03")))
    with pytest.raises(ValueError):
        total_return_index(pd.Series([1.0, 1.0], index=idx("2024-01-03", "2024-01-02")))


def test_empty():
    assert total_return_index(pd.Series([], dtype="float64")).empty


def test_multiple_dividends_on_one_ex_date_are_summed():
    close = pd.Series([100.0, 98.0], index=idx("2024-01-02", "2024-01-03"))
    div = pd.Series([1.0, 1.0], index=idx("2024-01-03", "2024-01-03"))  # ordinary + special
    tr = total_return_index(close, div)
    assert tr.iloc[1] == pytest.approx(100.0)  # (98 + 2) / 100


def test_string_indexed_dividends_are_aligned_not_silently_dropped():
    close = pd.Series([100.0, 98.0, 99.0], index=idx("2024-01-02", "2024-01-03", "2024-01-04"))
    div = pd.Series([2.0], index=["2024-01-03"])
    tr = total_return_index(close, div)
    assert tr.iloc[1] == pytest.approx(100.0)  # (98 + 2) / 100, not 98 / 100
    assert tr.iloc[2] == pytest.approx(100.0 * 99 / 98)


@pytest.mark.parametrize(
    ("close_tz", "dividend_tz"),
    [("UTC", "America/New_York"), ("America/New_York", "UTC")],
)
def test_different_aware_timezones_preserve_dividend_calendar_labels(close_tz, dividend_tz):
    close = pd.Series([100.0, 98.0], index=pd.date_range("2024-01-02", periods=2, tz=close_tz))
    dividends = pd.Series(
        [1.0, 1.0], index=pd.DatetimeIndex(["2024-01-03", "2024-01-03"], tz=dividend_tz)
    )
    original = dividends.copy()

    result = total_return_index(close, dividends)

    assert result.tolist() == [100.0, 100.0]
    pd.testing.assert_index_equal(result.index, close.index)
    pd.testing.assert_series_equal(dividends, original)
