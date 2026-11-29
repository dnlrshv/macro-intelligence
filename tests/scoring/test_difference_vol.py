"""The level-difference helper has an explicit exclusive reaction-window boundary."""

import numpy as np
import pytest

from mi.scoring.series import ScoringDataError, trailing_difference_vol, trailing_vol


def test_daily_bp_differences_allow_zero_and_negative_levels():
    levels = np.cumsum(np.tile([-2.0, 3.0], 40)) - 30
    assert trailing_difference_vol(levels, 65) == pytest.approx(
        np.std(np.diff(levels[4:65]), ddof=1)
    )


def test_difference_vol_excludes_anchor_future_and_older_than_sixty_changes():
    levels = np.cumsum(np.tile([-2.0, 3.0], 50))
    expected = trailing_difference_vol(levels, 70)
    changed = levels.copy()
    changed[70:] = 100000
    changed[:9] = -100000
    assert trailing_difference_vol(changed, 70) == expected
    changed[69] += 5
    assert trailing_difference_vol(changed, 70) != expected


def test_twenty_daily_changes_need_twenty_one_pre_anchor_levels():
    levels = np.cumsum(np.tile([-2.0, 3.0], 40))
    with pytest.raises(ScoringDataError, match=r"20.*19"):
        trailing_difference_vol(levels, 20)
    assert trailing_difference_vol(levels, 21) == pytest.approx(
        np.std(np.diff(levels[:21]), ddof=1)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pos": -1},
        {"pos": 90},
        {"pos": True},
        {"pos": 25, "window": 19},
        {"pos": 25, "min_observations": 1},
    ],
)
def test_difference_vol_rejects_invalid_boundaries(kwargs):
    with pytest.raises(ValueError):
        trailing_difference_vol(np.arange(80.0), **kwargs)


@pytest.mark.parametrize("levels", [np.zeros(80), np.full(80, np.nan), np.full(80, np.inf)])
def test_difference_vol_rejects_zero_or_invalid_history(levels):
    with pytest.raises(ScoringDataError):
        trailing_difference_vol(levels, 70)


def test_existing_log_return_helper_still_includes_pos():
    levels = np.exp(np.cumsum(np.tile([0.01, -0.02], 40)))
    assert trailing_vol(levels, 65, 60) == pytest.approx(
        np.std(np.diff(np.log(levels[5:66])), ddof=1)
    )
    changed = levels.copy()
    changed[65] *= 4
    assert trailing_vol(changed, 65, 60) != trailing_vol(levels, 65, 60)
