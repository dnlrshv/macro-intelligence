import numpy as np
import pandas as pd
import pytest


def _series(values, start="2000-01-03") -> pd.Series:
    values = np.asarray(values, dtype=float)
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


def _random_walk(n, mu=0.0, sigma=0.01, seed=0, start="2000-01-03", s0=100.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(mu, sigma, n)
    return _series(s0 * np.exp(np.cumsum(r)), start=start)


@pytest.fixture
def series():
    return _series


@pytest.fixture
def random_walk():
    return _random_walk
