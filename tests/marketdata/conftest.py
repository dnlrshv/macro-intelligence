import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pandas as pd
import pytest

from mi.core.settings import get_settings
from mi.marketdata import HttpFetcher

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "marketdata"
NOW = pd.Timestamp("2026-10-28T12:00:00Z")


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def fixture_json(name: str):
    return json.loads(fixture_text(name))


class FakeNet:
    """httpx MockTransport recording every request; no real network."""

    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []

        def wrapped(req: httpx.Request) -> httpx.Response:
            self.requests.append(req)
            return handler(req)

        self.fetcher = HttpFetcher(
            httpx.Client(transport=httpx.MockTransport(wrapped)), sleep=lambda s: None
        )


@pytest.fixture
def net():
    def make(handler) -> FakeNet:
        return FakeNet(handler)

    return make


@pytest.fixture
def clock():
    return lambda: NOW.to_pydatetime()


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "data-root"
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    get_settings.cache_clear()
    try:
        yield root
    finally:
        get_settings.cache_clear()
