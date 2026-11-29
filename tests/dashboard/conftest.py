"""Offline dashboard tests; only the designated local database may be contacted."""

import socket

import pytest
from tests.health.conftest import health_engine, pg_dsn  # noqa: F401

from mi.core.settings import get_settings


@pytest.fixture(autouse=True)
def offline_dashboard(monkeypatch):
    original = socket.socket.connect

    def connect(sock, address):
        if (
            isinstance(address, tuple)
            and address[0] in {"localhost", "127.0.0.1", "::1"}
            and address[1] == 55433
        ):
            return original(sock, address)
        raise AssertionError(f"network forbidden: {address}")

    monkeypatch.setattr(socket.socket, "connect", connect)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
