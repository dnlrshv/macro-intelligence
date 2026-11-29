import socket
from collections.abc import Iterator

import pytest

from mi.core.settings import get_settings
from tests.annotation.conftest import engine as annotation_engine
from tests.annotation.conftest import pg_dsn  # noqa: F401
from tests.work_window_clock import host_work_clock  # noqa: F401


@pytest.fixture(autouse=True)
def guarded_offline_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    get_settings.cache_clear()
    original = socket.socket.connect

    def connect(sock, address):
        if (
            isinstance(address, tuple)
            and address[0] in {"localhost", "127.0.0.1", "::1"}
            and address[1] == 55433
        ):
            return original(sock, address)
        raise AssertionError(f"external network forbidden: {address}")

    monkeypatch.setattr(socket.socket, "connect", connect)
    yield
    get_settings.cache_clear()


@pytest.fixture
def session(request) -> Iterator:
    from sqlalchemy.orm import Session

    with Session(request.getfixturevalue("engine")) as session:
        yield session
        session.rollback()


@pytest.fixture
def engine(request):
    yield from annotation_engine.__wrapped__(request.getfixturevalue("pg_dsn"))
