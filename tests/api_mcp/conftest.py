import pytest

from mi.core.settings import Settings
from tests.briefs.conftest import briefs_engine  # noqa: F401


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_API_TOKEN", "test-secret")
    return Settings(data_root=tmp_path / "data", allow_any_data_root=True)
