from collections.abc import Iterator

import pytest

from mi.core.settings import get_settings
from tests.work_window_clock import host_work_clock  # noqa: F401


@pytest.fixture(autouse=True)
def _isolate_mi_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """CI exports MI_ALLOW_ANY_DATA_ROOT=1 etc.; core tests must not inherit it."""
    for name in ("MI_DATA_ROOT", "MI_PG_DSN", "MI_ALLOW_ANY_DATA_ROOT"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
