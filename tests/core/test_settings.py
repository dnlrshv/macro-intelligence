from pathlib import Path

import pytest

from mi.core.settings import DEFAULT_DATA_ROOT, Settings, normalise_pg_dsn


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (
        "MI_DATA_ROOT",
        "MI_PG_DSN",
        "MI_ALLOW_ANY_DATA_ROOT",
        "MI_QUOTA_STATUS_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_defaults(clean_env: pytest.MonkeyPatch) -> None:
    s = Settings()
    assert s.data_root == Path("/Volumes/mi-archive/market-intelligence") == DEFAULT_DATA_ROOT
    assert s.pg_dsn is None
    assert s.allow_any_data_root is False
    assert s.quota_status_path is None


def test_env_overrides(clean_env: pytest.MonkeyPatch, tmp_path: Path) -> None:
    snap_path = tmp_path / "quota_status.json"
    clean_env.setenv("MI_DATA_ROOT", str(tmp_path))
    clean_env.setenv("MI_PG_DSN", "postgresql+psycopg://u@h:5432/db")
    clean_env.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    clean_env.setenv("MI_QUOTA_STATUS_PATH", str(snap_path))
    s = Settings()
    assert s.data_root == tmp_path
    assert s.pg_dsn == "postgresql+psycopg://u@h:5432/db"
    assert s.allow_any_data_root is True
    assert s.quota_status_path == snap_path


@pytest.mark.parametrize("raw", ["0", "false", "no", ""])
def test_allow_any_data_root_falsey(clean_env: pytest.MonkeyPatch, raw: str) -> None:
    if raw:
        clean_env.setenv("MI_ALLOW_ANY_DATA_ROOT", raw)
    assert Settings().allow_any_data_root is False


def test_dsn_is_normalised_to_psycopg() -> None:
    assert normalise_pg_dsn("postgresql://a@b/c") == "postgresql+psycopg://a@b/c"
    assert normalise_pg_dsn("postgres://a@b/c") == "postgresql+psycopg://a@b/c"
    assert Settings(pg_dsn="postgres://a@b/c").pg_dsn == "postgresql+psycopg://a@b/c"


def test_dsn_not_in_repr(clean_env: pytest.MonkeyPatch) -> None:
    s = Settings(pg_dsn="postgresql+psycopg://user:secret@h/db")
    assert "secret" not in repr(s)


def test_require_pg_dsn(clean_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="MI_PG_DSN"):
        Settings().require_pg_dsn()
    assert Settings(pg_dsn="postgresql+psycopg://x/y").require_pg_dsn().endswith("/y")
