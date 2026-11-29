from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

FAKE_CLI = Path(__file__).parent / "fakebin" / "fake_cli.py"
SAFE_PATH = "/usr/bin:/bin"


@pytest.fixture(autouse=True)
def _no_real_providers(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Make real CLIs unreachable and drop API keys, so no test can make a real model call."""
    if request.node.get_closest_marker("network"):
        return
    from mi.llm.providers import login

    monkeypatch.setattr(login, "keychain_read", lambda *args: None)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.delenv("BABA_API_KEY", raising=False)
    # Fake CLI tests must never stage the operator's actual file credentials either.
    for variable in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "QWEN_HOME"):
        source = tmp_path / "session-logins" / variable
        source.mkdir(parents=True)
        monkeypatch.setenv(variable, str(source))
    monkeypatch.setenv("PATH", SAFE_PATH)
    for key in list(os.environ):
        if key.startswith("MI_LLM_") or key.startswith("MI_OPENAI_COMPAT_"):
            monkeypatch.delenv(key)


@pytest.fixture(autouse=True)
def schema_fetches(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """URLs something tried to open with urllib, as jsonschema's default registry does to fetch
    a referenced schema. Outside network tests each attempt fails instead of going out."""
    fetched: list[str] = []
    if request.node.get_closest_marker("network"):
        return fetched

    def refuse(url: Any, *args: Any, **kwargs: Any) -> None:
        fetched.append(getattr(url, "full_url", url))
        raise OSError(f"test tried to fetch {fetched[-1]}")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    return fetched


@pytest.fixture
def user_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Explicit fixture for tests exercising user login/settings paths outside MI_DATA_ROOT."""
    home = tmp_path / "user-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    return root


class FakeCLI:
    def __init__(self, path: Path) -> None:
        self.path = path

    def set(self, *responses: dict[str, Any]) -> FakeCLI:
        self.path.with_name(self.path.name + ".scenario.json").write_text(json.dumps(responses))
        return self

    @property
    def calls(self) -> list[dict[str, Any]]:
        log = self.path.with_name(self.path.name + ".calls.jsonl")
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.fixture
def fake_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", f"{bindir}:{SAFE_PATH}")
    return bindir


@pytest.fixture
def fake_cli(fake_bin: Path, data_root: Path) -> Callable[..., FakeCLI]:
    def install(name: str, *responses: dict[str, Any]) -> FakeCLI:
        target = fake_bin / name
        source = FAKE_CLI.read_text()
        target.write_text(f"#!{sys.executable}\n{source}")
        target.chmod(0o755)
        return FakeCLI(target).set(*(responses or ({"stdout": ""},)))

    return install


@pytest.fixture
def expire_after_start(monkeypatch):
    """Exercise real timeout/kill/drain code only once the fake CLI signals startup.

    Give startup two minutes, then advance only the runner's deadline clock. This avoids
    sleeps and machine-speed assumptions while keeping every startup/output assertion.
    """
    import time
    from types import SimpleNamespace

    from mi.llm import sandbox

    def install(ready):
        def monotonic():
            return time.monotonic() + (3600 if ready() else 0)

        monkeypatch.setattr(sandbox, "time", SimpleNamespace(monotonic=monotonic, sleep=time.sleep))

    return install


# --- Q9b paid-API fixtures ------------------------------------------------------------------
# A migrated template database is built once per worker; every DB test gets a fresh clone, so
# the append-only cost ledger and call log of one test never leak into another.


@pytest.fixture(scope="session")
def pg_dsn() -> str:
    from mi.core.settings import normalise_pg_dsn

    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MI_TEST_PG_DSN is not set")
    return normalise_pg_dsn(dsn)


def _admin_engine(pg_dsn: str) -> Any:
    from sqlalchemy.pool import NullPool

    from mi.db.engine import make_engine

    return make_engine(pg_dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)


def _drop(pg_dsn: str, name: str) -> None:
    from sqlalchemy import text

    admin = _admin_engine(pg_dsn)
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def llm_template_db(pg_dsn: str) -> Iterator[str]:
    import uuid

    from sqlalchemy import text
    from sqlalchemy.engine import make_url

    from mi.db import migrate

    name = f"mi_llm_tmpl_{uuid.uuid4().hex[:16]}"
    admin = _admin_engine(pg_dsn)
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
    finally:
        admin.dispose()
    try:
        migrate.upgrade(make_url(pg_dsn).set(database=name).render_as_string(hide_password=False))
        yield name
    finally:
        _drop(pg_dsn, name)


@pytest.fixture
def engine(pg_dsn: str, llm_template_db: str) -> Iterator[Any]:
    """A fresh, migrated database (cloned from the template) for one test."""
    import uuid

    from sqlalchemy import text
    from sqlalchemy.engine import make_url
    from sqlalchemy.pool import NullPool

    from mi.db.engine import make_engine

    name = f"mi_llm_{uuid.uuid4().hex[:16]}"
    admin = _admin_engine(pg_dsn)
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}" TEMPLATE "{llm_template_db}"'))
    finally:
        admin.dispose()
    bound = make_engine(
        make_url(pg_dsn).set(database=name).render_as_string(hide_password=False),
        poolclass=NullPool,
    )
    try:
        yield bound
    finally:
        bound.dispose()
        _drop(pg_dsn, name)


@pytest.fixture
def paid_root(data_root: Path) -> Path:
    """``data_root`` with 0600 API key files, budgets for every account and prices for every
    test model (packaged table plus DeepSeek and a local OpenAI-compatible model)."""
    from api_fakes import setup_paid_root

    return setup_paid_root(data_root)


@pytest.fixture(autouse=True)
def _forget_loaded_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loaded API keys are process-global for redaction; start every test without any."""
    from mi.llm import secrets

    monkeypatch.setattr(secrets, "_loaded", set())
