"""Resources shared by all test packages, isolated for each xdist worker."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool
from xdist.scheduler.loadgroup import LoadGroupScheduling

from mi.core.settings import get_settings, normalise_pg_dsn
from mi.db.engine import make_engine

_LARGE_MODULE_THRESHOLD = 300
_CHUNK_SIZE = 400
_SHARED_PG_DSN_PACKAGES = (
    "tests/collectors/email/",
    "tests/db/",
    "tests/importers/",
    "tests/resolution/",
)
_SERIAL_OPS_MODULES = frozenset(
    {
        "tests/ops/test_backup_drill.py",
        "tests/ops/test_cli.py",
        "tests/ops/test_drill_target.py",
        "tests/ops/test_shell.py",
    }
)
_DB_FIXTURES = frozenset(
    {
        "backfill_dsn",
        "briefs_conn",
        "briefs_engine",
        "clean_backfill_rows",
        "clean_jobs",
        "conn",
        "corpus",
        "db",
        "engine",
        "health_engine",
        "institutional_engine",
        "new_database",
        "pg",
        "pg_dsn",
        "retrieval_engine",
        "scratch_dsn",
        "session",
        "source",
    }
)

_ACTIVE_WORKER_DB: _WorkerDB | None = None
_COLLECTED_SCOPES: dict[int, dict[str, str]] = {}
_SCOPES_DIRS: dict[int, Path] = {}


def _is_loadgroup(config: pytest.Config) -> bool:
    return bool(getattr(config.option, "loadgroup", False)) or (
        getattr(config.option, "dist", "no") == "loadgroup"
    )


def _shared_pg_dsn_group(rel: str) -> str | None:
    for prefix in _SHARED_PG_DSN_PACKAGES:
        if rel.startswith(prefix):
            return prefix.rstrip("/")
    return None


def _is_stateful_module(module_items: Sequence[pytest.Item]) -> bool:
    for item in module_items:
        if item.get_closest_marker("db") is not None:
            return True
        if _DB_FIXTURES.intersection(getattr(item, "fixturenames", ())):
            return True
    return False


def _explicit_xdist_group(item: pytest.Item) -> str | None:
    iter_markers = getattr(item, "iter_markers", None)
    if callable(iter_markers):
        marks = list(iter_markers("xdist_group"))
    else:
        mark = item.get_closest_marker("xdist_group")
        marks = [mark] if mark is not None else []
    gnames: set[str] = set()
    for mark in marks:
        args = getattr(mark, "args", ())
        kwargs = getattr(mark, "kwargs", {})
        name = args[0] if len(args) > 0 else kwargs.get("name", "default")
        gnames.add(str(name))
    if gnames:
        return "_".join(sorted(gnames))
    return None


def _compute_item_scopes(config: pytest.Config, items: Sequence[pytest.Item]) -> dict[str, str]:
    by_module: dict[Path, list[pytest.Item]] = defaultdict(list)
    scopes: dict[str, str] = {}
    for item in items:
        explicit = _explicit_xdist_group(item)
        if explicit is not None:
            scopes[item.nodeid] = explicit
        elif item.get_closest_marker("serial") is not None or "pg_bin" in getattr(
            item, "fixturenames", ()
        ):
            scopes[item.nodeid] = "serial"
        else:
            by_module[Path(item.path)].append(item)

    for path, module_items in by_module.items():
        try:
            rel = path.relative_to(config.rootpath).as_posix()
        except ValueError:
            rel = path.as_posix()
        pkg_group = _shared_pg_dsn_group(rel)
        if pkg_group is not None:
            for item in module_items:
                scopes[item.nodeid] = pkg_group
        elif len(module_items) > _LARGE_MODULE_THRESHOLD and not _is_stateful_module(module_items):
            for idx, item in enumerate(module_items):
                scopes[item.nodeid] = f"{rel}:{idx // _CHUNK_SIZE}"
        else:
            for item in module_items:
                scopes[item.nodeid] = rel
    return scopes


def _compute_nodeid_scopes(collection: Sequence[str]) -> dict[str, str]:
    by_module: dict[str, list[str]] = defaultdict(list)
    scopes: dict[str, str] = {}
    for nodeid in collection:
        if nodeid.rfind("@") > nodeid.rfind("]"):
            scopes[nodeid] = nodeid.split("@")[-1]
            continue
        rel = nodeid.split("::", 1)[0]
        if rel in _SERIAL_OPS_MODULES:
            scopes[nodeid] = "serial"
        else:
            by_module[rel].append(nodeid)

    for rel, module_nodeids in by_module.items():
        pkg_group = _shared_pg_dsn_group(rel)
        if pkg_group is not None:
            for nodeid in module_nodeids:
                scopes[nodeid] = pkg_group
        elif len(module_nodeids) > _LARGE_MODULE_THRESHOLD and rel.startswith("tests/scoring/"):
            for idx, nodeid in enumerate(module_nodeids):
                scopes[nodeid] = f"{rel}:{idx // _CHUNK_SIZE}"
        else:
            for nodeid in module_nodeids:
                scopes[nodeid] = rel
    return scopes


class _MILoadGroupScheduling(LoadGroupScheduling):
    """LoadGroupScheduling compatible with pytest 9.2+ without mutating Item._id."""

    def __init__(self, config: pytest.Config, log: Any = None) -> None:
        super().__init__(config, log)
        self._scope_by_nodeid: dict[str, str] = {}

    def _load_collected_scopes(self) -> dict[str, str]:
        in_proc = _COLLECTED_SCOPES.get(id(self.config))
        if in_proc:
            return dict(in_proc)
        scopes_dir = _SCOPES_DIRS.get(id(self.config))
        if scopes_dir is not None and scopes_dir.is_dir():
            for path in sorted(scopes_dir.glob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except OSError:
                    continue
                if isinstance(data, dict) and data:
                    return {str(k): str(v) for k, v in data.items()}
        return {}

    def _split_scope(self, nodeid: str) -> str:
        if nodeid.rfind("@") > nodeid.rfind("]"):
            return super()._split_scope(nodeid)
        if not self._scope_by_nodeid and self.collection:
            self._scope_by_nodeid = self._load_collected_scopes() or _compute_nodeid_scopes(
                self.collection
            )
        return self._scope_by_nodeid.get(nodeid, nodeid.rsplit("::", 1)[0])


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Default ``pytest -n N`` to ``--dist loadgroup`` so shared DBs and clusters never race."""
    numprocesses = getattr(config.option, "numprocesses", None)
    if numprocesses and getattr(config.option, "dist", "no") in ("no", "load"):
        config.option.dist = "loadgroup"
        config.option.distload = False
        config.option.loadgroup = True
    elif getattr(config.option, "dist", "no") == "loadgroup":
        config.option.loadgroup = True


@pytest.hookimpl
def pytest_configure_node(node: Any) -> None:
    scopes_dir = _SCOPES_DIRS.get(id(node.config))
    if scopes_dir is None:
        scopes_dir = Path(tempfile.mkdtemp(prefix="mi-xdist-scopes-"))
        _SCOPES_DIRS[id(node.config)] = scopes_dir
    node.workerinput["mi_scopes_file"] = str(scopes_dir / f"{node.gateway.id}.json")


@pytest.hookimpl
def pytest_unconfigure(config: pytest.Config) -> None:
    _COLLECTED_SCOPES.pop(id(config), None)
    scopes_dir = _SCOPES_DIRS.pop(id(config), None)
    if scopes_dir is not None:
        shutil.rmtree(scopes_dir, ignore_errors=True)


@pytest.hookimpl(tryfirst=True)
def pytest_xdist_make_scheduler(config: pytest.Config, log: Any) -> Any:
    if config.getvalue("dist") == "loadgroup":
        return _MILoadGroupScheduling(config, log)
    return None


class _WorkerDB:
    """Lazy per-worker database provisioner with unconditional DSN isolation.

    As soon as a worker session starts (`activate()`), ``MI_TEST_PG_DSN`` is
    rewritten to the worker's private database URL so no test or fixture (static,
    dynamic, or future) can ever observe or touch the caller-supplied database.
    The physical database on the server is created lazily on first use.
    """

    def __init__(self, dsn: str | None, *, worker: str, run_id: str) -> None:
        self.dsn = dsn
        self.worker = worker
        self.run_id = run_id
        self.admin: Any = None
        self.created = False
        self.provisioned = False
        self.activated = False
        self._ensuring = False
        self.name: str | None = None
        self.quoted = ""
        self.admin_dsn: str | None = None
        self.worker_dsn: str | None = None
        if dsn:
            url = make_url(normalise_pg_dsn(dsn))
            # Leave room for package fixtures' scratch suffixes (Postgres limit: 63 bytes).
            self.name = f"{(url.database or 'mi_test')[:12]}_{self.run_id}_{self.worker}"
            self.quoted = '"' + self.name.replace('"', '""') + '"'
            self.admin_dsn = url.render_as_string(hide_password=False)
            self.worker_dsn = url.set(database=self.name).render_as_string(hide_password=False)

    def activate(self) -> None:
        if not self.worker_dsn:
            return
        os.environ["MI_TEST_PG_DSN"] = self.worker_dsn
        get_settings.cache_clear()
        self.activated = True

    def ensure(self) -> None:
        if self.provisioned or self._ensuring or not self.admin_dsn or not self.worker_dsn:
            return
        self._ensuring = True
        try:
            self.admin = make_engine(
                self.admin_dsn,
                isolation_level="AUTOCOMMIT",
                poolclass=NullPool,
            )
            try:
                with self.admin.connect() as conn:
                    conn.exec_driver_sql(f"CREATE DATABASE {self.quoted}")
                self.created = True
            finally:
                self.admin.dispose()
            if not self.activated:
                os.environ["MI_TEST_PG_DSN"] = self.worker_dsn
                get_settings.cache_clear()
            self.provisioned = True
        finally:
            self._ensuring = False

    def close(self) -> None:
        if self.created and self.admin is not None:
            try:
                with self.admin.connect() as conn:
                    conn.exec_driver_sql(f"DROP DATABASE IF EXISTS {self.quoted} WITH (FORCE)")
            finally:
                self.admin.dispose()
                self.created = False


@event.listens_for(Engine, "do_connect")
def _ensure_worker_db_on_connect(
    _dialect: Any, _conn_rec: Any, _cargs: Any, cparams: dict[str, Any]
) -> None:
    worker_db = _ACTIVE_WORKER_DB
    if worker_db is None or worker_db.provisioned or worker_db._ensuring or not worker_db.name:
        return
    dbname = cparams.get("dbname") or cparams.get("database")
    if isinstance(dbname, str) and (
        dbname == worker_db.name or dbname.startswith(f"{worker_db.name}_")
    ):
        worker_db.ensure()


@pytest.hookimpl(tryfirst=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef[Any], request: pytest.FixtureRequest
) -> None:
    worker_db = _ACTIVE_WORKER_DB
    if worker_db is not None and not worker_db.provisioned and fixturedef.argname in _DB_FIXTURES:
        worker_db.ensure()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    worker_db = _ACTIVE_WORKER_DB
    if (
        worker_db is not None
        and not worker_db.provisioned
        and (
            item.get_closest_marker("db") is not None
            or _DB_FIXTURES.intersection(getattr(item, "fixturenames", ()))
        )
    ):
        worker_db.ensure()


@pytest.fixture(scope="module", autouse=True)
def _clear_settings_cache_per_module() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="session", autouse=True)
def _worker_resources(
    tmp_path_factory: pytest.TempPathFactory,
    request: pytest.FixtureRequest | None = None,
) -> Iterator[None]:
    """Give workers private databases and data roots before package fixtures start.

    Keep the supplied database untouched in xdist runs. ``MI_TEST_PG_DSN`` is
    rewritten unconditionally to the worker's private database at session start,
    while the physical database is created lazily on first use.
    """
    global _ACTIVE_WORKER_DB
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if not worker:
        yield
        return

    previous = {name: os.environ.get(name) for name in ("MI_TEST_PG_DSN", "MI_DATA_ROOT", "LANG")}
    # macOS PostgreSQL 18 postmaster aborts startup if LANG/LC_ALL is unset in the environment.
    os.environ.setdefault("LANG", "en_US.UTF-8")
    root = tmp_path_factory.mktemp("mi-data")
    os.environ["MI_DATA_ROOT"] = str(root)
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID", "")[:8]
    worker_db = _WorkerDB(previous["MI_TEST_PG_DSN"], worker=worker, run_id=run_id)
    prev_active = _ACTIVE_WORKER_DB
    _ACTIVE_WORKER_DB = worker_db
    try:
        worker_db.activate()
        get_settings.cache_clear()
        yield
    finally:
        _ACTIVE_WORKER_DB = prev_active
        try:
            worker_db.close()
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            get_settings.cache_clear()


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep each module's stateful fixture users in serial order on one worker.

    - Tests marked ``@pytest.mark.serial`` (or using ``pg_bin`` to start scratch Postgres
      clusters) share a single ``serial`` xdist group so concurrent ephemeral postmasters
      never contend for macOS SysV shared memory or ephemeral ports.
    - Stateless mega-modules (>300 items, e.g. ``tests/scoring/test_timestamp_*.py`` with
      21k+ parametrized cases) are split into fixed-size chunks so ``--dist loadgroup``
      balances them across all workers without O(N^2) single-item scheduling overhead.
    - All other modules are grouped by file path so module/session DB fixtures stay ordered.
    """
    if not _is_loadgroup(config):
        return

    scopes = _compute_item_scopes(config, items)
    for item in items:
        if _explicit_xdist_group(item) is None:
            item.add_marker(pytest.mark.xdist_group(name=scopes[item.nodeid]))

    _COLLECTED_SCOPES[id(config)] = scopes
    workerinput = getattr(config, "workerinput", None)
    if isinstance(workerinput, dict) and "mi_scopes_file" in workerinput:
        scopes_path = Path(workerinput["mi_scopes_file"])
        scopes_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = scopes_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(scopes), encoding="utf-8")
        tmp_path.replace(scopes_path)
