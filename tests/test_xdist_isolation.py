"""Focused regression tests for xdist worker isolation, DB pool/drop safety, and scheduling."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from _pytest.nodeid import NodeId
from psycopg.errors import DuplicateDatabase, InsufficientPrivilege
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.pool import NullPool

import tests.annotation.conftest as annotation_conftest
import tests.backfill.conftest as backfill_conftest
import tests.briefs.conftest as briefs_conftest
import tests.collectors.conftest as collectors_conftest
import tests.conftest as root_conftest
import tests.core.conftest as core_conftest
import tests.db.conftest as db_conftest
import tests.extraction.conftest as extraction_conftest
import tests.health.conftest as health_conftest
import tests.importers.conftest as importers_conftest
import tests.institutional.conftest as institutional_conftest
import tests.ops.conftest as ops_conftest
import tests.registry.conftest as registry_conftest
import tests.retrieval.conftest as retrieval_conftest
from mi.core.settings import get_settings


def _mock_admin(
    *,
    create_error: BaseException | None = None,
    use_execute: bool = False,
) -> tuple[MagicMock, list[str]]:
    admin = MagicMock()
    statements: list[str] = []
    conn = admin.connect.return_value.__enter__.return_value

    def _record(stmt: object, *_args: object, **_kwargs: object) -> None:
        text_stmt = str(stmt)
        statements.append(text_stmt)
        if text_stmt.startswith("CREATE DATABASE") and create_error is not None:
            raise create_error

    if use_execute:
        conn.execute.side_effect = _record
    else:
        conn.exec_driver_sql.side_effect = _record
    return admin, statements


def test_db_engine_deduplicates_per_dsn_and_disposes_on_last_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = "postgresql+psycopg://tester@127.0.0.1:55433/mi_dedupe_test"
    reset = MagicMock()
    upgrade = MagicMock()
    created_engine = MagicMock()
    factory = MagicMock(return_value=created_engine)
    monkeypatch.setattr(db_conftest, "reset_database", reset)
    monkeypatch.setattr(db_conftest.migrate, "upgrade", upgrade)
    monkeypatch.setattr(db_conftest, "make_engine", factory)
    monkeypatch.setattr(db_conftest, "_ENGINES", {})
    monkeypatch.setattr(db_conftest, "_ENGINE_REFS", {})

    gen1 = db_conftest.engine.__wrapped__(dsn)
    gen2 = db_conftest.engine.__wrapped__(dsn)

    eng1 = next(gen1)
    eng2 = next(gen2)
    assert eng1 is created_engine
    assert eng2 is created_engine
    reset.assert_called_once_with(dsn)
    upgrade.assert_called_once_with(dsn)
    factory.assert_called_once_with(dsn, poolclass=NullPool)

    gen1.close()
    created_engine.dispose.assert_not_called()

    gen2.close()
    created_engine.dispose.assert_called_once_with()
    assert db_conftest._ENGINES == {}
    assert db_conftest._ENGINE_REFS == {}


def test_admin_engines_use_nullpool_and_dispose_immediately_after_create(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = "postgresql+psycopg://tester@127.0.0.1:55433/mi_source"
    admin, statements = _mock_admin()
    bound = MagicMock()
    factory = MagicMock(side_effect=[admin, bound])
    monkeypatch.setattr(institutional_conftest, "make_engine", factory)
    monkeypatch.setattr(institutional_conftest.migrate, "upgrade", MagicMock())
    monkeypatch.setenv("MI_TEST_PG_DSN", dsn)

    gen = institutional_conftest.institutional_engine.__wrapped__()
    yielded = next(gen)
    assert yielded is bound
    # Admin engine must already be disposed before the fixture yields to the test session.
    admin.dispose.assert_called_once_with()
    factory.assert_any_call(dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    isolated_dsn = factory.call_args_list[1].args[0]
    factory.assert_any_call(isolated_dsn, poolclass=NullPool)
    assert len(statements) == 1 and statements[0].startswith('CREATE DATABASE "mi_institutional_')

    gen.close()
    bound.dispose.assert_called_once_with()
    assert admin.dispose.call_count == 2
    assert len(statements) == 2 and statements[1].startswith(
        'DROP DATABASE IF EXISTS "mi_institutional_'
    )


def test_scratch_dsn_and_health_engine_do_not_skip_on_connection_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = "postgresql+psycopg://tester@127.0.0.1:55433/mi_source"
    too_many_clients = OperationalError(
        "CREATE DATABASE",
        {},
        Exception("FATAL: sorry, too many clients already"),
    )

    for module, fn_name in (
        (db_conftest, "scratch_dsn"),
        (health_conftest, "health_engine"),
    ):
        admin, statements = _mock_admin(create_error=too_many_clients, use_execute=True)
        monkeypatch.setattr(module, "make_engine", MagicMock(return_value=admin))
        gen = getattr(module, fn_name).__wrapped__(dsn)
        with pytest.raises(OperationalError, match="too many clients already"):
            next(gen)
        assert len(statements) == 1
        assert not any("DROP DATABASE" in s for s in statements)
        admin.dispose.assert_called_once_with()

    # Genuine InsufficientPrivilege must still skip cleanly without dropping.
    priv_err = ProgrammingError(
        "CREATE DATABASE",
        {},
        InsufficientPrivilege("permission denied to create database"),
    )
    for module, fn_name in (
        (db_conftest, "scratch_dsn"),
        (health_conftest, "health_engine"),
    ):
        admin, statements = _mock_admin(create_error=priv_err, use_execute=True)
        monkeypatch.setattr(module, "make_engine", MagicMock(return_value=admin))
        gen = getattr(module, fn_name).__wrapped__(dsn)
        with pytest.raises(pytest.skip.Exception, match="cannot create"):
            next(gen)
        assert len(statements) == 1
        assert not any("DROP DATABASE" in s for s in statements)
        admin.dispose.assert_called_once_with()


@pytest.mark.parametrize(
    ("kind", "use_execute"),
    [
        ("worker_db", False),
        ("institutional", False),
        ("registry", False),
        ("annotation", True),
        ("briefs", True),
        ("collectors", True),
        ("retrieval", True),
        ("extraction", True),
        ("backfill", True),
    ],
)
def test_create_database_collision_fails_loudly_without_dropping_existing_db(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    use_execute: bool,
) -> None:
    dsn = "postgresql+psycopg://tester@127.0.0.1:55433/mi_collision_source"
    collision = ProgrammingError(
        "CREATE DATABASE",
        {},
        DuplicateDatabase("database already exists"),
    )
    admin, statements = _mock_admin(create_error=collision, use_execute=use_execute)
    monkeypatch.setenv("MI_TEST_PG_DSN", dsn)

    if kind == "worker_db":
        monkeypatch.setattr(root_conftest, "make_engine", MagicMock(return_value=admin))
        worker_db = root_conftest._WorkerDB(dsn, worker="gw0", run_id="12345678")
        with pytest.raises(ProgrammingError, match="already exists"):
            worker_db.ensure()
        worker_db.close()
        assert os.environ["MI_TEST_PG_DSN"] == dsn
    elif kind == "institutional":
        monkeypatch.setattr(institutional_conftest, "make_engine", MagicMock(return_value=admin))
        gen = institutional_conftest.institutional_engine.__wrapped__()
        with pytest.raises(ProgrammingError, match="already exists"):
            next(gen)
    elif kind == "registry":
        monkeypatch.setattr(registry_conftest, "make_engine", MagicMock(return_value=admin))
        gen = registry_conftest.engine.__wrapped__(dsn)
        with pytest.raises(ProgrammingError, match="already exists"):
            next(gen)
    elif kind == "annotation":
        monkeypatch.setattr(annotation_conftest, "make_engine", MagicMock(return_value=admin))
        gen = annotation_conftest.engine.__wrapped__(dsn)
        with pytest.raises(ProgrammingError, match="already exists"):
            next(gen)
    elif kind == "briefs":
        monkeypatch.setattr(briefs_conftest, "make_engine", MagicMock(return_value=admin))
        gen = briefs_conftest.briefs_engine.__wrapped__()
        with pytest.raises(ProgrammingError, match="already exists"):
            next(gen)
    elif kind == "collectors":
        monkeypatch.setattr(collectors_conftest, "make_engine", MagicMock(return_value=admin))
        gen = collectors_conftest.scratch_dsn.__wrapped__()
        with pytest.raises(ProgrammingError, match="already exists"):
            next(gen)
    elif kind == "retrieval":
        monkeypatch.setattr(retrieval_conftest, "make_engine", MagicMock(return_value=admin))
        gen = retrieval_conftest.retrieval_engine.__wrapped__()
        with pytest.raises(ProgrammingError, match="already exists"):
            next(gen)
    elif kind == "extraction":
        monkeypatch.setattr(extraction_conftest, "make_engine", MagicMock(return_value=admin))
        gen = extraction_conftest.engine.__wrapped__()
        with pytest.raises(ProgrammingError, match="already exists"):
            next(gen)
    elif kind == "backfill":
        monkeypatch.setattr(backfill_conftest, "make_engine", MagicMock(return_value=admin))
        gen = backfill_conftest.backfill_dsn.__wrapped__()
        with pytest.raises(ProgrammingError, match="already exists"):
            next(gen)

    assert len(statements) == 1
    assert statements[0].startswith("CREATE DATABASE")
    assert not any("DROP DATABASE" in s for s in statements)
    admin.dispose.assert_called_once_with()


def test_no_conftest_or_fixture_references_mi_postgres_dsn_or_pg_dsn_fallback(
    pytestconfig: pytest.Config,
) -> None:
    tests_root = pytestconfig.rootpath / "tests"
    conftest_paths = sorted(tests_root.rglob("conftest.py"))
    assert len(conftest_paths) >= 20

    for path in conftest_paths:
        rel = path.relative_to(pytestconfig.rootpath).as_posix()
        source = path.read_text(encoding="utf-8")
        assert "MI_POSTGRES_DSN" not in source, f"{rel} must not reference MI_POSTGRES_DSN"

        tree = ast.parse(source, filename=rel)
        for node in ast.walk(tree):
            # Forbid reading MI_PG_DSN or MI_POSTGRES_DSN via os.environ.get(...) or os.environ[...]
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "get" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and arg0.value in (
                        "MI_POSTGRES_DSN",
                        "MI_PG_DSN",
                    ):
                        raise AssertionError(f"{rel} reads {arg0.value} via .get()")
            elif isinstance(node, ast.Subscript):
                slc = node.slice
                if isinstance(slc, ast.Constant) and slc.value in (
                    "MI_POSTGRES_DSN",
                    "MI_PG_DSN",
                ):
                    raise AssertionError(f"{rel} subscripts {slc.value}")


@pytest.mark.parametrize("test_dsn", [None, ""])
def test_worker_resources_and_package_fixtures_never_fall_back_to_mi_postgres_dsn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
    test_dsn: str | None,
) -> None:
    prod_dsn = "postgresql+psycopg://127.0.0.1:55433/runtime_prod"
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.setenv("PYTEST_XDIST_TESTRUNUID", "deadbeefcafebabe")
    monkeypatch.setenv("MI_POSTGRES_DSN", prod_dsn)
    monkeypatch.setenv("MI_PG_DSN", prod_dsn)
    if test_dsn is None:
        monkeypatch.delenv("MI_TEST_PG_DSN", raising=False)
    else:
        monkeypatch.setenv("MI_TEST_PG_DSN", test_dsn)

    factory = MagicMock()
    for mod in (
        root_conftest,
        annotation_conftest,
        backfill_conftest,
        briefs_conftest,
        collectors_conftest,
        db_conftest,
        extraction_conftest,
        institutional_conftest,
        ops_conftest,
        registry_conftest,
        retrieval_conftest,
    ):
        monkeypatch.setattr(mod, "make_engine", factory)

    fake_request = SimpleNamespace(
        session=SimpleNamespace(items=[SimpleNamespace(fixturenames=("pg_dsn",))])
    )

    gen = root_conftest._worker_resources.__wrapped__(tmp_path_factory, fake_request)  # type: ignore[arg-type]
    next(gen)
    try:
        assert os.environ.get("MI_TEST_PG_DSN") == test_dsn
        assert os.environ.get("MI_POSTGRES_DSN") == prod_dsn

        for fn, is_gen in (
            (db_conftest.pg_dsn.__wrapped__, False),
            (annotation_conftest.pg_dsn.__wrapped__, False),
            (ops_conftest.pg_dsn.__wrapped__, False),
            (registry_conftest.pg_dsn.__wrapped__, False),
            (collectors_conftest.scratch_dsn.__wrapped__, True),
            (backfill_conftest.backfill_dsn.__wrapped__, True),
            (retrieval_conftest.retrieval_engine.__wrapped__, True),
            (briefs_conftest.briefs_engine.__wrapped__, True),
            (extraction_conftest.engine.__wrapped__, True),
            (institutional_conftest.institutional_engine.__wrapped__, True),
        ):
            with pytest.raises(pytest.skip.Exception, match="MI_TEST_PG_DSN is not set"):
                res = fn()
                if is_gen:
                    next(res)

        factory.assert_not_called()
        assert os.environ.get("MI_POSTGRES_DSN") == prod_dsn
    finally:
        gen.close()
    assert os.environ.get("MI_POSTGRES_DSN") == prod_dsn


def test_worker_resources_lazy_db_sets_worker_dsn_unconditionally_without_connecting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    unreachable = "postgresql+psycopg://127.0.0.1:1/mi_test"
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw1")
    monkeypatch.setenv("PYTEST_XDIST_TESTRUNUID", "abcdef0123456789")
    monkeypatch.setenv("MI_TEST_PG_DSN", unreachable)
    factory = MagicMock()
    monkeypatch.setattr(root_conftest, "make_engine", factory)
    non_db_request = SimpleNamespace(
        session=SimpleNamespace(items=[SimpleNamespace(fixturenames=("tmp_path",))])
    )

    gen = root_conftest._worker_resources.__wrapped__(tmp_path_factory, non_db_request)  # type: ignore[arg-type]
    next(gen)
    try:
        # Even when no static _DB_FIXTURES are in session.items, MI_TEST_PG_DSN is
        # immediately rewritten to the worker's private database URL.
        assert (
            os.environ["MI_TEST_PG_DSN"] == "postgresql+psycopg://127.0.0.1:1/mi_test_abcdef01_gw1"
        )
        factory.assert_not_called()
    finally:
        gen.close()
    assert os.environ.get("MI_TEST_PG_DSN") == unreachable


@pytest.mark.parametrize("trigger", ["dynamic_fixture", "db_marker", "do_connect"])
def test_worker_db_provisions_lazily_on_dynamic_fixtures_db_marker_and_do_connect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
    trigger: str,
) -> None:
    source_dsn = "postgresql+psycopg://tester@127.0.0.1:55433/mi_source"
    expected_worker_db = "mi_source_11223344_gw3"
    expected_worker_dsn = f"postgresql+psycopg://tester@127.0.0.1:55433/{expected_worker_db}"

    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw3")
    monkeypatch.setenv("PYTEST_XDIST_TESTRUNUID", "1122334455667788")
    monkeypatch.setenv("MI_TEST_PG_DSN", source_dsn)

    admin, statements = _mock_admin()
    factory = MagicMock(return_value=admin)
    monkeypatch.setattr(root_conftest, "make_engine", factory)

    # Simulate a session where static fixture inspection found no _DB_FIXTURES entry.
    gen = root_conftest._worker_resources.__wrapped__(tmp_path_factory, None)
    next(gen)
    try:
        assert os.environ["MI_TEST_PG_DSN"] == expected_worker_dsn
        factory.assert_not_called()

        if trigger == "dynamic_fixture":
            fake_fixturedef = SimpleNamespace(argname="session")
            root_conftest.pytest_fixture_setup(fake_fixturedef, SimpleNamespace())  # type: ignore[arg-type]
        elif trigger == "db_marker":
            fake_item = SimpleNamespace(
                fixturenames=("custom_fixture",),
                get_closest_marker=lambda name: object() if name == "db" else None,
            )
            root_conftest.pytest_runtest_setup(fake_item)  # type: ignore[arg-type]
        elif trigger == "do_connect":
            root_conftest._ensure_worker_db_on_connect(
                None, None, [], {"dbname": f"{expected_worker_db}_scratch_abc"}
            )

        factory.assert_called_once_with(
            source_dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool
        )
        assert statements == [f'CREATE DATABASE "{expected_worker_db}"']
        admin.dispose.assert_called_once_with()
    finally:
        gen.close()

    assert statements == [
        f'CREATE DATABASE "{expected_worker_db}"',
        f'DROP DATABASE IF EXISTS "{expected_worker_db}" WITH (FORCE)',
    ]
    assert admin.dispose.call_count == 2
    assert os.environ["MI_TEST_PG_DSN"] == source_dsn


class _FakeItem:
    def __init__(
        self,
        rootpath: Path,
        rel_path: str,
        name: str,
        params: str | None = None,
        *,
        markers: set[str] | None = None,
        xdist_groups: tuple[str, ...] = (),
        fixturenames: tuple[str, ...] = (),
    ) -> None:
        self.path = rootpath / rel_path
        base_id = NodeId(path=rel_path, names=(name,), params=params)
        self._id = base_id
        self._markers = markers or set()
        self._xdist_groups = [pytest.mark.xdist_group(name=g).mark for g in xdist_groups]
        self.fixturenames = fixturenames
        self.added_markers: list[pytest.MarkDecorator] = []

    @property
    def id(self) -> NodeId:
        return self._id

    @property
    def nodeid(self) -> str:
        return str(self._id)

    def get_closest_marker(self, name: str) -> object | None:
        if name == "xdist_group" and self._xdist_groups:
            return self._xdist_groups[0]
        return object() if name in self._markers else None

    def iter_markers(self, name: str | None = None) -> list[pytest.Mark]:
        if name == "xdist_group":
            return list(self._xdist_groups)
        return []

    def add_marker(self, marker: pytest.MarkDecorator) -> None:
        self.added_markers.append(marker)


def test_collection_modifyitems_leaves_serial_runs_untouched_and_preserves_nodeid(
    pytestconfig: pytest.Config,
) -> None:
    serial_cfg = SimpleNamespace(
        rootpath=pytestconfig.rootpath,
        option=SimpleNamespace(loadgroup=False, dist="no"),
    )
    item = _FakeItem(
        pytestconfig.rootpath,
        "tests/backfill/test_extraction_pacing.py",
        "test_case",
        "1-triage",
    )
    root_conftest.pytest_collection_modifyitems(serial_cfg, [item])  # type: ignore[arg-type]
    assert item.added_markers == []
    assert isinstance(item.id, NodeId)
    assert item.nodeid == "tests/backfill/test_extraction_pacing.py::test_case[1-triage]"

    parallel_cfg = SimpleNamespace(
        rootpath=pytestconfig.rootpath,
        option=SimpleNamespace(loadgroup=True, dist="loadgroup"),
    )
    try:
        root_conftest.pytest_collection_modifyitems(parallel_cfg, [item])  # type: ignore[arg-type]
        assert len(item.added_markers) == 1
        assert item.added_markers[0].kwargs == {"name": "tests/backfill/test_extraction_pacing.py"}
        assert isinstance(item.id, NodeId)
        assert item.nodeid == "tests/backfill/test_extraction_pacing.py::test_case[1-triage]"
    finally:
        root_conftest.pytest_unconfigure(parallel_cfg)  # type: ignore[arg-type]


def test_collected_scopes_propagate_to_scheduler_for_serial_pg_bin_xdist_group_and_stateful(
    pytestconfig: pytest.Config,
) -> None:
    controller_cfg = SimpleNamespace(
        rootpath=pytestconfig.rootpath,
        option=SimpleNamespace(loadgroup=True, dist="loadgroup", loadscopereorder=False),
        getvalue=lambda name: "loadgroup" if name == "dist" else None,
    )
    fake_node = SimpleNamespace(
        config=controller_cfg,
        gateway=SimpleNamespace(id="gw0"),
        workerinput={},
    )
    root_conftest.pytest_configure_node(fake_node)
    scopes_file = Path(fake_node.workerinput["mi_scopes_file"])

    worker_cfg = SimpleNamespace(
        rootpath=pytestconfig.rootpath,
        option=SimpleNamespace(loadgroup=True, dist="loadgroup"),
        workerinput=dict(fake_node.workerinput),
    )

    serial_outside_ops = _FakeItem(
        pytestconfig.rootpath,
        "tests/core/test_custom_serial.py",
        "test_marked_serial",
        markers={"serial"},
    )
    pg_bin_outside_ops = _FakeItem(
        pytestconfig.rootpath,
        "tests/grading/test_cluster_user.py",
        "test_uses_pg_bin",
        fixturenames=("pg_bin", "tmp_path"),
    )
    explicit_group_item = _FakeItem(
        pytestconfig.rootpath,
        "tests/llm/test_grouped.py",
        "test_custom_group",
        xdist_groups=("my_custom_scope",),
    )
    stateful_scoring = [
        _FakeItem(
            pytestconfig.rootpath,
            "tests/scoring/test_stateful_db.py",
            "test_db_case",
            str(i),
            markers={"db"} if i == 0 else set(),
        )
        for i in range(450)
    ]
    stateless_scoring = [
        _FakeItem(
            pytestconfig.rootpath,
            "tests/scoring/test_stateless.py",
            "test_pure_case",
            str(i),
        )
        for i in range(450)
    ]

    all_items = [
        serial_outside_ops,
        pg_bin_outside_ops,
        explicit_group_item,
        *stateful_scoring,
        *stateless_scoring,
    ]
    try:
        root_conftest.pytest_collection_modifyitems(worker_cfg, all_items)  # type: ignore[arg-type]
        assert scopes_file.is_file()
        written = json.loads(scopes_file.read_text(encoding="utf-8"))
        assert written[serial_outside_ops.nodeid] == "serial"
        assert written[pg_bin_outside_ops.nodeid] == "serial"
        assert written[explicit_group_item.nodeid] == "my_custom_scope"

        # Simulate the controller scheduler reading the worker's scopes file without in-proc state.
        root_conftest._COLLECTED_SCOPES.pop(id(worker_cfg), None)
        sched = root_conftest._MILoadGroupScheduling.__new__(root_conftest._MILoadGroupScheduling)
        sched.config = controller_cfg  # type: ignore[assignment]
        sched.collection = [it.nodeid for it in all_items]
        sched._scope_by_nodeid = {}

        assert sched._split_scope(serial_outside_ops.nodeid) == "serial"
        assert sched._split_scope(pg_bin_outside_ops.nodeid) == "serial"
        assert sched._split_scope(explicit_group_item.nodeid) == "my_custom_scope"
        # Stateful >300-item module under tests/scoring/ must NOT be chunked across workers.
        assert {sched._split_scope(it.nodeid) for it in stateful_scoring} == {
            "tests/scoring/test_stateful_db.py"
        }
        # Stateless >300-item module IS chunked into 400-item work units.
        assert (
            sched._split_scope(stateless_scoring[0].nodeid) == "tests/scoring/test_stateless.py:0"
        )
        assert (
            sched._split_scope(stateless_scoring[400].nodeid) == "tests/scoring/test_stateless.py:1"
        )
    finally:
        root_conftest.pytest_unconfigure(worker_cfg)  # type: ignore[arg-type]
        root_conftest.pytest_unconfigure(controller_cfg)  # type: ignore[arg-type]
        assert not scopes_file.exists()


def test_xdist_subprocess_schedules_serial_pg_bin_and_stateful_modules_on_single_worker(
    tmp_path: Path,
    pytestconfig: pytest.Config,
) -> None:
    suite = tmp_path / "suite"
    suite.mkdir()
    out_dir = tmp_path / "workers"
    out_dir.mkdir()

    (suite / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    serial: serial group\n    db: db test\n",
        encoding="utf-8",
    )
    (suite / "conftest.py").write_text(
        f"""from __future__ import annotations
import json, os, pathlib, pytest
import sys
sys.path.insert(0, {str(pytestconfig.rootpath)!r})
from tests.conftest import (
    pytest_configure,
    pytest_configure_node,
    pytest_unconfigure,
    pytest_xdist_make_scheduler,
    pytest_collection_modifyitems,
)

@pytest.fixture
def pg_bin(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path

@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    worker = os.environ.get("PYTEST_XDIST_WORKER", "serial")
    rec_dir = pathlib.Path({str(out_dir)!r})
    (rec_dir / f"{{item.name}}.txt").write_text(worker, encoding="utf-8")
""",
        encoding="utf-8",
    )
    (suite / "test_serial_a.py").write_text(
        """import time, pytest
@pytest.mark.serial
def test_serial_from_a():
    time.sleep(0.05)
""",
        encoding="utf-8",
    )
    (suite / "test_serial_b.py").write_text(
        """import time, pytest
@pytest.mark.serial
def test_serial_from_b():
    time.sleep(0.05)

def test_pg_bin_from_b(pg_bin):
    time.sleep(0.05)
""",
        encoding="utf-8",
    )
    (suite / "test_stateful_mod.py").write_text(
        """import time, pytest
pytestmark = pytest.mark.db
def test_stateful_1():
    time.sleep(0.05)
def test_stateful_2():
    time.sleep(0.05)
""",
        encoding="utf-8",
    )

    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_XDIST_")}
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "2", "-p", "no:cacheprovider", str(suite)],
        cwd=str(suite),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"

    recorded = {p.stem: p.read_text(encoding="utf-8").strip() for p in out_dir.glob("*.txt")}
    assert set(recorded) == {
        "test_serial_from_a",
        "test_serial_from_b",
        "test_pg_bin_from_b",
        "test_stateful_1",
        "test_stateful_2",
    }
    # All @pytest.mark.serial and pg_bin tests across files must land on the exact same worker.
    serial_workers = {
        recorded["test_serial_from_a"],
        recorded["test_serial_from_b"],
        recorded["test_pg_bin_from_b"],
    }
    assert len(serial_workers) == 1
    # All tests in a stateful module must land on the exact same worker.
    assert recorded["test_stateful_1"] == recorded["test_stateful_2"]


def test_pytest_configure_forces_loadgroup_when_numprocesses_set() -> None:
    cfg_serial = SimpleNamespace(
        option=SimpleNamespace(numprocesses=None, dist="no", distload=False, loadgroup=False)
    )
    root_conftest.pytest_configure(cfg_serial)  # type: ignore[arg-type]
    assert cfg_serial.option.dist == "no"
    assert cfg_serial.option.loadgroup is False

    cfg_zero = SimpleNamespace(
        option=SimpleNamespace(numprocesses=0, dist="no", distload=False, loadgroup=False)
    )
    root_conftest.pytest_configure(cfg_zero)  # type: ignore[arg-type]
    assert cfg_zero.option.dist == "no"
    assert cfg_zero.option.loadgroup is False

    for n, initial_dist in ((6, "no"), (6, "load"), ("auto", "no")):
        cfg_par = SimpleNamespace(
            option=SimpleNamespace(
                numprocesses=n, dist=initial_dist, distload=True, loadgroup=False
            )
        )
        root_conftest.pytest_configure(cfg_par)  # type: ignore[arg-type]
        assert cfg_par.option.dist == "loadgroup"
        assert cfg_par.option.loadgroup is True
        assert cfg_par.option.distload is False


def test_grouping_prioritizes_shared_pg_dsn_and_db_modules_before_chunking() -> None:
    scoring_items = [
        f"tests/scoring/test_timestamp_confidence.py::test_case[{i}]" for i in range(450)
    ]
    db_large_items = [f"tests/db/sub/test_large_db.py::test_case[{i}]" for i in range(450)]
    ops_serial = ["tests/ops/test_backup_drill.py::test_restore_drill_in_a_scratch_cluster"]
    collection = [*scoring_items, *db_large_items, *ops_serial]

    scopes = root_conftest._compute_nodeid_scopes(collection)
    assert scopes[scoring_items[0]] == "tests/scoring/test_timestamp_confidence.py:0"
    assert scopes[scoring_items[399]] == "tests/scoring/test_timestamp_confidence.py:0"
    assert scopes[scoring_items[400]] == "tests/scoring/test_timestamp_confidence.py:1"
    # Shared pg_dsn packages (including nested subpackages) must never be chunked across workers.
    assert {scopes[n] for n in db_large_items} == {"tests/db"}
    assert scopes[ops_serial[0]] == "serial"


def test_env_isolation_fixtures_clear_get_settings_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for mod in (core_conftest, importers_conftest):
        monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
        monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
        get_settings.cache_clear()
        _ = get_settings()
        assert get_settings.cache_info().currsize == 1

        gen = mod._isolate_mi_env.__wrapped__(monkeypatch)
        next(gen)
        assert get_settings.cache_info().currsize == 0

        monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
        monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
        _ = get_settings()
        assert get_settings.cache_info().currsize == 1

        with pytest.raises(StopIteration):
            next(gen)
        assert get_settings.cache_info().currsize == 0
