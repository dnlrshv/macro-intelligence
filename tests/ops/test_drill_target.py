"""Where a restore writes, whatever a DSN says and however the route to a server changes.

* The drill (`mi ops restore-drill`) takes no target: it restores only into the scratch cluster
  it creates. `--target-dsn`, MI_DRILL_TARGET_DSN, MI_PG_DSN or PG* variables that point at the
  production database change nothing.
* A restore checks, inside the very connection that writes, that it reached the database it
  identified and checked before (and the drill, that this database is in the cluster it
  created). A route that changes in between - another server behind the scratch port, a
  repointed socket symlink - is refused, and the database it now leads to stays as it was.
* Database names reach the client tools inside a quoted connection string: a database called
  ``dbname=X`` or ``postgresql:///X`` is identified, restored into and dumped as itself, never
  as X.

The production database comes from ops/bin/pg-init-cluster: a fresh, empty ``mi`` that passes
the emptiness check, so nothing but the drill's design and the identity checks stands between
a drill and production.
"""

from __future__ import annotations

import contextlib
import getpass
import socket
import subprocess
import threading
import time
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool
from typer.testing import CliRunner

from mi.core.settings import Settings, get_settings
from mi.db.engine import make_engine
from mi.ops import drill as drill_mod
from mi.ops.backup import MANIFEST, OpsSettings, dump_database
from mi.ops.cli import ops_app
from mi.ops.config import OpsConfig
from mi.ops.drill import DRILL_DB, DRILL_USER, RestoreRefused, restore_and_verify, run_drill
from mi.ops.pgtools import (
    DatabaseIdentity,
    database_identity,
    database_is_empty,
    tool_database_identity,
)
from tests.ops.conftest import FakeHost, counts, fake_host_config, free_port, install_rendered

pytestmark = pytest.mark.db

TCP_PASSWORD = "drill-test-pw"  # pg_hba: scram-sha-256 on localhost, peer on the socket


def is_empty(dsn: str) -> bool:
    engine = make_engine(dsn)
    try:
        with engine.connect() as conn:
            return database_is_empty(conn)
    finally:
        engine.dispose()


def identity_of(dsn: str) -> DatabaseIdentity:
    engine = make_engine(dsn)
    try:
        with engine.connect() as conn:
            return database_identity(conn)
    finally:
        engine.dispose()


def row_counts(dsn: str) -> dict[str, int]:
    engine = make_engine(dsn)
    try:
        return counts(engine)
    finally:
        engine.dispose()


@dataclass
class Production:
    cfg: OpsConfig
    pg_bin: Path
    settings: Settings
    ops: OpsSettings

    def dsn(self, database: str, *, host: str | None = None) -> str:
        """Socket DSN like ``cfg.pg_dsn``, for ``database`` and optionally another host path."""
        return (
            f"postgresql+psycopg://{self.cfg.os_user}@/{database}"
            f"?host={host or self.cfg.socket_dir}&port={self.cfg.pg_port}"
        )

    def psql(self, *args: str) -> None:
        subprocess.run(
            [str(self.pg_bin / "psql"), "-X", "-h", str(self.cfg.socket_dir),
             "-p", str(self.cfg.pg_port), "-d", self.cfg.pg_database, "-v", "ON_ERROR_STOP=1",
             *args],
            check=True, capture_output=True,
        )  # fmt: skip


@pytest.fixture
def production(short_tmp: Path, pg_bin: Path, fake_host: FakeHost) -> Iterator[Production]:
    """A running cluster initialised by pg-init-cluster; MI_PG_DSN is its socket DSN."""
    cfg = fake_host_config(
        short_tmp, fake_host.stub_bin, postgres={"bin": str(pg_bin), "port": free_port()}
    )
    install_rendered(cfg, short_tmp / "rendered")
    init = fake_host.run("pg-init-cluster", str(fake_host.env_file), "--apply", timeout=900)
    assert init.returncode == 0, init.stdout + init.stderr
    pg_ctl = [str(pg_bin / "pg_ctl"), "-D", str(cfg.pgdata), "-w", "-t", "300"]
    subprocess.run([*pg_ctl, "-l", str(short_tmp / "pg.log"), "start"], check=True,
                   capture_output=True)  # fmt: skip
    try:
        prod = Production(
            cfg,
            pg_bin,
            Settings(data_root=cfg.data_root, allow_any_data_root=True, pg_dsn=cfg.pg_dsn),
            OpsSettings(pg_root=cfg.pg_root, scratch_dir=short_tmp / "scratch", pg_bin=pg_bin),
        )
        prod.psql("-c", f"ALTER ROLE {cfg.os_user} PASSWORD '{TCP_PASSWORD}'")
        assert is_empty(cfg.pg_dsn)  # a fresh production database passes the emptiness check
        yield prod
    finally:
        subprocess.run([*pg_ctl, "-m", "immediate", "stop"], capture_output=True)


@pytest.mark.serial
def test_drill_never_restores_into_the_production_database(
    production: Production, source: tuple[str, Engine], short_tmp: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    _, src_engine = source
    cfg = production.cfg
    dump_dir = dump_database(src_engine, short_tmp / "dumps")
    link = short_tmp / "sock"
    link.symlink_to(cfg.socket_dir)
    tcp = f"postgresql+psycopg://{cfg.os_user}:{TCP_PASSWORD}@{{}}:{cfg.pg_port}/{cfg.pg_database}"
    routes = {
        "MI_PG_DSN itself": cfg.pg_dsn,
        "run/../run": production.dsn(cfg.pg_database, host=f"{cfg.socket_dir}/../run"),
        "trailing slash": production.dsn(cfg.pg_database, host=f"{cfg.socket_dir}/"),
        "symlinked socket dir": production.dsn(cfg.pg_database, host=str(link)),
        "tcp 127.0.0.1": tcp.format("127.0.0.1"),
        "tcp localhost": tcp.format("localhost"),
    }
    # A drill target is not an option, in any spelling.
    for name, route in routes.items():
        result = CliRunner().invoke(
            ops_app, ["restore-drill", "--dump", str(dump_dir), "--target-dsn", route]
        )
        assert result.exit_code == 2 and "No such option" in result.output, name
        assert is_empty(cfg.pg_dsn), f"{name}: restored into production"

    # Everything in the environment points at production; the drill restores into its own
    # scratch cluster all the same, and production stays empty.
    for name, value in {
        "MI_PG_DSN": cfg.pg_dsn, "MI_DRILL_TARGET_DSN": routes["run/../run"],
        "MI_DATA_ROOT": str(cfg.data_root), "MI_PG_ROOT": str(cfg.pg_root),
        "MI_PG_BIN": str(production.pg_bin), "MI_SCRATCH_DIR": str(short_tmp / "scratch"),
        "MI_ALLOW_ANY_DATA_ROOT": "1", "PGHOST": str(cfg.socket_dir),
        "PGPORT": str(cfg.pg_port), "PGDATABASE": cfg.pg_database, "PGUSER": cfg.os_user,
    }.items():  # fmt: skip
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    result = CliRunner().invoke(ops_app, ["restore-drill", "--dump", str(dump_dir)])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("PASS:") and "-> scratch cluster:" in result.output
    assert is_empty(cfg.pg_dsn)
    assert list((short_tmp / "scratch").iterdir()) == []


# --- another server takes over the scratch cluster's port ----------------------------------


class Forwarder:
    """A listener on 127.0.0.1:``port`` that forwards every connection to ``to_port``: some
    other server answering where the scratch cluster was."""

    def __init__(self, port: int, to_port: int) -> None:
        self.to_port = to_port
        self.connections = 0
        self.listener = socket.create_server(("127.0.0.1", port))
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                client, _ = self.listener.accept()
            except OSError:
                return
            self.connections += 1
            upstream = socket.create_connection(("127.0.0.1", self.to_port))
            for src, dst in ((client, upstream), (upstream, client)):
                threading.Thread(target=self._pipe, args=(src, dst), daemon=True).start()

    @staticmethod
    def _pipe(src: socket.socket, dst: socket.socket) -> None:
        try:
            while data := src.recv(65536):
                dst.sendall(data)
        except OSError:
            pass
        finally:
            for sock in (src, dst):
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        self.listener.close()


DRILL_PASSWORD = "0123456789abcdef" * 3  # what the scratch cluster gets in these tests


def let_production_accept_the_drill_login(production: Production) -> str:
    """The worst case: production has the drill's role, password and (empty) database, and
    accepts that login over TCP. Returns the DSN of its ``mi_drill`` database."""
    production.psql("-c", f"CREATE ROLE {DRILL_USER} LOGIN PASSWORD '{DRILL_PASSWORD}'")
    production.psql("-c", f"CREATE DATABASE {DRILL_DB} OWNER {DRILL_USER}")
    hba = production.cfg.pgdata / "pg_hba.conf"
    hba.write_text(hba.read_text() + f"host all {DRILL_USER} 127.0.0.1/32 scram-sha-256\n")
    subprocess.run([str(production.pg_bin / "pg_ctl"), "-D", str(production.cfg.pgdata),
                    "reload"], check=True, capture_output=True)  # fmt: skip
    login = (
        f"postgresql+psycopg://{DRILL_USER}:{DRILL_PASSWORD}@127.0.0.1:"
        f"{production.cfg.pg_port}/{DRILL_DB}?require_auth=scram-sha-256"
    )
    deadline = time.monotonic() + 60
    while True:  # the reload is asynchronous
        try:
            identity_of(login)
            break
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.2)
    return production.dsn(DRILL_DB)


def take_over_the_scratch_port(production: Production, forwarders: list[Forwarder]) -> None:
    """Stop the running scratch cluster and let production answer on its port."""
    (datadir,) = (production.ops.scratch_dir or Path("/nonexistent")).glob("*/pgdata")
    port = int((datadir / "postmaster.pid").read_text().splitlines()[3])
    subprocess.run([str(production.pg_bin / "pg_ctl"), "-D", str(datadir), "-w", "-m",
                    "immediate", "stop"], check=True, capture_output=True)  # fmt: skip
    forwarders.append(Forwarder(port, production.cfg.pg_port))


@pytest.mark.serial
@pytest.mark.parametrize("when", ["before-the-check", "after-the-check"])
def test_drill_refuses_another_server_on_the_scratch_port(
    production: Production, source: tuple[str, Engine], short_tmp: Path,
    monkeypatch: pytest.MonkeyPatch, when: str,
) -> None:  # fmt: skip
    """Production takes over the scratch cluster's port - before the target is identified,
    or after it was identified and checked and before the restore - and even accepts the
    drill's login. The drill is refused, nothing is restored, production stays empty."""
    _, src_engine = source
    dump_dir = dump_database(src_engine, short_tmp / "dumps")
    production_drill_db = let_production_accept_the_drill_login(production)
    monkeypatch.setattr(
        drill_mod, "secrets", types.SimpleNamespace(token_hex=lambda n: DRILL_PASSWORD)
    )
    forwarders: list[Forwarder] = []
    if when == "before-the-check":
        real_restore = drill_mod.restore_and_verify

        def taken_over_before(*args: Any, **kw: Any) -> drill_mod.DrillReport:
            take_over_the_scratch_port(production, forwarders)
            return real_restore(*args, **kw)

        monkeypatch.setattr(drill_mod, "restore_and_verify", taken_over_before)
        refusal = "not of the cluster"
    else:
        real_verify = drill_mod.verify_dump_dir

        def taken_over_after(dump: Path) -> dict[str, Any]:
            take_over_the_scratch_port(production, forwarders)  # identity + emptiness checked
            return real_verify(dump)

        monkeypatch.setattr(drill_mod, "verify_dump_dir", taken_over_after)
        refusal = "the restoring connection reached database"
    try:
        with pytest.raises(RestoreRefused, match=refusal):
            run_drill(settings=production.settings, ops=production.ops, dump_dir=dump_dir)
        assert forwarders and forwarders[0].connections > 0  # the route led to production
    finally:
        for forwarder in forwarders:
            forwarder.close()
    assert is_empty(production_drill_db)
    assert is_empty(production.cfg.pg_dsn)
    assert list((short_tmp / "scratch").iterdir()) == []  # the scratch cluster is gone


# --- the route to MI_PG_DSN changes during a production restore ----------------------------


@dataclass
class SocketCluster:
    datadir: Path
    sockets: Path


def socket_cluster(base: Path, pg_bin: Path, port: int) -> SocketCluster:
    """A cluster listening only on the Unix socket ``base/run/.s.PGSQL.<port>`` (trust for
    the OS user), with an empty database ``mi``."""
    datadir, sockets = base / "data", base / "run"
    sockets.mkdir(parents=True)
    subprocess.run([str(pg_bin / "initdb"), "-D", str(datadir), "--auth=trust", "--no-sync",
                    "--encoding=UTF8", "--locale-provider=builtin", "--builtin-locale=C.UTF-8",
                    "--locale=C"], check=True, capture_output=True)  # fmt: skip
    with (datadir / "postgresql.conf").open("a", encoding="utf-8") as conf:
        conf.write(f"listen_addresses = ''\nport = {port}\nunix_socket_directories = '{sockets}'\n"
                   "fsync = off\n")  # fmt: skip
    subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(datadir), "-w", "-t", "300", "-l",
                    str(base / "log"), "start"], check=True, capture_output=True)  # fmt: skip
    subprocess.run([str(pg_bin / "psql"), "-X", "-h", str(sockets), "-p", str(port), "-d",
                    "postgres", "-c", "CREATE DATABASE mi"], check=True, capture_output=True)  # fmt: skip
    return SocketCluster(datadir, sockets)


@dataclass
class TwoClusters:
    """``checked`` and ``other`` listen on the same port number, each in its own socket
    directory; ``route`` is a symlink to one of the two directories (the DSN's host)."""

    checked: SocketCluster
    other: SocketCluster
    route: Path
    port: int

    def dsn(self, host: Path) -> str:
        return f"postgresql+psycopg://{getpass.getuser()}@/mi?host={host}&port={self.port}"

    def repoint(self, cluster: SocketCluster) -> None:
        tmp = self.route.with_name("route.new")
        tmp.symlink_to(cluster.sockets)
        tmp.replace(self.route)  # atomic, like an operator's `ln -sfn`


@pytest.fixture
def two_clusters(short_tmp: Path, pg_bin: Path) -> Iterator[TwoClusters]:
    port = free_port()
    started: list[SocketCluster] = []
    try:
        for name in ("a", "b"):
            started.append(socket_cluster(short_tmp / name, pg_bin, port))
        route = short_tmp / "route"
        route.symlink_to(started[0].sockets)
        yield TwoClusters(started[0], started[1], route, port)
    finally:
        for cluster in started:
            subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(cluster.datadir), "-m",
                            "immediate", "stop"], capture_output=True)  # fmt: skip


@pytest.mark.serial
def test_restore_refuses_a_route_that_changes_after_the_check(
    two_clusters: TwoClusters, source: tuple[str, Engine], tmp_path: Path, pg_bin: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    """`mi ops restore --into-production`: MI_PG_DSN's socket symlink is repointed to another
    cluster after the target was identified and found empty, before the restore. The restoring
    connection notices; the other cluster's database stays empty."""
    _, src_engine = source
    dump_dir = dump_database(src_engine, tmp_path / "dumps")
    clusters = two_clusters
    via_route = clusters.dsn(clusters.route)
    checked = clusters.dsn(clusters.checked.sockets)
    other = clusters.dsn(clusters.other.sockets)
    assert identity_of(checked) != identity_of(other)
    real_verify = drill_mod.verify_dump_dir

    def repointed_after_the_check(dump: Path) -> dict[str, Any]:
        clusters.repoint(clusters.other)
        return real_verify(dump)

    monkeypatch.setattr(drill_mod, "verify_dump_dir", repointed_after_the_check)
    with pytest.raises(RestoreRefused, match="the restoring connection reached database"):
        restore_and_verify(dump_dir, via_route, pg_bin=pg_bin)
    assert is_empty(other)  # nothing restored where the route now leads
    assert is_empty(checked)
    # The same route, unchanged throughout, restores (into the cluster it reaches).
    monkeypatch.setattr(drill_mod, "verify_dump_dir", real_verify)
    report = restore_and_verify(dump_dir, via_route, pg_bin=pg_bin)
    assert report.ok, report
    assert row_counts(other) == counts(src_engine)
    assert is_empty(checked)


@pytest.mark.serial
def test_verification_refuses_a_route_that_changes_after_the_restore(
    two_clusters: TwoClusters, source: tuple[str, Engine], tmp_path: Path, pg_bin: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    """After the restore the route leads elsewhere; a verification that connects anew must not
    vouch for the other database: the report fails."""
    _, src_engine = source
    dump_dir = dump_database(src_engine, tmp_path / "dumps")
    clusters = two_clusters
    real_make_engine, real_restore = drill_mod.make_engine, drill_mod.restore_dump

    def fresh_connections(dsn: str, **kw: Any) -> Engine:
        return real_make_engine(dsn, poolclass=NullPool, **kw)  # every connect() is new

    def repointed_after_the_restore(*args: Any, **kw: Any) -> None:
        real_restore(*args, **kw)
        clusters.repoint(clusters.other)

    monkeypatch.setattr(drill_mod, "make_engine", fresh_connections)
    monkeypatch.setattr(drill_mod, "restore_dump", repointed_after_the_restore)
    report = restore_and_verify(dump_dir, clusters.dsn(clusters.route), pg_bin=pg_bin)
    assert not report.ok
    assert "the verification reached database" in (report.error or "")
    assert row_counts(clusters.dsn(clusters.checked.sockets)) == counts(src_engine)
    assert is_empty(clusters.dsn(clusters.other.sockets))


# --- database names are names --------------------------------------------------------------


@pytest.mark.serial
@pytest.mark.parametrize("name", ["dbname=mi", "postgresql:///mi"])
def test_conninfo_database_name_cannot_redirect_restore_into_production(
    production: Production, source: tuple[str, Engine], short_tmp: Path, name: str
) -> None:
    """Exact bypass: an empty literal database named dbname=mi alongside empty production mi.
    Both the probe and the writing session must reach the literal name; mi stays empty."""
    _, engine = source
    dump_dir = dump_database(engine, short_tmp / "dumps")
    production.psql("-c", f'CREATE DATABASE "{name}"')
    odd = make_url(production.cfg.pg_dsn).set(database=name).render_as_string(hide_password=False)
    assert is_empty(odd) and is_empty(production.cfg.pg_dsn)
    assert tool_database_identity(odd) == identity_of(odd) != identity_of(production.cfg.pg_dsn)
    report = restore_and_verify(dump_dir, odd, pg_bin=production.pg_bin)
    assert report.ok, report
    assert row_counts(odd) == counts(engine)
    assert is_empty(production.cfg.pg_dsn)


@pytest.mark.parametrize("shape", ["dbname={}", "postgresql:///{}"])
def test_database_names_are_never_read_as_connection_strings(
    source: tuple[str, Engine], new_database: Callable[..., str], tmp_path: Path, shape: str,
) -> None:  # fmt: skip
    """A database whose name libpq would expand into connection parameters (``dbname=X``, a
    URI): the tools identify, restore into and dump that database, never X."""
    _, src_engine = source
    dump_dir = dump_database(src_engine, tmp_path / "dumps")
    plain = new_database()  # X, what the name would be expanded to
    marker = make_engine(plain)
    try:
        with marker.begin() as conn:
            conn.execute(text("CREATE TABLE marker (x int)"))
    finally:
        marker.dispose()
    odd = new_database(shape.format(make_url(plain).database))
    assert make_url(odd).database == shape.format(make_url(plain).database)

    assert tool_database_identity(odd) == identity_of(odd) != identity_of(plain)
    report = restore_and_verify(dump_dir, odd)
    assert report.ok, report
    assert row_counts(odd) == counts(src_engine)
    assert row_counts(plain) == {"public.marker": 0}  # untouched

    odd_engine = make_engine(odd)
    try:
        dumped = dump_database(odd_engine, tmp_path / "dumps-odd")
    finally:
        odd_engine.dispose()
    manifest = (dumped / MANIFEST).read_text()
    assert f'"database": "{make_url(odd).database}"' in manifest
    assert '"public.marker"' not in manifest  # pg_dump read the odd database, not X


def test_target_that_python_and_pg_restore_reach_differently_is_refused(
    source: tuple[str, Engine], new_database: Callable[[], str], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    """The emptiness check and the verification connect from Python; the restore writes where
    the tools connect. Both must be the same database (an inherited PG* variable can split
    them), or the check would vouch for a database the restore does not write to."""
    _, engine = source
    dump_dir = dump_database(engine, tmp_path / "dumps")
    target = new_database()
    monkeypatch.setattr(drill_mod, "tool_database_identity",
                        lambda dsn, pg_bin=None: DatabaseIdentity(0, 0))  # fmt: skip
    with pytest.raises(RestoreRefused, match="different database from Python than from pg_restore"):
        restore_and_verify(dump_dir, target)
    assert is_empty(target)


def test_identity_is_read_the_same_way_by_python_and_the_tools(
    new_database: Callable[[], str],
) -> None:
    dsn = new_database()
    via_python = identity_of(dsn)
    assert tool_database_identity(dsn) == via_python
    other = tool_database_identity(new_database())
    assert other.system_identifier == via_python.system_identifier  # same cluster ...
    assert other.database_oid != via_python.database_oid  # ... another database
