"""Postgres client helpers shared by backups, restore drills and the migration.

* :func:`libpq_connection` turns a SQLAlchemy DSN into what a client tool connects with: one
  keyword/value connection string (``--dbname=``) holding every parameter, each value quoted,
  so libpq takes a database called ``dbname=mi`` or ``postgresql:///mi`` as that name and never
  expands it into other connection parameters; and an environment with the password (never on
  a command line, where ``ps`` shows it) and without inherited ``PG*`` variables.
* :func:`table_stats` computes, per table, the row count and an order-independent checksum of
  the rows' text form. Taken inside the snapshot ``pg_dump`` uses, they describe exactly what
  the dump holds; recomputed after a restore, they prove the restore is complete and intact.
* :class:`DatabaseIdentity` names the database a connection actually reached, whatever route
  led there (``run/../run``, a symlinked socket directory, TCP instead of the socket all reach
  the same identity). A restore checks it inside every connection it makes, including the one
  that writes (:mod:`mi.ops.drill`), never the DSN text.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Connection, text
from sqlalchemy.engine import make_url

from mi.core.settings import normalise_pg_dsn

# Session settings that fix the text form of every value the checksum hashes.
STABLE_TEXT_SETTINGS = (
    "SET LOCAL TimeZone = 'UTC'",
    "SET LOCAL DateStyle = 'ISO, YMD'",
    "SET LOCAL IntervalStyle = 'postgres'",
    "SET LOCAL extra_float_digits = 1",
    "SET LOCAL bytea_output = 'hex'",
)
_SYSTEM_SCHEMAS = ("pg_catalog", "information_schema", "pg_toast")
# DSN query parameters handed to the tools as they are (Python's driver gets them too); any
# other one is refused, so the tools and Python never connect with different parameters.
_PASSTHROUGH_QUERY = ("sslmode", "connect_timeout", "require_auth")


class PgToolError(RuntimeError):
    """A Postgres client tool failed or is missing."""


@dataclass(frozen=True)
class TableStat:
    rows: int
    checksum: str

    def as_dict(self) -> dict[str, object]:
        return {"rows": self.rows, "checksum": self.checksum}


def conninfo_value(value: str) -> str:
    """``value`` quoted for a libpq keyword/value connection string: taken literally, whatever
    it holds (spaces, ``=``, quotes, backslashes, a URI)."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def libpq_connection(dsn: str, base: Mapping[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """``(conninfo, env)`` for a libpq client tool connecting to ``dsn``: run it with
    ``--dbname=<conninfo>`` and the environment ``env``.

    The connection string holds the host, port, user, database and the allowed query
    parameters, every value quoted (:func:`conninfo_value`), so no value is ever reinterpreted:
    a raw database name passed as ``--dbname`` would be expanded by libpq when it contains
    ``=`` or starts with ``postgresql://``. The password goes into ``PGPASSWORD`` only; every
    inherited ``PG*`` variable is dropped, so nothing from the caller's shell can redirect the
    connection."""
    url = make_url(normalise_pg_dsn(dsn))
    if not url.drivername.startswith("postgresql"):
        raise PgToolError(f"not a Postgres DSN: {url.drivername}")
    query = dict(url.query)
    repeated = sorted(k for k, v in query.items() if not isinstance(v, str))
    if repeated:
        raise PgToolError(f"repeated DSN parameters: {', '.join(repeated)}")
    for key, value in (("host", url.host), ("port", url.port)):
        if value is not None and key in query:
            raise PgToolError(f"the DSN gives the {key} twice")
    unknown = set(query) - {"host", "port", *_PASSTHROUGH_QUERY}
    if unknown:
        raise PgToolError(f"unsupported DSN parameters: {', '.join(sorted(unknown))}")
    if not url.database:
        raise PgToolError("DSN has no database name")
    params = {
        "host": url.host or query.get("host"),
        "port": url.port or query.get("port"),
        "user": url.username,
        "dbname": url.database,
        **{key: query[key] for key in _PASSTHROUGH_QUERY if key in query},
    }
    conninfo = " ".join(
        f"{key}={conninfo_value(str(value))}" for key, value in params.items() if value
    )
    env = {
        k: v
        for k, v in (base if base is not None else os.environ).items()
        if not k.startswith("PG")
    }
    if url.password:
        env["PGPASSWORD"] = url.password
    return conninfo, env


def describe_dsn(dsn: str) -> str:
    """``host:port/database`` of ``dsn``, without credentials (for reports and messages)."""
    url = make_url(normalise_pg_dsn(dsn))
    host = url.host or url.query.get("host") or "localhost"
    port = url.port or url.query.get("port") or 5432
    return f"{host}:{port}/{url.database}"


@dataclass(frozen=True)
class DatabaseIdentity:
    """The database a connection reached: the cluster's system identifier (chosen at
    ``initdb``, so a scratch cluster never shares it) and the database's OID in that cluster.
    A standby or a copied data directory shares both with its origin and counts as the same."""

    system_identifier: int
    database_oid: int


# pg_control_system() is executable by every role; the OID is that of the connected database.
# The identifier is an unsigned 64-bit value shown as bigint, so it may print negative.
IDENTITY_SQL = (
    "SELECT (SELECT system_identifier FROM pg_control_system())::text || ':' || "
    "(SELECT oid FROM pg_database WHERE datname = current_database())::text"
)
_IDENTITY = re.compile(r"(-?\d+):(\d+)")


def _parse_identity(value: object) -> DatabaseIdentity:
    match = _IDENTITY.fullmatch(str(value).strip())
    if not match:
        raise PgToolError(f"unexpected database identity {value!r}")
    return DatabaseIdentity(int(match[1]), int(match[2]))


def database_identity(conn: Connection) -> DatabaseIdentity:
    """Identity of the database behind ``conn`` (a SQLAlchemy connection)."""
    return _parse_identity(conn.execute(text(IDENTITY_SQL)).scalar_one())


def tool_database_identity(dsn: str, pg_bin: Path | None = None) -> DatabaseIdentity:
    """Identity of the database the Postgres client tools reach for ``dsn``: ``psql`` with the
    :func:`libpq_connection` parameters, which every tool connecting to ``dsn`` uses."""
    conninfo, env = libpq_connection(dsn)
    out = run_tool(
        [tool("psql", pg_bin), "-X", "--no-password", "-q", "-A", "-t",
         "-v", "ON_ERROR_STOP=1", f"--dbname={conninfo}", "-c", IDENTITY_SQL],
        env,
        timeout=300,
    )  # fmt: skip
    return _parse_identity(out)


def tool(name: str, pg_bin: Path | None = None) -> str:
    """Path of a Postgres client tool: ``pg_bin/name`` when given, else from ``PATH``."""
    if pg_bin is not None:
        path = Path(pg_bin) / name
        if not os.access(path, os.X_OK):
            raise PgToolError(f"{path} is not executable")
        return str(path)
    found = shutil.which(name)
    if not found:
        raise PgToolError(f"{name} not found on PATH (set MI_PG_BIN)")
    return found


def run_tool(args: Sequence[str], env: Mapping[str, str], *, timeout: float = 6 * 3600) -> str:
    """Run a client tool; raise :class:`PgToolError` with its stderr on failure."""
    try:
        proc = subprocess.run(
            list(args), env=dict(env), capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PgToolError(f"{args[0]} failed: {exc}") from exc
    if proc.returncode != 0:
        raise PgToolError(f"{Path(args[0]).name} exited {proc.returncode}: {proc.stderr.strip()}")
    return proc.stdout


def tool_version(name: str, pg_bin: Path | None) -> str:
    return run_tool([tool(name, pg_bin), "--version"], os.environ, timeout=60).strip()


def quote_ident(conn: Connection, name: str) -> str:
    return conn.dialect.identifier_preparer.quote_identifier(name)


def user_tables(conn: Connection) -> list[tuple[str, str]]:
    """``(schema, table)`` of every ordinary table outside the system schemas."""
    rows = conn.execute(
        text(
            "SELECT n.nspname, c.relname FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE c.relkind = 'r' AND n.nspname <> ALL(:system) "
            "AND n.nspname NOT LIKE 'pg_temp%' AND n.nspname NOT LIKE 'pg_toast%' "
            "ORDER BY 1, 2"
        ),
        {"system": list(_SYSTEM_SCHEMAS)},
    ).all()
    return [(r[0], r[1]) for r in rows]


def table_stats(conn: Connection) -> dict[str, TableStat]:
    """Row count and checksum of every user table, keyed ``schema.table``. Run inside a
    transaction (the caller's snapshot); the session settings are set ``LOCAL`` to it.

    The checksum sums the first 64 bits of md5(row text) over all rows: independent of row
    order and physical layout, sensitive to any changed, missing or extra row."""
    for stmt in STABLE_TEXT_SETTINGS:
        conn.execute(text(stmt))
    stats: dict[str, TableStat] = {}
    for schema, table in user_tables(conn):
        qualified = f"{quote_ident(conn, schema)}.{quote_ident(conn, table)}"
        count, checksum = conn.execute(
            text(
                "SELECT count(*), coalesce(sum(('x' || left(md5(t::text), 16))::bit(64)::bigint"
                f"::numeric), 0)::text FROM {qualified} AS t"
            )
        ).one()
        stats[f"{schema}.{table}"] = TableStat(rows=int(count), checksum=str(checksum))
    return stats


# The one extension a fresh production database may already have: pg-init-cluster installs
# pgvector in ``public`` before the restore (the dump re-creates it with IF NOT EXISTS).
PREINSTALLED_EXTENSION = ("vector", "public")


def _sql_strings(values: Sequence[str]) -> str:
    return ", ".join(f"'{v}'" for v in values)  # constants of this module only


# How many objects make a database non-empty (0 = empty; see database_is_empty). Plain SQL
# without parameters, so the restore session's guard (mi.ops.drill) runs the very same check.
NON_EMPTY_SQL = (
    "WITH ns AS (SELECT oid FROM pg_namespace "
    f"WHERE nspname NOT IN ({_sql_strings(_SYSTEM_SCHEMAS)}) "
    "AND nspname NOT LIKE 'pg_temp%' AND nspname NOT LIKE 'pg_toast%'), "
    "allowed AS (SELECT e.oid FROM pg_extension e "
    "  JOIN pg_namespace n ON n.oid = e.extnamespace "
    f"  WHERE e.extname = '{PREINSTALLED_EXTENSION[0]}' "
    f"AND n.nspname = '{PREINSTALLED_EXTENSION[1]}'), "
    "member AS (SELECT classid, objid FROM pg_depend WHERE deptype = 'e' "
    "  AND refclassid = 'pg_extension'::regclass "
    "  AND refobjid IN (SELECT oid FROM allowed)) "
    "SELECT (SELECT count(*) FROM pg_class c WHERE relnamespace IN (SELECT oid FROM ns)"
    "    AND (c.tableoid, c.oid) NOT IN (SELECT classid, objid FROM member))"
    " + (SELECT count(*) FROM pg_proc p WHERE pronamespace IN (SELECT oid FROM ns)"
    "    AND (p.tableoid, p.oid) NOT IN (SELECT classid, objid FROM member))"
    " + (SELECT count(*) FROM pg_type t WHERE typnamespace IN (SELECT oid FROM ns)"
    "    AND typtype IN ('e', 'd')"
    "    AND (t.tableoid, t.oid) NOT IN (SELECT classid, objid FROM member))"
    " + (SELECT count(*) FROM pg_extension WHERE extname <> 'plpgsql'"
    "    AND oid NOT IN (SELECT oid FROM allowed))"
)


def database_is_empty(conn: Connection) -> bool:
    """No relations, functions, enum/domain types or extensions (besides plpgsql) outside the
    system schemas: safe to restore a dump into.

    The single exception is ``vector`` installed in ``public`` (what ``pg-init-cluster``
    creates): the extension and the objects that belong to it are not counted. Anything that
    merely uses it (a table with a vector column, a function, ...), vector in another schema,
    or any other extension still makes the database non-empty."""
    return conn.execute(text(NON_EMPTY_SQL)).scalar_one() == 0
