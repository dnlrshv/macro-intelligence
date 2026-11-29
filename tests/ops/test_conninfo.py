"""What the Postgres client tools connect with: one quoted connection string, no PG* variables.

libpq's own parser (``psycopg.conninfo.conninfo_to_dict``) must read every value back exactly,
whatever it holds; the end-to-end restore into such databases is in test_drill_target.py.
"""

from __future__ import annotations

import pytest
from psycopg.conninfo import conninfo_to_dict
from sqlalchemy.engine import make_url

from mi.ops.pgtools import PgToolError, describe_dsn, libpq_connection

ODD_NAMES = [
    "dbname=mi",
    "postgresql:///mi",
    "postgres://elsewhere/mi",
    "host=/tmp port=1 dbname=mi",
    "it's",
    "back\\slash",
    "both\\'mixed",
    "trailing\\",
    " spaced ",
]


@pytest.mark.parametrize("name", ODD_NAMES)
def test_database_names_round_trip_through_libpq(name: str) -> None:
    dsn = make_url("postgresql+psycopg://u:secret@db.example:5433/x").set(database=name)
    conninfo, _ = libpq_connection(dsn.render_as_string(hide_password=False), {})
    assert conninfo_to_dict(conninfo) == {
        "host": "db.example", "port": "5433", "user": "u", "dbname": name,
    }  # fmt: skip


def test_socket_dsn_password_and_environment() -> None:
    base = {"HOME": "/h", "PGHOST": "evil", "PGDATABASE": "mi", "PGSERVICE": "x", "PGPASSFILE": "p"}
    conninfo, env = libpq_connection(
        "postgresql+psycopg://me:p%40ss@/dbname%3Dmi?host=/run/x&port=5433"
        "&require_auth=scram-sha-256&sslmode=disable",
        base,
    )
    assert conninfo_to_dict(conninfo) == {
        "host": "/run/x", "port": "5433", "user": "me", "dbname": "dbname=mi",
        "sslmode": "disable", "require_auth": "scram-sha-256",
    }  # fmt: skip
    assert "p@ss" not in conninfo  # the password is never on a command line
    assert env == {"HOME": "/h", "PGPASSWORD": "p@ss"}  # no inherited PG* variable


@pytest.mark.parametrize(
    ("dsn", "error"),
    [
        ("postgresql+psycopg://u@h/db?host=/other", "gives the host twice"),
        ("postgresql+psycopg://u@h:5432/db?port=5433", "gives the port twice"),
        ("postgresql+psycopg://u@/db?host=/a&host=/b", "repeated DSN parameters"),
        ("postgresql+psycopg://u@h/db?hostaddr=10.0.0.1", "unsupported DSN parameters"),
        ("postgresql+psycopg://u@h/db?service=prod", "unsupported DSN parameters"),
        ("postgresql+psycopg://u@h/", "no database name"),
        ("mysql://u@h/db", "not a Postgres DSN"),
    ],
)
def test_ambiguous_or_foreign_dsns_are_refused(dsn: str, error: str) -> None:
    """A parameter the tools would not get (or would get differently than Python) splits where
    they connect; it is refused instead."""
    with pytest.raises(PgToolError, match=error):
        libpq_connection(dsn, {})


def test_describe_dsn_has_no_credentials() -> None:
    assert (
        describe_dsn("postgresql://me:secret@127.0.0.1:5999/mi_drill") == "127.0.0.1:5999/mi_drill"
    )
    assert describe_dsn("postgresql+psycopg://me@/mi?host=/run/x&port=5433") == "/run/x:5433/mi"
