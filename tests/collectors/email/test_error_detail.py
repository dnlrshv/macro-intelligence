"""What the collector records about a failure: types and diagnostics, never exception text."""

from __future__ import annotations

import errno
import os
import uuid

import psycopg
from sqlalchemy import exc as sa_exc

from mi.collectors.email.collector import error_detail
from mi.collectors.email.imap import ImapConnectionLost, ImapError
from mi.core.guard import DataRootError

TOKEN = uuid.uuid4().hex  # stands in for message content


def test_sqlalchemy_errors_drop_the_statement_parameters_and_driver_text() -> None:
    wrapped = sa_exc.DataError(
        "INSERT INTO documents (clean_text) VALUES (%(t)s)",
        {"t": TOKEN},
        psycopg.DataError(f"cannot store {TOKEN}"),
    )
    unwrapped = sa_exc.StatementError(
        f"bind failed: {TOKEN}", "SELECT %(t)s", {"t": TOKEN}, ValueError(TOKEN)
    )
    assert TOKEN in str(wrapped) and TOKEN in str(unwrapped)
    assert error_detail(wrapped) == "DataError (psycopg.DataError)"
    assert error_detail(unwrapped) == "StatementError (builtins.ValueError)"


def test_other_errors_are_reduced_to_their_type_or_errno() -> None:
    assert error_detail(ValueError(TOKEN)) == "ValueError"
    assert error_detail(KeyError(TOKEN)) == "KeyError"
    assert error_detail(OSError(TOKEN)) == "OSError"
    full = OSError(errno.ENOSPC, f"no room for {TOKEN}", f"/data/{TOKEN}.eml")
    assert error_detail(full) == f"OSError: [Errno {errno.ENOSPC}] {os.strerror(errno.ENOSPC)}"


def test_own_imap_and_data_root_errors_keep_their_text() -> None:
    for exc in (
        ImapError("IMAP UID FETCH failed: NO [b'fetch failed']"),
        ImapConnectionLost("IMAP UID FETCH: connection lost (socket error: EOF)"),
        DataRootError("blob path '/data/blobs/sha256/ab/ab.eml' is a symlink"),
    ):
        assert error_detail(exc) == f"{type(exc).__name__}: {exc}"
