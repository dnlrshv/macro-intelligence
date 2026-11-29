"""Actual heavy entry points must reject daytime before any external side effects."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from mi.ops.window import WindowClosed


def calls():
    from mi.backfill.anchors import import_anchors
    from mi.collectors.email.collector import collect_email
    from mi.collectors.parse import parse_html, parse_pdf
    from mi.collectors.probe import probe_session
    from mi.collectors.web import WebCollector
    from mi.core.chunking import backfill_chunks
    from mi.db.export import export_all, export_training_jsonl
    from mi.edisclosure.collector import collect_edisclosure
    from mi.importers.custom import import_jsonl
    from mi.importers.legacy.load import import_legacy
    from mi.importers.news_unified import import_news_unified
    from mi.labels.build import build_labels
    from mi.ops.backup import nightly_backup
    from mi.tb_feed.snapshot import export_snapshot

    return [
        ("native_browser_disclosures", lambda: collect_edisclosure(None)),
        ("feed_exports", lambda: export_snapshot(None)),
        ("jsonl_backfill", lambda: import_jsonl(None, None, Path("/unread"), "source")),
        ("parquet_backfill", lambda: import_news_unified(None, None, Path("/unread"))),
        ("legacy_backfill", lambda: import_legacy(None, Path("/unread"), Path("/unread"))),
        ("web_browser_premium", lambda: WebCollector.run(None)),
        ("parse_html", lambda: parse_html(b"")),
        ("parse_pdf", lambda: parse_pdf(b"")),
        ("backfill_anchors", lambda: import_anchors(None)),
        ("backfill_chunks", lambda: backfill_chunks(None)),
        ("imap", lambda: collect_email(None, None, None)),
        ("premium_session_probes", lambda: probe_session(Path("/unread"), "wsj")),
        ("exports", lambda: export_all(None)),
        ("training_exports", lambda: export_training_jsonl([], "unwritten", frozen_gold_sets=[])),
        ("backup", lambda: nightly_backup(None)),
        (
            "reaction_label_maturation",
            lambda: build_labels(None, vintage_id=uuid4(), evaluated_at=datetime.now(UTC)),
        ),
    ]


@pytest.mark.parametrize("name,call", calls(), ids=[c[0] for c in calls()])
def test_heavy_entrypoints_block_before_io(clock, name, call):
    with pytest.raises(WindowClosed):
        call()


def test_panel_and_extraction_idle_in_day_without_provider_or_database(clock, settings):
    from mi.annotation.runner import run_panel
    from mi.extraction.pipeline import run_jobs

    report = run_panel(None)
    assert report[0].status == "deferred"
    assert report[0].reason == "outside_host_window"
    # Stage validation is still enforced; a real queue is tested separately.
    with pytest.raises(ValueError, match="stage"):
        run_jobs(None, "unknown")


def test_window_is_host_clock_not_label_evaluation_clock(clock):
    from mi.labels.build import build_labels

    with pytest.raises(WindowClosed):
        build_labels(None, vintage_id=uuid4(), evaluated_at=datetime(2026, 11, 15, 2, tzinfo=UTC))


@pytest.mark.parametrize("test_dsn", [None, "", "   "])
def test_pg_dsn_never_falls_back_to_runtime_database(monkeypatch, test_dsn):
    from tests.night_window import conftest as fixtures

    monkeypatch.setenv("MI_POSTGRES_DSN", "postgresql://localhost:55433/runtime_database")
    monkeypatch.setenv("MI_PG_DSN", "postgresql://localhost:55433/runtime_database")
    monkeypatch.setattr(
        fixtures,
        "make_engine",
        lambda *args, **kwargs: pytest.fail("engine must not open when MI_TEST_PG_DSN is unset"),
    )
    if test_dsn is None:
        monkeypatch.delenv("MI_TEST_PG_DSN", raising=False)
    else:
        monkeypatch.setenv("MI_TEST_PG_DSN", test_dsn)

    with pytest.raises(pytest.skip.Exception, match="MI_TEST_PG_DSN is not set"):
        fixtures.pg_dsn.__wrapped__()
    with pytest.raises(pytest.skip.Exception, match="MI_TEST_PG_DSN is not set"):
        next(fixtures.engine.__wrapped__())


@pytest.mark.parametrize(
    "unsafe_dsn",
    [
        "postgresql+psycopg://tester@db.example.com:5432/mi_test",
        "postgresql+psycopg://tester@192.0.2.20:5432/mi_test",
        "postgresql+psycopg://tester@10.0.0.1:55433/mi_test",
        "postgresql+psycopg://tester@0.0.0.0:5432/mi_test",
        "postgresql+psycopg://tester@/mi_test",
        "postgresql+psycopg://tester@localhost:5432/mi_test?host=db.example.com",
        "postgresql+psycopg://tester@/mi_test?host=/nonexistent_sock,db.example.com&port=5432,5432",
        "postgresql+psycopg://tester@/mi_test?host=/tmp/pgsock,db.example.com",
        "postgresql+psycopg://tester@/mi_test?host=/tmp/pgsock1,/tmp/pgsock2",
        "postgresql+psycopg://tester@localhost,db.example.com:5432/mi_test",
        "postgresql+psycopg://tester@127.0.0.1,127.0.0.1:5432/mi_test",
        "postgresql+psycopg://tester@localhost:5432/mi_test?hostaddr=10.0.0.1",
        "postgresql+psycopg://tester@localhost:5432/mi_test?service=prod",
        "postgresql+psycopg://tester:secret@localhost:55433/mi_test",
        "postgresql+psycopg://tester:secret@127.0.0.1:54321/mi_test",
        "postgresql+psycopg://tester@127.0.0.1:54321/mi_test?password=secret",
        "postgresql+psycopg://tester@127.0.0.1:54321/mi_test?passfile=/tmp/pgpass",
        "postgresql+psycopg://tester@127.0.0.1:54321/mi_test?scram_client_key=abc&scram_server_key=def",
        "postgresql+psycopg://tester@127.0.0.1:54321/mi_test?oauth_client_secret=secret",
        "postgresql+psycopg://tester@127.0.0.1:54321/mi_test?sslpassword=secret",
        "postgresql+psycopg://tester@/mi_test?host=/tmp/pgsock&port=5432,5432",
        "postgresql+psycopg://tester@/mi_test?host=/tmp/pgsock&port=notaport",
        "postgresql+psycopg://tester@/mi_test?host=/tmp/pgsock&port=0",
        "postgresql+psycopg://tester@/mi_test?host=/tmp/pgsock&port=65536",
        "postgresql+psycopg://tester@localhost:notaport/mi_test",
        "postgresql+psycopg://tester@localhost:55433/mi",
        "postgresql+psycopg://tester@127.0.0.1:54321/mi_test?dbname=mi",
        "postgresql+psycopg://tester@127.0.0.1:54321/",
    ],
)
def test_engine_guard_refuses_non_loopback_password_or_production_dsn(monkeypatch, unsafe_dsn):
    from tests.night_window import conftest as fixtures

    monkeypatch.setattr(
        fixtures,
        "make_engine",
        lambda *args, **kwargs: pytest.fail("engine must not open for an unsafe DSN"),
    )
    monkeypatch.setenv("MI_TEST_PG_DSN", unsafe_dsn)

    with pytest.raises(AssertionError):
        fixtures.pg_dsn.__wrapped__()
    with pytest.raises(AssertionError):
        next(fixtures.engine.__wrapped__())


@pytest.mark.parametrize(
    "safe_dsn",
    [
        "postgresql+psycopg://tester@localhost:55433/source_db",
        "postgresql+psycopg://tester@127.0.0.1:54321/source_db",
        "postgresql://tester@[::1]:54321/source_db",
        "postgresql+psycopg://tester@/source_db?host=/tmp/pgsock&port=54321",
    ],
)
def test_engine_accepts_loopback_or_socket_dsn_and_isolates_disposable_db(monkeypatch, safe_dsn):
    from unittest.mock import MagicMock

    from sqlalchemy.engine import make_url

    from tests.night_window import conftest as fixtures

    admin = MagicMock()
    bound = MagicMock()
    created_urls = []

    def fake_make_engine(dsn, **kwargs):
        url = make_url(dsn)
        created_urls.append((url, kwargs))
        if kwargs.get("isolation_level") == "AUTOCOMMIT":
            return admin
        bound.url = url
        return bound

    upgraded = []
    monkeypatch.setattr(fixtures, "make_engine", fake_make_engine)
    monkeypatch.setattr(fixtures.migrate, "upgrade", upgraded.append)
    monkeypatch.setenv("MI_TEST_PG_DSN", safe_dsn)

    gen = fixtures.engine.__wrapped__()
    assert next(gen) is bound
    gen.close()

    assert len(upgraded) == 1
    isolated_url = make_url(upgraded[0])
    assert isolated_url.database.startswith("mi_q8a_")
    assert isolated_url.database != "source_db"
    assert not isolated_url.password
    assert [kwargs["connect_args"] for _, kwargs in created_urls] == [
        {"passfile": fixtures.NONEXISTENT_PGPASS},
        {"passfile": fixtures.NONEXISTENT_PGPASS},
    ]
    statements = [
        str(call.args[0])
        for call in admin.connect.return_value.__enter__.return_value.execute.call_args_list
    ]
    assert statements == [
        f'CREATE DATABASE "{isolated_url.database}"',
        f'DROP DATABASE IF EXISTS "{isolated_url.database}" WITH (FORCE)',
    ]
    bound.dispose.assert_called_once()
    admin.dispose.assert_called_once()


def test_engine_strips_pg_env_and_disables_pgpass_for_engine_and_subprocesses(
    monkeypatch, tmp_path
):
    import json
    import os
    import subprocess
    import sys
    from unittest.mock import MagicMock

    from psycopg import conninfo, pq
    from sqlalchemy.engine import make_url

    from tests.night_window import conftest as fixtures

    home_pgpass = tmp_path / ".pgpass"
    home_pgpass.write_text("*:*:*:*:from_home_pgpass\n", encoding="utf-8")
    home_pgpass.chmod(0o600)
    env_pgpass = tmp_path / "env_pgpass"
    env_pgpass.write_text("*:*:*:*:from_env_pgpass\n", encoding="utf-8")
    env_pgpass.chmod(0o600)
    service_file = tmp_path / "pg_service.conf"
    service_file.write_text(
        "[prod]\nhostaddr=10.0.0.1\nport=5432\npassword=from_service\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PGHOST", "db.example.com")
    monkeypatch.setenv("PGHOSTADDR", "10.0.0.1")
    monkeypatch.setenv("PGPORT", "5432")
    monkeypatch.setenv("PGUSER", "prod_admin")
    monkeypatch.setenv("PGDATABASE", "mi")
    monkeypatch.setenv("PGPASSWORD", "from_pgpassword")
    monkeypatch.setenv("PGPASSFILE", str(env_pgpass))
    monkeypatch.setenv("PGSERVICE", "prod")
    monkeypatch.setenv("PGSERVICEFILE", str(service_file))
    monkeypatch.setenv("PGOPTIONS", "-c default_transaction_read_only=on")
    monkeypatch.setenv(
        "MI_TEST_PG_DSN",
        "postgresql+psycopg://tester@/source_db?host=/nonexistent_sock&port=54321",
    )

    admin = MagicMock()
    bound = MagicMock()
    resolved_in_engine = []

    def inspect_libpq(url, connect_args):
        cinfo = conninfo.make_conninfo(
            "",
            host=url.host or url.query.get("host"),
            port=url.port or url.query.get("port"),
            user=url.username,
            dbname=url.database,
            **connect_args,
        )
        pgconn = pq.PGconn.connect_start(cinfo.encode("utf-8"))
        return {o.keyword.decode(): o.val.decode() for o in pgconn.info if o.val is not None}

    def fake_make_engine(dsn, **kwargs):
        url = make_url(dsn)
        resolved_in_engine.append(inspect_libpq(url, kwargs.get("connect_args", {})))
        if kwargs.get("isolation_level") == "AUTOCOMMIT":
            return admin
        bound.url = url
        return bound

    monkeypatch.setattr(fixtures, "make_engine", fake_make_engine)
    monkeypatch.setattr(fixtures.migrate, "upgrade", lambda _: None)

    gen = fixtures.engine.__wrapped__()
    try:
        assert next(gen) is bound
        assert {k for k in os.environ if k.startswith("PG")} == {
            "PGPASSFILE",
            "PGSERVICEFILE",
            "PGSYSCONFDIR",
        }
        assert os.environ["PGPASSFILE"] == fixtures.NONEXISTENT_PGPASS
        assert os.environ["PGSERVICEFILE"] == fixtures.NONEXISTENT_PGSERVICEFILE
        assert os.environ["PGSYSCONFDIR"] == fixtures.NONEXISTENT_PGSYSCONFDIR
        for info in resolved_in_engine:
            assert info.get("host") == "/nonexistent_sock"
            assert info.get("port") == "54321"
            assert info.get("hostaddr") is None
            assert info.get("service") is None
            assert info.get("password") is None
            assert info.get("passfile") == fixtures.NONEXISTENT_PGPASS

        child = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, os; from psycopg import pq; "
                "c = pq.PGconn.connect_start(b'host=/nonexistent_sock port=54321 user=tester dbname=mi_test'); "
                "info = {o.keyword.decode(): o.val.decode() for o in c.info if o.val is not None}; "
                "print(json.dumps({'pg_env': {k: v for k, v in os.environ.items() if k.startswith('PG')}, "
                "'info': {k: info.get(k) for k in ('host', 'hostaddr', 'service', 'password', 'passfile')}}))",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(child.stdout)
        assert payload["pg_env"] == {
            "PGPASSFILE": fixtures.NONEXISTENT_PGPASS,
            "PGSERVICEFILE": fixtures.NONEXISTENT_PGSERVICEFILE,
            "PGSYSCONFDIR": fixtures.NONEXISTENT_PGSYSCONFDIR,
        }
        assert payload["info"] == {
            "host": "/nonexistent_sock",
            "hostaddr": None,
            "service": None,
            "password": None,
            "passfile": fixtures.NONEXISTENT_PGPASS,
        }
    finally:
        gen.close()


@pytest.mark.parametrize("failure", ["migration", "test_body"])
def test_isolated_database_is_cleaned_up_after_failure(monkeypatch, failure):
    from unittest.mock import MagicMock

    from sqlalchemy.engine import make_url

    from tests.night_window import conftest as fixtures

    admin, bound = MagicMock(), MagicMock()
    factory = MagicMock(side_effect=[admin, bound])
    upgrade = MagicMock(
        side_effect=RuntimeError("migration failed") if failure == "migration" else None
    )
    monkeypatch.setattr(fixtures, "make_engine", factory)
    monkeypatch.setattr(fixtures.migrate, "upgrade", upgrade)
    source_dsn = "postgresql+psycopg://tester@localhost:55433/source_db?sslmode=disable"
    fixture = fixtures.engine.__wrapped__(source_dsn)

    with pytest.raises(RuntimeError, match="failed"):
        if failure == "migration":
            next(fixture)
        else:
            bound.url = make_url(upgrade.call_args.args[0]) if upgrade.call_args else None

            def assign_url(dsn, **kwargs):
                if kwargs.get("isolation_level") == "AUTOCOMMIT":
                    return admin
                bound.url = make_url(dsn)
                return bound

            factory.side_effect = assign_url
            assert next(fixture) is bound
            fixture.throw(RuntimeError("test body failed"))

    isolated_dsn = upgrade.call_args.args[0]
    isolated_url = make_url(isolated_dsn)
    assert isolated_url.database.startswith("mi_q8a_")
    assert isolated_url.database != "source_db"
    assert isolated_url.set(database="source_db") == make_url(source_dsn)
    statements = [
        str(call.args[0])
        for call in admin.connect.return_value.__enter__.return_value.execute.call_args_list
    ]
    assert statements == [
        f'CREATE DATABASE "{isolated_url.database}"',
        f'DROP DATABASE IF EXISTS "{isolated_url.database}" WITH (FORCE)',
    ]
    factory.assert_any_call(
        source_dsn,
        isolation_level="AUTOCOMMIT",
        connect_args={"passfile": fixtures.NONEXISTENT_PGPASS},
    )
    admin.dispose.assert_called_once()
    if failure == "test_body":
        factory.assert_any_call(
            isolated_dsn,
            connect_args={"passfile": fixtures.NONEXISTENT_PGPASS},
        )
        bound.dispose.assert_called_once()
