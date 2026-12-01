"""`mi ops ...` commands end to end (CliRunner on the ops sub-app)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy import Engine
from typer.testing import CliRunner

from mi.db.engine import make_engine
from mi.ops.backup import DUMP_NAME, dump_database
from mi.ops.cli import ops_app
from tests.ops.conftest import HOST1_TOML, counts, fake_host_config

runner = CliRunner()


def invoke(args: list[str]):  # type: ignore[no-untyped-def]
    assert args[0] == "ops"
    return runner.invoke(ops_app, args[1:])


def test_cli_render(short_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tmp_path = short_tmp  # Unix socket paths in the config must stay short
    # A host config whose roots are temp dirs (the real host1 roots are never touched).
    cfg = fake_host_config(tmp_path, tmp_path / "stubbin")
    monkeypatch.setattr("mi.ops.config.load_config", lambda path: cfg)
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    out = cfg.pg_root / "rendered"
    result = invoke(["ops", "render", "--config", str(HOST1_TOML), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "LaunchAgents" / "com.mi.postgres.plist").is_file()
    assert (out / "etc" / "mi-ops.env").is_file()
    monkeypatch.undo()

    bad = tmp_path / "bad.toml"
    bad.write_text(HOST1_TOML.read_text().replace('data = "/Volumes/mi-archive"', 'data = "/tmp"'))
    result = invoke(["ops", "render", "--config", str(bad), "--out", str(tmp_path / "x")])
    assert result.exit_code == 2
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("case", ["internal-disk", "symlink", "data-root-itself"])
def test_cli_render_refuses_out_outside_the_data_roots(
    short_tmp: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    tmp_path = short_tmp
    cfg = fake_host_config(tmp_path, tmp_path / "stubbin")
    monkeypatch.setattr("mi.ops.config.load_config", lambda path: cfg)
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    outside = tmp_path / "internal-disk"
    outside.mkdir()
    if case == "internal-disk":
        out = outside / "rendered"  # a mistaken --out, e.g. ~/rendered
    elif case == "symlink":
        cfg.pg_root.mkdir(parents=True)
        (cfg.pg_root / "rendered").symlink_to(outside)  # a redirected --out
        out = cfg.pg_root / "rendered"
    else:
        out = cfg.data_root
    result = invoke(["ops", "render", "--config", str(HOST1_TOML), "--out", str(out)])
    assert result.exit_code == 2, result.output
    assert list(outside.iterdir()) == []


def test_cli_render_refuses_host1_out_on_this_machine(tmp_path: Path) -> None:
    """The real host1 config: an --out outside its roots is refused before any guard runs."""
    result = invoke(["ops", "render", "--config", str(HOST1_TOML), "--out", str(tmp_path / "x")])
    assert result.exit_code == 2 and "must be a directory inside" in result.output
    assert not (tmp_path / "x").exists()


@pytest.mark.db
@pytest.mark.serial
def test_cli_dump_backup_verify_and_drill(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str], pg_bin: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    src_dsn, _ = source
    monkeypatch.setenv("MI_PG_DSN", src_dsn)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "archive"))
    monkeypatch.setenv("MI_PG_ROOT", str(tmp_path / "fast"))
    monkeypatch.setenv("MI_PG_BIN", str(pg_bin))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")

    pre = invoke(["ops", "preflight"])
    assert pre.exit_code == 0, pre.output
    pre = invoke(["ops", "preflight", "--require-empty-db"])
    assert pre.exit_code == 2 and "not empty" in pre.output

    dumped = invoke(["ops", "dump", "--name", "20261201T000000Z-migration"])
    assert dumped.exit_code == 0, dumped.output
    dump_dir = Path(dumped.output.strip().splitlines()[-1])
    assert dump_dir.name == "20261201T000000Z-migration"

    ok = invoke(["ops", "verify-dump", str(dump_dir), "--copy-to-pg-root"])
    assert ok.exit_code == 0, ok.output
    assert (tmp_path / "fast" / "backups" / "pg" / dump_dir.name / DUMP_NAME).is_file()

    target = new_database()
    refused = invoke(["ops", "restore-drill", "--target-dsn", target])
    assert refused.exit_code == 2 and "No such option" in refused.output  # no drill target
    drill = invoke(["ops", "restore-drill"])
    assert drill.exit_code == 0, drill.output
    assert drill.output.startswith("PASS:") and "-> scratch cluster:" in drill.output
    assert list((tmp_path / "fast" / "scratch").iterdir()) == []
    target_engine = make_engine(target)
    try:
        assert counts(target_engine) == {}  # nothing restored anywhere but the scratch
    finally:
        target_engine.dispose()

    backup = invoke(["ops", "backup"])
    assert backup.exit_code == 0, backup.output

    refused = invoke(["ops", "restore", "--dump", str(dump_dir)])
    assert refused.exit_code == 2 and "--into-production" in refused.output
    refused = invoke(["ops", "restore", "--dump", str(dump_dir), "--into-production"])
    assert refused.exit_code == 2 and "not empty" in refused.output

    (dump_dir / DUMP_NAME).write_bytes(b"PGDMP corrupted")
    bad = invoke(["ops", "verify-dump", str(dump_dir)])
    assert bad.exit_code == 1
    failed = invoke(["ops", "restore-drill", "--dump", str(dump_dir)])
    assert failed.exit_code == 1 and failed.output.startswith("FAIL:")


@pytest.mark.db
def test_cli_restore_into_empty_production_database(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    _, engine = source
    dump_dir = dump_database(engine, tmp_path / "dumps")
    target = new_database()
    monkeypatch.setenv("MI_PG_DSN", target)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "archive"))
    monkeypatch.setenv("MI_PG_ROOT", str(tmp_path / "fast"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    result = invoke(["ops", "restore", "--dump", str(dump_dir), "--into-production"])
    assert result.exit_code == 0, result.output
    restored = make_engine(target)
    try:
        assert counts(restored) == counts(engine)
    finally:
        restored.dispose()


def test_cli_migrate_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MI_DATA_ROOT", "/Volumes/mi-archive/market-intelligence")
    args = [
        "ops", "migrate", "--source-env", "/Users/me/mi.env",
        "--source-mi", "/Users/me/mi/.venv/bin/mi", "--source-data-root", "/Users/me/d",
        "--source-blob-dir", "/Users/me/d/blobs", "--source-label", "com.mi.interim",
    ]  # fmt: skip
    result = invoke(args)
    assert result.exit_code == 0, result.output
    assert "# dry run" in result.output and "[10/10] start-services (manual)" in result.output
    assert "-migration" in result.output.splitlines()[0]
    start = result.output.split("[10/10] start-services", 1)[1]
    assert "com.mi.postgres.plist" not in start  # already running for preflight + restore
    for name in ("api", "mcp", "telegram", "workers", "scheduler", "backup", "session-probes"):
        assert f"com.mi.{name}.plist" in start
    resume = invoke([*args, "--from-step", "5"])
    assert resume.exit_code == 2 and "--stamp" in resume.output


def test_cli_migrate_uses_host2_interim_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MI_DATA_ROOT", "/Volumes/mi-archive/market-intelligence")
    result = invoke(["ops", "migrate"])
    assert result.exit_code == 0, result.output
    assert "/Volumes/mi-interim/etc/mi.env" in result.output
    assert "com.mi.interim.telegram" in result.output
    assert "verify-blobs /Volumes/mi-archive/market-intelligence/blobs" in result.output


@pytest.mark.db
def test_cli_parity_report_and_verify_blobs(
    source: tuple[str, Engine],
    tmp_path: Path,
    new_database: Callable[[], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    from sqlalchemy import text

    _, src_engine = source
    archive = tmp_path / "archive"
    fast = tmp_path / "fast"

    # Populate representative blob layouts in public.blobs and on disk before taking the dump:
    # 1. BlobStore (`blobs/<prefix>/<sha>`)
    # 2. Custom importer (`blobs/sha256/<prefix>/<sha>.html`)
    # 3. Email collector (`blobs/sha256/<prefix>/<sha>.eml`)
    # 4. Legacy importer (`file://` URI under data_root)
    with src_engine.begin() as conn:
        rows = conn.execute(
            text("SELECT blob_sha, clean_text FROM documents ORDER BY blob_sha")
        ).all()
        assert len(rows) >= 2
        sha0, body0 = str(rows[0][0]), str(rows[0][1]).encode("utf-8")
        sha1, body1 = str(rows[1][0]), str(rows[1][1]).encode("utf-8")

        uri0 = f"blobs/{sha0[:2]}/{sha0}"
        file0 = archive / uri0
        file0.parent.mkdir(parents=True, exist_ok=True)
        file0.write_bytes(body0)
        conn.execute(text("UPDATE blobs SET uri = :u WHERE sha256 = :s"), {"u": uri0, "s": sha0})

        uri1 = f"blobs/sha256/{sha1[:2]}/{sha1}.html"
        file1 = archive / uri1
        file1.parent.mkdir(parents=True, exist_ok=True)
        file1.write_bytes(body1)
        conn.execute(text("UPDATE blobs SET uri = :u WHERE sha256 = :s"), {"u": uri1, "s": sha1})

        eml_bytes = b"From: newsletter@example.com\r\nSubject: Digest\r\n\r\nMacro update"
        eml_sha = hashlib.sha256(eml_bytes).hexdigest()
        eml_uri = f"blobs/sha256/{eml_sha[:2]}/{eml_sha}.eml"
        eml_file = archive / eml_uri
        eml_file.parent.mkdir(parents=True, exist_ok=True)
        eml_file.write_bytes(eml_bytes)
        conn.execute(
            text("INSERT INTO blobs (sha256, uri, size_bytes, mime) VALUES (:s, :u, :b, :m)"),
            {"s": eml_sha, "u": eml_uri, "b": len(eml_bytes), "m": "message/rfc822"},
        )

        legacy_bytes = b"%PDF-1.7 legacy archive document"
        legacy_sha = hashlib.sha256(legacy_bytes).hexdigest()
        legacy_file = archive / "legacy" / "raw" / legacy_sha[:2] / legacy_sha[2:4] / legacy_sha
        legacy_file.parent.mkdir(parents=True, exist_ok=True)
        legacy_file.write_bytes(legacy_bytes)
        conn.execute(
            text("INSERT INTO blobs (sha256, uri, size_bytes, mime) VALUES (:s, :u, :b, :m)"),
            {
                "s": legacy_sha,
                "u": legacy_file.as_uri(),
                "b": len(legacy_bytes),
                "m": "application/pdf",
            },
        )

    dump_dir = dump_database(
        src_engine, archive / "backups" / "pg", stamp="20261201T120000Z-cutover"
    )
    target = new_database()
    monkeypatch.setenv("MI_PG_DSN", target)
    monkeypatch.setenv("MI_DATA_ROOT", str(archive))
    monkeypatch.setenv("MI_PG_ROOT", str(fast))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")

    restored = invoke(["ops", "restore", "--dump", str(dump_dir), "--into-production"])
    assert restored.exit_code == 0, restored.output

    vb = invoke(["ops", "verify-blobs", str(archive / "blobs"), "--check-db", "--strict"])
    assert vb.exit_code == 0, vb.output
    assert vb.output.startswith("PASS:")

    dry = invoke(["ops", "parity-report", "--dump", str(dump_dir), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert dry.output.startswith("PASS (dry run):")
    assert not (archive / "backups" / "drills").exists()

    full = invoke(["ops", "parity-report", "--dump", str(dump_dir)])
    assert full.exit_code == 0, full.output
    assert full.output.startswith("PASS:")
    assert len(list((archive / "backups" / "drills").glob("*-parity.json"))) == 1
