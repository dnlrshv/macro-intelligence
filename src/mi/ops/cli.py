"""``mi ops``: render templates, preflight, backups, restore drills, the host2 -> host1 migration.

Exit codes: 0 success, 1 verification failed, 2 refused or invalid input.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Annotated

import typer

from mi.ops.window import window_command

ops_app = typer.Typer(no_args_is_help=True, help="Operations: templates, backups, restore drills.")


def _fail(message: str | BaseException) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    if isinstance(message, BaseException):
        for note in getattr(message, "__notes__", ()):
            typer.echo(f"warning: {note}", err=True)
    return typer.Exit(code=2)


@ops_app.command()
def render(
    config: Annotated[Path, typer.Option(help="Host config, e.g. ops/config/host1.toml.")],
    out: Annotated[Path, typer.Option(help="Directory to render into (never installed).")],
) -> None:
    """Render LaunchAgents, service env, Postgres config and the tailscale serve script.

    --out must lie inside the host's MI_PG_ROOT or MI_DATA_ROOT (from --config), which must
    pass the volume guard; symlinks are resolved and may not lead outside that root."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.ops.backup import guarded_root
    from mi.ops.config import ConfigError, load_config
    from mi.ops.render import RenderError
    from mi.ops.render import render as do_render

    try:
        cfg = load_config(config)
        target = out.absolute()
        roots = [r for r in (cfg.pg_root, cfg.data_root) if target.is_relative_to(r)]
        if not roots or target in roots:
            raise RenderError(
                f"--out {str(out)!r} must be a directory inside {str(cfg.pg_root)!r} or "
                f"{str(cfg.data_root)!r}"
            )
        guarded_root(roots[0], get_settings())
        written = do_render(cfg, target, root=roots[0])
    except (ConfigError, RenderError, DataRootError, OSError) as exc:
        raise _fail(str(exc)) from exc
    for path in written:
        typer.echo(str(path))


@ops_app.command()
def preflight(
    require_empty_db: Annotated[
        bool, typer.Option(help="Also require the MI_PG_DSN database to be empty.")
    ] = False,
) -> None:
    """Check that both data volumes are mounted, guarded and enforce ownership."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.ops.backup import OpsSettings, guarded_data_root, guarded_pg_root

    settings = get_settings()
    try:
        data = guarded_data_root(settings)
        pg = guarded_pg_root(settings, OpsSettings())
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    typer.echo(f"data root ok: {data}")
    typer.echo(f"pg root ok: {pg}")
    if require_empty_db:
        from mi.db.engine import make_engine
        from mi.ops.pgtools import database_is_empty

        try:
            engine = make_engine(settings.require_pg_dsn())
        except RuntimeError as exc:
            raise _fail(str(exc)) from exc
        try:
            with engine.connect() as conn:
                empty = database_is_empty(conn)
        finally:
            engine.dispose()
        if not empty:
            raise _fail("the MI_PG_DSN database is not empty")
        typer.echo("database ok: empty")


@ops_app.command("prepare-dir")
def prepare_dir(
    path: Annotated[Path, typer.Argument(help="Absolute directory inside MI_DATA_ROOT.")],
) -> None:
    """Create PATH inside the guarded MI_DATA_ROOT before something else writes into it.

    Refused when PATH, or any symlink on the way or below it, resolves outside the data root
    (the migration's rsync destinations go through this first)."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.ops.backup import guarded_data_root
    from mi.ops.safefs import contained_dir, escaping_links, relative_parts

    settings = get_settings()
    try:
        root = guarded_data_root(settings)
        made = contained_dir(root, *relative_parts(settings.data_root, path))
        escapes = escaping_links(root, made)
        if escapes:
            raise DataRootError(
                f"{len(escapes)} symlink(s) under {str(made)!r} lead outside {str(root)!r}, "
                f"e.g. {str(escapes[0])!r}"
            )
    except DataRootError as exc:
        raise _fail(f"refused: {exc}") from exc
    typer.echo(str(made))


@ops_app.command()
def dump(
    name: Annotated[
        str | None, typer.Option(help="Dump directory name (default: UTC timestamp).")
    ] = None,
) -> None:
    """pg_dump MI_PG_DSN with a manifest into MI_DATA_ROOT/backups/pg/<name>.

    MI_DATA_ROOT must pass the volume guard and enforce ownership ("Owners: Enabled") - also
    on host2, where the migration runs this: on a noowners volume the dump's 0600 keeps no
    local user out. Checked before anything is created or pg_dump runs."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.ops.backup import (
        DumpError,
        OpsSettings,
        contained_dir,
        dump_database,
        guarded_data_root,
    )
    from mi.ops.pgtools import PgToolError

    settings = get_settings()
    try:
        dsn = settings.require_pg_dsn()
        parent = contained_dir(guarded_data_root(settings), "backups", "pg")
    except (RuntimeError, DataRootError) as exc:
        raise _fail(str(exc)) from exc
    engine = make_engine(dsn)
    try:
        path = dump_database(engine, parent, pg_bin=OpsSettings().pg_bin, stamp=name)
    except (DataRootError, DumpError, PgToolError) as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()
    typer.echo(str(path))


@ops_app.command()
@window_command
def backup() -> None:
    """Nightly: dump + Parquet export to ARCHIVE, second copies on mi-fast."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.ops.backup import DumpError, nightly_backup
    from mi.ops.pgtools import PgToolError

    settings = get_settings()
    try:
        engine = make_engine(settings.require_pg_dsn())
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    try:
        result = nightly_backup(engine, settings=settings)
    except (DataRootError, DumpError, PgToolError) as exc:
        raise _fail(str(exc)) from exc
    finally:
        engine.dispose()
    typer.echo(f"dump: {result.dump_dir}")
    typer.echo(f"dump copy: {result.second_copy}")
    typer.echo(f"export: {result.export_dir}")
    typer.echo(f"export manifest copy: {result.export_copy}")


@ops_app.command("verify-dump")
def verify_dump(
    dump_dir: Annotated[Path, typer.Argument(help="A dump directory (mi.dump + manifest.json).")],
    copy_to_pg_root: Annotated[
        bool, typer.Option(help="Then copy it to MI_PG_ROOT/backups/pg (verified).")
    ] = False,
) -> None:
    """Check a dump's size and sha256 against its manifest."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.ops.backup import (
        DumpError,
        OpsSettings,
        contained_dir,
        copy_dump,
        guarded_pg_root,
        verify_dump_dir,
    )

    try:
        manifest = verify_dump_dir(dump_dir)
    except DumpError as exc:
        typer.echo(f"FAIL: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"ok: {dump_dir} ({len(manifest['tables'])} tables)")
    if copy_to_pg_root:
        settings = get_settings()
        try:
            dest = contained_dir(guarded_pg_root(settings, OpsSettings()), "backups", "pg")
            typer.echo(f"copy: {copy_dump(dump_dir, dest)}")
        except (DataRootError, DumpError) as exc:
            raise _fail(str(exc)) from exc


def _print_report(report: object, path: Path | None) -> None:
    from mi.ops.drill import DrillReport

    assert isinstance(report, DrillReport)
    status = "PASS" if report.ok else "FAIL"
    typer.echo(
        f"{status}: {report.dump_name} -> {report.target}: {report.tables_checked} tables, "
        f"{report.rows_checked} rows"
    )
    for problem in report.mismatches:
        typer.echo(f"  mismatch: {problem}")
    if report.error:
        typer.echo(f"  error: {report.error}")
    if path:
        typer.echo(f"report: {path}")


@ops_app.command("restore-drill")
def restore_drill(
    dump_dir: Annotated[
        Path | None, typer.Option("--dump", help="Dump directory (default: the latest).")
    ] = None,
    source: Annotated[
        str, typer.Option(help="Where to find the latest dump: archive | fast.")
    ] = "archive",
) -> None:
    """Restore the latest dump into a scratch cluster and verify rows + checksums.

    The drill creates the cluster itself and restores nowhere else; it takes no target.
    Restoring into MI_PG_DSN is `mi ops restore --into-production`."""
    from mi.core.guard import DataRootError
    from mi.ops.backup import DumpError
    from mi.ops.drill import RestoreRefused, run_drill
    from mi.ops.pgtools import PgToolError

    if source not in ("archive", "fast"):
        raise _fail("--source must be archive or fast")
    try:
        report, path = run_drill(dump_dir=dump_dir, source=source)
    except (DataRootError, DumpError, PgToolError, RestoreRefused) as exc:
        raise _fail(exc) from exc
    _print_report(report, path)
    if not report.ok:
        raise typer.Exit(code=1)


@ops_app.command()
def restore(
    dump_dir: Annotated[Path, typer.Option("--dump", help="Dump directory to restore.")],
    into_production: Annotated[
        bool, typer.Option(help="Required: restore into the MI_PG_DSN database.")
    ] = False,
) -> None:
    """Restore a dump into the (empty) MI_PG_DSN database and verify it (cutover only)."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.ops.backup import OpsSettings, guarded_data_root, guarded_pg_root
    from mi.ops.drill import RestoreRefused, restore_and_verify
    from mi.ops.pgtools import PgToolError

    if not into_production:
        raise _fail("restoring into MI_PG_DSN needs --into-production")
    settings = get_settings()
    try:
        dsn = settings.require_pg_dsn()
        guarded_data_root(settings)
        guarded_pg_root(settings, OpsSettings())
        report = restore_and_verify(dump_dir, dsn, pg_bin=OpsSettings().pg_bin)
    except (RuntimeError, DataRootError, PgToolError, RestoreRefused) as exc:
        raise _fail(str(exc)) from exc
    _print_report(report, None)
    if not report.ok:
        raise typer.Exit(code=1)


@ops_app.command("verify-blobs")
def verify_blobs_cmd(
    blob_dir: Annotated[
        Path | None, typer.Argument(help="Blob directory inside MI_DATA_ROOT.")
    ] = None,
    check_db: Annotated[
        bool, typer.Option(help="Also verify every row in public.blobs against disk.")
    ] = False,
    strict: Annotated[
        bool, typer.Option(help="Reject any file whose name is not a 64-char hex sha256.")
    ] = False,
    source_data_root: Annotated[
        Path | None,
        typer.Option(help="Map source legacy/raw file URIs to MI_DATA_ROOT/legacy/raw."),
    ] = None,
) -> None:
    """Verify content-addressed blobs under MI_DATA_ROOT by SHA-256."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.ops.backup import guarded_data_root
    from mi.ops.migrate import MigrationError, verify_blobs

    settings = get_settings()
    try:
        root = guarded_data_root(settings)
        target = blob_dir or (settings.data_root / "blobs")
        if check_db:
            engine = make_engine(settings.require_pg_dsn())
            try:
                with engine.connect() as conn:
                    report = verify_blobs(
                        target,
                        data_root=root,
                        conn=conn,
                        strict=strict,
                        source_data_root=source_data_root,
                    )
            finally:
                engine.dispose()
        else:
            report = verify_blobs(
                target, data_root=root, strict=strict, source_data_root=source_data_root
            )
    except (RuntimeError, DataRootError, MigrationError) as exc:
        raise _fail(str(exc)) from exc
    status = "PASS" if report.ok else "FAIL"
    typer.echo(
        f"{status}: {report.blob_dir}: {report.files_checked} files "
        f"({report.content_addressed_checked} sha256 blobs, {report.db_blobs_checked} db rows, "
        f"{report.bytes_checked} bytes)"
    )
    for problem in report.mismatches:
        typer.echo(f"  mismatch: {problem}", err=True)
    if not report.ok:
        raise typer.Exit(code=1)


@ops_app.command("parity-report")
def parity_report_cmd(
    dump_dir: Annotated[
        Path | None, typer.Option("--dump", help="Dump directory (default: latest on ARCHIVE).")
    ] = None,
    blob_dir: Annotated[
        Path | None, typer.Option(help="Blob directory (default: MI_DATA_ROOT/blobs).")
    ] = None,
    source_data_root: Annotated[
        Path | None,
        typer.Option(help="Map source legacy/raw file URIs to MI_DATA_ROOT/legacy/raw."),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Check parity without writing a report file.")
    ] = False,
    json_out: Annotated[
        bool, typer.Option("--json", help="Print the full parity report as JSON.")
    ] = False,
) -> None:
    """Compare source dump row counts + checksums and blob sha256 against the restored target."""
    import json
    from dataclasses import asdict

    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.ops.backup import DumpError, contained_dir, guarded_data_root, latest_dump
    from mi.ops.migrate import MigrationError, parity_report
    from mi.ops.pgtools import PgToolError

    settings = get_settings()
    try:
        root = guarded_data_root(settings)
        resolved_dump = dump_dir or latest_dump(contained_dir(root, "backups", "pg"))
        dsn = settings.pg_dsn if dry_run else settings.require_pg_dsn()
        report, path = parity_report(
            resolved_dump,
            dsn,
            data_root=root,
            blob_dir=blob_dir,
            dry_run=dry_run,
            source_data_root=source_data_root,
        )
    except (RuntimeError, DataRootError, DumpError, MigrationError, PgToolError) as exc:
        raise _fail(str(exc)) from exc
    if json_out:
        typer.echo(json.dumps(asdict(report), indent=2, sort_keys=True))
    else:
        status = "PASS" if report.ok else "FAIL"
        mode = " (dry run)" if report.dry_run else ""
        typer.echo(
            f"{status}{mode}: {report.dump_name}: {report.tables_checked} tables "
            f"({report.source_rows} -> {report.target_rows} rows), "
            f"{report.blobs_checked} blobs ({report.blob_bytes_checked} bytes)"
        )
        for name, row in sorted(report.table_parity.items()):
            mark = "ok" if row["ok"] else "MISMATCH"
            typer.echo(f"  {name}: {row['source_rows']} -> {row['target_rows']} rows [{mark}]")
        for problem in report.mismatches:
            typer.echo(f"  mismatch: {problem}", err=True)
        if path:
            typer.echo(f"report: {path}")
    if not report.ok:
        raise typer.Exit(code=1)


@ops_app.command()
def migrate(
    source_env: Annotated[
        str, typer.Option(help="Env file on host2 for its `mi`.")
    ] = "/Volumes/mi-interim/etc/mi.env",
    source_mi: Annotated[
        str, typer.Option(help="Path of `mi` on host2.")
    ] = "/Volumes/mi-interim/repo/.venv/bin/mi",
    source_data_root: Annotated[
        str, typer.Option(help="host2's MI_DATA_ROOT.")
    ] = "/Volumes/mi-interim/data",
    source_blob_dir: Annotated[
        str, typer.Option(help="host2's blob directory.")
    ] = "/Volumes/mi-interim/data/blobs",
    source_host: Annotated[str, typer.Option(help="ssh alias of host2.")] = "host2",
    source_label: Annotated[
        list[str] | None,
        typer.Option(help="LaunchAgent label of a host2 writer to stop (repeatable)."),
    ] = None,
    blob_dir: Annotated[
        str | None, typer.Option(help="host1 blob dir (default MI_DATA_ROOT/blobs).")
    ] = None,
    label_prefix: Annotated[str, typer.Option(help="host1 LaunchAgent label prefix.")] = "com.mi",
    stamp: Annotated[
        str | None, typer.Option(help="Dump name; required with --from-step > 3.")
    ] = None,
    from_step: Annotated[int, typer.Option(help="Resume from this step (1-based).")] = 1,
    apply: Annotated[bool, typer.Option(help="Execute (default: print the plan).")] = False,
) -> None:
    """host2 -> host1 migration: print the plan, or run it with --apply."""
    from mi.core.settings import get_settings
    from mi.ops.config import APP_SERVICES, JOBS
    from mi.ops.migrate import (
        HOST2_INTERIM_LABELS,
        MigrationError,
        MigrationParams,
        build_plan,
        run_plan,
    )

    if from_step > 3 and not stamp:
        raise _fail("resuming after the dump step needs --stamp (the dump's name)")
    data_root = str(get_settings().data_root)
    mi_bin = os.environ.get("MI_BIN") or shutil.which("mi") or sys.argv[0]
    kwargs = {"stamp": stamp} if stamp else {}
    try:
        params = MigrationParams(
            source_host=source_host,
            source_env=source_env,
            source_mi=source_mi,
            source_data_root=source_data_root,
            source_blob_dir=source_blob_dir,
            mi_bin=str(Path(mi_bin).resolve()),
            data_root=data_root,
            blob_dir=blob_dir or f"{data_root}/blobs",
            source_labels=tuple(source_label) if source_label is not None else HOST2_INTERIM_LABELS,
            labels=tuple(f"{label_prefix}.{s}" for s in (*APP_SERVICES, *JOBS)),
            **kwargs,
        )
        plan = build_plan(params)
        typer.echo(f"# dump name: {params.stamp} (pass --stamp {params.stamp} to resume)")
        rc = run_plan(plan, apply=apply, from_step=from_step, echo=typer.echo)
    except MigrationError as exc:
        raise _fail(str(exc)) from exc
    if rc:
        raise typer.Exit(code=rc)


@ops_app.command(
    "run-now", context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def run_now(
    ctx: typer.Context,
    job: Annotated[
        str,
        typer.Argument(
            help="Job, e.g. collect.web, collect.work, extract.triage, annotate.run, labels.build, db.export, ops.backup."
        ),
    ],
) -> None:
    """Owner's one-invocation window override. Remaining arguments go to the existing CLI.

    Data-root, source/session, quota, and idempotency checks remain in their original paths.
    This command never installs jobs or writes a persistent bypass flag.
    """
    from typer.main import get_command

    from mi.cli import app
    from mi.ops.config import COLLECTOR_KINDS
    from mi.ops.window import override_window

    jobs = {
        "collect.web",
        "collect.rss",
        "collect.telegram",
        "collect.telegram-history",
        "collect.work",
        "collect.email",
        "collect.probe-sessions",
        "backfill.anchors",
        "backfill.archive",
        "backfill.listing",
        "backfill.work",
        "backfill.chunks",
        "extract.triage",
        "extract.forecasts",
        "annotate.run",
        "labels.build",
        "db.export",
        "ops.backup",
        "tb-feed.export",
        "import.jsonl",
        "import.legacy",
        "import.news-unified",
        "collect.edisclosure",
    }
    aliases = {
        "backup": "ops.backup",
        "session-probes": "collect.probe-sessions",
        "annotation-panel": "annotate.run",
    }
    collector_jobs = {f"collect-{kind}": kind for kind in COLLECTOR_KINDS}
    original = job
    job = aliases.get(job, job)
    if job not in jobs and original not in collector_jobs:
        raise _fail(
            f"unknown job {job!r}; choose {', '.join(sorted(jobs | aliases.keys() | collector_jobs.keys()))}"
        )
    command = get_command(app)

    def invoke(args: list[str]) -> None:
        code = command.main(args=args, standalone_mode=False)
        if isinstance(code, int) and code:
            raise typer.Exit(code)

    with override_window():
        if original in collector_jobs:
            # Use the same scheduler/worker pair as the rendered collector job.
            kind = collector_jobs[original]
            invoke(["collect", "schedule", "--kind", kind])
            invoke(["collect", "work", "--kind", kind, *ctx.args])
        elif job in {"backfill.archive", "backfill.listing"}:
            invoke(["backfill", "work", "--kind", job.split(".")[1], *ctx.args])
        else:
            invoke([*job.split("."), *ctx.args])
