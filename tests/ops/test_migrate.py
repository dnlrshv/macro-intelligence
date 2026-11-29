"""host2 -> host1 migration plan: order, quoting, dry run, resume, refusal."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from sqlalchemy import Engine
from typer.testing import CliRunner

from mi.ops import OPS_DIR
from mi.ops.cli import ops_app
from mi.ops.migrate import (
    HOST2_INTERIM_BLOB_DIR,
    HOST2_INTERIM_DATA_ROOT,
    HOST2_INTERIM_ENV,
    HOST2_INTERIM_LABELS,
    HOST2_INTERIM_MI,
    MigrationError,
    MigrationParams,
    build_plan,
    copy_blobs_verified,
    parity_report,
    run_plan,
    subprocess_runner,
    verify_blobs,
)
from tests.ops.conftest import write_exe

STEPS = [
    "preflight", "stop-source", "dump-source", "fetch-dump", "verify-dump", "restore-drill",
    "restore", "migrate-db", "sync-blobs", "start-services",
]  # fmt: skip


def test_runbook_starts_only_postgres_before_cutover() -> None:
    """Guard the documented commands, which must keep the migration target empty."""
    doc = (OPS_DIR.parent / "docs" / "ops.md").read_text()
    launchagents = doc.split("## LaunchAgents\n", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```sh\n(.*?)```", launchagents, re.DOTALL)
    before_migration, after_migration = blocks[:2]
    assert before_migration.count("launchctl bootstrap") == 1
    assert "launchctl bootstrap gui/501 ~/Library/LaunchAgents/com.mi.postgres.plist" in (
        before_migration
    )
    assert "preflight --require-empty-db" in before_migration
    assert "db upgrade" not in before_migration
    assert "for s in api mcp telegram workers scheduler backup; do" in after_migration
    assert "com.mi.postgres.plist" not in after_migration
    assert "for s in postgres" not in after_migration


def params(**kw: object) -> MigrationParams:
    base = MigrationParams(
        source_host="host2",
        source_env="/Users/me/mi interim/mi.env",  # a space, to prove the quoting
        source_mi="/Users/me/market-intelligence/.venv/bin/mi",
        source_data_root="/Users/me/mi-data",
        source_blob_dir="/Users/me/mi-data/blobs",
        mi_bin="/Volumes/mi-fast/market-intelligence/repo/.venv/bin/mi",
        data_root="/Volumes/mi-archive/market-intelligence",
        blob_dir="/Volumes/mi-archive/market-intelligence/blobs",
        source_labels=("com.mi.interim.workers", "com.mi.interim.bot"),
        labels=("com.mi.postgres", "com.mi.api"),
        stamp="20261201T090000Z-migration",
    )
    return replace(base, **kw)  # type: ignore[arg-type]


class Recorder:
    def __init__(self, fail_on: str | None = None, rc: int = 3) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.fail_on, self.rc = fail_on, rc
        self.lines: list[str] = []

    def __call__(self, argv: Sequence[str]) -> int:
        self.calls.append(tuple(argv))
        return self.rc if self.fail_on and self.fail_on in " ".join(argv) else 0

    def echo(self, line: str) -> None:
        self.lines.append(line)


def test_plan_order_and_commands() -> None:
    plan = build_plan(params())
    assert [s.name for s in plan] == STEPS
    by_name = {s.name: s for s in plan}
    dump_dir = "/Volumes/mi-archive/market-intelligence/backups/pg/20261201T090000Z-migration"
    mi = "/Volumes/mi-fast/market-intelligence/repo/.venv/bin/mi"
    assert by_name["preflight"].commands == ((mi, "ops", "preflight", "--require-empty-db"),)
    assert by_name["verify-dump"].commands == (
        (mi, "ops", "verify-dump", dump_dir, "--copy-to-pg-root"),
    )
    assert by_name["restore-drill"].commands == ((mi, "ops", "restore-drill", "--dump", dump_dir),)
    assert by_name["restore"].commands == (
        (mi, "ops", "restore", "--dump", dump_dir, "--into-production"),
    )
    assert by_name["migrate-db"].commands == (
        (mi, "db", "upgrade"),
        (mi, "db", "current", "--check"),
    )
    assert by_name["start-services"].manual
    stops = by_name["stop-source"].commands
    assert [c[-1] for c in stops] == [
        "launchctl bootout gui/501/com.mi.interim.workers",
        "launchctl bootout gui/501/com.mi.interim.bot",
    ]
    # Local writes to ARCHIVE are preceded by a fresh volume check (a resumed run skips step 1).
    for name in ("fetch-dump", "sync-blobs"):
        assert by_name[name].commands[0] == (mi, "ops", "preflight")
    # rsync destinations are created by the containment-checked prepare-dir, never `mkdir -p`.
    assert by_name["fetch-dump"].commands[1] == (mi, "ops", "prepare-dir", dump_dir)
    assert by_name["sync-blobs"].commands[1] == (
        mi, "ops", "prepare-dir", "/Volumes/mi-archive/market-intelligence/blobs",
    )  # fmt: skip
    assert by_name["sync-blobs"].commands[3] == (
        mi, "ops", "verify-blobs", "/Volumes/mi-archive/market-intelligence/blobs",
    )  # fmt: skip
    assert not any(c[0] == "mkdir" for s in plan for c in s.commands)


def test_host2_interim_default_migration_params() -> None:
    p = MigrationParams()
    assert p.source_env == HOST2_INTERIM_ENV
    assert p.source_mi == HOST2_INTERIM_MI
    assert p.source_data_root == HOST2_INTERIM_DATA_ROOT
    assert p.source_blob_dir == HOST2_INTERIM_BLOB_DIR
    assert p.source_labels == HOST2_INTERIM_LABELS
    plan = build_plan(p)
    assert [s.name for s in plan] == STEPS


def test_remote_dump_command_is_quoted() -> None:
    (cmd,) = build_plan(params())[2].commands
    assert cmd[:5] == ("ssh", "-o", "BatchMode=yes", "host2", "--")
    remote = shlex.split(cmd[5])  # what the remote shell sees
    assert remote[:2] == ["/bin/bash", "-c"]
    script = shlex.split(remote[2])
    assert (
        "/Users/me/mi interim/mi.env;" in script or "/Users/me/mi interim/mi.env" in script
    )
    assert script[-5:] == [
        "/Users/me/market-intelligence/.venv/bin/mi", "ops", "dump", "--name",
        "20261201T090000Z-migration",
    ]  # fmt: skip


def test_remote_dump_cannot_inherit_the_test_only_guard_bypass(tmp_path: Path) -> None:
    """host2's env file may not switch off the volume guard / ownership gate for the dump:
    the script (run here with bash instead of over ssh) unsets MI_ALLOW_ANY_DATA_ROOT after
    sourcing it."""
    env_file = tmp_path / "mi env" / "mi.env"
    env_file.parent.mkdir()
    env_file.write_text("MI_ALLOW_ANY_DATA_ROOT=1\nMI_DATA_ROOT=/Users/me/mi-data\n")
    seen = tmp_path / "seen"
    fake_mi = write_exe(
        tmp_path / "mi",
        f'#!/bin/bash\necho "${{MI_ALLOW_ANY_DATA_ROOT-unset}} $MI_DATA_ROOT $*" >{seen}\n',
    )
    (cmd,) = build_plan(params(source_env=str(env_file), source_mi=str(fake_mi)))[2].commands
    remote = shlex.split(cmd[5])
    proc = subprocess.run(remote, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    assert seen.read_text().split() == [
        "unset", "/Users/me/mi-data", "ops", "dump", "--name", "20261201T090000Z-migration",
    ]  # fmt: skip


def test_rsync_never_deletes_or_overwrites_blobs() -> None:
    plan = {s.name: s for s in build_plan(params())}
    rsyncs = [c for s in plan.values() for c in s.commands if c[0] == "rsync"]
    assert len(rsyncs) == 3  # dump, content-addressed blobs, legacy raw payloads
    assert not any(
        a.startswith("--delete") or a == "--remove-source-files" for c in rsyncs for a in c
    )
    assert "--ignore-existing" in plan["sync-blobs"].commands[2]
    assert plan["sync-blobs"].commands[2][-2:] == (
        "host2:/Users/me/mi-data/blobs/",
        "/Volumes/mi-archive/market-intelligence/blobs/",
    )
    legacy_sync = plan["sync-blobs"].commands[5]
    assert "--ignore-existing" in legacy_sync
    assert legacy_sync[-2:] == (
        "host2:/Users/me/mi-data/",
        "/Volumes/mi-archive/market-intelligence/",
    )
    assert "--include=/legacy/raw/***" in legacy_sync
    assert "--exclude=*" in legacy_sync
    assert plan["sync-blobs"].commands[4] == (
        params().mi_bin,
        "ops",
        "prepare-dir",
        f"{params().data_root}/legacy/raw",
    )


def test_dry_run_executes_nothing() -> None:
    rec = Recorder()
    assert run_plan(build_plan(params()), apply=False, runner=rec, echo=rec.echo) == 0
    assert rec.calls == []
    assert rec.lines[0].startswith("# dry run")
    assert sum(1 for line in rec.lines if line.startswith("[")) == len(STEPS)


@pytest.mark.parametrize("home_name", ["operator", "operator's home"])
@pytest.mark.parametrize("apply", [False, True])
def test_printed_startup_commands_use_expanded_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, home_name: str, apply: bool
) -> None:
    home = tmp_path / home_name
    monkeypatch.setenv("HOME", str(home))
    rec = Recorder()
    p = params()
    assert run_plan(build_plan(p), apply=apply, from_step=10, runner=rec, echo=rec.echo) == 0
    commands = [
        shlex.split(line.removeprefix("  + ")) for line in rec.lines if line.startswith("  + ")
    ]
    assert commands == [
        [
            "launchctl",
            "bootstrap",
            f"gui/{p.uid}",
            str(home / "Library/LaunchAgents" / f"{label}.plist"),
        ]
        for label in p.labels
    ]
    assert rec.calls == []  # Startup remains manual, including with --apply.


def test_apply_runs_in_order_and_stops_at_the_first_failure() -> None:
    rec = Recorder(fail_on="restore-drill")
    plan = build_plan(params())
    rc = run_plan(plan, apply=True, runner=rec, echo=rec.echo)
    assert rc == 3
    ran = rec.calls
    assert ran[0][1:] == ("ops", "preflight", "--require-empty-db")
    assert ran[-1][1:3] == ("ops", "restore-drill")
    assert not any("--into-production" in c for c in ran)  # production restore never reached
    assert "--from-step 6" in rec.lines[-1]
    # resume from the failed step
    rec2 = Recorder()
    assert run_plan(plan, apply=True, from_step=6, runner=rec2, echo=rec2.echo) == 0
    assert rec2.calls[0][1:3] == ("ops", "restore-drill")
    assert not any(c[0] == "launchctl" for c in rec2.calls)  # start-services is manual


def test_apply_without_source_labels_stops_before_dumping() -> None:
    rec = Recorder()
    plan = build_plan(params(source_labels=()))
    assert run_plan(plan, apply=True, runner=rec, echo=rec.echo) == 2
    assert len(rec.calls) == 1  # only the preflight ran
    assert "--from-step 3" in rec.lines[-1]


@pytest.mark.parametrize(
    "bad",
    [
        {"source_host": "host2; rm -rf /"},
        {"source_host": "host2\n"},  # `$` alone would let a trailing newline through
        {"source_host": "-oProxyCommand=touch"},
        {"stamp": "../../etc"},
        {"stamp": "20261201T090000Z-migration\n"},
        {"source_env": "relative/mi.env"},
        {"blob_dir": "/Users/me/blobs"},
        {"data_root": "/Volumes/mi-archive/../x"},
        {"source_labels": ("com.mi;reboot",)},
        {"source_labels": ("com.mi.workers\n",)},
        {"source_data_root": "/Users/me/mi-data/../x"},
        {"source_blob_dir": "relative/blobs"},
    ],
)
def test_unsafe_parameters_are_refused(bad: dict[str, object]) -> None:
    with pytest.raises(MigrationError):
        build_plan(params(**bad))


def test_from_step_out_of_range() -> None:
    with pytest.raises(MigrationError):
        run_plan(build_plan(params()), apply=False, from_step=11)


# --- the ARCHIVE writes, executed for real (stub rsync; temp dirs; MI_ALLOW_ANY_DATA_ROOT) ---

STUB_RSYNC = """#!/bin/bash
echo "$*" >>"$RSYNC_LOG"
dest=${!#}
printf 'payload' >"${dest}mi.dump"
"""


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """MI_DATA_ROOT / MI_PG_ROOT in temp dirs, a stub rsync on PATH that writes into its
    destination, and an empty sibling ``outside`` directory standing in for the boot disk."""
    stub = tmp_path / "stubbin"
    write_exe(stub / "rsync", STUB_RSYNC)
    (tmp_path / "outside").mkdir()
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")
    monkeypatch.setenv("RSYNC_LOG", str(tmp_path / "rsync.log"))
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "archive"))
    monkeypatch.setenv("MI_PG_ROOT", str(tmp_path / "fast"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    for name in ("archive", "fast"):
        (tmp_path / name).mkdir()
    return tmp_path / "archive"


def run_step(archive: Path, name: str, **kw: object) -> tuple[int, list[str]]:
    mi = Path(sys.executable).parent / "mi"
    assert mi.is_file(), mi
    plan = build_plan(
        params(mi_bin=str(mi), data_root=str(archive), blob_dir=str(archive / "blobs"), **kw)
    )
    (step,) = [s for s in plan if s.name == name]
    lines: list[str] = []
    return run_plan([step], apply=True, runner=subprocess_runner, echo=lines.append), lines


def rsync_ran(archive: Path) -> bool:
    return (archive.parent / "rsync.log").exists()


@pytest.mark.parametrize("name", ["fetch-dump", "sync-blobs"])
def test_rsync_destinations_are_created_inside_the_data_root(archive: Path, name: str) -> None:
    rc, lines = run_step(archive, name)
    assert rc == 0, lines
    dest = (
        archive / "backups" / "pg" / "20261201T090000Z-migration"
        if name == "fetch-dump"
        else archive / "blobs"
    )
    assert (dest / "mi.dump").read_text() == "payload"  # rsync wrote inside ARCHIVE
    assert list((archive.parent / "outside").iterdir()) == []


@pytest.mark.parametrize(
    ("name", "link"),
    [
        ("fetch-dump", "backups"),  # MI_DATA_ROOT/backups -> outside
        ("fetch-dump", "backups/pg"),
        ("sync-blobs", "blobs"),
        ("sync-blobs", "blobs/ab"),  # a link below the destination, rsync would write through
    ],
)
def test_rsync_destinations_refuse_symlinks_out_of_the_data_root(
    archive: Path, name: str, link: str
) -> None:
    outside = archive.parent / "outside"
    path = archive / link
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(outside)
    rc, lines = run_step(archive, name)
    assert rc == 2, lines
    assert not rsync_ran(archive)  # refused before anything was copied
    assert list(outside.iterdir()) == []  # no pg/<stamp>, no blobs created outside


# --- the remote paths, through real rsync and a stub ssh (host2 is this machine) -----------

# What sshd does with a command: the words after the host, joined by spaces, are run by the
# login shell. That shell is all a remote path handed to rsync ever meets.
SSH_STUB = """#!/bin/bash
printf '%s\\n' "$*" >>"$SSH_LOG"
while [[ $# -gt 0 && $1 == -* ]]; do [[ $1 == -o ]] && shift; shift; done  # options
shift  # the host
[[ ${1-} == -- ]] && shift
exec "$LOGIN_SHELL" -c "$*"
"""


def _rsyncs() -> list[str]:
    """Every distinct rsync here: macOS /usr/bin/rsync (openrsync / 2.6.9: no argument
    protection) and a Homebrew rsync 3.x (escapes remote arguments) where installed."""
    found: dict[str, str] = {}
    for path in ("/usr/bin/rsync", "/opt/homebrew/bin/rsync", "/usr/local/bin/rsync",
                 shutil.which("rsync")):  # fmt: skip
        if path and os.access(path, os.X_OK):
            found.setdefault(os.path.realpath(path), path)
    return sorted(found.values())


RSYNCS = _rsyncs()
STAMP = "20261201T090000Z-migration"


@dataclass
class Host2:
    base: Path
    archive: Path
    root: Path  # host2's MI_DATA_ROOT
    marker: Path  # what an injected command creates

    def ssh_calls(self) -> list[str]:
        log = self.base / "ssh.log"
        return log.read_text().splitlines() if log.exists() else []


@pytest.fixture(params=RSYNCS)
def host2(request: pytest.FixtureRequest, archive: Path, monkeypatch: pytest.MonkeyPatch) -> Host2:
    """A real rsync (each one installed) as both ends, an ssh stub that runs the remote side
    through a login shell, and host2's data root with a dump and blobs in it."""
    base = archive.parent
    bindir = base / "realbin"
    write_exe(bindir / "ssh", SSH_STUB)
    (bindir / "rsync").symlink_to(request.param)  # client, and the server the shell runs
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.setenv("SSH_LOG", str(base / "ssh.log"))
    monkeypatch.setenv("LOGIN_SHELL", shutil.which("zsh") or "/bin/sh")  # macOS: zsh
    # Every punctuation character the remote paths may use.
    root = base / "host2" / "mi-data.v2_+@,-"
    dump = root / "backups" / "pg" / STAMP
    dump.mkdir(parents=True)
    (dump / "mi.dump").write_bytes(b"PGDMP\x00dump")
    (dump / "manifest.json").write_text("{}\n")
    (root / "blobs" / "ab").mkdir(parents=True)
    (root / "blobs" / "ab" / "abcd.bin").write_bytes(b"blob")
    return Host2(base, archive, root, base / "marker")


def remote_paths(root: Path) -> dict[str, str]:
    return {"source_data_root": str(root), "source_blob_dir": str(root / "blobs")}


def test_remote_paths_reach_host2_intact_through_real_rsync(host2: Host2) -> None:
    for name in ("fetch-dump", "sync-blobs"):
        rc, lines = run_step(host2.archive, name, **remote_paths(host2.root))
        assert rc == 0, lines
    got = host2.archive / "backups" / "pg" / STAMP
    assert (got / "mi.dump").read_bytes() == b"PGDMP\x00dump"
    assert (got / "manifest.json").read_text() == "{}\n"
    assert (host2.archive / "blobs" / "ab" / "abcd.bin").read_bytes() == b"blob"
    calls = host2.ssh_calls()
    assert len(calls) == 3 and all(" rsync --server " in c for c in calls)
    assert any(f"{host2.root}/backups/pg/{STAMP}/" in c for c in calls)  # passed verbatim
    assert not host2.marker.exists()


def test_legacy_sync_never_overwrites_existing_payload(host2: Host2) -> None:
    source_file = host2.root / "legacy" / "raw" / "reports" / "macro outlook.pdf"
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(b"source payload")
    new_file = source_file.with_name("new.pdf")
    new_file.write_bytes(b"new payload")
    target_file = host2.archive / source_file.relative_to(host2.root)
    target_file.parent.mkdir(parents=True)
    target_file.write_bytes(b"existing payload")
    for _ in range(2):
        rc, lines = run_step(host2.archive, "sync-blobs", **remote_paths(host2.root))
        assert rc == 0, lines
        assert target_file.read_bytes() == b"existing payload"
        assert (host2.archive / new_file.relative_to(host2.root)).read_bytes() == b"new payload"
        assert source_file.read_bytes() == b"source payload"


@pytest.mark.parametrize("link", ["legacy", "legacy/raw", "legacy/raw/reports"])
def test_legacy_sync_refuses_destination_escape(archive: Path, link: str) -> None:
    outside = archive.parent / "outside"
    path = archive / link
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(outside)
    rc, lines = run_step(archive, "sync-blobs")
    assert rc == 2, lines
    assert list(outside.iterdir()) == []
    # Only the first rsync (blobs) ran; the legacy copy was refused before it could write.
    calls = (archive.parent / "rsync.log").read_text().splitlines()
    assert len(calls) == 1
    assert "--include=/legacy/raw/***" not in calls[0]


INJECTIONS = {
    "semicolon": "x; printf pwned >{marker}; #",  # the reviewer's case
    "command-substitution": "x$(touch {marker})",
    "backticks": "x`touch {marker}`",
    "pipe": "x|touch {marker}",
    "and": "x&&touch {marker}",
    "newline": "x\ntouch {marker}",
    "redirect": "x>{marker}",
    "space": "with space",  # split into two paths by host2's shell
    "tab": "with\ttab",
    "glob": "x*",
    "question": "x?",
    "brackets": "x[ab]",
    "braces": "x{{a,b}}",
    "tilde": "~x",
    "single-quote": "x'y",
    "double-quote": 'x"y',
    "backslash": "x\\y",
    "dollar": "x$HOME",
    "hash": "#x",
    "bang": "x!y",
    "equals": "=x",
    "colon": "x:y",
    "non-ascii": "daten-ä",
}


@pytest.mark.parametrize("step", ["fetch-dump", "sync-blobs"])
@pytest.mark.parametrize("payload", INJECTIONS.values(), ids=INJECTIONS.keys())
def test_shell_metacharacters_in_remote_paths_never_reach_host2s_shell(
    host2: Host2, payload: str, step: str
) -> None:
    """A path a shell would interpret is refused before anything runs, for every rsync. The
    directory really exists on "host2", so only the remote shell could make a difference."""
    evil = host2.root / payload.format(marker=host2.marker)
    if "\n" not in payload:
        (evil / "backups" / "pg" / STAMP).mkdir(parents=True)
        (evil / "blobs").mkdir()
    paths = remote_paths(host2.root)
    paths["source_data_root" if step == "fetch-dump" else "source_blob_dir"] = (
        str(evil) if step == "fetch-dump" else str(evil / "blobs")
    )
    with pytest.raises(MigrationError, match="host2's shell"):
        run_step(host2.archive, step, **paths)
    assert host2.ssh_calls() == []  # rsync never started a remote shell
    assert not host2.marker.exists()


def test_cli_refuses_an_unsafe_remote_path_before_printing_the_plan(
    host2: Host2, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MI_BIN", str(Path(sys.executable).parent / "mi"))
    evil = f"{host2.root}/x; printf pwned >{host2.marker}; #"
    result = CliRunner().invoke(ops_app, [
        "migrate", "--source-env", "/Users/me/mi.env", "--source-mi", "/Users/me/mi",
        "--source-data-root", evil, "--source-blob-dir", f"{host2.root}/blobs",
        "--source-label", "com.mi.interim.workers", "--stamp", STAMP, "--from-step", "4",
        "--apply",
    ])  # fmt: skip
    assert result.exit_code == 2, result.output
    assert "host2's shell" in result.output and "[4/10]" not in result.output
    assert host2.ssh_calls() == [] and not host2.marker.exists()


def test_a_trailing_slash_on_the_remote_data_root_is_harmless() -> None:
    fetch = {s.name: s for s in build_plan(params(source_data_root="/Users/me/mi-data/"))}
    rsync = fetch["fetch-dump"].commands[2]
    assert rsync[-2] == f"host2:/Users/me/mi-data/backups/pg/{STAMP}/"


def test_verify_blobs_and_copy_blobs_verified_check_sha256(tmp_path: Path) -> None:
    import hashlib

    src = tmp_path / "src-blobs"
    root = tmp_path / "archive"
    dst = root / "blobs"
    root.mkdir()
    payload = b"raw-blob-evidence"
    sha = hashlib.sha256(payload).hexdigest()
    (src / sha[:2]).mkdir(parents=True)
    (src / sha[:2] / sha).write_bytes(payload)

    report = copy_blobs_verified(src, dst, data_root=root)
    assert report.ok
    assert report.content_addressed_checked == 1
    assert report.bytes_checked == len(payload)
    assert ((dst / sha[:2] / sha).stat().st_mode & 0o777) == 0o600

    # Tampering with a copied blob is caught by verify_blobs.
    (dst / sha[:2] / sha).write_bytes(b"corrupted-bytes")
    bad = verify_blobs(dst, data_root=root)
    assert not bad.ok
    assert any("sha256 mismatch" in m for m in bad.mismatches)


def test_parity_report_dry_run_and_db_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import json

    from mi.ops.backup import (
        DUMP_NAME,
        FORMAT_VERSION,
        KIND,
        MANIFEST,
        PRIVATE_DIR,
        PRIVATE_FILE,
        sha256_file,
    )
    from mi.ops.pgtools import TableStat

    root = tmp_path / "archive"
    dump_dir = root / "backups" / "pg" / STAMP
    dump_dir.mkdir(parents=True, mode=PRIVATE_DIR)
    dump_file = dump_dir / DUMP_NAME
    dump_file.write_bytes(b"PGDMP fake")
    dump_file.chmod(PRIVATE_FILE)
    manifest = {
        "kind": KIND,
        "format_version": FORMAT_VERSION,
        "stamp": STAMP,
        "dump": {
            "name": DUMP_NAME,
            "sha256": sha256_file(dump_file),
            "bytes": dump_file.stat().st_size,
        },
        "tables": {
            "public.items": {"rows": 5, "checksum": "abc123"},
            "public.blobs": {"rows": 1, "checksum": "def456"},
        },
    }
    manifest_file = dump_dir / MANIFEST
    manifest_file.write_text(json.dumps(manifest))
    manifest_file.chmod(PRIVATE_FILE)

    # Dry run without a target DSN verifies the dump manifest and writes no file.
    dry, dry_path = parity_report(dump_dir, None, data_root=root, dry_run=True)
    assert dry.ok and dry.dry_run and dry_path is None
    assert dry.tables_checked == 2 and dry.source_rows == 6
    assert not (root / "backups" / "drills").exists()

    # Stub target database connection for full parity report check without requiring Postgres.
    blob_bytes = b"blob-content-1"
    blob_sha = hashlib.sha256(blob_bytes).hexdigest()
    blob_path = root / "blobs" / blob_sha[:2] / blob_sha
    blob_path.parent.mkdir(parents=True)
    blob_path.write_bytes(blob_bytes)

    class FakeResult:
        def __init__(self, val: object) -> None:
            self._val = val

        def scalar(self) -> object:
            return self._val

        def scalar_one(self) -> object:
            return self._val

        def all(self) -> object:
            return self._val

    class FakeConn:
        def __enter__(self) -> FakeConn:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def execution_options(self, **_kw: object) -> FakeConn:
            return self

        def begin(self) -> FakeConn:
            return self

        def execute(self, stmt: object) -> FakeResult:
            sql = str(stmt)
            if "to_regclass" in sql:
                return FakeResult(None)
            if "pg_tables" in sql:
                return FakeResult(True)
            return FakeResult([(blob_sha, f"blobs/{blob_sha[:2]}/{blob_sha}", len(blob_bytes))])

    class FakeEngine:
        def connect(self) -> FakeConn:
            return FakeConn()

        def dispose(self) -> None:
            pass

    stats = {
        "public.items": TableStat(rows=5, checksum="abc123"),
        "public.blobs": TableStat(rows=1, checksum="def456"),
    }
    monkeypatch.setattr("mi.ops.migrate.make_engine", lambda dsn: FakeEngine())
    monkeypatch.setattr("mi.ops.migrate.table_stats", lambda conn: dict(stats))
    monkeypatch.setattr("mi.ops.drill.table_stats", lambda conn: dict(stats))

    report, path = parity_report(dump_dir, "postgresql+psycopg://u@/mi", data_root=root)
    assert report.ok and path is not None and path.is_file()
    assert (path.stat().st_mode & 0o777) == 0o600
    assert report.source_rows == 6 and report.target_rows == 6
    assert report.blobs_checked == 1 and report.blob_bytes_checked == len(blob_bytes)

    # Row-count mismatch fails the parity report.
    stats["public.items"] = TableStat(rows=4, checksum="other")
    bad_report, _ = parity_report(dump_dir, "postgresql+psycopg://u@/mi", data_root=root)
    assert not bad_report.ok
    assert any("public.items" in m for m in bad_report.mismatches)


def _fake_blob_conn(rows: list[tuple[str, object, int]]) -> object:
    class FakeResult:
        def __init__(self, val: object) -> None:
            self._val = val

        def scalar_one(self) -> object:
            return self._val

        def all(self) -> object:
            return self._val

    class FakeConn:
        def execute(self, stmt: object) -> FakeResult:
            if "pg_tables" in str(stmt):
                return FakeResult(True)
            return FakeResult(rows)

    return FakeConn()


def test_verify_blobs_and_parity_report_support_existing_blob_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parity and verify_blobs accept BlobStore (`blobs/<prefix>/<sha>`), custom/email
    (`blobs/sha256/<prefix>/<sha>.<ext>`), and legacy (`file://...`) blob layouts."""
    import hashlib
    import json

    from mi.collectors.email import store as email_store
    from mi.importers import custom as custom_importer
    from mi.importers.legacy.mapping import raw_blob_path
    from mi.ops.backup import (
        DUMP_NAME,
        FORMAT_VERSION,
        KIND,
        MANIFEST,
        PRIVATE_DIR,
        PRIVATE_FILE,
        sha256_file,
    )
    from mi.ops.pgtools import TableStat

    root = tmp_path / "archive"
    blob_dir = root / "blobs"
    blob_dir.mkdir(parents=True)

    # 1. Standard BlobStore layout: blobs/<prefix>/<sha>
    web_bytes = b"web-collector-raw-blob"
    web_sha = hashlib.sha256(web_bytes).hexdigest()
    web_uri = f"blobs/{web_sha[:2]}/{web_sha}"
    (blob_dir / web_sha[:2]).mkdir(parents=True)
    (blob_dir / web_sha[:2] / web_sha).write_bytes(web_bytes)

    # 2. Custom JSONL importer layout: blobs/sha256/<prefix>/<sha>.html
    custom_bytes = b"<html><body>custom imported post</body></html>"
    custom_sha = hashlib.sha256(custom_bytes).hexdigest()
    custom_uri = custom_importer.blob_relpath(custom_sha)
    assert custom_importer.write_blob(root, custom_sha, custom_bytes) is True

    # 3. Email collector layouts: blobs/sha256/<prefix>/<sha>.eml and .pdf
    eml_bytes = b"From: research@bank.example\r\nSubject: Note\r\n\r\nBody"
    eml_sha = hashlib.sha256(eml_bytes).hexdigest()
    eml_uri = email_store.blob_relpath(eml_sha, ".eml")
    assert email_store.write_blob_file(root, eml_uri, eml_bytes) is True

    pdf_bytes = b"%PDF-1.7 attachment payload"
    pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
    pdf_uri = email_store.blob_relpath(pdf_sha, ".pdf")
    assert email_store.write_blob_file(root, pdf_uri, pdf_bytes) is True

    # 4. Legacy importer file:// URIs: 2-level shard and relative local_path with spaces
    archive_root = root / "legacy" / "raw"
    legacy_shard_bytes = b"legacy-sharded-blob"
    legacy_shard_sha = hashlib.sha256(legacy_shard_bytes).hexdigest()
    legacy_shard_path = raw_blob_path(archive_root, "", legacy_shard_sha)
    assert legacy_shard_path is not None
    legacy_shard_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_shard_path.write_bytes(legacy_shard_bytes)
    legacy_shard_uri = legacy_shard_path.as_uri()

    legacy_local_bytes = b"legacy-local-path-blob"
    legacy_local_sha = hashlib.sha256(legacy_local_bytes).hexdigest()
    legacy_local_path = raw_blob_path(
        archive_root, "reports/2026/macro outlook.pdf", legacy_local_sha
    )
    assert legacy_local_path is not None
    legacy_local_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_local_path.write_bytes(legacy_local_bytes)
    legacy_local_uri = legacy_local_path.as_uri()

    db_rows = sorted(
        [
            (web_sha, web_uri, len(web_bytes)),
            (custom_sha, custom_uri, len(custom_bytes)),
            (eml_sha, eml_uri, len(eml_bytes)),
            (pdf_sha, pdf_uri, len(pdf_bytes)),
            (legacy_shard_sha, legacy_shard_uri, len(legacy_shard_bytes)),
            (legacy_local_sha, legacy_local_uri, len(legacy_local_bytes)),
        ]
    )
    total_bytes = sum(size for _, _, size in db_rows)
    conn = _fake_blob_conn(db_rows)

    report = verify_blobs(blob_dir, data_root=root, conn=conn, strict=True)  # type: ignore[arg-type]
    assert report.ok, report.mismatches
    assert report.content_addressed_checked == 4  # web + custom (.html) + email (.eml, .pdf)
    assert report.db_blobs_checked == 6
    assert report.files_checked == 6
    assert report.bytes_checked == total_bytes

    # copy_blobs_verified also verifies <sha>.<ext> files under sha256/<prefix>/.
    copied_root = tmp_path / "archive-copy"
    copied_root.mkdir()
    copy_report = copy_blobs_verified(blob_dir, copied_root / "blobs", data_root=copied_root)
    assert copy_report.ok
    assert copy_report.content_addressed_checked == 4

    # Full parity_report succeeds across all supported layouts.
    dump_dir = root / "backups" / "pg" / STAMP
    dump_dir.mkdir(parents=True, mode=PRIVATE_DIR)
    dump_file = dump_dir / DUMP_NAME
    dump_file.write_bytes(b"PGDMP fake")
    dump_file.chmod(PRIVATE_FILE)
    stats = {
        "public.documents": TableStat(rows=6, checksum="docs123"),
        "public.blobs": TableStat(rows=6, checksum="blobs456"),
    }
    manifest = {
        "kind": KIND,
        "format_version": FORMAT_VERSION,
        "stamp": STAMP,
        "dump": {
            "name": DUMP_NAME,
            "sha256": sha256_file(dump_file),
            "bytes": dump_file.stat().st_size,
        },
        "tables": {k: v.as_dict() for k, v in stats.items()},
    }
    manifest_file = dump_dir / MANIFEST
    manifest_file.write_text(json.dumps(manifest))
    manifest_file.chmod(PRIVATE_FILE)

    class FakeParityConn:
        def __enter__(self) -> FakeParityConn:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def execution_options(self, **_kw: object) -> FakeParityConn:
            return self

        def begin(self) -> FakeParityConn:
            return self

        def execute(self, stmt: object) -> object:
            sql = str(stmt)
            if "to_regclass" in sql:
                return type("R", (), {"scalar": lambda self: None})()
            return conn.execute(stmt)  # type: ignore[attr-defined]

    class FakeEngine:
        def connect(self) -> FakeParityConn:
            return FakeParityConn()

        def dispose(self) -> None:
            pass

    monkeypatch.setattr("mi.ops.migrate.make_engine", lambda dsn: FakeEngine())
    monkeypatch.setattr("mi.ops.migrate.table_stats", lambda _c: dict(stats))
    monkeypatch.setattr("mi.ops.drill.table_stats", lambda _c: dict(stats))

    parity, parity_path = parity_report(dump_dir, "postgresql+psycopg://u@/mi", data_root=root)
    assert parity.ok, parity.mismatches
    assert parity_path is not None and parity_path.is_file()
    assert parity.blobs_checked == 6
    assert parity.blob_bytes_checked == total_bytes

    # Missing custom-import blob file fails parity even if tables match.
    custom_file = root / custom_uri
    custom_file.unlink()
    missing_parity, _ = parity_report(dump_dir, "postgresql+psycopg://u@/mi", data_root=root)
    assert not missing_parity.ok
    assert any(f"blobs.{custom_sha}: missing file" in m for m in missing_parity.mismatches)


@pytest.mark.parametrize(
    "bad_uri_kind",
    [
        "rel-parent-escape",
        "rel-blobs-escape",
        "rel-sha256-escape",
        "bare-absolute",
        "file-outside-root",
        "file-outside-blobs-subdir",
        "file-dotdot-escape",
        "file-percent-encoded-dotdot",
        "file-remote-host",
        "file-query-string",
        "http-scheme",
        "s3-scheme",
        "non-blob-root-dir",
        "wrong-shard-prefix",
        "wrong-filename-sha",
        "symlink-file-outside",
        "symlink-dir-outside",
    ],
)
def test_verify_blobs_enforces_uri_containment(tmp_path: Path, bad_uri_kind: str) -> None:
    """verify_blobs refuses escaping, uncontained, or mismatched URIs even when a valid
    blob with the same sha256 exists at blobs/<prefix>/<sha>."""
    import hashlib

    root = tmp_path / "archive"
    blob_dir = root / "blobs"
    outside = tmp_path / "outside"
    outside.mkdir()

    payload = b"containment-test-payload"
    sha = hashlib.sha256(payload).hexdigest()
    # Place an intact blob at the default BlobStore location so ignoring `uri` would pass.
    default_blob = blob_dir / sha[:2] / sha
    default_blob.parent.mkdir(parents=True)
    default_blob.write_bytes(payload)

    outside_file = outside / sha
    outside_file.write_bytes(payload)
    outside_blobs = outside / "blobs" / sha[:2] / sha
    outside_blobs.parent.mkdir(parents=True)
    outside_blobs.write_bytes(payload)

    if bad_uri_kind == "rel-parent-escape":
        uri = f"../outside/{sha}"
    elif bad_uri_kind == "rel-blobs-escape":
        uri = f"blobs/../../outside/{sha}"
    elif bad_uri_kind == "rel-sha256-escape":
        uri = f"blobs/sha256/../../../outside/{sha}"
    elif bad_uri_kind == "bare-absolute":
        uri = str(outside_file)
    elif bad_uri_kind == "file-outside-root":
        uri = outside_file.as_uri()
    elif bad_uri_kind == "file-outside-blobs-subdir":
        uri = outside_blobs.as_uri()
    elif bad_uri_kind == "file-dotdot-escape":
        uri = f"file://{root}/blobs/../../outside/{sha}"
    elif bad_uri_kind == "file-percent-encoded-dotdot":
        uri = f"file://{root}/blobs/%2e%2e/%2e%2e/outside/{sha}"
    elif bad_uri_kind == "file-remote-host":
        uri = f"file://evil.example.com{default_blob}"
    elif bad_uri_kind == "file-query-string":
        uri = f"{default_blob.as_uri()}?raw=1"
    elif bad_uri_kind == "http-scheme":
        uri = f"https://example.com/blobs/{sha[:2]}/{sha}"
    elif bad_uri_kind == "s3-scheme":
        uri = f"s3://bucket/blobs/{sha[:2]}/{sha}"
    elif bad_uri_kind == "non-blob-root-dir":
        backups_file = root / "backups" / sha
        backups_file.parent.mkdir(parents=True)
        backups_file.write_bytes(payload)
        uri = backups_file.as_uri()
    elif bad_uri_kind == "wrong-shard-prefix":
        wrong_prefix = "ff" if sha[:2] != "ff" else "00"
        uri = f"blobs/{wrong_prefix}/{sha}"
    elif bad_uri_kind == "wrong-filename-sha":
        other_sha = "0" * 64 if sha != "0" * 64 else "1" * 64
        uri = f"blobs/sha256/{sha[:2]}/{other_sha}.html"
    elif bad_uri_kind == "symlink-file-outside":
        legacy_dir = root / "legacy" / "raw"
        legacy_dir.mkdir(parents=True)
        link_file = legacy_dir / sha
        link_file.symlink_to(outside_file)
        uri = link_file.as_uri()
    elif bad_uri_kind == "symlink-dir-outside":
        legacy_dir = root / "legacy"
        legacy_dir.mkdir(parents=True)
        (legacy_dir / "raw").symlink_to(outside, target_is_directory=True)
        uri = (legacy_dir / "raw" / sha).as_uri()
    else:  # pragma: no cover
        raise AssertionError(bad_uri_kind)

    conn = _fake_blob_conn([(sha, uri, len(payload))])
    report = verify_blobs(blob_dir, data_root=root, conn=conn)  # type: ignore[arg-type]
    assert not report.ok
    assert any(f"blobs.{sha}:" in m for m in report.mismatches)


def test_verify_blobs_maps_legacy_source_root_and_checks_target_bytes(tmp_path: Path) -> None:
    import hashlib

    source = tmp_path / "host2"
    target = tmp_path / "host1"
    payload = b"legacy payload"
    sha = hashlib.sha256(payload).hexdigest()
    rel = Path("legacy/raw/reports/macro outlook.pdf")
    source_file = source / rel
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(payload)
    target_file = target / rel
    target_file.parent.mkdir(parents=True)
    target_file.write_bytes(payload)
    conn = _fake_blob_conn([(sha, source_file.as_uri(), len(payload))])

    # No implicit trust of another root; explicit mapping only reads target bytes.
    assert not verify_blobs(target / "blobs", data_root=target, conn=conn).ok  # type: ignore[arg-type]
    report = verify_blobs(
        target / "blobs",
        data_root=target,
        conn=conn,
        source_data_root=source,  # type: ignore[arg-type]
    )
    assert report.ok, report.mismatches
    assert report.db_blobs_checked == 1
    assert report.bytes_checked == len(payload)

    target_file.write_bytes(b"X" * len(payload))
    corrupt = verify_blobs(
        target / "blobs",
        data_root=target,
        conn=conn,
        source_data_root=source,  # type: ignore[arg-type]
    )
    assert not corrupt.ok
    assert any("sha256 mismatch" in m for m in corrupt.mismatches)
    target_file.write_bytes(b"short")
    wrong_size = verify_blobs(
        target / "blobs",
        data_root=target,
        conn=conn,
        source_data_root=source,  # type: ignore[arg-type]
    )
    assert not wrong_size.ok
    assert any("size mismatch" in m for m in wrong_size.mismatches)
    target_file.unlink()
    missing = verify_blobs(
        target / "blobs",
        data_root=target,
        conn=conn,
        source_data_root=source,  # type: ignore[arg-type]
    )
    assert not missing.ok
    assert any("missing file" in m for m in missing.mismatches)
    assert source_file.read_bytes() == payload  # intact source must never be a fallback


@pytest.mark.parametrize("source_root", ["relative/root", "/host2/../outside"])
def test_legacy_source_mapping_refuses_invalid_roots(tmp_path: Path, source_root: str) -> None:
    with pytest.raises(MigrationError, match="absolute path without traversal"):
        verify_blobs(tmp_path / "blobs", data_root=tmp_path, source_data_root=Path(source_root))


@pytest.mark.parametrize(
    "case",
    ["sibling-root", "non-legacy", "traversal", "encoded-traversal", "symlink", "symlink-dir"],
)
def test_legacy_source_mapping_preserves_containment(tmp_path: Path, case: str) -> None:
    import hashlib

    source = tmp_path / "host2"
    target = tmp_path / "host1"
    payload = b"contained payload"
    sha = hashlib.sha256(payload).hexdigest()
    target_file = target / "legacy" / "raw" / "report.pdf"
    target_file.parent.mkdir(parents=True)
    target_file.write_bytes(payload)
    uri = (source / "legacy" / "raw" / "report.pdf").as_uri()
    if case == "sibling-root":
        uri = (tmp_path / "host2-evil" / "legacy" / "raw" / "report.pdf").as_uri()
    elif case == "non-legacy":
        uri = (source / "backups" / "report.pdf").as_uri()
    elif case == "traversal":
        uri = f"file://{source}/legacy/raw/../raw/report.pdf"
    elif case == "encoded-traversal":
        uri = f"file://{source}/legacy/raw/%2e%2e/raw/report.pdf"
    elif case == "symlink":
        outside = tmp_path / "outside.pdf"
        outside.write_bytes(payload)
        target_file.unlink()
        target_file.symlink_to(outside)
    elif case == "symlink-dir":
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "report.pdf").write_bytes(payload)
        shutil.rmtree(target_file.parent)
        target_file.parent.symlink_to(outside, target_is_directory=True)
    conn = _fake_blob_conn([(sha, uri, len(payload))])
    report = verify_blobs(
        target / "blobs",
        data_root=target,
        conn=conn,
        source_data_root=source,  # type: ignore[arg-type]
    )
    assert not report.ok
    assert any(f"blobs.{sha}:" in m for m in report.mismatches)


@pytest.mark.db
def test_legacy_blobs_survive_distinct_root_dump_restore(
    host2: Host2,
    source: tuple[str, Engine],
    new_database: Callable[[], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import json

    from sqlalchemy import text

    from mi.db.engine import make_engine
    from mi.ops.backup import dump_database
    from mi.ops.pgtools import table_stats

    _, src_engine = source
    # Build all payloads on host2; the target starts with no blobs or legacy directory.
    with src_engine.begin() as conn:
        for sha, body in conn.execute(text("SELECT blob_sha, clean_text FROM documents")):
            blob = host2.root / "blobs" / sha[:2] / sha
            blob.parent.mkdir(parents=True, exist_ok=True)
            blob.write_bytes(body.encode())
            conn.execute(
                text("UPDATE blobs SET uri = :uri WHERE sha256 = :sha"),
                {"uri": f"blobs/{sha[:2]}/{sha}", "sha": sha},
            )
        legacy_files = []
        for rel, payload in (
            (Path("reports/macro outlook.pdf"), b"%PDF-1.7 legacy report"),
            (None, b"legacy sharded payload"),
        ):
            sha = hashlib.sha256(payload).hexdigest()
            rel = rel or Path(sha[:2], sha[2:4], sha)
            blob = host2.root / "legacy" / "raw" / rel
            blob.parent.mkdir(parents=True)
            blob.write_bytes(payload)
            legacy_files.append((blob.relative_to(host2.root), payload, sha, blob.as_uri()))
            conn.execute(
                text(
                    "INSERT INTO blobs (sha256, uri, size_bytes, mime) "
                    "VALUES (:sha, :uri, :size, 'application/pdf')"
                ),
                {"sha": sha, "uri": blob.as_uri(), "size": len(payload)},
            )
    # Operational and parsed legacy data must not be copied by the blob sync.
    (host2.root / "legacy" / "parsed").mkdir()
    (host2.root / "legacy" / "parsed" / "private.txt").write_text("not a raw blob")
    dump_dir = dump_database(src_engine, host2.archive / "backups" / "pg", stamp=STAMP)
    target_dsn = new_database()
    monkeypatch.setenv("MI_PG_DSN", target_dsn)
    cli = CliRunner()
    restored = cli.invoke(ops_app, ["restore", "--dump", str(dump_dir), "--into-production"])
    assert restored.exit_code == 0, restored.output
    assert not (host2.archive / "legacy").exists()
    rc, lines = run_step(host2.archive, "sync-blobs", **remote_paths(host2.root))
    assert rc == 0, lines
    for rel, payload, _, _ in legacy_files:
        assert (host2.archive / rel).read_bytes() == payload
    assert not (host2.archive / "legacy" / "parsed").exists()

    target_engine = make_engine(target_dsn)
    try:
        with src_engine.connect() as src, target_engine.connect() as dst:
            assert table_stats(src) == table_stats(dst)
            for _, _, sha, uri in legacy_files:
                assert (
                    dst.execute(
                        text("SELECT uri FROM blobs WHERE sha256 = :sha"), {"sha": sha}
                    ).scalar_one()
                    == uri
                )
        # The old host is unavailable during parity: resolving its local files cannot pass.
        shutil.rmtree(host2.root)
        args = ["parity-report", "--dump", str(dump_dir), "--json"]
        unmapped = cli.invoke(ops_app, args)
        assert unmapped.exit_code == 1, unmapped.output
        assert all(row["ok"] for row in json.loads(unmapped.output)["table_parity"].values())
        mapped = ["--source-data-root", str(host2.root)]
        full = cli.invoke(ops_app, [*args, *mapped])
        assert full.exit_code == 0, full.output
        report = json.loads(full.output)
        assert all(row["ok"] for row in report["table_parity"].values())
        assert report["source_rows"] == report["target_rows"]
        vb = cli.invoke(ops_app, ["verify-blobs", "--check-db", *mapped])
        assert vb.exit_code == 0, vb.output
        # Table parity must still pass when target blob corruption fails SHA-256 verification.
        rel, payload, _, _ = legacy_files[0]
        (host2.archive / rel).write_bytes(b"X" * len(payload))
        corrupt = cli.invoke(ops_app, [*args, *mapped])
        assert corrupt.exit_code == 1, corrupt.output
        assert "sha256 mismatch" in corrupt.output
        assert all(row["ok"] for row in json.loads(corrupt.output)["table_parity"].values())
    finally:
        target_engine.dispose()
