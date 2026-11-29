"""The default scheduled IMAP runner: guarded configuration, outcomes and queue recovery."""

from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.collectors.email import collector as email_collector
from mi.collectors.email.imap import ImapConnectionLost, MessageTooLarge, ReadOnlyMailbox
from mi.collectors.email.settings import KEYS, SECRETS_FILE_VAR
from mi.collectors.scheduler import _run_imap_source, schedule_day, work
from mi.core.settings import Settings
from mi.db import queue
from mi.db.models import Document, Job, SourceCoverage
from tests.collectors.conftest import add_source

pytestmark = pytest.mark.db
NOW = datetime(2026, 11, 14, 12, tzinfo=UTC)
DAY = date(2026, 11, 14)
PASSWORD = "test-imap-password-private"
USER = "private-inbox@example.test"
MESSAGE = b"From: research@example.test\r\nMessage-ID: <scheduler@example.test>\r\nSubject: Research\r\n\r\nNewsletter body"


@pytest.fixture(autouse=True)
def isolate_imap(monkeypatch: pytest.MonkeyPatch):
    for name in (*KEYS, SECRETS_FILE_VAR):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def imap_files(settings: Settings, monkeypatch: pytest.MonkeyPatch):
    root = settings.data_root
    secret = root / "secrets/imap.env"
    secret.parent.mkdir(parents=True)
    secret.write_text(
        f"MI_IMAP_HOST=imap.example.test\nMI_IMAP_USER={USER}\nMI_IMAP_PASSWORD={PASSWORD}\n"
    )
    secret.chmod(0o600)
    allowlist = root / "config/imap_allowlist.yaml"
    allowlist.parent.mkdir()
    allowlist.write_text("senders:\n  research@example.test:\n    source: inbox\n")
    # Existing explicit configuration exercises the other findings independently of defaults.
    monkeypatch.setenv(SECRETS_FILE_VAR, str(secret))
    monkeypatch.setenv("MI_IMAP_ALLOWLIST", str(allowlist))
    return secret, allowlist


@pytest.fixture
def mailbox(monkeypatch: pytest.MonkeyPatch):
    box = Mock()
    box.examine.return_value = 1
    box.uids_from.return_value = [1]
    box.fetch.return_value = MESSAGE
    opened = Mock(return_value=box)
    monkeypatch.setattr(ReadOnlyMailbox, "open", opened)
    return box, opened


def run(engine, settings, **config):
    ref = add_source(
        engine, "inbox", None, source_type="email", config={"access_mode": "imap", **config}
    )
    return ref, _run_imap_source(engine, ref, settings=settings, now=lambda: NOW)


def test_imap_defaults_collect_without_interactive_environment(
    engine, settings, imap_files, mailbox, monkeypatch
):
    monkeypatch.delenv(SECRETS_FILE_VAR)
    monkeypatch.delenv("MI_IMAP_ALLOWLIST")
    ref, result = run(engine, settings)
    assert result.status == "ok", result.error
    assert result.stats.documents_new == 1
    imap = mailbox[1].call_args.args[0]
    assert (imap.user, imap.password) == (USER, PASSWORD)
    with Session(engine) as session:
        assert session.scalar(select(Document).where(Document.source_id == ref.id)) is not None
        assert session.get(SourceCoverage, ref.id).last_status == "ok"


def test_imap_relative_paths_and_environment_overrides(
    engine, settings, imap_files, mailbox, monkeypatch
):
    monkeypatch.setenv(SECRETS_FILE_VAR, "secrets/imap.env")
    monkeypatch.setenv("MI_IMAP_USER", "override@example.test")
    monkeypatch.setenv("MI_IMAP_ALLOWLIST", "config/not-selected.yaml")
    _, result = run(
        engine, settings, allowlist_path="config/imap_allowlist.yaml", mailbox="Research"
    )
    assert result.status == "ok", result.error
    assert mailbox[1].call_args.args[0].user == "override@example.test"
    assert mailbox[1].call_args.args[0].password == PASSWORD
    mailbox[0].examine.assert_called_once_with("Research")


@pytest.mark.parametrize(
    "problem", ["missing_secret", "missing_allowlist", "permissions", "bad_yaml"]
)
def test_imap_invalid_configuration_blocks_without_opening_mailbox(
    engine, settings, imap_files, mailbox, problem
):
    secret, allowlist = imap_files
    if problem == "missing_secret":
        secret.unlink()
    elif problem == "missing_allowlist":
        allowlist.unlink()
    elif problem == "permissions":
        secret.chmod(0o644)
    else:
        allowlist.write_text(f"senders:\n  {PASSWORD}: {{source: inbox}}\n")
    add_source(engine, "inbox", None, source_type="email", config={"access_mode": "imap"})
    schedule_day(engine, DAY, enabled_kinds=["imap"])
    [result] = work(engine, settings=settings, enabled_kinds=["imap"]).results
    assert result.status == "error" and result.error.startswith("config:")
    assert PASSWORD not in result.error
    mailbox[1].assert_not_called()
    with Session(engine) as session:
        assert session.scalar(select(Job)).state.value == "blocked"


@pytest.mark.parametrize("existing", [False, True], ids=["created", "existing"])
@pytest.mark.parametrize("failure", ["oversize", "connection", "database", "folder"])
def test_imap_partial_errors_survive_in_result_and_coverage(
    engine, settings, imap_files, mailbox, monkeypatch, existing, failure
):
    box, _ = mailbox
    ref = add_source(engine, "inbox", None, source_type="email", config={"access_mode": "imap"})
    if existing:
        _run_imap_source(engine, ref, settings=settings, now=lambda: NOW)
        # Retry existing UID as happens when an earlier UID kept the cursor behind it.
    box.uids_from.return_value = [1, 2]
    if failure == "database":
        store = email_collector._store_message

        def fail_uid(ctx, conn, out, uid, raw):
            if uid == 2:
                raise RuntimeError(f"database bound message {PASSWORD} {USER}")
            return store(ctx, conn, out, uid, raw)

        monkeypatch.setattr(email_collector, "_store_message", fail_uid)
    elif failure == "folder":
        monkeypatch.setenv("MI_IMAP_FOLDERS", "INBOX,Broken")
        box.uids_from.return_value = [1]
        box.examine.side_effect = [1, ImapConnectionLost("folder unavailable")]
    else:
        err = (
            MessageTooLarge("uid too large")
            if failure == "oversize"
            else ImapConnectionLost("disconnected")
        )
        box.fetch.side_effect = [MESSAGE, err]
    schedule_day(engine, DAY, enabled_kinds=["imap"])
    [result] = work(engine, settings=settings, enabled_kinds=["imap"], now=lambda: NOW).results
    assert result.status == "partial"
    assert result.stats.documents_seen == 1
    assert result.stats.documents_unchanged == int(existing)
    assert result.stats.documents_new == int(not existing)
    assert result.error and result.stats.errors
    assert PASSWORD not in result.error and USER not in result.error
    with Session(engine) as session:
        cov = session.get(SourceCoverage, ref.id)
        assert cov.last_status == "partial" and cov.last_error == result.error
        assert cov.last_documents_seen == 1
        job = session.scalar(select(Job))
        assert job.state.value == "done" and job.result["status"] == "partial"
        assert job.result["error"] == result.error


def test_imap_all_errors_are_failed_and_retried(engine, settings, imap_files, mailbox):
    mailbox[0].fetch.side_effect = MessageTooLarge("uid too large")
    ref = add_source(engine, "inbox", None, source_type="email", config={"access_mode": "imap"})
    schedule_day(engine, DAY, enabled_kinds=["imap"])
    [result] = work(engine, settings=settings, enabled_kinds=["imap"]).results
    assert result.status == "error" and result.error
    with Session(engine) as session:
        job = session.scalar(select(Job))
        assert job.state.value == "queued" and job.lease_token is None
        cov = session.get(SourceCoverage, ref.id)
        assert cov.last_status == "error" and cov.consecutive_failures == 1


@pytest.mark.parametrize(
    "unsafe", ["outside", "traversal", "leaf_symlink", "parent_symlink", "fifo"]
)
@pytest.mark.parametrize("location", ["source", "environment", "secrets"])
def test_imap_allowlist_override_refuses_unsafe_paths(
    engine, settings, imap_files, mailbox, tmp_path, monkeypatch, unsafe, location
):
    target = imap_files[0] if location == "secrets" else imap_files[1]
    outside = tmp_path / "outside-config"
    outside.write_text(target.read_text())
    outside.chmod(0o600)
    if unsafe == "outside":
        path = outside
    elif unsafe == "traversal":
        path = settings.data_root / ".." / outside.name
    elif unsafe == "leaf_symlink":
        path = target.parent / "link"
        path.symlink_to(target)
    elif unsafe == "parent_symlink":
        directory = settings.data_root / "linked"
        directory.symlink_to(target.parent, target_is_directory=True)
        path = directory / target.name
    else:
        import os

        path = target.parent / "pipe"
        os.mkfifo(path)
    # A FIFO would block the unfixed reader; baseline evidence uses the other cases.
    config = {}
    if location == "source":
        config["allowlist_path"] = str(path)
    else:
        monkeypatch.setenv(
            SECRETS_FILE_VAR if location == "secrets" else "MI_IMAP_ALLOWLIST", str(path)
        )
    _, result = run(engine, settings, **config)
    assert result.status == "error" and result.error.startswith("config:")
    mailbox[1].assert_not_called()


def test_imap_checks_data_root_before_reading_configuration(
    engine, settings, imap_files, mailbox, monkeypatch
):
    from mi.core import guard

    def refuse(*args, **kwargs):
        raise guard.DataRootError("unmounted data volume")

    reader = Mock(side_effect=AssertionError("must not read before guard"))
    monkeypatch.setattr(guard, "check_data_root", refuse)
    monkeypatch.setattr(Path, "read_text", reader)
    _, result = run(engine, settings)
    assert result.status == "error" and result.error.startswith("config:")
    reader.assert_not_called()
    mailbox[1].assert_not_called()


@pytest.mark.parametrize("component", ["leaf", "parent"])
@pytest.mark.parametrize("location", ["allowlist", "secrets"])
def test_imap_refuses_symlink_swap_after_path_validation(
    engine, settings, imap_files, mailbox, monkeypatch, component, location
):
    from mi.collectors import safepaths

    target = imap_files[0] if location == "secrets" else imap_files[1]
    real_open = safepaths.open_dir_nofollow
    swapped = False

    def swap_then_open(path, **kwargs):
        nonlocal swapped
        if path == target.parent and not swapped:
            swapped = True
            if component == "leaf":
                moved = target.with_suffix(".moved")
                target.rename(moved)
                target.symlink_to(moved)
            else:
                moved = path.with_name(path.name + "-moved")
                path.rename(moved)
                path.symlink_to(moved, target_is_directory=True)
        return real_open(path, **kwargs)

    monkeypatch.setattr(safepaths, "open_dir_nofollow", swap_then_open)
    _, result = run(engine, settings)
    assert swapped
    assert result.status == "error" and result.error.startswith("config:")
    mailbox[1].assert_not_called()


@pytest.mark.parametrize("failure", ["decode", "read", "event", "coverage"])
def test_imap_worker_finalizes_errors_and_continues_without_secret_leaks(
    engine, settings, imap_files, mailbox, monkeypatch, caplog, failure
):
    from mi.collectors.email import settings as email_settings

    if failure == "decode":
        imap_files[0].write_bytes(b"MI_IMAP_PASSWORD=\xff" + PASSWORD.encode())
    elif failure == "read":

        def fail_read(*args, **kwargs):
            raise OSError(f"cannot read {PASSWORD} {USER}")

        monkeypatch.setattr(email_settings, "read_secrets_file", fail_read)
    elif failure == "event":
        real_event = email_collector.record_event
        calls = 0

        def fail_first_event(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError(f"DB bound parameters {PASSWORD} {USER}")
            return real_event(*args, **kwargs)

        monkeypatch.setattr(email_collector, "record_event", fail_first_event)
    else:
        from mi.collectors import scheduler

        real_visit = scheduler.record_visit
        calls = 0

        def fail_first_visit(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError(f"DB bound parameters {PASSWORD} {USER}")
            return real_visit(*args, **kwargs)

        monkeypatch.setattr(scheduler, "record_visit", fail_first_visit)
    for slug in ("inbox", "second"):
        add_source(engine, slug, None, source_type="email", config={"access_mode": "imap"})
    schedule_day(engine, DAY, enabled_kinds=["imap"])
    out = work(engine, settings=settings, enabled_kinds=["imap"])
    assert len(out.results) == 2
    assert out.results[0].status == "error"
    with Session(engine) as session:
        jobs = list(session.scalars(select(Job).order_by(Job.id)))
        assert all(j.state.value != "leased" and j.lease_token is None for j in jobs)
        if failure in {"event", "coverage"}:
            assert [j.state.value for j in jobs] == ["queued", "done"]
            assert out.results[1].status == "ok"
            assert jobs[0].attempts == 1 and jobs[0].last_error == out.results[0].error
            assert jobs[0].lease_until is None and jobs[0].leased_by is None
        else:
            assert {j.state.value for j in jobs} == {"blocked"}
        persisted = str([(j.last_error, j.result) for j in jobs])
    for text in (str(out), persisted, caplog.text):
        assert PASSWORD not in text and USER not in text


@pytest.mark.parametrize("stage", ["collection", "coverage"])
def test_imap_lost_lease_still_propagates(
    engine, settings, imap_files, mailbox, monkeypatch, stage
):
    from mi.collectors import scheduler

    def lost(*args, **kwargs):
        raise queue.LeaseLost("lost")

    if stage == "collection":
        monkeypatch.setattr(email_collector, "collect_email", lost)
    else:
        monkeypatch.setattr(scheduler, "record_visit", lost)
    with pytest.raises(queue.LeaseLost):
        run(engine, settings)
