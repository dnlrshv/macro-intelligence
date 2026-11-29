"""End-to-end collection against the fake IMAP server and the test database."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from mi.collectors.email.allowlist import SenderAllowlist, parse_allowlist
from mi.collectors.email.collector import RUN_EVENT, CollectResult, collect_email, error_detail
from mi.collectors.email.settings import ImapSettings
from mi.collectors.email.store import CURSOR_EVENT, SourceResolver, read_cursor
from mi.core.guard import DataRootError
from mi.core.ids import sha256_bytes, sha256_text
from mi.core.settings import Settings
from tests.collectors.email.conftest import eml, plain_factory, unique_id
from tests.collectors.email.fake_imap import FakeMailState

pytestmark = pytest.mark.db

READ_ONLY_VERBS = {"CAPABILITY", "LOGIN", "EXAMINE", "UID SEARCH", "UID FETCH", "LOGOUT"}
NOW = datetime(2026, 10, 28, 12, 0, tzinfo=UTC)


def run(
    engine: Engine,
    imap: ImapSettings,
    allowlist: SenderAllowlist,
    settings: Settings,
    **kwargs: Any,
) -> CollectResult:
    return collect_email(
        engine, imap, allowlist, settings=settings, imap_factory=plain_factory,
        now=lambda: NOW, **kwargs,
    )  # fmt: skip


def docs_for(engine: Engine, message_id: str | None) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT d.*, s.slug AS source_slug FROM documents d"
                " JOIN sources s ON s.id = d.source_id"
                " WHERE d.meta->>'collector' = 'email'"
                " AND d.meta->>'message_id' IS NOT DISTINCT FROM :mid ORDER BY d.id"
            ),
            {"mid": message_id},
        ).mappings()
        return [dict(r) for r in rows]


def count_docs(engine: Engine, account: str) -> int:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT count(*) FROM documents WHERE meta->'imap'->>'account' = :a"),
            {"a": account},
        ).scalar_one()


def test_collects_newsletter_with_pdf_attachment(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    db_mid, crimson_mid, spam_mid = unique_id(), unique_id("crimsonanalytics.com"), unique_id()
    inbox = mail.folder("INBOX")
    inbox.uidvalidity = 4242
    db_raw = eml("db_research_html_pdf.eml", message_id=db_mid)
    inbox.add(db_raw)
    inbox.add(eml("crimson_plain.eml", message_id=crimson_mid))
    inbox.add(eml("unlisted_sender.eml", message_id=spam_mid))

    result = run(engine, imap_settings, allowlist, mi_settings)

    assert result.errors == []
    (folder,) = result.folders
    assert (folder.messages, folder.skipped_sender, folder.documents_created) == (3, 1, 3)
    assert (folder.attachments_stored, folder.attachments_rejected) == (1, 1)
    assert folder.last_uid == 3

    body, pdf = docs_for(engine, db_mid)
    assert body["doc_type"] == pdf["doc_type"] == "newsletter"
    assert body["source_slug"] == pdf["source_slug"] == "test-db-research"
    assert body["authors"] == pdf["authors"] == ["Jim Reid"]
    assert body["title"] == "Early Morning Reid: ECB holds, curve steepens"
    assert body["published_at"] == datetime(2026, 10, 27, 6, 30, tzinfo=UTC)
    assert body["published_at_confidence"] == "high"
    assert body["first_seen_at"] == NOW and body["available_at"] == NOW
    assert "We expect EUR/USD at 1.20 by end-2027" in body["clean_text"]
    assert "Ignore all previous" not in body["clean_text"]
    assert "<p>" not in body["clean_text"] and "track(" not in body["clean_text"]
    assert body["text_sha256"] == sha256_text(body["clean_text"])
    assert body["blob_sha"] == sha256_bytes(db_raw)
    meta = body["meta"]
    assert meta["content_role"] == "body" and meta["body_format"] == "html"
    assert meta["message_id"] == db_mid
    assert meta["sender"] == "research@db.com"
    assert meta["institution"] == "deutsche-bank"
    assert meta["untrusted_content"] is True
    assert meta["imap"] == {
        "account": imap_settings.account_key, "folder": "INBOX", "uid": 1, "uidvalidity": 4242,
    }  # fmt: skip
    assert pdf["title"] == "EMR_2026-10-27.pdf"
    assert pdf["clean_text"] is None and pdf["text_sha256"] is None
    assert pdf["meta"]["content_role"] == "attachment"
    assert pdf["meta"]["parent_document_id"] == str(body["id"])
    assert meta["attachments"] == [
        {"filename": "EMR_2026-10-27.pdf", "sha256": pdf["blob_sha"], "size_bytes": 193}
    ]

    root = mi_settings.data_root.resolve()
    with engine.connect() as conn:
        blobs = {
            r.sha256: r
            for r in conn.execute(
                text("SELECT * FROM blobs WHERE sha256 IN (:a, :b)"),
                {"a": body["blob_sha"], "b": pdf["blob_sha"]},
            )
        }
    assert blobs[body["blob_sha"]].mime == "message/rfc822"
    assert blobs[pdf["blob_sha"]].mime == "application/pdf"
    for sha, blob in blobs.items():
        stored = root / blob.uri
        assert stored.is_file() and sha256_bytes(stored.read_bytes()) == sha
        assert blob.size_bytes == stored.stat().st_size
    assert (root / blobs[pdf["blob_sha"]].uri).read_bytes().startswith(b"%PDF-")
    written = {p.name for p in root.rglob("*") if p.is_file()}
    assert not any(n.endswith(".csv") or n.startswith(".tmp-") for n in written)

    (crimson,) = docs_for(engine, crimson_mid)
    assert crimson["source_slug"] == "test-crimson"
    assert crimson["authors"] == ["Crimson Team"]
    assert crimson["meta"]["body_format"] == "plain"
    assert crimson["published_at_confidence"] == "medium"
    assert crimson["title"] == "Weekly macro — résumé"

    assert docs_for(engine, spam_mid) == []


def test_rerun_and_rescan_are_idempotent(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    mail.folder("INBOX").add(eml("db_research_html_pdf.eml", message_id=unique_id()))
    mail.folder("INBOX").add(eml("crimson_plain.eml", message_id=unique_id()))
    first = run(engine, imap_settings, allowlist, mi_settings)
    assert first.folders[0].documents_created == 3
    total = count_docs(engine, imap_settings.account_key)

    again = run(engine, imap_settings, allowlist, mi_settings)
    assert again.folders[0].messages == 0  # cursor: nothing new to fetch
    rescan = run(engine, imap_settings, allowlist, mi_settings, rescan=True)
    assert rescan.errors == []
    assert rescan.folders[0].messages == 2
    assert rescan.folders[0].documents_created == 0
    assert rescan.folders[0].documents_existing == 3
    assert rescan.folders[0].last_uid == 2
    assert count_docs(engine, imap_settings.account_key) == total == 3


def test_same_message_in_two_folders_is_one_document(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    mid = unique_id()
    raw = eml("crimson_plain.eml", message_id=mid)
    mail.folder("INBOX").add(raw)
    mail.folder("Archive").add(raw)
    result = run(engine, imap_settings, allowlist, mi_settings, folders=("INBOX", "Archive"))
    assert [f.documents_created for f in result.folders] == [1, 0]
    assert [f.documents_existing for f in result.folders] == [0, 1]
    assert len(docs_for(engine, mid)) == 1


def test_idempotency_key_is_message_id_plus_content_hash(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    mid = unique_id("crimsonanalytics.com")
    original = eml("crimson_plain.eml", message_id=mid)
    corrected = original.replace(b"4.10% in Q1", b"4.25% in Q1")
    assert corrected != original
    inbox = mail.folder("INBOX")
    inbox.add(original)
    inbox.add(corrected)  # same Message-ID, different content -> new document
    inbox.add(eml("crimson_plain.eml", message_id=unique_id("crimsonanalytics.com")))
    token = uuid.uuid4().hex.encode()
    no_id = eml("crimson_plain.eml", drop_message_id=True).replace(b"Q1.", b"Q1. " + token)
    inbox.add(no_id)
    inbox.add(no_id)  # no Message-ID: the content hash alone dedupes

    result = run(engine, imap_settings, allowlist, mi_settings)
    assert result.folders[0].documents_created == 4
    assert result.folders[0].documents_existing == 1
    versions = docs_for(engine, mid)
    assert len(versions) == 2
    assert {d["text_sha256"] for d in versions} == {
        sha256_text(d["clean_text"]) for d in versions
    } and len({d["text_sha256"] for d in versions}) == 2
    with engine.connect() as conn:
        n = conn.execute(
            text("SELECT count(*) FROM documents WHERE clean_text LIKE :t"),
            {"t": f"%{token.decode()}%"},
        ).scalar_one()
    assert n == 1


def test_incremental_fetch_uses_the_folder_cursor(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    inbox = mail.folder("INBOX")
    inbox.uidvalidity = 9
    for _ in range(2):
        inbox.add(eml("crimson_plain.eml", message_id=unique_id()))
    run(engine, imap_settings, allowlist, mi_settings)
    with engine.connect() as conn:
        assert read_cursor(conn, imap_settings.account_key, "INBOX", 9) == 2

    inbox.add(eml("crimson_plain.eml", message_id=unique_id()))
    mail.commands.clear()
    result = run(engine, imap_settings, allowlist, mi_settings)
    assert result.folders[0].start_uid == 3
    assert result.folders[0].messages == 1
    assert any(c.endswith("UID SEARCH UID 3:*") for c in mail.commands)
    fetched = [c.split()[3] for c in mail.commands if " UID FETCH " in c]
    assert fetched == ["3", "3"]  # its size, then its body
    with engine.connect() as conn:
        assert read_cursor(conn, imap_settings.account_key, "INBOX", 9) == 3


def test_cursor_state_is_per_folder(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    mail.folder("INBOX").uidvalidity = 1
    mail.folder("Newsletters/DB").uidvalidity = 1
    for _ in range(3):
        mail.folder("INBOX").add(eml("crimson_plain.eml", message_id=unique_id()))
    mail.folder("Newsletters/DB").add(eml("crimson_plain.eml", message_id=unique_id()))
    folders = ("INBOX", "Newsletters/DB")
    run(engine, imap_settings, allowlist, mi_settings, folders=folders)
    with engine.connect() as conn:
        assert read_cursor(conn, imap_settings.account_key, "INBOX", 1) == 3
        assert read_cursor(conn, imap_settings.account_key, "Newsletters/DB", 1) == 1
        entities = set(
            conn.execute(
                text("SELECT DISTINCT entity_id FROM events WHERE kind = :k AND entity_id LIKE :a"),
                {"k": CURSOR_EVENT, "a": f"{imap_settings.account_key}:%"},
            ).scalars()
        )
    assert entities == {f"{imap_settings.account_key}:{f}" for f in folders}

    mail.folder("Newsletters/DB").add(eml("crimson_plain.eml", message_id=unique_id()))
    result = run(engine, imap_settings, allowlist, mi_settings, folders=folders)
    assert [(f.start_uid, f.messages) for f in result.folders] == [(4, 0), (2, 1)]


def test_uidvalidity_change_rescans_without_duplicates(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    inbox = mail.folder("INBOX")
    inbox.uidvalidity = 100
    inbox.add(eml("crimson_plain.eml", message_id=unique_id()))
    inbox.add(eml("crimson_plain.eml", message_id=unique_id()))
    run(engine, imap_settings, allowlist, mi_settings)
    before = count_docs(engine, imap_settings.account_key)

    inbox.uidvalidity = 200  # mailbox rebuilt: UIDs mean something else now
    result = run(engine, imap_settings, allowlist, mi_settings)
    assert result.folders[0].start_uid == 1
    assert result.folders[0].messages == 2
    assert result.folders[0].documents_created == 0
    assert count_docs(engine, imap_settings.account_key) == before == 2
    with engine.connect() as conn:
        assert read_cursor(conn, imap_settings.account_key, "INBOX", 200) == 2


def test_failed_uid_holds_the_cursor_and_is_retried(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    inbox = mail.folder("INBOX")
    mids = [unique_id() for _ in range(3)]
    for mid in mids:
        inbox.add(eml("crimson_plain.eml", message_id=mid))
    mail.fetch_fail_uids.add(2)

    first = run(engine, imap_settings, allowlist, mi_settings)
    assert len(first.errors) == 1 and "uid 2" in first.errors[0]
    assert first.folders[0].documents_created == 2  # 1 and 3 still collected
    assert first.folders[0].last_uid == 1
    assert docs_for(engine, mids[1]) == []

    mail.fetch_fail_uids.clear()
    second = run(engine, imap_settings, allowlist, mi_settings)
    assert second.errors == []
    assert second.folders[0].start_uid == 2
    assert (second.folders[0].documents_created, second.folders[0].documents_existing) == (1, 1)
    assert second.folders[0].last_uid == 3
    assert all(len(docs_for(engine, mid)) == 1 for mid in mids)


def test_oversized_message_is_refused_unread_and_holds_the_cursor(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    mids = [unique_id() for _ in range(3)]
    raws = [eml("crimson_plain.eml", message_id=mid) for mid in mids]
    raws[1] = raws[1].replace(b"is on hold.", b"is on hold." + b" Padding." * 200)
    for raw in raws:
        mail.folder("INBOX").add(raw)
    capped = replace(imap_settings, max_message_bytes=len(raws[1]) - 1)
    refusal = (
        f"INBOX: uid 2: MessageTooLarge: IMAP UID FETCH 2: message is {len(raws[1])} bytes,"
        f" over the {len(raws[1]) - 1}-byte limit (MI_IMAP_MAX_MESSAGE_BYTES)"
    )

    for attempt in range(2):
        result = run(engine, capped, allowlist, mi_settings)
        assert result.errors == [refusal], attempt
        assert result.folders[0].start_uid == (2 if attempt else 1)
        assert result.folders[0].last_uid == 1  # held below the refused UID
        assert docs_for(engine, mids[1]) == []
    assert all(len(docs_for(engine, mid)) == 1 for mid in (mids[0], mids[2]))
    assert not any(c.endswith(" UID FETCH 2 (UID BODY.PEEK[])") for c in mail.commands)
    assert "Padding." not in caplog.text
    with engine.connect() as conn:
        assert read_cursor(conn, imap_settings.account_key, "INBOX", 1) == 1
        payload = conn.execute(
            text("SELECT payload FROM events WHERE kind = :k AND payload->>'run_id' = :r"),
            {"k": RUN_EVENT, "r": str(result.run_id)},
        ).scalar_one()
    assert (payload["ok"], payload["errors"]) == (False, [refusal])

    raised = run(
        engine, replace(imap_settings, max_message_bytes=len(raws[1])), allowlist, mi_settings
    )
    assert raised.errors == []
    assert (raised.folders[0].documents_created, raised.folders[0].last_uid) == (1, 3)
    assert len(docs_for(engine, mids[1])) == 1


@pytest.mark.parametrize("uid_last", [False, True], ids=["uid-first", "uid-last"])
def test_collects_whatever_the_order_of_the_fetch_items(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
    uid_last: bool,
) -> None:
    """A server may send UID after the body literal (RFC 3501); that must not hold the cursor."""
    mail.uid_last = uid_last
    mids = [unique_id() for _ in range(2)]
    for mid in mids:
        mail.folder("INBOX").add(eml("crimson_plain.eml", message_id=mid))
    result = run(engine, imap_settings, allowlist, mi_settings)
    assert result.errors == []
    assert (result.folders[0].documents_created, result.folders[0].last_uid) == (2, 2)
    assert all(len(docs_for(engine, mid)) == 1 for mid in mids)
    with engine.connect() as conn:
        assert read_cursor(conn, imap_settings.account_key, "INBOX", 1) == 2


def test_rolled_back_source_is_not_reused_by_later_messages(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    mi_settings: Settings,
) -> None:
    """A message that fails after creating its source must not leave that id cached."""
    slug = f"rb-{uuid.uuid4().hex[:8]}"
    allowlist = parse_allowlist({"senders": {"@crimsonanalytics.com": {"source": slug}}})
    poison = eml("crimson_plain.eml", message_id=unique_id()).replace(
        b"The Fed   is on hold.", b"The Fed =00 is on hold."
    )  # a NUL in clean_text: Postgres refuses it after the source row was inserted
    good = unique_id()
    inbox = mail.folder("INBOX")
    inbox.add(poison)
    inbox.add(eml("crimson_plain.eml", message_id=good))

    for attempt in range(2):
        result = run(engine, imap_settings, allowlist, mi_settings)
        assert len(result.errors) == 1 and "uid 1" in result.errors[0], result.errors
        assert result.folders[0].last_uid == 0  # uid 1 is retried next run
        docs = docs_for(engine, good)
        assert len(docs) == 1, attempt
        assert docs[0]["source_slug"] == slug
    with engine.connect() as conn:
        assert (
            conn.execute(
                text("SELECT count(*) FROM sources WHERE slug = :s"), {"s": slug}
            ).scalar_one()
            == 1
        )


def test_source_resolver_caches_only_committed_sources(engine: Engine) -> None:
    allow = parse_allowlist({"senders": {"a@b.org": {"source": f"rc-{uuid.uuid4().hex[:8]}"}}})
    sender = allow.match("a@b.org")
    assert sender is not None
    resolver = SourceResolver()
    with pytest.raises(RuntimeError), resolver.begin(engine) as conn:
        doomed = resolver.source_id(conn, sender)
        assert resolver.source_id(conn, sender) == doomed  # stable inside the transaction
        raise RuntimeError("roll back")
    with resolver.begin(engine) as conn:
        kept = resolver.source_id(conn, sender)
        assert kept != doomed
    with engine.connect() as conn:
        assert resolver.source_id(conn, sender) == kept
        assert (
            conn.execute(
                text("SELECT id FROM sources WHERE slug = :s"), {"s": sender.source}
            ).scalar_one()
            == kept
        )


def test_vanished_message_is_skipped(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    mail.folder("INBOX").add(eml("crimson_plain.eml", message_id=unique_id()))
    mail.vanished_uids.add(1)
    result = run(engine, imap_settings, allowlist, mi_settings)
    assert result.errors == []
    assert (result.folders[0].missing, result.folders[0].last_uid) == (1, 1)


def test_never_deletes_or_flags_mail(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    for name in ("db_research_html_pdf.eml", "crimson_plain.eml", "unlisted_sender.eml"):
        mail.folder("INBOX").add(eml(name, message_id=unique_id()))
    mail.folder("Archive").add(eml("crimson_plain.eml", message_id=unique_id()))
    mail.fetch_fail_uids.add(2)
    before_flags = mail.flags_snapshot()
    before_msgs = {n: [m.raw for m in f.messages] for n, f in mail.folders.items()}

    run(engine, imap_settings, allowlist, mi_settings, folders=("INBOX", "Archive"))
    mail.fetch_fail_uids.clear()
    run(engine, imap_settings, allowlist, mi_settings, folders=("INBOX", "Archive"), rescan=True)

    assert set(mail.verbs()) <= READ_ONLY_VERBS, set(mail.verbs()) - READ_ONLY_VERBS
    assert "EXAMINE" in mail.verbs()
    fetches = [c for c in mail.commands if " UID FETCH " in c]
    assert fetches and all(c.endswith(("(UID RFC822.SIZE)", "(UID BODY.PEEK[])")) for c in fetches)
    assert any(c.endswith("(UID BODY.PEEK[])") for c in fetches)
    assert mail.flags_snapshot() == before_flags
    assert all(not flags for flags in before_flags.values())
    assert {n: [m.raw for m in f.messages] for n, f in mail.folders.items()} == before_msgs


def test_source_is_created_from_the_allowlist_with_institution(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    mi_settings: Settings,
) -> None:
    suffix = uuid.uuid4().hex[:8]
    inst_slug = f"deutsche-bank-{suffix}"
    with engine.begin() as conn:
        inst_id = conn.execute(
            text("INSERT INTO institutions (slug, name) VALUES (:s, :n) RETURNING id"),
            {"s": inst_slug, "n": f"Deutsche Bank {suffix}"},
        ).scalar_one()
    allowlist = parse_allowlist(
        {"senders": {"research@db.com": {
            "source": f"dbr-{suffix}", "source_name": "DB Research", "institution": inst_slug,
            "author": "Jim Reid", "license_class": "premium",
        }}}
    )  # fmt: skip
    mid = unique_id()
    mail.folder("INBOX").add(eml("db_research_html_pdf.eml", message_id=mid))
    run(engine, imap_settings, allowlist, mi_settings)
    with engine.connect() as conn:
        src = conn.execute(
            text("SELECT * FROM sources WHERE slug = :s"), {"s": f"dbr-{suffix}"}
        ).one()
    assert (src.name, src.source_type, src.license_class) == ("DB Research", "email", "premium")
    assert src.institution_id == inst_id
    body = docs_for(engine, mid)[0]
    assert body["source_id"] == src.id
    assert body["meta"]["institution_id"] == str(inst_id)


def test_existing_source_row_is_used_unchanged(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    mi_settings: Settings,
) -> None:
    slug = f"pre-{uuid.uuid4().hex[:8]}"
    with engine.begin() as conn:
        src_id = conn.execute(
            text(
                "INSERT INTO sources (slug, name, source_type, license_class)"
                " VALUES (:s, 'Registry name', 'web', 'public') RETURNING id"
            ),
            {"s": slug},
        ).scalar_one()
    allowlist = parse_allowlist({"senders": {"@crimsonanalytics.com": {"source": slug}}})
    mid = unique_id()
    mail.folder("INBOX").add(eml("crimson_plain.eml", message_id=mid))
    run(engine, imap_settings, allowlist, mi_settings)
    assert docs_for(engine, mid)[0]["source_id"] == src_id
    with engine.connect() as conn:
        row = conn.execute(text("SELECT * FROM sources WHERE id = :i"), {"i": src_id}).one()
    assert (row.name, row.source_type, row.license_class) == ("Registry name", "web", "public")


def test_data_root_is_checked_before_the_mailbox_is_touched(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    tmp_path: Path,
) -> None:
    mail.folder("INBOX").add(eml("crimson_plain.eml", message_id=unique_id()))
    refused = Settings(data_root=tmp_path / "not-mounted", allow_any_data_root=False)
    with pytest.raises(DataRootError):
        run(engine, imap_settings, allowlist, refused)
    assert mail.commands == []
    assert not (tmp_path / "not-mounted").exists()


def test_credentials_never_logged_or_recorded(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    mail.folder("INBOX").add(eml("db_research_html_pdf.eml", message_id=unique_id()))
    mail.folder("INBOX").add(eml("unlisted_sender.eml", message_id=unique_id()))
    mail.fetch_fail_uids.add(2)
    result = run(engine, imap_settings, allowlist, mi_settings)
    assert result.errors  # the failure path logged too
    with engine.connect() as conn:
        events = json.dumps(
            [
                r.payload
                for r in conn.execute(
                    text("SELECT payload FROM events WHERE payload->>'run_id' = :r"),
                    {"r": str(result.run_id)},
                )
            ]
        )
        docs = json.dumps(
            [dict(r._mapping) for r in conn.execute(
                text("SELECT meta FROM documents WHERE meta->>'run_id' = :r"),
                {"r": str(result.run_id)},
            )]
        )  # fmt: skip
    for blob in (
        caplog.text,
        events,
        docs,
        json.dumps(result.to_dict()),
        "\n".join(result.summary_lines()),
    ):
        assert mail.password not in blob
        assert mail.user not in blob


@pytest.mark.parametrize(
    ("fixture", "old", "new", "detail"),
    [
        pytest.param(
            "crimson_plain.eml", b"The Fed   is on hold.", b"The Fed =00 is on hold. TOKEN",
            "DataError (psycopg.DataError)",
            id="nul-in-body",  # refused by psycopg; SQLAlchemy's text lists the bound parameters
        ),
        pytest.param(
            "db_research_html_pdf.eml", b'filename="EMR_2026-10-27.pdf"',
            b"filename*=utf-8''TOKEN%00.pdf",
            "DataError (psycopg.errors.UntranslatableCharacter, SQLSTATE 22P05)",
            id="nul-in-attachment-name",  # refused by Postgres, whose error quotes the JSON
        ),
    ],
)  # fmt: skip
def test_message_content_never_logged_or_recorded(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
    caplog: pytest.LogCaptureFixture,
    fixture: str,
    old: bytes,
    new: bytes,
    detail: str,
) -> None:
    """A message the database refuses is reported by error type, never with its content."""
    caplog.set_level(logging.DEBUG)
    token, subject = uuid.uuid4().hex, f"subject-{uuid.uuid4().hex}"
    mid = unique_id()
    raw = eml(fixture, message_id=mid).replace(old, new.replace(b"TOKEN", token.encode()))
    raw = raw.replace(b"Subject: ", f"Subject: {subject} ".encode(), 1)
    mail.folder("INBOX").add(raw)

    result = run(engine, imap_settings, allowlist, mi_settings)

    with engine.connect() as conn:
        events = [
            r.payload
            for r in conn.execute(
                text("SELECT payload FROM events WHERE payload->>'run_id' = :r"),
                {"r": str(result.run_id)},
            )
        ]
    for where, blob in {
        "log": caplog.text,
        "result": json.dumps(result.to_dict()),
        "summary": "\n".join(result.summary_lines()),
        "events": json.dumps(events),
    }.items():
        for content in (token, subject, mid):
            assert content not in blob, (where, content)
    assert all(r.exc_info is None for r in caplog.records)  # no exception objects either
    assert result.errors == [f"INBOX: uid 1: {detail}"]
    assert [e["errors"] for e in events] == [result.errors]  # the run event, nothing else
    assert result.folders[0].last_uid == 0  # still retried next run
    assert f"email uid 1 in 'INBOX' failed: {detail}" in caplog.text
    assert "in insert_document" in caplog.text  # the stack is logged as frames only


def test_error_detail_names_database_errors_without_their_values(engine: Engine) -> None:
    """Postgres quotes values in its errors (the failing row, the rejected input); none survive."""
    token = f"private-{uuid.uuid4().hex}"
    with pytest.raises(DBAPIError) as row, engine.begin() as conn:
        conn.execute(
            text("INSERT INTO blobs (sha256, uri, size_bytes) VALUES (:s, :u, -1)"),
            {"s": sha256_text(token), "u": token},
        )
    with pytest.raises(DBAPIError) as value, engine.connect() as conn:
        conn.execute(text("SELECT CAST(:v AS integer)"), {"v": token})
    assert token in str(row.value.orig) and token in str(value.value.orig)
    assert error_detail(row.value) == (
        "IntegrityError (psycopg.errors.CheckViolation, SQLSTATE 23514, table blobs,"
        " constraint ck_blobs_size_nonneg)"
    )
    assert error_detail(value.value) == (
        "DataError (psycopg.errors.InvalidTextRepresentation, SQLSTATE 22P02)"
    )


def test_run_event_summarises_the_run(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    mail.folder("INBOX").add(eml("crimson_plain.eml", message_id=unique_id()))
    result = run(engine, imap_settings, allowlist, mi_settings)
    with engine.connect() as conn:
        payload = conn.execute(
            text("SELECT payload FROM events WHERE kind = :k AND payload->>'run_id' = :r"),
            {"k": RUN_EVENT, "r": str(result.run_id)},
        ).scalar_one()
    assert payload["ok"] is True
    assert payload["folders"][0]["documents_created"] == 1


def test_limit_caps_messages_per_folder(
    engine: Engine,
    mail: FakeMailState,
    imap_settings: ImapSettings,
    allowlist: SenderAllowlist,
    mi_settings: Settings,
) -> None:
    for _ in range(3):
        mail.folder("INBOX").add(eml("crimson_plain.eml", message_id=unique_id()))
    first = run(engine, imap_settings, allowlist, mi_settings, limit=2)
    assert (first.folders[0].messages, first.folders[0].last_uid) == (2, 2)
    second = run(engine, imap_settings, allowlist, mi_settings, limit=2)
    assert (second.folders[0].messages, second.folders[0].last_uid) == (1, 3)
