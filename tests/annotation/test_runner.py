"""Q2d end-to-end runner tests use real Q2a storage and Q2c quota, fake inference only."""

from __future__ import annotations

import fcntl
import json
import uuid
from dataclasses import replace
from datetime import timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.annotation.cli import annotate_app
from mi.annotation.gate import AnnotationQuotaGate
from mi.annotation.panel import write_panel_config
from mi.annotation.runner import run_panel
from mi.db.models import Annotation, Document, Event, ExtractionRun, Source
from mi.llm import rawlog
from mi.llm.providers.agy import AgyCLI
from mi.llm.providers.base import CLIProvider
from mi.llm.types import AuthExpired, NotConfigured, ProviderUnavailable, QuotaExceeded, RawResponse
from tests.annotation.conftest import FIXED_NOW


@pytest.fixture
def inference(monkeypatch):
    calls = []
    probes = []
    hook = [None]
    payload_hook = [None]

    def probe(self):
        probes.append(self.model)
        return "OK"

    def call(self, prompt_text, json_schema):
        ids = json_schema["properties"]["results"]["items"]["properties"]["doc_id"]["enum"]
        calls.append((self.model, list(ids), prompt_text))
        if hook[0]:
            hook[0](self)
        if prompt_text.startswith("TASK: annotation_quote_reask"):
            # Q11a quote re-ask: no supporting sentence for any listed entity. The entities to
            # fix are data in each document's block (meta.quote_fixes), not in the instructions.
            listed = []
            for doc_id in ids:
                block = prompt_text.split(f"<<<BEGIN_DOCUMENT id={json.dumps(doc_id)} ", 1)[1]
                meta = json.loads(block.split("\n", 2)[1].removeprefix("meta: "))
                listed += [{**e, "doc_id": doc_id} for e in meta["quote_fixes"]]
            return RawResponse(
                json.dumps(
                    {
                        "results": [
                            {
                                "doc_id": i,
                                "result": {
                                    "quotes": [
                                        {"index": e["index"], "evidence_quote": None}
                                        for e in listed
                                        if e["doc_id"] == i
                                    ]
                                },
                            }
                            for i in ids
                        ]
                    }
                )
            )
        payload = {
            "event_type": "other",
            "is_new_information": True,
            "surprise": 0,
            "summary_en": "The company published news.",
            "entities": [],
        }
        if payload_hook[0]:
            payload = payload_hook[0](payload)
        return RawResponse(json.dumps({"results": [{"doc_id": i, "result": payload} for i in ids]}))

    monkeypatch.setattr(AgyCLI, "probe", probe)
    monkeypatch.setattr(CLIProvider, "cli_version", lambda self: "fake-cli 1.2.3")
    monkeypatch.setattr(AgyCLI, "check_configured", lambda self: None)
    monkeypatch.setattr(AgyCLI, "_call", call)
    return calls, probes, hook, payload_hook


@pytest.fixture
def runner_db(engine):
    # Each test's source isolates document selection without mutating append-only tables.
    # Existing fixtures isolate the entire migrated database; clean mutable docs via rollback
    # is not suitable because the runner intentionally commits each batch.
    with Session(engine) as session:
        source = Source(slug=f"q2d-{uuid.uuid4()}", name="Q2d", source_type="web")
        session.add(source)
        session.flush()
        source_id = source.id
        session.commit()
    return engine, source_id


def documents(runner_db, count=20):
    engine, source_id = runner_db
    with Session(engine) as session:
        docs = [
            Document(
                source_id=source_id,
                title=f"Item {i}",
                clean_text=f"Company update {i}.",
                available_at=FIXED_NOW - timedelta(minutes=i),
                content_version=1,
                backfill=False,
                meta={"gold_label": "SECRET_GOLD", "outcome": "SECRET_OUTCOME"},
            )
            for i in range(count)
        ]
        session.add_all(docs)
        session.flush()
        ids = [doc.id for doc in docs]
        session.commit()
    return ids


def configure(data_root, write_snapshot, **overrides):
    write_snapshot()
    seats = {
        name: {"mode": "auto", "weekly_cap": 500, "batch_size": 15, **overrides}
        for name in ["claude-opus-5-5", "claude-sonnet-5-5"]
    }
    # All test-created documents must be isolated from other tests in the session DB.
    write_panel_config({"seats": seats})
    return AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])


def only_our_documents(monkeypatch, source_id):
    # Exercise the real selector and identity lookup, adding only a source filter to isolate
    # tests in the shared fixture DB. Production ordering, eligibility and limits still run.
    import mi.annotation.runner as runner

    real_select = runner.select

    def isolated_select(model):
        return real_select(model).where(Document.source_id == source_id)

    monkeypatch.setattr(runner, "select", isolated_select)


@pytest.mark.db
def test_runner_all_auto_seats_batches_identity_provenance_and_sanitized_data(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    ids = documents(runner_db, 31)
    gate = configure(data_root, write_snapshot)
    reports = run_panel(engine, gate=gate)
    assert [r.completed for r in reports] == [31, 31]
    calls, probes, _, _ = inference
    assert len(calls) == 6 and len(probes) == 6
    assert all(5 <= len(batch) <= 15 for _, batch, _ in calls)
    assert [i for _, batch, _ in calls[:3] for i in batch] == list(map(str, ids))
    for _, _, prompt in calls:
        assert "<<<BEGIN_DOCUMENT" in prompt and "<<<END_DOCUMENT" in prompt
        assert "SECRET_GOLD" not in prompt and "SECRET_OUTCOME" not in prompt
    with Session(engine) as session:
        rows = list(session.scalars(select(Annotation).where(Annotation.document_id.in_(ids))))
        assert len(rows) == 62 and all(row.ok for row in rows)
        for row in rows:
            assert row.cli_version == "fake-cli 1.2.3"
            assert row.effort == "high"
            assert row.requested_model in ["claude-opus-5-5", "claude-sonnet-5-5"]
            assert row.resolved_model == row.requested_model + "-high"
            assert row.input_signature and row.template_sha and row.seat_revision
            assert session.get(ExtractionRun, row.extraction_run_id).task == "annotation"
    count = len(calls)
    run_panel(engine, gate=gate)
    assert len(calls) == count  # repeat uses Q2a's successful-cell identity
    # A new effort is a new immutable seat revision, and backfills only that seat.
    write_panel_config(
        {"seats": {"claude-sonnet-5-5": {"mode": "auto", "effort": "low", "batch_size": 15}}}
    )
    result = run_panel(engine, gate=gate, limit=15)
    assert result[0].completed == 15 and calls[-1][0] == "claude-sonnet-5-5-low"
    # All actual durable inference logs reside beneath the isolated guarded root.
    assert rawlog.log_path().is_relative_to(data_root)
    assert len(list(rawlog.read(rawlog.log_path()))) == 7


@pytest.mark.db
def test_runner_newest_then_gold_then_backfill_and_only_missing_cells(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    ids = documents(runner_db, 15)
    with Session(engine) as session:
        for ident in ids[5:]:
            session.get(Document, ident).backfill = True
        session.commit()
    gate = configure(data_root, write_snapshot)
    gold = {
        "documents": [
            {
                "id": str(ids[-1]),
                "publisher": "Test",
                "published_at": "2026-11-01",
                "text": "SECRET_GOLD_DOCUMENT_COPY",
                "gold_label": "SECRET_LABEL",
            }
        ]
    }
    (data_root / "etc/annotation_gold.yaml").write_text(json.dumps(gold))
    report = run_panel(engine, gate=gate, seat="claude-sonnet-5-5", limit=10)
    assert report[0].completed == 10
    calls = inference[0]
    assert calls[0][1] == list(map(str, [*ids[:5], ids[-1], *ids[5:9]]))
    assert "SECRET_LABEL" not in calls[0][2] and "SECRET_GOLD_DOCUMENT_COPY" not in calls[0][2]
    run_panel(engine, gate=gate, seat="claude-sonnet-5-5")
    assert calls[1][1] == list(map(str, ids[9:14]))


@pytest.mark.db
@pytest.mark.parametrize("block", ["build", "kill", "stale", "missing", "cap", "quota", "off"])
def test_runner_rechecks_q2c_before_every_batch_and_stops_seat(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
    block,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 30)
    gate = configure(data_root, write_snapshot, weekly_cap=15 if block == "cap" else 500)
    lock = data_root / "build.lock"
    monkeypatch.setenv("MI_BUILD_LANE_LOCKS", str(lock))

    def after_first(self):
        if block == "build":
            lock.touch()
        elif block == "kill":
            (data_root / "etc/ANNOTATION_KILL_SWITCH").touch()
        elif block == "stale":
            write_snapshot(as_of="2026-11-11T20:00:00Z")
        elif block == "missing":
            (data_root.parent / "quota_status.json").unlink()
        elif block == "quota":
            raise QuotaExceeded("quota exhausted")
        elif block == "off":
            write_panel_config({"seats": {"claude-sonnet-5-5": {"mode": "off"}}})

    inference[2][0] = after_first
    report = run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0]
    assert report.status == "blocked"
    assert len(inference[0]) == 1 and len(inference[1]) == 1
    if block not in {"missing", "stale"}:
        assert gate.weekly_used("claude-sonnet-5-5") == 15
    assert report.completed == (0 if block == "quota" else 15)
    if block == "quota":
        with Session(engine) as session:
            assert (
                len(
                    list(
                        session.scalars(
                            select(Annotation).where(
                                Annotation.document_id.in_(
                                    [uuid.UUID(i) for i in inference[0][0][1]]
                                ),
                                Annotation.ok.is_(False),
                            )
                        )
                    )
                )
                == 15
            )


@pytest.mark.db
def test_runner_failed_seat_does_not_skip_other_seats(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)

    def fail_opus(self):
        if "opus" in self.model:
            raise QuotaExceeded("quota")

    inference[2][0] = fail_opus
    reports = run_panel(engine, gate=gate)
    assert [r.status for r in reports] == ["blocked", "ok"]
    assert [r.completed for r in reports] == [0, 5]
    assert len(inference[0]) == 2


@pytest.mark.db
def test_runner_evidence_validation_records_failures_without_retry_loop(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    ids = documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)
    inference[3][0] = lambda payload: {
        **payload,
        "entities": [
            {
                "kind": "ticker",
                "unresolved_text": "Company",
                "signal_type": "actual",
                "direction": 1,
                "magnitude": 1,
                "sentiment": 0.5,
                "expected_horizon": "days",
                "confidence": 0.9,
                "evidence_quote": "invented quote absent from source",
            }
        ],
    }
    report = run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0]
    # Q11a (schema v2): the unsupported quote drops only its entity, after one bounded re-ask
    # of the same seat (one call for the whole group, never a loop); the annotations are kept.
    assert report.completed == 5 and report.failed == 0
    assert len(inference[0]) == 2
    assert inference[0][1][2].startswith("TASK: annotation_quote_reask")
    with Session(engine) as session:
        rows = list(session.scalars(select(Annotation).where(Annotation.document_id.in_(ids))))
        assert len(rows) == 5 and all(row.status == "ok" for row in rows)
        for row in rows:
            assert row.data["validation"]["dropped_entities"] == 1
            assert row.data["validation"]["reask"]["status"] == "ok"
            assert row.data["validation"]["reask"]["fixed"] == []
            assert row.data["raw_output"]["entities"][0]["evidence_quote"] == (
                "invented quote absent from source"
            )


@pytest.mark.db
@pytest.mark.parametrize(
    "repair, expected, truncated",
    [
        ("Company update. News followed.", "Company update. News followed.", False),
        ("Still one. Still two. Still three.", "Company update. More news.", True),
    ],
)
def test_runner_repairs_long_summary_and_preserves_entities(
    runner_db, data_root, write_snapshot, inference, monkeypatch, repair, expected, truncated
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    ids = documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)
    inference[3][0] = lambda payload: {
        **payload,
        "summary_en": "Company update. More news. Third sentence.",
        "entities": [
            {
                "kind": "ticker",
                "unresolved_text": "Company",
                "signal_type": "actual",
                "direction": 0,
                "magnitude": 1,
                "sentiment": 0.5,
                "expected_horizon": "days",
                "confidence": 0.9,
                "evidence_quote": "Company update",
            }
        ],
    }
    original = AgyCLI._call

    def call(self, prompt_text, json_schema):
        if prompt_text.startswith("TASK: annotation_summary_reask"):
            doc_ids = json_schema["properties"]["results"]["items"]["properties"]["doc_id"]["enum"]
            inference[0].append((self.model, doc_ids, prompt_text))
            return RawResponse(
                json.dumps(
                    {"results": [{"doc_id": i, "result": {"summary_en": repair}} for i in doc_ids]}
                )
            )
        return original(self, prompt_text, json_schema)

    monkeypatch.setattr(AgyCLI, "_call", call)
    (report,) = run_panel(engine, gate=gate, seat="claude-sonnet-5-5")
    assert (report.completed, report.failed) == (5, 0)
    assert len(inference[0]) == 2
    with Session(engine) as session:
        rows = list(session.scalars(select(Annotation).where(Annotation.document_id.in_(ids))))
        for row in rows:
            assert row.data["raw_output"]["summary_en"].endswith("Third sentence.")
            assert row.data["validation"]["entities_kept"] == 1
            assert row.summary_en == expected
            assert row.event_type == "other" and row.is_new_information is True
            assert (
                any(n["reason"] == "summary_truncated" for n in row.data["validation"]["notes"])
                == truncated
            )


@pytest.mark.db
def test_long_summary_repair_still_rejects_invalid_event(
    runner_db, data_root, write_snapshot, inference, monkeypatch
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    ids = documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)
    inference[3][0] = lambda payload: {
        **payload,
        "event_type": "earthquake",
        "summary_en": "One. Two. Three.",
    }
    (report,) = run_panel(engine, gate=gate, seat="claude-sonnet-5-5")
    assert (report.completed, report.failed) == (0, 5)
    with Session(engine) as session:
        rows = list(session.scalars(select(Annotation).where(Annotation.document_id.in_(ids))))
        assert all("event_type" in row.error for row in rows)


@pytest.mark.db
@pytest.mark.parametrize(
    "mode,explicit,expected",
    [
        ("auto", False, 5),
        ("ask", False, 0),
        ("manual", False, 0),
        ("off", True, 0),
        ("ask", True, 5),
        ("manual", True, 5),
    ],
)
def test_runner_modes_and_explicit_authorization(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
    mode,
    explicit,
    expected,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 5)
    gate = configure(data_root, write_snapshot, mode=mode)
    reports = run_panel(engine, gate=gate, seat="claude-sonnet-5-5" if explicit else None)
    assert sum(r.completed for r in reports) == expected * (1 if explicit else 2)


@pytest.mark.db
@pytest.mark.parametrize(
    "count,limit,expected", [(4, None, []), (16, None, [8, 8]), (20, 7, [7]), (20, 19, [10, 9])]
)
def test_runner_batches_never_pad_or_send_tails_below_five(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
    count,
    limit,
    expected,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, count)
    gate = configure(data_root, write_snapshot)
    run_panel(engine, gate=gate, seat="claude-sonnet-5-5", limit=limit)
    assert [len(batch) for _, batch, _ in inference[0]] == expected


def test_runner_bootstraps_guarded_defaults_without_overwriting_owner_config(
    data_root,
    write_snapshot,
    inference,
):
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    # Missing snapshot blocks before touching a database or provider.
    report = run_panel(None, gate=gate)
    assert len(report) == 2 and all(r.status == "blocked" for r in report)
    panel = gate.config_loader.load()
    assert {s.name for s in panel.seats.values() if s.mode == "auto"} == {
        "claude-opus-5-5",
        "claude-sonnet-5-5",
    }
    assert {s.name for s in panel.seats.values() if s.mode == "ask"} == {
        "gemini-3.8-flash",
        "gemini-4-argon",
        "gemini-4-carbon",
        "gpt-6-luna",
        "gpt-6.1-sol",
        "qwen3.8-max",
    }
    assert panel.seat("gpt-oss-120b").mode == "off"
    assert (data_root / "etc/annotation_panel.yaml").is_file()
    write_panel_config({"seats": {"claude-sonnet-5-5": {"mode": "off"}}})
    before = (data_root / "etc/annotation_panel.yaml").read_bytes()
    assert run_panel(None, gate=gate) == []
    assert (data_root / "etc/annotation_panel.yaml").read_bytes() == before
    assert inference[0] == [] and inference[1] == []


def test_runner_process_lock_blocks_overlapping_invocation(data_root, inference):
    directory = data_root / "cache/annotation"
    directory.mkdir(parents=True)
    with (directory / "runner.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = run_panel(None)
    assert report[0].reason == "runner_active" and not inference[0]


@pytest.mark.parametrize(
    "window,allowed", [("21:00-23:00", True), ("23:00-01:00", False), ("21:00-01:00", True)]
)
def test_runner_active_window_enforced_by_shared_gate(data_root, write_snapshot, window, allowed):
    gate = configure(data_root, write_snapshot, active_window=window)
    decision = gate.check_batch("claude-sonnet-5-5", batch_docs=5)
    assert decision.allowed is allowed
    if not allowed:
        assert decision.reason == "outside_active_window"


def test_runner_cli_registration_arguments_and_report(data_root, monkeypatch):
    import mi.db.engine as db
    from mi.annotation import runner
    from mi.annotation.runner import SeatRun

    seen = []

    class Engine:
        def dispose(self):
            seen.append("disposed")

    monkeypatch.setattr(db, "make_engine", lambda: Engine())
    monkeypatch.setattr(
        runner,
        "run_panel",
        lambda engine, **kw: seen.append(kw) or [SeatRun("s", "ok", completed=5)],
    )
    result = CliRunner().invoke(annotate_app, ["run", "--seat", "s", "--limit", "5"])
    assert result.exit_code == 0, result.output
    assert seen == [{"seat": "s", "limit": 5}, "disposed"]
    assert "completed=5" in result.output
    assert CliRunner().invoke(annotate_app, ["run", "--limit", "4"]).exit_code == 2


@pytest.mark.db
def test_runner_prompt_version_and_document_revision_only_backfill_missing_cells(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    import mi.annotation.runner as runner

    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    ids = documents(runner_db, 10)
    gate = configure(data_root, write_snapshot)
    run_panel(engine, gate=gate, seat="claude-sonnet-5-5")
    with Session(engine) as session:
        for ident in ids[:5]:
            session.get(Document, ident).content_version = 2
        session.commit()
    assert run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0].completed == 5
    assert inference[0][-1][1] == list(map(str, ids[:5]))
    contract = runner.CURRENT_ANNOTATION_CONTRACT
    revised = replace(contract, prompt=contract.prompt + "\nNew template revision.")
    monkeypatch.setattr(runner, "CURRENT_ANNOTATION_CONTRACT", revised)
    assert run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0].completed == 10
    assert len(inference[0]) == 3
    with Session(engine) as session:
        rows = list(session.scalars(select(Annotation).where(Annotation.document_id.in_(ids))))
        assert len(rows) == 25
        assert len({row.template_sha for row in rows}) == 2
        assert {row.content_version for row in rows} == {1, 2}
    monkeypatch.setattr(
        runner, "CURRENT_ANNOTATION_CONTRACT", replace(revised, schema_version="v9")
    )
    assert run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0].completed == 10
    with Session(engine) as session:
        rows = list(session.scalars(select(Annotation).where(Annotation.document_id.in_(ids))))
        assert len(rows) == 35
        assert sum(row.schema_version == "v9" for row in rows) == 10


@pytest.mark.db
def test_runner_rechecks_build_lane_after_auth_preflight_before_document_call(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)
    lock = data_root / "build.lock"
    monkeypatch.setenv("MI_BUILD_LANE_LOCKS", str(lock))

    def preflight(self):
        lock.touch()
        return "OK"

    monkeypatch.setattr(AgyCLI, "probe", preflight)
    report = run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0]
    assert report.status == "blocked" and report.reason == "build_lane_active"
    assert not inference[0]
    assert gate.weekly_used("claude-sonnet-5-5") == 0


@pytest.mark.db
def test_runner_priority_and_native_quota_pools_are_independent(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)
    write_snapshot(gemini_pct_used=100)
    write_panel_config(
        {
            "seats": {
                "gemini-4-argon": {"mode": "auto", "priority": 100},
                "claude-opus-5-5": {"mode": "auto", "priority": 1},
                "claude-sonnet-5-5": {"mode": "auto", "priority": 2},
            }
        }
    )
    reports = run_panel(engine, gate=gate)
    assert [r.seat for r in reports] == ["gemini-4-argon", "claude-sonnet-5-5", "claude-opus-5-5"]
    assert [r.completed for r in reports] == [0, 5, 5]
    assert [model for model, _, _ in inference[0]] == [
        "claude-sonnet-5-5-high",
        "claude-opus-5-5-high",
    ]


def test_runner_refuses_unsafe_root_and_symlinked_state_before_provider_call(
    data_root, inference, monkeypatch, tmp_path
):
    from mi.core.guard import DataRootError

    (data_root / "cache").symlink_to(tmp_path / "outside")
    with pytest.raises(DataRootError):
        run_panel(None)
    assert not inference[0] and not inference[1]
    monkeypatch.delenv("MI_ALLOW_ANY_DATA_ROOT")
    with pytest.raises(DataRootError):
        run_panel(None)
    assert not inference[0] and not inference[1]


@pytest.mark.parametrize("window", ["bad", "25:00-01:00", "01:00-24:00"])
def test_runner_active_window_malformed_fails_closed(window):
    from mi.annotation.panel import PanelConfigError, SeatConfig

    with pytest.raises(PanelConfigError):
        SeatConfig("s", "agy", "claude-opus-5-5", active_window=window)


@pytest.mark.db
def test_runner_new_seat_backfills_only_new_cells(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)
    assert [r.completed for r in run_panel(engine, gate=gate)] == [5, 5]
    write_panel_config(
        {
            "seats": {
                "claude-opus-5-5": {"mode": "auto"},
                "claude-sonnet-5-5": {"mode": "auto"},
                "new-seat": {"provider": "agy", "model": "claude-sonnet-5-5", "mode": "auto"},
            }
        }
    )
    assert [r.completed for r in run_panel(engine, gate=gate)] == [0, 0, 5]
    assert len(inference[0]) == 3


@pytest.mark.db
def test_runner_weekly_cap_persists_across_invocations_and_new_gate(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 15)
    configure(data_root, write_snapshot, weekly_cap=10)
    for _ in range(2):
        gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
        assert run_panel(engine, gate=gate, seat="claude-sonnet-5-5", limit=5)[0].completed == 5
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    report = run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0]
    assert report.status == "blocked" and report.reason == "weekly_cap_exhausted"
    assert len(inference[0]) == len(inference[1]) == 2


def test_runner_cli_blocked_report_returns_nonzero(data_root, monkeypatch):
    import mi.db.engine as db
    from mi.annotation import runner
    from mi.annotation.runner import SeatRun

    class Engine:
        def dispose(self):
            pass

    monkeypatch.setattr(db, "make_engine", lambda: Engine())
    monkeypatch.setattr(
        runner, "run_panel", lambda *a, **kw: [SeatRun("s", "blocked", "quota_exhausted")]
    )
    result = CliRunner().invoke(annotate_app, ["run"])
    assert result.exit_code == 1 and "quota_exhausted" in result.output


@pytest.mark.db
def test_runner_preserves_existing_schema_repairs_and_raw_attempt_provenance(
    runner_db,
    data_root,
    write_snapshot,
    inference,
    monkeypatch,
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    ids = documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)
    original_call = AgyCLI._call
    attempts = []

    def invalid_then_valid(self, prompt, schema):
        attempts.append(prompt)
        if len(attempts) == 1:
            return RawResponse("not JSON")
        return original_call(self, prompt, schema)

    monkeypatch.setattr(AgyCLI, "_call", invalid_then_valid)
    report = run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0]
    assert report.completed == 5 and report.failed == 0
    assert len(attempts) == 2
    assert gate.weekly_used("claude-sonnet-5-5") == 5
    logs = list(rawlog.read(rawlog.log_path()))
    assert [entry["status"] for entry in logs] == ["INVALID", "OK"]
    with Session(engine) as session:
        row = session.scalar(select(Annotation).where(Annotation.document_id == ids[0]))
        run = session.get(ExtractionRun, row.extraction_run_id)
        assert run.provenance["attempts"] == 2


@pytest.mark.db
@pytest.mark.parametrize(
    "policy",
    [
        {"mode": "manual"},
        {"mode": "auto"},
        {"weekly_cap": 700},
        {"reserve_pct": 5},
        {"ask_min_unused_pct": 30},
        {"ask_reset_within_hours": 24},
        {"batch_size": None},  # Omit the explicit value and use the panel default.
        {"priority": 10},
        {"active_window": "21:00-23:00"},
        {"bucket": "claude_and_gpt"},
    ],
    ids=lambda policy: next(iter(policy)) + "=" + str(next(iter(policy.values()))),
)
def test_runner_policy_edits_preserve_revision_and_successful_cells(
    runner_db, data_root, write_snapshot, inference, monkeypatch, policy
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    ids = documents(runner_db, 5)
    gate = configure(data_root, write_snapshot, mode="ask")
    assert run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0].completed == 5
    config = {"mode": "ask", "weekly_cap": 500, "batch_size": 15, **policy}
    write_panel_config(
        {"seats": {"claude-sonnet-5-5": {k: v for k, v in config.items() if v is not None}}}
    )
    assert run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0].status == "idle"
    assert len(inference[0]) == 1
    new_ids = documents(runner_db, 5)
    assert run_panel(engine, gate=gate, seat="claude-sonnet-5-5")[0].completed == 5
    assert set(inference[0][-1][1]) == set(map(str, new_ids))
    with Session(engine) as session:
        rows = list(
            session.scalars(select(Annotation).where(Annotation.document_id.in_(ids + new_ids)))
        )
        assert len(rows) == 10 and all(row.ok for row in rows)
        assert len({row.seat_revision for row in rows}) == 1


def append_only_counts(engine):
    with Session(engine) as session:
        return tuple(
            session.scalar(select(func.count()).select_from(model))
            for model in (Annotation, ExtractionRun, Event)
        )


def invoke_runner_cli(engine, gate, monkeypatch, seat="claude-sonnet-5-5"):
    import mi.annotation.runner as runner
    import mi.db.engine as db

    monkeypatch.setattr(db, "make_engine", lambda: engine)
    monkeypatch.setattr(runner, "AnnotationQuotaGate", lambda: gate)
    return CliRunner().invoke(annotate_app, ["run", "--seat", seat])


@pytest.mark.db
@pytest.mark.parametrize("status", ["NOT_CONFIGURED", "AUTH_EXPIRED", "QUOTA", "ERROR"])
def test_runner_preflight_failures_exit_two_without_append_only_attempts(
    runner_db, data_root, write_snapshot, inference, monkeypatch, status
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)

    def reject_preflight(self):
        # Local adapter/version checks succeed; only the provider's probe rejects it.
        inference[1].append(self.model)
        return status

    monkeypatch.setattr(AgyCLI, "probe", reject_preflight)
    before = append_only_counts(engine)
    result = invoke_runner_cli(engine, gate, monkeypatch)
    assert result.exit_code == 2, result.output
    assert append_only_counts(engine) == before
    assert not inference[0] and len(inference[1]) == 1
    assert gate.weekly_used("claude-sonnet-5-5") == 0
    assert f"{status}: preflight" in result.output and "error:" in result.output
    assert isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output


@pytest.mark.db
@pytest.mark.parametrize(
    "failure", [NotConfigured, AuthExpired, QuotaExceeded, ProviderUnavailable]
)
def test_runner_inference_failures_exit_one_and_store_attempts(
    runner_db, data_root, write_snapshot, inference, monkeypatch, failure
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    ids = documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)

    def fail_document_call(self):
        # Even preflight-looking error text during inference represents actual attempts.
        raise failure("NOT_CONFIGURED: preflight")

    inference[2][0] = fail_document_call
    result = invoke_runner_cli(engine, gate, monkeypatch)
    assert result.exit_code == 1, result.output
    assert "failed=5" in result.output
    assert len(inference[0]) == len(inference[1]) == 1
    assert gate.weekly_used("claude-sonnet-5-5") == 5
    with Session(engine) as session:
        rows = list(session.scalars(select(Annotation).where(Annotation.document_id.in_(ids))))
        assert len(rows) == 5 and all(not row.ok for row in rows)
        assert all("NOT_CONFIGURED: preflight" in row.error for row in rows)


@pytest.mark.db
@pytest.mark.parametrize(
    "failure", ["non_cli", "unsupported_model", "missing_cli", "version_error"]
)
def test_runner_setup_errors_exit_two_without_append_only_attempts(
    runner_db, data_root, write_snapshot, inference, monkeypatch, failure
):
    from mi.llm.types import ProviderError

    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)
    seat = "claude-sonnet-5-5"
    if failure == "non_cli":
        # Hold quota eligibility constant so this exercises adapter validation even on
        # the old runner, where unsupported quota pools could mask the storage pollution.
        decision = gate.require_batch(seat, trigger="manual", batch_docs=5)
        monkeypatch.setattr(gate, "require_batch", lambda *args, **kwargs: decision)
        # Q9b: API seats are accepted now (tests/annotation/test_api_seats.py); a seat whose
        # cli_mode does not match its provider is still a setup error before any attempt.
        write_panel_config(
            {"seats": {seat: {"mode": "manual", "provider": "openai_compat", "cli_mode": "cli"}}}
        )
        expected = "supports modes"
    elif failure == "unsupported_model":
        seat = "gpt-oss-120b"
        write_panel_config({"seats": {seat: {"mode": "manual"}}})
        expected = "agy model"
    elif failure == "missing_cli":
        monkeypatch.setenv("MI_LLM_AGY_BIN", str(data_root / "absent-agy"))
        # Use the real executable check; it must fail without launching a subprocess.
        monkeypatch.setattr(CLIProvider, "cli_version", CLIProvider.check_configured)
        expected = "not found"
    else:

        def fail_version(self):
            raise ProviderError("cannot determine CLI version")

        monkeypatch.setattr(CLIProvider, "cli_version", fail_version)
        expected = "cannot determine CLI version"
    before = append_only_counts(engine)
    result = invoke_runner_cli(engine, gate, monkeypatch, seat)
    assert append_only_counts(engine) == before
    assert not inference[0] and not inference[1]
    assert result.exit_code == 2, result.output
    assert expected in result.output and "error:" in result.output
    assert isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output


@pytest.mark.db
@pytest.mark.parametrize("check_number", [1, 2, 3], ids=["selection", "preflight", "completion"])
def test_runner_hot_reload_config_errors_exit_two_without_append_only_attempts(
    runner_db, data_root, write_snapshot, inference, monkeypatch, check_number
):
    engine, source_id = runner_db
    only_our_documents(monkeypatch, source_id)
    documents(runner_db, 5)
    gate = configure(data_root, write_snapshot)
    require_batch = gate.require_batch
    checks = 0

    def reload_invalid_config(*args, **kwargs):
        nonlocal checks
        checks += 1
        if checks == check_number:
            (data_root / "etc/annotation_panel.yaml").write_text("seats: [")
        return require_batch(*args, **kwargs)

    monkeypatch.setattr(gate, "require_batch", reload_invalid_config)
    before = append_only_counts(engine)
    result = invoke_runner_cli(engine, gate, monkeypatch)
    assert append_only_counts(engine) == before
    assert not inference[0]
    assert result.exit_code == 2, result.output
    assert "invalid YAML in annotation_panel.yaml" in result.output
    assert isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output


@pytest.mark.parametrize("failure", ["cache_symlink", "gold_symlink", "gold_yaml"])
def test_runner_cli_file_safety_and_gold_yaml_errors_exit_two(
    data_root, write_snapshot, inference, monkeypatch, tmp_path, failure
):
    gate = configure(data_root, write_snapshot)
    if failure == "cache_symlink":
        outside = tmp_path / "outside"
        outside.mkdir()
        (data_root / "cache").symlink_to(outside, target_is_directory=True)
    elif failure == "gold_symlink":
        outside = tmp_path / "gold.yaml"
        outside.write_text("documents: []")
        (data_root / "etc/annotation_gold.yaml").symlink_to(outside)
    else:
        (data_root / "etc/annotation_gold.yaml").write_text("documents: [")
    disposed = []

    class Engine:
        def dispose(self):
            disposed.append(True)

    result = invoke_runner_cli(Engine(), gate, monkeypatch)
    assert result.exit_code == 2, result.output
    assert "error:" in result.output and "Traceback" not in result.output
    assert isinstance(result.exception, SystemExit)
    assert disposed == [True]
    assert not inference[0] and not inference[1]
