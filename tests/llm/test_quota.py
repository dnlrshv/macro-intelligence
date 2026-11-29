"""Tests for ``mi.llm.quota``: snapshot schema, staleness, Google buckets, reservations, build probes."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from mi.llm.quota import (
    DEFAULT_BUCKET_RESERVATIONS,
    GOOGLE_CLAUDE_GPT_GROUP,
    GOOGLE_GEMINI_GROUP,
    QUOTA_STATUS_ENV,
    QUOTA_STATUS_SCHEMA,
    BucketReservation,
    BuildLaneConfig,
    QuotaSnapshotError,
    lookup_bucket_reservation,
    parse_quota_snapshot,
    probe_build_lane,
    read_quota_snapshot,
    resolve_quota_pool,
    validate_quota_snapshot,
)

NOW = datetime(2026, 11, 11, 22, 0, 0, tzinfo=UTC)


def make_snapshot_dict(
    *,
    as_of: str = "2026-11-11T21:50:00Z",
    gemini_pct_used: float = 15.0,
    claude_gpt_pct_used: float = 0.0,
    codex_pct_used: float = 25.0,
    baba_pct_used: float = 10.0,
    resets_at: str = "2026-11-18T10:00:00Z",
) -> dict[str, Any]:
    return {
        "codex": {
            "confidence": "live",
            "as_of": as_of,
            "pct_used": codex_pct_used,
            "resets_at": resets_at,
            "expiry_dates": [],
            "plan_type": "pro",
            "credits": {"balance": 0, "hasCredits": False, "unlimited": False},
        },
        "claude": {
            "confidence": "live",
            "as_of": as_of,
            "pct_used": 40.0,
            "resets_at": resets_at,
            "expiry_dates": [],
        },
        "baba": {
            "confidence": "estimated",
            "as_of": as_of,
            "pct_used": baba_pct_used,
            "resets_at": resets_at,
            "expiry_dates": [],
            "calibration_age_days": 1.5,
        },
        "google": {
            "confidence": "live",
            "as_of": as_of,
            "pct_used": gemini_pct_used,
            "resets_at": resets_at,
            "expiry_dates": [],
            "window_days": 7,
            "buckets": [
                {
                    "group": GOOGLE_GEMINI_GROUP,
                    "window": "weekly",
                    "pct_used": gemini_pct_used,
                    "resets_at": resets_at,
                },
                {
                    "group": GOOGLE_GEMINI_GROUP,
                    "window": "5h",
                    "pct_used": 5.0,
                    "resets_at": "2026-11-12T02:00:00Z",
                },
                {
                    "group": GOOGLE_CLAUDE_GPT_GROUP,
                    "window": "weekly",
                    "pct_used": claude_gpt_pct_used,
                    "resets_at": resets_at,
                },
                {
                    "group": GOOGLE_CLAUDE_GPT_GROUP,
                    "window": "5h",
                    "pct_used": 0.0,
                    "resets_at": "2026-11-12T02:00:00Z",
                },
            ],
        },
        "openai": {
            "confidence": "unknown",
            "as_of": as_of,
            "pct_used": None,
            "resets_at": None,
            "expiry_dates": [],
        },
    }


def test_quota_status_schema_validates_trading_bot_payload() -> None:
    payload = make_snapshot_dict()
    parsed = validate_quota_snapshot(payload)

    assert set(parsed) == {"codex", "claude", "baba", "google", "openai"}
    google = parsed["google"]
    assert google.pct_used == 15.0
    assert google.resets_at == datetime(2026, 11, 18, 10, 0, 0, tzinfo=UTC)
    assert len(google.buckets) == 4
    gemini_weekly = google.find_bucket(GOOGLE_GEMINI_GROUP, "weekly")
    claude_gpt_weekly = google.find_bucket(GOOGLE_CLAUDE_GPT_GROUP, "weekly")
    assert gemini_weekly is not None and gemini_weekly.pct_used == 15.0
    assert claude_gpt_weekly is not None and claude_gpt_weekly.pct_used == 0.0
    assert QUOTA_STATUS_SCHEMA["$id"] == "mi.llm.quota_status/1"


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda d: d.clear(), "no provider entries"),
        (lambda d: d["codex"].update(pct_used=-0.1), "pct_used"),
        (lambda d: d["codex"].update(pct_used=100.1), "pct_used"),
        (lambda d: d["codex"].update(pct_used=True), "pct_used"),
        (lambda d: d["codex"].update(as_of="2026-11-11T21:50:00"), "timezone"),
        (lambda d: d["codex"].update(resets_at="not-a-date"), "ISO-8601"),
        (lambda d: d["codex"].update(confidence="made_up"), "confidence"),
        (lambda d: d["codex"].update(unexpected_field=1), "unexpected_field"),
        (
            lambda d: d["google"]["buckets"].append(
                {
                    "group": GOOGLE_CLAUDE_GPT_GROUP,
                    "window": "weekly",
                    "pct_used": 10.0,
                    "resets_at": "2026-11-18T10:00:00Z",
                }
            ),
            "duplicate bucket",
        ),
        (
            lambda d: d["google"]["buckets"][0].update(pct_used=150.0),
            "pct_used",
        ),
        (
            lambda d: d["google"]["buckets"][0].update(extra_key="bad"),
            "extra_key",
        ),
    ],
)
def test_quota_status_schema_rejects_malformed_inputs(mutator: Any, match: str) -> None:
    payload = make_snapshot_dict()
    mutator(payload)
    with pytest.raises(QuotaSnapshotError, match=match):
        validate_quota_snapshot(payload)


def test_parse_quota_snapshot_rejects_nan_and_invalid_json() -> None:
    with pytest.raises(QuotaSnapshotError, match="non-finite"):
        parse_quota_snapshot(
            '{"codex": {"confidence": "live", "as_of": "2026-11-11T21:50:00Z", '
            '"pct_used": NaN, "resets_at": "2026-11-18T10:00:00Z"}}'
        )
    with pytest.raises(QuotaSnapshotError, match="invalid JSON"):
        parse_quota_snapshot("{not valid json")


def test_read_quota_snapshot_from_configurable_env_is_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status_file = tmp_path / "quota_status.json"
    raw_bytes = (json.dumps(make_snapshot_dict(), sort_keys=True) + "\n").encode("utf-8")
    status_file.write_bytes(raw_bytes)
    os.chmod(status_file, 0o444)
    before_stat = status_file.stat()

    monkeypatch.setenv(QUOTA_STATUS_ENV, str(status_file))
    snapshot = read_quota_snapshot()

    after_stat = status_file.stat()
    assert snapshot.valid is True
    assert snapshot.source_path == status_file
    assert status_file.read_bytes() == raw_bytes
    assert before_stat.st_mtime_ns == after_stat.st_mtime_ns


def test_missing_or_stale_snapshots_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = resolve_quota_pool("agy", "claude-sonnet-5-5")

    # 1. Unset MI_QUOTA_STATUS_PATH -> fail closed
    monkeypatch.delenv(QUOTA_STATUS_ENV, raising=False)
    missing_env = read_quota_snapshot()
    assert missing_env.valid is False
    avail_unset = missing_env.evaluate_pool(pool, now=NOW)
    assert avail_unset.available is False
    assert avail_unset.available_pct == 0.0
    assert avail_unset.reason == "missing_snapshot"

    # 2. Non-existent file -> fail closed
    missing_file = read_quota_snapshot(tmp_path / "does_not_exist.json")
    assert missing_file.valid is False
    avail_missing = missing_file.evaluate_pool(pool, now=NOW)
    assert avail_missing.available is False
    assert avail_missing.reason == "missing_snapshot"

    # 3. Corrupt JSON file -> fail closed
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{corrupt", encoding="utf-8")
    corrupt_snap = read_quota_snapshot(corrupt_path)
    assert corrupt_snap.valid is False
    avail_corrupt = corrupt_snap.evaluate_pool(pool, now=NOW)
    assert avail_corrupt.available is False
    assert avail_corrupt.reason == "invalid_snapshot"

    # 4. Snapshot exactly 30 minutes old is accepted
    exact_30m = (NOW - timedelta(minutes=30)).isoformat().replace("+00:00", "Z")
    snap_30m = parse_quota_snapshot(json.dumps(make_snapshot_dict(as_of=exact_30m)))
    assert snap_30m.evaluate_pool(pool, now=NOW).available is True

    # 5. Snapshot older than 30 minutes (30m + 1s) fails closed
    stale_time = (NOW - timedelta(minutes=30, seconds=1)).isoformat().replace("+00:00", "Z")
    snap_stale = parse_quota_snapshot(json.dumps(make_snapshot_dict(as_of=stale_time)))
    avail_stale = snap_stale.evaluate_pool(pool, now=NOW)
    assert avail_stale.available is False
    assert avail_stale.available_pct == 0.0
    assert avail_stale.reason == "stale_snapshot"

    # 6. Passing max_age > 30 minutes (e.g. 120m) to evaluate_pool is clamped to 30m so a
    #    60-minute-old snapshot still fails closed.
    snap_60m = parse_quota_snapshot(
        json.dumps(
            make_snapshot_dict(
                as_of=(NOW - timedelta(minutes=60)).isoformat().replace("+00:00", "Z")
            )
        )
    )
    avail_clamped = snap_60m.evaluate_pool(pool, now=NOW, max_age=timedelta(minutes=120))
    assert avail_clamped.available is False
    assert avail_clamped.reason == "stale_snapshot"


def test_google_claude_and_gpt_bucket_is_independent_of_gemini_bucket() -> None:
    # Case A: Gemini exhausted (100% used), Claude & GPT bucket untouched (0% used)
    snap_gemini_exhausted = parse_quota_snapshot(
        json.dumps(make_snapshot_dict(gemini_pct_used=100.0, claude_gpt_pct_used=0.0))
    )
    gemini_pool = resolve_quota_pool("agy", "gemini-3.8-flash")
    claude_pool = resolve_quota_pool("agy", "claude-opus-5-5")

    gemini_avail = snap_gemini_exhausted.evaluate_pool(gemini_pool, now=NOW)
    claude_avail = snap_gemini_exhausted.evaluate_pool(claude_pool, now=NOW)

    assert gemini_avail.available is False
    assert gemini_avail.reason == "quota_exhausted"
    assert claude_avail.available is True
    assert claude_avail.available_pct == 100.0

    # Case B: Claude & GPT bucket exhausted (100% used), Gemini has plenty of quota (10% used)
    snap_claude_exhausted = parse_quota_snapshot(
        json.dumps(make_snapshot_dict(gemini_pct_used=10.0, claude_gpt_pct_used=100.0))
    )
    assert snap_claude_exhausted.evaluate_pool(claude_pool, now=NOW).available is False
    assert snap_claude_exhausted.evaluate_pool(gemini_pool, now=NOW).available is True

    # Case C: If "Claude and GPT models" bucket is absent from google.buckets, fail closed
    payload_no_3p = make_snapshot_dict(gemini_pct_used=5.0)
    payload_no_3p["google"]["buckets"] = [
        b for b in payload_no_3p["google"]["buckets"] if b["group"] != GOOGLE_CLAUDE_GPT_GROUP
    ]
    snap_no_3p = parse_quota_snapshot(json.dumps(payload_no_3p))
    missing_3p = snap_no_3p.evaluate_pool(claude_pool, now=NOW)
    assert missing_3p.available is False
    assert missing_3p.reason == "missing_bucket"


def test_bucket_reservations_subtracted_before_annotation_availability() -> None:
    snap = parse_quota_snapshot(json.dumps(make_snapshot_dict(codex_pct_used=55.0)))
    codex_pool = resolve_quota_pool("codex", "gpt-6-luna")

    # 45% unused. Reserve 20% builds + 10% briefs + 5% Q&A = 35% bucket reservation.
    reservation = BucketReservation(builds_pct=20.0, briefs_pct=10.0, qa_pct=5.0)
    avail = snap.evaluate_pool(
        codex_pool,
        now=NOW,
        reservation=reservation,
        seat_reserve_pct=4.0,
    )
    assert avail.available is True
    assert avail.unused_pct == pytest.approx(45.0)
    assert avail.builds_reserved_pct == pytest.approx(20.0)
    assert avail.briefs_reserved_pct == pytest.approx(10.0)
    assert avail.qa_reserved_pct == pytest.approx(5.0)
    assert avail.bucket_reserved_pct == pytest.approx(35.0)
    assert avail.bucket_available_pct == pytest.approx(10.0)
    assert avail.seat_reserve_pct == pytest.approx(4.0)
    assert avail.available_pct == pytest.approx(6.0)

    # When reservations >= unused_pct, annotation fails closed with quota_reserved.
    high_reservation = BucketReservation(builds_pct=30.0, briefs_pct=10.0, qa_pct=5.0)
    blocked = snap.evaluate_pool(codex_pool, now=NOW, reservation=high_reservation)
    assert blocked.available is False
    assert blocked.available_pct == 0.0
    assert blocked.reason == "quota_reserved"


def test_5h_burst_bucket_exhaustion_blocks_immediate_availability() -> None:
    payload = make_snapshot_dict(gemini_pct_used=10.0)
    # Set Gemini 5h burst window to 100% used while weekly is only 10% used
    payload["google"]["buckets"][1]["pct_used"] = 100.0
    snap = parse_quota_snapshot(json.dumps(payload))
    gemini_pool = resolve_quota_pool("agy", "gemini-3.8-flash")

    avail = snap.evaluate_pool(gemini_pool, now=NOW)
    assert avail.available is False
    assert avail.reason == "burst_window_exhausted"


def test_build_lane_lock_and_process_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)

    agy_lock = tmp_path / "agy-build.lock"
    codex_lock = tmp_path / "codex-build.lock"
    cfg = BuildLaneConfig(
        lock_paths={"agy": (str(agy_lock),), "codex": (str(codex_lock),)},
        process_patterns={
            "agy": (r"seat\.sh\s+gemini-",),
            "codex": (r"codex\s+exec\b",),
        },
    )

    # Neither lock nor matching process -> inactive
    status_idle = probe_build_lane("agy", config=cfg, ps_fn=lambda: ["100 /sbin/launchd"])
    assert status_idle.active is False
    assert status_idle.reason == "ok"

    # Active lock file on agy blocks agy, but not codex
    agy_lock.write_text("building", encoding="utf-8")
    status_agy_locked = probe_build_lane("agy", config=cfg, ps_fn=lambda: [])
    status_codex_idle = probe_build_lane("codex", config=cfg, ps_fn=lambda: [])
    assert status_agy_locked.active is True
    assert status_agy_locked.reason == "build_lane_lock"
    assert str(agy_lock) in status_agy_locked.matched_locks
    assert status_codex_idle.active is False
    agy_lock.unlink()

    # Active process on codex blocks codex, but not agy
    fake_ps = [
        "200 /bin/bash /Users/me/mi-buildup/control/seat.sh gemini-argon /tmp/out",
    ]
    assert probe_build_lane("agy", config=cfg, ps_fn=lambda: fake_ps).active is True
    assert probe_build_lane("codex", config=cfg, ps_fn=lambda: fake_ps).active is False

    # Multi-line prompt in codex exec mentioning "seat.sh gemini-argon" on line 2 does NOT
    # falsely trigger the agy process probe.
    multiline_codex = [
        "300 codex exec -m gpt-6-luna 'Promptline1\\012seat.sh gemini-argon in prompt text'",
    ]
    assert probe_build_lane("codex", config=cfg, ps_fn=lambda: multiline_codex).active is True
    assert probe_build_lane("agy", config=cfg, ps_fn=lambda: multiline_codex).active is False

    # Process probe failure fails closed
    def broken_ps() -> list[str]:
        raise OSError("ps failed")

    failed_probe = probe_build_lane("agy", config=cfg, ps_fn=broken_ps)
    assert failed_probe.active is True
    assert failed_probe.reason == "process_probe_error"


@pytest.mark.parametrize("provider", ["agy", "google"])
@pytest.mark.parametrize("newline", ["\n", r"\012"])
@pytest.mark.parametrize("model_option", ["--model gemini-4-argon", "--model=claude-sonnet-5-5"])
@pytest.mark.parametrize("executable", ["/opt/bin/agy", "/opt/bin/node /opt/bin/agy"])
def test_default_agy_probe_preserves_options_after_multiline_prompt(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    newline: str,
    model_option: str,
    executable: str,
) -> None:
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    command = f'987654 {executable} -p "Line1{newline}Line2" {model_option} --output-format json'
    status = probe_build_lane(provider, ps_fn=lambda: [command])
    assert status.active is True
    assert status.reason == "build_lane_process"


def test_process_reader_preserves_literal_multiline_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mi.llm import quota

    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    output = '987654 /opt/bin/agy -p "Line1\nLine2" --model=gemini-4-argon\n987655 /sbin/launchd\n'
    monkeypatch.setattr(
        quota.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=output),
    )
    lines = quota._default_ps_lines()
    assert len(lines) == 2
    assert "Line1\nLine2" in lines[0]
    status = probe_build_lane("agy")
    assert status.active is True
    assert status.reason == "build_lane_process"


@pytest.mark.parametrize("provider", ["baba", "qwen"])
@pytest.mark.parametrize(
    "command",
    [
        "/bin/bash /control/seat.sh qwen3.8-max /tmp/out",
        "/control/seat.sh qwen /tmp/out",
        '/opt/bin/codex exec -m qwen3.8-max -c model_provider="baba" -',
        "/opt/bin/codex exec -c 'model_provider=\"baba\"' -m qwen3.8-max -",
        "/opt/bin/qwen -p 'Line1\\012Line2' --model=qwen3.8-max",
    ],
)
def test_default_baba_qwen_probes_cover_production_models_and_backend(
    monkeypatch: pytest.MonkeyPatch, provider: str, command: str
) -> None:
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    status = probe_build_lane(provider, ps_fn=lambda: [f"987654 {command}"])
    assert status.active is True
    assert status.reason == "build_lane_process"


@pytest.mark.parametrize("source", ["config", "global_config", "env", "global_env"])
@pytest.mark.parametrize("use_defaults", [True, False, None])
def test_explicit_default_probes_supplement_custom_patterns(
    monkeypatch: pytest.MonkeyPatch, source: str, use_defaults: bool | None
) -> None:
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    patterns = {"*" if source.startswith("global") else "agy": [r"custom-builder\b"]}
    if source.endswith("env"):
        monkeypatch.setenv("MI_BUILD_LANE_PROCESS_PATTERNS", json.dumps(patterns))
        patterns = {}
    config = BuildLaneConfig(process_patterns=patterns, use_default_process_patterns=use_defaults)
    status = probe_build_lane(
        "agy", config=config, ps_fn=lambda: ["987654 agy -p prompt --model=gemini-4-argon"]
    )
    assert status.active is (use_defaults is True)
    assert (
        probe_build_lane("agy", config=config, ps_fn=lambda: ["987654 custom-builder"]).active
        is True
    )


@pytest.mark.parametrize("newline", ["\n", r"\012"])
@pytest.mark.parametrize("provider", ["agy", "google", "baba", "qwen", "claude"])
def test_default_probes_do_not_match_provider_commands_in_other_tools_prompt(
    monkeypatch: pytest.MonkeyPatch, newline: str, provider: str
) -> None:
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    command = (
        f"987654 codex exec -m gpt-6-sol 'Line1{newline}"
        "agy --model=claude-sonnet-5-5; seat.sh gemini-argon; seat.sh qwen3.8-max; "
        "qwen -p text; adapters/baba.sh; claude -p text'"
    )
    assert probe_build_lane(provider, ps_fn=lambda: [command]).active is False


def test_glob_lock_probe_fails_closed_on_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Glob lock probes must fail closed when a lock directory is unreadable (mode 000)."""
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    active_lock = lock_dir / "agy-build-1.lock"
    active_lock.write_text("active build", encoding="utf-8")

    glob_spec = str(lock_dir / "agy-*.lock")
    wildcard_dir_spec = str(tmp_path / "*" / "agy-*.lock")
    nested_missing_spec = str(tmp_path / "absent_dir" / "agy-*.lock")

    # Accessible directory with absent subdir -> inactive
    absent_cfg = BuildLaneConfig(lock_paths={"agy": (nested_missing_spec,)})
    absent_status = probe_build_lane("agy", config=absent_cfg, ps_fn=lambda: [])
    assert absent_status.active is False
    assert absent_status.reason == "ok"

    # Accessible directory with existing lock -> active (build_lane_lock)
    cfg = BuildLaneConfig(lock_paths={"agy": (glob_spec,)})
    visible_status = probe_build_lane("agy", config=cfg, ps_fn=lambda: [])
    assert visible_status.active is True
    assert visible_status.reason == "build_lane_lock"
    assert visible_status.matched_locks == (str(active_lock),)

    # Directory changed to mode 000 -> glob probe must fail closed with lock_probe_error
    lock_dir.chmod(0o000)
    try:
        perm_status = probe_build_lane("agy", config=cfg, ps_fn=lambda: [])
        assert perm_status.active is True
        assert perm_status.reason == "lock_probe_error"
        assert perm_status.matched_locks == (glob_spec,)

        wildcard_cfg = BuildLaneConfig(lock_paths={"agy": (wildcard_dir_spec,)})
        wildcard_status = probe_build_lane("agy", config=wildcard_cfg, ps_fn=lambda: [])
        assert wildcard_status.active is True
        assert wildcard_status.reason == "lock_probe_error"
        assert wildcard_status.matched_locks == (wildcard_dir_spec,)
    finally:
        lock_dir.chmod(0o700)


def test_lookup_bucket_reservation_defaults() -> None:
    gemini_pool = resolve_quota_pool("agy", "gemini-4-argon")
    claude_pool = resolve_quota_pool("agy", "claude-opus-5-5")
    assert lookup_bucket_reservation(gemini_pool) == DEFAULT_BUCKET_RESERVATIONS["gemini"]
    assert lookup_bucket_reservation(claude_pool) == BucketReservation(0.0, 0.0, 0.0)


def test_lookup_bucket_reservation_prefers_bucket_names_and_explicit_overrides() -> None:
    gemini_pool = resolve_quota_pool("agy", "gemini-4-argon")
    claude_pool = resolve_quota_pool("agy", "claude-opus-5-5")
    baba_pool = resolve_quota_pool("baba", "qwen3.8-max")

    # Overriding canonical bucket keys on a copy of DEFAULT_BUCKET_RESERVATIONS must take effect
    table = dict(DEFAULT_BUCKET_RESERVATIONS)
    table[GOOGLE_GEMINI_GROUP] = BucketReservation(builds_pct=90.0)
    table[GOOGLE_CLAUDE_GPT_GROUP] = BucketReservation(builds_pct=90.0)
    table["qwen"] = BucketReservation(builds_pct=55.0)

    assert lookup_bucket_reservation(gemini_pool, table) == BucketReservation(builds_pct=90.0)
    assert lookup_bucket_reservation(claude_pool, table) == BucketReservation(builds_pct=90.0)
    assert lookup_bucket_reservation(baba_pool, table) == BucketReservation(builds_pct=55.0)

    # When both bucket name and pool alias are explicitly provided, bucket name wins
    both = {
        "gemini": BucketReservation(builds_pct=40.0),
        GOOGLE_GEMINI_GROUP: BucketReservation(builds_pct=85.0),
    }
    assert lookup_bucket_reservation(gemini_pool, both) == BucketReservation(builds_pct=85.0)
    both_default_val = {
        "gemini": BucketReservation(builds_pct=40.0),
        GOOGLE_GEMINI_GROUP: DEFAULT_BUCKET_RESERVATIONS[GOOGLE_GEMINI_GROUP],
    }
    assert (
        lookup_bucket_reservation(gemini_pool, both_default_val)
        == DEFAULT_BUCKET_RESERVATIONS[GOOGLE_GEMINI_GROUP]
    )


def test_build_lane_enforcement_cannot_be_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Build-lane lock and process probes cannot be disabled via `allow_during_build`."""
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)

    agy_lock = tmp_path / "agy-build.lock"
    agy_lock.write_text("active build", encoding="utf-8")

    with pytest.raises(ValueError, match="allow_during_build"):
        BuildLaneConfig.from_mapping(
            {
                "lock_paths": {"agy": [str(agy_lock)]},
                "allow_during_build": True,
            }
        )

    with pytest.raises(TypeError):
        BuildLaneConfig(lock_paths={"agy": (str(agy_lock),)}, allow_during_build=True)  # type: ignore[call-arg]

    cfg = BuildLaneConfig(
        lock_paths={"agy": (str(agy_lock),)},
        process_patterns={"codex": (r"codex\s+exec\b",)},
    )
    with pytest.raises(TypeError):
        probe_build_lane("agy", config=cfg, ps_fn=lambda: [], allow_during_build=True)  # type: ignore[call-arg]

    # Even if an attribute is forced onto BuildLaneConfig via object.__setattr__, probes still run.
    object.__setattr__(cfg, "allow_during_build", True)
    lock_status = probe_build_lane("agy", config=cfg, ps_fn=lambda: [])
    assert lock_status.active is True
    assert lock_status.reason == "build_lane_lock"

    proc_status = probe_build_lane(
        "codex", config=cfg, ps_fn=lambda: ["400 codex exec -m gpt-6-luna"]
    )
    assert proc_status.active is True
    assert proc_status.reason == "build_lane_process"


@pytest.mark.parametrize(
    "probes",
    [
        {},
        {"lock_paths": {"agy": []}, "process_patterns": {"agy": []}},
        {"lock_paths": {"codex": ["/tmp/codex.lock"]}},
        {"process_patterns": {"codex": [r"codex\s+exec\b"]}},
        {"process_patterns": {"Claude and GPT models": [r"seat\.sh"]}},
    ],
)
def test_build_lane_rejects_disabled_defaults_without_applicable_probes(
    probes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    cfg = BuildLaneConfig.from_mapping({"use_default_process_patterns": False, **probes})
    status = probe_build_lane(
        "agy",
        model="gemini-4-argon",
        config=cfg,
        ps_fn=lambda: ["123 /bin/bash seat.sh gemini-4-argon"],
    )
    assert status.active is True
    assert status.reason == "missing_build_lane_detection"


@pytest.mark.parametrize("source", ["config_lock", "config_process", "env_lock", "env_process"])
def test_build_lane_disabled_defaults_allow_applicable_probes(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    lock = tmp_path / "agy.lock"
    probes: dict[str, Any] = {"use_default_process_patterns": False}
    if source == "config_lock":
        probes["lock_paths"] = {"google": [str(lock)]}
    elif source == "config_process":
        probes["process_patterns"] = {"*": [r"seat\.sh\s+gemini-"]}
    elif source == "env_lock":
        monkeypatch.setenv("MI_BUILD_LANE_LOCKS", f"gemini={lock}")
    else:
        monkeypatch.setenv("MI_BUILD_LANE_PROCESS_PATTERNS", r"agy=seat\.sh\s+gemini-")
    cfg = BuildLaneConfig.from_mapping(probes)
    idle = probe_build_lane("agy", model="gemini-4-argon", config=cfg, ps_fn=lambda: [])
    assert idle.active is False
    lock.touch()
    active = probe_build_lane(
        "agy",
        model="gemini-4-argon",
        config=cfg,
        ps_fn=lambda: ["123 /bin/bash seat.sh gemini-4-argon"],
    )
    assert active.active is True


def test_build_lane_empty_direct_config_probes_are_not_detectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    cfg = BuildLaneConfig(
        lock_paths={"agy": " "},
        process_patterns={"agy": ""},
        use_default_process_patterns=False,
    )
    status = probe_build_lane("agy", model="gemini-4-argon", config=cfg, ps_fn=lambda: [])
    assert status.active is True
    assert status.reason == "missing_build_lane_detection"


def test_data_root_override_does_not_disable_default_build_lane_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mi.llm import quota

    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.delenv("MI_BUILD_LANE_LOCKS", raising=False)
    monkeypatch.delenv("MI_BUILD_LANE_PROCESS_PATTERNS", raising=False)
    monkeypatch.setattr(
        quota, "_default_ps_lines", lambda: ["123 /bin/bash seat.sh gemini-4-argon"]
    )
    status = probe_build_lane("agy", model="gemini-4-argon")
    assert status.active is True
    assert status.reason == "build_lane_process"


@pytest.mark.parametrize("separator", [os.pathsep, ",", ";"])
@pytest.mark.parametrize("keyed", [False, True])
def test_environment_lock_lists_detect_existing_first_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separator: str, keyed: bool
) -> None:
    first, second = tmp_path / "agy.lock", tmp_path / "codex.lock"
    first.touch()
    parts = [f"agy={first}", f"codex={second}"] if keyed else [str(first), str(second)]
    monkeypatch.setenv("MI_BUILD_LANE_LOCKS", separator.join(parts))
    status = probe_build_lane("agy", ps_fn=lambda: [])
    assert status.active is True
    assert status.reason == "build_lane_lock"
    assert status.matched_locks == (str(first),)


@pytest.mark.parametrize(
    ("pattern", "command"),
    [
        (r"agy=seat\.sh\s{1,3}gemini-", "seat.sh  gemini-4-argon"),
        (r"--model=gemini-", "agy --model=gemini-4-argon"),
        (r"agy=--model=gemini-", "agy --model=gemini-4-argon"),
        (r"agy=(?:seat\.sh)\s{1,3}gemini-", "seat.sh gemini-4-argon"),
    ],
)
def test_environment_regex_preserves_quantifiers_groups_and_equals(
    monkeypatch: pytest.MonkeyPatch, pattern: str, command: str
) -> None:
    monkeypatch.setenv("MI_BUILD_LANE_PROCESS_PATTERNS", pattern)
    status = probe_build_lane("agy", ps_fn=lambda: [f"123 {command}"])
    assert status.active is True
    assert status.reason == "build_lane_process"


@pytest.mark.parametrize("keyed", [False, True])
def test_json_environment_probes_preserve_literal_delimiters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keyed: bool
) -> None:
    lock = tmp_path / "build:with,delimiters;and=equals.lock"
    lock.touch()
    locks = {"agy": [str(lock)]} if keyed else [str(lock)]
    monkeypatch.setenv("MI_BUILD_LANE_LOCKS", json.dumps(locks))
    status = probe_build_lane("agy", ps_fn=lambda: [])
    assert status.active is True
    assert status.matched_locks == (str(lock),)
    lock.unlink()
    patterns = [r"--model=gemini-", r"x:y,z;w", r"seat\.sh\s{1,3}gemini-"]
    monkeypatch.setenv(
        "MI_BUILD_LANE_PROCESS_PATTERNS", json.dumps({"agy": patterns} if keyed else patterns)
    )
    status = probe_build_lane("agy", ps_fn=lambda: ["123 seat.sh  gemini-4-argon"])
    assert status.active is True
    assert status.reason == "build_lane_process"


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("MI_BUILD_LANE_LOCKS", "/tmp/first.lock::/tmp/second.lock"),
        ("MI_BUILD_LANE_LOCKS", "agyy=/tmp/lock"),
        ("MI_BUILD_LANE_LOCKS", '{"agy": []}'),
        ("MI_BUILD_LANE_LOCKS", '["/tmp/lock", 42]'),
        ("MI_BUILD_LANE_LOCKS", '{"agy": ["/tmp/lock"]'),
        ("MI_BUILD_LANE_PROCESS_PATTERNS", "agy=seat,codex=exec"),
        ("MI_BUILD_LANE_PROCESS_PATTERNS", "agy=seat;codex=exec"),
        ("MI_BUILD_LANE_PROCESS_PATTERNS", "agy=seat:codex=exec"),
        ("MI_BUILD_LANE_PROCESS_PATTERNS", "agy=("),
        ("MI_BUILD_LANE_PROCESS_PATTERNS", "agy="),
        ("MI_BUILD_LANE_PROCESS_PATTERNS", "agyy=seat"),
        ("MI_BUILD_LANE_PROCESS_PATTERNS", '{"agy": ["("]}'),
    ],
)
def test_malformed_or_ambiguous_environment_probes_fail_closed(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    monkeypatch.setenv(variable, value)
    status = probe_build_lane("agy", ps_fn=lambda: [])
    assert status.active is True
    assert status.reason == "probe_config_error"
