from datetime import UTC, datetime
from pathlib import Path

import pytest

from mi.llm import rawlog
from mi.llm.types import SandboxError


def test_log_path_is_daily_under_data_root_llm_calls(data_root: Path) -> None:
    when = datetime(2026, 10, 28, 23, 30, tzinfo=UTC)
    assert rawlog.log_path(when) == data_root / "llm_calls/2026/10/28/calls.jsonl.zst"


def test_append_only_multi_frame_log(data_root: Path) -> None:
    when = datetime(2026, 11, 2, tzinfo=UTC)
    path = rawlog.append({"request_id": "r1", "request": {"prompt": "p1"}}, when)
    first = path.read_bytes()
    rawlog.append({"request_id": "r2", "response": {"stdout": "ü"}}, when)
    second = path.read_bytes()
    assert second.startswith(first), "existing bytes are never rewritten"
    assert second[:4] == b"\x28\xb5\x2f\xfd"  # zstd magic
    records = list(rawlog.read(path))
    assert [r["request_id"] for r in records] == ["r1", "r2"]
    assert records[1]["response"]["stdout"] == "ü"
    assert records[0]["logged_at"].startswith("2026-11-02")
    assert {r["schema"] for r in records} == {"mi.llm.call/1"}


@pytest.mark.parametrize("link", ["llm_calls", "llm_calls/<today>/calls.jsonl.zst"])
def test_log_symlinked_out_of_data_root_is_refused(
    data_root: Path, tmp_path: Path, link: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    if link == "llm_calls":
        (data_root / "llm_calls").symlink_to(outside)
    else:
        (outside / "victim").write_bytes(b"not a log")
        rawlog.log_path().parent.mkdir(parents=True)
        rawlog.log_path().symlink_to(outside / "victim")
    with pytest.raises(SandboxError):
        rawlog.append({"request_id": "r1"})
    with pytest.raises(SandboxError):
        rawlog.check_writable()
    assert [(p.name, p.read_bytes()) for p in outside.iterdir()] == (
        [] if link == "llm_calls" else [("victim", b"not a log")]
    )
