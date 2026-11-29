"""Host-clock window boundaries and bounded execution; no network or database."""

import time
from datetime import UTC, datetime, timedelta

import pytest

from mi.ops.window import NightWindow, WindowClosed, WindowExpired, heavy_work, override_window


def instant(value):
    return datetime.fromisoformat(value).astimezone(UTC)


def test_default_window_is_zurich_dst_aware_and_end_exclusive():
    window = NightWindow()
    for day, offset in [("2026-01-15", "+01:00"), ("2026-07-15", "+02:00")]:
        start = instant(f"{day}T00:30:00{offset}")
        end = instant(f"{day}T07:00:00{offset}")
        assert not window.contains(start - timedelta(microseconds=1))
        assert window.contains(start)
        assert window.contains(end - timedelta(microseconds=1))
        assert not window.contains(end)
        assert window.end_at(start) == end
        assert window.next_start(end) == start + timedelta(days=1)


def test_dst_transition_and_overnight_window():
    window = NightWindow(start="22:00", end="07:00")
    for day, hours in [("2026-03-28", 8), ("2026-10-24", 10)]:
        start = instant(f"{day}T22:00:00" + ("+01:00" if "03-" in day else "+02:00"))
        assert window.end_at(start) - start == timedelta(hours=hours)
    gap = NightWindow(start="02:30", end="04:00")
    assert gap.next_start(instant("2026-03-29T00:00:00Z")) == instant("2026-03-29T01:00:00Z")
    fold = NightWindow(start="01:00", end="02:30")
    assert fold.contains(instant("2026-10-25T02:15:00+01:00"))
    assert fold.end_at(instant("2026-10-25T01:15:00+02:00")) == instant("2026-10-25T02:30:00+01:00")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start": "7:00"},
        {"end": "24:00"},
        {"start": "07:00", "end": "07:00"},
        {"timezone": "Not/AZone"},
        {"grace_seconds": -1},
        {"grace_seconds": float("inf")},
    ],
)
def test_invalid_window_fails_closed(kwargs):
    with pytest.raises(ValueError):
        NightWindow(**kwargs)


def test_heavy_gate_blocks_before_side_effect_and_override_is_scoped():
    noon = instant("2026-11-15T12:00:00Z")
    with pytest.raises(WindowClosed), heavy_work(now=lambda: noon):
        pytest.fail("heavy work started during day")
    with override_window(), heavy_work(now=lambda: noon):
        pass
    with pytest.raises(WindowClosed), heavy_work(now=lambda: noon):
        pytest.fail("override leaked")


def test_deadline_interrupts_uncooperative_work_and_restores_alarm():
    import signal

    moment = instant("2026-11-15T06:59:59+01:00")
    window = NightWindow(grace_seconds=0.2)
    # The 200ms lifecycle budget includes watchdog startup; the body has no progress callbacks.
    moment += timedelta(seconds=0.999)
    previous = signal.getsignal(signal.SIGALRM)
    started = time.monotonic()
    with pytest.raises(WindowExpired), heavy_work(window=window, now=lambda: moment):
        time.sleep(1)
    assert time.monotonic() - started < 0.5
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
