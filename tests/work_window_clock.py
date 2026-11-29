"""Deterministic host clock for tests that do not specifically exercise window policy.

Scheduling tests override this fixture's clock explicitly. No test depends on the local
wall clock happening to fall inside the production work window.
"""

from datetime import UTC, datetime

import pytest


@pytest.fixture(autouse=True)
def host_work_clock(monkeypatch):
    from mi.ops import window

    monkeypatch.setattr(window, "utc_now", lambda: datetime(2026, 11, 15, 2, tzinfo=UTC))
