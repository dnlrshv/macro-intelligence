"""Q11a x Q9d final check: a paid batch request is never sent with seat settings other than those
of the configuration its send decision read (database, fake HTTP only, no paid calls).

A run reads its seat's settings once, then polls the seat's jobs (light work that can take a
while) before it sends anything. Delta review 1 found that an edit landing during polling still
let a request built with the old settings go out: the send decision read the current seat for
its mode and caps only. The inference identity (cell identity, budget account, provider options)
of what is sent must match the configuration the decision read; mode, kill switch and caps are
read as they are now."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mi.annotation.panel import write_panel_config
from mi.llm import batch_api
from tests.annotation.test_api_seats import api_seat
from tests.annotation.test_batch_api import (
    FakeOpenAI,
    crash_before_send,
    job_row,
    ledger,
    open_reservations,
    run_seat,
    runner_seat,
)
from tests.annotation.test_q11a_q9d_contract_db import jobs_of
from tests.annotation.test_q11a_q9d_selection_db import submitted_ids

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def edit_seat_during_polling(monkeypatch: pytest.MonkeyPatch, name: str, **seat: Any) -> None:
    """The owner edits the ``runner_seat`` seat ``name`` while a run polls its jobs, after the run
    read its settings (each poll writes the edited configuration, so later runs read it too)."""
    real_poll = batch_api.poll_batches

    def poll_then_edit(*args: Any, **kwargs: Any) -> Any:
        reports = real_poll(*args, **kwargs)
        write_panel_config(
            {"seats": {name: api_seat("openai", model="gpt-6.1-terra", delivery="batch", **seat)}}
        )
        return reports

    monkeypatch.setattr(batch_api, "poll_batches", poll_then_edit)


def sent_effort(fake: FakeOpenAI) -> set[str]:
    return {line["body"]["reasoning"]["effort"] for line in fake.lines}


def test_a_prepared_job_is_released_when_the_seat_changed_during_polling(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A never-sent job prepared with effort high, the seat edited to effort low while the run
    polls: recovery compared the job with the settings the run read before polling (still high)
    and the send decision read the edited seat for its caps only, so the old request went out.
    It is released instead, and the documents are selected again under the new settings."""
    _account, name, ids = runner_seat(engine, data_root, monkeypatch, 5)
    job_id = crash_before_send(engine, name, FakeOpenAI(), monkeypatch)
    edit_seat_during_polling(monkeypatch, name, effort="low")
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:released:seat_settings_changed",), report
    assert fake.calls == []
    assert job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []
    # Nor does this run submit the documents again with the settings it read before polling.
    assert (report.status, report.reason) == ("blocked", "seat_config_changed")

    report = run_seat(engine, name, fake)  # the next run reads the edited seat
    assert report.status == "submitted", report
    (new,) = [j for j in jobs_of(engine, name) if j != job_id]
    assert submitted_ids(engine, new) == set(ids)
    assert sent_effort(fake) == {"low"}


def test_new_documents_are_not_submitted_with_settings_edited_during_polling(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same run's new submission used the settings read before polling: the documents went
    out with effort high after the owner set low. The run stops instead, as when the seat changes
    between two of its sync batches, and the next run submits with the new settings."""
    _account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    edit_seat_during_polling(monkeypatch, name, effort="low")
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert (report.status, report.reason) == ("blocked", "seat_config_changed"), report
    assert fake.calls == [] and jobs_of(engine, name) == []

    report = run_seat(engine, name, fake)
    assert report.status == "submitted", report
    assert sent_effort(fake) == {"low"}


def test_a_cap_edited_during_polling_applies_as_it_is_now_and_is_no_identity_change(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the inference identity must match the configuration the decision read; mode, kill
    switch and caps are read as they are now. A weekly USD cap lowered below the job's
    reservation during polling keeps the prepared job from going (its re-reservation under the
    current cap is refused: ``released``, not a changed identity). On the reviewed head the same
    run then submitted the documents again, reserved under the old $10 cap the run read before
    polling; nothing goes out under the old cap now."""
    _account, name, _ids = runner_seat(engine, data_root, monkeypatch, 5)
    job_id = crash_before_send(engine, name, FakeOpenAI(), monkeypatch)
    edit_seat_during_polling(monkeypatch, name, weekly_usd_cap=0.000001)
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:released",), report
    assert open_reservations(ledger(engine, job_id)) == []
    assert (report.status, report.reason) == ("blocked", "seat_config_changed")
    assert fake.calls == [] and jobs_of(engine, name) == [job_id]
