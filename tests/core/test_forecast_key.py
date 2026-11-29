import subprocess
import sys
import uuid
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from mi.core.forecast_key import forecast_key, normalise_text

PERSON = uuid.UUID("01890000-0000-7000-8000-000000000001")
INST = uuid.UUID("01890000-0000-7000-8000-000000000002")
MADE = datetime(2026, 3, 4, 15, 30, tzinfo=UTC)

BASE = {
    "made_at": MADE,
    "forecast_type": "level",
    "person_id": PERSON,
    "institution_id": INST,
    "target_id": "US.CPI.YOY",
}


def test_golden_value_is_stable() -> None:
    """Pinned so an accidental change of the key recipe is caught (keys are stored)."""
    key = forecast_key(**BASE)
    assert key.startswith("fk2:") and len(key) == 4 + 64
    assert key == "fk2:" + _expected_digest()


def _expected_digest() -> str:
    import hashlib

    # exactly (forecaster, target, made_at, type) -- docs/03 "cheap now"
    payload = (
        '["fk2",["person","01890000-0000-7000-8000-000000000001"],'
        '["target","US.CPI.YOY"],"2026-03-04T15:30:00.000000Z","level"]'
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def test_same_inputs_same_key_across_processes() -> None:
    code = (
        "import uuid,datetime as d;from mi.core.forecast_key import forecast_key;"
        "print(forecast_key(made_at=d.datetime(2026,3,4,15,30,tzinfo=d.UTC),"
        "forecast_type='level',person_id=uuid.UUID('01890000-0000-7000-8000-000000000001'),"
        "target_id='US.CPI.YOY'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == forecast_key(**BASE)


def test_same_day_calls_at_different_times_do_not_collide() -> None:
    morning = forecast_key(**{**BASE, "made_at": datetime(2026, 3, 4, 9, 0, tzinfo=UTC)})
    afternoon = forecast_key(**{**BASE, "made_at": datetime(2026, 3, 4, 16, 0, tzinfo=UTC)})
    assert morning != afternoon
    assert forecast_key(**{**BASE, "made_at": MADE + timedelta(seconds=1)}) != forecast_key(**BASE)
    assert forecast_key(**{**BASE, "made_at": MADE + timedelta(microseconds=1)}) != forecast_key(
        **BASE
    )


def test_made_at_is_the_same_instant_in_any_timezone() -> None:
    # 2026-03-04 18:30 in UTC+3 is 2026-03-04 15:30 UTC
    tz3 = timezone(timedelta(hours=3))
    assert forecast_key(**{**BASE, "made_at": MADE.astimezone(tz3)}) == forecast_key(**BASE)


def test_naive_datetime_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        forecast_key(**{**BASE, "made_at": datetime(2026, 3, 4)})


def test_bare_date_rejected() -> None:
    # a date is not a made_at instant; truncating or padding it would merge distinct calls
    with pytest.raises(TypeError, match="datetime"):
        forecast_key(**{**BASE, "made_at": date(2026, 3, 4)})


@pytest.mark.parametrize(
    "change",
    [
        {"person_id": uuid.UUID(int=PERSON.int + 5)},
        {"target_id": "US.CPI.MOM"},
        {"forecast_type": "direction"},
        {"made_at": MADE + timedelta(days=1)},
    ],
)
def test_each_key_field_changes_key(change: dict) -> None:
    assert forecast_key(**{**BASE, **change}) != forecast_key(**BASE)


def test_person_takes_precedence_over_institution() -> None:
    assert forecast_key(**BASE) == forecast_key(**{**BASE, "institution_id": None})
    assert forecast_key(**{**BASE, "person_id": None}) != forecast_key(**BASE)
    assert forecast_key(**{**BASE, "person_id": str(PERSON)}) == forecast_key(**BASE)


def test_unresolved_text_is_normalised() -> None:
    a = forecast_key(
        made_at=MADE,
        forecast_type="direction",
        forecaster_text="Jim  Reid",
        unresolved_target_text="Swiss  Franc ",
    )
    b = forecast_key(
        made_at=MADE,
        forecast_type="direction",
        forecaster_text="jim reid",
        unresolved_target_text="SWISS FRANC",
    )
    assert a == b
    assert normalise_text("ＣＨＦ\tvs  EUR") == "chf vs eur"


def test_target_id_takes_precedence_over_unresolved_text() -> None:
    assert forecast_key(**BASE) == forecast_key(**{**BASE, "unresolved_target_text": "cpi"})


def test_key_is_exactly_forecaster_target_made_at_type() -> None:
    """Only the docs/03 identity tuple goes into the key: no horizon, no relative leg."""
    import inspect

    assert set(inspect.signature(forecast_key).parameters) == {
        "made_at", "forecast_type", "person_id", "institution_id", "forecaster_text",
        "target_id", "unresolved_target_text",
    }  # fmt: skip
    for extra in (
        {"horizon_end": date(2026, 12, 31), "horizon_explicit": True},
        {"relative_target_id": "EU.STOXX600"},
    ):
        with pytest.raises(TypeError):
            forecast_key(**BASE, **extra)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"forecast_type": "bogus"}, "unknown forecast type"),
        ({"person_id": None, "institution_id": None}, "forecaster"),
        ({"target_id": None}, "target"),
        ({"target_id": "  "}, "target"),
    ],
)
def test_invalid_inputs_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        forecast_key(**{**BASE, **kwargs})
