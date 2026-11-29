"""Q10a: collect.web jobs lease by owner priority, then least-recently-visited - not by slug."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from mi.collectors.scheduler import JOB_KIND, schedule_day
from mi.db import queue
from mi.db.models import Institution, MyPick, Source

from .conftest import add_source

pytestmark = pytest.mark.db

DAY = date(2026, 11, 19)


@pytest.fixture(autouse=True)
def _clean_picks(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM my_picks"))
        conn.execute(text("DELETE FROM institutions WHERE slug = 'inst'"))


def tune(engine: Engine, slug: str, *, tier: int = 3, my_pick: bool = False, attempt=None) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE sources SET tier = :tier, my_pick = :pick WHERE slug = :slug"),
            {"tier": tier, "pick": my_pick, "slug": slug},
        )
        if attempt is not None:
            conn.execute(
                text(
                    "INSERT INTO source_coverage (source_id, last_attempt_at, last_status) "
                    "SELECT id, :at, 'ok' FROM sources WHERE slug = :slug"
                ),
                {"at": attempt, "slug": slug},
            )


def drain(engine: Engine, kind: str = JOB_KIND, owner: str | None = None) -> list[str]:
    out = []
    while (held := queue.lease(engine, "w", kinds=[kind], pick_owner=owner)) is not None:
        out.append(held.payload.get("slug") or held.payload.get("n"))
        queue.complete(engine, held, {})
    return out


def test_lease_order_is_priority_then_least_recently_visited_never_alphabetical(
    engine: Engine,
) -> None:
    for slug in (
        "a_tier5_recent",
        "b_tier3_never",
        "c_tier1",
        "d_pick",
        "e_tier3_old",
        "f_tier3_new",
    ):
        add_source(engine, slug, "https://x.example/")
    tune(engine, "a_tier5_recent", tier=5, attempt=datetime(2026, 11, 19, 1, tzinfo=UTC))
    tune(engine, "b_tier3_never")
    tune(engine, "c_tier1", tier=1, attempt=datetime(2026, 11, 19, 1, tzinfo=UTC))
    tune(engine, "d_pick", tier=5, my_pick=True, attempt=datetime(2026, 11, 19, 1, tzinfo=UTC))
    tune(engine, "e_tier3_old", attempt=datetime(2026, 10, 31, tzinfo=UTC))
    tune(engine, "f_tier3_new", attempt=datetime(2026, 11, 18, tzinfo=UTC))
    schedule_day(engine, DAY)  # enqueued in slug order, identical run_after resolution
    assert drain(engine) == [
        "d_pick",  # my_pick beats tier
        "c_tier1",  # tier-1
        "b_tier3_never",  # never visited first within a tier
        "e_tier3_old",  # then least recently visited
        "f_tier3_new",
        "a_tier5_recent",  # lowest tier last
    ]


def test_my_picks_table_counts_as_a_pick(engine: Engine) -> None:
    add_source(engine, "a_plain", "https://x.example/")
    picked = add_source(engine, "z_picked", "https://x.example/")
    with Session(engine) as s, s.begin():
        s.add(MyPick(owner_id="owner", source_id=picked.id))
    schedule_day(engine, DAY)
    assert drain(engine, owner="owner") == ["z_picked", "a_plain"]


def test_my_picks_institution_counts_as_a_pick(engine: Engine) -> None:
    add_source(engine, "a_plain", "https://x.example/")
    picked = add_source(engine, "z_inst", "https://x.example/")
    with Session(engine) as s, s.begin():
        inst = Institution(slug="inst", name="Inst", kind="bank")
        s.add(inst)
        s.flush()
        s.get(Source, picked.id).institution_id = inst.id
        s.add(MyPick(owner_id="owner", institution_id=inst.id))
    schedule_day(engine, DAY)
    assert drain(engine, owner="owner") == ["z_inst", "a_plain"]


def test_another_owners_picks_do_not_outrank_the_configured_owners_order(engine: Engine) -> None:
    add_source(engine, "a_tier1", "https://x.example/")
    foreign = add_source(engine, "b_foreign_pick", "https://x.example/")
    mine = add_source(engine, "c_my_pick", "https://x.example/")
    tune(engine, "a_tier1", tier=1)
    with Session(engine) as s, s.begin():
        s.add(MyPick(owner_id="someone_else", source_id=foreign.id))
        s.add(MyPick(owner_id="owner", source_id=mine.id))
    schedule_day(engine, DAY)
    assert drain(engine, owner="owner") == ["c_my_pick", "a_tier1", "b_foreign_pick"]
    # without a configured owner no my_picks row ranks anything: only the flag and the tier do
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET state = 'queued', finished_at = NULL"))
    assert drain(engine, owner=None) == ["a_tier1", "b_foreign_pick", "c_my_pick"]


def test_equal_tier_never_visited_sources_run_oldest_first_not_in_slug_order(
    engine: Engine,
) -> None:
    add_source(engine, "z_older", "https://x.example/")
    add_source(engine, "a_newer", "https://x.example/")  # created later, sorts first by slug
    schedule_day(engine, DAY)  # enqueues in slug order: a_newer gets the lower job id
    assert drain(engine) == ["z_older", "a_newer"]


def test_bulk_imported_sources_with_one_created_at_are_not_leased_alphabetically(
    engine: Engine,
) -> None:
    slugs = [f"s{i:02d}" for i in range(12)]
    for slug in slugs:
        add_source(engine, slug, "https://x.example/")
    with engine.begin() as conn:  # one import transaction: identical created_at everywhere
        conn.execute(text("UPDATE sources SET created_at = '2026-10-31T00:00:00Z'"))
    schedule_day(engine, DAY)
    first = drain(engine)
    assert sorted(first) == slugs and first != slugs and first != slugs[::-1]
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET state = 'queued', finished_at = NULL"))
    assert drain(engine) == first  # stable between runs


def test_other_job_kinds_keep_priority_run_after_id_order(engine: Engine) -> None:
    queue.enqueue(
        engine, "collect.rss", {"n": "late"}, run_after=datetime(2026, 11, 1, 2, tzinfo=UTC)
    )
    queue.enqueue(
        engine, "collect.rss", {"n": "early"}, run_after=datetime(2026, 11, 1, 1, tzinfo=UTC)
    )
    queue.enqueue(engine, "collect.rss", {"n": "urgent"}, priority=5)
    assert drain(engine, "collect.rss") == ["urgent", "early", "late"]


def test_web_job_for_a_missing_source_still_leases(engine: Engine) -> None:
    queue.enqueue(engine, JOB_KIND, {"source_id": "not-a-uuid", "slug": "ghost"})
    assert drain(engine) == ["ghost"]


# -- mixed workers: web order inside the web turns, everyone else keeps theirs ---------------


def label(held: queue.Lease) -> str:
    return held.payload.get("slug") or held.payload.get("n")


def test_a_due_rss_job_keeps_its_turn_ahead_of_a_later_web_job(engine: Engine) -> None:
    add_source(engine, "a_rss", "https://x.example/rss", source_type="rss")
    add_source(engine, "z_web", "https://x.example/")  # never visited, tier 3
    schedule_day(engine, DAY, enabled_kinds=["rss", "web"])
    with engine.begin() as conn:  # the RSS job is an hour older than the web one
        conn.execute(
            text(
                "UPDATE jobs SET run_after = run_after - interval '1 hour' "
                "WHERE kind = 'collect.rss'"
            )
        )
    held = queue.lease(engine, "w", kinds=[JOB_KIND, "collect.rss"])
    assert held is not None and held.kind == "collect.rss"


def test_in_a_mixed_queue_web_jobs_reorder_only_among_themselves(engine: Engine) -> None:
    low = add_source(engine, "a_tier5", "https://x.example/")
    high = add_source(engine, "z_tier1", "https://x.example/")
    pick = add_source(engine, "y_pick", "https://x.example/")
    tune(engine, "a_tier5", tier=5, attempt=datetime(2026, 11, 18, tzinfo=UTC))
    tune(engine, "z_tier1", tier=1)
    tune(engine, "y_pick", tier=1, my_pick=True)
    at = datetime(2026, 11, 19, 1, tzinfo=UTC)
    due = [  # by due time; RSS jobs between web jobs
        ("collect.rss", {"n": "rss_first"}),
        (JOB_KIND, {"source_id": str(low.id), "slug": "a_tier5"}),
        (JOB_KIND, {"source_id": str(high.id), "slug": "z_tier1"}),
        ("collect.rss", {"n": "rss_second"}),
        (JOB_KIND, {"source_id": str(pick.id), "slug": "y_pick"}),
    ]
    for minute, (kind, payload) in enumerate(due):
        queue.enqueue(engine, kind, payload, run_after=at + timedelta(minutes=minute))
    kinds = [JOB_KIND, "collect.rss"]
    # Each RSS job is preceded by exactly the web jobs due before it - even the owner's pick,
    # due after rss_second, cannot jump it - while the web jobs between two RSS jobs run in
    # source order (tier 1 before tier 5, although the tier-5 job is older).
    expected = ["rss_first", "z_tier1", "a_tier5", "rss_second", "y_pick"]
    leased = []
    while (held := queue.lease(engine, "w", kinds=kinds)) is not None:
        leased.append(label(held))
        queue.complete(engine, held, {})
    assert leased == expected
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET state = 'queued', finished_at = NULL"))
    batch = queue.lease_batch(engine, "w", limit=5, kinds=kinds)  # one batch, same order
    assert [label(held) for held in batch] == expected
    for held in batch:
        queue.complete(engine, held, {})
    # a web-only worker sees no other kinds: its whole queue follows the source order
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET state = 'queued', finished_at = NULL"))
    assert drain(engine) == ["y_pick", "z_tier1", "a_tier5"]
