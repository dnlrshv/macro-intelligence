"""Regression checks for MOEX name, level, and binding-window resolution."""

from __future__ import annotations

from datetime import date

import pytest
from sqlalchemy.orm import Session

from mi.annotation.store import _resolve_target_candidate
from mi.db.models import SeriesBinding, Target
from mi.registry.loader import load_registry
from mi.registry.matching import _name_forms, resolve_target_name


def test_russian_inflection_forms_include_transliterated_stem() -> None:
    assert "sber" in _name_forms("Сбера")
    assert "sber" in _name_forms("Сбер")


@pytest.mark.db
def test_symbol_and_issuer_aliases_respect_level_and_inflection(engine) -> None:
    load_registry(engine)
    with Session(engine) as session:
        for name in ("Сбер", "Сбера"):
            assert resolve_target_name(session, name).id == "EQ.MOEX.SBER.ISSUER"
            assert resolve_target_name(session, name, kind="issuer").id == ("EQ.MOEX.SBER.ISSUER")
            assert resolve_target_name(session, name, kind="security") is None
        assert resolve_target_name(session, "Sber", kind="issuer").id == ("EQ.MOEX.SBER.ISSUER")
        assert resolve_target_name(session, "Sber") is None
        assert resolve_target_name(session, "SBER", kind="security").id == "EQ.MOEX.SBER"
        assert resolve_target_name(session, "СBER") is None
        assert _resolve_target_candidate(session, "Sber") is None
        assert _resolve_target_candidate(session, "Сбер") == "EQ.MOEX.SBER.ISSUER"
        assert _resolve_target_candidate(session, "SBER") == "EQ.MOEX.SBER"


@pytest.mark.db
def test_latin_only_alias_matches_russian_inflection(engine) -> None:
    with Session(engine) as session, session.begin():
        session.add(
            Target(
                id="TEST.VEKTOR",
                kind="issuer",
                name="Unrelated corporate name",
                meta={"aliases": ["Vektor"], "issuer_vs_security": "issuer"},
            )
        )
        session.flush()
        assert resolve_target_name(session, "Вектора").id == "TEST.VEKTOR"


@pytest.mark.db
def test_retired_moex_names_require_an_open_binding_without_date(engine) -> None:
    load_registry(engine)
    with Session(engine) as session:
        for name in ("Полиметалл", "Polymetal", "Детский мир", "КИВИ"):
            assert resolve_target_name(session, name) is None
        assert resolve_target_name(session, "Полиметалл", as_of=date(2023, 5, 1)).id == (
            "EQ.MOEX.POLY"
        )
        assert resolve_target_name(session, "Детский мир", as_of=date(2023, 5, 1)).id == (
            "EQ.MOEX.DSKY"
        )


@pytest.mark.db
def test_exact_target_name_respects_moex_binding_window(engine) -> None:
    load_registry(engine)
    with Session(engine) as session:
        assert (
            _resolve_target_candidate(session, "Polymetal International", as_of=date(2023, 5, 1))
            == "EQ.MOEX.POLY"
        )
        assert (
            _resolve_target_candidate(session, "Polymetal International", as_of=date(2025, 6, 1))
            is None
        )
        assert _resolve_target_candidate(session, "Polymetal International") is None
        assert _resolve_target_candidate(session, "МКПАО ЯНДЕКС", as_of=date(2010, 1, 1)) is None
        assert _resolve_target_candidate(session, "МКПАО ЯНДЕКС", as_of=date(2025, 6, 1)) == (
            "EQ.MOEX.YDEX"
        )
        assert (
            _resolve_target_candidate(session, "EQ.MOEX.POLY", as_of=date(2025, 6, 1))
            == "EQ.MOEX.POLY"
        )


@pytest.mark.db
def test_superseded_target_only_resolves_by_canonical_id(engine) -> None:
    with Session(engine) as session, session.begin():
        session.add(
            Target(
                id="TEST.SUPERSEDED.MOEX",
                kind="stock",
                name="Old X5 Group",
                meta={
                    "aliases": ["Old X5 Group", "Orphan X5 Alias"],
                    "issuer_vs_security": "security",
                    "superseded_by": "EQ.MOEX.X5",
                },
            )
        )
        session.flush()
        session.add(
            SeriesBinding(
                target_id="TEST.SUPERSEDED.MOEX",
                vendor="moex",
                symbol="ORPHANX5",
                calc="close",
                valid_from=date(2020, 1, 1),
            )
        )
        session.flush()
        assert resolve_target_name(session, "Orphan X5 Alias") is None
        assert resolve_target_name(session, "ORPHANX5") is None
        assert _resolve_target_candidate(session, "Old X5 Group") is None
        assert _resolve_target_candidate(session, "ORPHANX5") is None
        assert _resolve_target_candidate(session, "TEST.SUPERSEDED.MOEX") == (
            "TEST.SUPERSEDED.MOEX"
        )


@pytest.mark.db
@pytest.mark.parametrize("on", [None, date(2025, 6, 1)])
def test_exact_display_name_cannot_override_another_targets_alias(engine, on):
    load_registry(engine)
    with Session(engine) as session:
        session.add(
            Target(
                id="TEST.HEAD.COLLISION",
                kind="issuer",
                name="Another issuer",
                meta={"aliases": ["МКПАО Хэдхантер"], "issuer_vs_security": "issuer"},
            )
        )
        session.flush()
        assert resolve_target_name(session, "МКПАО Хэдхантер", as_of=on) is None
        cache = {}
        assert _resolve_target_candidate(session, "МКПАО Хэдхантер", as_of=on, _cache=cache) is None
        assert cache[(None, "МКПАО Хэдхантер", on)] == (None, ())
        assert _resolve_target_candidate(session, "EQ.MOEX.HEAD", as_of=on) == "EQ.MOEX.HEAD"
