"""Sender allowlist YAML: sender -> source, institution, author."""

from __future__ import annotations

from pathlib import Path

import pytest

import mi.collectors.email.allowlist as allowlist_module
from mi.collectors.email.allowlist import AllowlistError, load_allowlist, parse_allowlist
from mi.db.models import LicenseClass
from tests.collectors.email.conftest import SENDERS


def test_exact_address_maps_to_source_institution_author() -> None:
    rules = parse_allowlist(SENDERS)
    rule = rules.match("Deutsche Bank Research <Research@DB.com>")
    assert rule is not None
    assert rule.source == "test-db-research"
    assert rule.institution == "deutsche-bank"
    assert rule.authors == ("Jim Reid",)
    assert rule.license_class is LicenseClass.PREMIUM
    assert rule.source_name == "Deutsche Bank Research"


def test_domain_entry_matches_any_address_at_that_domain_only() -> None:
    rules = parse_allowlist(SENDERS)
    rule = rules.match("bob@CrimsonAnalytics.com")
    assert rule is not None and rule.source == "test-crimson"
    assert rule.authors == ("Crimson Team",)
    assert rules.match("bob@mail.crimsonanalytics.com") is None  # no subdomains
    assert rules.match("other@db.com") is None  # exact entry only covers that address
    assert rules.match("research@db.com.evil.example") is None
    assert rules.match("") is None
    assert rules.match("not an address") is None


def test_exact_address_wins_over_domain() -> None:
    rules = parse_allowlist(
        {"senders": {"*@db.com": {"source": "db-any"}, "jim@db.com": {"source": "db-jim"}}}
    )
    assert rules.match("jim@db.com").source == "db-jim"  # type: ignore[union-attr]
    assert rules.match("x@db.com").source == "db-any"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "data",
    [
        None,
        {"senders": []},
        {"senders": {}},
        {"senders": {"research@db.com": "db"}},
        {"senders": {"research@db.com": {}}},
        {"senders": {"research@db.com": {"source": "Not A Slug"}}},
        {"senders": {"research@db.com": {"source": "db", "typo": 1}}},
        {"senders": {"research@db.com": {"source": "db", "license_class": "free"}}},
        {"senders": {"research@db.com": {"source": "db", "author": "a", "authors": ["b"]}}},
        {"senders": {"research@db.com": {"source": "db", "authors": "a"}}},
        {"senders": {"no-at-sign": {"source": "db"}}},
        {"senders": {"a@db.com": {"source": "db"}, "A@DB.COM": {"source": "db"}}},
    ],
)
def test_invalid_allowlists_are_rejected(data: object) -> None:
    with pytest.raises(AllowlistError):
        parse_allowlist(data)


def test_load_allowlist_yaml(tmp_path: Path) -> None:
    path = tmp_path / "senders.yaml"
    path.write_text("senders:\n  research@db.com:\n    source: db-research\n    author: Jim Reid\n")
    rule = load_allowlist(path).match("research@db.com")
    assert rule is not None and rule.authors == ("Jim Reid",)
    path.write_text("senders: [unclosed\n")
    with pytest.raises(AllowlistError, match="not valid YAML"):
        load_allowlist(path)
    with pytest.raises(AllowlistError, match="cannot read"):
        load_allowlist(tmp_path / "missing.yaml")


def test_shipped_example_allowlist_parses() -> None:
    example = Path(allowlist_module.__file__).parent / "senders.example.yaml"
    rules = load_allowlist(example)
    assert rules.match("research@db.com") is not None
