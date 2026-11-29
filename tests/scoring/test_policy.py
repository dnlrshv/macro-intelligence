import ast
import pathlib

import pytest

import mi.scoring
from mi.scoring.policy import DEFAULT_POLICY_VERSION, ScoringPolicy


def test_default_policy_is_versioned():
    p = ScoringPolicy()
    assert p.policy_version == DEFAULT_POLICY_VERSION
    assert p.as_dict()["policy_version"] == DEFAULT_POLICY_VERSION
    assert p.vol_window == 60
    assert p.early_multiples == (2, 3)
    assert p.soft_horizons_months == (3, 6, 12)
    assert 0 < p.horizonless_weight < 1


def test_default_parameters_are_pinned_to_the_policy_version():
    """Changing a default (or how a score or rank is computed) needs a new policy_version:
    update the version together with this table (rank intervals are pinned in
    test_leaderboard.py)."""
    assert DEFAULT_POLICY_VERSION == "p3-scoring/1.2.2"
    assert ScoringPolicy().as_dict() == {
        "policy_version": "p3-scoring/1.2.2",
        "vol_window": 60,
        "early_multiples": (2, 3),
        "soft_horizons_months": (3, 6, 12),
        "horizonless_weight": 0.25,
        "rating_weight": 0.5,
        "hold_band_z": 0.5,
        "min_n": 5,
        "n_bootstrap": 1000,
        "rank_interval": (0.05, 0.95),
        "min_bootstrap_clusters": 5,
        "institution_rho": 1.0,
        "tier_priority": ("primary_author_doc", "third_party_quote"),
        "reliability_bins": 10,
        "seed": 0,
    }


@pytest.mark.parametrize(
    "kw",
    [
        {"policy_version": ""},
        {"vol_window": 1},
        {"early_multiples": (1, 3)},
        {"soft_horizons_months": ()},
        {"horizonless_weight": 1.5},
        {"rating_weight": -0.1},
        {"min_n": 0},
        {"n_bootstrap": 0},
        {"rank_interval": (0.9, 0.1)},
        {"min_bootstrap_clusters": 1},
        {"institution_rho": 2.0},
        {"reliability_bins": 0},
        {"hold_band_z": 0},
    ],
)
def test_invalid_policy_rejected(kw):
    with pytest.raises(ValueError):
        ScoringPolicy(**kw)


def test_policy_is_immutable():
    with pytest.raises(AttributeError):
        ScoringPolicy().min_n = 1  # type: ignore[misc]


def test_package_is_pure_no_db_or_network_imports():
    pkg = pathlib.Path(mi.scoring.__file__).parent
    allowed = {"__future__", "collections", "dataclasses", "math", "numpy", "pandas", "mi", "re"}
    for path in pkg.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert name.split(".")[0] in allowed, f"{path.name} imports {name}"
                if name.startswith("mi."):
                    assert name.startswith("mi.scoring"), f"{path.name} imports {name}"


def test_public_api_exports():
    for name in mi.scoring.__all__:
        assert hasattr(mi.scoring, name)
