"""Keep the normative policy and operational entry points discoverable together."""

from pathlib import Path

from mi.labels.policy import DEFAULT_POLICY, HORIZONS


def test_normative_policy_version_horizons_and_runbook_links():
    docs = Path(__file__).resolve().parents[2] / "docs"
    contract = (docs / "labels.md").read_text()
    assert DEFAULT_POLICY.version in contract
    assert ", ".join(map(str, HORIZONS)) + " sessions" in contract
    assert "[labels.md](labels.md)" in (docs / "05-news-dataset-and-grading.md").read_text()
    assert "](labels.md)" in (docs / "ops.md").read_text()


def test_q3c_operations_and_identity_contract_are_documented():
    docs = Path(__file__).resolve().parents[2] / "docs"
    policy = (docs / "labels.md").read_text()
    runbook = (docs / "ops.md").read_text()
    assert all(
        table in policy
        for table in (
            "reaction_contracts",
            "reaction_returns",
            "reaction_evaluations",
            "reaction_labels",
        )
    )
    assert "mi labels build --vintage" in runbook
    assert "--evaluated-at" in runbook and "--retrospective" in runbook
    assert "mi registry sync" in runbook
    assert "strict majority" in policy and "different vintages" in policy.lower()
