import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from tests.grading.test_engine import calendar, plan, rows

from mi.core.settings import Settings
from mi.dashboard.data import DashboardData
from mi.dashboard.web import create_app
from mi.grading.engine import grade
from mi.llm.sandbox import write_private


@pytest.fixture
def reader(tmp_path):
    return DashboardData(None, Settings(data_root=tmp_path, allow_any_data_root=True))


def client(reader):
    return TestClient(
        create_app(data=reader, token="private"), cookies={"mi_dashboard_token": "private"}
    )


def test_model_leaderboard_preserves_authoritative_reports_without_recomputation(
    reader, monkeypatch
):
    report = grade(rows(35), {"test": calendar()}, plan())
    report["label_support"] = {"backfill_without_retrospective_labels": 7}
    write_private(reader.settings.data_root, "grading/report.json", json.dumps(report))
    quality = "# Annotation model bake-off\n\n| Seat | accuracy / Wilson | κ | r |\n<script>bad()</script>"
    write_private(reader.settings.data_root, "eval/annotation-bakeoff.md", quality)

    def forbidden(*a, **kw):
        raise AssertionError("page requests must only read existing outputs")

    monkeypatch.setattr("mi.grading.data.build_report", forbidden)
    monkeypatch.setattr("mi.eval.bakeoff.run_bakeoff", forbidden)
    monkeypatch.setattr("mi.collectors.probe.probe_sessions", forbidden)
    monkeypatch.setattr("mi.llm.router.Router.complete", forbidden)
    monkeypatch.setattr(reader, "_query", forbidden)
    before = {p: p.read_bytes() for p in reader.settings.data_root.rglob("*") if p.is_file()}
    response = client(reader).get("/data", params={"page": "Model leaderboard"})
    assert response.status_code == 200
    data = response.json()
    assert data["predictive"] == report  # protocol, hygiene, coverage, ESS, CI, p, diagnostics
    assert data["quality"] == quality
    sections = {s["title"]: s for s in data["sections"]}
    for track in ("prospective", "retrospective"):
        assert sections[f"Predictive value — {track}"]["rows"] == [
            m for m in report["metrics"] if m["stratum"] == track
        ]
    assert sections["Annotation quality"]["text"] == quality
    assert sections["Protocol and grading hygiene"]["rows"][0]["protocol"] == report["protocol"]
    assert "walk-forward" in sections["Protocol and grading hygiene"]["note"]
    assert before == {
        p: p.read_bytes() for p in reader.settings.data_root.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize(
    "kind", ["missing", "malformed", "symlink", "wrong_shape", "nan", "overflow"]
)
def test_model_reports_unavailable_are_explicit_and_do_not_hide_other_scores(reader, kind):
    root = reader.settings.data_root
    write_private(root, "eval/annotation-bakeoff.md", "# Annotation model bake-off\nquality")
    if kind == "malformed":
        write_private(root, "grading/report.json", "{broken")
    elif kind == "wrong_shape":
        write_private(root, "grading/report.json", "[]")
    elif kind == "nan":
        write_private(root, "grading/report.json", '{"score": NaN}')
    elif kind == "overflow":
        write_private(root, "grading/report.json", '{"score": 1e999}')
    elif kind == "symlink":
        (root / "grading").mkdir()
        (root / "grading/report.json").symlink_to(root / "eval/annotation-bakeoff.md")
    data = client(reader).get("/data", params={"page": "Model leaderboard"}).json()
    assert data["predictive"] is None
    assert data["quality"].startswith("# Annotation model bake-off")
    assert any("unavailable" in s.get("note", "").lower() for s in data["sections"])


def test_quality_page_rejects_extraction_bakeoff(reader):
    write_private(
        reader.settings.data_root, "eval/annotation-bakeoff.md", "# Extraction model bake-off"
    )
    data = client(reader).get("/data", params={"page": "Model leaderboard"}).json()
    assert data["quality"] is None


@pytest.mark.parametrize("hours_ago,stale", [(0, False), (25, True), (-1, True)])
def test_session_health_displays_saved_probe_metadata_and_freshness(
    reader, monkeypatch, hours_ago, stale
):
    from mi.collectors.probe import ProbeReport, SessionProbeResult

    now = datetime.now(UTC)
    report = ProbeReport(
        now - timedelta(hours=hours_ago),
        (
            SessionProbeResult("wsj", "", True, True, days_remaining=2),
            SessionProbeResult("ft", "", False, True, reason="paywall"),
        ),
    )
    write_private(
        reader.settings.data_root, "health/session-probes.json", json.dumps(report.to_dict())
    )
    monkeypatch.setattr(
        "mi.collectors.probe.probe_sessions", lambda *a, **kw: pytest.fail("network probe")
    )
    data = client(reader).get("/data", params={"page": "Session health"}).json()
    by_source = {r["source"]: r for r in data["rows"]}
    assert by_source["wsj"]["days_remaining"] == 2
    assert by_source["wsj"]["alert_required"] is True
    assert by_source["ft"]["ok"] is False
    assert by_source["wsj"]["probe_stale"] is stale
    assert by_source["ft"]["probe_stale"] is stale
    assert by_source["barrons"]["status"] == "not_probed"
    assert ("stale" if stale else "fresh") in data["controls"].lower()


@pytest.mark.parametrize("contents", [None, "not json", "{}"])
def test_session_health_missing_or_invalid_never_implies_healthy(reader, contents):
    if contents is not None:
        write_private(reader.settings.data_root, "health/session-probes.json", contents)
    data = client(reader).get("/data", params={"page": "Session health"}).json()
    assert len(data["rows"]) == 4
    assert all(r["ok"] is None and r["status"] == "unavailable" for r in data["rows"])


@pytest.mark.parametrize(
    "page",
    [
        "Model leaderboard",
        "Source coverage",
        "Session health",
        "Annotation progress",
        "Quota status",
    ],
)
def test_new_views_require_auth_and_offer_no_actions(reader, page):
    unauthenticated = TestClient(create_app(data=reader, token="private"))
    assert unauthenticated.get("/data", params={"page": page}).status_code == 401
    assert client(reader).post("/data", params={"page": page}).status_code == 405
    html = client(reader).get("/dashboard").text
    assert page in html
    assert "safe(s.text)" in html  # saved Markdown is text; no trusted HTML from artifacts


@pytest.mark.parametrize(
    "method", ["model_reports", "sessions", "coverage", "annotation_progress", "quota"]
)
def test_report_reader_checks_guard_before_reading(reader, monkeypatch, method):
    from mi.core.guard import DataRootError

    monkeypatch.setattr(
        "mi.dashboard.data.check_data_root",
        lambda *a: (_ for _ in ()).throw(DataRootError("unmounted")),
    )
    with pytest.raises(DataRootError, match="unmounted"):
        getattr(reader, method)()


@pytest.mark.parametrize("page", ["Annotation progress", "Quota status"])
def test_invalid_panel_configuration_is_reported_as_unavailable(reader, page):
    write_private(reader.settings.data_root, "etc/annotation_panel.yaml", "seats: [broken]")
    response = client(reader).get("/data", params={"page": page})
    assert response.status_code == 200
    assert response.json()["rows"] == []
    assert "unavailable" in response.json()["controls"].lower()
