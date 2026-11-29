import sys
import types

from typer.testing import CliRunner

from mi.cli import app


def test_dashboard_service_is_registered_and_rejects_public_bind():
    runner = CliRunner()
    help_result = runner.invoke(app, ["serve", "dashboard", "--help"])
    assert help_result.exit_code == 0
    assert "private interface" in help_result.stdout
    public_result = runner.invoke(app, ["serve", "dashboard", "--host", "8.8.8.8"])
    assert public_result.exit_code != 0
    assert "Tailscale IP" in str(public_result.exception)


def test_dashboard_service_uses_authenticated_http_app_and_private_bind(monkeypatch):
    from mi.api import security

    calls = {}
    monkeypatch.setattr(security, "bind_host", lambda host, **kwargs: "100.64.0.7")
    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda application, **kwargs: calls.update(app=application, **kwargs)
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setattr("mi.dashboard.web.create_app", lambda: "authenticated-app")

    result = CliRunner().invoke(app, ["serve", "dashboard", "--port", "8750"])
    assert result.exit_code == 0, result.exception
    assert calls == {
        "app": "authenticated-app",
        "host": "100.64.0.7",
        "port": 8750,
        "proxy_headers": False,
    }


def test_dashboard_http_routes_authenticate_before_serving_reports():
    from fastapi.testclient import TestClient

    from mi.dashboard.web import create_app

    class Reader:
        def leaderboard_metrics(self):
            return []

    client = TestClient(create_app(data=Reader(), token="private-token"))
    assert client.get("/dashboard").status_code == 401
    assert client.get("/data").status_code == 401
    assert client.get("/logout").status_code == 401
    assert client.get("/").status_code == 200

    rejected = client.post("/login", data={"token": "wrong"}, follow_redirects=False)
    assert rejected.status_code == 401
    assert "mi_dashboard_token" not in client.cookies

    accepted = client.post("/login", data={"token": "private-token"}, follow_redirects=False)
    assert accepted.status_code == 303
    assert accepted.headers["location"] == "/dashboard"
    assert client.cookies.get("mi_dashboard_token") == "private-token"
    assert "httponly" in accepted.headers["set-cookie"].lower()
    assert client.get("/dashboard").status_code == 200
    assert client.get("/data").status_code == 200
    assert all(route.path != "/_stcore/stream" for route in client.app.routes)


def test_dashboard_target_history_calls_dedicated_targets_query():
    from fastapi.testclient import TestClient

    from mi.dashboard.web import create_app

    class TargetReader:
        def __init__(self):
            self.targets_called = False
            self.forecasts_called = False

        def targets(self):
            self.targets_called = True
            return ["cpi", "gdp"]

        def forecasts(self, **kwargs):
            self.forecasts_called = True
            return []

        def target_history(self, target):
            return [{"forecast_id": "f1", "target_id": target, "direction": 1}]

    reader = TargetReader()
    client = TestClient(
        create_app(data=reader, token="test-token"), cookies={"mi_dashboard_token": "test-token"}
    )
    response = client.get("/data?page=Target+history")
    assert response.status_code == 200
    data = response.json()
    assert reader.targets_called is True
    assert reader.forecasts_called is False
    assert '<select id="target">' in data["controls"]
    assert '<option value="cpi" selected>cpi</option>' in data["controls"]


def test_dashboard_leaderboard_renders_entity_names_and_multidimensional_controls():
    from fastapi.testclient import TestClient

    from mi.dashboard.web import create_app

    class LeaderboardReader:
        def leaderboard_metrics(self):
            return ["direction"]

        def leaderboard(self, metric="direction", **kwargs):
            return [
                {
                    "dimension": "person",
                    "stratum": "all",
                    "person": "uuid-ada",
                    "forecaster": "Ada Lovelace",
                    "rank": 1,
                    "rank_lo": 1.0,
                    "rank_hi": 2.0,
                },
                {
                    "dimension": "person_topic_region",
                    "stratum": "all",
                    "person": "uuid-ada",
                    "forecaster": "Ada Lovelace",
                    "topic": "inflation",
                    "region": "europe",
                    "rank": 1,
                    "rank_lo": 1.0,
                    "rank_hi": 2.0,
                },
                {
                    "dimension": "person_topic_region",
                    "stratum": "all",
                    "person": "uuid-bob",
                    "forecaster": "Bob Smith",
                    "topic": "inflation",
                    "region": "asia",
                    "rank": 2,
                    "rank_lo": 2.0,
                    "rank_hi": 3.0,
                },
            ]

    reader = LeaderboardReader()
    client = TestClient(
        create_app(data=reader, token="test-token"), cookies={"mi_dashboard_token": "test-token"}
    )

    # Check that person dimension renders human-readable name in dropdown with stable ID value
    res_person = client.get("/data?page=Leaderboard&dimension=person")
    assert res_person.status_code == 200
    data_person = res_person.json()
    assert '<option value="uuid-ada">Ada Lovelace (uuid-ada)</option>' in data_person["controls"]
    assert data_person["rows"][0]["forecaster"] == "Ada Lovelace"
    assert data_person["rows"][0]["person"] == "uuid-ada"

    # Check multidimensional view exposure and combined topic + region filtering
    res_multi = client.get(
        "/data?page=Leaderboard&dimension=person_topic_region&topic=inflation&region=europe"
    )
    assert res_multi.status_code == 200
    data_multi = res_multi.json()
    assert '<select id="topic">' in data_multi["controls"]
    assert '<select id="region">' in data_multi["controls"]
    assert len(data_multi["rows"]) == 1
    assert data_multi["rows"][0]["person"] == "uuid-ada"
    assert data_multi["rows"][0]["rank_interval"] == [1.0, 2.0]
