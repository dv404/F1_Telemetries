import numpy as np
import pytest
from f1_telemetry.desk import store
from f1_telemetry.desk.api import app
from f1_telemetry.desk.live import apply, parse
from f1_telemetry.desk.pace import train
from f1_telemetry.desk.simulation import Scenario, championship, race
from fastapi.testclient import TestClient

EVENT = {"year": 2027, "round": 1, "circuit": 3, "sprint": True}
SEATS = [store.entry("d" + str(i), "t" + str(i // 2)) for i in range(20)]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "CACHE", tmp_path)


def draw(**options):
    return race(
        train([]), EVENT, SEATS, np.random.default_rng(2), 500, Scenario(**options)
    )


def test_field_conservation():
    result, points = draw()
    assert np.all(points.sum(axis=1) == 101 + 36)
    assert sum(d["win"] for d in result["rows"]) == pytest.approx(1)
    assert sum(d["pole"] for d in result["rows"]) == pytest.approx(1)
    assert sum(d["podium"] for d in result["rows"]) == pytest.approx(3)
    assert all(d["podium"] >= d["win"] for d in result["rows"])
    assert result == draw()[0]


def test_grid_drop_and_stop():
    result, _ = draw(grid=[s["id"] for s in SEATS], driver="d0", penalty=4, stops=3)
    by_id = {x["id"]: x for x in result["rows"]}
    assert by_id["d0"]["grid"] == 5 and by_id["d0"]["stops"] == 3
    assert by_id["d1"]["grid"] == 1
    with pytest.raises(ValueError):
        draw(grid=["d1"])


def test_transfer_and_season():
    hist = store.history()
    models = train(hist)
    d = store.entry("hamilton", "ferrari")
    a = models[1].estimate(d, EVENT)
    b = models[1].estimate(dict(d, team="debut"), EVENT)
    assert a["driver"] == b["driver"] and b["car"] == 0
    assert a["starts"] == 0
    report = championship(
        models, [EVENT], SEATS, [], lambda e: {}, lambda e, s: (s, Scenario()), 200
    )
    for group in ["teams", "drivers"]:
        assert sum(x["chance"] for x in report[group]) == pytest.approx(1)
        assert sum(x["expected"] for x in report[group]) == pytest.approx(137)


def test_session_messages():
    state = {}
    for line in [
        '["TimingData", {"Lines":{"1":{"Position":"2"}}}, ""]',
        """['DriverList', '{"1":{"Tla":"ABC"}}', '']""",
    ]:
        apply(state, *parse(line)[:2])
    assert state["drivers"]["1"] == {"Position": "2", "Tla": "ABC"}
    assert parse("bad data") is None


def test_override_and_sprint(tmp_path):
    from f1_telemetry.desk.engine import Desk

    store.save(
        "decision-2027-1.json",
        {
            "source": "test stewards decision",
            "scenario": {"driver": "hamilton", "exclude": True, "minimum_stops": 2},
        },
    )
    store.save("sprint.json", {"date": "2027-03-14", "points": {"norris": 8}})
    forecast = Desk().view(1)["forecast"]
    rows = {x["id"]: x for x in forecast["rows"]}
    assert "hamilton" not in rows
    assert rows["norris"]["sprint"] == 8
    assert all(x["stops"] >= 2 for x in rows.values())


def test_local_api():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/desk?round=200").status_code == 400
        assert client.get("/api/session/123").status_code == 404
        assert (
            client.get("/health", headers={"Host": "unknown.example"}).status_code
            == 400
        )
        assert (
            client.post(
                "/api/refresh", json={}, headers={"Origin": "https://example.com"}
            ).status_code
            == 403
        )
        assert client.post("/api/scenario/1", json={"rain": 101}).status_code == 422
        data = client.get("/api/desk").json()
        assert len(data["forecast"]["rows"]) == 22
        key = data["forecast"]["rows"][0]["id"]
        custom = client.post(
            "/api/scenario/1", json={"driver": key, "exclude": True}
        ).json()
        assert key not in {x["id"] for x in custom["rows"]}
