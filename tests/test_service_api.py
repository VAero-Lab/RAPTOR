"""Product 5 HTTP + WebSocket API (FastAPI test client, no network)."""

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from raptor_service.app import create_app  # noqa: E402
from raptor_service.jobs import JobManager  # noqa: E402
from raptor_service.schemas import Assignment, ScenarioRequest  # noqa: E402

from _service_world import fake_planner, toy_engine  # noqa: E402


@pytest.fixture()
def client():
    eng = toy_engine(jobs=JobManager(planner=fake_planner(), workers=1))
    app = create_app(eng, scenario=ScenarioRequest(generate_orders=False), drive=False)
    with TestClient(app) as c:
        yield c, eng


ORDER = {"order_type": "emergency_kit", "urgency": "emergency",
         "origin_facility_id": "hw", "destination_facility_id": "cw1", "payload_kg": 1.0}


def test_health_network_facilities(client):
    c, eng = client
    h = c.get("/v1/health").json()
    assert h["status"] == "ok" and h["schema_version"] == "1.0"
    assert h["event_schema_version"] == "1.1" and h["n_legs"] == len(eng.legs)
    n = c.get("/v1/network").json()
    assert n["open_bases"] == ["hw", "he"] and n["geojson"]["type"] == "FeatureCollection"
    assert len(c.get("/v1/facilities").json()["facilities"]) == len(eng.facilities)


def test_order_lifecycle_and_event_stream(client):
    c, eng = client
    c.post("/v1/sim/clock", json={"action": "run_until", "until_s": 9 * 3600})
    with c.websocket_connect("/v1/events") as ws:
        assert ws.receive_json()["event"]["type"] == "hello"
        r = c.post("/v1/orders", json=ORDER)
        assert r.status_code == 201
        a = Assignment.model_validate(r.json())
        assert a.status == "assigned" and a.latency_ms is not None
        seen = []
        while len(seen) < 2:
            m = ws.receive_json()
            assert m["event_schema_version"] == "1.1" and "wall" in m
            if m["event"].get("order_id") == a.order_id:
                seen.append(m["event"]["type"])
        assert seen[:2] == ["order_created", "order_assigned"]
    c.post("/v1/sim/clock", json={"action": "step", "step_s": 3600})
    st = c.get(f"/v1/orders/{a.order_id}").json()
    assert st["status"] == "delivered" and st["history"]
    tr = c.get(f"/v1/trajectories/{a.legs[0].leg_ref}").json()
    assert tr["geometry"]["type"] == "LineString"
    assert len(tr["properties"]["t_offset_s"]) == len(tr["geometry"]["coordinates"])
    fl = c.get("/v1/fleet").json()
    assert len(fl["aircraft"]) == 4
    k = c.get("/v1/kpis").json()
    assert k["kpis"]["by_urgency"]["emergency"]["delivered"] == 1
    assert k["latency_ms"]["n"] == 1


def test_unknown_destination_returns_202_and_a_job(client):
    c, eng = client
    r = c.post("/v1/orders", json={"order_type": "medication", "urgency": "urgent",
                                   "destination_latlon": {"lat": -0.215, "lon": -78.66},
                                   "payload_kg": 1.0})
    assert r.status_code == 202
    jid = r.json()["job_id"]
    eng.jobs.wait(eng, jid, timeout=30)
    j = c.get(f"/v1/jobs/{jid}").json()
    assert j["status"] == "done" and j["pairs"]


def test_errors(client):
    c, _ = client
    assert c.post("/v1/orders", json={**ORDER, "payload_kg": 9.0}).status_code == 422
    assert c.post("/v1/orders", json={**ORDER, "bogus": 1}).status_code == 422
    assert c.get("/v1/orders/nope").status_code == 404
    assert c.delete("/v1/orders/nope").status_code == 404
    assert c.get("/v1/trajectories/a>b@va23/150").status_code == 404
    assert c.get("/v1/jobs/job-9").status_code == 404
    c.post("/v1/sim/clock", json={"action": "run_until", "until_s": 9 * 3600})
    oid = c.post("/v1/orders", json=ORDER).json()["order_id"]
    assert c.delete(f"/v1/orders/{oid}").status_code == 409     # already on an aircraft


def test_scenario_and_clock(client):
    c, _ = client
    info = c.post("/v1/sim/scenario", json={"name": "t", "seed": 4,
                                            "fleet_delta": 1}).json()
    assert info["fleet"] == {"hw": 3, "he": 3} and info["n_generated_orders"] > 0
    s = c.post("/v1/sim/clock", json={"action": "step", "step_s": 7200}).json()
    assert s["t"] == pytest.approx(7200.0) and not s["running"]
    s = c.post("/v1/sim/clock", json={"action": "start", "mode": "realtime",
                                      "speed": 600}).json()
    assert s["running"] and s["mode"] == "realtime" and s["speed"] == 600
    s = c.post("/v1/sim/clock", json={"action": "finish"}).json()
    assert s["finished"] and not s["running"]
    k = c.get("/v1/kpis").json()["kpis"]
    assert k["by_urgency"]["all"]["created"] == info["n_generated_orders"]
    assert c.get("/v1/traffic").json()["enabled"]
