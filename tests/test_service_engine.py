"""Product 5 engine (no HTTP): assignments, re-planning, async jobs,
determinism, cross-check with the Product 4 simulator."""

import pytest

pytest.importorskip("pydantic")   # the service extra; the core suite runs without it

import json
import time
from pathlib import Path

import numpy as np

from raptor.network.dispatch import GreedyDispatcher, OpsParams
from raptor.network.events import EventType
from raptor.network.kpis import compute_kpis
from raptor.network.simulation import NetworkConfig, SimConfig, Simulation
from raptor_service import orders as gen
from raptor_service.clock import EmulationClock
from raptor_service.jobs import JobManager
from raptor_service.schemas import OrderRequest, ScenarioRequest

from _service_world import fake_planner, toy_engine

REPO = Path(__file__).resolve().parents[1]


def req(**kw):
    d = dict(order_type="emergency_kit", urgency="emergency",
             origin_facility_id="hw", destination_facility_id="cw1", payload_kg=1.0)
    d.update(kw)
    return OrderRequest(**d)


def test_cached_assignment_has_aircraft_trajectory_and_etas():
    eng = toy_engine()
    eng.load_scenario(ScenarioRequest(generate_orders=False))
    eng.run_until(8 * 3600)
    a = eng.create_order(req())
    assert a.status == "assigned" and a.base_id == "hw" and a.aircraft_id.startswith("hw#")
    # The toy table is all straight-line estimates: no job, source says so.
    assert a.source == "estimated" and a.agl_enforced is False and a.job_id is None
    assert [lp.from_id for lp in a.legs] == ["hw", "cw1"]
    assert a.legs[0].waypoints[0].t_offset_s == 0
    assert a.eta_departure == pytest.approx(8 * 3600 + OpsParams().preflight_emergency_s)
    assert a.eta_delivery > a.eta_departure and a.flight_time_s > 0
    assert 0 < a.soc_after < 1 and a.compliance is not None
    eng.finish()
    st = eng.order_status(a.order_id)
    assert st["status"] == "delivered"
    assert st["delivered_at"] == pytest.approx(a.eta_delivery, abs=1.0)


def test_cached_latency_meets_the_p95_target():
    eng = toy_engine(fleet=6)
    eng.load_scenario(ScenarioRequest(generate_orders=False))
    rng = np.random.default_rng(0)
    dests = ["cw0", "cw1", "cw2", "ce0", "ce1", "ce2"]
    for i in range(300):
        eng.run_until(6 * 3600 + 60 * i)
        d = dests[int(rng.integers(6))]
        eng.create_order(req(urgency="urgent", origin_facility_id=None,
                             order_type="medication", destination_facility_id=d))
    assert eng.latency_summary()["p95"] < 200.0


def test_queued_order_is_assigned_when_an_aircraft_frees_up():
    eng = toy_engine(fleet=1)
    eng.load_scenario(ScenarioRequest(generate_orders=False))
    eng.run_until(9 * 3600)
    eng.fail_aircraft("he#1")                       # one aircraft left in the network
    a1 = eng.create_order(req())
    a2 = eng.create_order(req(destination_facility_id="cw2"))
    assert a1.status == "assigned" and a2.status == "queued"
    assert a2.base_id == "hw" and a2.legs and a2.eta_delivery is None
    eng.finish()
    assert eng.sim.status[a2.order_id] == "delivered"
    assert eng.replans >= 1
    assert eng.assignment(a2.order_id).aircraft_id == a1.aircraft_id


def test_cancel_only_before_an_aircraft_is_committed():
    eng = toy_engine(fleet=1)
    eng.load_scenario(ScenarioRequest(generate_orders=False))
    eng.run_until(9 * 3600)
    eng.fail_aircraft("he#1")
    a1 = eng.create_order(req())
    a2 = eng.create_order(req(destination_facility_id="cw2"))
    assert not eng.cancel_order(a1.order_id)          # already on an aircraft
    assert eng.cancel_order(a2.order_id)
    log = eng.finish()
    assert eng.sim.status[a2.order_id] == "cancelled"
    assert not [e for e in log.of_type(EventType.ORDER_ASSIGNED) if e.order_id == a2.order_id]
    assert compute_kpis(log)["cancelled"] == 1


def test_invalid_requests_are_refused():
    from raptor_service.engine import OrderError
    eng = toy_engine()
    eng.load_scenario(ScenarioRequest(generate_orders=False))
    with pytest.raises(OrderError, match="exceeds"):
        eng.create_order(req(payload_kg=4.0))
    with pytest.raises(OrderError, match="blood bank"):
        eng.create_order(req(order_type="blood_product", origin_facility_id="hm"))
    with pytest.raises(OrderError, match="clinical laboratory"):
        eng.create_order(req(order_type="lab_sample", urgency="urgent",
                             origin_facility_id="cw0", destination_facility_id="cw1"))
    with pytest.raises(OrderError, match="needs an origin"):
        eng.create_order(req(order_type="lab_sample", origin_facility_id=None))
    with pytest.raises(OrderError, match="unknown facility"):
        eng.create_order(req(destination_facility_id="nowhere"))
    with pytest.raises(ValueError):
        OrderRequest(order_type="medication", urgency="routine", payload_kg=1.0)


def test_unknown_destination_estimate_is_replaced_by_the_optimised_route():
    jm = JobManager(planner=fake_planner(0.9, 1.1), workers=2)
    eng = toy_engine(jobs=jm)
    eng.load_scenario(ScenarioRequest(generate_orders=False))
    eng.run_until(9 * 3600)
    a = eng.create_order(req(origin_facility_id=None, order_type="medication",
                             urgency="urgent", destination_facility_id=None,
                             destination_latlon={"lat": -0.215, "lon": -78.66}))
    assert a.source == "estimated" and a.job_id
    ref = next(lp.leg_ref for lp in a.legs if lp.to_id.startswith("pt-"))
    pt = next(lp.to_id for lp in a.legs if lp.to_id.startswith("pt-"))
    e0 = eng.legs.leg(ref.split(">")[0], pt, 1.0)
    t_est = e0.time_s
    jm.wait(eng, a.job_id, timeout=30)
    assert jm.status(a.job_id)["status"] == "done"
    upd = [e for e in eng.sim.log.of_type(EventType.ASSIGNMENT_UPDATED)
           if e.order_id == a.order_id and e.data.get("job_id") == a.job_id]
    assert upd and upd[-1].data["source"] == "optimized"
    a2 = eng.assignment(a.order_id)
    assert a2.source == "optimized"
    lp = next(lp for lp in a2.legs if lp.leg_ref == ref)
    assert lp.time_s == pytest.approx(0.9 * t_est, rel=1e-3)
    assert eng.trajectory(ref)["properties"]["source"] == "optimized"
    eng.finish()
    assert eng.sim.status[a.order_id] == "delivered"
    jm.shutdown()


def test_same_scenario_and_seed_give_identical_event_logs():
    lines = []
    for _ in range(2):
        eng = toy_engine(fleet=2, rate=2.0)
        eng.load_scenario(ScenarioRequest(seed=11, realization=2, leg_noise_sigma=0.05,
                                          ops_from_priors=True, mtbf_h=50.0,
                                          weather=True, background_traffic=True))
        eng.run_until(10 * 3600)
        eng.create_order(req())
        eng.fail_aircraft("he#1")
        lines.append(eng.finish().lines())
    assert lines[0] == lines[1]
    assert len(lines[0]) > 200


def test_service_reproduces_the_product4_simulator_exactly_with_traffic_off():
    eng = toy_engine(fleet=2, rate=2.0)
    scen = ScenarioRequest(seed=3, traffic=False, leg_noise_sigma=0.05)
    orders, _ = gen.generate(eng.facilities, eng.legs, scen, eng.priors,
                             eng.assumptions, eng.zones)
    d = eng.design
    log4 = Simulation(eng.facilities, eng.legs,
                      NetworkConfig(d.open_bases, d.fleet, d.assignment), orders,
                      GreedyDispatcher(), OpsParams(),
                      SimConfig(seed=3, leg_noise_sigma=0.05)).run()
    eng.load_scenario(scen)
    log = eng.finish()
    a = log4.lines()
    b = [x for x, e in zip(log.lines(), log.events)
         if e.type != EventType.ASSIGNMENT_UPDATED.value]
    assert a == b and len(a) > 100


def test_failure_takes_the_aircraft_out_and_work_moves_on():
    eng = toy_engine(fleet=1)
    eng.load_scenario(ScenarioRequest(generate_orders=False))
    eng.run_until(9 * 3600)
    eng.fail_aircraft("hw#1")
    assert eng.sim.aircraft["hw#1"].failed
    a = eng.create_order(req())
    assert a.status == "assigned" and a.base_id == "he"       # the other base serves


def test_fleet_positions_follow_the_trajectory():
    eng = toy_engine()
    eng.load_scenario(ScenarioRequest(generate_orders=False, traffic=False))
    eng.run_until(9 * 3600)
    a = eng.create_order(req(destination_facility_id="cw0"))
    eng.run_until(a.eta_departure + 0.5 * a.legs[0].time_s)
    st = next(x for x in eng.fleet().aircraft if x.id == a.aircraft_id)
    assert st.state == "flying" and st.order_ids == [a.order_id]
    hw, cw0 = eng.fac["hw"], eng.fac["cw0"]
    assert min(hw.lat, cw0.lat) - 1e-6 <= st.lat <= max(hw.lat, cw0.lat) + 1e-6
    assert st.alt_amsl > 2800.0


def test_clock_real_time_and_afap():
    t = [100.0]
    c = EmulationClock("realtime", speed=60.0, wall=lambda: t[0])
    c.start()
    t[0] += 2.0
    assert c.target() == pytest.approx(120.0)
    c.set_speed(10.0)
    t[0] += 1.0
    assert c.target() == pytest.approx(130.0)
    c.pause()
    t[0] += 50.0
    assert c.target() == pytest.approx(130.0)
    c2 = EmulationClock("afap")
    c2.start()
    assert c2.target() == 0.0
    c2.advanced_to(500.0)
    assert c2.target() == 500.0


def test_api_examples_validate_against_the_schemas():
    from raptor_service import schemas as S
    ex = REPO / "docs" / "api" / "examples"
    pairs = {"order_request_facility": S.OrderRequest, "order_request_latlon": S.OrderRequest,
             "order_response_facility": S.Assignment, "order_response_latlon": S.Assignment,
             "order_status": S.OrderStatus, "scenario_request": S.ScenarioRequest,
             "scenario_response": S.ScenarioInfo, "clock_request": S.ClockCommand,
             "clock_response": S.ClockState, "trajectory": S.Trajectory,
             "fleet": S.Fleet, "kpis": S.KPIs, "health": S.Health}
    for name, model in pairs.items():
        model.model_validate(json.loads((ex / f"{name}.json").read_text()))
    for m in json.loads((ex / "event_messages.json").read_text()):
        S.EventMessage.model_validate(m)
    spec = json.loads((REPO / "docs" / "api" / "openapi.json").read_text())
    paths = set(spec["paths"])
    for p in ("/v1/health", "/v1/network", "/v1/facilities", "/v1/orders",
              "/v1/orders/{order_id}", "/v1/fleet", "/v1/trajectories/{leg_ref}",
              "/v1/sim/scenario", "/v1/sim/clock", "/v1/kpis", "/v1/jobs/{job_id}"):
        assert p in paths, p
    assert spec["components"]["schemas"]["Assignment"]["properties"]["schema_version"]


def test_service_packages_never_import_omniverse():
    import ast
    for pkg in ("raptor", "raptor_service"):
        for f in (REPO / pkg).rglob("*.py"):
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for n in ast.walk(tree):
                mods = ([a.name for a in n.names] if isinstance(n, ast.Import) else
                        [n.module or ""] if isinstance(n, ast.ImportFrom) else [])
                for m in mods:
                    assert m.split(".")[0] not in ("omni", "pxr", "carb"), f"{f}: {m}"


def test_a_held_aircraft_never_lands_below_its_battery_reserve():
    """Hovering for a booked pad costs energy. With an absurd hover power,
    any airborne wait would drain the pack, so the safety net must land
    the aircraft with priority (counted) before it breaks the reserve."""
    from dataclasses import replace
    eng = toy_engine(fleet=3, rate=4.0)
    eng.base_ops = replace(eng.base_ops, hover_power_w=200_000.0)
    eng.load_scenario(ScenarioRequest(seed=3))
    eng.finish()
    m = eng.traffic_metrics()
    assert m["landings_below_reserve"] == 0
    assert m["min_landing_soc"] >= 0.15 - 1e-6
    waits = [e for e in eng.sim.log.of_type(EventType.PAD_WAIT) if e.data.get("in_air")]
    if waits:                      # only meaningful when the pads were contended
        assert m["reserve_priority_landings"] > 0
