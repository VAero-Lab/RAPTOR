"""
Operations-network core: geodesy, synthetic attributes, demand, the
event-driven simulator and the KPIs.

No DEM and no optimiser: everything runs on the straight-line estimated
leg table, so the suite stays fast.
"""

import json
import math

import numpy as np
import pytest

from raptor.network.demand import (DAY_S, DemandAssumptions, DemandModel,
                                   DemandZone, Surge)
from raptor.network.dispatch import (BatchingDispatcher, GreedyDispatcher,
                                     OpsParams)
from raptor.network.events import EventLog, EventType
from raptor.network.facilities import (HealthFacility, Provenance,
                                       load_facilities, load_realization)
from raptor.network.geo import DMQ_FRAME, ecef_to_geodetic, geodetic_to_ecef
from raptor.network.kpis import (aircraft_state_times, compute_kpis, flat,
                                 order_records, summarise)
from raptor.network.leg_table import estimated_leg_table
from raptor.network.simulation import NetworkConfig, SimConfig, Simulation
from raptor.network.synthetic import (all_problems, generate_realization,
                                      load_priors)


# ═══════════════════════════════════════════════════════════════════════
# GEODESY
# ═══════════════════════════════════════════════════════════════════════

def test_ecef_round_trip_below_a_centimetre():
    rng = np.random.default_rng(0)
    lat = rng.uniform(-0.45, 0.15, 200)
    lon = rng.uniform(-78.8, -78.2, 200)
    alt = rng.uniform(1500, 4800, 200)
    x, y, z = geodetic_to_ecef(lat, lon, alt)
    la, lo, al = ecef_to_geodetic(x, y, z)
    x2, y2, z2 = geodetic_to_ecef(la, lo, al)
    err = np.sqrt((x - x2) ** 2 + (y - y2) ** 2 + (z - z2) ** 2)
    assert err.max() < 0.01


def test_enu_round_trip_and_orientation():
    e, n, u = DMQ_FRAME.to_enu(-0.17, -78.49, 2900.0)
    assert e > 0 and abs(n) < 50 and u == pytest.approx(50, abs=1)
    la, lo, al = DMQ_FRAME.to_geodetic(e, n, u)
    assert (la, lo, al) == pytest.approx((-0.17, -78.49, 2900.0), abs=1e-7)


# ═══════════════════════════════════════════════════════════════════════
# SYNTHETIC ATTRIBUTES
# ═══════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def base_facilities():
    return load_facilities()


def test_synthetic_rules_hold_over_many_draws(base_facilities):
    pri = load_priors()
    bad = {}
    for seed in range(1000 // len(base_facilities) + 1):
        bad.update(all_problems(generate_realization(base_facilities, 10_000 + seed, pri), pri))
    assert bad == {}


def test_synthetic_never_overwrites_researched_or_confirmed(base_facilities):
    fill = generate_realization(base_facilities, 3)
    for f, g in zip(base_facilities, fill):
        for name, p in f.provenance.items():
            if p.origin in ("researched", "confirmed"):
                assert getattr(g, name) == getattr(f, name), (f.id, name)
                assert g.provenance[name].origin == p.origin


def test_synthetic_same_seed_same_table(base_facilities):
    a = [f.to_dict() for f in generate_realization(base_facilities, 11)]
    b = [f.to_dict() for f in generate_realization(base_facilities, 11)]
    c = [f.to_dict() for f in generate_realization(base_facilities, 12)]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True)


def test_stored_realizations_are_complete_and_consistent():
    fac, meta = load_realization(0)
    assert "synthetic" in meta["label"]
    assert all(not f.missing() for f in fac)
    assert all_problems(fac) == {}


# ═══════════════════════════════════════════════════════════════════════
# A SMALL WORLD FOR DEMAND AND SIMULATION
# ═══════════════════════════════════════════════════════════════════════

def _fac(i, lat, lon, level, **kw):
    typ = {1: "centro_salud_a", 2: "hospital_general"}[level]
    d = dict(typology=typ, care_level=level, operating_hours="24h",
             beds=0 if level == 1 else 120, has_pharmacy=level > 1,
             has_clinical_lab=level > 1, has_blood_bank=level > 1,
             has_emergency=level > 1, landing_area="ground_pad",
             landing_area_m2=200.0, n_pads=2, can_host_base=level > 1)
    d.update(kw)
    return HealthFacility(i, i, lat, lon, 2800.0, "public", **d,
                          provenance={k: Provenance("confirmed") for k in d})


def toy_world():
    """Two clusters 40 km apart, a hospital and three centres in each,
    plus a hospital in the middle."""
    fac = [_fac("hw", -0.20, -78.68, 2), _fac("he", -0.20, -78.32, 2),
           _fac("hm", -0.20, -78.50, 2, has_blood_bank=False)]
    for k, (dlat, dlon) in enumerate(((0.02, 0.0), (-0.02, 0.01), (0.0, -0.02))):
        fac.append(_fac(f"cw{k}", -0.20 + dlat, -78.68 + dlon, 1))
        fac.append(_fac(f"ce{k}", -0.20 + dlat, -78.32 + dlon, 1))
    zones = [DemandZone(f"z{f.id}", f.id, 50_000, f.lat + 0.001, f.lon, "urban")
             for f in fac if f.care_level == 1]
    return fac, zones


def lab_only(urgent_target_s=3600.0, rate=0.5):
    A = DemandAssumptions()
    from dataclasses import replace
    types = {"lab_sample": replace(A.types["lab_sample"], rate_per_1000_per_day=rate,
                                   urgency_split={"routine": 0.0, "urgent": 1.0,
                                                  "emergency": 0.0})}
    rt = dict(A.response_target_s, urgent=urgent_target_s)
    return replace(A, types=types, response_target_s=rt)


def test_demand_sampler_is_seeded_and_matches_its_rate():
    fac, zones = toy_world()
    dm = DemandModel(fac, zones, lab_only())
    a, b = dm.sample(0, DAY_S, seed=4), dm.sample(0, DAY_S, seed=4)
    assert [o.to_dict() for o in a] == [o.to_dict() for o in b]
    exp = sum(dm.expected_per_day().values())
    n = np.mean([len(dm.sample(0, DAY_S, seed=s)) for s in range(20)])
    assert n == pytest.approx(exp, rel=0.1)


def test_surge_multiplies_only_inside_its_window_and_radius():
    fac, zones = toy_world()
    s = Surge(3600.0, 7200.0, 5.0, centre=(-0.20, -78.68), radius_km=10.0)
    near = next(f for f in fac if f.id == "cw0")
    far = next(f for f in fac if f.id == "ce0")
    assert s.factor(100.0, near, "lab_sample") == 1.0
    assert 1.0 < s.factor(5000.0, near, "lab_sample") <= 5.0
    assert s.factor(5000.0, far, "lab_sample") == 1.0


def _run(dispatcher, seed=0, fleet=2, **cfg):
    fac, zones = toy_world()
    legs = estimated_leg_table(fac)
    dm = DemandModel(fac, zones, lab_only())
    orders = dm.sample(0, DAY_S, seed=seed)
    assign = {f.id: ("hw" if f.lon < -78.5 else "he") for f in fac}
    net = NetworkConfig(["hw", "he"], {"hw": fleet, "he": fleet}, assign)
    sc = SimConfig(seed=seed, batch_interval_s=1800.0
                   if isinstance(dispatcher, BatchingDispatcher) else None, **cfg)
    return Simulation(fac, legs, net, orders, dispatcher, OpsParams(), sc).run(), orders


@pytest.mark.parametrize("make", [GreedyDispatcher, BatchingDispatcher])
def test_every_order_ends_and_aircraft_time_is_conserved(make):
    log, orders = _run(make(), leg_noise_sigma=0.1, mtbf_h=30.0)
    ended = {e.order_id for e in log.of_type(EventType.DELIVERED, EventType.ORDER_FAILED)}
    assert ended == {o.id for o in orders}
    t_end = log.meta["t_end"]
    for aid, st in aircraft_state_times(log).items():
        assert sum(st.values()) == pytest.approx(t_end, abs=1e-6), aid


def test_same_seed_gives_an_identical_event_log():
    a, _ = _run(GreedyDispatcher(), seed=3, leg_noise_sigma=0.1, mtbf_h=20.0)
    b, _ = _run(GreedyDispatcher(), seed=3, leg_noise_sigma=0.1, mtbf_h=20.0)
    assert a.lines() == b.lines()


def test_event_log_round_trips_through_jsonl(tmp_path):
    log, _ = _run(GreedyDispatcher())
    p = tmp_path / "run.jsonl"
    log.save(p)
    back = EventLog.load(p)
    assert back.lines() == log.lines()
    a, b = flat(compute_kpis(back)), flat(compute_kpis(log))
    assert a.keys() == b.keys()
    for k in a:                  # times are stored to the millisecond
        assert a[k] == pytest.approx(b[k], abs=1e-3, nan_ok=True), k


def test_no_fly_window_holds_every_take_off():
    log, _ = _run(GreedyDispatcher(), no_fly_windows=[(10 * 3600.0, 12 * 3600.0)])
    offs = [e.t for e in log.of_type(EventType.TAKEOFF)]
    assert offs and not any(10 * 3600 <= t < 12 * 3600 for t in offs)


def test_more_aircraft_never_slows_urgent_service():
    k1 = compute_kpis(_run(GreedyDispatcher(), fleet=1)[0])
    k3 = compute_kpis(_run(GreedyDispatcher(), fleet=3)[0])
    assert (k3["by_urgency"]["urgent"]["response_p95_min"]
            <= k1["by_urgency"]["urgent"]["response_p95_min"] + 1e-9)


def test_order_records_and_summary():
    log, orders = _run(GreedyDispatcher())
    rec = order_records(log)
    assert len(rec) == len(orders)
    assert all(r["response_s"] is None or r["response_s"] >= 0 for r in rec)
    s = summarise([compute_kpis(log), compute_kpis(log)])
    m = s["all.on_time_share"]
    assert m["n"] == 2 and m["ci95"] == pytest.approx(0.0)


def test_core_imports_stay_numpy_scipy_and_never_omniverse():
    """ROUND5 rule: the network layer is headless, numpy/scipy only, and
    nothing under raptor/ imports Omniverse (omni) or USD (pxr)."""
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "raptor"
    allowed_third_party = {"numpy", "scipy"}
    import sys
    stdlib = set(sys.stdlib_module_names)
    for py in root.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                top = n.split(".")[0]
                assert top not in ("omni", "pxr"), f"{py}: imports {n}"
                if "network" in py.parts:
                    assert top in stdlib | allowed_third_party | {"raptor"}, \
                        f"{py.relative_to(root.parent)}: imports {n}"


def test_orders_reroute_to_the_nearest_reachable_supplier():
    from raptor.network.demand import route_order
    fac, _ = toy_world()
    by = {f.id: f for f in fac}
    # West centres take medicine from the west hospital...
    assert route_order("medication", by["cw0"], fac) == ("hw", "cw0")
    # ...unless that leg cannot be flown; then the next nearest one.
    blocked = lambda a, b: not (a == "hw" and b == "cw0")
    assert route_order("medication", by["cw0"], fac, blocked) == ("hm", "cw0")
    # Nothing reachable: keep the nearest, so the order fails visibly.
    assert route_order("medication", by["cw0"], fac, lambda a, b: False) == ("hw", "cw0")
