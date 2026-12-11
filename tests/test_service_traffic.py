"""Product 5 traffic model: 4D reservations, deconfliction, pads."""

import pytest

pytest.importorskip("pydantic")   # the service extra; the core suite runs without it

from types import SimpleNamespace

import numpy as np

from raptor.network.events import EventType
from raptor_service.schemas import ScenarioRequest
from raptor_service.traffic import (TempZone, TrafficManager, TrafficParams,
                                    min_separation, smallest_free)

from _service_world import toy_engine

LAT0, LON0 = -0.20, -78.50


def leg(a, b, alt=2900.0, agl=100.0, t=600.0, ref="x"):
    """A straight leg between two (lat, lon) points at a fixed altitude."""
    wp = [[a[0], a[1], alt - agl, 0.0, 0.0, "VTOL_ASCEND"],
          [a[0], a[1], alt, agl, 30.0, "FW_CRUISE"],
          [b[0], b[1], alt, agl, t - 30.0, "VTOL_DESCEND"],
          [b[0], b[1], alt - agl, 0.0, t, "END"]]
    g = SimpleNamespace(waypoints=wp, leg_ref=ref, time_s=t)
    return SimpleNamespace(leg_ref=ref), g


def test_interval_search():
    assert smallest_free([], 0, 10) == 0
    assert smallest_free([(-5, 3)], 0, 10) == 3
    assert smallest_free([(-5, 3), (2, 6), (8, 9)], 0, 10) == 6
    assert smallest_free([(-5, 20)], 0, 10) is None
    assert smallest_free([(1, 2)], 0, 10) == 0


def test_crossing_legs_are_deconflicted_by_a_departure_delay():
    tm = TrafficManager(TrafficParams(), (LAT0, LON0))
    e1, g1 = leg((-0.20, -78.55), (-0.20, -78.45), ref="ew")
    e2, g2 = leg((-0.25, -78.50), (-0.15, -78.50), ref="ns")
    c1 = tm.request("A", e1, g1, 1000.0, 600.0)
    assert c1.delay_s == 0 and c1.conflicts == 0
    c2 = tm.request("B", e2, g2, 1000.0, 600.0)          # same time: they cross
    assert c2.conflicts == 1 and c2.delay_s > 0 and c2.alt_offset_m == 0
    r1, r2 = (next(r for r in tm.reservations if r.owner == o) for o in "AB")
    assert min_separation(r1, r2, tm.p.time_buffer_s)["violations"] == 0
    # Without the delay they would have conflicted.
    ts, xyz = tm.samples(g2.waypoints, 1000.0, 600.0)
    r2.ts = ts
    assert min_separation(r1, r2, tm.p.time_buffer_s)["violations"] > 0


def test_altitude_change_when_no_delay_inside_the_limit_works():
    tm = TrafficManager(TrafficParams(max_delay_s=60.0, altitude_layers_m=(30.0,)),
                        (LAT0, LON0))
    e, g = leg((-0.20, -78.55), (-0.20, -78.45), ref="a")
    tm.request("A", e, g, 0.0, 600.0)
    eb, gb = leg((-0.20, -78.45), (-0.20, -78.55), ref="b")   # head-on, same level
    c = tm.request("B", eb, gb, 100.0, 600.0)
    assert c.delay_s == 0 and c.alt_offset_m == 30.0
    assert tm.metrics["altitude_changes"] == 1
    r1, r2 = tm.reservations
    assert min_separation(r1, r2, tm.p.time_buffer_s)["violations"] == 0


def test_altitude_layer_must_stay_in_the_corridor_band():
    tm = TrafficManager(TrafficParams(max_delay_s=60.0, altitude_layers_m=(60.0,),
                                      agl_band_m=(60.0, 150.0)), (LAT0, LON0))
    e, g = leg((-0.20, -78.55), (-0.20, -78.45), agl=100.0)
    tm.request("A", e, g, 0.0, 600.0)
    eb, gb = leg((-0.20, -78.45), (-0.20, -78.55), agl=100.0)
    c = tm.request("B", eb, gb, 100.0, 600.0)        # +60 m -> 160 m AGL: refused
    assert c.alt_offset_m == 0 and c.reroute_requested and c.delay_s > 60.0


def test_altitude_first_strategy_prefers_a_level_change():
    tm = TrafficManager(TrafficParams(strategy="altitude_first"), (LAT0, LON0))
    e, g = leg((-0.20, -78.55), (-0.20, -78.45))
    tm.request("A", e, g, 0.0, 600.0)
    eb, gb = leg((-0.20, -78.45), (-0.20, -78.55))
    c = tm.request("B", eb, gb, 100.0, 600.0)
    assert c.delay_s == 0 and c.alt_offset_m != 0


def test_temporary_zone_holds_a_crossing_leg_until_it_expires():
    tm = TrafficManager(TrafficParams(max_delay_s=3600.0), (LAT0, LON0))
    tm.add_zone(TempZone(-0.20, -78.50, 800.0, 0.0, 1500.0))
    e, g = leg((-0.20, -78.55), (-0.20, -78.45))
    c = tm.request("A", e, g, 500.0, 600.0)
    assert c.delay_s > 0 and c.zone_hold
    r = tm.reservations[0]
    zx, zy = tm.local(-0.20, -78.50)
    inside = np.hypot(r.xyz[:, 0] - zx, r.xyz[:, 1] - zy) < 800.0
    assert r.ts[inside].min() >= 1500.0 - 1e-6


def test_background_traffic_is_never_moved():
    tm = TrafficManager(TrafficParams(), (LAT0, LON0))
    e, g = leg((-0.20, -78.55), (-0.20, -78.45))
    bg = tm.reserve_background("heli", g.waypoints, 0.0, 600.0, 300.0, 60.0)
    t0 = bg.t0
    c = tm.request("A", e, g, 0.0, 600.0)
    assert c.delay_s > 0 and bg.t0 == t0


def _pad_occupancy_ok(log, facilities, bases):
    """At every non-base facility, aircraft on the ground (landing to the
    next take-off from it) never exceed its pads."""
    on = {}
    for e in log.events:
        if e.facility_id in bases or not e.aircraft_id:
            continue
        if e.type == EventType.LANDING.value:
            on.setdefault(e.facility_id, []).append((e.t, +1))
        elif e.type == EventType.TAKEOFF.value:
            on.setdefault(e.facility_id, []).append((e.t, -1))
    worst = {}
    for fid, ev in on.items():
        n = m = 0
        for t, d in sorted(ev, key=lambda x: (x[0], x[1])):
            n += d
            m = max(m, n)
        worst[fid] = m
    caps = {f.id: max(int(f.n_pads or 0), 1) for f in facilities}
    return all(worst[f] <= caps.get(f, 1) for f in worst), worst


@pytest.mark.parametrize("pads", [1, 2])
def test_pad_capacity_is_never_exceeded_under_traffic_holds(pads):
    eng = toy_engine(fleet=4, rate=3.0)
    for f in eng.facilities:
        f.n_pads = pads
    eng.load_scenario(ScenarioRequest(seed=2, duration_s=6 * 3600,
                                      dispatcher="batching"))
    log = eng.finish()
    tm = eng.traffic_metrics()
    assert tm["holds"] > 0                      # the case is actually exercised
    ok, worst = _pad_occupancy_ok(log, eng.facilities, set(eng.design.open_bases))
    assert ok, worst
    if pads == 1:                               # and the pads do bind
        assert max(worst.values()) == 1
        assert any(e.data.get("in_air") for e in log.of_type(EventType.PAD_WAIT)
                   if e.facility_id not in eng.design.open_bases)
        assert any(e.data.get("on_pad") for e in log.of_type(EventType.TRAFFIC_HOLD))
