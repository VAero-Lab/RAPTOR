"""Shared fixtures for the Product 5 service tests: the Product 4 toy
world (two clusters 40 km apart) with straight-line legs, a flat fake
terrain, and a fake planner for async jobs. Fast: no DEM, no optimiser."""

from __future__ import annotations

import copy
from types import SimpleNamespace

from raptor.network.leg_table import estimated_leg_table
from raptor.network.location import NetworkDesign

from test_network_core import lab_only, toy_world  # noqa: F401  (re-exported)

FLAT = SimpleNamespace(elevation=lambda lat, lon: 2800.0)


def toy_design(fleet=2) -> NetworkDesign:
    return NetworkDesign(
        open_bases=["hw", "he"],
        assignment={"cw0": "hw", "cw1": "hw", "cw2": "hw", "hm": "hw",
                    "ce0": "he", "ce1": "he", "ce2": "he"},
        fleet={"hw": fleet, "he": fleet}, coverage_by_urgency={},
        expected_utilisation={}, expected_energy_wh_per_day=0.0,
        expected_orders_per_day=0.0, objective="test")


def toy_engine(fleet=2, jobs=None, rate=0.5):
    from raptor_service.engine import Engine
    fac, zones = toy_world()
    legs = estimated_leg_table(fac)
    return Engine(fac, legs, toy_design(fleet), legs_label="toy", dem=FLAT,
                  airspace=SimpleNamespace(active_zones=lambda: []),
                  jobs=jobs, assumptions=lab_only(rate=rate), zones=zones)


def fake_planner(scale_time=0.9, scale_energy=1.1):
    """A 'planner' that returns the estimate rescaled, in the
    ``_plan_pair`` result format, so a job visibly changes the entry."""
    def plan(a, b):
        from raptor.network.leg_table import LegTable, add_estimated_pair
        t = LegTable({"vehicle_id": "va23", "ceiling_m": 150.0, "agl_enforced": False,
                      "payload_classes": [0.0, 1.0, 2.0, 2.5],
                      "wind_cases": ["calm"], "usable_wh": 836.0})
        ref = add_estimated_pair(t, a, b)
        g = copy.deepcopy(t.geometries[ref])
        g.source = "optimized"
        g.time_s *= scale_time
        for w in g.waypoints:
            w[4] *= scale_time
        out = {"from_id": a["id"], "to_id": b["id"], "leg_ref": ref,
               "geometry": g.to_dict(), "entries": {}}
        for k, e in t.entries.items():
            p, w = k.split("|")[2], k.split("|")[4]
            d = e.to_dict()
            d.update(source="optimized", time_s=e.time_s * scale_time,
                     energy_wh=e.energy_wh * scale_energy,
                     soc_used=e.soc_used * scale_energy, compliance_level="compliant",
                     notes=["fake planner (test)"])
            out["entries"][f"{float(p):g}|{w}"] = d
        return out
    return plan
