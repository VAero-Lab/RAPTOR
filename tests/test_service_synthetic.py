"""Product 5 synthetic emulation inputs (spec §6, §9 tests)."""

import pytest

pytest.importorskip("pydantic")   # the service extra; the core suite runs without it

import copy

import numpy as np

from raptor_service import orders as gen
from raptor_service import synthetic as syn
from raptor_service.schemas import ScenarioRequest

from _service_world import toy_world
from raptor.network.leg_table import estimated_leg_table


@pytest.fixture(scope="module")
def priors():
    return syn.load_priors()


def test_every_consistency_rule_holds_over_1000_draws(priors):
    bad = {}
    for s in range(1000):
        for p in syn.check(syn.draw(s, priors)):
            bad[p] = bad.get(p, 0) + 1
    assert bad == {}


def test_draws_are_seeded_and_labelled(priors):
    a, b, c = syn.draw(3, priors), syn.draw(3, priors), syn.draw(4, priors)
    assert a.to_dict() == b.to_dict()
    assert a.to_dict() != c.to_dict()
    for k, v in a.values.items():
        assert v.origin in ("researched", "synthetic", "confirmed"), k
        if v.origin == "synthetic" and "dist" in priors[k.split(".")[0]].get(k.split(".")[1], {}):
            assert v.seed == 3
    assert "ground_ops.swap_s" in a.synthetic_keys()


def test_researched_and_confirmed_values_are_never_overwritten(priors):
    pri = copy.deepcopy(priors)
    # A researched value that breaks a rule is kept (and reported) ...
    pri["ground_ops"]["pad_occupancy_s"] = {"value": 400.0, "origin": "researched",
                                            "sources": ["x"]}
    for s in range(50):
        d = syn.draw(s, pri)
        assert d["ground_ops.pad_occupancy_s"] == 400.0
        assert d.origin("ground_ops.pad_occupancy_s") == "researched"
        # ... and the synthetic side is the one adjusted.
        assert d["separation.time_buffer_s"] >= 400.0
    # Confirmed beats both.
    for s in range(50):
        d = syn.draw(s, pri, confirmed={"ground_ops.pad_occupancy_s": 45.0,
                                        "reliability.cycle_life_to_80pct": 800})
        assert d["ground_ops.pad_occupancy_s"] == 45.0
        assert d.origin("ground_ops.pad_occupancy_s") == "confirmed"
        assert d["reliability.cycle_life_to_80pct"] == 800
    # Researched entries in the shipped priors come through verbatim.
    d = syn.draw(0, priors)
    assert d["weather.wind_mean_ms"] == priors["weather"]["wind_mean_ms"]["value"]
    assert d.origin("weather.wind_mean_ms") == "researched"


def test_confirming_a_value_does_not_shift_the_other_draws(priors):
    a = syn.draw(5, priors)
    b = syn.draw(5, priors, confirmed={"separation.horizontal_m": 80.0})
    assert a["separation.vertical_m"] == b["separation.vertical_m"]
    assert a["ground_ops.swap_s"] == b["ground_ops.swap_s"]


def test_rain_windows_favour_the_afternoon_and_stay_in_the_day(priors):
    hours = np.zeros(24)
    for s in range(200):
        inp = syn.draw(s, priors)
        for a, b in inp.rain_windows(1.0, s):
            assert 0 <= a < b <= 86400
            for h in range(int(a // 3600), int(np.ceil(b / 3600))):
                hours[h % 24] += 1
    pk = priors["weather"]["rain_peak_hours"]["value"]
    assert hours[int(pk[0]):int(pk[1])].mean() > 2 * hours[8:12].mean()


def test_catalogue_rules_on_generated_orders(priors):
    fac, zones = toy_world()
    legs = estimated_leg_table(fac)
    by = {f.id: f for f in fac}
    from raptor.network.demand import DemandAssumptions
    scen = ScenarioRequest(seed=1, use_catalogue=True, demand_multiplier=20.0)
    orders, dm = gen.generate(fac, legs, scen, priors, DemandAssumptions(), zones)
    assert len(orders) > 200
    cat = syn.catalogue(priors)
    kinds = set()
    for o in orders:
        items = [t[5:] for t in o.tags if t.startswith("item:")]
        assert len(items) == 1
        it = cat[items[0]]
        kinds.add(it["id"])
        assert it["order_type"] == o.order_type
        assert 0 < o.payload_kg <= dm.A.max_payload_kg + 1e-9
        if it["cold_chain"]:
            assert "cold_chain" in o.tags
            assert o.deadline_s <= o.t_created + 3600 * it["max_transport_h"] + 1e-6
        if o.order_type == "blood_product":
            assert by[o.pickup_id].has_blood_bank
        if o.order_type == "lab_sample":
            assert by[o.dropoff_id].has_clinical_lab
    assert len(kinds) >= 5


def test_arbitrary_points_respect_dem_and_prohibited_zones():
    fac, zones = toy_world()
    inside = lambda lat, lon: lon < -78.40           # noqa: E731
    prohibited = lambda lat, lon: lat > -0.199       # noqa: E731
    pts = gen.arbitrary_points(60, 3, zones, inside, prohibited)
    assert len(pts) == 60
    assert all(inside(*p) and not prohibited(*p) for p in pts)
    assert pts == gen.arbitrary_points(60, 3, zones, inside, prohibited)
