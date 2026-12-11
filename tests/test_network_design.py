"""
Location model (MILP) on a toy district with a known optimum, the
NetworkDesign contract, and the leg-table cache.
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from raptor.network.demand import DemandModel, DemandZone
from raptor.network.leg_table import (LegEntry, LegKey, LegTable,
                                      LegTableConfig, _pair_hash,
                                      estimated_leg_table, facility_records)
from raptor.network.location import (LocationModel, NetworkDesign, p_sweep,
                                     solve)

from test_network_core import lab_only, toy_world


def test_solve_finds_the_knapsack_optimum():
    # max 5a + 4b + 3c  s.t.  2a + 3b + c <= 5,  a, b, c binary  -> a = b = 1
    x, obj, _ = solve(c=[-5, -4, -3], A_ub=np.array([[2, 3, 1]]), b_ub=np.array([5]),
                      ub=np.ones(3), integrality=np.ones(3))
    assert np.round(x).tolist() == [1, 1, 0]
    assert obj == pytest.approx(-9)


@pytest.fixture(scope="module")
def model():
    fac, zones = toy_world()
    # The west cluster is twice as populous, so one base goes west.
    zones = [replace(z, population=z.population * (2 if z.lon < -78.5 else 1))
             for z in zones]
    # A 15-minute urgent target: a base must sit inside its cluster.
    dm = DemandModel(fac, zones, lab_only(urgent_target_s=900.0))
    return LocationModel(fac, dm, estimated_leg_table(fac),
                         candidates=["hw", "hm", "he"])


def test_middle_base_cannot_meet_the_target(model):
    i = next(k for k, it in enumerate(model.items) if it.requester_id == "cw0")
    assert not model.M[(i, "hm")].feasible
    assert model.M[(i, "hw")].feasible
    assert "response" in model.M[(i, "hm")].reason


def test_min_cost_opens_one_base_per_cluster(model):
    d = model.min_cost()
    assert d.open_bases == ["he", "hw"]
    assert d.coverage_by_urgency["urgent"] == pytest.approx(1.0)
    assert all(d.assignment[f"cw{k}"] == "hw" and d.assignment[f"ce{k}"] == "he"
               for k in range(3))
    assert d.total_aircraft >= 2


def test_one_base_covers_the_larger_cluster(model):
    d = model.max_coverage(1)
    assert d.open_bases == ["hw"]
    assert d.coverage_by_urgency["urgent"] == pytest.approx(2 / 3, abs=0.02)


def test_p_sweep_coverage_is_monotone(model):
    rows = p_sweep(model, 3)
    cov = [r["coverage_urgent"] for r in rows]
    assert cov == sorted(cov) and cov[-1] == pytest.approx(1.0)


def test_network_design_contract(model, tmp_path):
    d = model.min_cost()
    p = tmp_path / "design.json"
    d.to_json(p)
    back = NetworkDesign.from_dict(json.loads(p.read_text()))
    assert back == d and back.schema_version == "1.0"
    gj = d.to_geojson(model.fac)
    kinds = [f["properties"]["kind"] for f in gj["features"]]
    assert kinds.count("base") == 2 and kinds.count("assignment") == 6


# ═══════════════════════════════════════════════════════════════════════
# LEG TABLE
# ═══════════════════════════════════════════════════════════════════════

def test_leg_key_round_trip_and_payload_classes():
    k = LegKey("a", "b", 1.5, "va23", "calm", 150.0)
    assert LegKey.parse(k.s()) == k
    fac, _ = toy_world()
    t = estimated_leg_table(fac)
    assert t.payload_class(0.0) == 0.0
    assert t.payload_class(0.2) == 1.0          # rounds up
    assert t.payload_class(max(t.payload_classes)) == max(t.payload_classes)
    with pytest.raises(ValueError):
        t.payload_class(max(t.payload_classes) + 0.5)


def test_leg_table_save_load(tmp_path):
    fac, _ = toy_world()
    t = estimated_leg_table(fac)
    t.save(tmp_path / "t.json")
    b = LegTable.load(tmp_path / "t.json")
    assert b.entries.keys() == t.entries.keys()
    e1, e2 = t.leg("hw", "cw0", 1.0), b.leg("hw", "cw0", 1.0)
    assert e1.energy_wh == e2.energy_wh and e1.feasible == e2.feasible


def _fingerprint_or_skip(cfg):
    from raptor.network.leg_table import input_fingerprint
    try:
        return input_fingerprint(cfg)
    except FileNotFoundError:
        pytest.skip("no DEM in this checkout")


def test_pair_hash_tracks_settings_and_coordinates():
    cfg = LegTableConfig()
    fp = _fingerprint_or_skip(cfg)
    fac, _ = toy_world()
    a, b = facility_records(fac[:2])
    h = _pair_hash(fp, cfg, a, b)
    assert h == _pair_hash(fp, cfg, a, b)
    assert h != _pair_hash(fp, replace(cfg, maxiter=cfg.maxiter + 1), a, b)
    assert h != _pair_hash(fp, replace(cfg, ceiling_m=200.0), a, b)
    assert h != _pair_hash(fp, cfg, dict(a, lat=a["lat"] + 1e-4), b)
    assert h != _pair_hash(dict(fp, dem="other"), cfg, a, b)
    assert h != _pair_hash(fp, cfg, b, a)


def test_cached_pair_is_reused_without_planning(tmp_path):
    from raptor.network.leg_table import build_leg_table
    cfg = LegTableConfig(payload_classes=(2.5,), wind_cases=("calm",))
    fp = _fingerprint_or_skip(cfg)
    fac, _ = toy_world()
    a, b = facility_records(fac[:2])
    h = _pair_hash(fp, cfg, a, b)
    ref = f"{a['id']}>{b['id']}@va23/150"
    e = LegEntry(True, 123.0, 456.0, 7.8, 0.15, 0.85, "open", True, False, 0.0,
                 100.0, False, "optimized", ref)
    (tmp_path / f"{h}.json").write_text(json.dumps(
        {"hash": h, "leg_ref": ref, "from_id": a["id"], "to_id": b["id"],
         "entries": {"2.5|calm": e.to_dict()}, "geometry": None}))
    t, rep = build_leg_table([a, b], cfg, pairs=[(a["id"], b["id"])],
                             workers=1, cache_dir=tmp_path, progress=False)
    assert rep["cache_hits"] == 1 and rep["pairs"] == 1
    assert t.leg(a["id"], b["id"], 2.5).energy_wh == 123.0
