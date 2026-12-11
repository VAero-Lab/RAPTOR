"""
Export the data the CesiumJS viewer (``viewer/``) plays back.

    python -m scripts.export_viewer_bundle               # after run_network_scenarios
    python -m scripts.export_viewer_bundle --estimated
    python -m http.server 8000 -d viewer                 # then open localhost:8000

Writes ``viewer/data/``:

dem.bin / dem.json   Float32 terrain grid (row-major, south to north) for
                     the viewer's CustomHeightmapTerrainProvider.
bundle.json          facilities, airspace zones, network designs (sized,
                     p-median, per synthetic realization), leg geometries,
                     leg-table statistics per AGL ceiling, and a grid of
                     precomputed simulation runs the sliders select from:
                     scenario x demand multiplier x fleet change on the
                     sized network, plus each p-median network under its
                     scenario's baseline demand.

Each run keeps the KPIs (replication mean) and, for replication 0, the
flights (take-off, leg, time scale), deliveries and no-fly windows — the
viewer animates aircraft along the optimised leg geometry.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from raptor.network.demand import DAY_S                         # noqa: E402
from raptor.network.dispatch import OpsParams                   # noqa: E402
from raptor.network.events import EventType                     # noqa: E402
from raptor.network.facilities import load_realization          # noqa: E402
from raptor.network.kpis import compute_kpis, flat, summarise   # noqa: E402
from raptor.network.leg_table import LegKey, LegTable           # noqa: E402
from raptor.network.location import NetworkDesign               # noqa: E402
from raptor.network.medical_scenarios import scenarios          # noqa: E402

from scripts.run_network_scenarios import (OUT, jsonable, load_legs,  # noqa: E402
                                           simulate)

VIEWER = REPO / "viewer" / "data"
DEMAND_GRID = (0.5, 1.0, 1.5, 2.0)
FLEET_GRID = (-2, -1, 0, 1, 2)
URG = ("emergency", "urgent", "routine")
KPI_KEYS = ("emergency.on_time_share", "urgent.on_time_share", "routine.on_time_share",
            "all.on_time_share", "emergency.response_p95_min", "urgent.response_p95_min",
            "routine.response_p95_min", "utilisation_mean", "queue_mean", "queue_max",
            "energy_wh_per_delivery", "orders_per_day", "flights", "unserved_share")


def export_dem(stride: int = 3) -> dict:
    from raptor.dem import DEMInterface, find_dem
    dem = DEMInterface(find_dem())
    z = np.asarray(dem.elev_grid, np.float32)[::stride, ::stride]
    lat = np.asarray(dem.lat_1d)[::stride]
    lon = np.asarray(dem.lon_1d)[::stride]
    if lat[0] > lat[-1]:                   # store south -> north
        z, lat = z[::-1], lat[::-1]
    z = np.where(np.isfinite(z), z, np.nanmedian(z)).astype("<f4")
    VIEWER.mkdir(parents=True, exist_ok=True)
    (VIEWER / "dem.bin").write_bytes(z.tobytes())
    meta = {"nx": int(z.shape[1]), "ny": int(z.shape[0]),
            "lat0": float(lat[0]), "lat1": float(lat[-1]),
            "lon0": float(lon[0]), "lon1": float(lon[-1]),
            "min": float(z.min()), "max": float(z.max()),
            "note": "heights AMSL, treated as ellipsoidal (as in raptor.network.geo)"}
    (VIEWER / "dem.json").write_text(json.dumps(meta))
    return meta


def export_zones() -> list:
    from raptor.airspace import CircularZone, build_airspace
    from raptor.dem import DEMInterface, find_dem
    air = build_airspace(DEMInterface(find_dem()))
    out = []
    for z in air.zones:
        g = z.geometry
        if g is None:
            continue
        if isinstance(g, CircularZone):
            r = g.radius_m
            ring = [[g.center_lon + r / (111320 * math.cos(math.radians(g.center_lat)))
                     * math.cos(a), g.center_lat + r / 110574 * math.sin(a)]
                    for a in np.linspace(0, 2 * math.pi, 49)]
        else:
            ring = [[lo, la] for la, lo in g.vertices]
        out.append({"id": z.zone_id, "type": z.zone_type.value,
                    "permission": getattr(z.permission, "value", str(z.permission)),
                    "floor": z.altitude_floor_m, "ceiling": min(z.altitude_ceiling_m, 6000),
                    "agl": z.is_agl, "ring": [[round(a, 5), round(b, 5)] for a, b in ring],
                    "description": z.description[:120]})
    return out


def compact_log(log, ac_index, leg_index, fac_index) -> dict:
    fl, dl, cr = [], [], []
    for e in log.events:
        if e.type == EventType.TAKEOFF.value and e.leg_ref:
            li = leg_index.setdefault(e.leg_ref, len(leg_index))
            fl.append([round(e.t, 1), ac_index.setdefault(e.aircraft_id, len(ac_index)),
                       li, round(e.data.get("eta_s", e.t) - e.t, 1)])
        elif e.type == EventType.DELIVERED.value:
            dl.append([round(e.t, 1), fac_index.get(e.facility_id, -1),
                       URG.index(e.data.get("urgency", "routine")),
                       1 if e.data.get("on_time") else 0,
                       round(e.data.get("response_s", 0) / 60, 1)])
        elif e.type == EventType.ORDER_CREATED.value:
            cr.append([round(e.t, 1), fac_index.get(e.facility_id, -1),
                       URG.index(e.data.get("urgency", "routine"))])
    nofly = []
    t0 = None
    for e in log.events:
        if e.type == EventType.GROUNDED.value:
            t0 = e.t
        elif e.type == EventType.UNGROUNDED.value and t0 is not None:
            nofly.append([round(t0), round(e.t)]); t0 = None
    return {"flights": fl, "deliveries": dl, "created": cr, "nofly": nofly}


def run_point(fac, legs, design, sc, disp, ops, reps, idx):
    dm = sc.demand(fac, legs=legs)
    ks, rep0 = [], None
    for r in range(reps):
        orders = dm.sample(0, sc.days * DAY_S, seed=r)
        log = simulate(fac, legs, design, orders, disp, ops, sc.days, r, sc.weather)
        ks.append(compute_kpis(log, sc.focus_window_s) if sc.focus_window_s else compute_kpis(log))
        if r == 0:
            rep0 = compact_log(log, *idx)
    s = summarise(ks)
    return {"kpis": {k: s.get(k, {}).get("mean") for k in KPI_KEYS}, "replay": rep0}


def leg_stats(path: Path) -> dict:
    t = LegTable.load(path)
    d = max(t.payload_classes)
    ent = [e for k, e in t.entries.items()
           if (lambda K: K.payload_kg == d and K.wind_case == "calm")(LegKey.parse(k))]
    flown = [e for e in ent if e.source != "screened_out"]
    return {"ceiling_m": t.ceiling_m, "enforced": bool(t.meta.get("agl_enforced")),
            "legs": len(ent), "flyable": int(sum(e.feasible for e in ent)),
            "needs_waiver": int(sum(e.waiver_m > 0 for e in flown)),
            "unsafe": int(sum(not e.safe for e in flown)),
            "mean_energy_wh": float(np.nanmean([e.energy_wh for e in ent if e.feasible] or [np.nan])),
            "file": path.name}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimated", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-days", type=float, default=3.0,
                    help="cap multi-day scenarios (C) in the grid to keep the bundle small")
    args = ap.parse_args(argv)
    t0 = time.time()
    res = json.loads((OUT / ("results_estimated.json" if args.estimated
                             else "results.json")).read_text())
    fac, meta = load_realization(0)
    legs, src = load_legs(fac, args.estimated)
    ops = OpsParams()
    sized = NetworkDesign.from_dict(res["design"]["sized"])
    fac_ids = [f.id for f in fac if f.in_dem]
    fac_index = {f: i for i, f in enumerate(fac_ids)}
    ac_index, leg_index = {}, {}
    idx = (ac_index, leg_index, fac_index)

    dem_meta = export_dem()
    print(f"dem {dem_meta['nx']}x{dem_meta['ny']}")
    zones = export_zones()

    # ── precomputed slider grid ───────────────────────────────────────
    from dataclasses import replace
    grid = {}
    scs = scenarios()
    for key, sc in scs.items():
        sc = replace(sc, days=min(sc.days, args.max_days))
        if key == "C":                     # keep the surge inside the window
            sc.surges[0].t_end_s = min(sc.surges[0].t_end_s, sc.days * DAY_S)
        disp = sc.dispatchers[0]
        for m in DEMAND_GRID:
            scm = replace(sc, assumptions=sc.assumptions.scaled(m))
            for df in FLEET_GRID:
                fl = {b: max(1, n + df) for b, n in sized.fleet.items()}
                d = NetworkDesign.from_dict({**sized.to_dict(), "fleet": fl})
                grid[f"{key}|{m:g}|{df}"] = run_point(fac, legs, d, scm, disp, ops,
                                                      args.reps, idx)
        for row in res.get("p_median", []):
            if "assignment" not in row:
                continue
            d = NetworkDesign.from_dict({**sized.to_dict(), "open_bases": row["bases"],
                                         "fleet": row["fleet"],
                                         "assignment": row["assignment"]})
            grid[f"{key}|p{row['p']}"] = run_point(fac, legs, d, sc, disp, ops,
                                                   args.reps, idx)
        print(f"  grid {key}: {time.time() - t0:.0f}s")

    # ── leg geometries used by any replay or design ───────────────────
    for row in [sized.to_dict()] + res.get("p_median", []):
        for f, b in row.get("assignment", {}).items():
            if f != b:
                leg_index.setdefault(f"{b}>{f}@{legs.vehicle_id}/{legs.ceiling_m:g}",
                                     len(leg_index))
    byf = {f.id: f for f in fac}
    geo = []
    for ref, i in sorted(leg_index.items(), key=lambda kv: kv[1]):
        g = legs.geometry(ref)
        a, b = ref.split("@")[0].split(">")
        if g is not None and g.waypoints:
            w = np.asarray([r[:5] for r in g.waypoints], float)
            keep = np.unique(np.r_[np.linspace(0, len(w) - 1, min(len(w), 60)).astype(int)])
            pts = [[round(w[k, 1], 5), round(w[k, 0], 5), round(w[k, 2], 1),
                    round(w[k, 4], 1), round(w[k, 3], 1)] for k in keep]
        else:                               # estimated: straight line at 120 m AGL
            fa, fb = byf[a], byf[b]
            e = legs.leg(a, b)
            T = e.time_s if e else 600.0
            pts = [[fa.lon, fa.lat, fa.ground_elev, 0.0, 0.0],
                   [fa.lon, fa.lat, fa.ground_elev + 120, 60.0, 120.0],
                   [fb.lon, fb.lat, fb.ground_elev + 120, T - 60, 120.0],
                   [fb.lon, fb.lat, fb.ground_elev, T, 0.0]]
        e = legs.leg(a, b)
        geo.append({"ref": ref, "from": a, "to": b, "pts": pts,
                    "feasible": bool(e.feasible) if e else None,
                    "waiver_m": e.waiver_m if e else None,
                    "max_agl_m": e.max_agl_m if e else None,
                    "energy_wh": e.energy_wh if e else None})

    ceilings = [leg_stats(p) for p in sorted(OUT.glob("leg_table_*.json"))
                if not p.name.endswith(".report.json")]

    rec = lambda f: {"id": f.id, "name": f.name, "lat": f.lat, "lon": f.lon,
                     "elev": f.ground_elev, "level": f.care_level, "typology": f.typology,
                     "base_ok": bool(f.can_host_base), "pads": f.n_pads,
                     "hours": f.operating_hours, "blood": bool(f.has_blood_bank),
                     "lab": bool(f.has_clinical_lab),
                     "synthetic": sorted(k for k, p in f.provenance.items()
                                         if p.origin == "synthetic")}
    bundle = {
        "generated": time.strftime("%Y-%m-%d %H:%M"), "legs_source": src,
        "facilities_label": meta["label"], "epoch": "2026-03-02T00:00:00-05:00",
        "dem": dem_meta, "facilities": [rec(f) for f in fac if f.in_dem],
        "fac_ids": fac_ids, "aircraft": sorted(ac_index, key=ac_index.get),
        "zones": zones, "legs": geo, "ceilings": ceilings,
        "design": sized.to_dict(),
        "p_designs": [{k: r.get(k) for k in ("p", "bases", "fleet", "assignment",
                                             "coverage_emergency", "coverage_urgent",
                                             "coverage_routine", "aircraft")}
                      for r in res.get("p_median", [])],
        "realizations": res.get("robustness", {}),
        "scenarios": {k: {**s.describe(), "days_in_grid": min(s.days, args.max_days)}
                      for k, s in scs.items()},
        "grid_axes": {"demand": DEMAND_GRID, "fleet": FLEET_GRID,
                      "p": [r["p"] for r in res.get("p_median", [])]},
        "grid": grid,
    }
    p = VIEWER / "bundle.json"
    p.write_text(json.dumps(jsonable(bundle), separators=(",", ":")))
    print(f"wrote {p.relative_to(REPO)} ({p.stat().st_size / 1e6:.1f} MB, "
          f"{len(grid)} runs, {len(geo)} legs, {time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
