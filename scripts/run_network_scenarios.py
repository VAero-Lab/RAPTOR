"""
Product 4 study: network design, fleet sizing and the medical scenarios.

    python -m scripts.run_network_scenarios                  # full study
    python -m scripts.run_network_scenarios --estimated      # no leg table yet
    python -m scripts.run_network_scenarios --only B D --reps 5

Steps
-----
1. Network design on the baseline demand (all order types): min-cost
   MILP, p-median / p-center sweeps, cost-coverage Pareto front, and the
   robustness of the chosen bases over every synthetic realization.
2. Fleet sizing by simulation (greedy dispatcher, baseline demand).
3. Scenarios A-D (``raptor.network.medical_scenarios``) on the sized
   network: replications with fresh demand and weather per seed, KPIs
   with 95 % CIs, per-requester response for the rural map, event logs
   of the first replication for the Gantt chart and the viewer.
4. One-at-a-time sensitivity of scenario A/D headline KPIs (tornado).

Everything lands in ``out/network/`` (results.json, design*.json/geojson,
logs/*.jsonl). ``scripts/make_network_figures.py`` draws from there.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from raptor.network.demand import DAY_S, DemandModel               # noqa: E402
from raptor.network.dispatch import (BatchingDispatcher,           # noqa: E402
                                     GreedyDispatcher, OpsParams)
from raptor.network.facilities import (load_realization,           # noqa: E402
                                       n_realizations)
from raptor.network.kpis import (by_requester, compute_kpis, flat,  # noqa: E402
                                 order_records, summarise)
from raptor.network.leg_table import LegTable, estimated_leg_table  # noqa: E402
from raptor.network.location import (FleetTargets, LocationModel,   # noqa: E402
                                     NetworkDesign, p_sweep, pareto_front,
                                     size_fleet_by_simulation)
from raptor.network.medical_scenarios import (rural_facilities,     # noqa: E402
                                              scenarios)
from raptor.network.simulation import (NetworkConfig, SimConfig,    # noqa: E402
                                       Simulation)

OUT = REPO / "out" / "network"
LEG_TABLE = OUT / "leg_table_va23_150.json"
#: Log-normal model error on leg time and energy in the scenario runs.
LEG_NOISE = 0.05


def dispatcher(name: str):
    return {"greedy": GreedyDispatcher, "batching": BatchingDispatcher}[name]()


def batch_interval(name: str, ops: OpsParams):
    return ops.batch_interval_s if name == "batching" else None


def load_legs(fac, estimated: bool, path: Path = LEG_TABLE):
    if not estimated and path.exists():
        return LegTable.load(path), str(path.relative_to(REPO))
    if not estimated:
        print(f"! {path.relative_to(REPO)} missing: using estimated legs")
    return estimated_leg_table(fac), "estimated (straight line)"


def simulate(fac, legs, design: NetworkDesign, orders, disp: str,
             ops: OpsParams, days: float, seed: int, weather=None, label=""):
    nofly = weather.windows(days, seed) if weather else []
    net = NetworkConfig(design.open_bases, design.fleet, design.assignment)
    cfg = SimConfig(duration_s=days * DAY_S, seed=seed, leg_noise_sigma=LEG_NOISE,
                    no_fly_windows=nofly, batch_interval_s=batch_interval(disp, ops),
                    label=label)
    return Simulation(fac, legs, net, orders, dispatcher(disp), ops, cfg).run()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, NetworkDesign):
        return jsonable(x.to_dict())
    return x


# ═══════════════════════════════════════════════════════════════════════

def design_step(fac, legs, label, args, res):
    dm = DemandModel(fac, legs=legs)
    t = time.time()
    m = LocationModel(fac, dm, legs, synthetic_label=label)
    d = m.min_cost()
    print(f"design: {len(m.J)} candidates, {len(m.items)} demand items, "
          f"{len(m.items) - len(m.coverable)} uncoverable; min-cost "
          f"{d.open_bases} fleet {d.fleet} ({time.time() - t:.1f}s)")
    res["design"] = {"min_cost": d, "candidates": m.J,
                     "uncoverable_items": [m.items[i].key for i in range(len(m.items))
                                           if i not in m.coverable],
                     "expected_orders_per_day": dm.summary()["total_per_day"]}
    res["p_median"] = [{k: v for k, v in r.items() if k != "design"}
                       | {"energy_wh_per_day": r["design"].expected_energy_wh_per_day,
                          "utilisation": r["design"].expected_utilisation,
                          "fleet": r["design"].fleet,
                          "assignment": r["design"].assignment}
                       for r in p_sweep(m, args.p_max)]
    res["p_center"] = [{k: v for k, v in r.items() if k != "design"}
                       for r in p_sweep(m, args.p_max, center=True)]
    # The optimiser's own trade-off (before single-sourcing re-sizing).
    res["pareto"] = [{"eps": p.params["epsilon_coverage"],
                      "cost": p.params["milp"]["cost"],
                      "aircraft": p.params["milp"]["aircraft"],
                      "weighted_coverage": p.params["milp"]["weighted_coverage"],
                      "energy_wh_per_day": p.params["milp"]["energy_wh_per_day"],
                      "bases": p.open_bases,
                      "single_sourced": {"cost": p.cost_per_year,
                                         "aircraft": p.total_aircraft,
                                         "coverage": p.coverage_by_urgency}}
                     for p in pareto_front(m)]
    e = m.min_energy()
    res["design"]["min_energy"] = e
    # Robustness over synthetic realizations.
    counts, per_r = {}, []
    for r in range(n_realizations() if not args.quick else 3):
        fr, meta = load_realization(r)
        mr = LocationModel(fr, DemandModel(fr, legs=legs), legs, synthetic_label=meta["label"])
        dr = mr.min_cost()
        if dr is None:
            continue
        per_r.append({"realization": r, "bases": dr.open_bases,
                      "aircraft": dr.total_aircraft, "cost": dr.cost_per_year})
        for b in dr.open_bases:
            counts[b] = counts.get(b, 0) + 1
    res["robustness"] = {"n": len(per_r), "base_frequency": counts, "runs": per_r}
    print(f"robustness over {len(per_r)} realizations: {counts}")
    return d


def sizing_step(fac, legs, d, ops, args, res):
    t = time.time()
    sized, hist = size_fleet_by_simulation(
        d, fac, legs, DemandModel(fac, legs=legs), GreedyDispatcher, ops,
        FleetTargets(), replications=args.size_reps, seed=1000,
        sim_kw={"leg_noise_sigma": LEG_NOISE})
    print(f"fleet sizing: {d.fleet} -> {sized.fleet} "
          f"(targets met: {sized.params['targets_met']}, "
          f"{len(hist)} evaluations, {time.time() - t:.0f}s)")
    res["sizing"] = {"initial": d.fleet, "sized": sized.fleet,
                     "targets": asdict(FleetTargets()),
                     "targets_met": sized.params["targets_met"],
                     "unattainable_by_fleet": sized.params["targets_unattainable_by_fleet"],
                     "history": [{"fleet": h["fleet"], "ok": h["ok"],
                                  "util_by_base": h["util_by_base"],
                                  "kpis": {k: v for k, v in h["summary"].items()
                                           if k in ("emergency.response_p95_min",
                                                    "urgent.response_p95_min",
                                                    "routine.response_p95_min",
                                                    "all.on_time_share",
                                                    "utilisation_mean")}}
                                 for h in hist]}
    sized.to_json(OUT / "design.json")
    (OUT / "design.geojson").write_text(json.dumps(sized.to_geojson(fac), indent=1))
    return sized


def scenario_step(fac, legs, design, ops, args, res):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    res["scenarios"] = {}
    rural = rural_facilities(fac)
    for key, sc in scenarios().items():
        if args.only and key not in args.only:
            continue
        dm = sc.demand(fac, legs=legs)
        reps = args.reps or sc.replications
        entry = {"spec": sc.describe(), "expected": dm.summary(), "runs": {}}
        for disp in sc.dispatchers:
            t = time.time()
            kp, kp_focus, recs = [], [], []
            for r in range(reps):
                orders = dm.sample(0, sc.days * DAY_S, seed=r)
                log = simulate(fac, legs, design, orders, disp, ops, sc.days, r,
                               sc.weather, f"{key}/{disp}/rep{r}")
                k = compute_kpis(log)
                kp.append(k)
                if sc.focus_window_s:
                    kp_focus.append(compute_kpis(log, sc.focus_window_s))
                rr = order_records(log)
                for o in rr:
                    o["rep"] = r
                recs.extend(rr)
                if r == 0:
                    log.save(OUT / "logs" / f"{key}_{disp}.jsonl")
            run = {"summary": summarise(kp),
                   "per_rep": [flat(k) for k in kp],
                   "utilisation_by_base": {b: float(np.mean([k["utilisation_by_base"].get(b, 0)
                                                             for k in kp]))
                                           for b in design.open_bases},
                   "response_min": {u: [o["response_s"] / 60 for o in recs
                                        if o["urgency"] == u and o["response_s"] is not None]
                                    for u in ("emergency", "urgent", "routine")},
                   "by_requester": by_requester(recs),
                   "by_requester_emergency": by_requester(recs, "emergency"),
                   "failed": {o["id"] + f"@{o['rep']}": o.get("fail_reason", "")
                              for o in recs if o["failed"]}}
            if kp_focus:
                run["focus_summary"] = summarise(kp_focus)
            if key == "C":
                # Backlog over time (hourly, mean over replications).
                hrs = int(sc.days * 24)
                q = np.zeros(hrs)
                for o in recs:
                    a = o["t_assigned"] if o["t_assigned"] is not None else (
                        o["t_delivered"] or sc.days * DAY_S)
                    h0, h1 = int(o["t_created"] // 3600), int(min(a, sc.days * DAY_S - 1) // 3600)
                    q[h0:h1 + 1] += 1
                run["backlog_hourly"] = (q / reps).tolist()
                created = np.zeros(hrs)
                for o in recs:
                    created[min(int(o["t_created"] // 3600), hrs - 1)] += 1
                run["created_hourly"] = (created / reps).tolist()
                run["no_fly_windows_rep0"] = sc.weather.windows(sc.days, 0)
            entry["runs"][disp] = run
            s = run["summary"]
            g = lambda m: s.get(m, {}).get("mean", float("nan"))
            print(f"  {key} {disp:9s} x{reps}: {g('orders_per_day'):.0f}/day  "
                  f"on-time {g('all.on_time_share'):.3f}  "
                  f"emerg p95 {g('emergency.response_p95_min'):.1f}  "
                  f"urgent p95 {g('urgent.response_p95_min'):.1f}  "
                  f"routine p95 {g('routine.response_p95_min'):.1f} min  "
                  f"util {g('utilisation_mean'):.2f}  ({time.time() - t:.0f}s)")
        if key == "B":
            entry["rural_facilities"] = rural
        res["scenarios"][key] = entry


def sensitivity_step(fac, legs, design, ops, args, res):
    """One factor at a time around scenario A+blood/kit baseline (all
    order types, greedy), five replications each."""
    from raptor.network.demand import DemandAssumptions
    base_dm = DemandModel(fac, legs=legs)
    reps = args.sens_reps
    factors = {
        "demand x0.5 / x1.5": [("lo", {"dm": DemandModel(fac, assumptions=DemandAssumptions().scaled(0.5), legs=legs)}),
                               ("hi", {"dm": DemandModel(fac, assumptions=DemandAssumptions().scaled(1.5), legs=legs)})],
        "fleet -1 / +1 per base": [("lo", {"fleet": {b: max(n - 1, 1) for b, n in design.fleet.items()}}),
                                   ("hi", {"fleet": {b: n + 1 for b, n in design.fleet.items()}})],
        "battery: recharge / swap": [("lo", {"ops": replace(ops, battery_policy="recharge")}),
                                   ("hi", {"ops": replace(ops, battery_policy="swap")})],
        "chargers 1 / 3 per aircraft": [("lo", {"ops": replace(ops, chargers_per_aircraft=1.0)}),
                                        ("hi", {"ops": replace(ops, chargers_per_aircraft=3.0)})],
        "spare packs 1 / 5 per aircraft": [("lo", {"ops": replace(ops, packs_per_aircraft=1)}),
                                           ("hi", {"ops": replace(ops, packs_per_aircraft=5)})],
        "preflight x2 / x0.5": [("lo", {"ops": replace(ops, preflight_s=ops.preflight_s * 2,
                                                       preflight_emergency_s=ops.preflight_emergency_s * 2)}),
                                ("hi", {"ops": replace(ops, preflight_s=ops.preflight_s * 0.5,
                                                       preflight_emergency_s=ops.preflight_emergency_s * 0.5)})],
        "leg error 0 / 15 %": [("lo", {"noise": 0.0}), ("hi", {"noise": 0.15})],
    }

    def run(dm=base_dm, fleet=None, ops_=ops, noise=LEG_NOISE):
        d = NetworkDesign.from_dict({**design.to_dict(), "fleet": fleet or design.fleet})
        ks = []
        for r in range(reps):
            orders = dm.sample(0, DAY_S, seed=500 + r)
            net = NetworkConfig(d.open_bases, d.fleet, d.assignment)
            log = Simulation(fac, legs, net, orders, GreedyDispatcher(), ops_,
                             SimConfig(seed=500 + r, leg_noise_sigma=noise)).run()
            ks.append(compute_kpis(log))
        s = summarise(ks)
        return {m: s.get(m, {}).get("mean") for m in
                ("emergency.response_p95_min", "urgent.response_p95_min",
                 "routine.response_p95_min", "all.on_time_share",
                 "utilisation_mean", "energy_wh_per_delivery")}

    t = time.time()
    out = {"baseline": run(), "factors": {}}
    for name, sides in factors.items():
        out["factors"][name] = {}
        for side, kw in sides:
            kw = dict(kw)
            out["factors"][name][side] = run(dm=kw.get("dm", base_dm),
                                             fleet=kw.get("fleet"),
                                             ops_=kw.get("ops", ops),
                                             noise=kw.get("noise", LEG_NOISE))
    res["sensitivity"] = out
    print(f"sensitivity: {len(factors)} factors x 2 ({time.time() - t:.0f}s)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimated", action="store_true",
                    help="straight-line legs instead of the optimised table")
    ap.add_argument("--leg-table", type=Path, default=LEG_TABLE)
    ap.add_argument("--realization", type=int, default=0)
    ap.add_argument("--only", nargs="*", help="scenario keys to run (A B C D)")
    ap.add_argument("--reps", type=int, default=None,
                    help="override every scenario's replications")
    ap.add_argument("--p-max", type=int, default=8)
    ap.add_argument("--size-reps", type=int, default=5)
    ap.add_argument("--sens-reps", type=int, default=5)
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="3 realizations for robustness, 2 reps everywhere")
    args = ap.parse_args(argv)
    if args.quick:
        args.reps = args.reps or 2
        args.size_reps = 2
        args.sens_reps = 2

    OUT.mkdir(parents=True, exist_ok=True)
    fac, meta = load_realization(args.realization)
    legs, legs_src = load_legs(fac, args.estimated, args.leg_table)
    ops = OpsParams()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"),
           "facilities": meta["label"], "legs": legs_src,
           "leg_meta": {k: legs.meta.get(k) for k in
                        ("vehicle_id", "ceiling_m", "agl_enforced", "build_report")},
           "ops": asdict(ops), "leg_noise_sigma": LEG_NOISE}
    t0 = time.time()
    d = design_step(fac, legs, meta["label"], args, res)
    sized = sizing_step(fac, legs, d, ops, args, res)
    res["design"]["sized"] = sized
    scenario_step(fac, legs, sized, ops, args, res)
    if not args.no_sensitivity:
        sensitivity_step(fac, legs, sized, ops, args, res)
    res["wall_time_s"] = round(time.time() - t0, 1)
    name = "results_estimated.json" if legs_src.startswith("estimated") else "results.json"
    (OUT / name).write_text(json.dumps(jsonable(res), indent=1))
    print(f"wrote out/network/{name} ({res['wall_time_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
