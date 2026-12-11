"""
Build the showcase pages: one per product, plus a landing page.

    python -m scripts.build_showcase
    open showcase/index.html            (works from file://, no server)

The pages are static HTML. Their charts are hand-written SVG with hover
tooltips and a table view under every chart, so they need no network and
no build step. This script only *reads* stored results; it writes

    showcase/data/p1.js      window.P1 = {...}  (Product 1: operations network)
    showcase/data/p2.js      window.P2 = {...}  (Product 2: live emulation)
    showcase/figures/p1/*    copies of out/network/figures/*.png
    showcase/figures/p2/*    copies of out/emulation/figures/*.png

The showcase numbers the products 1 and 2; the rest of the repository
(scripts, docs, results) calls them Products 4 and 5.

Data are embedded as scripts, not fetched, because browsers refuse
``fetch`` from ``file://``. Run ``scripts.export_results_data`` for the
same numbers as CSV.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from raptor.network.facilities import load_realization    # noqa: E402
from raptor.network.leg_table import LegKey, LegTable       # noqa: E402

NET = REPO / "out" / "network"
EMU = REPO / "out" / "emulation"
SHOW = REPO / "showcase"


def num(x, nd=3):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if math.isfinite(x) else None


def ecdf(xs, n=240):
    """ECDF as at most ``n`` (x, F) points: exact quantile steps, thinned."""
    x = np.sort(np.asarray([v for v in xs if v is not None and math.isfinite(v)], float))
    if not len(x):
        return []
    F = np.arange(1, len(x) + 1) / len(x)
    idx = np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).round().astype(int))
    return [[round(float(x[i]), 2), round(float(F[i]), 4)] for i in idx]


def mci(s, k):
    v = (s or {}).get(k) or {}
    return [num(v.get("mean")), num(v.get("ci95"))]


def names():
    fac, _ = load_realization(0)
    return {f.id: f.name for f in fac}


# ── Product 4 ────────────────────────────────────────────────────────────
def p4() -> dict:
    r = json.loads((NET / "results.json").read_text())
    nm = names()
    out = {"generated": r.get("generated"), "facilities_label": r["facilities"],
           "names": nm}
    legs = LegTable.load(REPO / r["legs"]) if (REPO / r["legs"]).exists() else None
    if legs:
        top = [e for k, e in legs.entries.items()
               for K in [LegKey.parse(k)]
               if K.payload_kg == max(legs.payload_classes) and K.wind_case == "calm"]
        out["legs"] = {"pairs": len(top), "flyable": sum(e.feasible for e in top),
                       "ceiling_m": legs.ceiling_m,
                       "corridor": sum(e.source == "corridor" for e in top)}
    dz = r["design"]["min_cost"]
    out["design"] = {"bases": [{"id": b, "name": nm.get(b, b), "milp": dz["fleet"][b],
                                "sized": r["sizing"]["sized"].get(b),
                                "util": num(dz["expected_utilisation"].get(b)),
                                "freq": r["robustness"]["base_frequency"].get(b, 0)}
                               for b in dz["open_bases"]],
                     "orders_per_day": num(dz["expected_orders_per_day"], 1),
                     "targets": r["sizing"]["targets"], "targets_met": r["sizing"]["targets_met"],
                     "reps_robustness": r["robustness"]["n"]}
    out["robustness"] = sorted(({"id": b, "name": nm.get(b, b), "n": n}
                                for b, n in r["robustness"]["base_frequency"].items()),
                               key=lambda d: -d["n"])
    out["pareto"] = [{"eps": p["eps"], "cost": p["cost"], "aircraft": p["aircraft"],
                      "coverage": num(p["weighted_coverage"]),
                      "bases": [nm.get(b, b) for b in p["bases"]]} for p in r["pareto"]]
    out["p_sweep"] = [{"model": m, "p": x["p"], "aircraft": x["aircraft"], "cost": x["cost"],
                       "emergency": num(x["coverage_emergency"]), "urgent": num(x["coverage_urgent"]),
                       "routine": num(x["coverage_routine"]),
                       "bases": [nm.get(b, b) for b in x["bases"]]}
                      for m in ("p_median", "p_center") for x in r.get(m, [])]
    out["sizing"] = [{"step": i, "aircraft": sum(h["fleet"].values()), "ok": h["ok"],
                      "fleet": {nm.get(b, b): n for b, n in h["fleet"].items()},
                      "emergency": mci(h["kpis"], "emergency.response_p95_min"),
                      "urgent": mci(h["kpis"], "urgent.response_p95_min"),
                      "on_time": mci(h["kpis"], "all.on_time_share")}
                     for i, h in enumerate(r["sizing"]["history"])]
    sc = {}
    for sk, s in r["scenarios"].items():
        runs = {}
        for d, run in s["runs"].items():
            S = run["summary"]
            runs[d] = {
                "kpis": {k: mci(S, k) for k in (
                    "all.on_time_share", "emergency.response_p95_min", "urgent.response_p95_min",
                    "routine.response_p95_min", "utilisation_mean", "energy_wh_per_delivery",
                    "orders_per_day", "queue_mean")},
                "focus": ({k: mci(run["focus_summary"], k) for k in (
                    "all.on_time_share", "emergency.response_p95_min", "emergency.on_time_share")}
                    if run.get("focus_summary") else None),
                "ecdf": {u: ecdf(xs) for u, xs in run.get("response_min", {}).items() if xs},
                "n_delivered": {u: len(xs) for u, xs in run.get("response_min", {}).items()},
                "requesters": sorted(({"id": f, "name": nm.get(f, f), "orders": v["orders"],
                                       "on_time": num(v["on_time_share"]),
                                       "p95": num(v["response_p95_min"], 1)}
                                      for f, v in run.get("by_requester", {}).items()),
                                     key=lambda d: (d["on_time"] if d["on_time"] is not None else 2)),
                "reps": len(run["per_rep"])}
        sc[sk] = {"title": s["spec"]["title"], "question": s["spec"]["question"],
                  "rationale": s["spec"].get("rationale", ""), "days": s["spec"]["days"],
                  "runs": runs, "rural": [nm.get(f, f) for f in s.get("rural_facilities", [])]}
    out["scenarios"] = sc
    sens = r["sensitivity"]
    out["sensitivity"] = {"baseline": {k: num(v) for k, v in sens["baseline"].items()},
                          "factors": [{"factor": f, "lo": {k: num(v) for k, v in e["lo"].items()},
                                       "hi": {k: num(v) for k, v in e["hi"].items()}}
                                      for f, e in sens["factors"].items()]}
    sweep = NET / "data" / "ceiling_sweep.csv"
    if sweep.exists():
        import csv
        with sweep.open() as fh:
            out["ceiling"] = [{k: (v if k == "agl_enforced" else num(v)) for k, v in row.items()}
                              for row in csv.DictReader(fh)]
    out["figures"] = copy_figures(NET / "figures", SHOW / "figures" / "p1")
    return out


# ── Product 5 ────────────────────────────────────────────────────────────
def p5() -> dict:
    r = json.loads((EMU / "results.json").read_text())
    out = {"meta": r.get("meta", {})}
    n = r.get("nominal")
    if n:
        out["nominal"] = {
            "reps": n["reps"], "orders": num(n["orders_per_run_mean"], 0),
            "engine": {k: num(v) for k, v in n["engine_latency_ms"].items()},
            "http": {k: num(v) for k, v in n["http_latency_ms"].items()},
            "latency_ecdf": ecdf(n.get("latency_samples_ms", []), 300),
            "kpis": {k: mci(n["kpis"], k) for k in (
                "all.on_time_share", "emergency.response_p95_min", "urgent.response_p95_min",
                "routine.response_p95_min", "energy_wh_per_delivery", "utilisation_mean")},
            "share_em30": num(n["share_emergency_p95_within_30min"]),
            "traffic": {k: num(v) for k, v in n["traffic"].items()}}
    c = r.get("crosscheck")
    if c:
        out["crosscheck"] = {"reps": c["reps"], "identical": c["identical_logs_traffic_off"],
                             "rows": [{"kpi": k, "p1": [num(x) for x in v["product4"]],
                                       "off": [num(x) for x in v["service_traffic_off"]],
                                       "on": [num(x) for x in v["service_traffic_on"]],
                                       "overlap": v["on_within_ci"]}
                                      for k, v in c["rows"].items()]}
    p = r.get("peaks")
    if p:
        out["peaks"] = [{"run": k, "mult": v["multiplier"], "dispatcher": v["dispatcher"],
                         "orders": num(v["orders_in_window_mean"], 0),
                         "on_time": mci(v["kpis_window"], "all.on_time_share"),
                         "emergency": mci(v["kpis_window"], "emergency.response_p95_min"),
                         "routine": mci(v["kpis_window"], "routine.response_p95_min"),
                         "latency_p95": num(v["latency_ms"]["p95"]),
                         "share_ok": num(v["share_on_time_ge_95pct"])}
                        for k, v in p["runs"].items()]
    g = r.get("congestion")
    if g:
        out["congestion"] = {"burst": g["burst"], "rows": [
            {"config": k, "h": v["separation"]["horizontal_m"], "v": v["separation"]["vertical_m"],
             "b": v["separation"]["time_buffer_s"], "strategy": v["separation"]["strategy"],
             "held": num(v["traffic"]["hold_share"]), "delay": num(v["traffic"]["delay_s_per_flight"], 1),
             "alt": num(v["traffic"]["altitude_changes"], 1),
             "reroute": num(v["traffic"]["reroute_requests"], 1),
             "air_h": num(v["traffic"]["pad_holding_air_s"] / 3600, 2),
             "priority": num(v["traffic"].get("reserve_priority_landings"), 1),
             "burst_em": mci(v["burst_kpis"], "emergency.response_p95_min")}
            for k, v in g["runs"].items()]}
    f = r.get("failure")
    if f:
        out["failure"] = [{"case": k, "emergency": mci(v, "emergency.response_p95_min"),
                           "urgent": mci(v, "urgent.response_p95_min"),
                           "on_time": mci(v, "all.on_time_share")}
                          for k, v in f["kpis_after_failure"].items()]
    u = r.get("unknown")
    if u:
        out["unknown"] = {"pairs": u["pairs"], "optimised": u["optimised_pairs"],
                          "infeasible": u["infeasible_after_optimisation"],
                          "wall_s": num(u.get("all_jobs_wall_s"), 0),
                          "answer_p95_ms": num((u.get("answer_latency_ms") or {}).get("p95"), 1),
                          "rows": [{"leg": x["leg_ref"].split("@")[0], "km": x["km"],
                                    "est_t": num(x["est_time_s"] / 60, 2),
                                    "opt_t": num((x["opt_time_s"] or float("nan")) / 60, 2),
                                    "est_e": num(x["est_energy_wh"], 1),
                                    "opt_e": num(x["opt_energy_wh"], 1),
                                    "feasible": x["opt_feasible"]}
                                   for x in u.get("rows", [])]}
    k = r.get("cache")
    if k:
        out["cache"] = {lab: {"seed": v["seed"], "within": num(v["within_2pct"]),
                              "rows": [{"leg": x["leg_ref"].split("@")[0], "payload": x["payload"],
                                        "de": num(x["de_rel"] * 100, 2)} for x in v["rows"]]}
                        for lab, v in k["runs"].items()}
    d = r.get("determinism")
    if d:
        out["determinism"] = {"identical": d["identical"], "events": d["events"]}
    s = r.get("synthetic")
    if s:
        out["synthetic"] = {"draws": s["draws"], "violations": s["rule_violations"],
                            "researched": s["researched_keys"], "synthetic": s["synthetic_keys"]}
    out["figures"] = copy_figures(EMU / "figures", SHOW / "figures" / "p2")
    return out


def copy_figures(src: Path, dst: Path) -> list:
    dst.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(src.glob("*.png")):
        shutil.copy2(p, dst / p.name)
        out.append(p.stem)
    return out


def main() -> None:
    (SHOW / "data").mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y-%m-%d %H:%M}"
    for name, fn, src in (("P1", p4, NET / "results.json"), ("P2", p5, EMU / "results.json")):
        if not src.exists():
            print(f"skip {name}: {src.relative_to(REPO)} missing")
            continue
        data = fn()
        data["built"] = stamp
        js = f"// generated by scripts/build_showcase.py on {stamp}; do not edit\n" \
             f"window.{name} = {json.dumps(data, ensure_ascii=False, separators=(',', ':'))};\n"
        (SHOW / "data" / f"{name.lower()}.js").write_text(js, encoding="utf-8")
        print(f"showcase/data/{name.lower()}.js  {len(js) / 1024:.0f} kB, "
              f"{len(data.get('figures', []))} figures")


if __name__ == "__main__":
    main()
