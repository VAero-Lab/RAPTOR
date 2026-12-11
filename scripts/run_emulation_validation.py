"""
Headless validation of the RAPTOR service (Product 5 §8). No Omniverse,
no browser: the engine is driven in-process, as fast as possible, and a
sample of orders also goes through the HTTP layer (ASGI test client) to
measure API latency with serialisation.

    python -m scripts.run_emulation_validation                 # everything
    python -m scripts.run_emulation_validation --only nominal crosscheck
    python -m scripts.run_emulation_validation --reps 5        # quick
    python -m scripts.run_emulation_validation --figures-only

Scenarios (each over ``--reps`` realizations: realization r uses order
seed r and emulation-input draw r of ``data/emulation_priors.json``)

nominal       baseline demand; orders submitted through the engine API at
              their creation times (latency p50/p95/p99), KPIs
crosscheck    the nominal day through the service vs the Product 4
              simulator: identical logs with traffic off; KPIs within the
              Product 4 confidence intervals with traffic on
peaks         x2 / x3 / x5 surges 10:00-14:00: latency growth, late
              orders, queue length, re-plans
congestion    nominal day + a burst of simultaneous launches from one base
              + background traffic; separation and strategy swept:
              conflicts, deconfliction delay, pad queues, holding energy
failure       one random aircraft removed at 11:00 vs the same day intact
unknown       orders to arbitrary lat/lon: estimated vs optimised legs
              (RAPTOR's real planner on a process pool), job wall time
determinism   the same scenario + seed twice: identical event logs
cache         known pairs re-optimised from scratch vs the table entries

Everything lands in ``out/emulation/`` (results.json, tables.md,
figures/E*.png|pdf, logs/*.jsonl).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from raptor.network.demand import DAY_S                              # noqa: E402
from raptor.network.dispatch import GreedyDispatcher, OpsParams     # noqa: E402
from raptor.network.events import EventType                         # noqa: E402
from raptor.network.kpis import compute_kpis, flat, summarise       # noqa: E402
from raptor.network.simulation import (NetworkConfig, SimConfig,    # noqa: E402
                                       Simulation)
from raptor_service import orders as gen                            # noqa: E402
from raptor_service import synthetic as syn                         # noqa: E402
from raptor_service.engine import build_engine                      # noqa: E402
from raptor_service.schemas import (OrderRequest, ScenarioRequest,  # noqa: E402
                                    SeparationSpec, SurgeSpec)

OUT = REPO / "out" / "emulation"
LEG_NOISE = 0.05
TARGETS = {"emergency": 30.0, "urgent": 60.0}
TARGET_MIN = {"emergency": 30.0, "urgent": 60.0, "routine": 240.0}
H = 3600.0


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def lat_summary(ms):
    ms = np.asarray(ms, float)
    return {"n": int(len(ms)), "p50": pct(ms, 50), "p95": pct(ms, 95),
            "p99": pct(ms, 99), "max": float(ms.max()) if len(ms) else float("nan")}


def as_request(o) -> OrderRequest:
    return OrderRequest(order_type=o.order_type, urgency=o.urgency,
                        origin_facility_id=o.pickup_id,
                        destination_facility_id=o.dropoff_id,
                        payload_kg=max(o.payload_kg, 0.01), requested_at=o.t_created,
                        deadline=o.deadline_s)


def drive(eng, scen: ScenarioRequest, extra=(), seed_orders=None):
    """Load ``scen`` with no generated orders, then submit the day's
    orders through ``create_order`` at their creation times (plus
    ``extra`` orders), and run to the end. Returns (log, latencies)."""
    gscen = scen.model_copy(update={"generate_orders": True})
    orders, _ = gen.generate(eng.facilities, eng.legs, gscen, eng.priors,
                             eng.assumptions, eng.zones)
    eng.load_scenario(scen.model_copy(update={"generate_orders": False}),
                      inputs=syn.draw(scen.realization, eng.priors))
    reqs = sorted([(o.t_created, i, as_request(o)) for i, o in enumerate(orders)] +
                  [(r.requested_at, 10 ** 6 + i, r) for i, r in enumerate(extra)],
                  key=lambda x: (x[0], x[1]))
    lat = []
    for t, _, r in reqs:
        eng.run_until(t)
        a = eng.create_order(r)
        lat.append(a.latency_ms)
    log = eng.finish()
    return log, lat, len(orders)


def kp_row(log, window=None):
    k = compute_kpis(log, window)
    return k


def share_meeting(kps, key="emergency"):
    ok = [k["by_urgency"][key]["response_p95_min"] <= TARGETS[key]
          for k in kps if k["by_urgency"][key]["created"] > 0]
    return (sum(ok) / len(ok)) if ok else float("nan")


# ═══════════════════════════════════════════════════════════════════════

def nominal(eng, reps, res):
    kps, lats, tm, n_ord = [], [], [], []
    for r in range(reps):
        scen = ScenarioRequest(name="nominal", seed=r, realization=r,
                               leg_noise_sigma=LEG_NOISE, ops_from_priors=True)
        log, lat, n = drive(eng, scen)
        kps.append(kp_row(log))
        lats += lat
        tm.append(eng.traffic_metrics())
        n_ord.append(n)
        if r == 0:
            log.save(OUT / "logs" / "nominal_r0.jsonl")
    # HTTP layer on realization 0: the same day through the ASGI client.
    http = http_latency(eng)
    res["nominal"] = {
        "reps": reps, "orders_per_run_mean": float(np.mean(n_ord)),
        "engine_latency_ms": lat_summary(lats),
        "http_latency_ms": http,
        "latency_target_p95_ms": 200.0,
        "kpis": summarise(kps),
        "kpis_per_rep": [flat(k) for k in kps],
        "traffic_per_rep": tm,
        "orders_per_rep": [int(x) for x in n_ord],
        "share_emergency_p95_within_30min": share_meeting(kps, "emergency"),
        "share_urgent_p95_within_60min": share_meeting(kps, "urgent"),
        "traffic": {k: float(np.mean([t[k] for t in tm])) for k in
                    ("holds", "delay_s_total", "conflicts_detected",
                     "pad_queue_ground_s", "pad_holding_air_s", "holding_energy_wh",
                     "replans", "reroute_requests", "altitude_changes",
                     "reserve_priority_landings", "landings_below_reserve")}
                   | {"min_landing_soc": float(np.min([t["min_landing_soc"] for t in tm]))},
        "synthetic_inputs": ["ground_ops.* (priors draw r)", "separation (defaults)",
                             "demand (Product 4 placeholders)",
                             "facility attributes (Product 4 realization 0)"],
        "latency_samples_ms": [float(x) for x in lats[::max(len(lats) // 4000, 1)]],
    }
    print(f"nominal: engine p95 {res['nominal']['engine_latency_ms']['p95']:.2f} ms, "
          f"http p95 {http['p95']:.2f} ms; emergency p95 "
          f"{res['nominal']['kpis']['emergency.response_p95_min']['mean']:.1f} min")


def http_latency(eng, n_max=400):
    from fastapi.testclient import TestClient
    from raptor_service.app import create_app
    scen = ScenarioRequest(name="nominal-http", seed=0, realization=0,
                           generate_orders=False, leg_noise_sigma=LEG_NOISE)
    orders, _ = gen.generate(eng.facilities, eng.legs,
                             scen.model_copy(update={"generate_orders": True}),
                             eng.priors, eng.assumptions)
    app = create_app(eng, drive=False)
    ms = []
    with TestClient(app) as c:
        c.post("/v1/sim/scenario", json=scen.model_dump())
        for o in orders[:n_max]:
            c.post("/v1/sim/clock", json={"action": "run_until", "until_s": o.t_created})
            body = json.loads(as_request(o).model_dump_json(exclude_none=True))
            w = time.perf_counter()
            r = c.post("/v1/orders", json=body)
            ms.append((time.perf_counter() - w) * 1000)
            assert r.status_code in (201, 202), r.text
    return lat_summary(ms)


def crosscheck(eng, reps, res):
    """Service vs Product 4 simulator, same orders, seeds and policy."""
    p4, svc_off, svc_on, identical = [], [], [], []
    for r in range(reps):
        scen = ScenarioRequest(name="crosscheck", seed=r, realization=r,
                               leg_noise_sigma=LEG_NOISE, traffic=False)
        orders, _ = gen.generate(eng.facilities, eng.legs, scen, eng.priors,
                                 eng.assumptions)
        net = NetworkConfig(eng.design.open_bases, eng.design.fleet, eng.design.assignment)
        cfg = SimConfig(duration_s=DAY_S, seed=r, leg_noise_sigma=LEG_NOISE)
        log4 = Simulation(eng.facilities, eng.legs, net, orders, GreedyDispatcher(),
                          OpsParams(), cfg).run()
        p4.append(compute_kpis(log4))
        eng.load_scenario(scen)
        logs = eng.finish()
        svc_off.append(compute_kpis(logs))
        drop = {EventType.ASSIGNMENT_UPDATED.value}
        a = [x for x, e in zip(log4.lines(), log4.events)]
        b = [x for x, e in zip(logs.lines(), logs.events) if e.type not in drop]
        identical.append(a == b)
        eng.load_scenario(scen.model_copy(update={"traffic": True}))
        svc_on.append(compute_kpis(eng.finish()))
    s4, soff, son = summarise(p4), summarise(svc_off), summarise(svc_on)
    keys = ["emergency.response_p95_min", "urgent.response_p95_min",
            "routine.response_p95_min", "all.on_time_share", "utilisation_mean",
            "energy_wh_per_delivery", "queue_mean"]
    rows = {}
    for k in keys:
        m4, h4 = s4[k]["mean"], s4[k]["ci95"]
        rows[k] = {"product4": [m4, h4], "service_traffic_off": [soff[k]["mean"], soff[k]["ci95"]],
                   "service_traffic_on": [son[k]["mean"], son[k]["ci95"]],
                   "off_within_ci": bool(abs(soff[k]["mean"] - m4) <= (h4 if math.isfinite(h4) else 0) + 1e-9),
                   "on_within_ci": bool(abs(son[k]["mean"] - m4) <= (h4 if math.isfinite(h4) else 0)
                                        + (son[k]["ci95"] if math.isfinite(son[k]["ci95"]) else 0))}
    res["crosscheck"] = {"reps": reps, "identical_logs_traffic_off": sum(identical),
                         "rows": rows,
                         "per_rep": {"product4": [flat(k) for k in p4],
                                     "service_traffic_off": [flat(k) for k in svc_off],
                                     "service_traffic_on": [flat(k) for k in svc_on],
                                     "identical": [bool(x) for x in identical]}}
    print(f"crosscheck: identical logs (traffic off) {sum(identical)}/{reps}; "
          f"traffic-on CI overlap {sum(r['on_within_ci'] for r in rows.values())}/{len(rows)}")


def peaks(eng, reps, res, mults=(1.0, 2.0, 3.0, 5.0)):
    out = {}
    win = (10 * H, 14 * H)
    for disp, k in [(d, k) for d in ("greedy", "batching") for k in mults]:
        key = f"x{k:g}" + ("" if disp == "greedy" else "-batching")
        kps, lat, tm, ratio = [], [], [], []
        for r in range(reps):
            surges = [] if k == 1 else [
                SurgeSpec(t_start_s=win[0], t_end_s=win[1], multiplier=k,
                          order_types=["medication", "lab_sample"], label=f"x{k:g} routine flows"),
                SurgeSpec(t_start_s=win[0], t_end_s=win[1], multiplier=k,
                          order_types=["blood_product", "emergency_kit"],
                          urgency_split={"routine": 0.0, "urgent": 0.2, "emergency": 0.8},
                          label=f"x{k:g} blood and kits, emergency share 0.8")]
            scen = ScenarioRequest(name=f"peak_{key}", seed=r, realization=r,
                                   leg_noise_sigma=LEG_NOISE, ops_from_priors=True,
                                   surges=surges, dispatcher=disp)
            log, l, n = drive(eng, scen)
            kps.append(kp_row(log, win))
            lat += l
            tm.append(eng.traffic_metrics())
            nwin = sum(1 for e in log.of_type(EventType.ORDER_CREATED) if win[0] <= e.t < win[1])
            ratio.append(nwin)
            if r == 0:
                log.save(OUT / "logs" / f"peak_{key}_r0.jsonl")
        out[key] = {"multiplier": k, "dispatcher": disp, "latency_ms": lat_summary(lat),
                          "kpis_window": summarise(kps),
                          "kpis_window_per_rep": [flat(kk) for kk in kps],
                          "traffic_per_rep": tm,
                          "orders_in_window_per_rep": [int(x) for x in ratio],
                          "orders_in_window_mean": float(np.mean(ratio)),
                          "share_emergency_p95_within_30min": share_meeting(kps, "emergency"),
                          "share_on_time_ge_95pct": float(np.mean(
                              [kk["by_urgency"]["all"]["on_time_share"] >= 0.95 for kk in kps])),
                          "late_mean": float(np.mean([kk["by_urgency"]["all"]["late"] for kk in kps])),
                          "failed_mean": float(np.mean([kk["by_urgency"]["all"]["failed"] for kk in kps])),
                          "queue_max_mean": float(np.mean([kk["queue_max"] for kk in kps])),
                          "replans_mean": float(np.mean([t["replans"] for t in tm])),
                          "holds_mean": float(np.mean([t["holds"] for t in tm]))}
        print(f"peak {key}: on-time {out[key]['kpis_window']['all.on_time_share']['mean']:.3f}, "
              f"emergency p95 {out[key]['kpis_window']['emergency.response_p95_min']['mean']:.1f} min, "
              f"latency p95 {out[key]['latency_ms']['p95']:.2f} ms")
    base = out["x1"]["orders_in_window_mean"]
    for v in out.values():
        v["window_order_ratio"] = v["orders_in_window_mean"] / base if base else float("nan")
    res["peaks"] = {"window_s": win, "reps": reps, "runs": out,
                    "note": "Surge multiplies every order type inside the window; blood "
                            "and emergency kits switch to an 80 % emergency split (rule: a "
                            "surge raises the EMERGENCY share), medication and lab samples "
                            "keep their split. KPIs over orders created in the window."}


def burst(eng, base_id, n, t, seed):
    """n emergency kits launched together from one base to its catchment."""
    rng = np.random.default_rng([seed, 31])
    cat = sorted(f for f, b in eng.design.assignment.items() if b == base_id
                 and eng.legs.usable(base_id, f, 2.5))
    return [OrderRequest(order_type="emergency_kit", urgency="emergency",
                         origin_facility_id=base_id,
                         destination_facility_id=cat[int(rng.integers(len(cat)))],
                         payload_kg=1.5, requested_at=t + 10.0 * i, client_ref="burst")
            for i in range(n)]


def congestion(eng, reps, res):
    base = max(eng.design.fleet, key=lambda b: eng.design.fleet[b])
    configs = [("H50", SeparationSpec(horizontal_m=50, vertical_m=20, time_buffer_s=60)),
               ("H100", SeparationSpec(horizontal_m=100, vertical_m=20, time_buffer_s=60)),
               ("H150", SeparationSpec(horizontal_m=150, vertical_m=20, time_buffer_s=60)),
               ("V15", SeparationSpec(horizontal_m=100, vertical_m=15, time_buffer_s=60)),
               ("V30", SeparationSpec(horizontal_m=100, vertical_m=30, time_buffer_s=60)),
               ("B90", SeparationSpec(horizontal_m=100, vertical_m=20, time_buffer_s=90)),
               ("H100-alt", SeparationSpec(horizontal_m=100, vertical_m=20, time_buffer_s=60,
                                           strategy="altitude_first")),
               ("H150-alt", SeparationSpec(horizontal_m=150, vertical_m=20, time_buffer_s=60,
                                           strategy="altitude_first"))]
    out = {}
    for name, sep in configs:
        tm, kps, kps_b = [], [], []
        for r in range(reps):
            scen = ScenarioRequest(name=f"congestion_{name}", seed=r, realization=r,
                                   leg_noise_sigma=LEG_NOISE, separation=sep,
                                   background_traffic=True)
            log, _, _ = drive(eng, scen, extra=burst(eng, base, 12, 11 * H, r))
            tm.append(eng.traffic_metrics())
            kps.append(kp_row(log))
            kps_b.append(kp_row(log, (11 * H, 11 * H + 300)))
            if r == 0 and name in ("H100", "H100-alt"):
                log.save(OUT / "logs" / f"congestion_{name}_r0.jsonl")
        m = {k: float(np.mean([t[k] for t in tm])) for k in
             ("requests", "conflicts_detected", "holds", "delay_s_total", "delay_s_max",
              "altitude_changes", "reroute_requests", "zone_holds", "background_reservations",
              "pad_queue_ground_s", "pad_holding_air_s", "holding_energy_wh",
              "reserve_priority_landings", "landings_below_reserve")}
        m["min_landing_soc"] = float(np.min([t["min_landing_soc"] for t in tm]))
        m["delay_s_per_flight"] = m["delay_s_total"] / max(m["requests"], 1)
        m["hold_share"] = m["holds"] / max(m["requests"], 1)
        out[name] = {"separation": sep.model_dump(), "traffic": m,
                     "kpis": summarise(kps), "burst_kpis": summarise(kps_b),
                     "kpis_per_rep": [flat(k) for k in kps],
                     "burst_kpis_per_rep": [flat(k) for k in kps_b],
                     "traffic_per_rep": tm,
                     "share_emergency_p95_within_30min": share_meeting(kps, "emergency")}
        print(f"congestion {name}: holds {m['hold_share']:.1%}, delay/flight "
              f"{m['delay_s_per_flight']:.0f} s, alt changes {m['altitude_changes']:.1f}, "
              f"burst emergency p95 {out[name]['burst_kpis']['emergency.response_p95_min']['mean']:.1f} min")
    res["congestion"] = {"burst_base": base, "burst": "12 emergency kits from the base "
                         "with the largest fleet, 10 s apart from 11:00", "reps": reps,
                         "runs": out,
                         "synthetic_inputs": ["separation minima (swept)",
                                              "background traffic (priors draw r)",
                                              "temporary zones (priors draw r)"]}


def failure(eng, reps, res):
    rows = {"intact": [], "one_failed": [], "two_failed": []}
    wall = []
    for r in range(reps):
        for name, nf in (("intact", 0), ("one_failed", 1), ("two_failed", 2)):
            scen = ScenarioRequest(name=f"failure_{name}", seed=r, realization=r,
                                   leg_noise_sigma=LEG_NOISE, ops_from_priors=True,
                                   generate_orders=True)
            eng.load_scenario(scen, inputs=syn.draw(r, eng.priors))
            eng.run_until(11 * H)
            rng = np.random.default_rng([r, 77])
            ids = sorted(eng.sim.aircraft)
            for aid in rng.choice(ids, nf, replace=False) if nf else []:
                w = time.perf_counter()
                eng.fail_aircraft(str(aid))
                wall.append((time.perf_counter() - w) * 1000)
            log = eng.finish()
            rows[name].append(compute_kpis(log, (11 * H, DAY_S)))
            if r == 0 and nf == 1:
                log.save(OUT / "logs" / "failure_r0.jsonl")
    res["failure"] = {"reps": reps, "t_fail_s": 11 * H,
                      "failure_handling_ms": lat_summary(wall),
                      "kpis_after_failure": {k: summarise(v) for k, v in rows.items()},
                      "kpis_after_failure_per_rep": {k: [flat(x) for x in v]
                                                     for k, v in rows.items()},
                      "share_emergency_p95_within_30min": {k: share_meeting(v) for k, v in rows.items()},
                      "note": "A failed aircraft leaves service at once if idle, otherwise "
                              "when back at its base (airborne work is completed); repair "
                              "is log-normal (median 4 h). KPIs over orders created 11:00-24:00."}
    s = res["failure"]["kpis_after_failure"]
    print("failure: emergency p95 " + ", ".join(
        f"{k} {s[k]['emergency.response_p95_min']['mean']:.1f}" for k in rows))


def unknown(eng, n_points, res, workers):
    from raptor_service.jobs import JobManager
    pts = gen.arbitrary_points(n_points, 4242, inside=eng.in_dem,
                               prohibited=eng.in_prohibited)
    # A fresh, empty pair cache: this step measures background optimisation,
    # not cache hits from an earlier run (the cache step measures those).
    import tempfile
    fresh = tempfile.mkdtemp(prefix="raptor_unknown_")
    eng.jobs = JobManager(workers=workers, cache_dir=fresh)
    eng.load_scenario(ScenarioRequest(name="unknown", seed=0, generate_orders=True))
    eng.run_until(9 * H)
    t0 = time.time()
    answers = []
    for i, (lat, lon) in enumerate(pts):
        a = eng.create_order(OrderRequest(order_type="medication", urgency="urgent",
                                          destination_latlon={"lat": lat, "lon": lon},
                                          payload_kg=1.0))
        answers.append(a)
    est = {}
    for a in answers:
        for lp in a.legs:
            est[lp.leg_ref] = (lp.time_s, lp.energy_wh)
    # Every estimated pair, not only the chosen mission's legs.
    est_all = {}
    for k, e in eng.legs.entries.items():
        if e.source == "estimated" and k.split("|")[2] == "1" and k.split("|")[4] == "calm":
            est_all[e.leg_ref] = (e.time_s, e.energy_wh, e.distance_km)
    eng.jobs.wait(eng)
    wall_total = time.time() - t0
    rows = []
    for ref, (ts, ew, km) in est_all.items():
        a, b = ref.split("@")[0].split(">")
        e = eng.legs.leg(a, b, 1.0)
        g = eng.legs.geometry(ref)
        rows.append({"leg_ref": ref, "km": km, "est_time_s": ts, "est_energy_wh": ew,
                     "opt_time_s": e.time_s if e else None,
                     "opt_energy_wh": e.energy_wh if e else None,
                     "opt_feasible": bool(e.feasible) if e else None,
                     "opt_source": g.source if g else None,
                     "waiver_m": e.waiver_m if e else None})
    ok = [r for r in rows if r["opt_source"] not in (None, "estimated") and r["opt_time_s"]]
    terr = [(r["est_time_s"] - r["opt_time_s"]) / r["opt_time_s"] for r in ok]
    eerr = [(r["est_energy_wh"] - r["opt_energy_wh"]) / r["opt_energy_wh"] for r in ok]
    jobs = [eng.jobs.status(j) for j in eng.jobs.jobs]
    updates = len(eng.sim.log.of_type(EventType.ASSIGNMENT_UPDATED))
    eng.finish()
    # ETA error of the orders: estimated ETA at creation vs delivered time.
    deliv = {e.order_id: e.t for e in eng.sim.log.of_type(EventType.DELIVERED)}
    res["unknown"] = {
        "points": pts, "n_orders": len(answers), "pairs": len(rows),
        "optimised_pairs": len(ok),
        "infeasible_after_optimisation": sum(1 for r in ok if not r["opt_feasible"]),
        "time_error_rel": {"mean": float(np.mean(terr)) if terr else None,
                           "p5": pct(terr, 5), "p95": pct(terr, 95)},
        "energy_error_rel": {"mean": float(np.mean(eerr)) if eerr else None,
                             "p5": pct(eerr, 5), "p95": pct(eerr, 95)},
        "job_wall_s": [j["wall_time_s"] for j in jobs],
        "all_jobs_wall_s": wall_total, "workers": workers,
        "assignment_updated_events": updates,
        "answer_latency_ms": lat_summary([a.latency_ms for a in answers]),
        "answer_status": [a.status for a in answers],
        "delivered": sum(1 for a in answers if a.order_id in deliv),
        "rows": rows}
    eng.jobs.shutdown()
    eng.jobs = None
    print(f"unknown: {len(ok)}/{len(rows)} pairs optimised in {wall_total:.0f} s; "
          f"estimate time error mean {res['unknown']['time_error_rel']['mean']}, "
          f"energy {res['unknown']['energy_error_rel']['mean']}")


def determinism(eng, res):
    scen = ScenarioRequest(name="determinism", seed=7, realization=3,
                           leg_noise_sigma=LEG_NOISE, background_traffic=True,
                           weather=True, ops_from_priors=True, mtbf_h=200.0)
    lines = []
    for _ in range(2):
        log, _, _ = drive(eng, scen, extra=burst(eng, eng.design.open_bases[0], 4, 12 * H, 7))
        lines.append(log.lines())
    same = lines[0] == lines[1]
    res["determinism"] = {"identical": same, "events": len(lines[0]),
                          "scenario": scen.model_dump()}
    print(f"determinism: identical={same} ({len(lines[0])} events)")


def cache_vs_optimize(eng, n_pairs, res, workers):
    import concurrent.futures as cf
    from raptor.network.leg_table import (LegTableConfig, _plan_pair, _worker_init)
    rng = np.random.default_rng(5)
    keys = sorted({e.leg_ref for e in eng.legs.entries.values()
                   if e.feasible and e.source in ("optimized",)})
    pick = [keys[i] for i in rng.choice(len(keys), n_pairs, replace=False)]
    c = dict(eng.legs.meta["config"])
    c["payload_classes"] = tuple(c["payload_classes"])
    c["wind_cases"] = tuple(c["wind_cases"])
    recs = {f.id: {"id": f.id, "lat": f.lat, "lon": f.lon, "ground_elev": f.ground_elev}
            for f in eng.facilities}
    out = {}
    for label, seed in (("same_seed", c["seed"]), ("other_seed", c["seed"] + 1)):
        cfg = LegTableConfig(**{**c, "seed": seed})
        t0 = time.time()
        with cf.ProcessPoolExecutor(workers, initializer=_worker_init,
                                    initargs=(cfg.to_dict(),)) as ex:
            tasks = []
            for ref in pick:
                a, b = ref.split("@")[0].split(">")
                tasks.append((ref, ex.submit(_plan_pair, (recs[a], recs[b], None, "x"))))
            rows = []
            for ref, fu in tasks:
                r = fu.result()
                a, b = ref.split("@")[0].split(">")
                for p in (0.0, 2.5):
                    e_t = eng.legs.leg(a, b, p)
                    e_n = r["entries"].get(f"{p:g}|calm")
                    if e_t is None or e_n is None:
                        continue
                    rows.append({"leg_ref": ref, "payload": p,
                                 "cache_time_s": e_t.time_s, "fresh_time_s": e_n["time_s"],
                                 "cache_energy_wh": e_t.energy_wh,
                                 "fresh_energy_wh": e_n["energy_wh"],
                                 "dt_rel": (e_n["time_s"] - e_t.time_s) / e_t.time_s,
                                 "de_rel": (e_n["energy_wh"] - e_t.energy_wh) / e_t.energy_wh})
        de = [abs(r["de_rel"]) for r in rows]
        dt = [abs(r["dt_rel"]) for r in rows]
        out[label] = {"seed": seed, "pairs": len(pick), "wall_s": time.time() - t0,
                      "abs_energy_diff_rel": {"max": max(de), "mean": float(np.mean(de)),
                                              "p95": pct(de, 95)},
                      "abs_time_diff_rel": {"max": max(dt), "mean": float(np.mean(dt)),
                                            "p95": pct(dt, 95)},
                      "within_2pct": float(np.mean([x <= 0.02 for x in de])),
                      "rows": rows}
        print(f"cache vs optimise ({label}): max |dE| {max(de):.2%}, mean {np.mean(de):.2%}")
    res["cache"] = {"tolerance_rel": 0.02, "runs": out}


def synthetic_check(res, n=1000):
    pri = syn.load_priors()
    bad = [p for k in range(n) for p in syn.check(syn.draw(k, pri))]
    inp = syn.draw(0, pri)
    res["synthetic"] = {"draws": n, "rule_violations": len(bad),
                        "synthetic_keys": inp.synthetic_keys(),
                        "researched_keys": sorted(k for k, v in inp.values.items()
                                                  if v.origin == "researched"),
                        "realization_0": inp.to_dict()}


# ═══════════════════════════════════════════════════════════════════════
# TABLES AND FIGURES
# ═══════════════════════════════════════════════════════════════════════

def tables(res) -> str:
    L = ["# Product 5 validation tables", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `out/emulation/results.json`. "
         "Means over realizations with 95 % CI half-widths. Synthetic inputs are "
         "listed per scenario in results.json.", ""]

    def m(s, k, f="{:.1f}"):
        v = s.get(k, {})
        mu, h = v.get("mean"), v.get("ci95")
        if mu is None or (isinstance(mu, float) and not math.isfinite(mu)):
            return "–"
        return (f.format(mu) + (f" ± {f.format(h)}" if h is not None and math.isfinite(h) else ""))

    if "nominal" in res:
        n = res["nominal"]
        L += ["## Nominal day", "",
              "| measure | value |", "|---|---|",
              f"| realizations | {n['reps']} |",
              f"| orders per run | {n['orders_per_run_mean']:.0f} |",
              f"| engine latency p50 / p95 / p99 [ms] | {n['engine_latency_ms']['p50']:.2f} / "
              f"{n['engine_latency_ms']['p95']:.2f} / {n['engine_latency_ms']['p99']:.2f} |",
              f"| HTTP latency p50 / p95 / p99 [ms] | {n['http_latency_ms']['p50']:.2f} / "
              f"{n['http_latency_ms']['p95']:.2f} / {n['http_latency_ms']['p99']:.2f} |",
              f"| emergency p95 [min] | {m(n['kpis'], 'emergency.response_p95_min')} |",
              f"| urgent p95 [min] | {m(n['kpis'], 'urgent.response_p95_min')} |",
              f"| routine p95 [min] | {m(n['kpis'], 'routine.response_p95_min')} |",
              f"| on-time share | {m(n['kpis'], 'all.on_time_share', '{:.3f}')} |",
              f"| realizations with emergency p95 <= 30 min | {n['share_emergency_p95_within_30min']:.0%} |",
              f"| departures held by deconfliction (mean per run) | {n['traffic']['holds']:.0f} |",
              f"| deconfliction delay per run [min] | {n['traffic']['delay_s_total'] / 60:.0f} |",
              f"| airborne pad holding per run [h] | {n['traffic']['pad_holding_air_s'] / 3600:.1f} |",
              f"| priority landings to protect the reserve (mean per run) | {n['traffic'].get('reserve_priority_landings', float('nan')):.1f} |",
              f"| landings below the 15 % reserve (mean per run) / lowest landing SOC | "
              f"{n['traffic'].get('landings_below_reserve', float('nan')):.1f} / {n['traffic'].get('min_landing_soc', float('nan')):.3f} |", ""]
    if "crosscheck" in res:
        c = res["crosscheck"]
        L += ["## Cross-check against the Product 4 simulator", "",
              f"Identical event logs with traffic off: {c['identical_logs_traffic_off']}/{c['reps']}.", "",
              "| KPI | Product 4 | service, traffic off | service, traffic on | on: CIs overlap |",
              "|---|---|---|---|---|"]
        for k, r in c["rows"].items():
            f = (lambda x: "–" if x[0] is None else f"{x[0]:.3g} ± {x[1]:.2g}" if x[1] is not None else f"{x[0]:.3g}")
            L.append(f"| {k} | {f(r['product4'])} | {f(r['service_traffic_off'])} | "
                     f"{f(r['service_traffic_on'])} | {'yes' if r['on_within_ci'] else 'no'} |")
        L.append("")
    if "peaks" in res:
        p = res["peaks"]["runs"]
        L += ["## Demand peaks (orders created 10:00-14:00)", "",
              "| surge | orders in window | ratio | on-time | emergency p95 [min] | routine p95 [min] | late | queue max | re-plans | latency p95 [ms] | realizations on-time >= 95 % |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in p.items():
            L.append(f"| {k} | {v['orders_in_window_mean']:.0f} | {v['window_order_ratio']:.2f} | "
                     f"{m(v['kpis_window'], 'all.on_time_share', '{:.3f}')} | "
                     f"{m(v['kpis_window'], 'emergency.response_p95_min')} | "
                     f"{m(v['kpis_window'], 'routine.response_p95_min', '{:.0f}')} | {v['late_mean']:.1f} | "
                     f"{v['queue_max_mean']:.0f} | {v['replans_mean']:.0f} | "
                     f"{v['latency_ms']['p95']:.2f} | {v['share_on_time_ge_95pct']:.0%} |")
        L.append("")
    if "congestion" in res:
        c = res["congestion"]["runs"]
        L += ["## Congestion (nominal day + 12-launch burst + background traffic)", "",
              "Max delay includes departures that found no slot within 600 s or an altitude layer: they request a re-route, which is not implemented, and wait for the first free slot (up to 3 h).", "",
              "| separation | strategy | held share | delay / flight [s] | max delay [s] | altitude changes | re-route requests | pad wait ground / air [h] | holding energy [Wh] | priority landings | burst emergency p95 [min] |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in c.items():
            s, t = v["separation"], v["traffic"]
            L.append(f"| {s['horizontal_m']:g} m / {s['vertical_m']:g} m / {s['time_buffer_s']:g} s | "
                     f"{s['strategy']} | {t['hold_share']:.1%} | {t['delay_s_per_flight']:.0f} | "
                     f"{t['delay_s_max']:.0f} | {t['altitude_changes']:.1f} | {t['reroute_requests']:.1f} | "
                     f"{t['pad_queue_ground_s'] / 3600:.1f} / {t['pad_holding_air_s'] / 3600:.1f} | "
                     f"{t['holding_energy_wh']:.0f} | {t.get('reserve_priority_landings', float('nan')):.1f} | "
                     f"{m(v['burst_kpis'], 'emergency.response_p95_min')} |")
        L.append("")
    if "failure" in res:
        f = res["failure"]
        L += ["## Aircraft failure at 11:00 (orders created 11:00-24:00)", "",
              f"Failure handling (engine wall time): p95 {f['failure_handling_ms']['p95']:.2f} ms.", "",
              "| case | emergency p95 [min] | urgent p95 [min] | on-time | realizations emergency p95 <= 30 min |",
              "|---|---|---|---|---|"]
        for k, s in f["kpis_after_failure"].items():
            L.append(f"| {k} | {m(s, 'emergency.response_p95_min')} | {m(s, 'urgent.response_p95_min')} | "
                     f"{m(s, 'all.on_time_share', '{:.3f}')} | {f['share_emergency_p95_within_30min'][k]:.0%} |")
        L.append("")
    if "unknown" in res:
        u = res["unknown"]
        L += ["## Unknown destinations", "",
              f"{u['n_orders']} orders to arbitrary points; {u['pairs']} new pairs estimated at once "
              f"(answer latency p95 {u['answer_latency_ms']['p95']:.1f} ms) and optimised in the "
              f"background on {u['workers']} processes in {u['all_jobs_wall_s']:.0f} s "
              f"({u['optimised_pairs']} optimised, {u['infeasible_after_optimisation']} infeasible "
              f"once terrain and airspace are seen). `assignment_updated` events: "
              f"{u['assignment_updated_events']}.", "",
              "Error = (estimate − optimised) / optimised, over every optimised pair (feasible or "
              "not): positive means the straight-line estimate was conservative.", "",
              "| estimate vs optimised | mean | p5 | p95 |", "|---|---|---|---|",
              f"| time (relative) | {u['time_error_rel']['mean']:+.1%} | {u['time_error_rel']['p5']:+.1%} | {u['time_error_rel']['p95']:+.1%} |",
              f"| energy (relative) | {u['energy_error_rel']['mean']:+.1%} | {u['energy_error_rel']['p5']:+.1%} | {u['energy_error_rel']['p95']:+.1%} |", ""]
    if "determinism" in res:
        d = res["determinism"]
        L += ["## Determinism", "", f"Same scenario and seed twice (traffic, background traffic, "
              f"weather, failures, manual burst): identical event logs = **{d['identical']}** "
              f"({d['events']} events).", ""]
    if "cache" in res:
        c = res["cache"]
        L += ["## Cache vs fresh optimisation", "",
              "| run | pairs | max abs energy diff | mean | within 2 % |", "|---|---|---|---|---|"]
        for k, v in c["runs"].items():
            L.append(f"| {k} (seed {v['seed']}) | {v['pairs']} | {v['abs_energy_diff_rel']['max']:.2%} | "
                     f"{v['abs_energy_diff_rel']['mean']:.2%} | {v['within_2pct']:.0%} |")
        L.append("")
    if "synthetic" in res:
        s = res["synthetic"]
        L += ["## Synthetic inputs", "",
              f"{s['draws']} draws of `data/emulation_priors.json`: {s['rule_violations']} "
              f"consistency-rule violations. Researched values: {', '.join(s['researched_keys'])}. "
              f"Everything else drawn is synthetic.", ""]
    return "\n".join(L) + "\n"


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.make_network_figures import style
    style()
    FIG = OUT / "figures"
    FIG.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=200 if ext == "png" else None)
        plt.close(fig)
        print("  " + name)

    if "nominal" in res:
        x = np.sort(res["nominal"]["latency_samples_ms"])
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color="#1565C0", lw=1.6,
                label="engine (in-process)")
        h = res["nominal"]["http_latency_ms"]
        for q, ls in (("p50", ":"), ("p95", "--")):
            ax.axvline(h[q], color="#EF6C00", ls=ls, lw=1.1, label=f"HTTP {q} {h[q]:.1f} ms")
        ax.axvline(200, color="#C62828", lw=1.2, label="target p95 200 ms")
        ax.set_xscale("log")
        ax.set_xlabel("time to answer an order [ms]")
        ax.set_ylabel("cumulative share")
        ax.set_title("E1  Assignment latency, nominal day")
        ax.legend(loc="lower right")
        save(fig, "E1_latency_cdf")

    if "peaks" in res:
        pall = res["peaks"]["runs"]
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
        for disp, ls in (("greedy", "-"), ("batching", "--")):
            p = {k: v for k, v in pall.items() if v.get("dispatcher", "greedy") == disp}
            if not p:
                continue
            ks = sorted(p, key=lambda k: p[k]["multiplier"])
            mult = [p[k]["multiplier"] for k in ks]
            for u, c in (("emergency", "#C62828"), ("urgent", "#EF6C00"), ("routine", "#1565C0")):
                y = [p[k]["kpis_window"][f"{u}.response_p95_min"]["mean"] for k in ks]
                axs[0].plot(mult, y, ls, color=c, marker="o",
                            label=f"{u} ({disp})")
            axs[1].plot(mult, [p[k]["kpis_window"]["all.on_time_share"]["mean"] for k in ks],
                        ls, marker="o", color="#2E7D32", label=f"on-time share ({disp})")
            axs[1].plot(mult, [p[k]["share_on_time_ge_95pct"] for k in ks], ls, marker="s",
                        color="#6A1B9A", label=f"realizations on-time >= 95 % ({disp})")
            axs[2].plot(mult, [p[k]["queue_max_mean"] for k in ks], ls, marker="o",
                        color="#1565C0", label=f"queue max ({disp})")
            axs[2].plot(mult, [p[k]["latency_ms"]["p95"] * 100 for k in ks], ls, marker="s",
                        color="#EF6C00", label=f"latency p95 x100 [ms] ({disp})")
        for u, c in (("emergency", "#C62828"), ("urgent", "#EF6C00"), ("routine", "#1565C0")):
            axs[0].axhline(TARGET_MIN[u], color=c, lw=0.7, ls=":")
        axs[0].set_yscale("log")
        axs[0].set_xlabel("demand multiplier in 10:00-14:00")
        axs[0].set_ylabel("p95 response [min]")
        axs[0].legend(fontsize=8)
        axs[1].set_ylim(0, 1.05)
        axs[1].set_xlabel("demand multiplier")
        axs[1].legend(loc="lower left", fontsize=8)
        axs[2].set_xlabel("demand multiplier")
        axs[2].set_ylabel("orders / ms x100")
        axs[2].legend(loc="upper left", fontsize=8)
        fig.suptitle("E2  Demand peaks", y=1.02)
        fig.tight_layout()
        save(fig, "E2_peaks")

    if "congestion" in res:
        c = res["congestion"]["runs"]
        names = list(c)
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
        x = np.arange(len(names))
        axs[0].bar(x, [c[n]["traffic"]["hold_share"] * 100 for n in names], color=[
            "#6A1B9A" if c[n]["separation"]["strategy"] == "altitude_first" else "#1565C0"
            for n in names])
        axs[0].set_xticks(x, names, rotation=30)
        axs[0].set_ylabel("departures held [%]")
        ax2 = axs[0].twinx()
        ax2.plot(x, [c[n]["traffic"]["delay_s_per_flight"] for n in names], "o", color="#EF6C00")
        ax2.set_ylabel("delay per flight [s]", color="#EF6C00")
        axs[0].set_title("deconfliction (purple: altitude first)")
        axs[1].bar(x - 0.2, [c[n]["traffic"]["pad_queue_ground_s"] / 60 for n in names], 0.4,
                   color="#FFB300", label="pad queue, ground [min]")
        axs[1].bar(x + 0.2, [c[n]["traffic"]["pad_holding_air_s"] / 60 for n in names], 0.4,
                   color="#AD1457", label="holding in the air [min]")
        axs[1].set_xticks(x, names, rotation=30)
        axs[1].legend()
        axs[1].set_title("pads and holding")
        fig.suptitle("E3  Congestion: separation and strategy sweep", y=1.02)
        fig.tight_layout()
        save(fig, "E3_congestion")

    if "failure" in res:
        f = res["failure"]["kpis_after_failure"]
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        cases = list(f)
        for i, u in enumerate(("emergency", "urgent")):
            y = [f[k][f"{u}.response_p95_min"]["mean"] for k in cases]
            e = np.nan_to_num(np.array([f[k][f"{u}.response_p95_min"]["ci95"] for k in cases],
                                       dtype=float))      # null / NaN with one realization
            ax.bar(np.arange(len(cases)) + (i - 0.5) * 0.38, y, 0.38, yerr=e, capsize=3,
                   color=["#C62828", "#EF6C00"][i], label=u)
            ax.axhline(TARGETS[u], color=["#C62828", "#EF6C00"][i], ls="--", lw=0.9)
        ax.set_xticks(range(len(cases)), [c.replace("_", " ") for c in cases])
        ax.set_ylabel("p95 response after 11:00 [min]")
        ax.legend()
        ax.set_title("E4  Aircraft removed at 11:00")
        save(fig, "E4_failure")

    if "unknown" in res and res["unknown"]["rows"]:
        rows = [r for r in res["unknown"]["rows"] if r["opt_time_s"] and r["opt_source"] != "estimated"]
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, a, b, lab in ((axs[0], "est_time_s", "opt_time_s", "time [s]"),
                              (axs[1], "est_energy_wh", "opt_energy_wh", "energy [Wh]")):
            xs = [r[b] for r in rows]
            ys = [r[a] for r in rows]
            col = ["#2E7D32" if r["opt_feasible"] else "#C62828" for r in rows]
            ax.scatter(xs, ys, c=col, s=22)
            lim = [0, max(xs + ys) * 1.05] if xs else [0, 1]
            ax.plot(lim, lim, color="#555", lw=0.8)
            ax.set_xlabel(f"optimised {lab}")
            ax.set_ylabel(f"straight-line estimate {lab}")
        axs[0].set_title("red: infeasible once optimised")
        fig.suptitle("E5  Unknown destinations: estimate vs RAPTOR", y=1.02)
        fig.tight_layout()
        save(fig, "E5_unknown_destinations")

    if "cache" in res:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        for lab, c in (("same_seed", "#1565C0"), ("other_seed", "#EF6C00")):
            if lab in res["cache"]["runs"]:
                d = [r["de_rel"] * 100 for r in res["cache"]["runs"][lab]["rows"]]
                ax.hist(d, bins=20, alpha=0.7, color=c, label=lab.replace("_", " "))
        ax.axvspan(-2, 2, color="#2E7D32", alpha=0.08, label="±2 % tolerance")
        ax.set_xlabel("fresh − cached energy [%]")
        ax.set_ylabel("legs")
        ax.legend()
        ax.set_title("E6  Cache vs fresh optimisation")
        save(fig, "E6_cache_vs_optimize")


# ═══════════════════════════════════════════════════════════════════════

STEPS = ("synthetic", "nominal", "crosscheck", "peaks", "congestion", "failure",
         "determinism", "unknown", "cache")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=STEPS)
    ap.add_argument("--reps", type=int, default=syn.N_REALIZATIONS)
    ap.add_argument("--unknown-points", type=int, default=8)
    ap.add_argument("--cache-pairs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    rpath = OUT / "results.json"
    res = json.loads(rpath.read_text()) if rpath.exists() else {}
    if not a.figures_only:
        eng = build_engine()
        res["meta"] = {"leg_table": eng.legs_label, "leg_table_hash": eng.legs_hash,
                       "design": eng.design.open_bases, "fleet": eng.design.fleet,
                       "reps": a.reps, "date": time.strftime("%Y-%m-%d %H:%M")}
        for step in STEPS:
            if a.only and step not in a.only:
                continue
            t = time.time()
            if step == "synthetic":
                synthetic_check(res)
            elif step == "nominal":
                nominal(eng, a.reps, res)
            elif step == "crosscheck":
                crosscheck(eng, a.reps, res)
            elif step == "peaks":
                peaks(eng, a.reps, res)
            elif step == "congestion":
                congestion(eng, a.reps, res)
            elif step == "failure":
                failure(eng, a.reps, res)
            elif step == "determinism":
                determinism(eng, res)
            elif step == "unknown":
                unknown(eng, a.unknown_points, res, a.workers)
            elif step == "cache":
                cache_vs_optimize(eng, a.cache_pairs, res, a.workers)
            print(f"  [{step}: {time.time() - t:.0f} s]", flush=True)
            rpath.write_text(json.dumps(jsonable(res), indent=1))
    (OUT / "tables.md").write_text(tables(res), encoding="utf-8")
    figures(res)
    print(f"wrote {OUT.relative_to(REPO)}/results.json, tables.md, figures/")


if __name__ == "__main__":
    main()
