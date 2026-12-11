"""
Record scripted sessions of the live service (Product 5) for offline replay.

    python -m scripts.record_sessions                  # all sessions
    python -m scripts.record_sessions --only failure unknown

Each session loads a scenario into the real engine (the same code the
FastAPI service runs), drives its clock, and captures what a client would
see over the API:

* every event of the ``/v1/events`` stream (the WebSocket payload),
* the 4D trajectory (``/v1/trajectories/{leg_ref}``) of every leg flown,
  snapshotted when it is flown, so an estimate later replaced by an
  optimised route keeps its own geometry,
* every 4D reservation (fleet legs and background flights) with its time
  window, including those the traffic manager has since pruned,
* the fleet at the start (``/v1/fleet``), the KPIs and traffic metrics
  (``/v1/kpis``) every 10 emulated minutes, the temporary zones
  (``/v1/traffic``), and the answer (``POST /v1/orders``) to each order
  injected by the script.

Nothing is simulated twice or edited: the viewer replays these records.
Most of each day runs as fast as possible. While an optimisation job for
an injected order is pending, the clock runs at real time (1 emulated
second per wall second), as the live service would, so the replay shows
the optimised route arriving when it would have arrived.

Writes ``out/emulation/sessions/<name>.json`` and ``traj.json`` (shared
trajectories); ``scripts/build_showcase.py`` compacts them for the
showcase replay page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from raptor_service import orders as gen                            # noqa: E402
from raptor_service.engine import build_engine                      # noqa: E402
from raptor_service.schemas import OrderRequest, ScenarioRequest    # noqa: E402
from raptor_service.traffic import M_PER_DEG_LAT, TrafficManager    # noqa: E402

OUT = REPO / "out" / "emulation" / "sessions"
H = 3600.0
KPI_EVERY_S = 600.0

SESSIONS = {
    "nominal": dict(
        title="Nominal day",
        story="A normal day of generated orders. Every departure books a 4D "
              "reservation; the destination pad is booked before take-off.",
        scenario=dict(name="nominal")),
    "peak": dict(
        title="Demand peak ×3",
        story="Between 10:00 and 14:00 demand triples, and the extra blood and "
              "emergency-kit orders are 80 % emergencies. The queue builds and "
              "drains.",
        scenario=dict(name="peak x3", surges=[
            dict(t_start_s=10 * H, t_end_s=14 * H, multiplier=3,
                 order_types=["medication", "lab_sample"]),
            dict(t_start_s=10 * H, t_end_s=14 * H, multiplier=3,
                 order_types=["blood_product", "emergency_kit"],
                 urgency_split={"routine": 0, "urgent": 0.2, "emergency": 0.8})])),
    "congestion": dict(
        title="Shared airspace",
        story="Helicopters, other operators' drones and temporary no-fly zones "
              "share the sky, with 150 m horizontal separation. Departures are "
              "held or moved to another altitude layer.",
        scenario=dict(name="congestion", background_traffic=True,
                      separation=dict(horizontal_m=150, vertical_m=20,
                                      time_buffer_s=60))),
    "failure": dict(
        title="Aircraft failures at 11:00",
        story="Two aircraft fail at 11:00. Their orders go back to the "
              "dispatcher and are reassigned to the rest of the fleet.",
        scenario=dict(name="aircraft failure", failures=[dict(t_s=11 * H),
                                                         dict(t_s=11 * H)])),
    "unknown": dict(
        title="Orders to unmapped points",
        story="Orders to points with no precomputed route. Each is answered at "
              "once on a straight-line estimate; the terrain-aware route is "
              "optimised in the background and replaces it.",
        scenario=dict(name="unknown destinations"),
        inject=[(9.0 * H, "emergency_kit", "emergency", 1.5),
                (11.5 * H, "medication", "urgent", 1.0),
                (14.0 * H, "blood_product", "emergency", 1.2),
                (16.5 * H, "medication", "urgent", 1.0)]),
}


class Recorder:
    def __init__(self, eng, traj: dict):
        self.eng = eng
        self.traj = traj              # key -> trajectory (shared across sessions)
        self.events = []
        self.reservations = []        # dict per reservation, in creation order
        self._live = {}               # id(Reservation) -> index in reservations

    # trajectories ------------------------------------------------------------
    def snap(self, leg_ref: str):
        if not leg_ref:
            return None
        try:
            tr = self.eng.trajectory(leg_ref)
        except KeyError:
            return None
        c = [[round(x, 6), round(y, 6), round(z, 1)] for x, y, z in tr["geometry"]["coordinates"]]
        off = [round(t, 1) for t in tr["properties"]["t_offset_s"]]
        h = hashlib.sha1(json.dumps([c, off]).encode()).hexdigest()[:8]
        key = f"{leg_ref}#{h}"
        if key not in self.traj:
            p = tr["properties"]
            self.traj[key] = {"leg_ref": leg_ref, "from": p["from_id"], "to": p["to_id"],
                              "c": c, "t": off, "source": p["source"],
                              "geometry_source": p["geometry_source"],
                              "time_s": round(p["time_s"], 1),
                              "distance_km": round(p["distance_km"], 3),
                              "waiver_m": p["waiver_m"]}
        return key

    # event stream ------------------------------------------------------------
    def on_event(self, d: dict) -> None:
        d = dict(d)
        if d.get("type") == "takeoff" and d.get("leg_ref"):
            d["traj"] = self.snap(d["leg_ref"])
        self.events.append(d)

    # reservations ------------------------------------------------------------
    def wrap_traffic(self):
        rec = self
        orig = TrafficManager._reserve

        def _reserve(tm, owner, kind, ts, xyz, h, v, leg_ref="", offset=0.0,
                     tentative=False, t0=None, t1=None):
            for x in tm.reservations:      # tentative ones this call replaces
                if x.owner == owner and x.tentative and id(x) in rec._live:
                    rec.reservations[rec._live.pop(id(x))]["replaced"] = True
            r = orig(tm, owner, kind, ts, xyz, h, v, leg_ref, offset, tentative, t0, t1)
            d = {"owner": owner, "kind": kind, "t0": round(r.t0, 1), "t1": round(r.t1, 1),
                 "h_m": r.h_m, "v_m": r.v_m, "alt_offset_m": r.alt_offset_m,
                 "tentative": bool(tentative)}
            if kind == "fleet":
                d["traj"] = rec.snap(leg_ref)
            else:                          # background: local metres back to lat/lon
                lon = r.xyz[:, 0] / tm._kx + tm.lon0
                lat = r.xyz[:, 1] / M_PER_DEG_LAT + tm.lat0
                idx = sorted({0, len(lat) // 3, 2 * len(lat) // 3, len(lat) - 1})
                d["c"] = [[round(float(lon[i]), 6), round(float(lat[i]), 6),
                           round(float(r.xyz[i, 2]), 1)] for i in idx]
                d["ct"] = [round(float(r.ts[i]), 1) for i in idx]
            rec._live[id(r)] = len(rec.reservations)
            rec.reservations.append(d)
            return r

        TrafficManager._reserve = _reserve
        return lambda: setattr(TrafficManager, "_reserve", orig)


def kpi_snapshot(eng) -> dict:
    k, t = eng.kpis(), eng.traffic_metrics()
    u = k.get("by_urgency", {})

    def g(name, key):
        v = (u.get(name) or {}).get(key)
        return None if v is None or v != v else round(float(v), 4)
    return {"t": round(eng.sim.t, 1),
            "created": (u.get("all") or {}).get("created"),
            "delivered": (u.get("all") or {}).get("delivered"),
            "on_time": g("all", "on_time_share"),
            "p95": {x: g(x, "response_p95_min") for x in ("emergency", "urgent", "routine")},
            "queue_max": k.get("queue_max"),
            "utilisation": round(float(k.get("utilisation_mean") or 0), 4),
            "holds": t.get("holds"), "delay_min": round((t.get("delay_s_total") or 0) / 60, 1),
            "altitude_changes": t.get("altitude_changes"),
            "reroutes": t.get("reroute_requests"),
            "pad_air_min": round((t.get("pad_holding_air_s") or 0) / 60, 1),
            "priority_landings": t.get("reserve_priority_landings"),
            "below_reserve": t.get("landings_below_reserve"),
            "min_landing_soc": t.get("min_landing_soc")}


def record(name: str, spec: dict, traj: dict, workers: int) -> dict:
    from raptor_service.jobs import JobManager
    jobs = JobManager(workers=workers, cache_dir=tempfile.mkdtemp(prefix="raptor_rec_")) \
        if spec.get("inject") else None
    eng = build_engine(jobs=jobs)
    rec = Recorder(eng, traj)
    restore = rec.wrap_traffic()
    wall0 = time.time()
    try:
        eng.subscribers.append(rec.on_event)
        info = eng.load_scenario(ScenarioRequest(seed=0, **spec["scenario"]))
        info = info.model_dump() if hasattr(info, "model_dump") else dict(info)
        fleet0 = [a.model_dump() for a in eng.fleet().aircraft]
        kpis, injected = [], []
        inject = sorted(spec.get("inject", []))
        pts = gen.arbitrary_points(len(inject), 4242, inside=eng.in_dem,
                                   prohibited=eng.in_prohibited) if inject else []
        horizon = eng.sim.horizon
        t_next = KPI_EVERY_S
        while not eng.finished and eng.sim.t < horizon:
            pending = [j for j in (eng.jobs.jobs.values() if eng.jobs else []) if not j.applied]
            if pending:                    # real time while a job is running
                time.sleep(0.5)
                tgt = eng.sim.t + 0.5
            else:
                tgt = min(t_next, inject[0][0] if inject else horizon, horizon)
            eng.advance_to(tgt)
            while inject and eng.sim.t >= inject[0][0] - 1e-6:
                t_i, otype, urg, kg = inject.pop(0)
                lat, lon = pts[len(injected)]
                w = time.time()
                a = eng.create_order(OrderRequest(order_type=otype, urgency=urg,
                                                  destination_latlon={"lat": lat, "lon": lon},
                                                  payload_kg=kg, client_ref="recorded-session"))
                a = a.model_dump()
                injected.append({"t": round(eng.sim.t, 1), "lat": lat, "lon": lon,
                                 "order_id": a["order_id"], "job_id": a.get("job_id"),
                                 "submitted_wall": w, "answer": a,
                                 "estimate_trajs": [rec.snap(lp["leg_ref"]) for lp in a["legs"]]})
            if eng.sim.t >= t_next - 1e-6:
                kpis.append(kpi_snapshot(eng))
                t_next += KPI_EVERY_S
        if not eng.finished:
            eng.finish()
        kpis.append(kpi_snapshot(eng))
        for inj in injected:               # what the optimisation changed
            st = eng.jobs.status(inj["job_id"]) if inj["job_id"] else {}
            upd = next((e for e in rec.events if e.get("type") == "assignment_updated"
                        and e.get("order_id") == inj["order_id"]
                        and "optimized" in str((e.get("data") or {}).get("reason", ""))), None)
            final = eng.assignment(inj["order_id"]).model_dump()
            inj.update({"job_wall_s": st.get("wall_time_s"), "job_status": st.get("status"),
                        "t_optimised": upd["t"] if upd else None,
                        "final": final,
                        "optimised_trajs": [rec.snap(lp["leg_ref"]) for lp in final["legs"]]})
        zones = [z.__dict__ for z in eng.traffic.zones] if eng.traffic else []
        health = eng.health()
    finally:
        restore()
        if jobs is not None:
            jobs.shutdown()
    return {"name": name, "title": spec["title"], "story": spec["story"],
            "scenario_request": spec["scenario"], "scenario_info": info, "health": health,
            "fleet0": fleet0, "events": rec.events,
            "reservations": [r for r in rec.reservations if not r.get("replaced")],
            "zones": zones, "kpis": kpis, "injected": injected,
            "recorded_wall_s": round(time.time() - wall0, 1),
            "provenance": "Recorded from raptor_service.engine (the service's engine) with "
                          "seed 0, realization 0. Demand, fleet, ground times and background "
                          "traffic are synthetic draws (see scenario_info.synthetic_inputs)."}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="*", choices=list(SESSIONS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tp = OUT / "traj.json"
    traj = json.loads(tp.read_text()) if tp.exists() else {}
    for name in a.only or list(SESSIONS):
        t = time.time()
        res = record(name, SESSIONS[name], traj, a.workers)
        (OUT / f"{name}.json").write_text(json.dumps(res, separators=(",", ":")))
        tp.write_text(json.dumps(traj, separators=(",", ":")))
        k = res["kpis"][-1]
        print(f"{name}: {len(res['events'])} events, {len(res['reservations'])} reservations, "
              f"{k['delivered']}/{k['created']} delivered, on time {k['on_time']}, "
              f"holds {k['holds']}, {len(res['injected'])} injected, {time.time() - t:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
