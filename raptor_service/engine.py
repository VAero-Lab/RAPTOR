"""
The engine: RAPTOR's network layer running live (Product 5 §2, §5.1).

One :class:`Engine` holds the static world — facilities, the Product 4
leg table, the network design — and one running scenario: a live
:class:`raptor.network.simulation.Simulation` advanced by the emulation
clock, a :class:`TrafficManager` consulted before every departure, and
the async optimisation jobs for unseen origin-destination pairs.

It is HTTP-free and testable on its own; ``raptor_service.app`` is a thin
FastAPI layer over it.

How an order is answered
------------------------
1. The request is resolved to a Product 4 :class:`Order`: pick-up and
   drop-off facilities (or *virtual nodes* for lat/lon points), payload,
   deadline. Without an origin, the supplier comes from the Product 4
   flow rules (nearest reachable blood bank, pharmacy, ...).
2. Any leg the order may need that the table lacks (a virtual node, a
   pair never built) is added at once as a straight-line **estimate**
   for every open base, and an optimisation job is queued for it.
3. The order is submitted to the simulator at the current emulation time
   and the dispatcher runs (the same code as the Product 4 batch runs).
4. The answer is built from what the dispatcher did: ``assigned`` (an
   aircraft is committed; ETAs from its mission plan), ``queued`` (no
   aircraft free; the planned mission from the best base, no ETA yet) or
   ``failed``.

Re-planning (v1): the dispatcher reconsiders every queued order on each
new order, aircraft release, repair, end of a no-fly window and batch
tick. An order is committed to an aircraft only when that aircraft can
leave, so "unstarted assignments" are the queue; once committed, a
mission keeps its plan and only its ETAs move (``assignment_updated``
events on traffic holds, pad waits and optimised routes).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from raptor.network.demand import (DAY_S, DemandAssumptions, Order,
                                   route_order)
from raptor.network.dispatch import (BatchingDispatcher, GreedyDispatcher,
                                     OpsParams, plan_route)
from raptor.network.events import EVENT_SCHEMA_VERSION, EventLog, EventType
from raptor.network.kpis import compute_kpis
from raptor.network.leg_table import (LegTable, add_estimated_pair,
                                      absorb_result)
from raptor.network.simulation import NetworkConfig, SimConfig, Simulation

from . import orders as gen
from . import synthetic as syn
from .clock import EmulationClock
from .schemas import (Assignment, AircraftState, Compliance, Fleet, LegPlan,
                      ScenarioInfo, ScenarioRequest, Waypoint)
from .traffic import TempZone, TrafficManager, TrafficParams

LEVEL_RANK = {"compliant": 0, "estimated": 1, "advisory": 1,
              "requires_waiver": 2, "requires_authorization": 2,
              "non_compliant": 3}


class OrderError(ValueError):
    """A request the engine cannot turn into an order (HTTP 422)."""


def table_hash(legs: LegTable) -> str:
    """Short hash identifying the leg table's inputs (fingerprint +
    config), or its keys for a table built without one."""
    blob = json.dumps({"fp": legs.meta.get("fingerprint"),
                       "cfg": legs.meta.get("config"),
                       "n": len(legs.entries) if not legs.meta.get("fingerprint") else None},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass
class _Commit:
    """What the dispatcher committed for one order."""
    t: float
    aircraft_id: str
    base_id: str
    route: object
    soc0: float
    preflight_s: float
    delay_s: float = 0.0              # traffic holds and pad waits since
    source_over: Optional[str] = None


class Engine:
    def __init__(self, facilities, legs: LegTable, design, *,
                 legs_label: str = "", ops: OpsParams = None,
                 priors: dict = None, dem=None, airspace=None,
                 jobs=None, assumptions: DemandAssumptions = None,
                 zones=None):
        self.facilities = list(facilities)
        self.fac = {f.id: f for f in self.facilities}
        self.legs = legs
        self.legs_label = legs_label
        self.design = design
        self.base_ops = ops or OpsParams()
        self.priors = priors or syn.load_priors()
        self.assumptions = assumptions or DemandAssumptions()
        self.zones = zones                 # demand zones (None: DMQ parishes)
        self._dem, self._air = dem, airspace
        self.jobs = jobs
        self.clock = EmulationClock()
        self.subscribers: List[Callable[[dict], None]] = []
        self.sim: Optional[Simulation] = None
        self.scenario: Optional[ScenarioRequest] = None
        self.legs_hash = table_hash(legs)
        self.max_payload = max(legs.payload_classes)

    # ── lazily loaded terrain / airspace ───────────────────────────────
    @property
    def dem(self):
        if self._dem is None:
            from raptor.dem import DEMInterface, find_dem
            self._dem = DEMInterface(find_dem())
        return self._dem

    @property
    def airspace(self):
        if self._air is None:
            from raptor.airspace import build_airspace
            self._air = build_airspace(self.dem)
        return self._air

    def elevation(self, lat: float, lon: float) -> float:
        try:
            z = float(self.dem.elevation(lat, lon))
            if math.isfinite(z):
                return z
        except Exception:
            pass
        f = min(self.facilities, key=lambda f: (f.lat - lat) ** 2 + (f.lon - lon) ** 2)
        return float(f.ground_elev or 2800.0)

    def in_prohibited(self, lat: float, lon: float) -> bool:
        from raptor.regulations import PermissionClass
        return any(z.permission == PermissionClass.PROHIBITED
                   and z.horizontal_contains(lat, lon)
                   for z in self.airspace.active_zones())

    def in_dem(self, lat: float, lon: float) -> bool:
        try:
            return math.isfinite(float(self.dem.elevation(lat, lon)))
        except Exception:
            return False

    # ═══════════════════════════════════════════════════════════════════
    # SCENARIO
    # ═══════════════════════════════════════════════════════════════════
    def load_scenario(self, req: ScenarioRequest,
                      inputs: syn.EmulationInputs = None) -> ScenarioInfo:
        self.scenario = req
        self.inputs = inputs or syn.draw(req.realization, self.priors)
        self.ops = (self.inputs.ops_params(self.base_ops) if getattr(req, "ops_from_priors", False)
                    else self.base_ops)
        from dataclasses import replace
        self.ops = replace(self.ops, wind_case=req.wind_case)
        fleet = {b: max(int(n) + req.fleet_delta, 1 if n else 0)
                 for b, n in self.design.fleet.items()}
        net = NetworkConfig(list(self.design.open_bases), fleet,
                            dict(self.design.assignment))
        generated = []
        if req.generate_orders:
            generated, _ = gen.generate(self.facilities, self.legs, req, self.priors,
                                        self.assumptions, self.zones)
        nofly = [tuple(w) for w in req.no_fly]
        synthetic_inputs = []
        if req.weather:
            nofly += self.inputs.rain_windows(req.duration_s / DAY_S, req.seed)
            nofly += self.inputs.wind_windows(req.duration_s / DAY_S, req.seed)
            synthetic_inputs += ["weather.*"]
        nofly = _merge(nofly)
        self.traffic = None
        n_bg = 0
        if req.traffic:
            tp = self.inputs.traffic_params(
                horizontal_m=req.separation.horizontal_m,
                vertical_m=req.separation.vertical_m,
                time_buffer_s=req.separation.time_buffer_s,
                strategy=req.separation.strategy)
            c = self.design.open_bases
            lat0 = float(np.mean([self.fac[b].lat for b in c])) if c else -0.2
            lon0 = float(np.mean([self.fac[b].lon for b in c])) if c else -78.5
            self.traffic = TrafficManager(tp, (lat0, lon0))
            for z in req.temp_zones:
                self.traffic.add_zone(TempZone(z.centre.lat, z.centre.lon,
                                               z.radius_km * 1000, z.t_start_s,
                                               z.t_end_s, z.label))
            if req.background_traffic:
                n_bg = self._background(req)
                synthetic_inputs += ["background_traffic.*"]
            synthetic_inputs += ["separation.*"]
        disp = {"greedy": GreedyDispatcher, "batching": BatchingDispatcher}[req.dispatcher]()
        cfg = SimConfig(duration_s=req.duration_s, seed=req.seed,
                        leg_noise_sigma=req.leg_noise_sigma, mtbf_h=req.mtbf_h,
                        no_fly_windows=list(nofly),
                        batch_interval_s=(self.ops.batch_interval_s
                                          if req.dispatcher == "batching" else None),
                        label=f"service/{req.name}/seed{req.seed}")
        self.sim = Simulation(self.facilities, self.legs, net, generated, disp,
                              self.ops, cfg, traffic=self.traffic)
        self.sim.log.meta.update({"service": True, "scenario": req.model_dump(),
                                  "emulation_inputs_seed": self.inputs.seed,
                                  "leg_table_hash": self.legs_hash})
        rng = np.random.default_rng([req.seed, 9100])
        ac_ids = sorted(self.sim.aircraft)
        for f in req.failures:
            aid = f.aircraft_id or (ac_ids[int(rng.integers(len(ac_ids)))] if ac_ids else None)
            if aid:
                self.sim.fail_aircraft_at(aid, f.t_s)
        self._orders_meta: Dict[str, dict] = {}
        self._commits: Dict[str, _Commit] = {}
        self._history: Dict[str, List[dict]] = {}
        self._where: Dict[str, str] = {a: self.sim.aircraft[a].base_id for a in ac_ids}
        self._optimized_refs: set = set()
        self._job_of_order: Dict[str, str] = {}
        self._virtual: Dict[str, SimpleNamespace] = {}
        self.latencies_ms: List[float] = []
        self.replans = 0
        self._queued: set = set()
        self._n_manual = 0
        self.sim.log.listeners.append(self._on_event)
        self.clock.reset()
        self.sim.start()
        synth = sorted(set(synthetic_inputs + (["ground_ops.*"] if getattr(
            req, "ops_from_priors", False) else []) + (["catalogue"] if req.use_catalogue else [])))
        self.synthetic_inputs = synth
        return ScenarioInfo(name=req.name, seed=req.seed, realization=req.realization,
                            n_generated_orders=len(generated),
                            open_bases=list(net.open_bases), fleet=fleet,
                            synthetic_inputs=synth, background_flights=n_bg,
                            temp_zones=len(self.traffic.zones) if self.traffic else 0,
                            no_fly_windows=[(float(a), float(b)) for a, b in nofly])

    def _background(self, req) -> int:
        """Background flights (helicopters, other drones) and random
        temporary zones, drawn from the priors and reserved before any
        fleet leg."""
        inp = self.inputs
        bt = self.priors["background_traffic"]
        rng = np.random.default_rng([req.seed, 9200])
        days = req.duration_s / DAY_S
        hosp = [f for f in self.facilities if (f.care_level or 0) >= 2]
        pads = bt["helipads"]["value"]
        n = 0

        def fly(owner, a, b, agl, speed, tube, t0):
            za = self.elevation(a[0], a[1])
            zb = self.elevation(b[0], b[1])
            z = max(za, zb) + agl
            km = _km(a[0], a[1], b[0], b[1])
            dur = km * 1000 / speed + 60.0
            wp = [[a[0], a[1], za, 0, 0, "VTOL_ASCEND"], [a[0], a[1], z, agl, 30, "FW_CRUISE"],
                  [b[0], b[1], z, agl, dur - 30, "VTOL_DESCEND"], [b[0], b[1], zb, 0, dur, "END"]]
            self.traffic.reserve_background(owner, wp, t0, dur, tube[0], tube[1])

        nh = rng.poisson(inp["background_traffic.helicopter_flights_per_day"] * days)
        for k in range(nh):
            p = pads[int(rng.integers(len(pads)))]
            h = hosp[int(rng.integers(len(hosp)))] if hosp else self.facilities[0]
            a, b = (p["lat"], p["lon"]), (h.lat, h.lon)
            if rng.random() < 0.5:
                a, b = b, a
            fly(f"heli-{k}", a, b, float(rng.uniform(*_lohi(bt["helicopter_agl_m"]))),
                float(rng.uniform(*_lohi(bt["helicopter_speed_ms"]))),
                bt["helicopter_tube_m"]["value"],
                float(rng.uniform(6 * 3600, 20 * 3600) + 86400 * int(rng.integers(max(int(math.ceil(days)), 1)))))
            n += 1
        nd = rng.poisson(inp["background_traffic.other_drone_flights_per_day"] * days)
        fs = [f for f in self.facilities if f.in_dem]
        for k in range(nd):
            f1, f2 = (fs[i] for i in rng.choice(len(fs), 2, replace=False))
            fly(f"drone-{k}", (f1.lat, f1.lon), (f2.lat, f2.lon),
                float(rng.uniform(*_lohi(bt["other_drone_agl_m"]))),
                float(rng.uniform(*_lohi(bt["other_drone_speed_ms"]))),
                (self.traffic.p.horizontal_m, self.traffic.p.vertical_m),
                float(rng.uniform(7 * 3600, 19 * 3600)))
            n += 1
        nz = rng.poisson(inp["background_traffic.temporary_zones_per_day"] * days)
        for k in range(nz):
            f = fs[int(rng.integers(len(fs)))]
            t0 = float(rng.uniform(8 * 3600, 18 * 3600))
            dur = float(rng.uniform(*_lohi(bt["temporary_zone_duration_h"]))) * 3600
            self.traffic.add_zone(TempZone(f.lat, f.lon,
                                           float(rng.uniform(*_lohi(bt["temporary_zone_radius_km"]))) * 1000,
                                           t0, t0 + dur, f"temporary zone {k}"))
        return n

    # ═══════════════════════════════════════════════════════════════════
    # EVENTS
    # ═══════════════════════════════════════════════════════════════════
    def _on_event(self, e) -> None:
        d = e.to_dict()
        if e.order_id:
            self._history.setdefault(e.order_id, []).append(
                {"t": d["t"], "type": e.type, **({"aircraft_id": e.aircraft_id}
                                                 if e.aircraft_id else {})})
        if e.aircraft_id and e.facility_id:
            self._where[e.aircraft_id] = e.facility_id
        if e.type == EventType.ORDER_QUEUED.value:
            self._queued.add(e.order_id)
        elif e.type == EventType.ORDER_ASSIGNED.value:
            if e.order_id in self._queued:
                self.replans += 1
            a = self.sim.aircraft[e.aircraft_id]
            o = self.sim.orders[e.order_id]
            self._commits[e.order_id] = _Commit(
                e.t, a.id, a.base_id, a.route, a.soc,
                self.ops.preflight(min((x.urgency for x in a.orders),
                                       key=lambda u: {"emergency": 0, "urgent": 1,
                                                      "routine": 2}[u])))
        elif e.type in (EventType.TRAFFIC_HOLD.value, EventType.PAD_WAIT.value) \
                and e.aircraft_id:
            a = self.sim.aircraft[e.aircraft_id]
            delay = float(e.data.get("until", e.t)) - e.t
            if delay > 1e-6:
                for o in a.orders:
                    c = self._commits.get(o.id)
                    if c is None or self.sim.status.get(o.id) == "delivered":
                        continue
                    c.delay_s += delay
                    self._emit_update(o.id, e.type, delay)
        for f in list(self.subscribers):
            f(d)

    def _emit_update(self, oid: str, why: str, delay_s: float = 0.0, **extra) -> None:
        asg = self.assignment(oid)
        self.sim.log.emit(self.sim.t, EventType.ASSIGNMENT_UPDATED, order_id=oid,
                          aircraft_id=asg.aircraft_id, base_id=asg.base_id,
                          data={"reason": why, "delay_s": round(delay_s, 1),
                                "eta_delivery": asg.eta_delivery,
                                "source": asg.source, **extra})

    # ═══════════════════════════════════════════════════════════════════
    # ORDERS
    # ═══════════════════════════════════════════════════════════════════
    def _virtual_node(self, lat: float, lon: float, kind: str = "pt") -> SimpleNamespace:
        key = f"{lat:.6f},{lon:.6f}"
        for v in self._virtual.values():
            if v.key == key:
                return v
        vid = f"{kind}-{len(self._virtual) + 1:04d}"
        v = SimpleNamespace(id=vid, key=key, lat=float(lat), lon=float(lon),
                            ground_elev=self.elevation(lat, lon), n_pads=0,
                            landing_area="none", care_level=0, in_dem=True,
                            has_blood_bank=False, has_clinical_lab=False)
        self._virtual[vid] = v
        self.sim.fac[vid] = v
        return v

    def _node(self, fid: str):
        return self.sim.fac.get(fid)

    def _rec(self, n) -> dict:
        return {"id": n.id, "lat": float(n.lat), "lon": float(n.lon),
                "ground_elev": float(n.ground_elev if n.ground_elev is not None
                                     else self.elevation(n.lat, n.lon))}

    def _ensure_pairs(self, nodes: List[str]) -> List[Tuple[str, str]]:
        """Estimated legs for every pair among ``nodes`` and the open
        bases that the table lacks. Returns the pairs added."""
        ids = list(dict.fromkeys(list(self.sim.net.open_bases) + nodes))
        added = []
        p0 = min(self.legs.payload_classes)
        for a in ids:
            for b in ids:
                if a == b or (a in self.sim.net.open_bases and b in self.sim.net.open_bases):
                    continue
                if self.legs.leg(a, b, p0) is None:
                    add_estimated_pair(self.legs, self._rec(self._node(a)),
                                       self._rec(self._node(b)))
                    added.append((a, b))
        return added

    def create_order(self, req) -> Assignment:
        """Answer one :class:`OrderRequest`; see the module docstring."""
        w0 = time.perf_counter()
        sim = self.sim
        if sim is None:
            raise OrderError("no scenario loaded: POST /v1/sim/scenario first")
        now = sim.t
        t = max(float(req.requested_at) if req.requested_at is not None else now, now)
        if req.payload_kg > self.max_payload + 1e-9:
            raise OrderError(f"payload {req.payload_kg} kg exceeds the vehicle's "
                             f"{self.max_payload} kg")
        pre_added: List[Tuple[str, str]] = []
        # destination
        if req.destination_facility_id is not None:
            dest = self._node(req.destination_facility_id)
            if dest is None:
                raise OrderError(f"unknown facility {req.destination_facility_id!r}")
        else:
            ll = req.destination_latlon
            if not self.in_dem(ll.lat, ll.lon):
                raise OrderError("destination outside the terrain model (DMQ DEM)")
            dest = self._virtual_node(ll.lat, ll.lon)
        # origin
        if req.origin_facility_id is not None:
            orig = self._node(req.origin_facility_id)
            if orig is None:
                raise OrderError(f"unknown facility {req.origin_facility_id!r}")
        elif req.origin_latlon is not None:
            orig = self._virtual_node(req.origin_latlon.lat, req.origin_latlon.lon)
        elif req.order_type == "lab_sample":
            raise OrderError("lab_sample needs an origin (where the sample is taken)")
        elif dest.id in self.fac:
            r = route_order(req.order_type, self.fac[dest.id], self.facilities,
                            lambda a, b: self.legs.usable(a, b, self.max_payload))
            if r is None:
                raise OrderError(f"{dest.id} supplies itself for {req.order_type}")
            orig = self._node(r[0])
        else:
            pre_added = self._ensure_pairs([dest.id])
            orig = self._node(self._best_base_for(dest.id))
        if orig.id == dest.id:
            raise OrderError("origin and destination are the same")
        # consistency rules (§6.1) where the attributes are known
        if req.order_type == "blood_product" and getattr(orig, "has_blood_bank", None) is False:
            raise OrderError(f"blood products come only from a blood bank; "
                             f"{orig.id} has none")
        if req.order_type == "lab_sample" and getattr(dest, "has_clinical_lab", None) is False:
            raise OrderError(f"lab samples go only to a clinical laboratory; "
                             f"{dest.id} has none")
        requester = orig.id if req.order_type == "lab_sample" else dest.id
        added = list(dict.fromkeys(pre_added + self._ensure_pairs([orig.id, dest.id])))
        job_id = None
        if added and self.jobs is not None:
            job_id = self.jobs.submit(self, added)
        deadline = (float(req.deadline) if req.deadline is not None else
                    t + self.assumptions.response_target_s[req.urgency])
        tags = ["manual"] + ([f"item:{req.item_id}"] if req.item_id else []) + \
               ([f"client:{req.client_ref}"] if req.client_ref else [])
        if req.item_id:
            cat = syn.catalogue(self.priors).get(req.item_id)
            if cat is None:
                raise OrderError(f"unknown catalogue item {req.item_id!r}")
            deadline, hard = syn.item_deadline(cat, t, deadline)
            if hard:
                tags.append("cold_chain")
        self._n_manual += 1
        o = Order(f"m{self._n_manual:05d}", t, req.order_type, req.urgency,
                  requester, orig.id, dest.id, round(float(req.payload_kg), 3),
                  deadline, tags)
        if job_id:
            self._job_of_order[o.id] = job_id
            self.jobs.attach(job_id, o.id)
        sim.submit_order(o)
        if t <= sim.t + 1e-9:
            sim.advance_until(sim.t)
        asg = self.assignment(o.id, pending_order=o)
        ms = (time.perf_counter() - w0) * 1000.0
        self.latencies_ms.append(ms)
        return asg.model_copy(update={"latency_ms": round(ms, 3), "job_id": job_id})

    def _best_base_for(self, node_id: str) -> str:
        best, bt = None, math.inf
        for b in self.sim.net.open_bases:
            e = self.legs.leg(b, node_id, 0.0)
            if e is not None and e.feasible and e.time_s < bt:
                best, bt = b, e.time_s
        if best is None:
            raise OrderError(f"no open base can reach {node_id}")
        return best

    def cancel_order(self, oid: str) -> bool:
        return self.sim.cancel_order(oid)

    def fail_aircraft(self, aid: str) -> None:
        if aid not in self.sim.aircraft:
            raise KeyError(aid)
        self.sim.fail_aircraft_now(aid)
        self.sim.advance_until(self.sim.t)

    def add_temp_zone(self, z: TempZone) -> None:
        if self.traffic is None:
            raise OrderError("traffic is off in this scenario")
        self.traffic.add_zone(z)

    # ═══════════════════════════════════════════════════════════════════
    # ANSWERS
    # ═══════════════════════════════════════════════════════════════════
    def _leg_plan(self, a: str, b: str, payload: float) -> Tuple[LegPlan, object]:
        e = self.legs.leg(a, b, payload, self.ops.wind_case)
        g = self.legs.geometry(e.leg_ref)
        src = self._source(e)
        wps = []
        if g is not None:
            scale = e.time_s / max(g.time_s, 1e-9)
            for r in g.waypoints:
                agl = float(r[3])
                wps.append(Waypoint(lat=float(r[0]), lon=float(r[1]), alt_amsl=float(r[2]),
                                    agl=agl if math.isfinite(agl) else None,
                                    t_offset_s=round(float(r[4]) * scale, 2),
                                    segment_type=str(r[5])))
        return LegPlan(leg_ref=e.leg_ref, from_id=a, to_id=b, payload_kg=float(payload),
                       waypoints=wps, energy_wh=float(e.energy_wh),
                       time_s=float(e.time_s), source=src), e

    def _source(self, e) -> str:
        if e.source == "estimated":
            return "estimated"
        if e.leg_ref in self._optimized_refs:
            return "optimized"
        return "cache"

    def _route_answer(self, route, soc0: float):
        plans, entries = [], []
        for (a, b, p) in route.legs:
            lp, e = self._leg_plan(a, b, p)
            plans.append(lp)
            entries.append(e)
        if not entries:
            return plans, None, "cache", 0.0, 0.0
        lvl = max((e.compliance_level for e in entries),
                  key=lambda s: LEVEL_RANK.get(s, 2))
        comp = Compliance(level=lvl, safe=all(e.safe for e in entries),
                          blocked=any(e.blocked for e in entries),
                          waiver_m=float(max(e.waiver_m for e in entries)),
                          max_agl_m=float(max(e.max_agl_m for e in entries)))
        srcs = {lp.source for lp in plans}
        src = "estimated" if "estimated" in srcs else (
            "optimized" if "optimized" in srcs else "cache")
        return plans, comp, src, sum(lp.time_s for lp in plans), sum(lp.energy_wh for lp in plans)

    def assignment(self, oid: str, pending_order: Order = None) -> Assignment:
        sim = self.sim
        st = sim.status.get(oid)
        o = sim.orders.get(oid) or pending_order
        if o is None:
            raise KeyError(oid)
        agl = bool(self.legs.meta.get("agl_enforced", False))
        if st in (None, "pending"):
            best = None
            for b in self._bases_for(o):
                r = plan_route(b, [o], self.legs, self.ops)
                if r.feasible and (best is None or r.time_s < best[1].time_s):
                    best = (b, r)
            if best is None:
                reason = "scheduled" if st is None else "no feasible mission"
                return Assignment(order_id=oid, status="queued", agl_enforced=agl,
                                  source="estimated" if self._has_estimate(o) else "cache",
                                  deadline=o.deadline_s, reason=reason)
            plans, comp, src, ft, ew = self._route_answer(best[1], 1.0)
            return Assignment(order_id=oid, status="queued", base_id=best[0], legs=plans,
                              flight_time_s=round(ft, 1), energy_wh=round(ew, 2),
                              soc_after=round(1.0 - best[1].energy_frac, 4),
                              compliance=comp, agl_enforced=agl, source=src,
                              deadline=o.deadline_s,
                              reason="scheduled" if st is None else "waiting for an aircraft")
        if st == "failed":
            ev = [h for h in self._history.get(oid, []) if h["type"] == "order_failed"]
            reason = ""
            for e in reversed(sim.log.events):
                if e.order_id == oid and e.type == EventType.ORDER_FAILED.value:
                    reason = e.data.get("reason", "")
                    break
            return Assignment(order_id=oid, status="failed", agl_enforced=agl,
                              source="cache", deadline=o.deadline_s, reason=reason)
        if st == "cancelled":
            return Assignment(order_id=oid, status="cancelled", agl_enforced=agl,
                              source="cache", deadline=o.deadline_s)
        c = self._commits[oid]
        plans, comp, src, ft, ew = self._route_answer(c.route, c.soc0)
        dep = c.t + c.preflight_s
        eta = dep + self._eta_offset(c.route, plans, oid) + c.delay_s
        return Assignment(order_id=oid, status=st, base_id=c.base_id,
                          aircraft_id=c.aircraft_id, legs=plans,
                          eta_departure=round(dep, 1), eta_delivery=round(eta, 1),
                          deadline=o.deadline_s, flight_time_s=round(ft, 1),
                          energy_wh=round(ew, 2),
                          soc_after=round(c.soc0 - c.route.energy_frac, 4),
                          compliance=comp, agl_enforced=agl, source=src,
                          job_id=self._job_of_order.get(oid))

    def _eta_offset(self, route, plans, oid: str) -> float:
        """Delivery time after take-off, as the simulator will fly it with
        no waits: leg times plus the service at every stop before (and
        the unload at) the drop-off. (Product 4's ``Route.eta`` is a
        planning estimate with two pad occupancies per leg.)"""
        t = 0.0
        p = self.ops
        for i, lp in enumerate(plans):
            t += lp.time_s
            if i < len(route.stops):
                st = route.stops[i]
                n = self.sim.fac.get(st.facility_id)
                winch = p.winch_extra_s if (n is None or getattr(n, "landing_area", None)
                                            in (None, "none")) else 0.0
                serv = p.load_s * bool(st.pickups) + p.unload_s * bool(st.dropoffs) + winch
                if oid in st.dropoffs:
                    return t + serv
                t += serv
        return t + p.unload_s            # delivered at the base

    def _bases_for(self, o: Order) -> List[str]:
        home = self.sim.net.assignment.get(o.requester_id)
        bases = list(self.sim.net.open_bases)
        return ([home] if home in bases else []) + [b for b in bases if b != home]

    def _has_estimate(self, o: Order) -> bool:
        e = self.legs.leg(o.pickup_id, o.dropoff_id, o.payload_kg) if o.pickup_id != o.dropoff_id else None
        return bool(e is not None and e.source == "estimated")

    def order_status(self, oid: str) -> dict:
        o = self.sim.orders.get(oid)
        if o is None:
            raise KeyError(oid)
        dl = None
        for h in self._history.get(oid, []):
            if h["type"] == "delivered":
                dl = h["t"]
        return dict(order_id=oid, status=self.sim.status.get(oid, "scheduled"),
                    order_type=o.order_type, urgency=o.urgency,
                    requester_id=o.requester_id, pickup_id=o.pickup_id,
                    dropoff_id=o.dropoff_id, created_at=o.t_created,
                    deadline=o.deadline_s, assignment=self.assignment(oid),
                    delivered_at=dl, history=self._history.get(oid, []))

    # ── jobs ───────────────────────────────────────────────────────────
    def apply_job_result(self, job_id: str, results: List[dict], order_ids: List[str]) -> None:
        """An optimisation finished: replace the estimates, tell clients."""
        for res in results:
            src = absorb_result(self.legs, res, self.legs.vehicle_id, self.legs.ceiling_m)
            if res.get("leg_ref") and src:
                self._optimized_refs.add(res["leg_ref"])
        for oid in order_ids:
            if oid in self.sim.orders and self.sim.status.get(oid) not in (
                    "failed", "cancelled"):
                self._emit_update(oid, "optimized route available", job_id=job_id)

    # ═══════════════════════════════════════════════════════════════════
    # CLOCK
    # ═══════════════════════════════════════════════════════════════════
    def advance_to(self, t: float) -> int:
        if self.jobs is not None:
            self.jobs.poll(self)
        n = self.sim.advance_until(t)
        self.clock.advanced_to(self.sim.t)
        return n

    def step(self, dt: float) -> int:
        return self.advance_to(self.sim.t + dt)

    def run_until(self, t: float) -> int:
        return self.advance_to(t)

    def finish(self) -> EventLog:
        self.sim.advance_until(float("inf"))
        log = self.sim.finish()
        self.clock.advanced_to(self.sim.t)
        return log

    @property
    def finished(self) -> bool:
        return bool(self.sim and self.sim.log.events
                    and self.sim.log.events[-1].type == EventType.RUN_END.value)

    # ═══════════════════════════════════════════════════════════════════
    # VIEWS
    # ═══════════════════════════════════════════════════════════════════
    def position(self, aid: str) -> Tuple[float, float, float]:
        a = self.sim.aircraft[aid]
        leg = getattr(a, "_leg", None)
        if a.state == "flying" and leg is not None:
            entry, k, t_off = leg
            g = self.legs.geometry(entry.leg_ref)
            if g is not None and g.waypoints:
                frac = (self.sim.t - t_off) / max(entry.time_s * k, 1e-9)
                tt = np.array([r[4] for r in g.waypoints], float)
                tq = tt[0] + min(max(frac, 0.0), 1.0) * (tt[-1] - tt[0])
                return tuple(float(np.interp(tq, tt, [r[i] for r in g.waypoints]))
                             for i in range(3))
        n = self.sim.fac.get(self._where.get(aid, a.base_id)) or self.sim.fac[a.base_id]
        return float(n.lat), float(n.lon), float(n.ground_elev or 0.0)

    def fleet(self) -> Fleet:
        out = []
        for aid in sorted(self.sim.aircraft):
            a = self.sim.aircraft[aid]
            lat, lon, z = self.position(aid)
            leg = getattr(a, "_leg", None)
            out.append(AircraftState(
                id=aid, base_id=a.base_id, state=a.state, lat=lat, lon=lon,
                alt_amsl=z, soc=round(float(a.soc), 4), payload_kg=round(a.payload, 3),
                order_ids=[o.id for o in a.orders],
                leg_ref=leg[0].leg_ref if (leg and a.state == "flying") else None,
                failed=bool(a.failed)))
        return Fleet(t=self.sim.t, aircraft=out)

    def trajectory(self, leg_ref: str) -> dict:
        g = self.legs.geometry(leg_ref)
        if g is None:
            raise KeyError(leg_ref)
        coords = [[float(r[1]), float(r[0]), float(r[2])] for r in g.waypoints]
        e = next((x for x in self.legs.entries.values() if x.leg_ref == leg_ref), None)
        return {"type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "leg_ref": leg_ref, "from_id": g.from_id, "to_id": g.to_id,
                    "t_offset_s": [float(r[4]) for r in g.waypoints],
                    "agl_m": [None if not math.isfinite(float(r[3])) else float(r[3])
                              for r in g.waypoints],
                    "segment_type": [str(r[5]) for r in g.waypoints],
                    "time_s": g.time_s, "distance_km": g.distance_km,
                    "design_payload_kg": g.design_payload_kg,
                    "source": ("optimized" if leg_ref in self._optimized_refs else
                               "estimated" if g.source == "estimated" else "cache"),
                    "geometry_source": g.source,
                    "agl_enforced": bool(self.legs.meta.get("agl_enforced", False)),
                    "waiver_m": e.waiver_m if e else None,
                    "note": "t_offset_s in still air at the design payload; the "
                            "flown time scales with payload, wind and noise."}}

    def kpis(self, window=None) -> dict:
        log = EventLog({**self.sim.log.meta,
                        "t_end": max(self.sim.t, 1.0),
                        "duration_s": min(self.sim.cfg.duration_s, max(self.sim.t, 1.0))
                        if not self.finished else self.sim.cfg.duration_s})
        log.events = self.sim.log.events
        k = compute_kpis(log, window)
        k.pop("state_seconds", None)
        return k

    def traffic_metrics(self) -> dict:
        m = self.traffic.snapshot() if self.traffic else {"enabled": False}
        pad_ground = pad_air = hold_wh = 0.0
        for e in self.sim.log.of_type(EventType.PAD_WAIT):
            w = float(e.data.get("until", e.t)) - e.t
            if e.data.get("in_air"):
                pad_air += w
                hold_wh += self.ops.hover_power_w * w / 3600.0
            else:
                pad_ground += w
        socs = [e.soc for e in self.sim.log.of_type(EventType.LANDING)
                if getattr(e, "soc", None) is not None]
        reserve = float(self.legs.meta.get("config", {}).get("reserve_soc", 0.15))
        m.update({"pad_queue_ground_s": round(pad_ground, 1),
                  "reserve_priority_landings": int(self.sim.reserve_priority_landings),
                  "landings_below_reserve": int(sum(x < reserve - 1e-6 for x in socs)),
                  "min_landing_soc": round(min(socs), 4) if socs else None,
                  "pad_holding_air_s": round(pad_air, 1),
                  "holding_energy_wh": round(hold_wh, 1),
                  "traffic_hold_events": len(self.sim.log.of_type(EventType.TRAFFIC_HOLD)),
                  "replans": self.replans,
                  "assignment_updates": len(self.sim.log.of_type(EventType.ASSIGNMENT_UPDATED))})
        return m

    def latency_summary(self) -> dict:
        x = np.array(self.latencies_ms, float)
        if not len(x):
            return {"n": 0}
        return {"n": int(len(x)), "p50": float(np.percentile(x, 50)),
                "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)),
                "max": float(x.max())}

    def health(self) -> dict:
        from raptor import __version__
        return dict(status="ok", raptor_version=__version__,
                    event_schema_version=EVENT_SCHEMA_VERSION,
                    leg_table_hash=self.legs_hash, leg_table=self.legs_label,
                    n_legs=len(self.legs), ceiling_m=self.legs.ceiling_m,
                    agl_enforced=bool(self.legs.meta.get("agl_enforced", False)),
                    scenario=self.scenario.name if self.scenario else None)


def _merge(w):
    out = []
    for a, b in sorted(w):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((float(a), float(b)))
    return out


def _lohi(p: dict):
    d = p["dist"]
    return d["lo"], d["hi"]


def _km(a_lat, a_lon, b_lat, b_lon) -> float:
    r = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def build_engine(legs_path=None, design_path=None, realization: int = 0,
                 estimated: bool = False, jobs=None, **kw) -> Engine:
    """The engine on the Product 4 artefacts (``out/network/``): leg
    table, sized design, facility realization."""
    from raptor.network.facilities import load_realization
    from raptor.network.leg_table import estimated_leg_table
    from raptor.network.location import NetworkDesign
    repo = Path(__file__).resolve().parents[1]
    legs_path = Path(legs_path or repo / "out" / "network" / "leg_table_va23_150.json")
    design_path = Path(design_path or repo / "out" / "network" / "design.json")
    fac, _ = load_realization(realization)
    if estimated or not legs_path.exists():
        legs, label = estimated_leg_table(fac), "estimated (straight line)"
    else:
        legs, label = LegTable.load(legs_path), str(legs_path)
    design = NetworkDesign.from_dict(json.loads(design_path.read_text()))
    return Engine(fac, legs, design, legs_label=label, jobs=jobs, **kw)
