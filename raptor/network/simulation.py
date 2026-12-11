"""
Discrete-event operations simulator (headless).

Runs a network design — open bases, aircraft per base, facility-to-base
assignment — against a stream of orders, with a dispatcher deciding and
the leg table supplying every flight's time and energy. Everything that
happens is written to an :class:`EventLog`; KPIs are computed from that
log (:mod:`raptor.network.kpis`), so the simulator, the viewer and
Product 5's live service share one definition of every number.

The loop is a hand-written heap of timed events (no SimPy dependency):
deterministic for a given seed, and fast enough for hundreds of
replications — a simulated day takes about a second.

Model
-----
* **Aircraft** cycle idle -> preparing -> flying -> (holding) ->
  servicing -> flying ... -> swapping/charging -> idle. Every transition
  is an event carrying ``data.state``, so each aircraft's time in every
  state adds up to the run length (tested).
* **Pads**: ``n_pads`` slots per facility (one virtual slot, with a winch
  delay, where there is no landing area). An aircraft arriving to a full
  pad holds in the air, and holding draws hover power from its battery.
* **Batteries**: a pool of spare packs and a fixed number of chargers per
  base; swap (default) or recharge in place.
* **Flight times and energy** come from the leg table for the payload on
  board and the run's wind case, times an optional log-normal model-error
  factor.
* **Weather**: take-offs are held during no-fly windows; aircraft already
  airborne finish their leg.
* **Failures** (optional): exponential time between failures, log-normal
  repair; an aircraft fails when next idle at its base.
* **Drain**: orders stop arriving at ``duration_s``; the run continues
  until every order is delivered or failed, so nothing is silently lost.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .demand import Order
from .dispatch import Action, Dispatcher, OpsParams, Route
from .events import Event, EventLog, EventType


@dataclass
class SimConfig:
    duration_s: float = 86400.0
    warmup_s: float = 0.0
    seed: int = 0
    #: Log-normal sigma on every leg's time and energy (model error); 0 = off.
    leg_noise_sigma: float = 0.0
    #: Mean time between failures [h of calendar time]; None = off.
    mtbf_h: Optional[float] = None
    mttr_h: float = 4.0
    #: No-fly windows [(t0, t1), ...] in s, e.g. wind above the Beaufort
    #: limit (``raptor.wind.beaufort_limit_ms``) or low visibility.
    no_fly_windows: List[Tuple[float, float]] = field(default_factory=list)
    batch_interval_s: Optional[float] = None
    max_drain_s: float = 12 * 3600.0
    label: str = ""


@dataclass
class Aircraft:
    id: str
    base_id: str
    soc: float = 1.0
    state: str = "idle"
    route: Optional[Route] = None
    orders: List[Order] = field(default_factory=list)
    step: int = 0
    payload: float = 0.0
    failed: bool = False
    fail_pending: bool = False


@dataclass
class Base:
    id: str
    packs_ready_at: List[float]
    chargers_busy_until: List[float]


@dataclass
class NetworkConfig:
    """What the simulator needs of a network design."""
    open_bases: List[str]
    fleet: Dict[str, int]
    assignment: Dict[str, str]         # requester facility -> base

    @classmethod
    def from_design(cls, design) -> "NetworkConfig":
        return cls(list(design.open_bases), dict(design.fleet),
                   dict(design.assignment))


class SimState:
    """What the dispatcher may look at (see :class:`Dispatcher`)."""

    def __init__(self, sim: "Simulation"):
        self._sim = sim

    @property
    def t(self) -> float:
        return self._sim.t

    @property
    def orders(self) -> Dict[str, Order]:
        return self._sim.orders

    @property
    def pending(self) -> List[str]:
        return list(self._sim.pending)

    @property
    def open_bases(self) -> List[str]:
        return self._sim.net.open_bases

    @property
    def assignment(self) -> Dict[str, str]:
        return self._sim.net.assignment

    @property
    def legs(self):
        return self._sim.legs

    @property
    def params(self) -> OpsParams:
        return self._sim.params

    @property
    def grounded(self) -> bool:
        return self._sim.is_grounded(self._sim.t)

    def idle_aircraft(self, base_id: str) -> List[Tuple[str, float]]:
        return [(a.id, a.soc) for a in self._sim.aircraft.values()
                if a.base_id == base_id and a.state == "idle" and not a.failed]


class Simulation:
    def __init__(self, facilities, legs, net: NetworkConfig,
                 orders: Sequence[Order], dispatcher: Dispatcher,
                 params: OpsParams = None, cfg: SimConfig = None,
                 traffic=None):
        self.fac = {f.id: f for f in facilities}
        #: Optional strategic deconfliction (Product 5,
        #: ``raptor_service.traffic.TrafficManager``): consulted before
        #: every departure; may delay it or shift its cruise altitude.
        self.traffic = traffic
        self.legs = legs
        self.net = net
        self.params = params or OpsParams()
        self.cfg = cfg or SimConfig()
        self.dispatcher = dispatcher
        self.rng = np.random.default_rng(self.cfg.seed)
        self.t = 0.0
        self._q: List[Tuple[float, int, str, dict]] = []
        self._seq = 0
        self.orders: Dict[str, Order] = {}
        self.pending: List[str] = []
        self.status: Dict[str, str] = {}
        self.log = EventLog({
            "duration_s": self.cfg.duration_s, "warmup_s": self.cfg.warmup_s,
            "seed": self.cfg.seed, "label": self.cfg.label,
            "open_bases": net.open_bases, "fleet": net.fleet,
            "wind_case": self.params.wind_case,
            "vehicle_id": legs.vehicle_id, "ceiling_m": legs.ceiling_m,
            "agl_enforced": bool(legs.meta.get("agl_enforced", False)),
            "dispatcher": type(dispatcher).__name__,
        })
        self.state = SimState(self)
        self.aircraft: Dict[str, Aircraft] = {}
        self.bases: Dict[str, Base] = {}
        for b in net.open_bases:
            n = int(net.fleet.get(b, 0))
            for k in range(n):
                aid = f"{b}#{k + 1}"
                self.aircraft[aid] = Aircraft(aid, b)
            spares = max(n * (self.params.packs_per_aircraft - 1), 0)
            self.bases[b] = Base(b, [0.0] * spares,
                                 [0.0] * self.params.chargers(n))
        self.pads: Dict[str, List[float]] = {}
        self.usable_wh = float(getattr(legs, "usable_wh", 0.0) or 0.0) or None
        self.reserve_priority_landings = 0
        for o in orders:
            self._push(o.t_created, "order", {"order": o})
        self._end_arrivals = self.cfg.duration_s
        if self.cfg.batch_interval_s:
            self._push(self.cfg.batch_interval_s, "tick", {})
        for (a, b) in self.cfg.no_fly_windows:
            self._push(a, "ground", {"until": b})
            self._push(b, "unground", {})
        if self.cfg.mtbf_h:
            for aid in sorted(self.aircraft):
                self._push(self.rng.exponential(self.cfg.mtbf_h * 3600), "fail",
                           {"aircraft": aid})

    # ── queue ──────────────────────────────────────────────────────────
    def _push(self, t: float, kind: str, data: dict) -> None:
        self._seq += 1
        heapq.heappush(self._q, (float(t), self._seq, kind, data))

    def is_grounded(self, t: float) -> bool:
        return any(a <= t < b for a, b in self.cfg.no_fly_windows)

    def _ground_end(self, t: float) -> float:
        for a, b in sorted(self.cfg.no_fly_windows):
            if a <= t < b:
                t = b
        return t

    def _state(self, a: Aircraft, state: str, etype: EventType, t: float = None,
               **kw) -> None:
        a.state = state
        d = kw.pop("data", {})
        d["state"] = state
        self.log.emit(self.t if t is None else t, etype, aircraft_id=a.id,
                      base_id=a.base_id, soc=a.soc, payload_kg=round(a.payload, 3),
                      data=d, **kw)

    # ── run ────────────────────────────────────────────────────────────
    def run(self) -> EventLog:
        """Batch mode: every order known up front, run to the end."""
        self.start()
        self.advance_until(float("inf"))
        return self.finish()

    # Live mode (Product 5): start(), then advance_until(t) as the clock
    # moves, with submit_order / cancel_order / fail_aircraft_now /
    # add_no_fly in between, and finish() at the end. Batch and live runs
    # share every handler, so they give the same log for the same inputs.
    def start(self) -> None:
        if getattr(self, "_started", False):
            return
        self._started = True
        self.log.emit(0.0, EventType.RUN_START)
        for a in sorted(self.aircraft.values(), key=lambda a: a.id):
            self._state(a, "idle", EventType.AIRCRAFT_IDLE, t=0.0)

    @property
    def horizon(self) -> float:
        return self.cfg.duration_s + self.cfg.max_drain_s

    def next_event_time(self) -> Optional[float]:
        return self._q[0][0] if self._q else None

    def advance_until(self, t_target: float) -> int:
        """Process every queued event at or before ``t_target`` (and the
        horizon). Returns the number processed; ``self.t`` ends at
        ``t_target`` when that is finite and inside the horizon."""
        self.start()
        n = 0
        limit = min(t_target, self.horizon)
        while self._q and self._q[0][0] <= limit:
            t, _, kind, data = heapq.heappop(self._q)
            if t > self.cfg.duration_s and not self.pending and \
                    all(a.route is None for a in self.aircraft.values()) and \
                    kind in ("tick", "fail", "ground", "unground"):
                # Drained: only housekeeping left.
                continue
            self.t = max(self.t, t)
            getattr(self, f"_on_{kind}")(data)
            n += 1
        if math.isfinite(limit):
            self.t = max(self.t, limit)
        return n

    def finish(self) -> EventLog:
        # Orders still open at the horizon — queued, or aboard an aircraft
        # that has not reached the drop-off — are failed explicitly, so
        # every order ends delivered or failed.
        t_end = max(self.t, self.cfg.duration_s) if math.isfinite(self.t) else self.cfg.duration_s
        self.t = t_end
        for oid in sorted(o for o, st in self.status.items()
                          if st not in ("delivered", "failed", "cancelled")):
            self._fail(oid, "not served before the end of the drain period")
        self.log.emit(t_end, EventType.RUN_END)
        self.log.meta["t_end"] = t_end
        return self.log

    def submit_order(self, o: Order) -> None:
        """Add an order while running; it arrives at ``max(t_created, now)``."""
        self._push(max(o.t_created, self.t), "order", {"order": o})

    def cancel_order(self, oid: str, reason: str = "cancelled by requester") -> bool:
        """Cancel an order not yet on an aircraft (launched work is never
        recalled in v1). Returns False if it can no longer be cancelled."""
        if self.status.get(oid) != "pending":
            return False
        self.pending.remove(oid)
        self.status[oid] = "cancelled"
        o = self.orders[oid]
        self.log.emit(self.t, EventType.ORDER_CANCELLED, order_id=oid,
                      facility_id=o.requester_id,
                      data={"reason": reason, "urgency": o.urgency})
        return True

    def fail_aircraft_now(self, aircraft_id: str) -> None:
        """Take an aircraft out of service: at once if idle, otherwise when
        it is next back at its base (airborne work is completed)."""
        self._push(self.t, "fail", {"aircraft": aircraft_id, "manual": True})

    def fail_aircraft_at(self, aircraft_id: str, t: float) -> None:
        """Schedule a manual failure (validation: random removal mid-day)."""
        self._push(max(t, self.t), "fail", {"aircraft": aircraft_id, "manual": True})

    def add_no_fly(self, t0: float, t1: float) -> None:
        self.cfg.no_fly_windows.append((t0, t1))
        self._push(max(t0, self.t), "ground", {"until": t1})
        self._push(t1, "unground", {})

    def _dispatch(self, ev: Event) -> None:
        for act in self.dispatcher.on_event(self.state, ev):
            self._apply(act)

    # ── handlers ───────────────────────────────────────────────────────
    def _on_order(self, d: dict) -> None:
        o: Order = d["order"]
        self.orders[o.id] = o
        self.pending.append(o.id)
        self.status[o.id] = "pending"
        ev = self.log.emit(self.t, EventType.ORDER_CREATED, order_id=o.id,
                           facility_id=o.requester_id, payload_kg=o.payload_kg,
                           data={"order_type": o.order_type, "urgency": o.urgency,
                                 "pickup_id": o.pickup_id,
                                 "dropoff_id": o.dropoff_id,
                                 "deadline_s": round(o.deadline_s, 1)})
        self._dispatch(ev)

    def _on_tick(self, d: dict) -> None:
        self._dispatch(Event(self.t, "batch_tick"))
        nxt = self.t + float(self.cfg.batch_interval_s)
        if nxt <= self.cfg.duration_s + self.cfg.max_drain_s:
            self._push(nxt, "tick", {})

    def _on_ground(self, d: dict) -> None:
        self.log.emit(self.t, EventType.GROUNDED, data={"until": d["until"]})

    def _on_unground(self, d: dict) -> None:
        ev = self.log.emit(self.t, EventType.UNGROUNDED)
        self._dispatch(ev)

    def _on_fail(self, d: dict) -> None:
        a = self.aircraft[d["aircraft"]]
        a._manual_fail = bool(d.get("manual"))
        if a.failed:
            return
        if a.state == "idle":
            self._break(a)
        else:
            a.fail_pending = True

    def _break(self, a: Aircraft) -> None:
        a.failed, a.fail_pending = True, False
        self._state(a, "maintenance", EventType.AIRCRAFT_FAILURE)
        rep = self.rng.lognormal(math.log(self.cfg.mttr_h * 3600), 0.5)
        self._push(self.t + rep, "repair",
                   {"aircraft": a.id, "manual": getattr(a, "_manual_fail", False)})

    def _on_repair(self, d: dict) -> None:
        a = self.aircraft[d["aircraft"]]
        a.failed = False
        a.soc = 1.0
        self._state(a, "idle", EventType.AIRCRAFT_REPAIRED)
        if self.cfg.mtbf_h and not d.get("manual"):
            self._push(self.t + self.rng.exponential(self.cfg.mtbf_h * 3600),
                       "fail", {"aircraft": a.id})
        self._dispatch(Event(self.t, EventType.AIRCRAFT_REPAIRED.value,
                             aircraft_id=a.id))

    # ── actions ────────────────────────────────────────────────────────
    def _fail(self, oid: str, reason: str) -> None:
        if oid in self.pending:
            self.pending.remove(oid)
        self.status[oid] = "failed"
        o = self.orders[oid]
        self.log.emit(self.t, EventType.ORDER_FAILED, order_id=oid,
                      facility_id=o.requester_id, data={"reason": reason,
                                                        "urgency": o.urgency})

    def _apply(self, act: Action) -> None:
        if act.kind == "fail":
            for oid in act.order_ids:
                self._fail(oid, act.reason)
            return
        if act.kind == "queue":
            for oid in act.order_ids:
                self.log.emit(self.t, EventType.ORDER_QUEUED, order_id=oid,
                              data={"reason": act.reason})
            return
        a = self.aircraft[act.aircraft_id]
        if a.state != "idle" or a.failed:          # stale action: ignore
            return
        a.route = act.route
        a.orders = [self.orders[i] for i in act.order_ids]
        a.step = 0
        for oid in act.order_ids:
            self.pending.remove(oid)
            self.status[oid] = "assigned"
            self.log.emit(self.t, EventType.ORDER_ASSIGNED, order_id=oid,
                          aircraft_id=a.id, base_id=a.base_id,
                          data={"eta_s": round(self.t + act.route.eta.get(oid, 0.0), 1),
                                "n_stops": len(act.route.stops),
                                "tour": [s.facility_id for s in act.route.stops]})
        urg = min((o.urgency for o in a.orders),
                  key=lambda u: {"emergency": 0, "urgent": 1, "routine": 2}[u])
        self._state(a, "preparing", EventType.PREFLIGHT_START,
                    facility_id=a.base_id)
        self._push(self.t + self.params.preflight(urg), "takeoff",
                   {"aircraft": a.id, "at": a.base_id})

    # ── mission steps ──────────────────────────────────────────────────
    def _seq_of(self, a: Aircraft) -> List[str]:
        return ([a.base_id] + [s.facility_id for s in a.route.stops]
                + [a.base_id])

    def _pad(self, fid: str, t: float, hold_s: float) -> Tuple[float, int]:
        f = self.fac.get(fid)
        n = max(int(f.n_pads or 0), 1) if f is not None else 1
        slots = self.pads.setdefault(fid, [0.0] * n)
        k = int(np.argmin(slots))
        start = max(t, slots[k])
        slots[k] = start + hold_s
        return start, k

    def _winch(self, fid: str) -> float:
        f = self.fac.get(fid)
        return self.params.winch_extra_s if (f is None or
                                             f.landing_area in (None, "none")) else 0.0

    def _on_takeoff(self, d: dict) -> None:
        a = self.aircraft[d["aircraft"]]
        here = d["at"]
        seq = self._seq_of(a)
        # Pick-ups at the base are on board from the start.
        if a.step == 0:
            for o in a.orders:
                if o.pickup_id == a.base_id:
                    a.payload += o.payload_kg
                    self.status[o.id] = "picked_up"
                    self.log.emit(self.t, EventType.ORDER_PICKED_UP, order_id=o.id,
                                  aircraft_id=a.id, facility_id=here)
        # Weather and pad: wait on the ground.
        t0 = self._ground_end(self.t)
        if self.traffic is not None:
            # Strategic deconfliction: departure time, pad slot and 4D
            # reservation are fixed together (the aircraft waits off the
            # pad, at the base, while held).
            plan = self._plan_departure(a, here, t0, on_pad=False)
            dep = plan["t_dep"]
            if dep > self.t + 1e-6:
                held = plan["delay_s"] > 1e-6
                self._state(a, "waiting",
                            EventType.TRAFFIC_HOLD if held else EventType.PAD_WAIT,
                            facility_id=here,
                            data={"until": round(dep, 1),
                                  **({"conflicts": plan["conflicts"],
                                      "reason": "4D reservation conflict"} if held else {})})
                self._push(dep, "depart", {"aircraft": a.id, "at": here, **plan})
                return
            self._on_depart({"aircraft": a.id, "at": here, **plan})
            return
        if here == a.base_id and a.step == 0:
            t0, _ = self._pad(here, t0, self.params.pad_occupancy_s)
        if t0 > self.t + 1e-6:
            self._state(a, "waiting", EventType.PAD_WAIT, facility_id=here,
                        data={"until": round(t0, 1)})
            self._push(t0, "depart", {"aircraft": a.id, "at": here})
            return
        self._on_depart({"aircraft": a.id, "at": here})

    def _pad_peek(self, fid: str, t: float) -> float:
        """Earliest time a pad at ``fid`` is free from ``t`` (no booking)."""
        f = self.fac.get(fid)
        n = max(int(getattr(f, "n_pads", 0) or 0), 1) if f is not None else 1
        slots = self.pads.setdefault(fid, [0.0] * n)
        return max(t, min(slots))

    def _next_leg(self, a: Aircraft, fid: str, payload: float):
        seq = self._seq_of(a)
        nxt = seq[a.step + 1]
        entry = self.legs.leg(fid, nxt, payload, self.params.wind_case)
        k = 1.0
        if self.cfg.leg_noise_sigma > 0:
            k = float(self.rng.lognormal(-0.5 * self.cfg.leg_noise_sigma ** 2,
                                         self.cfg.leg_noise_sigma))
        return nxt, entry, k

    def _plan_departure(self, a: Aircraft, fid: str, t: float, on_pad: bool,
                        payload: float = None, service_s: float = 0.0) -> dict:
        """Traffic-aware departure from ``fid`` (Product 5). Books the pad
        and the 4D reservation together, so a deconfliction hold never
        overruns a pad slot. ``on_pad``: the aircraft is on the pad (an
        intermediate stop) and keeps it while held; otherwise (at its base)
        it waits off the pad and books it for the take-off only."""
        payload = a.payload if payload is None else payload
        nxt, entry, k = self._next_leg(a, fid, payload)
        dt = entry.time_s * k
        geom = self.legs.geometry(entry.leg_ref)
        occ = self.params.pad_occupancy_s
        # The destination pad is planned too: an aircraft that would arrive
        # to a booked pad waits on the ground before take-off instead of
        # hovering at the destination, where the wait costs hover power and,
        # when long, the battery reserve. Bookings made after this plan can
        # still force a short airborne wait.
        if on_pad:
            s0 = self._pad_peek(fid, t)
            want = s0 + service_s
            for _ in range(50):
                clr = self.traffic.request(a.id, entry, geom, want, dt)
                dep = want + clr.delay_s
                free = self._pad_peek(nxt, dep + dt)
                if free <= dep + dt + 1e-6:
                    break
                want = free - dt
            hold = dep - (s0 + service_s)        # traffic delay + destination pad
            start, _ = self._pad(fid, t, occ + service_s + hold + occ)
            t_dep = start + service_s + hold
        else:
            tt = t
            for _ in range(50):
                s0 = self._pad_peek(fid, tt)
                clr = self.traffic.request(a.id, entry, geom, s0, dt)
                t_dep = s0 + clr.delay_s
                free = self._pad_peek(nxt, t_dep + dt)
                if free > t_dep + dt + 1e-6:
                    tt = free - dt
                    continue
                if self._pad_peek(fid, t_dep) <= t_dep + 1e-6:
                    break
                tt = self._pad_peek(fid, t_dep)
            self._pad(fid, t_dep, occ)
            hold = 0.0
        return {"prereserved": True, "k": k, "t_dep": t_dep,
                "delay_s": clr.delay_s, "hold_s": hold,
                "alt_offset_m": clr.alt_offset_m,
                "conflicts": clr.conflicts, "reroute": clr.reroute_requested}

    def _on_depart(self, d: dict) -> None:
        a = self.aircraft[d["aircraft"]]
        seq = self._seq_of(a)
        nxt = seq[a.step + 1]
        entry = self.legs.leg(d["at"], nxt, a.payload, self.params.wind_case)
        k = d.get("k", 1.0)
        if self.cfg.leg_noise_sigma > 0 and "k" not in d:
            k = float(self.rng.lognormal(-0.5 * self.cfg.leg_noise_sigma ** 2,
                                         self.cfg.leg_noise_sigma))
        dt = entry.time_s * k
        extra = {}
        if d.get("prereserved"):
            # Planned by _plan_departure: the reservation is already made.
            self.traffic.confirm(a.id)
            if d.get("alt_offset_m"):
                extra["alt_offset_m"] = d["alt_offset_m"]
            if d.get("conflicts"):
                extra["conflicts_resolved"] = d["conflicts"]
            if d.get("reroute"):
                extra["reroute_requested"] = True
        elif self.traffic is not None:
            clr = self.traffic.request(a.id, entry, self.legs.geometry(entry.leg_ref),
                                       self.t, dt, cleared=d.get("cleared", False))
            if clr.delay_s > 1e-6:
                self._state(a, "waiting", EventType.TRAFFIC_HOLD, facility_id=d["at"],
                            data={"until": round(self.t + clr.delay_s, 1),
                                  "conflicts": clr.conflicts,
                                  "reason": "4D reservation conflict"})
                self._push(self.t + clr.delay_s, "depart",
                           {"aircraft": a.id, "at": d["at"], "cleared": True,
                            "k": k})
                return
            if clr.alt_offset_m:
                extra["alt_offset_m"] = clr.alt_offset_m
            if clr.conflicts:
                extra["conflicts_resolved"] = clr.conflicts
        a._leg = (entry, k, self.t)
        self._state(a, "flying", EventType.TAKEOFF, facility_id=d["at"],
                    leg_ref=entry.leg_ref,
                    data={"to": nxt, "eta_s": round(self.t + dt, 1),
                          "time_scale": round(k * entry.time_s /
                                              max(self._geom_time(entry), 1e-9), 4),
                          **extra})
        self._push(self.t + dt, "arrive", {"aircraft": a.id, "at": nxt})

    def _geom_time(self, entry) -> float:
        g = self.legs.geometry(entry.leg_ref)
        return g.time_s if g is not None else entry.time_s

    def _on_arrive(self, d: dict) -> None:
        a = self.aircraft[d["aircraft"]]
        fid = d["at"]
        entry, k, t_off = a._leg
        a.step += 1
        seq = self._seq_of(a)
        final = a.step == len(seq) - 1
        if final:
            service = 0.0
            for o in a.orders:
                if o.dropoff_id == fid:
                    service = self.params.unload_s
        else:
            st = a.route.stops[a.step - 1]
            service = (self.params.load_s * bool(st.pickups)
                       + self.params.unload_s * bool(st.dropoffs)
                       + self._winch(fid))
        a._next_dep = None
        if self.traffic is not None and not final:
            st = a.route.stops[a.step - 1]
            p_next = (a.payload + sum(self.orders[i].payload_kg for i in st.pickups)
                      - sum(self.orders[i].payload_kg for i in st.dropoffs))
            a._next_dep = self._plan_departure(a, fid, self.t, on_pad=True,
                                               payload=max(p_next, 0.0),
                                               service_s=service)
            start = a._next_dep["t_dep"] - service - a._next_dep["hold_s"]
        else:
            hold = self.params.pad_occupancy_s + service + (0.0 if final else
                                                            self.params.pad_occupancy_s)
            start, _ = self._pad(fid, self.t, hold)
        wait = start - self.t
        e_wh = entry.energy_wh * k
        usable = self.usable_wh or (entry.energy_wh / max(entry.soc_used, 1e-9))
        priority = False
        if wait > 1e-6 and self.traffic is not None:
            # Reserve safety net (traffic mode): an aircraft that would hover
            # below its battery reserve waiting for the pad lands with
            # priority. The pad's capacity is exceeded instead of the
            # battery, and the breach is counted, not hidden.
            reserve = float(self.legs.meta.get("config", {}).get("reserve_soc", 0.15))
            seq = self._seq_of(a)
            ahead_wh = 0.0                    # the rest of the tour, as planned
            for i in range(a.step, len(seq) - 1):
                nxt_e = self.legs.leg(seq[i], seq[i + 1], max(self.legs.payload_classes),
                                      self.params.wind_case)   # pick-ups not yet aboard
                ahead_wh += nxt_e.energy_wh if nxt_e is not None else 0.0
            spare_wh = (a.soc - e_wh / usable - reserve) * usable - ahead_wh
            allow_s = max(spare_wh, 0.0) * 3600.0 / max(self.params.hover_power_w, 1e-9)
            if wait > allow_s:
                start, wait, priority = self.t + allow_s, allow_s, True
                self.reserve_priority_landings += 1
        if wait > 1e-6 or priority:
            self._state(a, "holding", EventType.PAD_WAIT, facility_id=fid,
                        data={"in_air": True, "until": round(start, 1),
                              **({"priority": "reserve"} if priority else {})})
            e_wh += self.params.hover_power_w * wait / 3600.0
        a.soc = max(a.soc - e_wh / usable, 0.0)
        self._push(start, "land", {"aircraft": a.id, "at": fid, "service": service,
                                   "final": final, "energy_wh": e_wh,
                                   "leg_ref": entry.leg_ref,
                                   "flight_s": start - t_off})

    def _on_land(self, d: dict) -> None:
        a = self.aircraft[d["aircraft"]]
        fid = d["at"]
        self._state(a, "servicing", EventType.LANDING, facility_id=fid,
                    leg_ref=d["leg_ref"],
                    data={"energy_wh": round(d["energy_wh"], 2),
                          "flight_s": round(d["flight_s"], 1)})
        self._push(self.t + d["service"], "service_end", d)

    def _on_service_end(self, d: dict) -> None:
        a = self.aircraft[d["aircraft"]]
        fid = d["at"]
        if not d["final"]:
            st = a.route.stops[a.step - 1]
            for oid in st.pickups:
                o = self.orders[oid]
                a.payload += o.payload_kg
                self.status[oid] = "picked_up"
                self.log.emit(self.t, EventType.ORDER_PICKED_UP, order_id=oid,
                              aircraft_id=a.id, facility_id=fid)
            for oid in st.dropoffs:
                self._deliver(a, oid, fid)
            plan = getattr(a, "_next_dep", None)
            if plan is not None and plan["t_dep"] > self.t + 1e-6:
                if plan["delay_s"] > 1e-6:
                    self._state(a, "waiting", EventType.TRAFFIC_HOLD, facility_id=fid,
                                data={"until": round(plan["t_dep"], 1),
                                      "conflicts": plan["conflicts"], "on_pad": True,
                                      "reason": "4D reservation conflict"})
                else:
                    self._state(a, "waiting", EventType.PAD_WAIT, facility_id=fid,
                                data={"until": round(plan["t_dep"], 1), "on_pad": True,
                                      "reason": "destination pad booked"})
                self._push(plan["t_dep"], "depart", {"aircraft": a.id, "at": fid, **plan})
                return
            self._on_depart({"aircraft": a.id, "at": fid, **(plan or {})})
            return
        for o in a.orders:
            if self.status[o.id] != "delivered" and o.dropoff_id == fid:
                self._deliver(a, o.id, fid)
        a.payload = 0.0
        a.route, a.orders = None, []
        self._battery(a)

    def _deliver(self, a: Aircraft, oid: str, fid: str) -> None:
        o = self.orders[oid]
        a.payload = max(a.payload - o.payload_kg, 0.0)
        self.status[oid] = "delivered"
        rt = self.t - o.t_created
        self.log.emit(self.t, EventType.DELIVERED, order_id=oid, aircraft_id=a.id,
                      facility_id=fid, base_id=a.base_id,
                      data={"response_s": round(rt, 1), "urgency": o.urgency,
                            "order_type": o.order_type,
                            "on_time": self.t <= o.deadline_s + 1e-6})

    # ── batteries ──────────────────────────────────────────────────────
    def _battery(self, a: Aircraft) -> None:
        b = self.bases[a.base_id]
        p = self.params
        soc_dep = a.soc
        if p.battery_policy == "swap" and b.packs_ready_at:
            k = int(np.argmin(b.packs_ready_at))
            start = max(self.t, b.packs_ready_at[k])
            end = start + p.swap_s
            c = int(np.argmin(b.chargers_busy_until))
            cstart = max(end, b.chargers_busy_until[c])
            cend = cstart + p.charge_time_s(soc_dep)
            b.chargers_busy_until[c] = cend
            b.packs_ready_at[k] = cend
            self._state(a, "swapping", EventType.BATTERY_SWAP_START,
                        facility_id=a.base_id,
                        data={"soc_out": round(soc_dep, 4),
                              "wait_s": round(start - self.t, 1),
                              "cycle": round(1.0 - soc_dep, 4)})
            self.log.emit(cstart, EventType.CHARGE_START, base_id=a.base_id,
                          data={"pack_soc": round(soc_dep, 4), "until": round(cend, 1)})
            self._push(end, "swap_end", {"aircraft": a.id})
        else:
            c = int(np.argmin(b.chargers_busy_until))
            start = max(self.t, b.chargers_busy_until[c])
            end = start + p.charge_time_s(soc_dep)
            b.chargers_busy_until[c] = end
            self._state(a, "charging", EventType.CHARGE_START,
                        facility_id=a.base_id,
                        data={"soc_out": round(soc_dep, 4),
                              "wait_s": round(start - self.t, 1),
                              "cycle": round(1.0 - soc_dep, 4)})
            self._push(end, "charge_end", {"aircraft": a.id})

    def _ready(self, a: Aircraft, etype: EventType) -> None:
        a.soc = 1.0
        if a.fail_pending:
            self._state(a, "idle", etype, facility_id=a.base_id)
            self._break(a)
            return
        self._state(a, "idle", etype, facility_id=a.base_id)
        self._dispatch(Event(self.t, EventType.AIRCRAFT_IDLE.value,
                             aircraft_id=a.id, base_id=a.base_id))

    def _on_swap_end(self, d: dict) -> None:
        self._ready(self.aircraft[d["aircraft"]], EventType.BATTERY_SWAP_END)

    def _on_charge_end(self, d: dict) -> None:
        self._ready(self.aircraft[d["aircraft"]], EventType.CHARGE_END)


def run_day(facilities, legs, net: NetworkConfig, orders: Sequence[Order],
            dispatcher: Dispatcher, params: OpsParams = None,
            cfg: SimConfig = None) -> EventLog:
    """Convenience: build and run one simulation."""
    return Simulation(facilities, legs, net, orders, dispatcher, params, cfg).run()
