"""
Scheduling and dispatch.  [contract]

The interface is one method::

    Dispatcher.on_event(state, event) -> list[Action]

called once per event, in time order, by whatever owns the clock — the
headless simulator here, the live service in Product 5. A dispatcher
never runs the clock, never moves an aircraft and never reads the future:
it looks at ``state`` (what is true now) and answers with actions.

Policies
--------
:class:`GreedyDispatcher`
    A priority queue ordered by (urgency, deadline). An order goes to an
    idle aircraft at its assigned base that can fly the whole mission on
    the charge it has (leg-table energies, SOC coupled across legs, the
    urgency's reserve kept); failing that, to the nearest other open base
    that can. An order no base could ever serve fails at once, with the
    reason; one that is merely waiting for an aircraft stays queued.

:class:`BatchingDispatcher`
    The same, but ROUTINE orders wait for a batch release every
    ``batch_interval_s`` and are combined into multi-stop tours from the
    same base (pick-ups before their deliveries, payload and energy
    checked leg by leg — the SOC coupling of ``MissionPlanner``, on
    leg-table energies). A routine order whose slack runs out is released
    early, alone.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .demand import Order
from .events import Event, EventType

URGENCY_RANK = {"emergency": 0, "urgent": 1, "routine": 2}
#: Minimum SOC to keep at landing, by urgency: MedicalUrgency.min_soc_percent.
URGENCY_RESERVE = {"emergency": 0.20, "urgent": 0.15, "routine": 0.15}


# ═══════════════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class Stop:
    facility_id: str
    pickups: List[str] = field(default_factory=list)      # order ids
    dropoffs: List[str] = field(default_factory=list)


@dataclass
class Route:
    """A mission: base -> stops -> base, with its estimates."""
    base_id: str
    stops: List[Stop]
    legs: List[Tuple[str, str, float]]       # (from, to, payload on board)
    time_s: float                            # first takeoff to last landing
    energy_frac: float                       # of the usable pack
    min_soc_reserve: float
    eta: Dict[str, float] = field(default_factory=dict)   # order -> delivery offset [s]
    feasible: bool = True
    reason: str = ""

    @property
    def order_ids(self) -> List[str]:
        out = []
        for s in self.stops:
            out += [o for o in s.pickups + s.dropoffs if o not in out]
        return out


@dataclass
class OpsParams:
    """Ground-operation assumptions shared by dispatcher and simulator.
    Named, swept; none is measured for this operation."""
    preflight_s: float = 180.0
    preflight_emergency_s: float = 60.0
    load_s: float = 90.0                 # at a pick-up
    unload_s: float = 90.0               # at a drop-off
    pad_occupancy_s: float = 60.0        # take-off or landing clears the pad
    winch_extra_s: float = 60.0          # no landing area: hover + winch
    swap_s: float = 180.0                # battery swap at a base
    charge_c_rate: float = 1.0           # charger rate [C]
    charge_cv_factor: float = 1.15       # CV tail on top of the CC time
    packs_per_aircraft: int = 3          # spare-pack pool, per aircraft
    #: Charging slots per aircraft based at a site. At 1C a pack takes
    #: ~70 min to refill and an aircraft turns one every ~30-45 min in
    #: continuous work, so two slots per aircraft keep packs ahead of the
    #: aircraft; fewer make the chargers the bottleneck (swept).
    chargers_per_aircraft: float = 2.0
    battery_policy: str = "swap"         # swap | recharge
    hover_power_w: float = 2500.0        # holding (set from the vehicle)
    max_tour_stops: int = 6
    batch_interval_s: float = 1800.0
    wind_case: str = "calm"

    def preflight(self, urgency: str) -> float:
        return self.preflight_emergency_s if urgency == "emergency" else self.preflight_s

    def chargers(self, n_aircraft: int) -> int:
        return max(1, int(math.ceil(self.chargers_per_aircraft * n_aircraft - 1e-9)))

    def charge_time_s(self, soc_from: float) -> float:
        return max(0.0, 1.0 - soc_from) / self.charge_c_rate * 3600.0 * self.charge_cv_factor


def plan_route(base_id: str, orders: Sequence[Order], legs, params: OpsParams,
               stops: List[Stop] = None, soc0: float = 1.0) -> Route:
    """Estimate a mission for ``orders`` from ``base_id``.

    Without ``stops``, the default sequence is: each order's pick-up then
    its drop-off, in the given order, skipping visits to the base itself.
    Energy is summed leg by leg at the payload on board (SOC coupling);
    service and pad times are added to the time.
    """
    by = {o.id: o for o in orders}
    if stops is None:
        stops = []
        for o in orders:
            if o.pickup_id != base_id:
                stops.append(Stop(o.pickup_id, pickups=[o.id]))
            if o.dropoff_id != base_id:
                stops.append(Stop(o.dropoff_id, dropoffs=[o.id]))
            else:
                # Delivered to the base: closes the mission there.
                pass
    # Consecutive visits to one facility are one stop.
    merged: List[Stop] = []
    for s in stops:
        if merged and merged[-1].facility_id == s.facility_id:
            merged[-1].pickups += [i for i in s.pickups if i not in merged[-1].pickups]
            merged[-1].dropoffs += [i for i in s.dropoffs if i not in merged[-1].dropoffs]
        else:
            merged.append(Stop(s.facility_id, list(s.pickups), list(s.dropoffs)))
    stops = merged
    reserve = max(URGENCY_RESERVE[o.urgency] for o in orders) if orders else 0.15
    # Items whose pick-up is the base are on board at take-off.
    onboard = {o.id for o in orders if o.pickup_id == base_id}
    seq = [base_id] + [s.facility_id for s in stops] + [base_id]
    legs_out, t, e = [], 0.0, 0.0
    eta: Dict[str, float] = {}
    payload = sum(by[i].payload_kg for i in onboard)
    feasible, reason = True, ""
    for k in range(len(seq) - 1):
        a, b = seq[k], seq[k + 1]
        if a == b:
            continue
        try:
            entry = legs.leg(a, b, payload, params.wind_case)
        except ValueError as ex:          # payload over every class
            return Route(base_id, stops, legs_out, t, e, reserve, eta, False, str(ex))
        if entry is None or not entry.feasible:
            why = "no leg" if entry is None else (entry.reason or "infeasible leg")
            return Route(base_id, stops, legs_out, t, e, reserve, eta, False,
                         f"{a}->{b}: {why}")
        legs_out.append((a, b, payload))
        t += entry.time_s + 2 * params.pad_occupancy_s
        e += entry.soc_used
        if k + 1 < len(seq) - 1:
            s = stops[k]
            for oid in s.pickups:
                payload += by[oid].payload_kg
                onboard.add(oid)
            for oid in s.dropoffs:
                payload -= by[oid].payload_kg
                eta[oid] = t
            t += (params.load_s * bool(s.pickups) + params.unload_s * bool(s.dropoffs))
        else:
            for oid in list(onboard):
                if by[oid].dropoff_id == base_id:
                    eta[oid] = t
    if soc0 - e < reserve:
        feasible, reason = False, (f"energy: {e:.2f} of the pack used, "
                                   f"{soc0 - e:.2f} left < {reserve:.2f} reserve")
    return Route(base_id, stops, legs_out, t, e, reserve, eta, feasible, reason)


# ═══════════════════════════════════════════════════════════════════════
# ACTIONS
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class Action:
    kind: str                       # assign | queue | fail
    order_ids: List[str]
    aircraft_id: Optional[str] = None
    base_id: Optional[str] = None
    route: Optional[Route] = None
    reason: str = ""


# ═══════════════════════════════════════════════════════════════════════
# POLICIES
# ═══════════════════════════════════════════════════════════════════════

class Dispatcher:
    """Policy interface.  [contract]

    ``state`` must offer: ``t``, ``orders`` (id -> Order), ``pending``
    (ids of unassigned orders), ``idle_aircraft(base_id)`` -> list of
    ``(aircraft_id, soc)``, ``open_bases`` (ids), ``assignment``
    (facility id -> base id), ``legs`` (a LegTable), ``params``
    (:class:`OpsParams`), ``grounded`` (bool).
    """

    def on_event(self, state, event: Event) -> List[Action]:   # pragma: no cover
        raise NotImplementedError


class GreedyDispatcher(Dispatcher):
    def __init__(self):
        self._queued_once = set()
        self._route_cache: Dict[Tuple[str, str], Route] = {}

    # Events that can free capacity or add work.
    TRIGGERS = {EventType.ORDER_CREATED.value, EventType.AIRCRAFT_IDLE.value,
                EventType.UNGROUNDED.value, EventType.AIRCRAFT_REPAIRED.value,
                EventType.BATTERY_SWAP_END.value, EventType.CHARGE_END.value,
                "batch_tick"}

    def on_event(self, state, event: Event) -> List[Action]:
        if event.type not in self.TRIGGERS or state.grounded:
            return []
        return self._dispatch(state, self._ready(state))

    # ── helpers ────────────────────────────────────────────────────────
    def _ready(self, state) -> List[Order]:
        orders = [state.orders[i] for i in state.pending]
        return sorted(orders, key=lambda o: (URGENCY_RANK[o.urgency],
                                             o.deadline_s, o.t_created, o.id))

    def candidate_bases(self, state, o: Order) -> List[str]:
        home = state.assignment.get(o.requester_id)
        others = [b for b in state.open_bases if b != home]
        others.sort(key=lambda b: self._solo(state, b, o).time_s
                    if self._solo(state, b, o).feasible else float("inf"))
        return ([home] if home in state.open_bases else []) + others

    def _solo(self, state, base: str, o: Order) -> Route:
        k = (base, o.id)
        if k not in self._route_cache:
            self._route_cache[k] = plan_route(base, [o], state.legs, state.params)
        return self._route_cache[k]

    def _dispatch(self, state, orders: List[Order]) -> List[Action]:
        acts: List[Action] = []
        taken = set()
        for o in orders:
            routes = [(b, self._solo(state, b, o)) for b in self.candidate_bases(state, o)]
            feas = [(b, r) for b, r in routes if r.feasible]
            if not feas:
                why = routes[0][1].reason if routes else "no open base"
                acts.append(Action("fail", [o.id], reason=why))
                continue
            done = False
            for b, r in feas:
                for ac_id, soc in state.idle_aircraft(b):
                    if ac_id in taken or soc - r.energy_frac < r.min_soc_reserve:
                        continue
                    acts.append(Action("assign", [o.id], ac_id, b, r))
                    taken.add(ac_id)
                    done = True
                    break
                if done:
                    break
            if not done and o.id not in self._queued_once:
                self._queued_once.add(o.id)
                acts.append(Action("queue", [o.id], reason="no aircraft free"))
        return acts


class BatchingDispatcher(GreedyDispatcher):
    """Greedy for URGENT/EMERGENCY; ROUTINE released in tours every
    ``batch_interval_s`` (or alone when its slack runs out)."""

    def __init__(self, slack_release_s: float = 1800.0):
        super().__init__()
        self.slack_release_s = slack_release_s

    def on_event(self, state, event: Event) -> List[Action]:
        if event.type not in self.TRIGGERS or state.grounded:
            return []
        ready = self._ready(state)
        urgent = [o for o in ready if o.urgency != "routine"]
        routine = [o for o in ready if o.urgency == "routine"]
        due = [o for o in routine
               if o.deadline_s - state.t <= self.slack_release_s]
        acts = self._dispatch(state, urgent + due)
        busy = {a.aircraft_id for a in acts if a.aircraft_id}
        done = {i for a in acts for i in a.order_ids}
        if event.type in ("batch_tick", EventType.AIRCRAFT_IDLE.value):
            rest = [o for o in routine if o.id not in done]
            acts += self._tours(state, rest, busy)
        return acts

    def _tours(self, state, orders: List[Order], busy: set) -> List[Action]:
        acts: List[Action] = []
        groups: Dict[str, List[Order]] = {}
        for o in orders:
            bases = self.candidate_bases(state, o)
            b = next((b for b in bases if self._solo(state, b, o).feasible), None)
            if b is None:
                acts.append(Action("fail", [o.id], reason=self._solo(
                    state, bases[0], o).reason if bases else "no open base"))
                continue
            groups.setdefault(b, []).append(o)
        cap = state.params
        for b, group in groups.items():
            idle = [(a, s) for a, s in state.idle_aircraft(b) if a not in busy]
            group.sort(key=lambda o: (o.deadline_s, o.id))
            while group and idle:
                ac_id, soc = idle.pop(0)
                tour = [group.pop(0)]
                route = plan_route(b, tour, state.legs, cap, soc0=soc)
                for o in list(group):
                    if len(route.stops) >= cap.max_tour_stops:
                        break
                    cand = plan_route(b, tour + [o], state.legs, cap, soc0=soc)
                    if not cand.feasible:
                        continue
                    if max(_payload_profile(b, tour + [o], cand)) > state.legs.payload_classes[-1]:
                        continue
                    if all(state.t + cap.preflight("routine") + cand.eta.get(x.id, 0)
                           <= x.deadline_s for x in tour + [o]):
                        tour.append(o)
                        group.remove(o)
                        route = cand
                if not route.feasible:
                    acts.append(Action("fail", [o.id for o in tour],
                                       reason=route.reason))
                    continue
                acts.append(Action("assign", [o.id for o in tour], ac_id, b, route))
                busy.add(ac_id)
        return acts


def _payload_profile(base_id: str, orders: Sequence[Order], route: Route) -> List[float]:
    return [p for (_, _, p) in route.legs] or [0.0]
