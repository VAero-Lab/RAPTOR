"""
Location-allocation and fleet sizing.

A mixed-integer model chooses where to open bases, which facility each
base serves and how many aircraft it needs; a simulation loop then
adjusts the fleet until operational targets are met.

MILP back end
-------------
``scipy.optimize.milp`` — the HiGHS solver, already inside scipy >= 1.9,
so the network layer needs no new dependency. :func:`solve` is the thin
interface the rest of the module uses; swapping in OR-Tools or PuLP means
reimplementing that one function.

Model (ROUND5 §6)
-----------------
Sets: candidate bases J (``can_host_base`` and inside the DEM); demand
items I = (requester, pick-up, drop-off, order type, urgency), each with
an expected daily rate lambda_i from the demand model.

Decisions: ``y_j`` in {0,1} open base j; ``x_ij`` in [0,1] share of item i
served from j; ``n_j`` in Z+ aircraft at j.

Feasibility: ``x_ij = 0`` unless the mission base -> pick-up -> drop-off
-> base is flyable from j on one charge keeping the urgency's reserve
(leg table, SOC coupled) **and** its response time (preflight + flight +
handling up to delivery) fits the urgency's target.

Capacity: ``sum_i lambda_i x_ij W_ij <= n_j * H * rho`` with W the
aircraft-time per order (mission + battery turnaround), H the operating
hours and rho the target utilisation (0.7; the margin absorbs queueing,
which the simulation then checks).

Pads: peak hourly take-offs at j within what ``n_pads`` can clear.

Objectives: ``cost`` (bases and aircraft, full coverage of coverable
demand), ``coverage`` (urgency-weighted MCLP under a base count and fleet
cap), ``energy``; :func:`pareto_front` sweeps an epsilon-constraint on
coverage; :func:`p_sweep` solves p-median and p-center for p = 1..P.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .demand import DAY_S, DemandModel, Order
from .dispatch import OpsParams, plan_route

DESIGN_SCHEMA_VERSION = "1.0"
URGENCY_WEIGHT = {"emergency": 10.0, "urgent": 3.0, "routine": 1.0}


@dataclass
class CostParams:
    """Annualised costs — PLACEHOLDERS, not quotes; swept."""
    base_fixed_per_year: float = 40000.0
    aircraft_per_year: float = 30000.0
    currency: str = "USD (placeholder)"


@dataclass
class DesignParams:
    rho: float = 0.7                     # target utilisation
    #: Hours over which the daily demand arrives: most of it is daytime
    #: (07-17 h centres, clinical peaks), so capacity is counted over an
    #: operating day, not 24 h. Fleet sizing by simulation then corrects.
    hours_per_day: float = 12.0
    max_aircraft_per_base: int = 12
    peak_factor: float = 2.0             # peak-hour rate / mean hourly rate
    urgency_weight: Dict[str, float] = field(default_factory=lambda: dict(URGENCY_WEIGHT))
    #: Use the leg table's wind case for design (calm by default).
    wind_case: str = "calm"


@dataclass
class DemandItem:
    requester_id: str
    pickup_id: str
    dropoff_id: str
    order_type: str
    urgency: str
    rate_per_day: float
    payload_kg: float

    @property
    def key(self) -> str:
        return (f"{self.requester_id}|{self.pickup_id}|{self.dropoff_id}|"
                f"{self.order_type}|{self.urgency}")


def demand_items(dm: DemandModel) -> List[DemandItem]:
    """Expected daily demand per (requester, flow, type, urgency)."""
    ts = np.arange(0, DAY_S, 600.0) + 300.0
    out = []
    for s in dm.streams:
        n = float(sum(dm.rate(s, t) for t in ts) * 600.0)
        spec = dm.A.types[s.order_type]
        lo, mode, hi = spec.payload_kg
        p = min((lo + mode + hi) / 3.0, dm.A.max_payload_kg)
        for u, share in spec.urgency_split.items():
            if share > 0 and n * share > 0:
                out.append(DemandItem(s.requester_id, s.pickup_id, s.dropoff_id,
                                      s.order_type, u, n * share, p))
    return out


@dataclass
class Mission:
    feasible: bool
    response_s: float            # creation -> delivery, no queueing
    aircraft_s: float            # aircraft busy time per order
    energy_wh: float
    reason: str = ""
    charge_s: float = 0.0        # charger time to refill the pack used


def mission_table(items: Sequence[DemandItem], bases: Sequence[str], legs,
                  ops: OpsParams, targets: Dict[str, float]) -> Dict[Tuple[int, str], Mission]:
    """Every (item, base) mission's feasibility, response and cost."""
    usable = float(getattr(legs, "usable_wh", 0.0) or 0.0)
    out = {}
    for i, it in enumerate(items):
        o = Order("tmpl", 0.0, it.order_type, it.urgency, it.requester_id,
                  it.pickup_id, it.dropoff_id, it.payload_kg,
                  targets[it.urgency])
        for b in bases:
            r = plan_route(b, [o], legs, ops)
            pre = ops.preflight(it.urgency)
            resp = pre + r.eta.get("tmpl", r.time_s)
            turn = (ops.swap_s if ops.battery_policy == "swap"
                    else ops.charge_time_s(1.0 - r.energy_frac))
            ok = r.feasible and resp <= targets[it.urgency]
            why = r.reason if not r.feasible else (
                "" if ok else f"response {resp / 60:.0f} min > target "
                              f"{targets[it.urgency] / 60:.0f} min")
            e_wh = r.energy_frac * usable if usable else r.energy_frac
            out[(i, b)] = Mission(ok, resp, pre + r.time_s + turn, e_wh, why,
                                  ops.charge_time_s(1.0 - r.energy_frac))
    return out


# ═══════════════════════════════════════════════════════════════════════
# SOLVER INTERFACE
# ═══════════════════════════════════════════════════════════════════════

def solve(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, lb=None, ub=None,
          integrality=None, time_limit: float = 60.0, mip_gap: float = 1e-6):
    """Minimise c.x subject to linear constraints: the single MILP entry
    point (HiGHS through scipy). Returns ``(x, objective, status_msg)``;
    ``x`` is None when infeasible."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix
    cons = []
    if A_ub is not None and len(b_ub):
        cons.append(LinearConstraint(csr_matrix(A_ub), -np.inf, b_ub))
    if A_eq is not None and len(b_eq):
        cons.append(LinearConstraint(csr_matrix(A_eq), b_eq, b_eq))
    n = len(c)
    res = milp(c=np.asarray(c, float), constraints=cons,
               integrality=np.asarray(integrality if integrality is not None
                                      else np.zeros(n), int),
               bounds=Bounds(lb if lb is not None else np.zeros(n),
                             ub if ub is not None else np.full(n, np.inf)),
               options={"time_limit": time_limit, "mip_rel_gap": mip_gap,
                        "disp": False})
    if res.x is None:
        return None, float("nan"), res.message
    return res.x, float(res.fun), res.message


# ═══════════════════════════════════════════════════════════════════════
# NETWORK DESIGN  [contract]
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class NetworkDesign:
    """Open bases, assignments, fleet and expected performance.  [contract]"""
    open_bases: List[str]
    assignment: Dict[str, str]                 # requester facility -> base
    fleet: Dict[str, int]
    coverage_by_urgency: Dict[str, float]      # expected share within target
    expected_utilisation: Dict[str, float]
    expected_energy_wh_per_day: float
    expected_orders_per_day: float
    objective: str
    cost_per_year: float = 0.0
    uncovered: List[str] = field(default_factory=list)
    agl_enforced: bool = False
    ceiling_m: float = 150.0
    vehicle_id: str = "va23"
    synthetic_label: str = ""
    params: dict = field(default_factory=dict)
    schema_version: str = DESIGN_SCHEMA_VERSION

    @property
    def total_aircraft(self) -> int:
        return int(sum(self.fleet.values()))

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path) -> None:
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "NetworkDesign":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_geojson(self, facilities) -> dict:
        """Bases as points (fleet, utilisation), assignments as lines."""
        by = {f.id: f for f in facilities}
        feats = []
        for b in self.open_bases:
            f = by[b]
            feats.append({"type": "Feature",
                          "geometry": {"type": "Point", "coordinates": [f.lon, f.lat, f.ground_elev]},
                          "properties": {"kind": "base", "id": b, "name": f.name,
                                         "fleet": self.fleet.get(b, 0),
                                         "utilisation": round(self.expected_utilisation.get(b, 0.0), 3),
                                         "n_pads": f.n_pads}})
        for fid, b in sorted(self.assignment.items()):
            if fid == b or fid not in by:
                continue
            f, g = by[fid], by[b]
            feats.append({"type": "Feature",
                          "geometry": {"type": "LineString",
                                       "coordinates": [[g.lon, g.lat], [f.lon, f.lat]]},
                          "properties": {"kind": "assignment", "base": b, "facility": fid}})
        return {"type": "FeatureCollection", "schema_version": self.schema_version,
                "properties": {"objective": self.objective,
                               "agl_enforced": self.agl_enforced,
                               "ceiling_m": self.ceiling_m,
                               "synthetic": self.synthetic_label},
                "features": feats}


# ═══════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════

class LocationModel:
    """The MILP of the module docstring, built once and solved under
    different objectives."""

    def __init__(self, facilities, dm: DemandModel, legs, ops: OpsParams = None,
                 design: DesignParams = None, cost: CostParams = None,
                 candidates: Sequence[str] = None, synthetic_label: str = ""):
        self.fac = [f for f in facilities if f.in_dem]
        self.by = {f.id: f for f in self.fac}
        self.dm, self.legs = dm, legs
        self.ops = ops or OpsParams()
        self.P = design or DesignParams()
        self.C = cost or CostParams()
        self.label = synthetic_label
        self.J = list(candidates) if candidates is not None else \
            [f.id for f in self.fac if f.can_host_base]
        self.items = demand_items(dm)
        self.targets = dm.A.response_target_s
        self.M = mission_table(self.items, self.J, legs, self.ops, self.targets)
        self.coverable = [i for i in range(len(self.items))
                          if any(self.M[(i, j)].feasible for j in self.J)]

    # ── variable layout: [y_j | n_j | x_ij (feasible pairs only)] ──────
    def _layout(self):
        J = self.J
        pairs = [(i, j) for i in range(len(self.items)) for j in J
                 if self.M[(i, j)].feasible]
        ny = len(J)
        idx_x = {p: 2 * ny + k for k, p in enumerate(pairs)}
        return J, pairs, ny, idx_x, 2 * ny + len(pairs)

    def _common(self, nvar, J, pairs, ny, idx_x, binary_x=False):
        rows, b = [], []
        H = self.P.hours_per_day * 3600.0 * self.P.rho
        jpos = {j: k for k, j in enumerate(J)}
        # x_ij <= y_j
        for (i, j), k in idx_x.items():
            r = np.zeros(nvar); r[k] = 1; r[jpos[j]] = -1
            rows.append(r); b.append(0.0)
        # capacity: sum lambda W x - n H <= 0
        for j in J:
            r = np.zeros(nvar); r[ny + jpos[j]] = -H
            for (i, jj), k in idx_x.items():
                if jj == j:
                    r[k] = self.items[i].rate_per_day * self.M[(i, j)].aircraft_s
            rows.append(r); b.append(0.0)
        # chargers: sum lambda C x - chargers_per_aircraft n H_day <= 0
        Hd = self.P.hours_per_day * 3600.0
        for j in J:
            r = np.zeros(nvar); r[ny + jpos[j]] = -self.ops.chargers_per_aircraft * Hd
            for (i, jj), k in idx_x.items():
                if jj == j:
                    r[k] = self.items[i].rate_per_day * self.M[(i, j)].charge_s
            rows.append(r); b.append(0.0)
        # n_j <= Nmax y_j
        for j in J:
            r = np.zeros(nvar); r[ny + jpos[j]] = 1; r[jpos[j]] = -self.P.max_aircraft_per_base
            rows.append(r); b.append(0.0)
        # pads: peak take-offs per hour <= n_pads * 3600 / (2 * occupancy)
        for j in J:
            pads = max(int(self.by[j].n_pads or 0), 1)
            cap = pads * 3600.0 / (2 * self.ops.pad_occupancy_s)
            r = np.zeros(nvar)
            for (i, jj), k in idx_x.items():
                if jj == j:
                    r[k] = self.items[i].rate_per_day / 24.0 * self.P.peak_factor
            rows.append(r); b.append(cap)
        # each item at most once
        by_item: Dict[int, List[int]] = {}
        for (i, j), k in idx_x.items():
            by_item.setdefault(i, []).append(k)
        for i, ks in by_item.items():
            r = np.zeros(nvar); r[ks] = 1
            rows.append(r); b.append(1.0)
        integ = np.zeros(nvar)
        integ[:2 * ny] = 1
        if binary_x:
            integ[2 * ny:] = 1
        ub = np.full(nvar, 1.0)
        ub[ny:2 * ny] = self.P.max_aircraft_per_base
        return np.array(rows), np.array(b), integ, ub, by_item

    def _design(self, x, J, pairs, ny, idx_x, objective: str) -> NetworkDesign:
        jpos = {j: k for k, j in enumerate(J)}
        open_ = [j for j in J if x[jpos[j]] > 0.5]
        share: Dict[int, Dict[str, float]] = {}
        for (i, j), k in idx_x.items():
            if x[k] > 1e-6:
                share.setdefault(i, {})[j] = x[k]
        # Single-source each requester on its largest share of demand.
        weight: Dict[str, Dict[str, float]] = {}
        for i, sj in share.items():
            it = self.items[i]
            for j, v in sj.items():
                weight.setdefault(it.requester_id, {})
                weight[it.requester_id][j] = weight[it.requester_id].get(j, 0.0) \
                    + v * it.rate_per_day
        assign = {r: max(w, key=w.get) for r, w in weight.items()}
        # Requesters with nothing coverable: nearest open base, for the record.
        for it in self.items:
            if it.requester_id not in assign and open_:
                assign[it.requester_id] = min(
                    open_, key=lambda j: self.M[(self.items.index(it), j)].response_s)
        cov, tot = {}, {}
        energy = 0.0
        H = self.P.hours_per_day * 3600.0
        work = {j: 0.0 for j in open_}
        for i, it in enumerate(self.items):
            tot[it.urgency] = tot.get(it.urgency, 0.0) + it.rate_per_day
            j = assign.get(it.requester_id)
            if j in open_ and self.M[(i, j)].feasible:
                cov[it.urgency] = cov.get(it.urgency, 0.0) + it.rate_per_day
                energy += it.rate_per_day * self.M[(i, j)].energy_wh
                work[j] += it.rate_per_day * self.M[(i, j)].aircraft_s
        fleet = {j: max(int(round(x[ny + jpos[j]])), 1) for j in open_}
        # Re-size to the single-sourced workload (the MILP sized the split one).
        charge = {j: 0.0 for j in open_}
        for i, it in enumerate(self.items):
            j = assign.get(it.requester_id)
            if j in open_ and self.M[(i, j)].feasible:
                charge[j] += it.rate_per_day * self.M[(i, j)].charge_s
        for j in open_:
            fleet[j] = max(1, int(math.ceil(work[j] / (H * self.P.rho) - 1e-9)),
                           int(math.ceil(charge[j] / (H * self.ops.chargers_per_aircraft) - 1e-9)))
        util = {j: work[j] / (fleet[j] * H) for j in open_}
        cost = (len(open_) * self.C.base_fixed_per_year
                + sum(fleet.values()) * self.C.aircraft_per_year)
        unc = sorted({self.items[i].key for i in range(len(self.items))
                      if i not in self.coverable})
        # The optimiser's own solution, before single-sourcing: what an
        # epsilon-constraint or Pareto study actually traded off.
        w = self.P.urgency_weight
        wtot = sum(w[it.urgency] * it.rate_per_day for it in self.items) or 1.0
        wcov = sum(w[self.items[i].urgency] * self.items[i].rate_per_day * v
                   for i, sj in share.items() for v in sj.values())
        n_milp = {j: int(round(x[ny + jpos[j]])) for j in open_}
        milp = {"fleet": n_milp, "aircraft": int(sum(n_milp.values())),
                "cost": len(open_) * self.C.base_fixed_per_year
                        + sum(n_milp.values()) * self.C.aircraft_per_year,
                "weighted_coverage": wcov / wtot,
                "energy_wh_per_day": sum(self.items[i].rate_per_day * v
                                         * self.M[(i, j)].energy_wh
                                         for i, sj in share.items()
                                         for j, v in sj.items())}
        return NetworkDesign(
            open_bases=sorted(open_), assignment=assign, fleet=fleet,
            coverage_by_urgency={u: cov.get(u, 0.0) / t for u, t in tot.items() if t},
            expected_utilisation=util, expected_energy_wh_per_day=energy,
            expected_orders_per_day=sum(tot.values()), objective=objective,
            cost_per_year=cost, uncovered=unc,
            agl_enforced=bool(self.legs.meta.get("agl_enforced", False)),
            ceiling_m=float(self.legs.ceiling_m), vehicle_id=self.legs.vehicle_id,
            synthetic_label=self.label,
            params={"milp": milp, "rho": self.P.rho, "targets_s": self.targets,
                    "cost": asdict(self.C), "wind_case": self.P.wind_case})

    # ── objectives ─────────────────────────────────────────────────────
    def min_cost(self, min_coverage: float = None) -> Optional[NetworkDesign]:
        """Cheapest network. ``min_coverage`` None: every coverable item
        fully served; otherwise urgency-weighted coverage >= that share
        of the coverable weight (the epsilon constraint)."""
        J, pairs, ny, idx_x, nvar = self._layout()
        A, b, integ, ub, by_item = self._common(nvar, J, pairs, ny, idx_x)
        c = np.zeros(nvar)
        c[:ny] = self.C.base_fixed_per_year
        c[ny:2 * ny] = self.C.aircraft_per_year
        A_eq, b_eq = [], []
        w = self.P.urgency_weight
        if min_coverage is None:
            for i, ks in by_item.items():
                r = np.zeros(nvar); r[ks] = 1
                A_eq.append(r); b_eq.append(1.0)
        else:
            tot = sum(w[self.items[i].urgency] * self.items[i].rate_per_day
                      for i in by_item)
            r = np.zeros(nvar)
            for (i, j), k in idx_x.items():
                r[k] = -w[self.items[i].urgency] * self.items[i].rate_per_day
            A = np.vstack([A, r]); b = np.append(b, -min_coverage * tot)
        # tiny energy tie-break so equal-cost designs prefer less energy
        for (i, j), k in idx_x.items():
            c[k] = 1e-6 * self.items[i].rate_per_day * self.M[(i, j)].energy_wh
        x, _, msg = solve(c, A, b, np.array(A_eq) if A_eq else None,
                          np.array(b_eq) if b_eq else None, None, ub, integ)
        return None if x is None else self._design(x, J, pairs, ny, idx_x, "min_cost")

    def max_coverage(self, p: int, max_aircraft: int = None) -> Optional[NetworkDesign]:
        """Urgency-weighted MCLP with exactly ``p`` bases."""
        J, pairs, ny, idx_x, nvar = self._layout()
        A, b, integ, ub, _ = self._common(nvar, J, pairs, ny, idx_x)
        c = np.zeros(nvar)
        w = self.P.urgency_weight
        for (i, j), k in idx_x.items():
            c[k] = -w[self.items[i].urgency] * self.items[i].rate_per_day
        c[ny:2 * ny] = 1e-6                          # fewest aircraft on ties
        A_eq = [np.r_[np.ones(ny), np.zeros(nvar - ny)]]
        b_eq = [float(p)]
        if max_aircraft is not None:
            r = np.zeros(nvar); r[ny:2 * ny] = 1
            A = np.vstack([A, r]); b = np.append(b, max_aircraft)
        x, _, _ = solve(c, A, b, np.array(A_eq), np.array(b_eq), None, ub, integ)
        return None if x is None else self._design(x, J, pairs, ny, idx_x,
                                                    f"max_coverage(p={p})")

    def min_energy(self, max_cost: float = None) -> Optional[NetworkDesign]:
        """Least expected daily energy serving every coverable item."""
        J, pairs, ny, idx_x, nvar = self._layout()
        A, b, integ, ub, by_item = self._common(nvar, J, pairs, ny, idx_x)
        c = np.zeros(nvar)
        for (i, j), k in idx_x.items():
            c[k] = self.items[i].rate_per_day * self.M[(i, j)].energy_wh
        A_eq = []
        for i, ks in by_item.items():
            r = np.zeros(nvar); r[ks] = 1
            A_eq.append(r)
        if max_cost is not None:
            r = np.zeros(nvar)
            r[:ny] = self.C.base_fixed_per_year
            r[ny:2 * ny] = self.C.aircraft_per_year
            A = np.vstack([A, r]); b = np.append(b, max_cost)
        x, _, _ = solve(c, A, b, np.array(A_eq), np.ones(len(A_eq)), None, ub, integ)
        return None if x is None else self._design(x, J, pairs, ny, idx_x, "min_energy")

    def p_median(self, p: int, center: bool = False) -> Optional[NetworkDesign]:
        """p-median (demand-weighted mean response) or p-center (worst
        response) with exactly ``p`` bases; items no open base can serve
        within target stay uncovered (and are reported)."""
        J, pairs, ny, idx_x, nvar0 = self._layout()
        nvar = nvar0 + (1 if center else 0)
        A, b, integ, ub, by_item = self._common(nvar0, J, pairs, ny, idx_x,
                                                binary_x=center)
        if center:
            A = np.hstack([A, np.zeros((A.shape[0], 1))])
            integ = np.append(integ, 0); ub = np.append(ub, np.inf)
        c = np.zeros(nvar)
        big = 10 * max(self.targets.values())
        for (i, j), k in idx_x.items():
            it = self.items[i]
            c[k] = it.rate_per_day * (self.M[(i, j)].response_s - big) * (0 if center else 1)
        if center:
            c[-1] = 1.0
            # z >= sum_j T_ij x_ij for each item; serve everything coverable
            rows = []
            for i, ks in by_item.items():
                r = np.zeros(nvar)
                for (ii, j), k in idx_x.items():
                    if ii == i:
                        r[k] = self.M[(i, j)].response_s
                r[-1] = -1
                rows.append(r)
            A = np.vstack([A] + rows); b = np.append(b, np.zeros(len(rows)))
        A_eq = [np.r_[np.ones(ny), np.zeros(nvar - ny)]]
        b_eq = [float(p)]
        if center:
            for i, ks in by_item.items():
                r = np.zeros(nvar); r[ks] = 1
                A_eq.append(r); b_eq.append(1.0)
        x, _, _ = solve(c, A, b, np.array(A_eq), np.array(b_eq), None, ub, integ)
        if x is None:
            return None
        return self._design(x[:nvar0], J, pairs, ny, idx_x,
                            f"{'p_center' if center else 'p_median'}(p={p})")


def p_sweep(model: LocationModel, p_max: int, center: bool = False) -> List[dict]:
    """Coverage, response and fleet for p = 1..p_max bases."""
    out = []
    for p in range(1, min(p_max, len(model.J)) + 1):
        d = model.p_median(p, center=center)
        if d is None:
            continue
        out.append({"p": p, "design": d, "bases": d.open_bases,
                    "aircraft": d.total_aircraft, "cost": d.cost_per_year,
                    **{f"coverage_{u}": v for u, v in d.coverage_by_urgency.items()}})
    return out


def pareto_front(model: LocationModel, eps=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)) -> List[NetworkDesign]:
    """Cost vs coverage (epsilon-constraint), energy reported per point."""
    out = []
    for e in eps:
        d = model.min_cost(min_coverage=e)
        if d is not None:
            d.params["epsilon_coverage"] = e
            out.append(d)
    return out


# ═══════════════════════════════════════════════════════════════════════
# FLEET SIZING BY SIMULATION
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class FleetTargets:
    emergency_p95_min: float = 30.0
    urgent_p95_min: float = 60.0
    on_time_share: float = 0.95


def size_fleet_by_simulation(design: NetworkDesign, facilities, legs,
                             demand: DemandModel, dispatcher_factory,
                             ops: OpsParams = None, targets: FleetTargets = None,
                             replications: int = 5, days: float = 1.0,
                             seed: int = 0, max_iter: int = 12,
                             sim_kw: dict = None) -> Tuple[NetworkDesign, List[dict]]:
    """
    Adjust ``fleet`` until the simulated KPIs meet ``targets``: add an
    aircraft where it is busiest while a target is missed; then remove
    from the least-busy base while all targets still hold. Returns the
    sized design and the history of every fleet tried.
    """
    from .kpis import compute_kpis, summarise
    from .simulation import NetworkConfig, SimConfig, Simulation
    ops = ops or OpsParams()
    targets = targets or FleetTargets()
    sim_kw = sim_kw or {}
    fleet = dict(design.fleet)
    history = []
    orders_by_rep = [demand.sample(0, days * DAY_S, seed=seed + r)
                     for r in range(replications)]

    def evaluate(fl):
        runs = []
        for r in range(replications):
            net = NetworkConfig(design.open_bases, fl, design.assignment)
            log = Simulation(facilities, legs, net, orders_by_rep[r],
                             dispatcher_factory(), ops,
                             SimConfig(duration_s=days * DAY_S, seed=seed + r,
                                       **sim_kw)).run()
            runs.append(compute_kpis(log))
        s = summarise(runs)
        ub = {b: float(np.mean([k["utilisation_by_base"].get(b, 0) for k in runs]))
              for b in fl}
        def g(key):
            v = s.get(key, {}).get("mean", float("nan"))
            return v if np.isfinite(v) else 0.0
        ok = (g("emergency.response_p95_min") <= targets.emergency_p95_min
              and g("urgent.response_p95_min") <= targets.urgent_p95_min
              and g("all.on_time_share") >= targets.on_time_share)
        history.append({"fleet": dict(fl), "ok": ok, "summary": s,
                        "util_by_base": ub})
        return ok, ub

    def gap(h):
        """Total relative shortfall against the targets (0 when met)."""
        s = h["summary"]
        def g(key, default):
            v = s.get(key, {}).get("mean", float("nan"))
            return v if np.isfinite(v) else default
        return (max(g("emergency.response_p95_min", 0) / targets.emergency_p95_min - 1, 0)
                + max(g("urgent.response_p95_min", 0) / targets.urgent_p95_min - 1, 0)
                + max(1 - g("all.on_time_share", 1) / targets.on_time_share, 0))

    ok, ub = evaluate(fleet)
    it = 0
    unattainable = False
    stalls = 0
    while not ok and it < max_iter:
        b = max(ub, key=ub.get)
        before = gap(history[-1])
        trial = dict(fleet)
        trial[b] += 1
        ok, ub2 = evaluate(trial)
        it += 1
        if not ok and gap(history[-1]) >= before - 1e-3:
            stalls += 1
            if stalls >= 2:
                # Two more aircraft did not help: the shortfall is
                # geometric (legs too long for the target), not capacity.
                unattainable = True
                break
        else:
            stalls = 0
        fleet, ub = trial, ub2
    while ok and it < max_iter:
        cands = sorted((b for b in fleet if fleet[b] > 1), key=lambda b: ub[b])
        if not cands:
            break
        trial = dict(fleet)
        trial[cands[0]] -= 1
        ok2, ub2 = evaluate(trial)
        it += 1
        if not ok2:
            break
        fleet, ub = trial, ub2
    sized = NetworkDesign.from_dict({**design.to_dict(), "fleet": fleet,
                                     "objective": design.objective + "+sim_sized"})
    sized.params = dict(design.params, fleet_targets=asdict(targets),
                        replications=replications,
                        targets_met=bool(ok and not unattainable),
                        targets_unattainable_by_fleet=unattainable)
    return sized, history
