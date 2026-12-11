"""
Demand: population -> order rates -> timestamped orders.
[contract — Product 5's order generator reuses :meth:`DemandModel.sample`]

Input is population per demand zone (the DMQ parishes from the 2022
census by default; nothing here depends on that zoning) and the facility
table. Each zone is linked to facilities by a catchment rule, and each
order type has

* a **rate** per 1,000 inhabitants per day (named, swept assumptions);
* an **urgency split** over :class:`raptor.scenarios.MedicalUrgency`;
* a **flow pattern** — where the item is picked up and where it goes
  (a lab sample goes from a first-level centre to a facility with a
  clinical laboratory; blood from a blood bank to a facility that
  transfuses but has none);
* a **payload** distribution (triangular, kg);
* an **hourly profile** that makes arrivals a non-homogeneous Poisson
  process, sampled by thinning, and gated by the requesting facility's
  opening hours.

Every number below is an ASSUMPTION with a default, a name and a place
in the sweep. None is a measured demand figure for Quito.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict, replace
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..scenarios import MedicalUrgency
from .facilities import HealthFacility

DAY_S = 86400.0


class OrderType(str, Enum):
    MEDICATION = "medication"
    LAB_SAMPLE = "lab_sample"
    BLOOD_PRODUCT = "blood_product"
    EMERGENCY_KIT = "emergency_kit"


URGENCIES = (MedicalUrgency.ROUTINE, MedicalUrgency.URGENT,
             MedicalUrgency.EMERGENCY)


@dataclass
class Order:
    """One delivery request.  [contract]"""
    id: str
    t_created: float                 # s since the start of the run
    order_type: str
    urgency: str                     # MedicalUrgency value
    requester_id: str                # the facility that asked
    pickup_id: str                   # where the item is loaded
    dropoff_id: str                  # where it is delivered
    payload_kg: float
    deadline_s: float                # absolute time the target expires
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def urgency_enum(self) -> MedicalUrgency:
        return MedicalUrgency(self.urgency)


# ═══════════════════════════════════════════════════════════════════════
# ASSUMPTIONS
# ═══════════════════════════════════════════════════════════════════════

def _flat():
    return [1.0] * 24


def _daytime():
    # 07:00-19:00 working day with a late-morning peak; ~0 at night.
    p = [0.05] * 7 + [1.2, 1.8, 2.0, 1.9, 1.6, 1.3, 1.4, 1.5, 1.4, 1.1, 0.9] \
        + [0.4, 0.2, 0.1, 0.05, 0.05, 0.05]
    return p


def _clinical():
    # Emergencies: a broad daytime hump with a real night tail.
    return [0.6, 0.5, 0.5, 0.5, 0.5, 0.6, 0.8, 1.0, 1.2, 1.3, 1.3, 1.3,
            1.3, 1.2, 1.2, 1.2, 1.2, 1.3, 1.4, 1.3, 1.1, 0.9, 0.8, 0.7]


@dataclass
class OrderTypeSpec:
    """Assumptions for one order type."""
    rate_per_1000_per_day: float
    urgency_split: Dict[str, float]          # MedicalUrgency value -> share
    payload_kg: Tuple[float, float, float]   # triangular (min, mode, max)
    hourly_profile: List[float]
    #: Catchment level the zone demand attaches to: 1 = nearest
    #: first-level facility, 2 = nearest hospital (care level >= 2).
    attach_level: int
    note: str = ""


@dataclass
class DemandAssumptions:
    """The named, swept demand assumptions (ROUND5 §4).

    Defaults are placeholders chosen to give a few hundred orders a day
    across the district — the scale of an established national drone
    medical network — and are swept ±50 % in every study.
    """
    types: Dict[str, OrderTypeSpec] = field(default_factory=lambda: {
        OrderType.MEDICATION.value: OrderTypeSpec(
            0.050, {"routine": 0.80, "urgent": 0.20, "emergency": 0.0},
            (0.3, 1.0, 2.5), _daytime(), 1,
            "Resupply of first-level centres from a hospital pharmacy."),
        OrderType.LAB_SAMPLE.value: OrderTypeSpec(
            0.080, {"routine": 0.85, "urgent": 0.15, "emergency": 0.0},
            (0.2, 0.5, 1.2), _daytime(), 1,
            "Samples from first-level centres to a hospital laboratory."),
        OrderType.BLOOD_PRODUCT.value: OrderTypeSpec(
            0.004, {"routine": 0.30, "urgent": 0.30, "emergency": 0.40},
            (1.0, 1.5, 2.5), _clinical(), 1,
            "Units from a blood bank to a facility that transfuses "
            "without one (obstetric and trauma haemorrhage)."),
        OrderType.EMERGENCY_KIT.value: OrderTypeSpec(
            0.002, {"routine": 0.0, "urgent": 0.30, "emergency": 0.70},
            (0.5, 1.0, 2.0), _clinical(), 1,
            "Antidotes, antivenom, critical drugs from a hospital."),
    })
    #: Creation-to-delivery targets [s] per urgency (configurable).
    response_target_s: Dict[str, float] = field(default_factory=lambda: {
        "routine": 4 * 3600.0, "urgent": 3600.0, "emergency": 1800.0})
    #: Opening hours [h, h) for each operating_hours class.
    opening_hours: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "daytime": (7.0, 17.0), "extended": (7.0, 22.0), "24h": (0.0, 24.0)})
    demand_multiplier: float = 1.0
    max_payload_kg: float = 2.5

    def scaled(self, k: float) -> "DemandAssumptions":
        return replace(self, demand_multiplier=self.demand_multiplier * k)

    def to_dict(self) -> dict:
        return asdict(self)


# ═══════════════════════════════════════════════════════════════════════
# ZONES AND CATCHMENTS
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DemandZone:
    id: str
    name: str
    population: int
    lat: float
    lon: float
    kind: str = ""                   # "urban" | "rural" parish


def load_zones(path=None) -> List[DemandZone]:
    path = path or Path(__file__).resolve().parents[2] / "data" / "dmq_demand.json"
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return [DemandZone(z["id"], z["name"], int(z["population"]),
                       float(z["lat"]), float(z["lon"]), z.get("kind", ""))
            for z in doc["zones"]]


def _km(a_lat, a_lon, b_lat, b_lon) -> float:
    r = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def nearest(lat: float, lon: float, facilities: Sequence[HealthFacility],
            pred: Callable[[HealthFacility], bool] = lambda f: True,
            exclude: str = None) -> Optional[HealthFacility]:
    cand = [f for f in facilities if f.in_dem and pred(f) and f.id != exclude]
    if not cand:
        return None
    return min(cand, key=lambda f: _km(lat, lon, f.lat, f.lon))


def catchments(zones: Sequence[DemandZone],
               facilities: Sequence[HealthFacility]) -> Dict[int, Dict[str, int]]:
    """Population attached to each facility, per catchment level.

    Level 1: every zone to its nearest first-level facility (falling back
    to the nearest facility of any level if the zone has none nearer).
    Level 2: every zone to its nearest hospital.
    """
    out = {1: {}, 2: {}}
    for z in zones:
        f1 = (nearest(z.lat, z.lon, facilities, lambda f: f.care_level == 1)
              or nearest(z.lat, z.lon, facilities))
        f2 = nearest(z.lat, z.lon, facilities,
                     lambda f: (f.care_level or 0) >= 2) or f1
        out[1][f1.id] = out[1].get(f1.id, 0) + z.population
        out[2][f2.id] = out[2].get(f2.id, 0) + z.population
    return out


# ═══════════════════════════════════════════════════════════════════════
# FLOWS: where each order type is picked up and delivered
# ═══════════════════════════════════════════════════════════════════════

def _supplier(requester: HealthFacility, facilities, pred, outbound: bool,
              reachable) -> Optional[HealthFacility]:
    """The nearest facility satisfying ``pred``; with ``reachable``, the
    nearest one the network can fly between (supplier -> requester when
    ``outbound``, requester -> supplier otherwise). Falls back to the
    plain nearest when none is reachable, so the order still exists and
    fails visibly in the simulation instead of vanishing."""
    cand = sorted((f for f in facilities
                   if f.in_dem and pred(f) and f.id != requester.id),
                  key=lambda f: _km(requester.lat, requester.lon, f.lat, f.lon))
    if not cand:
        return None
    if reachable is not None:
        for f in cand:
            a, b = (f.id, requester.id) if outbound else (requester.id, f.id)
            if reachable(a, b):
                return f
    return cand[0]


def route_order(order_type: str, requester: HealthFacility,
                facilities: Sequence[HealthFacility],
                reachable: Callable[[str, str], bool] = None
                ) -> Optional[Tuple[str, str]]:
    """``(pickup_id, dropoff_id)`` for an order raised at ``requester``,
    or ``None`` if the requester serves itself (e.g. blood requested at a
    facility that has its own blood bank).

    The supplier is the nearest qualifying facility — or, given
    ``reachable(from_id, to_id)``, the nearest one with a flyable leg to
    or from the requester. A health network re-routes supply when the
    usual source cannot be reached; without this, one blocked leg (a
    prohibited zone between a centre and its nearest hospital) would cut
    a centre off although other hospitals can serve it.
    """
    lvl = requester.care_level or 0
    if order_type == OrderType.LAB_SAMPLE.value:
        if requester.has_clinical_lab and lvl >= 2:
            return None
        lab = _supplier(requester, facilities,
                        lambda f: bool(f.has_clinical_lab) and (f.care_level or 0) >= 2,
                        False, reachable)
        return (requester.id, lab.id) if lab else None
    if order_type == OrderType.BLOOD_PRODUCT.value:
        if requester.has_blood_bank:
            return None
        bank = _supplier(requester, facilities, lambda f: bool(f.has_blood_bank),
                         True, reachable)
        return (bank.id, requester.id) if bank else None
    if order_type == OrderType.MEDICATION.value:
        if lvl >= 2:
            return None
        ph = _supplier(requester, facilities,
                       lambda f: bool(f.has_pharmacy) and (f.care_level or 0) >= 2,
                       True, reachable)
        return (ph.id, requester.id) if ph else None
    if order_type == OrderType.EMERGENCY_KIT.value:
        if lvl >= 2:
            return None
        h = _supplier(requester, facilities,
                      lambda f: bool(f.has_emergency) and (f.care_level or 0) >= 2,
                      True, reachable)
        return (h.id, requester.id) if h else None
    raise ValueError(order_type)


# ═══════════════════════════════════════════════════════════════════════
# SURGES (scenario shapes)
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class Surge:
    """A time window in which demand is multiplied.

    ``facility_ids`` limits it to requesters; ``centre``/``radius_km``
    makes it local, decaying linearly to 1 at the radius (a mass-casualty
    incident). ``urgency_split`` overrides the type's split inside the
    window (a surge raises the emergency share).
    """
    t_start_s: float
    t_end_s: float
    multiplier: float
    order_types: Optional[List[str]] = None
    facility_ids: Optional[List[str]] = None
    centre: Optional[Tuple[float, float]] = None
    radius_km: float = 0.0
    urgency_split: Optional[Dict[str, float]] = None
    ramp_s: float = 0.0
    label: str = ""

    def factor(self, t: float, f: HealthFacility, order_type: str) -> float:
        if not (self.t_start_s <= t < self.t_end_s):
            return 1.0
        if self.order_types and order_type not in self.order_types:
            return 1.0
        if self.facility_ids and f.id not in self.facility_ids:
            return 1.0
        k = self.multiplier
        if self.ramp_s > 0:
            frac = min((t - self.t_start_s) / self.ramp_s, 1.0)
            k = 1.0 + (k - 1.0) * frac
        if self.centre is not None:
            d = _km(f.lat, f.lon, *self.centre)
            if d >= self.radius_km:
                return 1.0
            k = 1.0 + (k - 1.0) * (1.0 - d / max(self.radius_km, 1e-9))
        return k


# ═══════════════════════════════════════════════════════════════════════
# THE MODEL
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class Stream:
    """One (requester, order type) arrival stream."""
    requester_id: str
    order_type: str
    pickup_id: str
    dropoff_id: str
    base_rate_per_s: float           # mean rate, profile and gates excluded


class DemandModel:
    """Rates per facility and order type, and a seedable order sampler.
    [contract]
    """

    def __init__(self, facilities: Sequence[HealthFacility],
                 zones: Sequence[DemandZone] = None,
                 assumptions: DemandAssumptions = None,
                 surges: Sequence[Surge] = (),
                 order_types: Sequence[str] = None,
                 facility_filter: Callable[[HealthFacility], bool] = None,
                 legs=None):
        self.facilities = [f for f in facilities if f.in_dem]
        self.by_id = {f.id: f for f in self.facilities}
        self.zones = list(zones) if zones is not None else load_zones()
        self.A = assumptions or DemandAssumptions()
        self.surges = list(surges)
        self.order_types = list(order_types or self.A.types)
        self.filter = facility_filter
        #: With a leg table, each order goes to the nearest supplier the
        #: network can fly to (see :func:`route_order`).
        self.reachable = (None if legs is None else
                          (lambda a, b: legs.usable(a, b, self.A.max_payload_kg)))
        self.catch = catchments(self.zones, self.facilities)
        self.streams = self._streams()

    def _streams(self) -> List[Stream]:
        out = []
        for ot in self.order_types:
            spec = self.A.types[ot]
            pop = self.catch[1 if spec.attach_level == 1 else 2]
            for fid, n in sorted(pop.items()):
                f = self.by_id[fid]
                if self.filter is not None and not self.filter(f):
                    continue
                r = route_order(ot, f, self.facilities, self.reachable)
                if r is None or r[0] == r[1]:
                    continue
                per_day = spec.rate_per_1000_per_day * n / 1000.0
                out.append(Stream(fid, ot, r[0], r[1],
                                  per_day * self.A.demand_multiplier / DAY_S))
        return out

    # ── rates ──────────────────────────────────────────────────────────
    def _open(self, f: HealthFacility, t: float) -> bool:
        h = (t % DAY_S) / 3600.0
        a, b = self.A.opening_hours.get(f.operating_hours or "daytime",
                                        (7.0, 17.0))
        return a <= h < b

    def _profile(self, ot: str, t: float) -> float:
        p = self.A.types[ot].hourly_profile
        return p[int((t % DAY_S) // 3600) % 24] / (sum(p) / 24.0)

    def rate(self, s: Stream, t: float) -> float:
        """lambda(t) for one stream [orders/s]."""
        f = self.by_id[s.requester_id]
        if not self._open(f, t):
            return 0.0
        k = 1.0
        for sg in self.surges:
            k *= sg.factor(t, f, s.order_type)
        return s.base_rate_per_s * self._profile(s.order_type, t) * k

    def expected_per_day(self) -> Dict[str, float]:
        """Expected orders per day by type (integrated over day 0)."""
        out: Dict[str, float] = {}
        ts = np.arange(0, DAY_S, 600.0) + 300.0
        for s in self.streams:
            out[s.order_type] = out.get(s.order_type, 0.0) + \
                sum(self.rate(s, t) for t in ts) * 600.0
        return out

    def expected_by_pair(self, urgency: str = None,
                         t0: float = 0.0, t1: float = DAY_S) -> Dict[Tuple[str, str, str], float]:
        """Expected orders over [t0, t1) per (pickup, dropoff, urgency)."""
        out: Dict[Tuple[str, str, str], float] = {}
        ts = np.arange(t0, t1, 600.0) + 300.0
        for s in self.streams:
            n = sum(self.rate(s, t) for t in ts) * 600.0
            split = self.A.types[s.order_type].urgency_split
            for u, share in split.items():
                if share <= 0 or (urgency and u != urgency):
                    continue
                k = (s.pickup_id, s.dropoff_id, u)
                out[k] = out.get(k, 0.0) + n * share
        return out

    # ── sampling ───────────────────────────────────────────────────────
    def _urgency(self, s: Stream, t: float, rng) -> str:
        split = self.A.types[s.order_type].urgency_split
        f = self.by_id[s.requester_id]
        for sg in self.surges:
            if sg.urgency_split and sg.factor(t, f, s.order_type) > 1.0:
                split = sg.urgency_split
        keys = [u.value for u in URGENCIES if split.get(u.value, 0) > 0]
        p = np.array([split[k] for k in keys], float)
        return keys[int(rng.choice(len(keys), p=p / p.sum()))]

    def sample(self, t0: float, t1: float, seed: int = 0,
               id_prefix: str = "o") -> List[Order]:
        """Timestamped orders in [t0, t1), by thinning.  [contract]

        Each stream draws from its own generator seeded by
        ``(seed, stream index)``, so adding a scenario surge changes only
        the streams it touches.
        """
        orders: List[Order] = []
        dt = 300.0
        for i, s in enumerate(self.streams):
            rng = np.random.default_rng([seed, i])
            # Upper bound of the rate over the window, per 5-min step.
            grid = np.arange(t0, t1, dt)
            lam_max = max((self.rate(s, t + 0.5 * dt) for t in grid), default=0.0)
            for t in grid:
                lam_max = max(lam_max, self.rate(s, t), self.rate(s, t + dt - 1e-6))
            if lam_max <= 0:
                continue
            t = t0
            while True:
                t += rng.exponential(1.0 / lam_max)
                if t >= t1:
                    break
                if rng.random() * lam_max > self.rate(s, t):
                    continue
                spec = self.A.types[s.order_type]
                lo, mode, hi = spec.payload_kg
                p = float(min(rng.triangular(lo, mode, hi), self.A.max_payload_kg))
                u = self._urgency(s, t, rng)
                orders.append(Order(
                    id="", t_created=float(t), order_type=s.order_type,
                    urgency=u, requester_id=s.requester_id,
                    pickup_id=s.pickup_id, dropoff_id=s.dropoff_id,
                    payload_kg=round(p, 2),
                    deadline_s=float(t + self.A.response_target_s[u])))
        orders.sort(key=lambda o: (o.t_created, o.requester_id, o.order_type))
        for k, o in enumerate(orders):
            o.id = f"{id_prefix}{k:05d}"
        return orders

    def summary(self) -> dict:
        e = self.expected_per_day()
        return {"streams": len(self.streams),
                "expected_orders_per_day": {k: round(v, 1) for k, v in e.items()},
                "total_per_day": round(sum(e.values()), 1),
                "population": sum(z.population for z in self.zones),
                "demand_multiplier": self.A.demand_multiplier}
