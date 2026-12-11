"""
Medical scenarios for the operations network (ROUND5 §8).

Four situations a district health network actually faces, each posed as
the question it answers. They share the facilities, leg table and network
design; they differ in what is ordered, where, how urgently, and what the
weather allows.

A  Routine day        lab samples and pharmacy resupply, the network's
                      bread and butter. What does it cost to run, and is
                      batching worth the wait it adds?
B  Rural emergencies  blood units and emergency kits to the rural
                      parishes. Which rural centres can be reached inside
                      30 minutes, and which cannot be reached at all?
                      (No road comparison: road travel times are not
                      available yet; see ROUND5 §8.)
C  Respiratory season lab and medication demand ramps up for a week while
                      afternoon storms close the airspace. Does the fleet
                      sized for a normal day keep up, and how long does
                      the backlog take to clear?
D  Mass casualties    a local surge of blood and emergency kits around an
                      incident in the south of the city, on top of
                      routine traffic. Are emergencies still served in
                      time, and what does routine work give up?

Every number below that is not a census or regulation figure is a named,
swept placeholder (``DemandAssumptions``, ``Surge``, ``Weather``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .demand import (DAY_S, DemandAssumptions, DemandModel, DemandZone,
                     OrderType, Surge, _km, load_zones)

H = 3600.0

#: Incident site for scenario D: Quitumbe, on the southern trunk road
#: (Av. Maldonado / terminal terrestre), a plausible mass-casualty site.
QUITUMBE = (-0.2967, -78.5480)


# ═══════════════════════════════════════════════════════════════════════
# WEATHER
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class Weather:
    """Stochastic no-fly windows: afternoon convective storms (rain,
    gusts above the aircraft's Beaufort limit). PLACEHOLDER climatology:
    Quito's rainy season brings afternoon storms most days; the shares
    and durations here are assumptions to be swept, not station data."""
    p_storm_day: float = 0.0
    start_h: Tuple[float, float] = (13.0, 17.0)
    duration_h: Tuple[float, float] = (1.0, 2.5)
    label: str = "calm"

    def windows(self, days: float, seed: int) -> List[Tuple[float, float]]:
        rng = np.random.default_rng([seed, 7919])
        out = []
        for d in range(int(np.ceil(days))):
            if rng.random() < self.p_storm_day:
                t0 = d * DAY_S + rng.uniform(*self.start_h) * H
                out.append((t0, t0 + rng.uniform(*self.duration_h) * H))
        return out


# ═══════════════════════════════════════════════════════════════════════
# SCENARIO
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class MedicalScenario:
    key: str
    title: str
    question: str
    rationale: str
    days: float = 1.0
    order_types: Optional[List[str]] = None
    #: Restrict requesters: None, "rural" or "urban".
    requesters: Optional[str] = None
    assumptions: DemandAssumptions = field(default_factory=DemandAssumptions)
    surges: List[Surge] = field(default_factory=list)
    weather: Weather = field(default_factory=Weather)
    dispatchers: Tuple[str, ...] = ("greedy",)
    replications: int = 10
    #: Window [s] the scenario's headline KPIs are read over (None: all).
    focus_window_s: Optional[Tuple[float, float]] = None

    def demand(self, facilities, zones: Sequence[DemandZone] = None,
               legs=None) -> DemandModel:
        zones = list(zones) if zones is not None else load_zones()
        filt = None
        if self.requesters:
            kinds = facility_parish_kind(facilities, zones)
            filt = (lambda f, want=self.requesters: kinds.get(f.id) == want)
        return DemandModel(facilities, zones, self.assumptions, self.surges,
                           self.order_types, filt, legs)

    def describe(self) -> dict:
        return {"key": self.key, "title": self.title, "question": self.question,
                "rationale": self.rationale, "days": self.days,
                "order_types": self.order_types, "requesters": self.requesters,
                "demand_multiplier": self.assumptions.demand_multiplier,
                "surges": [s.label or f"x{s.multiplier:g}" for s in self.surges],
                "weather": self.weather.label, "dispatchers": list(self.dispatchers),
                "replications": self.replications}


def facility_parish_kind(facilities, zones: Sequence[DemandZone]) -> Dict[str, str]:
    """urban / rural for each facility: the kind of its nearest parish
    reference point (parish polygons are not in the dataset)."""
    out = {}
    for f in facilities:
        z = min(zones, key=lambda z: _km(f.lat, f.lon, z.lat, z.lon))
        out[f.id] = z.kind
    return out


def _with_types(A: DemandAssumptions, **changes) -> DemandAssumptions:
    """Copy of ``A`` with some order types' specs replaced field-wise:
    ``_with_types(A, blood_product={"rate_per_1000_per_day": 0.04})``."""
    types = dict(A.types)
    for k, ch in changes.items():
        types[k] = replace(types[k], **ch)
    return replace(A, types=types)


def scenarios() -> Dict[str, MedicalScenario]:
    MED, LAB = OrderType.MEDICATION.value, OrderType.LAB_SAMPLE.value
    BLOOD, KIT = OrderType.BLOOD_PRODUCT.value, OrderType.EMERGENCY_KIT.value
    base = DemandAssumptions()
    out = {}

    out["A"] = MedicalScenario(
        "A", "Routine day: laboratory samples and pharmacy resupply",
        "What does a normal working day cost to run, and is batching "
        "worth the wait it adds to routine deliveries?",
        "Most of a medical drone network's flights are scheduled, "
        "non-urgent: samples from health centres to hospital labs and "
        "medicines back. Their 4-hour target leaves room to group stops.",
        days=1.0, order_types=[MED, LAB],
        dispatchers=("greedy", "batching"), replications=10)

    out["B"] = MedicalScenario(
        "B", "Rural emergencies: blood and emergency kits to rural parishes",
        "Which rural health centres can receive a blood unit or an "
        "emergency kit within 30 minutes, and which cannot be reached?",
        "Postpartum haemorrhage and trauma need blood within the hour; "
        "rural centres have no blood bank and long, mountainous road "
        "access. Rates are raised x10 over the district baseline so a "
        "month of rural emergencies is visible in the replications.",
        days=1.0, order_types=[BLOOD, KIT], requesters="rural",
        assumptions=_with_types(
            base,
            blood_product={"rate_per_1000_per_day": 0.04,
                           "urgency_split": {"routine": 0.0, "urgent": 0.4,
                                             "emergency": 0.6}},
            emergency_kit={"rate_per_1000_per_day": 0.02}),
        dispatchers=("greedy",), replications=30)

    out["C"] = MedicalScenario(
        "C", "Respiratory season: a week-long surge under afternoon storms",
        "Does the fleet sized for a normal day keep up when lab and "
        "medication demand climbs for a week while storms close the "
        "airspace in the afternoon, and how fast does the backlog clear?",
        "Acute respiratory infections peak in Quito's rainy season, "
        "raising swab and medication traffic; the same season brings "
        "afternoon convective storms that ground small aircraft.",
        days=7.0, order_types=[MED, LAB],
        assumptions=_with_types(
            base, lab_sample={"urgency_split": {"routine": 0.70, "urgent": 0.30,
                                                "emergency": 0.0}}),
        surges=[Surge(1 * DAY_S, 5 * DAY_S, 1.8, order_types=[LAB, MED],
                      ramp_s=DAY_S, label="respiratory surge x1.8 (days 2-5)")],
        weather=Weather(p_storm_day=0.6, label="afternoon storms p=0.6"),
        dispatchers=("batching",), replications=5)

    out["D"] = MedicalScenario(
        "D", "Mass-casualty incident in the south of the city",
        "When an incident floods nearby facilities with requests for "
        "blood and emergency kits, are emergencies still served inside "
        "30 minutes, and how much do routine deliveries slip?",
        "A bus crash or structural collapse sends dozens of casualties "
        "to the closest facilities within hours; blood and critical "
        "drugs must be redistributed from banks across the district.",
        days=1.0, order_types=None,
        surges=[Surge(10 * H, 16 * H, 40.0, order_types=[BLOOD, KIT],
                      centre=QUITUMBE, radius_km=8.0, ramp_s=0.25 * H,
                      urgency_split={"routine": 0.0, "urgent": 0.2,
                                     "emergency": 0.8},
                      label="MCI at Quitumbe 10:00-16:00, x40 within 8 km")],
        dispatchers=("greedy", "batching"), replications=10,
        focus_window_s=(10 * H, 18 * H))
    return out


def rural_facilities(facilities, zones=None) -> List[str]:
    k = facility_parish_kind(facilities, zones if zones is not None else load_zones())
    return sorted(i for i, v in k.items() if v == "rural")
