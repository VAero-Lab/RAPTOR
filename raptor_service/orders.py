"""
Order generation for the emulator (Product 5 §5.4).

Wraps the Product 4 sampler (:meth:`raptor.network.demand.DemandModel.sample`)
with the scenario's demand multiplier and surge windows, and optionally
tags each order with a catalogue item (``data/emulation_priors.json``):
its mass, and for cold-chain items a hard deadline — the earlier of the
urgency's response target and the item's maximum transport time.

The whole day is sampled when a scenario loads (seeded) and handed to the
simulator, which releases each order at its creation time as the clock
reaches it; manual orders from the API join the same queue. Sampling
up front is what makes a run reproducible from its seed.

Also here: arbitrary drop points for the "unknown destinations" scenario.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from raptor.network.demand import (DAY_S, DemandAssumptions, DemandModel,
                                   Order, Surge, load_zones)

from . import synthetic as syn


def surges_from_spec(specs) -> List[Surge]:
    out = []
    for s in specs:
        out.append(Surge(s.t_start_s, s.t_end_s, s.multiplier,
                         order_types=list(s.order_types) if s.order_types else None,
                         centre=(s.centre.lat, s.centre.lon) if s.centre else None,
                         radius_km=s.radius_km,
                         urgency_split=dict(s.urgency_split) if s.urgency_split else None,
                         ramp_s=s.ramp_s, label=s.label))
    return out


def demand_model(facilities, legs, scenario, assumptions: DemandAssumptions = None,
                 zones=None) -> DemandModel:
    A = (assumptions or DemandAssumptions()).scaled(scenario.demand_multiplier)
    return DemandModel(facilities, zones, A, surges_from_spec(scenario.surges),
                       scenario.order_types, legs=legs)


def generate(facilities, legs, scenario, priors: dict = None,
             assumptions: DemandAssumptions = None, zones=None,
             id_prefix: str = "g") -> Tuple[List[Order], DemandModel]:
    """Every generated order of the scenario, seeded by ``scenario.seed``."""
    dm = demand_model(facilities, legs, scenario, assumptions, zones)
    orders = dm.sample(0.0, scenario.duration_s, seed=scenario.seed,
                       id_prefix=id_prefix)
    if scenario.use_catalogue:
        tag_catalogue(orders, scenario.seed, priors or syn.load_priors(),
                      dm.A.max_payload_kg)
    return orders, dm


def tag_catalogue(orders: Sequence[Order], seed: int, priors: dict,
                  max_payload: float) -> None:
    rng = np.random.default_rng([seed, 8100])
    for o in orders:
        it = syn.pick_item(o.order_type, rng, priors)
        if it is None:
            continue
        o.payload_kg = round(syn.item_payload(it, rng, max_payload), 2)
        o.deadline_s, hard = syn.item_deadline(it, o.t_created, o.deadline_s)
        o.tags.append(f"item:{it['id']}")
        if hard:
            o.tags.append("cold_chain")


# ── arbitrary destinations ─────────────────────────────────────────────

def arbitrary_points(n: int, seed: int, zones=None, inside=None,
                     prohibited=None, jitter_km: float = 1.5,
                     max_tries: int = 50) -> List[Tuple[float, float]]:
    """``n`` population-weighted drop points: a parish reference point
    drawn by population, jittered by up to ``jitter_km``; redrawn until
    ``inside(lat, lon)`` (in the DEM) holds and ``prohibited(lat, lon)``
    (inside a prohibited airspace zone) does not."""
    zones = zones if zones is not None else load_zones()
    rng = np.random.default_rng([seed, 8200])
    pop = np.array([z.population for z in zones], float)
    p = pop / pop.sum()
    out = []
    for _ in range(n):
        for _try in range(max_tries):
            z = zones[int(rng.choice(len(zones), p=p))]
            r = jitter_km * math.sqrt(rng.random())
            a = rng.uniform(0, 2 * math.pi)
            lat = z.lat + r * math.sin(a) / 110.574
            lon = z.lon + r * math.cos(a) / (111.320 * math.cos(math.radians(z.lat)))
            if inside is not None and not inside(lat, lon):
                continue
            if prohibited is not None and prohibited(lat, lon):
                continue
            out.append((round(lat, 6), round(lon, 6)))
            break
    return out
