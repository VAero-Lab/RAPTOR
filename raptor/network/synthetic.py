"""
Random but logically consistent facility attributes (ROUND5 §3.3).

Fills every attribute still ``null`` after research with a draw from the
per-typology priors in ``data/facility_priors.json``, then enforces the
consistency rules of :func:`raptor.network.facilities.consistency_problems`.

Guarantees:

* **seeded** — the same seed gives the same table, byte for byte;
* **protective** — a ``researched`` or ``confirmed`` value is never
  changed. When a protected value conflicts with a draw, the *drawn*
  field is the one adjusted;
* **labelled** — every drawn value carries ``origin: synthetic`` and the
  seed.

The priors are assumptions, not facts. Run several realizations and
report how much a result depends on them (:func:`generate_realizations`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .facilities import (
    ATTRIBUTE_FIELDS, CARE_LEVEL, PRIORS, PROTECTED_ORIGINS, HealthFacility,
    Provenance, Typology, consistency_problems,
)


def load_priors(path=PRIORS) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def area_per_pad_m2(priors: dict) -> float:
    ps = priors["pad_sizing"]
    d = float(ps["largest_vehicle_dimension_m"])
    side = ps["fato_factor"] * d + 2 * max(ps["safety_margin_m"], 0.25 * d)
    return side * side


def _haversine_km(a_lat, a_lon, b_lat, b_lon) -> float:
    r = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


class _Filler:
    """Fills one facility under one random state."""

    def __init__(self, f: HealthFacility, priors: dict,
                 rng: np.random.Generator, seed: int):
        self.f, self.priors, self.rng, self.seed = f, priors, rng, seed
        self.t = priors["typology"][f.typology]
        self.app = area_per_pad_m2(priors)

    def free(self, fld: str) -> bool:
        """True if the field may be written (not researched/confirmed)."""
        return self.f.origin_of(fld) not in PROTECTED_ORIGINS

    def put(self, fld: str, value, note: str = "") -> None:
        self.f.set(fld, value, Provenance("synthetic", seed=self.seed,
                                          note=note))

    def draw_if_missing(self, fld: str, value, note: str = "") -> None:
        if getattr(self.f, fld) is None and self.free(fld):
            self.put(fld, value, note)

    def bern(self, p: float) -> bool:
        return bool(self.rng.random() < p)

    def landing_dist(self) -> Dict[str, float]:
        dist = dict(self.t["landing_area"])
        uc = self.priors.get("urban_core")
        if uc and "open_ground" in dist:
            d = _haversine_km(self.f.lat, self.f.lon,
                              uc["centre_lat"], uc["centre_lon"])
            if d < uc["radius_km"]:
                dist["open_ground"] *= uc["open_ground_factor"]
        tot = sum(dist.values())
        return {k: v / tot for k, v in dist.items()}

    def fill(self) -> None:
        f, t, rng = self.f, self.t, self.rng
        lvl = CARE_LEVEL[Typology(f.typology)]
        if f.care_level is None or self.free("care_level"):
            if f.care_level != lvl:
                self.put("care_level", lvl, "derived from typology")

        # Draw in dependency order. Every draw happens whether or not it is
        # used, so one facility's research cannot shift another's draws:
        # the random stream is consumed identically for every facility.
        u = {k: rng.random() for k in ("pharm", "lab", "bb", "emer", "land",
                                       "area", "pads", "host", "beds")}

        self.draw_if_missing("has_clinical_lab", bool(u["lab"] < t["p_clinical_lab"]))
        self.draw_if_missing("has_pharmacy", bool(u["pharm"] < t["p_pharmacy"]))
        self.draw_if_missing("has_blood_bank", bool(u["bb"] < t["p_blood_bank"]))
        self.draw_if_missing("has_emergency", bool(u["emer"] < t["p_emergency"]))
        self.draw_if_missing("operating_hours",
                             "24h" if f.has_emergency else t["hours"])
        lo, hi = t["beds"]
        self.draw_if_missing("beds", int(lo + round(u["beds"] * (hi - lo))))

        if f.landing_area is None and self.free("landing_area"):
            dist = self.landing_dist()
            keys = sorted(dist)
            cum = np.cumsum([dist[k] for k in keys])
            self.put("landing_area", keys[int(np.searchsorted(cum, u["land"] * cum[-1]))])
        if f.landing_area_m2 is None and self.free("landing_area_m2") \
                and f.landing_area not in (None, "none"):
            a0, a1 = self.priors["landing_area_m2"][f.landing_area]
            self.put("landing_area_m2", round(a0 + u["area"] * (a1 - a0), 0))
        if f.n_pads is None and self.free("n_pads"):
            p0, p1 = t["pads"]
            n = int(p0 + math.floor(u["pads"] * (p1 - p0 + 1)))
            self.put("n_pads", min(n, p1))
        if f.can_host_base is None and self.free("can_host_base"):
            p = t["p_can_host_base"]
            if f.ownership == "private":
                p *= self.priors.get("private_can_host_base_factor", 1.0)
            self.put("can_host_base", bool(u["host"] < p))
        self.enforce()

    # ── consistency ────────────────────────────────────────────────────
    def enforce(self) -> None:
        """Adjust free fields until every rule holds (bounded loop)."""
        f = self.f
        for _ in range(6):
            changed = False
            if f.care_level and f.care_level >= 2:
                for fld in ("has_pharmacy", "has_clinical_lab"):
                    if getattr(f, fld) is False and self.free(fld):
                        self.put(fld, True, "set by rule: care level >= 2")
                        changed = True
            if f.has_blood_bank and f.has_clinical_lab is False:
                if self.free("has_clinical_lab"):
                    self.put("has_clinical_lab", True, "set by rule: blood bank")
                elif self.free("has_blood_bank"):
                    self.put("has_blood_bank", False, "set by rule: no lab")
                changed = True
            if f.has_emergency and f.operating_hours not in (None, "24h"):
                if self.free("operating_hours"):
                    self.put("operating_hours", "24h", "set by rule: emergency")
                elif self.free("has_emergency"):
                    self.put("has_emergency", False, "set by rule: hours")
                changed = True
            if f.landing_area == "none":
                if f.n_pads not in (None, 0) and self.free("n_pads"):
                    self.put("n_pads", 0, "set by rule: no landing area")
                    changed = True
                if f.landing_area_m2 is not None and self.free("landing_area_m2"):
                    self.put("landing_area_m2", None, "no landing area")
                    changed = True
                if f.can_host_base and self.free("can_host_base"):
                    self.put("can_host_base", False, "set by rule: no landing area")
                    changed = True
            elif f.landing_area is not None:
                if f.n_pads == 0 and self.free("n_pads"):
                    # A landing area exists: it holds at least one pad.
                    self.put("n_pads", 1, "set by rule: landing area")
                    changed = True
                if f.landing_area_m2 is not None and f.n_pads is not None:
                    cap = int(math.floor(f.landing_area_m2 / self.app))
                    if f.n_pads > cap:
                        if self.free("landing_area_m2"):
                            self.put("landing_area_m2",
                                     float(math.ceil(f.n_pads * self.app)),
                                     "set by rule: room for the pads")
                        elif self.free("n_pads"):
                            self.put("n_pads", cap, "set by rule: area")
                        changed = True
            if f.can_host_base:
                if (f.n_pads is not None and f.n_pads < 1) or \
                        f.operating_hours == "daytime":
                    if self.free("can_host_base"):
                        self.put("can_host_base", False,
                                 "set by rule: no pad or daytime hours")
                        changed = True
            if not changed:
                break


def fill_facility(f: HealthFacility, priors: dict, rng: np.random.Generator,
                  seed: int) -> HealthFacility:
    """A filled copy of ``f``; the original is not modified."""
    g = f.copy()
    if g.typology is None:
        raise ValueError(f"{g.id}: typology is unset; the base file must "
                         f"give every facility a typology before sampling")
    _Filler(g, priors, rng, seed).fill()
    return g


def generate_realization(facilities: List[HealthFacility], seed: int,
                         priors: dict = None) -> List[HealthFacility]:
    """One complete, consistent attribute table under ``seed``.

    Each facility gets its own stream derived from ``(seed, index)``, so
    adding a facility at the end does not change the others' draws.
    """
    priors = priors or load_priors()
    out = []
    for i, f in enumerate(facilities):
        rng = np.random.default_rng([seed, i])
        out.append(fill_facility(f, priors, rng, seed))
    return out


def generate_realizations(facilities: List[HealthFacility], n: int,
                          base_seed: int = 0,
                          priors: dict = None) -> List[dict]:
    """``n`` realizations with seeds ``base_seed .. base_seed + n - 1``."""
    priors = priors or load_priors()
    return [{"seed": base_seed + k,
             "facilities": [g.to_dict() for g in
                            generate_realization(facilities, base_seed + k,
                                                 priors)]}
            for k in range(n)]


def all_problems(facilities: List[HealthFacility],
                 priors: dict = None) -> Dict[str, List[str]]:
    """Consistency problems per facility id (empty dict = all clean)."""
    app = area_per_pad_m2(priors or load_priors())
    out = {}
    for f in facilities:
        p = consistency_problems(f, app)
        if p:
            out[f.id] = p
    return out
