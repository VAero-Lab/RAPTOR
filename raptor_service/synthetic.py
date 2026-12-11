"""
Seeded, provenance-labelled emulation inputs (Product 5 §6).

``data/emulation_priors.json`` holds, for every input the emulator needs
and RAPTOR/Product 4 do not have, either a **researched** value with its
source or a **synthetic** prior (a distribution). :func:`draw` turns the
priors into one realization:

* researched values are used as they are;
* synthetic values are drawn from their distribution with the seed;
* ``confirmed`` values (set by the project team, passed as
  ``confirmed={"section.field": value}``) override both and are never
  replaced; a synthetic draw never replaces a researched or confirmed
  value.

Every value carries ``origin`` and the seed, and :func:`check` enforces
the consistency rules of spec §6.1. :func:`realizations` gives the
default 20 draws every validation result is reported across.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PRIORS = REPO / "data" / "emulation_priors.json"
PROTECTED = ("researched", "confirmed")
N_REALIZATIONS = 20


def load_priors(path=PRIORS) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class Value:
    value: object
    origin: str                       # researched | synthetic | confirmed
    seed: Optional[int] = None
    sources: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        v = self.value
        if isinstance(v, np.generic):
            v = v.item()
        return {"value": v, "origin": self.origin, "seed": self.seed,
                "sources": list(self.sources)}


def _sample(dist: dict, rng: np.random.Generator) -> float:
    k = dist["kind"]
    if k == "uniform":
        return float(rng.uniform(dist["lo"], dist["hi"]))
    if k == "triangular":
        lo, mo, hi = dist["lo"], dist["mode"], dist["hi"]
        return float(rng.triangular(lo, mo, hi)) if hi > lo else float(mo)
    if k == "lognormal":
        return float(rng.lognormal(math.log(dist["median"]), dist["sigma"]))
    raise ValueError(f"unknown distribution {k!r}")


# Fields drawn (or read) by draw(): "section.field".
FIELDS = (
    "separation.horizontal_m", "separation.vertical_m", "separation.time_buffer_s",
    "separation.agl_band_m", "separation.max_departure_delay_s",
    "separation.altitude_layers_m",
    "ground_ops.pad_occupancy_s", "ground_ops.preflight_s",
    "ground_ops.preflight_emergency_s", "ground_ops.load_s", "ground_ops.unload_s",
    "ground_ops.swap_s", "ground_ops.charge_c_rate", "ground_ops.pack_max_c_rate",
    "reliability.failures_per_100_flight_h_draw", "reliability.repair_h",
    "reliability.cycle_life_to_80pct", "reliability.soh_retire",
    "weather.wind_mean_ms", "weather.gust_factor", "weather.diurnal_amplitude",
    "weather.gust_sigma", "weather.beaufort_force_limit",
    "weather.rain_peak_hours", "weather.rain_secondary_hours",
    "weather.p_dry_to_wet_peak", "weather.p_dry_to_wet_secondary",
    "weather.p_dry_to_wet_other", "weather.p_wet_to_dry",
    "background_traffic.helicopter_flights_per_day",
    "background_traffic.other_drone_flights_per_day",
    "background_traffic.temporary_zones_per_day",
    "catalogue.vehicle_max_payload_kg",
)


@dataclass
class EmulationInputs:
    """One realization of every emulation input, with provenance."""
    seed: int
    values: Dict[str, Value]
    priors: dict

    def __getitem__(self, key: str):
        return self.values[key].value

    def origin(self, key: str) -> str:
        return self.values[key].origin

    def synthetic_keys(self) -> List[str]:
        return sorted(k for k, v in self.values.items() if v.origin == "synthetic")

    def to_dict(self) -> dict:
        return {"seed": self.seed,
                "values": {k: v.to_dict() for k, v in sorted(self.values.items())}}

    # ── derived objects ────────────────────────────────────────────────
    def ops_params(self, base=None):
        """Product 4 :class:`OpsParams` with the drawn ground times."""
        from dataclasses import replace
        from raptor.network.dispatch import OpsParams
        b = base or OpsParams()
        return replace(b, preflight_s=self["ground_ops.preflight_s"],
                       preflight_emergency_s=self["ground_ops.preflight_emergency_s"],
                       load_s=self["ground_ops.load_s"],
                       unload_s=self["ground_ops.unload_s"],
                       pad_occupancy_s=self["ground_ops.pad_occupancy_s"],
                       swap_s=self["ground_ops.swap_s"],
                       charge_c_rate=self["ground_ops.charge_c_rate"])

    def traffic_params(self, **over):
        from .traffic import TrafficParams
        kw = dict(horizontal_m=self["separation.horizontal_m"],
                  vertical_m=self["separation.vertical_m"],
                  time_buffer_s=self["separation.time_buffer_s"],
                  max_delay_s=self["separation.max_departure_delay_s"],
                  altitude_layers_m=tuple(x for x in self["separation.altitude_layers_m"] if x),
                  agl_band_m=tuple(self["separation.agl_band_m"]))
        kw.update(over)
        return TrafficParams(**kw)

    def mtbf_flight_h(self) -> float:
        return 100.0 / max(self["reliability.failures_per_100_flight_h_draw"], 1e-9)

    def fade_per_cycle(self) -> float:
        return 0.2 / float(self["reliability.cycle_life_to_80pct"])

    def full_charge_s(self, reserve_soc: float = 0.15, cv_factor: float = 1.15) -> float:
        return (1.0 - reserve_soc) / self["ground_ops.charge_c_rate"] * 3600.0 * cv_factor

    # ── weather ────────────────────────────────────────────────────────
    def rain_windows(self, days: float, seed: int) -> List[Tuple[float, float]]:
        """Hourly two-state (dry/wet) Markov chain, afternoon-weighted;
        every wet hour is a no-fly window (consecutive hours merged)."""
        rng = np.random.default_rng([seed, 7001])
        pk, sc = self["weather.rain_peak_hours"], self["weather.rain_secondary_hours"]
        wet, out = False, []
        for hr in range(int(math.ceil(days * 24))):
            h = hr % 24
            if wet:
                wet = not (rng.random() < self["weather.p_wet_to_dry"])
            else:
                p = (self["weather.p_dry_to_wet_peak"] if pk[0] <= h < pk[1] else
                     self["weather.p_dry_to_wet_secondary"] if sc[0] <= h < sc[1] else
                     self["weather.p_dry_to_wet_other"])
                wet = bool(rng.random() < p)
            if wet:
                t0 = hr * 3600.0
                if out and abs(out[-1][1] - t0) < 1e-6:
                    out[-1] = (out[-1][0], t0 + 3600.0)
                else:
                    out.append((t0, t0 + 3600.0))
        return out

    def wind_hourly(self, days: float, seed: int, mean_ms: float = None) -> np.ndarray:
        """Hourly 10 m wind [m/s]: diurnal sinusoid (peak in the
        afternoon) around the climatology, times a log-normal gust term."""
        rng = np.random.default_rng([seed, 7002])
        m = mean_ms or self["weather.wind_mean_ms"]
        a = self["weather.diurnal_amplitude"]
        peak = self.values["weather.peak_hour"].value
        n = int(math.ceil(days * 24))
        h = np.arange(n) % 24
        base = m * (1 + a * np.cos(2 * np.pi * (h - peak) / 24.0))
        s = self["weather.gust_sigma"]
        return base * rng.lognormal(-0.5 * s * s, s, n)

    def wind_windows(self, days: float, seed: int,
                     speedup: float = 1.3) -> List[Tuple[float, float]]:
        """Hours whose gust at flight height exceeds the Beaufort limit
        (:func:`raptor.wind.beaufort_limit_ms`, conservative)."""
        from raptor.wind import beaufort_limit_ms
        lim = beaufort_limit_ms(int(self["weather.beaufort_force_limit"]))
        w = self.wind_hourly(days, seed) * speedup * self["weather.gust_factor"]
        return [(i * 3600.0, (i + 1) * 3600.0) for i, v in enumerate(w) if v > lim]


def _get(priors: dict, key: str) -> dict:
    sec, fld = key.split(".")
    return priors[sec][fld]


def draw(seed: int = 0, priors: dict = None,
         confirmed: Dict[str, object] = None) -> EmulationInputs:
    """One realization; see the module docstring for the precedence."""
    priors = priors or load_priors()
    confirmed = dict(confirmed or {})
    rng = np.random.default_rng([seed, 6000])
    vals: Dict[str, Value] = {}
    for key in FIELDS:
        p = _get(priors, key)
        srcs = list(p.get("sources", []) or p.get("informed_by", []))
        if key in confirmed:
            vals[key] = Value(confirmed[key], "confirmed", None, srcs)
            # Keep the stream aligned whatever is confirmed.
            if "dist" in p:
                _sample(p["dist"], rng)
            continue
        if p.get("origin") in PROTECTED and "value" in p:
            vals[key] = Value(p["value"], p["origin"], None, srcs)
            continue
        if "dist" in p:
            vals[key] = Value(_sample(p["dist"], rng), "synthetic", seed, srcs)
        else:
            vals[key] = Value(p["value"], p.get("origin", "synthetic"),
                              seed if p.get("origin") == "synthetic" else None, srcs)
    ph = priors["weather"]["diurnal_amplitude"].get("peak_hour", [14.0, 14.0])
    vals["weather.peak_hour"] = Value(float(rng.uniform(*ph)), "synthetic", seed)
    inp = EmulationInputs(seed, vals, priors)
    _enforce(inp, rng)
    return inp


def _enforce(inp: EmulationInputs, rng) -> None:
    """Make a draw consistent. Only synthetic values are adjusted; a
    protected value that breaks a rule is reported by :func:`check`."""
    v = inp.values

    def free(k):
        return v[k].origin == "synthetic"

    # time buffer >= pad occupancy
    if v["separation.time_buffer_s"].value < v["ground_ops.pad_occupancy_s"].value:
        if free("separation.time_buffer_s"):
            v["separation.time_buffer_s"].value = v["ground_ops.pad_occupancy_s"].value
        elif free("ground_ops.pad_occupancy_s"):
            v["ground_ops.pad_occupancy_s"].value = v["separation.time_buffer_s"].value
    # emergency preparation <= routine preparation
    if v["ground_ops.preflight_emergency_s"].value > v["ground_ops.preflight_s"].value:
        if free("ground_ops.preflight_emergency_s"):
            v["ground_ops.preflight_emergency_s"].value = v["ground_ops.preflight_s"].value
        elif free("ground_ops.preflight_s"):
            v["ground_ops.preflight_s"].value = v["ground_ops.preflight_emergency_s"].value
    # charge rate within the pack's C rating
    cmax = float(v["ground_ops.pack_max_c_rate"].value)
    if v["ground_ops.charge_c_rate"].value > cmax and free("ground_ops.charge_c_rate"):
        v["ground_ops.charge_c_rate"].value = cmax
    # swap time < charge time
    if v["ground_ops.swap_s"].value >= inp.full_charge_s() and free("ground_ops.swap_s"):
        v["ground_ops.swap_s"].value = 0.5 * inp.full_charge_s()


def check(inp: EmulationInputs) -> List[str]:
    """Spec §6.1 consistency rules on the scalar inputs. Empty = all hold."""
    out = []
    band = inp["separation.agl_band_m"]
    if not inp["separation.vertical_m"] < band[1] - band[0]:
        out.append("vertical minimum not smaller than the usable AGL band")
    if inp["separation.time_buffer_s"] < inp["ground_ops.pad_occupancy_s"] - 1e-9:
        out.append("time buffer < pad occupancy")
    if not inp["ground_ops.swap_s"] < inp.full_charge_s():
        out.append("swap time >= charge time")
    if inp["ground_ops.preflight_emergency_s"] > inp["ground_ops.preflight_s"] + 1e-9:
        out.append("EMERGENCY handling slower than ROUTINE")
    if inp["ground_ops.charge_c_rate"] > inp["ground_ops.pack_max_c_rate"] + 1e-9:
        out.append("charge rate above the pack C rating")
    if not 0 < inp["reliability.soh_retire"] < 1:
        out.append("state-of-health retirement threshold outside (0, 1)")
    for k in ("separation.horizontal_m", "separation.vertical_m",
              "ground_ops.swap_s", "ground_ops.charge_c_rate", "reliability.repair_h"):
        if not inp[k] > 0:
            out.append(f"{k} not positive")
    return out


def realizations(n: int = N_REALIZATIONS, base_seed: int = 0, priors: dict = None,
                 confirmed: Dict[str, object] = None) -> List[EmulationInputs]:
    priors = priors or load_priors()
    return [draw(base_seed + k, priors, confirmed) for k in range(n)]


# ═══════════════════════════════════════════════════════════════════════
# ORDER CATALOGUE
# ═══════════════════════════════════════════════════════════════════════

def catalogue(priors: dict = None) -> Dict[str, dict]:
    priors = priors or load_priors()
    return {it["id"]: it for it in priors["catalogue"]["items"]}


def pick_item(order_type: str, rng: np.random.Generator, priors: dict) -> Optional[dict]:
    share = priors["catalogue"]["item_share"].get(order_type)
    if not share:
        return None
    ids = sorted(share)
    p = np.array([share[i] for i in ids], float)
    i = ids[int(rng.choice(len(ids), p=p / p.sum()))]
    return catalogue(priors)[i]


def item_payload(item: dict, rng: np.random.Generator, max_payload: float) -> float:
    lo, mo, hi = item["mass_kg"]
    return float(min(rng.triangular(lo, mo, hi) if hi > lo else mo, max_payload))


def item_deadline(item: dict, t_created: float, deadline_s: float) -> Tuple[float, bool]:
    """Cold-chain items get a hard deadline: the earlier of the urgency
    target and the item's maximum transport time."""
    if item.get("cold_chain"):
        return min(deadline_s, t_created + 3600.0 * float(item["max_transport_h"])), True
    return deadline_s, False
