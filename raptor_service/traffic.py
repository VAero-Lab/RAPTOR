"""
UAV traffic: strategic deconfliction with 4D reservations (Product 5 §5.3).

Every leg that departs reserves a **tube** along its trajectory in space
and time. A tube is the leg's path resampled every ``horizontal_m / 2``
metres, each sample carrying the time the aircraft is there. Two tubes
conflict when some pair of samples is closer than the horizontal **and**
the vertical minimum (the larger of the two tubes' widths) while their
times differ by less than ``time_buffer_s`` — so two aircraft on the same
corridor keep at least the time buffer in trail, and crossing paths may
not cross within it.

The terminal areas (within ``terminal_radius_m`` of a leg's two ends) are
excluded from the tube check: take-off and landing are governed by the
pad model of the simulator (``n_pads`` per site, occupancy time), which
already serialises them. A temporary no-fly zone is a cylinder in time
``[t_start, t_end]``; a leg that would cross it while active is held.

A request is resolved in the order the spec fixes:

1. **departure delay** — the smallest delay in ``[0, max_delay_s]`` with
   no conflict. Every pair of nearby samples forbids an interval of
   delays (``t_j - t_i ± buffer``), so the free delays come from one
   interval union, not a search;
2. **altitude change** — each offset in ``altitude_layers_m`` that keeps
   the cruise inside the corridor band (``agl_band_m``), at zero delay;
3. **re-route request** — counted (re-routing is not done in v1); the
   leg takes the smallest conflict-free delay beyond the limit.

The module is numpy-only and knows nothing of HTTP or the simulator: the
simulator calls :meth:`TrafficManager.request` before each departure.
All numbers are named parameters swept in the validation (defaults from
``data/emulation_priors.json``, which are synthetic: no small-UAS
separation minima were found in the research pass).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

M_PER_DEG_LAT = 110574.0
M_PER_DEG_LON_EQ = 111320.0


@dataclass
class Clearance:
    delay_s: float = 0.0
    alt_offset_m: float = 0.0
    conflicts: int = 0               # reservations the zero-delay plan hit
    reroute_requested: bool = False
    zone_hold: bool = False


@dataclass
class Reservation:
    owner: str
    kind: str                        # fleet | background
    t0: float
    t1: float
    ts: np.ndarray                   # (N,) absolute times
    xyz: np.ndarray                  # (N, 3) local metres (z = AMSL)
    h_m: float
    v_m: float
    leg_ref: str = ""
    alt_offset_m: float = 0.0
    tentative: bool = False          # granted with a delay, not yet flown

    def summary(self) -> dict:
        return {"owner": self.owner, "kind": self.kind, "t0": round(self.t0, 1),
                "t1": round(self.t1, 1), "leg_ref": self.leg_ref,
                "alt_offset_m": self.alt_offset_m, "h_m": self.h_m,
                "v_m": self.v_m, "tentative": self.tentative}


@dataclass
class TempZone:
    lat: float
    lon: float
    radius_m: float
    t0: float
    t1: float
    label: str = ""


@dataclass
class TrafficParams:
    horizontal_m: float = 100.0
    vertical_m: float = 20.0
    time_buffer_s: float = 60.0
    max_delay_s: float = 600.0
    altitude_layers_m: Tuple[float, ...] = (20.0, -20.0, 40.0)
    agl_band_m: Tuple[float, float] = (60.0, 150.0)
    terminal_radius_m: float = 150.0
    reroute_search_s: float = 3 * 3600.0
    #: "delay_first" (spec §5.3 order: delay, then altitude, then
    #: re-route) or "altitude_first" (try the altitude layers at zero
    #: delay before delaying) — swept in the validation.
    strategy: str = "delay_first"


def _merge(iv: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def smallest_free(forbidden: List[Tuple[float, float]], lo: float = 0.0,
                  hi: float = math.inf) -> Optional[float]:
    """The smallest ``s`` in ``[lo, hi]`` outside every open interval of
    ``forbidden``; None if there is none."""
    s = lo
    for a, b in _merge(forbidden):
        if b <= s:
            continue
        if a < s:            # s lies inside (a, b): jump to its end
            s = b
        else:                # first interval starts at or after s: s is free
            break
    return s if s <= hi else None


class TrafficManager:
    """4D reservations, deconfliction and the congestion metrics."""

    def __init__(self, params: TrafficParams = None,
                 origin: Tuple[float, float] = (-0.2, -78.5)):
        self.p = params or TrafficParams()
        self.lat0, self.lon0 = origin
        self._kx = M_PER_DEG_LON_EQ * math.cos(math.radians(self.lat0))
        self.reservations: List[Reservation] = []
        self.zones: List[TempZone] = []
        self.metrics: Dict[str, float] = {
            "requests": 0, "conflicts_detected": 0, "conflicting_reservations": 0,
            "holds": 0, "delay_s_total": 0.0, "delay_s_max": 0.0,
            "altitude_changes": 0, "reroute_requests": 0, "zone_holds": 0,
            "background_reservations": 0}

    # ── geometry ───────────────────────────────────────────────────────
    def local(self, lat, lon) -> Tuple[np.ndarray, np.ndarray]:
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        return ((lon - self.lon0) * self._kx, (lat - self.lat0) * M_PER_DEG_LAT)

    def samples(self, waypoints: Sequence[Sequence], t0: float, duration_s: float,
                alt_offset_m: float = 0.0, step_m: float = None,
                trim_terminals: bool = True):
        """Resample a waypoint list ``[lat, lon, alt_amsl, agl, t_off, seg]``
        every ``step_m`` metres (3-D), scaling the time offsets so the leg
        lasts ``duration_s`` from ``t0``. The cruise altitude is shifted by
        ``alt_offset_m`` (not the first and last points: terminals stay on
        their pads). Returns ``(ts, xyz)``."""
        step = step_m or max(self.p.horizontal_m / 2.0, 5.0)
        w = np.array([[float(r[0]), float(r[1]), float(r[2]), float(r[4])]
                      for r in waypoints])
        x, y = self.local(w[:, 0], w[:, 1])
        z = w[:, 2].copy()
        if alt_offset_m and len(z) > 2:
            z[1:-1] += alt_offset_m
        to = w[:, 3]
        total = max(to[-1] - to[0], 1e-9)
        tt = t0 + (to - to[0]) * (duration_s / total)
        P = np.column_stack([x, y, z])
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(int(math.ceil(s[-1] / step)) + 1, 2)
        si = np.linspace(0.0, s[-1], n)
        xyz = np.column_stack([np.interp(si, s, P[:, k]) for k in range(3)])
        ts = np.interp(si, s, tt) if s[-1] > 0 else np.linspace(tt[0], tt[-1], n)
        if trim_terminals:
            r = self.p.terminal_radius_m
            d0 = np.hypot(xyz[:, 0] - x[0], xyz[:, 1] - y[0])
            d1 = np.hypot(xyz[:, 0] - x[-1], xyz[:, 1] - y[-1])
            keep = (d0 > r) & (d1 > r)
            ts, xyz = ts[keep], xyz[keep]
        return ts, xyz

    def _cruise_agl_ok(self, waypoints, offset: float) -> bool:
        lo, hi = self.p.agl_band_m
        agl = [float(r[3]) + offset for r in waypoints[1:-1]
               if r[3] is not None and np.isfinite(float(r[3]))
               and str(r[5]).startswith("FW")]
        return bool(agl) and min(agl) >= lo - 1e-6 and max(agl) <= hi + 1e-6

    # ── conflicts ──────────────────────────────────────────────────────
    def _forbidden(self, ts, xyz, h, v, horizon: Tuple[float, float],
                   exclude_owner: str = None):
        """Delay intervals that would conflict, and how many reservations
        conflict at zero delay."""
        buf = self.p.time_buffer_s
        iv: List[Tuple[float, float]] = []
        n0 = 0
        if len(ts) == 0:
            return iv, 0
        t_lo, t_hi = horizon
        for r in self.reservations:
            if r.owner == exclude_owner or len(r.ts) == 0:
                continue
            if r.t1 + buf < t_lo or r.t0 - buf > t_hi:
                continue
            H, V = max(h, r.h_m), max(v, r.v_m)
            dx = xyz[:, None, 0] - r.xyz[None, :, 0]
            dy = xyz[:, None, 1] - r.xyz[None, :, 1]
            dz = np.abs(xyz[:, None, 2] - r.xyz[None, :, 2])
            close = (dx * dx + dy * dy < H * H) & (dz < V)
            if not close.any():
                continue
            i, j = np.nonzero(close)
            d = r.ts[j] - ts[i]
            a, b = d - buf, d + buf
            iv.extend(zip(a.tolist(), b.tolist()))
            if np.any((a < 0) & (b > 0)):
                n0 += 1
        return iv, n0

    def _zone_forbidden(self, ts, xyz) -> List[Tuple[float, float]]:
        iv = []
        for z in self.zones:
            zx, zy = self.local(z.lat, z.lon)
            inside = np.hypot(xyz[:, 0] - zx, xyz[:, 1] - zy) < z.radius_m
            if inside.any():
                ti = ts[inside]
                iv.append((float(z.t0 - ti.max()), float(z.t1 - ti.min())))
        return iv

    # ── API used by the simulator ──────────────────────────────────────
    def request(self, owner: str, entry, geometry, t: float, duration_s: float,
                cleared: bool = False) -> Clearance:
        """Clearance for ``owner`` to fly ``geometry`` from ``t`` for
        ``duration_s``. ``cleared``: the departure was already granted
        with a delay (its tentative reservation is confirmed)."""
        self.prune(t)
        if cleared:
            for r in self.reservations:
                if r.owner == owner and r.tentative and abs(r.t0 - t) < 1.0:
                    r.tentative = False
                    return Clearance(0.0, r.alt_offset_m, 0)
        self.metrics["requests"] += 1
        if geometry is None or len(geometry.waypoints) < 2:
            return Clearance()
        wp = geometry.waypoints
        h, v = self.p.horizontal_m, self.p.vertical_m
        leg_ref = getattr(entry, "leg_ref", "") or geometry.leg_ref

        def plan(offset):
            ts, xyz = self.samples(wp, t, duration_s, offset)
            hz = (t, t + duration_s + self.p.reroute_search_s)
            iv, n0 = self._forbidden(ts, xyz, h, v, hz, exclude_owner=owner)
            ziv = self._zone_forbidden(ts, xyz)
            return ts, xyz, iv, ziv, n0

        ts, xyz, iv, ziv, n0 = plan(0.0)
        if n0:
            self.metrics["conflicts_detected"] += 1
            self.metrics["conflicting_reservations"] += n0
        zone_now = any(a < 0 < b for a, b in ziv)
        delay = (smallest_free(iv + ziv, 0.0, 0.0)
                 if self.p.strategy == "altitude_first"
                 else smallest_free(iv + ziv, 0.0, self.p.max_delay_s))
        offset, reroute = 0.0, False
        if delay is None:
            for off in self.p.altitude_layers_m:
                if not off or not self._cruise_agl_ok(wp, off):
                    continue
                ts2, xyz2, iv2, ziv2, _ = plan(off)
                d2 = smallest_free(iv2 + ziv2, 0.0, 0.0)
                if d2 is not None:
                    ts, xyz, delay, offset = ts2, xyz2, 0.0, off
                    self.metrics["altitude_changes"] += 1
                    break
        if delay is None and self.p.strategy == "altitude_first":
            delay = smallest_free(iv + ziv, 0.0, self.p.max_delay_s)
        if delay is None:
            reroute = True
            self.metrics["reroute_requests"] += 1
            delay = smallest_free(iv + ziv, 0.0, self.p.reroute_search_s)
            if delay is None:                       # pragma: no cover
                delay = self.p.reroute_search_s
        if zone_now and delay > 0:
            self.metrics["zone_holds"] += 1
        self._reserve(owner, "fleet", ts + delay, xyz, h, v, leg_ref, offset,
                      tentative=delay > 1e-6,
                      t0=t + delay, t1=t + delay + duration_s)
        if delay > 1e-6:
            self.metrics["holds"] += 1
            self.metrics["delay_s_total"] += delay
            self.metrics["delay_s_max"] = max(self.metrics["delay_s_max"], delay)
        return Clearance(delay, offset, n0, reroute, zone_now and delay > 0)

    def confirm(self, owner: str) -> None:
        """The owner has departed on its tentative reservation."""
        for r in self.reservations:
            if r.owner == owner and r.tentative:
                r.tentative = False

    def _reserve(self, owner, kind, ts, xyz, h, v, leg_ref="", offset=0.0,
                 tentative=False, t0=None, t1=None) -> Reservation:
        r = Reservation(owner, kind,
                        float(t0 if t0 is not None else (ts[0] if len(ts) else 0)),
                        float(t1 if t1 is not None else (ts[-1] if len(ts) else 0)),
                        np.asarray(ts, float), np.asarray(xyz, float), h, v,
                        leg_ref, offset, tentative)
        # A new reservation replaces an owner's unflown tentative one.
        self.reservations = [x for x in self.reservations
                             if not (x.owner == owner and x.tentative)]
        self.reservations.append(r)
        return r

    def reserve_background(self, owner: str, waypoints, t0: float,
                           duration_s: float, h_m: float, v_m: float) -> Reservation:
        """A flight outside the fleet (helicopter, other drone): reserved
        as given, before any fleet leg; never moved."""
        ts, xyz = self.samples(waypoints, t0, duration_s, trim_terminals=False,
                               step_m=max(min(h_m, self.p.horizontal_m) / 2, 5.0))
        self.metrics["background_reservations"] += 1
        return self._reserve(owner, "background", ts, xyz, h_m, v_m,
                             t0=t0, t1=t0 + duration_s)

    def add_zone(self, zone: TempZone) -> None:
        self.zones.append(zone)

    def prune(self, t: float) -> None:
        cut = t - self.p.time_buffer_s
        self.reservations = [r for r in self.reservations if r.t1 >= cut]

    def active(self, t: float) -> List[dict]:
        return [r.summary() for r in self.reservations if r.t0 <= t <= r.t1]

    def snapshot(self) -> dict:
        m = dict(self.metrics)
        m["delay_s_mean_per_hold"] = (m["delay_s_total"] / m["holds"]
                                      if m["holds"] else 0.0)
        m["params"] = {"strategy": self.p.strategy,
                       "horizontal_m": self.p.horizontal_m,
                       "vertical_m": self.p.vertical_m,
                       "time_buffer_s": self.p.time_buffer_s,
                       "max_delay_s": self.p.max_delay_s}
        return m


def min_separation(a: Reservation, b: Reservation, buffer_s: float) -> dict:
    """Smallest horizontal distance between two tubes over sample pairs
    within ``buffer_s`` in time and the vertical minimum — the check the
    tests use to show deconfliction worked."""
    if len(a.ts) == 0 or len(b.ts) == 0:
        return {"h_m": math.inf, "violations": 0}
    dt = np.abs(a.ts[:, None] - b.ts[None, :]) < buffer_s
    dz = np.abs(a.xyz[:, None, 2] - b.xyz[None, :, 2]) < max(a.v_m, b.v_m)
    dh = np.hypot(a.xyz[:, None, 0] - b.xyz[None, :, 0],
                  a.xyz[:, None, 1] - b.xyz[None, :, 1])
    m = dt & dz
    h = float(dh[m].min()) if m.any() else math.inf
    return {"h_m": h, "violations": int((m & (dh < max(a.h_m, b.h_m))).sum())}
