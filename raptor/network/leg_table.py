"""
The leg table: every flight the network can make, planned by RAPTOR.
[contract — Product 5 serves its entries as 4-D trajectories]

Every network model downstream (location-allocation, dispatch, the
simulator) works from this table and never calls the planner itself. An
entry is one directed flight ``from_id -> to_id`` for one payload class,
vehicle, wind case and AGL ceiling: its energy, time, distance,
feasibility, compliance and the waypoint list with per-waypoint time
offsets.

How it is built (cost control, ROUND5 §5)
-----------------------------------------
1. **Screening** — a straight terrain-following corridor at the design
   payload, evaluated once, with no optimisation. Pairs whose one-way
   straight-line energy already exceeds the usable pack, or whose
   distance exceeds the mission range, or that leave the DEM, are
   screened out with the reason recorded.
2. **Refinement** — :meth:`PathOptimizer.plan_route` (A* seed, waiver
   fallback) on the survivors, in parallel, with fixed seeds.

**Geometry once, energy per class.** The route is optimised once per
direction at the *design* (heaviest) payload — the binding case for
energy and climb — and every lighter payload class and every wind case
is re-evaluated on that geometry, which takes milliseconds rather than
minutes. Lighter payloads would admit marginally different optima; the
table is conservative by construction.

**Wind** enters after planning, as RAPTOR's wind model does
(:func:`raptor.wind.wind_penalty_report`): the time penalty is exact for
the steady wind field; the energy is estimated as the calm energy plus
the mean fixed-wing power times that penalty (an assumption, stated in
every entry's ``notes``).

Results are cached on disk keyed by a hash of every input (DEM bytes,
vehicle JSON, airspace JSON, constraints, optimiser settings, code
version), so a rerun only recomputes what changed.
"""

from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

LEG_TABLE_SCHEMA = "1.0"
#: Bump when the way an entry is computed changes: invalidates the cache.
LEG_ALGORITHM_VERSION = "2"   # 2: safe-candidate fallback

DEFAULT_PAYLOAD_CLASSES = (0.0, 1.0, 2.0, 2.5)
DEFAULT_WIND_CASES = ("calm", "annual_mean", "windiest_month")
REPO = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = REPO / "cache" / "leg_table"


def wind_field(name: str):
    from ..wind import CALM, QUITO_ANNUAL_MEAN, QUITO_WINDIEST_MONTH
    return {"calm": CALM, "annual_mean": QUITO_ANNUAL_MEAN,
            "windiest_month": QUITO_WINDIEST_MONTH}[name]


# ═══════════════════════════════════════════════════════════════════════
# KEYS AND ENTRIES  [contract]
# ═══════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class LegKey:
    """Identifies one directed flight. ``direction`` is implied by the
    order of the two ids: base->facility and facility->base are two keys."""
    from_id: str
    to_id: str
    payload_kg: float
    vehicle_id: str = "va23"
    wind_case: str = "calm"
    ceiling_m: float = 150.0

    def s(self) -> str:
        return (f"{self.from_id}|{self.to_id}|{self.payload_kg:g}|"
                f"{self.vehicle_id}|{self.wind_case}|{self.ceiling_m:g}")

    @classmethod
    def parse(cls, s: str) -> "LegKey":
        a, b, p, v, w, c = s.split("|")
        return cls(a, b, float(p), v, w, float(c))

    @property
    def leg_ref(self) -> str:
        """The geometry this key's trajectory comes from (payload- and
        wind-independent)."""
        return f"{self.from_id}>{self.to_id}@{self.vehicle_id}/{self.ceiling_m:g}"


@dataclass
class LegEntry:
    """One flight's numbers. Times in s, energy in Wh at the cells."""
    feasible: bool
    energy_wh: float
    time_s: float
    distance_km: float
    soc_used: float                 # fraction of the usable pack
    min_soc: float                  # SOC at landing from a full pack
    compliance_level: str
    safe: bool
    blocked: bool                   # prohibited airspace not authorised
    waiver_m: float                 # excess over the regulatory 122 m
    max_agl_m: float
    agl_enforced: bool
    source: str                     # optimized | corridor | estimated | screened_out
    leg_ref: str = ""
    reason: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        # Plain Python types only (numpy scalars do not serialise).
        return {k: (v.item() if isinstance(v, np.generic) else v)
                for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "LegEntry":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class LegGeometry:
    """The optimised route of one direction, shared by all its entries.

    ``waypoints`` rows: ``[lat, lon, alt_amsl, agl, t_offset_s, segment]``
    — the segment boundaries (the operator's flight plan), with time
    offsets in still air at the design payload.
    """
    leg_ref: str
    from_id: str
    to_id: str
    vehicle_id: str
    ceiling_m: float
    waypoints: list
    distance_km: float
    time_s: float
    design_payload_kg: float
    source: str
    wall_time_s: float = 0.0
    settings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LegGeometry":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


class LegTable:
    """Lookup of flights by :class:`LegKey`.  [contract]

    ``get``/``add`` are the whole interface Product 5 relies on; the
    helpers below are conveniences for the network models.
    """

    def __init__(self, meta: dict = None):
        self.entries: Dict[str, LegEntry] = {}
        self.geometries: Dict[str, LegGeometry] = {}
        self.meta: dict = dict(meta or {})

    # ── contract ───────────────────────────────────────────────────────
    def get(self, key: LegKey) -> Optional[LegEntry]:
        return self.entries.get(key.s())

    def add(self, key: LegKey, entry: LegEntry,
            geometry: LegGeometry = None) -> None:
        entry.leg_ref = entry.leg_ref or key.leg_ref
        self.entries[key.s()] = entry
        if geometry is not None:
            self.geometries[geometry.leg_ref] = geometry

    def geometry(self, leg_ref: str) -> Optional[LegGeometry]:
        return self.geometries.get(leg_ref)

    # ── conveniences ───────────────────────────────────────────────────
    @property
    def payload_classes(self) -> Tuple[float, ...]:
        return tuple(self.meta.get("payload_classes", DEFAULT_PAYLOAD_CLASSES))

    @property
    def vehicle_id(self) -> str:
        return self.meta.get("vehicle_id", "va23")

    @property
    def ceiling_m(self) -> float:
        return float(self.meta.get("ceiling_m", 150.0))

    def payload_class(self, payload_kg: float) -> float:
        """The smallest class that carries ``payload_kg`` (rounding up is
        the conservative direction). Raises if it exceeds them all."""
        for c in sorted(self.payload_classes):
            if payload_kg <= c + 1e-9:
                return c
        raise ValueError(f"payload {payload_kg} kg exceeds the largest "
                         f"class {max(self.payload_classes)} kg")

    def leg(self, from_id: str, to_id: str, payload_kg: float = 0.0,
            wind_case: str = "calm") -> Optional[LegEntry]:
        if from_id == to_id:
            return None
        return self.get(LegKey(from_id, to_id, self.payload_class(payload_kg),
                               self.vehicle_id, wind_case, self.ceiling_m))

    def usable(self, from_id: str, to_id: str, payload_kg: float = 0.0,
               wind_case: str = "calm") -> bool:
        e = self.leg(from_id, to_id, payload_kg, wind_case)
        return bool(e is not None and e.feasible)

    @property
    def usable_wh(self) -> float:
        """Usable pack energy [Wh]: from the metadata, else implied by
        the entries (energy / state of charge used), which every built
        table carries."""
        v = self.meta.get("usable_wh")
        if v:
            return float(v)
        r = [e.energy_wh / e.soc_used for e in self.entries.values()
             if e.feasible and e.soc_used and e.soc_used > 0]
        if not r:
            return 0.0
        self.meta["usable_wh"] = float(np.median(r))
        return self.meta["usable_wh"]

    def node_ids(self) -> List[str]:
        ids = set()
        for k in self.entries:
            a, b = k.split("|")[:2]
            ids.update((a, b))
        return sorted(ids)

    def __len__(self) -> int:
        return len(self.entries)

    # ── persistence ────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {"schema_version": LEG_TABLE_SCHEMA, "meta": self.meta,
                "entries": {k: e.to_dict() for k, e in self.entries.items()},
                "geometries": {k: g.to_dict()
                               for k, g in self.geometries.items()}}

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), separators=(",", ":")),
                              encoding="utf-8")

    @classmethod
    def load(cls, path) -> "LegTable":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        t = cls(d.get("meta"))
        t.entries = {k: LegEntry.from_dict(v) for k, v in d["entries"].items()}
        t.geometries = {k: LegGeometry.from_dict(v)
                        for k, v in d.get("geometries", {}).items()}
        return t


# ═══════════════════════════════════════════════════════════════════════
# BUILD
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class LegTableConfig:
    """Everything that decides the numbers in the table (and its hash)."""
    vehicle_id: str = "va23"
    ceiling_m: float = 150.0
    enforce_agl_ceiling: bool = False
    design_payload_kg: Optional[float] = None    # None -> vehicle capacity
    payload_classes: Tuple[float, ...] = DEFAULT_PAYLOAD_CLASSES
    wind_cases: Tuple[str, ...] = DEFAULT_WIND_CASES
    n_intermediate: int = 1
    maxiter: int = 30
    popsize: int = 10
    seed: int = 42
    reserve_soc: float = 0.15
    max_flight_time_s: float = 3600.0
    cruise_altitude_m: float = 2800.0
    #: Prohibited zones containing a terminal are authorised for that
    #: terminal (decision 2026-12-09: facilities inside prohibited zones
    #: are authorised terminals, as in the paper).
    authorise_terminal_zones: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["payload_classes"] = list(self.payload_classes)
        d["wind_cases"] = list(self.wind_cases)
        return d


def _file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_fingerprint(cfg: LegTableConfig) -> dict:
    """Hashes of every file the numbers depend on."""
    from ..dem import find_dem
    from .. import __version__
    veh = REPO / "data" / "vehicles" / f"{cfg.vehicle_id}.json"
    zones = REPO / "data" / "ecuador_uas_zones.json"
    return {"dem": _file_sha(find_dem()),
            "vehicle": _file_sha(veh) if veh.exists() else cfg.vehicle_id,
            "airspace": _file_sha(zones) if zones.exists() else "",
            "raptor": __version__, "algorithm": LEG_ALGORITHM_VERSION}


def _pair_hash(fp: dict, cfg: LegTableConfig, a: dict, b: dict) -> str:
    blob = json.dumps({"fp": fp, "cfg": cfg.to_dict(),
                       "a": [a["id"], round(a["lat"], 7), round(a["lon"], 7)],
                       "b": [b["id"], round(b["lat"], 7), round(b["lon"], 7)]},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


# ── worker state (one per process) ──────────────────────────────────────
_W: dict = {}


def _worker_init(cfg_dict: dict) -> None:
    import warnings
    warnings.filterwarnings("ignore")
    from ..airspace import build_airspace
    from ..config import MissionConstraints, UAVConfig
    from ..dem import DEMInterface, find_dem
    from ..vehicles import get_vehicle
    cfg = LegTableConfig(**{**cfg_dict,
                            "payload_classes": tuple(cfg_dict["payload_classes"]),
                            "wind_cases": tuple(cfg_dict["wind_cases"])})
    dem = DEMInterface(find_dem())
    ac = get_vehicle(cfg.vehicle_id).build_aero(verbose=False)
    design = (cfg.design_payload_kg if cfg.design_payload_kg is not None
              else float(getattr(ac, "payload_capacity_kg", 2.5)))
    con = MissionConstraints()
    con = (con.enforced() if cfg.enforce_agl_ceiling
           else con.relaxed(cfg.ceiling_m))
    con = dataclasses.replace(con, max_flight_time=cfg.max_flight_time_s)
    ac_d = ac.with_payload(design)
    _W.update(cfg=cfg, dem=dem, ac=ac, design=design, con=con,
              uav=UAVConfig.for_vehicle(ac_d, cfg.cruise_altitude_m),
              air=build_airspace(dem))


def _terminal_context(air, a: dict, b: dict):
    from ..regulations import MEDICAL_DELIVERY_CONTEXT
    from ..regulations import PermissionClass
    ids = []
    for z in air.active_zones():
        if z.permission == PermissionClass.PROHIBITED and (
                z.horizontal_contains(a["lat"], a["lon"])
                or z.horizontal_contains(b["lat"], b["lon"])):
            ids.append(z.zone_id)
    ctx = dataclasses.replace(
        MEDICAL_DELIVERY_CONTEXT,
        authorized_zone_ids=list(MEDICAL_DELIVERY_CONTEXT.authorized_zone_ids) + ids)
    return ctx, ids


def _waypoint_rows(path, dem) -> list:
    wp = path.operator_waypoints
    segs = [s.segment_type.value for s in path.segments] + ["END"]
    rows = []
    for i, r in enumerate(wp):
        lat, lon, alt, t = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        ter = dem.elevation(lat, lon)
        agl = alt - float(ter) if np.isfinite(ter) else float("nan")
        rows.append([round(lat, 7), round(lon, 7), round(alt, 2),
                     round(agl, 2), round(t, 2), segs[i]])
    return rows


def _fw_mean_power_w(er) -> float:
    def kind(s):
        t = s.segment_type
        return str(getattr(t, "value", t))
    fw = [s for s in er.segments if kind(s).startswith("FW")]
    t = sum(s.duration for s in fw)
    return (sum(s.energy_j for s in fw) / t) if t > 0 else 0.0


def _plan_pair(task: Tuple[dict, dict, str, str]) -> dict:
    """Screen and, if it survives, optimise one direction. Returns a dict
    ready to cache: geometry + entries per (payload, wind)."""
    a, b, cache_file, phash = task
    if cache_file and Path(cache_file).exists():
        return json.loads(Path(cache_file).read_text())
    from ..builder import FacilityNode
    from ..energy import analyze_path_energy
    from ..optimizer import OptMode, PathOptimizer
    from ..routed_path import RoutedPath
    from ..terrain import TerrainAnalyzer
    from ..compliance import assess_compliance
    from ..wind import wind_penalty_report
    cfg, dem, ac, con, uav, air = (_W[k] for k in
                                   ("cfg", "dem", "ac", "con", "uav", "air"))
    design = _W["design"]
    t0 = time.time()
    o = FacilityNode(a["id"], a["lat"], a["lon"], a["ground_elev"])
    d = FacilityNode(b["id"], b["lat"], b["lon"], b["ground_elev"])
    leg_ref = (f"{a['id']}>{b['id']}@{cfg.vehicle_id}/{cfg.ceiling_m:g}")
    usable_wh = float(ac.battery_usable_wh)
    ctx, auth = _terminal_context(air, a, b)
    notes = []
    if auth:
        notes.append(f"terminal inside prohibited zone(s) {auth}: "
                     f"authorised for this leg")

    out = {"hash": phash, "leg_ref": leg_ref, "from_id": a["id"],
           "to_id": b["id"], "entries": {}, "geometry": None}

    # ── 1. screening ──────────────────────────────────────────────────
    from ..dem import DEMInterface
    dist_km = DEMInterface.haversine(a["lat"], a["lon"], b["lat"], b["lon"]) / 1000
    reason = ""
    straight = None
    try:
        straight = RoutedPath(o, d, dem, uav, con, n_intermediate=0).flight_path
        er0 = analyze_path_energy(straight, ac.with_payload(design),
                                  SOC_initial=1.0, SOC_min=cfg.reserve_soc)
        if er0.energy_from_cells_wh / usable_wh > 1.0 - cfg.reserve_soc:
            reason = (f"out of range: straight corridor needs "
                      f"{er0.energy_from_cells_wh:.0f} Wh of "
                      f"{usable_wh:.0f} usable")
    except Exception as e:                       # pragma: no cover
        reason = f"straight corridor could not be built: {e}"
    if dist_km * 1000 > con.max_range:
        reason = f"beyond mission range ({dist_km:.1f} km)"
    if reason:
        out["screened"] = reason
        for p in cfg.payload_classes:
            for w in cfg.wind_cases:
                out["entries"][f"{p:g}|{w}"] = LegEntry(
                    False, float("nan"), float("nan"), dist_km, float("nan"),
                    float("nan"), "", False, False, 0.0, float("nan"),
                    con.agl_enforced, "screened_out", leg_ref, reason).to_dict()
        _write_cache(cache_file, out)
        return out

    # ── 2. refinement ─────────────────────────────────────────────────
    source = "optimized"
    try:
        rp = RoutedPath(o, d, dem, uav, con, n_intermediate=cfg.n_intermediate)
        opt = PathOptimizer(dem, uav, con, ac.with_payload(design), context=ctx)
        res = opt.plan_route(rp, mode=OptMode.ENERGY, payload_kg=design,
                             max_flight_time=cfg.max_flight_time_s,
                             min_soc=cfg.reserve_soc, airspace=air,
                             maxiter=cfg.maxiter, popsize=cfg.popsize,
                             seed=cfg.seed, verbose=False)
        path = res.optimized_path
    except Exception as e:
        source = "estimated"
        notes.append(f"optimisation failed ({type(e).__name__}: {e}); "
                     f"straight corridor used")
        path = straight

    # ── 3. safety fallback ────────────────────────────────────────────
    # The optimiser scores clearance as a penalty, so on a steep corridor
    # it can return a path that still touches the terrain while the plain
    # terrain-following corridor clears it. Keep the first candidate that
    # is safe (optimised, then straight); if none is, keep the optimised
    # path and let the entry record it as unsafe.
    ta = TerrainAnalyzer(dem, con)
    tr = ta.analyze(path)
    if tr.n_violations and straight is not None and path is not straight:
        tr0 = ta.analyze(straight)
        if tr0.n_violations == 0:
            notes.append(f"optimised path touched the terrain "
                         f"({tr.n_violations} waypoints); straight "
                         f"terrain-following corridor used")
            path, tr, source = straight, tr0, "corridor"
    from ..airspace import effective_airspace
    ar = effective_airspace(air, con).check_path(path)
    from ..regulations import RDAC_101
    comp = assess_compliance(path, tr, ar, regulation=RDAC_101,
                             context=ctx, constraints=con, airspace=air)
    waiver = comp.height_waiver.max_excess_m if comp.height_waiver else 0.0
    blocked = bool(comp.blocking_zones)
    agl = np.asarray(tr.agl_profile, float)
    max_agl = float(np.nanmax(agl)) if agl.size else float("nan")

    rows = _waypoint_rows(path, dem)
    er_d = analyze_path_energy(path, ac.with_payload(design),
                               SOC_initial=1.0, SOC_min=cfg.reserve_soc)
    geom = LegGeometry(leg_ref, a["id"], b["id"], cfg.vehicle_id,
                       cfg.ceiling_m, rows,
                       float(path.metrics.total_ground_distance) / 1000.0,
                       float(er_d.total_time), design, source,
                       round(time.time() - t0, 1),
                       {"n_intermediate": cfg.n_intermediate,
                        "maxiter": cfg.maxiter, "popsize": cfg.popsize,
                        "seed": cfg.seed})
    out["geometry"] = geom.to_dict()

    for p in cfg.payload_classes:
        er = analyze_path_energy(path, ac.with_payload(p), SOC_initial=1.0,
                                 SOC_min=cfg.reserve_soc)
        p_fw = _fw_mean_power_w(er)
        for w in cfg.wind_cases:
            n = list(notes)
            wr = wind_penalty_report(path, wind_field(w), uav, dem)
            dt = float(wr.get("time_penalty_s", 0.0))
            e_wh = float(er.energy_from_cells_wh) + p_fw * dt / 3600.0
            if dt:
                n.append("wind energy = calm energy + mean fixed-wing power "
                         "x wind time penalty (estimate)")
            trackable = wr.get("untrackable_segments", 0) == 0
            used = e_wh / usable_wh
            t_s = float(er.total_time) + dt
            feasible = bool(comp.safe and not blocked and trackable
                            and used <= 1.0 - cfg.reserve_soc
                            and t_s <= cfg.max_flight_time_s)
            why = []
            if not comp.safe:
                why.append("below the clearance floor")
            if blocked:
                why.append(f"prohibited airspace {comp.blocking_zones}")
            if not trackable:
                why.append("untrackable in this wind")
            if used > 1.0 - cfg.reserve_soc:
                why.append("battery reserve not met")
            if t_s > cfg.max_flight_time_s:
                why.append("too long")
            out["entries"][f"{p:g}|{w}"] = LegEntry(
                feasible, round(e_wh, 2), round(t_s, 1),
                round(geom.distance_km, 3), round(used, 4),
                round(1.0 - used, 4), comp.level.value, bool(comp.safe),
                blocked, round(float(waiver), 1), round(max_agl, 1),
                con.agl_enforced, source, leg_ref, "; ".join(why), n,
            ).to_dict()
    _write_cache(cache_file, out)
    return out


def _write_cache(cache_file, out) -> None:
    if not cache_file:
        return
    Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(cache_file) + ".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":")))
    os.replace(tmp, cache_file)


def absorb_result(table: "LegTable", res: dict, vehicle_id: str,
                  ceiling_m: float) -> Optional[str]:
    """Put one :func:`_plan_pair` result into ``table`` (replacing any
    entry with the same keys, e.g. an estimate). Returns the geometry's
    source, or None for a screened-out pair."""
    src = None
    if res.get("geometry"):
        g = LegGeometry.from_dict(res["geometry"])
        table.geometries[g.leg_ref] = g
        src = g.source
    for pk, e in res["entries"].items():
        p, w = pk.split("|")
        key = LegKey(res["from_id"], res["to_id"], float(p),
                     vehicle_id, w, ceiling_m)
        table.add(key, LegEntry.from_dict(e))
    return src


def facility_records(facilities) -> List[dict]:
    """The planning view of facilities: in-DEM only, with elevations."""
    return [{"id": f.id, "lat": f.lat, "lon": f.lon,
             "ground_elev": f.ground_elev}
            for f in facilities if f.in_dem and f.ground_elev is not None]


def build_leg_table(facilities, cfg: LegTableConfig = None,
                    pairs: Iterable[Tuple[str, str]] = None,
                    workers: int = None, cache_dir=DEFAULT_CACHE,
                    progress: bool = True) -> Tuple[LegTable, dict]:
    """
    Build (or refresh from cache) the leg table.

    Parameters
    ----------
    facilities : list of HealthFacility (or dicts with id/lat/lon/ground_elev)
    pairs : iterable of (from_id, to_id), optional
        Default: every ordered pair of in-DEM facilities.
    workers : int, optional
        Processes (default: CPU count - 2).

    Returns
    -------
    (LegTable, report) — the report counts cache hits, screened pairs by
    reason, optimised pairs and failures.
    """
    cfg = cfg or LegTableConfig()
    facilities = list(facilities)
    recs = (facilities if facilities and isinstance(facilities[0], dict)
            else facility_records(facilities))
    by = {r["id"]: r for r in recs}
    if pairs is None:
        pairs = [(a, b) for a in by for b in by if a != b]
    pairs = [(a, b) for a, b in pairs if a in by and b in by]
    fp = input_fingerprint(cfg)
    cache_dir = Path(cache_dir)
    tasks, hits = [], 0
    for a, b in pairs:
        h = _pair_hash(fp, cfg, by[a], by[b])
        cf_ = cache_dir / f"{h}.json"
        hits += cf_.exists()
        tasks.append((by[a], by[b], str(cf_), h))

    meta = {"vehicle_id": cfg.vehicle_id, "ceiling_m": cfg.ceiling_m,
            "agl_enforced": cfg.enforce_agl_ceiling,
            "payload_classes": list(cfg.payload_classes),
            "wind_cases": list(cfg.wind_cases), "config": cfg.to_dict(),
            "fingerprint": fp, "n_pairs": len(tasks)}
    table = LegTable(meta)
    report = {"pairs": len(tasks), "cache_hits": hits, "screened": {},
              "optimized": 0, "estimated": 0, "wall_time_s": 0.0}
    t0 = time.time()
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    todo = [t for t in tasks if not Path(t[2]).exists()]
    done = [t for t in tasks if Path(t[2]).exists()]

    def absorb(res: dict):
        src = absorb_result(table, res, cfg.vehicle_id, cfg.ceiling_m)
        if src:
            report[src] = report.get(src, 0) + 1
        if res.get("screened"):
            r = res["screened"].split(":")[0]
            report["screened"][r] = report["screened"].get(r, 0) + 1

    for t in done:
        absorb(json.loads(Path(t[2]).read_text()))
    if todo:
        if progress:
            print(f"leg table: {len(done)} cached, {len(todo)} to plan on "
                  f"{workers} processes", flush=True)
        with cf.ProcessPoolExecutor(max_workers=workers,
                                    initializer=_worker_init,
                                    initargs=(cfg.to_dict(),)) as ex:
            futs = {ex.submit(_plan_pair, t): t for t in todo}
            for i, fu in enumerate(cf.as_completed(futs), 1):
                try:
                    absorb(fu.result())
                except Exception as e:     # a crashed pair is reported, not fatal
                    t = futs[fu]
                    report.setdefault("failed", []).append(
                        f"{t[0]['id']}>{t[1]['id']}: {type(e).__name__}: {e}")
                if progress and (i % 25 == 0 or i == len(todo)):
                    el = time.time() - t0
                    print(f"  {i}/{len(todo)}  {el/60:.1f} min elapsed, "
                          f"~{el / i * (len(todo) - i) / 60:.0f} min left",
                          flush=True)
    report["wall_time_s"] = round(time.time() - t0, 1)
    table.meta["build_report"] = report
    return table, report


#: Straight-line estimate constants (VA23-like; see estimated_leg_table).
ESTIMATE = dict(cruise_ms=25.0, wh_per_km=6.5, vtol_overhead_s=90.0,
                vtol_overhead_wh=25.0, payload_wh_per_km_per_kg=0.35,
                cruise_agl_m=120.0)


def add_estimated_pair(table: "LegTable", a: dict, b: dict,
                       usable_wh: float = None, reserve_soc: float = 0.15,
                       **over) -> str:
    """Add a straight-line estimate for ``a -> b`` to ``table`` for every
    payload class and wind case it carries (wind ignored), with a
    four-point geometry (climb, cruise at ``cruise_agl_m`` above the
    terminals, descend). ``source = "estimated"``. Returns the leg_ref.

    Product 5 uses this for destinations not in the table: the service
    answers at once with this estimate while the optimiser runs in the
    background, then replaces it (``LegTable.add`` with the same key).
    """
    from ..dem import DEMInterface
    k = {**ESTIMATE, **over}
    usable_wh = usable_wh or table.usable_wh or 836.0
    vid, ceil = table.vehicle_id, table.ceiling_m
    km = DEMInterface.haversine(a["lat"], a["lon"], b["lat"], b["lon"]) / 1000
    ref = f"{a['id']}>{b['id']}@{vid}/{ceil:g}"
    ts = km * 1000 / k["cruise_ms"] + k["vtol_overhead_s"]
    h = k["cruise_agl_m"]
    up = 0.5 * k["vtol_overhead_s"]
    table.geometries[ref] = LegGeometry(
        ref, a["id"], b["id"], vid, ceil,
        [[a["lat"], a["lon"], a["ground_elev"], 0.0, 0.0, "VTOL_ASCEND"],
         [a["lat"], a["lon"], a["ground_elev"] + h, h, up, "FW_CRUISE"],
         [b["lat"], b["lon"], b["ground_elev"] + h, h, ts - up, "VTOL_DESCEND"],
         [b["lat"], b["lon"], b["ground_elev"], 0.0, ts, "END"]],
        km, ts, max(table.payload_classes), "estimated")
    for p in table.payload_classes:
        e = (km * (k["wh_per_km"] + k["payload_wh_per_km_per_kg"] * p)
             + k["vtol_overhead_wh"])
        used = e / usable_wh
        for w in table.meta.get("wind_cases", ["calm"]):
            table.entries[LegKey(a["id"], b["id"], p, vid, w, ceil).s()] = LegEntry(
                bool(used <= 1 - reserve_soc), round(e, 2), round(ts, 1),
                round(km, 3), round(used, 4), round(1 - used, 4),
                "estimated", True, False, 0.0, float(h),
                bool(table.meta.get("agl_enforced", False)), "estimated", ref,
                "" if used <= 1 - reserve_soc else "battery reserve not met",
                ["straight-line estimate: no terrain, airspace or optimisation"])
    return ref


def estimated_leg_table(facilities, vehicle_id: str = "va23",
                        ceiling_m: float = 150.0, usable_wh: float = 836.0,
                        payload_classes=DEFAULT_PAYLOAD_CLASSES,
                        wind_cases=("calm",), reserve_soc: float = 0.15,
                        **over) -> LegTable:
    """
    A straight-line estimate for every ordered pair: no terrain, no
    airspace, no optimisation. ``source = "estimated"`` on every entry.

    For tests, quick looks, and the "estimated first, optimised later"
    path of the live service. Never for results: the real table comes
    from :func:`build_leg_table`. Defaults are VA23-like (~25 m/s cruise,
    ~7 Wh/km in the paper's runs, 0.88 x 950 Wh usable).
    """
    recs = facility_records(facilities) if not isinstance(
        list(facilities)[0], dict) else list(facilities)
    t = LegTable({"vehicle_id": vehicle_id, "ceiling_m": ceiling_m,
                  "agl_enforced": False, "payload_classes": list(payload_classes),
                  "wind_cases": list(wind_cases), "usable_wh": usable_wh,
                  "estimated": True})
    for a in recs:
        for b in recs:
            if a["id"] != b["id"]:
                add_estimated_pair(t, a, b, usable_wh, reserve_soc, **over)
    return t
