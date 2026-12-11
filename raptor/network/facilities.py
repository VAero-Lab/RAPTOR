"""
Health facilities as network nodes: schema v2 with per-field provenance.
[contract — Product 5 serves these by ``id``]

A facility in ``data/dmq_facilities_v2.json`` carries the attributes a
delivery network needs (typology, care level, opening hours, equipment,
landing area, whether it can host a base) and, for **every** one of
them, where the value came from:

``researched``
    Found in a public source; ``source_url`` and ``retrieved_on`` set.
``synthetic``
    Drawn by :mod:`raptor.network.synthetic` from the editable priors in
    ``data/facility_priors.json``; the seed is recorded.
``confirmed``
    Checked by the project team. Never overwritten by anything.
``default``
    A named default rule (e.g. an ambiguous ``Centro Salud`` read as
    tipo A); flagged so it can be revisited, and replaceable by research.

The base file holds researched, confirmed and default values and leaves
the rest ``null``. Synthetic values live in separate *realizations*,
each a complete copy of the attribute table under one seed, so the
unknown infrastructure can be swept rather than guessed once.
"""

from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCHEMA_VERSION = "2.0"

#: The attribute fields every facility carries, each with provenance.
ATTRIBUTE_FIELDS = (
    "typology", "care_level", "operating_hours", "beds",
    "has_pharmacy", "has_clinical_lab", "has_blood_bank", "has_emergency",
    "landing_area", "landing_area_m2", "n_pads", "can_host_base",
)

ORIGINS = ("researched", "synthetic", "confirmed", "default")
#: Origins a synthetic draw may never overwrite.
PROTECTED_ORIGINS = ("researched", "confirmed")


class Typology(str, Enum):
    """Ecuador's health-facility typology by level of care.

    Category names follow MSP Acuerdo Ministerial 00030-2020
    ("Reglamento para establecer la tipología de los establecimientos de
    salud del Sistema Nacional de Salud", Registro Oficial 248, 17 July
    2020). The A/B/C split of first-level centres follows the MSP's own
    facility pages (e.g. "Centro de Salud Tipo C Guamaní").
    """
    PUESTO_SALUD = "puesto_salud"
    CENTRO_SALUD_A = "centro_salud_a"
    CENTRO_SALUD_B = "centro_salud_b"
    CENTRO_SALUD_C = "centro_salud_c"
    HOSPITAL_DIA = "hospital_dia"
    HOSPITAL_BASICO = "hospital_basico"
    HOSPITAL_GENERAL = "hospital_general"
    HOSPITAL_ESPECIALIZADO = "hospital_especializado"
    HOSPITAL_ESPECIALIDADES = "hospital_especialidades"

    @property
    def care_level(self) -> int:
        return CARE_LEVEL[self]

    @property
    def label(self) -> str:
        return TYPOLOGY_LABEL[self]


CARE_LEVEL = {
    Typology.PUESTO_SALUD: 1, Typology.CENTRO_SALUD_A: 1,
    Typology.CENTRO_SALUD_B: 1, Typology.CENTRO_SALUD_C: 1,
    Typology.HOSPITAL_DIA: 2, Typology.HOSPITAL_BASICO: 2,
    Typology.HOSPITAL_GENERAL: 2,
    Typology.HOSPITAL_ESPECIALIZADO: 3, Typology.HOSPITAL_ESPECIALIDADES: 3,
}

TYPOLOGY_LABEL = {
    Typology.PUESTO_SALUD: "Puesto de salud",
    Typology.CENTRO_SALUD_A: "Centro de salud tipo A",
    Typology.CENTRO_SALUD_B: "Centro de salud tipo B",
    Typology.CENTRO_SALUD_C: "Centro de salud tipo C",
    Typology.HOSPITAL_DIA: "Centro clínico-quirúrgico ambulatorio (hospital del día)",
    Typology.HOSPITAL_BASICO: "Hospital básico",
    Typology.HOSPITAL_GENERAL: "Hospital general",
    Typology.HOSPITAL_ESPECIALIZADO: "Hospital especializado",
    Typology.HOSPITAL_ESPECIALIDADES: "Hospital de especialidades",
}

OPERATING_HOURS = ("daytime", "extended", "24h")
LANDING_AREAS = ("none", "helipad", "rooftop", "open_ground")

#: The legacy ``type`` strings of ``data/dmq_facilities.json`` and how
#: they map to a typology. ``None`` marks a string that is ambiguous on
#: its own; those take the named default below and are flagged.
TYPE_TO_TYPOLOGY: Dict[str, Optional[Typology]] = {
    "Hospital General": Typology.HOSPITAL_GENERAL,
    "Hospital Especialidades": Typology.HOSPITAL_ESPECIALIDADES,
    "Hospital Especializado": Typology.HOSPITAL_ESPECIALIZADO,
    "Hospital Básico": Typology.HOSPITAL_BASICO,
    "Centro Tipo C": Typology.CENTRO_SALUD_C,
    "Centro Salud": None, "Subcentro": None, "Subcentro Rural": None,
    "Centro Rural": None, "Unidad Metropolitana": None,
    "Hospital IESS": None, "Hospital Militar": None, "Hospital Policía": None,
    "Hospital Privado": None, "Clínica Privada": None,
}

#: Named defaults for ambiguous types, used only when research found
#: nothing (decision table, ROUND5 §12). Every use is flagged.
AMBIGUOUS_DEFAULT: Dict[str, Typology] = {
    "Centro Salud": Typology.CENTRO_SALUD_A,
    "Subcentro": Typology.CENTRO_SALUD_A,
    "Subcentro Rural": Typology.CENTRO_SALUD_A,
    "Centro Rural": Typology.CENTRO_SALUD_A,
    "Unidad Metropolitana": Typology.CENTRO_SALUD_B,
    "Hospital IESS": Typology.HOSPITAL_GENERAL,
    "Hospital Militar": Typology.HOSPITAL_GENERAL,
    "Hospital Policía": Typology.HOSPITAL_GENERAL,
    "Hospital Privado": Typology.HOSPITAL_GENERAL,
    "Clínica Privada": Typology.HOSPITAL_BASICO,
}


def slugify(text: str) -> str:
    """Stable ASCII id from a facility name: 'H. Enrique Garcés' ->
    'h-enrique-garces'."""
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    out, prev_dash = [], False
    for ch in t.lower():
        if ch.isalnum():
            out.append(ch)
            prev_dash = False
        elif not prev_dash:
            out.append("-")
            prev_dash = True
    return "".join(out).strip("-")


@dataclass
class Provenance:
    """Where one attribute value came from."""
    origin: str
    source_url: Optional[str] = None
    retrieved_on: Optional[str] = None
    note: str = ""
    seed: Optional[int] = None

    def __post_init__(self):
        if self.origin not in ORIGINS:
            raise ValueError(f"unknown provenance origin {self.origin!r}")

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items()
                if v not in (None, "")}

    @classmethod
    def from_dict(cls, d: dict) -> "Provenance":
        return cls(**{k: d.get(k) for k in
                      ("origin", "source_url", "retrieved_on", "note", "seed")
                      if k in d})


@dataclass
class HealthFacility:
    """A health facility as a node of the delivery network."""
    id: str
    name: str
    lat: float
    lon: float
    ground_elev: float
    ownership: str                       # "public" | "private"
    legacy_type: str = ""
    in_dem: bool = True
    parish: str = ""
    typology: Optional[str] = None
    care_level: Optional[int] = None
    operating_hours: Optional[str] = None
    beds: Optional[int] = None
    has_pharmacy: Optional[bool] = None
    has_clinical_lab: Optional[bool] = None
    has_blood_bank: Optional[bool] = None
    has_emergency: Optional[bool] = None
    landing_area: Optional[str] = None
    landing_area_m2: Optional[float] = None
    n_pads: Optional[int] = None
    can_host_base: Optional[bool] = None
    provenance: Dict[str, Provenance] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    # ── access ─────────────────────────────────────────────────────────
    @property
    def typology_enum(self) -> Optional[Typology]:
        return Typology(self.typology) if self.typology else None

    @property
    def is_hospital(self) -> bool:
        return bool(self.care_level and self.care_level >= 2)

    def missing(self) -> List[str]:
        """Attribute fields still unset (``None``)."""
        out = []
        for f in ATTRIBUTE_FIELDS:
            v = getattr(self, f)
            # A null area is a legitimate value when there is no landing
            # area; it is "missing" only if the type is still unknown.
            if v is None and not (f == "landing_area_m2"
                                  and self.landing_area == "none"):
                out.append(f)
        return out

    def origin_of(self, f: str) -> Optional[str]:
        p = self.provenance.get(f)
        return p.origin if p else None

    def set(self, f: str, value, prov: Provenance) -> None:
        """Set an attribute with its provenance."""
        if f not in ATTRIBUTE_FIELDS:
            raise KeyError(f)
        setattr(self, f, value)
        self.provenance[f] = prov

    def coords(self) -> Tuple[float, float]:
        return (self.lat, self.lon)

    # ── (de)serialisation ──────────────────────────────────────────────
    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "provenance"}
        d["provenance"] = {k: p.to_dict() for k, p in self.provenance.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HealthFacility":
        d = dict(d)
        prov = {k: Provenance.from_dict(v)
                for k, v in (d.pop("provenance", {}) or {}).items()}
        known = set(cls.__dataclass_fields__)
        f = cls(**{k: v for k, v in d.items() if k in known})
        f.provenance = prov
        return f

    def copy(self) -> "HealthFacility":
        return HealthFacility.from_dict(json.loads(json.dumps(self.to_dict())))


# ═══════════════════════════════════════════════════════════════════════
# CONSISTENCY RULES (ROUND5 §3.3) — shared by the generator and validator
# ═══════════════════════════════════════════════════════════════════════

def consistency_problems(f: HealthFacility,
                         area_per_pad_m2: Optional[float] = None) -> List[str]:
    """
    Every consistency rule that ``f`` breaks. Rules involving a field
    that is still ``None`` are skipped: an incomplete record is not an
    inconsistent one.
    """
    p: List[str] = []
    if f.typology is not None:
        lvl = CARE_LEVEL[Typology(f.typology)]
        if f.care_level is not None and f.care_level != lvl:
            p.append(f"care_level {f.care_level} does not follow from "
                     f"typology {f.typology} (level {lvl})")
    if f.care_level is not None and f.care_level >= 2:
        if f.has_pharmacy is False:
            p.append("care level >= 2 requires a pharmacy")
        if f.has_clinical_lab is False:
            p.append("care level >= 2 requires a clinical laboratory")
    if f.has_blood_bank and f.has_clinical_lab is False:
        p.append("a blood bank requires a clinical laboratory")
    if f.has_emergency and f.operating_hours not in (None, "24h"):
        p.append("a 24 h emergency department requires 24h operating hours")
    if f.landing_area == "none":
        if f.n_pads not in (None, 0):
            p.append("no landing area but n_pads > 0")
        if f.landing_area_m2 is not None:
            p.append("no landing area but landing_area_m2 is set")
        if f.can_host_base:
            p.append("no landing area but can_host_base")
    if f.can_host_base:
        if f.n_pads is not None and f.n_pads < 1:
            p.append("can_host_base requires at least one pad")
        if f.operating_hours == "daytime":
            p.append("can_host_base requires extended or 24h hours")
    if (area_per_pad_m2 and f.n_pads is not None
            and f.landing_area_m2 is not None):
        cap = int(math.floor(f.landing_area_m2 / area_per_pad_m2))
        if f.n_pads > cap:
            p.append(f"n_pads {f.n_pads} exceeds the {cap} the "
                     f"{f.landing_area_m2:.0f} m2 landing area holds")
    if f.operating_hours is not None and f.operating_hours not in OPERATING_HOURS:
        p.append(f"unknown operating_hours {f.operating_hours!r}")
    if f.landing_area is not None and f.landing_area not in LANDING_AREAS:
        p.append(f"unknown landing_area {f.landing_area!r}")
    return p


# ═══════════════════════════════════════════════════════════════════════
# FILES
# ═══════════════════════════════════════════════════════════════════════

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
FACILITIES_V2 = DATA_DIR / "dmq_facilities_v2.json"
REALIZATIONS = DATA_DIR / "dmq_facilities_synthetic.json"
PRIORS = DATA_DIR / "facility_priors.json"


def load_facilities(path=FACILITIES_V2) -> List[HealthFacility]:
    """The base facility table (researched/confirmed/default values)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema_version", "").split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise ValueError(f"{path}: schema {doc.get('schema_version')} is not "
                         f"compatible with {SCHEMA_VERSION}")
    return [HealthFacility.from_dict(d) for d in doc["facilities"]]


def save_facilities(facilities: List[HealthFacility], path=FACILITIES_V2,
                    extra: dict = None) -> None:
    doc = {"schema_version": SCHEMA_VERSION}
    if extra:
        doc.update(extra)
    doc["facilities"] = [f.to_dict() for f in facilities]
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                          encoding="utf-8")


def load_realization(index: int = 0, path=REALIZATIONS,
                     base: List[HealthFacility] = None) -> Tuple[List[HealthFacility], dict]:
    """
    One synthetic realization: the base table with every gap filled.

    Returns ``(facilities, meta)`` where ``meta`` carries the seed and the
    label every figure built on it must show.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    real = doc["realizations"][index]
    by_id = {d["id"]: d for d in real["facilities"]}
    fac = [HealthFacility.from_dict(by_id[f.id]) if f.id in by_id else f
           for f in (base or load_facilities())]
    meta = {"index": index, "seed": real["seed"],
            "n_realizations": len(doc["realizations"]),
            "label": f"synthetic facility attributes, realization "
                     f"{index} (seed {real['seed']})"}
    return fac, meta


def n_realizations(path=REALIZATIONS) -> int:
    return len(json.loads(Path(path).read_text(encoding="utf-8"))["realizations"])


def provenance_shares(facilities: List[HealthFacility]) -> Dict[str, Dict[str, float]]:
    """Per field, the share of facilities whose value is of each origin
    (``missing`` for unset)."""
    out: Dict[str, Dict[str, float]] = {}
    n = max(len(facilities), 1)
    for fld in ATTRIBUTE_FIELDS:
        counts = {o: 0 for o in ORIGINS + ("missing",)}
        for f in facilities:
            if getattr(f, fld) is None and fld in f.missing():
                counts["missing"] += 1
            elif (fld == "landing_area_m2" and f.landing_area == "none"
                  and fld not in f.provenance):
                # Null by rule: it follows the landing area's origin.
                counts[f.origin_of("landing_area") or "missing"] += 1
            else:
                counts[f.origin_of(fld) or "missing"] += 1
        out[fld] = {k: v / n for k, v in counts.items()}
    return out


def by_id(facilities: List[HealthFacility]) -> Dict[str, HealthFacility]:
    return {f.id: f for f in facilities}
