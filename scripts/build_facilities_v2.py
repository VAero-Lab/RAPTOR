#!/usr/bin/env python3
"""
Build ``data/dmq_facilities_v2.json``: facility schema v2 (ROUND5 §3).

Merges the two facility catalogues the repository already has:

* ``data/dmq_facilities.json`` — 41 facilities, names and types;
* ``raptor.scenarios`` — the 15 used by the paper, whose coordinates
  were corrected against OSM and the DEM in August 2026.

Where both describe the same facility the corrected coordinates win.
Then it applies, in order of trust:

1. ``confirmed`` values already in an existing v2 file (never touched);
2. researched values from ``data/facility_research.json``;
3. the typology implied by an unambiguous legacy type (``default``,
   with a note), or the named default for an ambiguous one (flagged).

Every other attribute is left ``null`` for the synthetic generator
(``scripts/generate_facility_attributes.py``). Re-running this script
after more research, or after a value is confirmed, flows through with
no code change.

Usage:
    python -m scripts.build_facilities_v2
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import raptor.scenarios as sc
from raptor.dem import DEMInterface, find_dem
from raptor.network.facilities import (
    AMBIGUOUS_DEFAULT, ATTRIBUTE_FIELDS, CARE_LEVEL, FACILITIES_V2,
    HealthFacility, Provenance, TYPE_TO_TYPOLOGY, Typology, load_facilities,
    save_facilities, slugify,
)

LEGACY = Path("data/dmq_facilities.json")
RESEARCH = Path("data/facility_research.json")

#: Legacy name -> the corrected ``raptor.scenarios`` facility it is.
SAME_AS = {
    "H. Enrique Garcés": "HOSPITAL_ENRIQUE_GARCES",
    "H. Eugenio Espejo": "HOSPITAL_EUGENIO_ESPEJO",
    "H. Pablo Arturo Suárez": "HOSPITAL_PABLO_ARTURO_SUAREZ",
    "H. Docente Calderón": "HOSPITAL_DOCENTE_CALDERON",
    "H. Metropolitano": "HOSPITAL_METROPOLITANO",
    "H. Vozandes": "HOSPITAL_VOZANDES",
    "CS Lloa": "CS_LLOA",
    "CS Pintag": "CS_PINTAG",
    "CS Calacalí": "CS_CALACALI",
    # The MSP list has this establishment as a health centre, not a
    # hospital (see data/facility_research.json, notes).
    "H. Nanegalito": "CS_NANEGALITO",
}
#: Paper facilities with no legacy entry: (name, legacy-style type).
EXTRA = {
    "CLINICA_PASTEUR": ("Clínica Pasteur", "Clínica Privada", "private"),
    "CS_AMAGUANIA": ("CS Amaguaña", "Centro Salud", "public"),
    "CS_CONOCOTO": ("CS Conocoto", "Centro Salud", "public"),
    "CS_GUANGOPOLO": ("CS Guangopolo", "Centro Salud", "public"),
    "CS_NONO": ("CS Nono", "Centro Salud", "public"),
}
RENAME = {"H. Nanegalito": ("CS Nanegalito", "Centro Salud")}


def merged_catalogue():
    legacy = json.loads(LEGACY.read_text(encoding="utf-8"))
    rows = []
    for cat, items in legacy.items():
        for it in items:
            name, typ = RENAME.get(it["name"], (it["name"], it["type"]))
            row = dict(name=name, legacy_type=typ, lat=it["lat"],
                       lon=it["lon"],
                       ownership="private" if cat == "private_hospitals"
                       else "public", coord_source="data/dmq_facilities.json")
            if it["name"] in SAME_AS:
                f = getattr(sc, SAME_AS[it["name"]])
                row.update(lat=f.lat, lon=f.lon,
                           coord_source=f"raptor.scenarios.{SAME_AS[it['name']]}"
                                        " (OSM-corrected, Aug 2026)")
            rows.append(row)
    for attr, (name, typ, own) in EXTRA.items():
        f = getattr(sc, attr)
        rows.append(dict(name=name, legacy_type=typ, lat=f.lat, lon=f.lon,
                         ownership=own,
                         coord_source=f"raptor.scenarios.{attr} "
                                      "(OSM-corrected, Aug 2026)"))
    return rows


def main(argv=None) -> int:
    dem = DEMInterface(find_dem())
    m = dem.metadata
    research = json.loads(RESEARCH.read_text(encoding="utf-8"))
    when = research.get("retrieved_on")
    previous = ({f.id: f for f in load_facilities()}
                if FACILITIES_V2.exists() else {})

    out = []
    for row in merged_catalogue():
        fid = slugify(row["name"])
        inside = (m.lat_min <= row["lat"] <= m.lat_max
                  and m.lon_min <= row["lon"] <= m.lon_max)
        elev = float(dem.elevation(row["lat"], row["lon"])) if inside else float("nan")
        f = HealthFacility(
            id=fid, name=row["name"], lat=float(row["lat"]),
            lon=float(row["lon"]),
            ground_elev=round(elev, 1) if np.isfinite(elev) else None,
            ownership=row["ownership"], legacy_type=row["legacy_type"],
            in_dem=bool(inside and np.isfinite(elev)),
        )
        f.notes.append(f"coordinates: {row['coord_source']}; "
                       f"ground elevation from the planning DEM")
        if not f.in_dem:
            f.notes.append("outside the planning DEM: listed for "
                           "completeness, excluded from every network run")

        # 1. confirmed values carry over untouched
        old = previous.get(fid)
        if old is not None:
            for fld in ATTRIBUTE_FIELDS:
                if old.origin_of(fld) == "confirmed":
                    f.set(fld, getattr(old, fld), old.provenance[fld])

        # 2. researched
        for fld, rec in research["values"].get(fid, {}).items():
            if f.origin_of(fld) == "confirmed":
                continue
            f.set(fld, rec["value"], Provenance(
                "researched", source_url=rec["source_url"],
                retrieved_on=when, note=rec.get("note", "")))
        par = research.get("parishes", {})
        if fid in par.get("values", {}):
            f.parish = par["values"][fid]
        if fid in research.get("notes", {}):
            f.notes.append(research["notes"][fid])

        # 3. typology from the legacy type, or the named default
        if f.typology is None:
            t = TYPE_TO_TYPOLOGY.get(f.legacy_type)
            if t is not None:
                f.set("typology", t.value, Provenance(
                    "default", note=f"from the catalogue type "
                                    f"'{f.legacy_type}'"))
            elif f.legacy_type in AMBIGUOUS_DEFAULT:
                t = AMBIGUOUS_DEFAULT[f.legacy_type]
                f.set("typology", t.value, Provenance(
                    "default", note=f"FLAG: '{f.legacy_type}' is ambiguous; "
                                    f"named default {t.label} (ROUND5 §12)"))
        if f.typology is not None and f.origin_of("care_level") != "confirmed":
            tp = f.provenance["typology"]
            f.set("care_level", CARE_LEVEL[Typology(f.typology)], Provenance(
                tp.origin, source_url=tp.source_url,
                retrieved_on=tp.retrieved_on,
                note="derived from typology"))
        out.append(f)

    ids = [f.id for f in out]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        print(f"duplicate ids: {sorted(dup)}", file=sys.stderr)
        return 1
    unknown = set(research["values"]) - set(ids)
    unknown |= set(research.get("parishes", {}).get("values", {})) - set(ids)
    if unknown:
        print(f"research names unknown facilities: {sorted(unknown)}",
              file=sys.stderr)
        return 1

    save_facilities(out, extra={
        "description": "DMQ health facilities, schema v2 with per-field "
                       "provenance (ROUND5 §3). Gaps (null) are filled per "
                       "realization in dmq_facilities_synthetic.json.",
        "dem": m.provenance() if hasattr(m, "provenance") else "",
    })
    n_res = sum(1 for f in out for fld in ATTRIBUTE_FIELDS
                if f.origin_of(fld) == "researched")
    print(f"{len(out)} facilities -> {FACILITIES_V2} "
          f"({n_res} researched values, "
          f"{sum(not f.in_dem for f in out)} outside the DEM)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
