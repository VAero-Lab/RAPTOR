#!/usr/bin/env python3
"""
Rebuild ``data/dmq_demand.json``: the DMQ parishes as demand zones.

Population comes from the Municipality of Quito's tables of the 2022
census by parish (urban: table 2, rural: table 3), reference points from
OpenStreetMap Nominatim. Both are fetched over the network, so the
committed JSON is the artefact and this script is how it was made.

Needs ``pdftotext`` (poppler-utils) on the PATH. Nominatim is queried at
one request per second, per its usage policy.

Usage:
    python -m scripts.build_demand_zones
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

URLS = {
    "urban": "https://gobiernoabierto.quito.gob.ec/wp-content/uploads/2024/08/pob_parroquia_urbana_dmq.pdf",
    "rural": "https://gobiernoabierto.quito.gob.ec/wp-content/uploads/2024/08/pob_parroquia_rural_dmq.pdf",
}
UA = {"User-Agent": "raptor-research-script/0.1"}
ROW = re.compile(r"^(17\d{4})\s+(.+?)\s{2,}([\d\.]+)\s")
PLACE_TYPES = {"suburb", "quarter", "village", "town", "city_district",
               "neighbourhood", "hamlet", "administrative", "city",
               "municipality"}


def parishes() -> list:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind, url in URLS.items():
            pdf = Path(tmp) / f"{kind}.pdf"
            pdf.write_bytes(urllib.request.urlopen(
                urllib.request.Request(url, headers=UA), timeout=60).read())
            txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"],
                                 capture_output=True, text=True,
                                 check=True).stdout
            for line in txt.splitlines():
                m = ROW.match(line)
                if m:
                    rows.append(dict(
                        id=m.group(1), name=m.group(2).strip().title(),
                        kind=kind,
                        population=int(m.group(3).replace(".", ""))))
    return rows


def geocode(name: str):
    q = f"{name}, Quito, Pichincha, Ecuador"
    url = ("https://nominatim.openstreetmap.org/search?"
           + urllib.parse.urlencode({"q": q, "format": "jsonv2", "limit": 3}))
    res = json.load(urllib.request.urlopen(
        urllib.request.Request(url, headers=UA), timeout=30))
    pick = next((c for c in res if c.get("addresstype") in PLACE_TYPES
                 or c.get("category") == "boundary"),
                res[0] if res else None)
    if pick is None:
        return None, None, None
    return (round(float(pick["lat"]), 6), round(float(pick["lon"]), 6),
            f"{pick['osm_type']}/{pick['osm_id']}")


def main(argv=None) -> int:
    zones = parishes()
    for z in zones:
        z["lat"], z["lon"], z["osm_ref"] = geocode(z["name"])
        time.sleep(1.1)
    out = Path("data/dmq_demand.json")
    doc = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    doc.update(schema_version="1.0",
               total_population=sum(z["population"] for z in zones),
               zones=zones)
    for k in ("population", "reference_points"):
        doc.setdefault("sources", {}).setdefault(k, {})["retrieved_on"] = \
            date.today().isoformat()
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"{len(zones)} zones, {doc['total_population']:,} inhabitants "
          f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
