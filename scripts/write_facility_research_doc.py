"""Render data/facility_research.json and the v2 provenance shares as
docs/facility_research.md (so the document cannot drift from the data).

    python -m scripts.write_facility_research_doc
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from raptor.network.facilities import load_facilities, provenance_shares  # noqa: E402


def main() -> int:
    d = json.loads((REPO / "data" / "facility_research.json").read_text(encoding="utf-8"))
    fac = {f.id: f for f in load_facilities()}
    L = ["# Facility attribute research", "",
         f"Retrieved {d['retrieved_on']}. Generated from `data/facility_research.json` "
         "by `scripts/write_facility_research_doc.py`; edit the JSON, not this file.", "",
         d["description"], "",
         "Order of precedence when the attribute table is built "
         "(`scripts/build_facilities_v2.py`):", "",
         "1. **confirmed**: carried over from the paper's checked facility list;",
         "2. **researched**: a public source, cited below;",
         "3. **default**: the typology's default under MSP AM 00030-2020;",
         "4. **synthetic**: drawn from `data/facility_priors.json` per realization. "
         "Synthetic values never replace the first two.", "",
         "## Values found", "",
         "| facility | attribute | value | source | note |", "|---|---|---|---|---|"]
    for fid, attrs in d["values"].items():
        name = fac[fid].name if fid in fac else fid
        for a, v in attrs.items():
            note = (v.get("note") or "").replace("|", "/")
            L.append(f"| {name} | {a} | {v['value']} | [link]({v['source_url']}) | {note} |")
    p = d["parishes"]
    L += ["", "## Parishes", "", p["note"], f"Source: <{p['source_url']}>", "",
          "| facility | parish |", "|---|---|"]
    L += [f"| {fac[k].name if k in fac else k} | {v} |" for k, v in p["values"].items()]
    L += ["", "## Notes", ""]
    L += [f"- **{k}**: {v}" for k, v in d["notes"].items()]
    sh = provenance_shares(list(fac.values()))
    L += ["", "## Provenance of every attribute (base file, before synthetic filling)", "",
          "| attribute | " + " | ".join(sorted({o for s in sh.values() for o in s})) + " |"]
    origins = sorted({o for s in sh.values() for o in s})
    L.append("|---|" + "---|" * len(origins))
    for a, s in sh.items():
        L.append(f"| {a} | " + " | ".join(f"{100 * s.get(o, 0):.0f} %" for o in origins) + " |")
    out = REPO / "docs" / "facility_research.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
