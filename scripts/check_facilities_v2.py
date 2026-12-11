#!/usr/bin/env python3
"""
Validate the v2 facility data: schema, consistency, provenance.

Checks the base file and every synthetic realization against the schema
and the consistency rules (ROUND5 §3.3), flags facilities with no landing
area, and reports, per field, what share of the values is researched,
synthetic, confirmed, a named default, or still missing. Researched data
are held to the same rules: a source can be wrong.

Usage:
    python -m scripts.check_facilities_v2
    python -m scripts.check_facilities_v2 --realization 3
"""

from __future__ import annotations

import argparse
import sys

from raptor.network.facilities import (
    ATTRIBUTE_FIELDS, LANDING_AREAS, OPERATING_HOURS, ORIGINS, Typology,
    load_facilities, load_realization, n_realizations, provenance_shares,
)
from raptor.network.synthetic import all_problems, load_priors


def schema_problems(f) -> list:
    p = []
    if not f.id or " " in f.id:
        p.append("id must be a non-empty slug")
    if f.typology is not None:
        try:
            Typology(f.typology)
        except ValueError:
            p.append(f"unknown typology {f.typology!r}")
    if f.ownership not in ("public", "private"):
        p.append(f"ownership {f.ownership!r}")
    if f.operating_hours is not None and f.operating_hours not in OPERATING_HOURS:
        p.append(f"operating_hours {f.operating_hours!r}")
    if f.landing_area is not None and f.landing_area not in LANDING_AREAS:
        p.append(f"landing_area {f.landing_area!r}")
    for fld in ATTRIBUTE_FIELDS:
        if getattr(f, fld) is not None and fld not in f.provenance:
            p.append(f"{fld} is set without provenance")
    for fld, pr in f.provenance.items():
        if pr.origin == "researched" and not pr.source_url:
            p.append(f"{fld}: researched value without a source URL")
        if pr.origin == "synthetic" and pr.seed is None:
            p.append(f"{fld}: synthetic value without its seed")
    return p


def report(facilities, title: str) -> int:
    priors = load_priors()
    n_bad = 0
    print(f"── {title}: {len(facilities)} facilities")
    for f in facilities:
        p = schema_problems(f)
        if p:
            n_bad += 1
            print(f"  SCHEMA {f.id}: {p}")
    for fid, p in all_problems(facilities, priors).items():
        n_bad += 1
        print(f"  RULE   {fid}: {p}")
    no_land = [f.id for f in facilities if f.landing_area == "none"]
    if no_land:
        print(f"  no landing area ({len(no_land)}): {', '.join(no_land)}")
    outside = [f.id for f in facilities if not f.in_dem]
    if outside:
        print(f"  outside the DEM: {', '.join(outside)}")
    shares = provenance_shares(facilities)
    cols = ORIGINS + ("missing",)
    print("  " + "field".ljust(18) + "".join(c[:10].rjust(11) for c in cols))
    for fld, s in shares.items():
        print("  " + fld.ljust(18)
              + "".join(f"{100 * s[c]:10.0f}%" for c in cols))
    return n_bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--realization", type=int, default=None,
                    help="check only this realization (default: base + all)")
    args = ap.parse_args(argv)

    bad = 0
    if args.realization is None:
        bad += report(load_facilities(), "base file (before synthesis)")
        idx = range(n_realizations())
    else:
        idx = [args.realization]
    for i in idx:
        fac, meta = load_realization(i)
        if args.realization is None and i > 0:
            # One table is enough to read; the rest are checked silently.
            from raptor.network.synthetic import all_problems as ap_
            b = len(ap_(fac, load_priors())) + sum(bool(schema_problems(f))
                                                     for f in fac)
            bad += b
            continue
        bad += report(fac, meta["label"])
    print(f"\n{'OK' if not bad else f'{bad} PROBLEM(S)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
