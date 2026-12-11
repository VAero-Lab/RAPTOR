#!/usr/bin/env python3
"""
Fill the facility attribute gaps with N seeded, consistent realizations.

Reads ``data/dmq_facilities_v2.json`` (researched / confirmed / default
values) and ``data/facility_priors.json`` (assumptions), and writes
``data/dmq_facilities_synthetic.json``: one complete attribute table per
seed. Researched and confirmed values are never overwritten. Everything
downstream that uses facility attributes states which realization it ran
on.

Usage:
    python -m scripts.generate_facility_attributes
    python -m scripts.generate_facility_attributes -n 20 --base-seed 0
"""

from __future__ import annotations

import argparse
import hashlib
import json

from raptor.network.facilities import (
    PRIORS, REALIZATIONS, SCHEMA_VERSION, load_facilities,
)
from raptor.network.synthetic import (
    all_problems, generate_realizations, load_priors,
)
from raptor.network.facilities import HealthFacility


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--realizations", type=int, default=20)
    ap.add_argument("--base-seed", type=int, default=0)
    args = ap.parse_args(argv)

    base = load_facilities()
    priors = load_priors()
    reals = generate_realizations(base, args.realizations, args.base_seed,
                                  priors)
    bad = 0
    for r in reals:
        probs = all_problems([HealthFacility.from_dict(d)
                              for d in r["facilities"]], priors)
        bad += len(probs)
        for fid, p in probs.items():
            print(f"seed {r['seed']} {fid}: {p}")
    doc = {
        "schema_version": SCHEMA_VERSION,
        "description": "Synthetic facility attributes: one complete table "
                       "per seed. ASSUMPTION-BASED — see "
                       "data/facility_priors.json.",
        "priors_sha256": hashlib.sha256(PRIORS.read_bytes()).hexdigest(),
        "base_seed": args.base_seed,
        "realizations": reals,
    }
    REALIZATIONS.write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                            encoding="utf-8")
    print(f"{len(reals)} realizations of {len(base)} facilities -> "
          f"{REALIZATIONS} ({bad} inconsistent records)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
