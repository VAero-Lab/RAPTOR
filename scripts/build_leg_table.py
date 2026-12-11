"""
Build the network leg table: every ordered pair of in-DEM facilities,
optimised once at the design payload and re-evaluated per payload class
and wind case (see ``raptor.network.leg_table``).

    python -m scripts.build_leg_table                       # 150 m, relaxed
    python -m scripts.build_leg_table --ceiling 122 --enforce
    python -m scripts.build_leg_table --ceiling 200 --from-bases 5

Results are cached per pair under ``cache/leg_table`` (keyed by the DEM,
vehicle, airspace, code version and settings), so an interrupted build
resumes and a rerun with unchanged inputs costs nothing. The table is
written to ``out/network/leg_table_<vehicle>_<ceiling>[_enforced].json``
with a screening report next to it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from raptor.network.facilities import load_facilities           # noqa: E402
from raptor.network.leg_table import (LegKey, LegTableConfig,    # noqa: E402
                                      build_leg_table)

OUT = REPO / "out" / "network"


def table_path(vehicle: str, ceiling: float, enforced: bool) -> Path:
    tag = f"{vehicle}_{ceiling:g}" + ("_enforced" if enforced else "")
    return OUT / f"leg_table_{tag}.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vehicle", default="va23")
    ap.add_argument("--ceiling", type=float, default=150.0)
    ap.add_argument("--enforce", action="store_true",
                    help="plan under the regulatory ceiling (RDAC 101.185)")
    ap.add_argument("--n-intermediate", type=int, default=1)
    ap.add_argument("--maxiter", type=int, default=30)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--from-bases", type=int, default=0, metavar="K",
                    help="only legs touching the K largest base-capable "
                         "hospitals (ceiling sweeps)")
    args = ap.parse_args(argv)

    fac = [f for f in load_facilities() if f.in_dem]
    pairs = None
    if args.from_bases:
        # Largest hospitals by researched beds (base capability itself is
        # synthetic, drawn per realization, so it cannot pick the hubs).
        hubs = sorted((f for f in fac if (f.care_level or 0) >= 2),
                      key=lambda f: (-(f.beds or 0), f.id))[:args.from_bases]
        print("hubs:", [f.id for f in hubs])
        ids = {f.id for f in hubs}
        pairs = [(a.id, b.id) for a in fac for b in fac
                 if a.id != b.id and (a.id in ids or b.id in ids)]
    ceiling = 122.0 if args.enforce else args.ceiling
    cfg = LegTableConfig(vehicle_id=args.vehicle, ceiling_m=ceiling,
                         enforce_agl_ceiling=args.enforce,
                         n_intermediate=args.n_intermediate,
                         maxiter=args.maxiter, popsize=args.popsize)
    table, report = build_leg_table(fac, cfg, pairs=pairs, workers=args.workers)

    # Screening / outcome report at the design payload, calm air.
    design = max(cfg.payload_classes)
    rows = [e for k, e in table.entries.items()
            if (lambda K: K.payload_kg == design and K.wind_case == "calm")(LegKey.parse(k))]
    report["design_payload_kg"] = design
    report["legs_at_design"] = len(rows)
    report["feasible_at_design"] = sum(e.feasible for e in rows)
    reasons: dict = {}
    for e in rows:
        if not e.feasible:
            for r in (e.reason or "unknown").split("; "):
                r = r.split(":")[0].split(" [")[0]
                reasons[r] = reasons.get(r, 0) + 1
    report["infeasible_reasons"] = reasons
    report["sources"] = {s: sum(e.source == s for e in rows)
                         for s in {e.source for e in rows}}
    report["needs_waiver"] = sum(e.waiver_m > 0 for e in rows)

    path = table_path(args.vehicle, ceiling, args.enforce)
    table.save(path)
    path.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(f"wrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
