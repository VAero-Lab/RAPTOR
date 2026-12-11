"""
Export the stored results of both products as tidy CSV tables.

Post-processing (new figures, statistics, a paper table) should start
from these files, not from a rerun. Nothing here simulates or optimises:
it only reads what the study scripts already wrote.

Inputs
    out/network/results.json          scripts.run_network_scenarios
    out/network/leg_table_va23_*.json scripts.build_leg_table
    out/emulation/results.json        scripts.run_emulation_validation

Outputs
    out/network/data/*.csv            Product 4 (operations network)
    out/network/tables.md             Product 4 tables in Markdown
    out/emulation/data/*.csv          Product 5 (live emulation service)
    out/DATA.md                       what each file holds, with source hashes

Long-format tables (one value per row: ``scenario, dispatcher, rep,
kpi, value``) are used wherever replications exist, so any statistic can
be recomputed without knowing the KPI names in advance.

    python -m scripts.export_results_data
    python -m scripts.export_results_data --only network
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from raptor.network.facilities import load_realization       # noqa: E402
from raptor.network.leg_table import LegKey, LegTable          # noqa: E402

NET = REPO / "out" / "network"
EMU = REPO / "out" / "emulation"
FILES: list = []          # (path, description) for the manifest


# ── helpers ──────────────────────────────────────────────────────────────
def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return ""
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, np.generic):
        return v.item()
    return "" if v is None else v


def write_csv(path: Path, rows: list, desc: str, cols: list = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: _clean(r.get(k)) for k in cols})
    FILES.append((path, f"{desc} ({len(rows)} rows)"))


def long_rows(per_rep: list, **keys) -> list:
    """``[{kpi: value}, ...]`` per replication -> long rows."""
    out = []
    for i, rec in enumerate(per_rep):
        for k, v in rec.items():
            if isinstance(v, (int, float)) or v is None:
                out.append({**keys, "rep": i, "kpi": k, "value": v})
    return out


def summary_rows(summary: dict, **keys) -> list:
    return [{**keys, "kpi": k, "mean": v.get("mean"), "ci95": v.get("ci95"), "n": v.get("n")}
            for k, v in summary.items()]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "-"


def fmt(x, f="{:.1f}"):
    try:
        return f.format(x) if x is not None and math.isfinite(float(x)) else "–"
    except (TypeError, ValueError):
        return str(x)


# ── Product 4 ────────────────────────────────────────────────────────────
def export_network() -> None:
    r = json.loads((NET / "results.json").read_text())
    D = NET / "data"

    # Facilities (the realization the study ran on), with provenance.
    fac, meta = load_realization(0)
    rows = []
    for f in fac:
        d = {k: getattr(f, k) for k in ("id", "name", "lat", "lon", "ground_elev", "ownership",
                                         "parish", "typology", "care_level", "beds",
                                         "has_pharmacy", "has_clinical_lab", "has_blood_bank",
                                         "has_emergency", "landing_area", "landing_area_m2",
                                         "n_pads", "can_host_base", "in_dem")}
        for k, p in f.provenance.items():
            d[f"prov.{k}"] = p.origin
        rows.append(d)
    write_csv(D / "facilities.csv", rows, f"facilities, {meta['label']}; prov.* = "
              "confirmed / researched / synthetic per attribute")

    # Leg tables: every entry of every ceiling.
    sweep = []
    for p in sorted(NET.glob("leg_table_*_*.json")):
        if p.name.endswith(".report.json"):
            continue
        t = LegTable.load(p)
        tag = p.stem.replace("leg_table_", "")
        rows = []
        for k, e in t.entries.items():
            K = LegKey.parse(k)
            d = {"from_id": K.from_id, "to_id": K.to_id, "payload_kg": K.payload_kg,
                 "wind_case": K.wind_case}
            d.update({x: y for x, y in e.to_dict().items() if x != "notes"})
            d["notes"] = " | ".join(e.notes)
            rows.append(d)
        write_csv(D / f"legs_{tag}.csv", rows,
                  f"leg table {tag}: ceiling {t.ceiling_m:g} m, "
                  f"{'enforced' if t.meta.get('agl_enforced') else 'relaxed'}; "
                  "feasible does not test the ceiling, waiver_m = excess over 122 m AGL")
        sweep.append(t)

    # Ceiling sweep on the legs every table has (design payload, calm).
    def top(t):
        return {(K.from_id, K.to_id): e for k, e in t.entries.items()
                for K in [LegKey.parse(k)]
                if K.payload_kg == max(t.payload_classes) and K.wind_case == "calm"}
    if len(sweep) > 1:
        tops = [top(t) for t in sweep]
        common = set.intersection(*[set(x) for x in tops])
        everywhere = [k for k in common if all(x[k].feasible for x in tops)]
        rows = []
        for t, x in sorted(zip(sweep, tops), key=lambda z: (z[0].ceiling_m,
                                                           not z[0].meta.get("agl_enforced"))):
            ent = [x[k] for k in common]
            fly = [e for e in ent if e.feasible]
            rows.append({
                "ceiling_m": t.ceiling_m, "agl_enforced": bool(t.meta.get("agl_enforced")),
                "legs": len(ent), "flyable": len(fly),
                "flyable_within_ceiling": sum(e.waiver_m <= t.ceiling_m - 122 + 0.5 for e in fly),
                "flyable_above_122m": sum(e.waiver_m > 0 for e in fly),
                "legs_flyable_everywhere": len(everywhere),
                "mean_energy_wh_common": float(np.mean([x[k].energy_wh for k in everywhere])),
                "mean_time_min_common": float(np.mean([x[k].time_s for k in everywhere])) / 60,
                "waiver_p50_m": float(np.median([e.waiver_m for e in fly])),
                "waiver_max_m": float(max(e.waiver_m for e in fly))})
        write_csv(D / "ceiling_sweep.csv", rows,
                  "ceiling sweep on the hub legs present in every table, 2.5 kg, calm")

    # Design.
    dz = r["design"]
    rows = []
    for name in ("min_cost", "min_energy"):
        d = dz.get(name) or {}
        for b in d.get("open_bases", []):
            rows.append({"design": name, "base": b, "fleet_milp": d["fleet"].get(b),
                         "fleet_sized": (r["sizing"]["sized"].get(b) if name == "min_cost" else None),
                         "expected_utilisation": d.get("expected_utilisation", {}).get(b),
                         "cost_per_year": d.get("cost_per_year"),
                         "expected_energy_wh_per_day": d.get("expected_energy_wh_per_day"),
                         "coverage_routine": d.get("coverage_by_urgency", {}).get("routine"),
                         "coverage_urgent": d.get("coverage_by_urgency", {}).get("urgent"),
                         "coverage_emergency": d.get("coverage_by_urgency", {}).get("emergency")})
    write_csv(D / "design_bases.csv", rows, "bases opened, fleets (MILP and simulation-sized)")
    write_csv(D / "design_assignment.csv",
              [{"facility_id": f, "base_id": b} for f, b in dz["min_cost"]["assignment"].items()],
              "min-cost design: facility -> serving base")
    write_csv(D / "p_sweep.csv",
              [{"model": m, **{k: v for k, v in row.items() if k not in ("assignment", "utilisation", "fleet")},
                "fleet": row.get("fleet")} for m in ("p_median", "p_center") for row in r.get(m, [])],
              "p-median / p-center designs against the number of bases p")
    write_csv(D / "pareto.csv",
              [{k: v for k, v in row.items() if k != "single_sourced"} for row in r["pareto"]],
              "cost-coverage Pareto front (eps = minimum weighted coverage); costs are placeholders")
    rb = r["robustness"]
    write_csv(D / "robustness_runs.csv", rb["runs"], "min-cost design per synthetic realization")
    write_csv(D / "robustness_base_frequency.csv",
              [{"base": b, "opened_in": n, "of": rb["n"]} for b, n in rb["base_frequency"].items()],
              "how often each base is opened across realizations")
    rows = []
    for i, h in enumerate(r["sizing"]["history"]):
        for k, v in h["kpis"].items():
            rows.append({"step": i, "fleet": h["fleet"], "ok": h["ok"], "kpi": k,
                         "mean": v["mean"], "ci95": v["ci95"], "n": v["n"]})
    write_csv(D / "fleet_sizing.csv", rows, "fleet sizing by simulation, step by step")

    # Scenarios.
    per, summ, resp, req = [], [], [], []
    for sk, sc in r["scenarios"].items():
        for disp, run in sc["runs"].items():
            per += long_rows(run["per_rep"], scenario=sk, dispatcher=disp)
            summ += summary_rows(run["summary"], scenario=sk, dispatcher=disp, scope="day")
            if run.get("focus_summary"):
                summ += summary_rows(run["focus_summary"], scenario=sk, dispatcher=disp,
                                     scope="focus window")
            for u, xs in run.get("response_min", {}).items():
                resp += [{"scenario": sk, "dispatcher": disp, "urgency": u, "response_min": x}
                         for x in xs]
            for which in ("by_requester", "by_requester_emergency"):
                for fid, v in run.get(which, {}).items():
                    req.append({"scenario": sk, "dispatcher": disp,
                                "orders_scope": "all" if which == "by_requester" else "emergency",
                                "facility_id": fid, **v})
    write_csv(D / "scenario_kpis_per_rep.csv", per, "scenarios A-D: every KPI of every replication")
    write_csv(D / "scenario_kpis_summary.csv", summ, "scenarios A-D: mean and 95 % CI per KPI")
    write_csv(D / "response_times.csv", resp, "scenarios A-D: every delivered order's response time [min]")
    write_csv(D / "by_requester.csv", req, "scenarios A-D: service per requesting facility")
    write_csv(D / "scenario_specs.csv",
              [{"scenario": k, **{x: y for x, y in v["spec"].items()},
                **{f"expected.{x}": y for x, y in v.get("expected", {}).items()}}
               for k, v in r["scenarios"].items()], "scenario definitions and expected demand")

    s = r["sensitivity"]
    rows = [{"factor": "baseline", "end": "", "kpi": k, "value": v} for k, v in s["baseline"].items()]
    for f, ends in s["factors"].items():
        for e, kp in ends.items():
            rows += [{"factor": f, "end": e, "kpi": k, "value": v} for k, v in kp.items()]
    write_csv(D / "sensitivity.csv", rows, "one-at-a-time sensitivity (scenario A, greedy)")
    write_csv(D / "ops_params.csv", [r["ops"]], "ground-operation parameters used")

    write_network_tables(r)


def write_network_tables(r: dict) -> None:
    L = ["# Product 4 tables", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M} from `out/network/results.json` "
         f"({r['facilities']}; legs `{r['legs']}`). Means over replications with 95 % CI "
         "half-widths. Costs and demand rates are placeholders.", ""]
    sz = r["sizing"]
    dz = r["design"]["min_cost"]
    L += ["## Network design (min cost)", "",
          "| base | aircraft (MILP) | aircraft (sized by simulation) | expected utilisation | opened in realizations |",
          "|---|---|---|---|---|"]
    freq = r["robustness"]["base_frequency"]
    for b in dz["open_bases"]:
        L.append(f"| {b} | {dz['fleet'][b]} | {sz['sized'].get(b, '–')} | "
                 f"{fmt(dz['expected_utilisation'].get(b), '{:.2f}')} | {freq.get(b, 0)}/{r['robustness']['n']} |")
    L += ["", f"Targets met after sizing: **{sz['targets_met']}** "
          f"(emergency p95 ≤ {sz['targets']['emergency_p95_min']:g} min, urgent p95 ≤ "
          f"{sz['targets']['urgent_p95_min']:g} min, on time ≥ {sz['targets']['on_time_share']:.0%}). "
          f"Expected orders per day: {dz['expected_orders_per_day']:.1f}.", ""]
    L += ["## Pareto front (cost vs coverage)", "",
          "| min weighted coverage | aircraft | cost / year | bases |", "|---|---|---|---|"]
    for p in r["pareto"]:
        L.append(f"| {p['eps']:.2f} | {p['aircraft']} | {p['cost']:,.0f} | {', '.join(p['bases'])} |")
    L += ["", "## Scenarios", "",
          "| scenario | dispatcher | on time | emergency p95 [min] | urgent p95 [min] | routine p95 [min] | utilisation | Wh / delivery | orders / day |",
          "|---|---|---|---|---|---|---|---|---|"]

    def m(s, k, f="{:.1f}"):
        v = s.get(k)
        if not v or v.get("n", 0) == 0 or v.get("mean") is None:
            return "–"
        c = v.get("ci95")
        return fmt(v["mean"], f) + (f" ± {fmt(c, f)}" if c is not None and math.isfinite(c) else "")
    for sk, sc in r["scenarios"].items():
        for disp, run in sc["runs"].items():
            s = run["summary"]
            L.append(f"| {sk} {sc['spec']['title'].split(':')[0]} | {disp} | {m(s, 'all.on_time_share', '{:.3f}')} | "
                     f"{m(s, 'emergency.response_p95_min')} | {m(s, 'urgent.response_p95_min')} | "
                     f"{m(s, 'routine.response_p95_min')} | {m(s, 'utilisation_mean', '{:.2f}')} | "
                     f"{m(s, 'energy_wh_per_delivery', '{:.0f}')} | {m(s, 'orders_per_day', '{:.0f}')} |")
    L += ["", "## Sensitivity (scenario A, greedy): on-time share and routine p95", "",
          "| factor | low end: on time | low end: routine p95 [min] | high end: on time | high end: routine p95 [min] |",
          "|---|---|---|---|---|"]
    for f, ends in r["sensitivity"]["factors"].items():
        lo, hi = ends["lo"], ends["hi"]
        L.append(f"| {f} | {fmt(lo['all.on_time_share'], '{:.2f}')} | {fmt(lo['routine.response_p95_min'], '{:.0f}')} | "
                 f"{fmt(hi['all.on_time_share'], '{:.2f}')} | {fmt(hi['routine.response_p95_min'], '{:.0f}')} |")
    if (NET / "data" / "ceiling_sweep.csv").exists():
        rows = list(csv.DictReader((NET / "data" / "ceiling_sweep.csv").open()))
        L += ["", "## Ceiling sweep (hub legs in every table, 2.5 kg, calm)", "",
              "\"Flyable\" = safe, legal, within battery and time; it does not test the ceiling.", "",
              "| ceiling | flyable | flyable within this ceiling | flyable, above 122 m somewhere | mean energy, legs flyable everywhere [Wh] |",
              "|---|---|---|---|---|"]
        for x in rows:
            tag = f"{float(x['ceiling_m']):g} m{' (enforced)' if x['agl_enforced'] == 'True' else ''}"
            L.append(f"| {tag} | {x['flyable']}/{x['legs']} | {x['flyable_within_ceiling']} | "
                     f"{x['flyable_above_122m']} | {float(x['mean_energy_wh_common']):.1f} |")
    (NET / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    FILES.append((NET / "tables.md", "Product 4 tables in Markdown"))


# ── Product 5 ────────────────────────────────────────────────────────────
def export_emulation() -> None:
    r = json.loads((EMU / "results.json").read_text())
    D = EMU / "data"
    n = r.get("nominal", {})
    if n:
        write_csv(D / "nominal_kpis_per_rep.csv", long_rows(n.get("kpis_per_rep", [])),
                  "nominal day, traffic on: every KPI of every realization")
        write_csv(D / "nominal_traffic_per_rep.csv",
                  [{"rep": i, **{k: v for k, v in t.items() if not isinstance(v, (dict, list))}}
                   for i, t in enumerate(n.get("traffic_per_rep", []))],
                  "nominal day: deconfliction and pad metrics per realization")
        write_csv(D / "latency_samples.csv",
                  [{"layer": "engine", "latency_ms": x} for x in n.get("latency_samples_ms", [])]
                  + [{"layer": "summary_http", "latency_ms": n["http_latency_ms"].get(q), "quantile": q}
                     for q in ("p50", "p95", "p99", "max")],
                  "order-intake latency samples (engine) and HTTP quantiles")
    c = r.get("crosscheck", {})
    if c:
        rows = []
        for model, reps in c.get("per_rep", {}).items():
            if model != "identical":
                rows += long_rows(reps, model=model)
        write_csv(D / "crosscheck_per_rep.csv", rows,
                  "Product 4 vs service (traffic off / on): every KPI per realization")
        write_csv(D / "crosscheck_summary.csv",
                  [{"kpi": k, "product4_mean": v["product4"][0], "product4_ci95": v["product4"][1],
                    "traffic_off_mean": v["service_traffic_off"][0],
                    "traffic_on_mean": v["service_traffic_on"][0],
                    "traffic_on_ci95": v["service_traffic_on"][1],
                    "off_within_ci": v["off_within_ci"], "on_ci_overlap": v["on_within_ci"]}
                   for k, v in c["rows"].items()],
                  f"cross-check summary; identical logs with traffic off: "
                  f"{c['identical_logs_traffic_off']}/{c['reps']}")
    p = r.get("peaks", {})
    if p:
        rows, tr = [], []
        for k, v in p["runs"].items():
            rows += long_rows(v.get("kpis_window_per_rep", []), run=k,
                              multiplier=v["multiplier"], dispatcher=v["dispatcher"])
            tr += [{"run": k, "rep": i, **{a: b for a, b in t.items() if not isinstance(b, (dict, list))}}
                   for i, t in enumerate(v.get("traffic_per_rep", []))]
        write_csv(D / "peaks_kpis_per_rep.csv", rows,
                  f"demand peaks: KPIs of orders created in {p['window_s']} s, per realization")
        write_csv(D / "peaks_traffic_per_rep.csv", tr, "demand peaks: traffic metrics per realization")
        write_csv(D / "peaks_summary.csv",
                  [{"run": k, "multiplier": v["multiplier"], "dispatcher": v["dispatcher"],
                    "orders_in_window_mean": v["orders_in_window_mean"],
                    "share_on_time_ge_95pct": v["share_on_time_ge_95pct"],
                    "late_mean": v["late_mean"], "latency_p95_ms": v["latency_ms"]["p95"],
                    **{f"{kk}.mean": vv["mean"] for kk, vv in v["kpis_window"].items()}}
                   for k, v in p["runs"].items()], "demand peaks: summary per run")
    g = r.get("congestion", {})
    if g:
        rows, tr, summ = [], [], []
        for k, v in g["runs"].items():
            sep = {f"sep.{a}": b for a, b in v["separation"].items()}
            rows += long_rows(v.get("kpis_per_rep", []), config=k, scope="day", **sep)
            rows += long_rows(v.get("burst_kpis_per_rep", []), config=k, scope="burst", **sep)
            tr += [{"config": k, "rep": i, **sep,
                    **{a: b for a, b in t.items() if not isinstance(b, (dict, list))}}
                   for i, t in enumerate(v.get("traffic_per_rep", []))]
            summ.append({"config": k, **sep, **v["traffic"]})
        write_csv(D / "congestion_kpis_per_rep.csv", rows,
                  f"congestion: KPIs per realization (scope day / burst: {g['burst']})")
        write_csv(D / "congestion_traffic_per_rep.csv", tr, "congestion: traffic metrics per realization")
        write_csv(D / "congestion_summary.csv", summ, "congestion: mean traffic metrics per configuration")
    f = r.get("failure", {})
    if f:
        rows = []
        for case, reps in f.get("kpis_after_failure_per_rep", {}).items():
            rows += long_rows(reps, case=case)
        write_csv(D / "failure_kpis_per_rep.csv", rows,
                  "aircraft failure at 11:00: KPIs of orders created 11:00-24:00 per realization")
    u = r.get("unknown", {})
    if u.get("rows"):
        write_csv(D / "unknown_pairs.csv", u["rows"],
                  "arbitrary destinations: straight-line estimate vs background optimisation per pair")
    k = r.get("cache", {})
    rows = []
    for lab, v in k.get("runs", {}).items():
        rows += [{"run": lab, "seed": v["seed"], **x} for x in v.get("rows", [])]
    if rows:
        write_csv(D / "cache_pairs.csv", rows, "stored leg vs fresh optimisation per pair")
    s = r.get("synthetic", {})
    if s.get("realization_0"):
        write_csv(D / "synthetic_inputs_r0.csv",
                  [{"key": a, "value": b.get("value") if isinstance(b, dict) else b,
                    "provenance": (b.get("origin") if isinstance(b, dict) else ""),
                    "sources": (" ".join(b.get("sources") or []) if isinstance(b, dict) else "")}
                   for a, b in s["realization_0"]["values"].items()],
                  "emulation inputs drawn for realization 0, with provenance")


def write_manifest() -> None:
    L = ["# Stored results", "",
         f"Written {datetime.now():%Y-%m-%d %H:%M} by `python -m scripts.export_results_data`. "
         "Everything below can be regenerated from the JSON sources without rerunning a "
         "simulation or an optimisation. Figures: `python -m scripts.make_network_figures` "
         "(Product 4) and `python -m scripts.run_emulation_validation --figures-only` "
         "(Product 5); showcase pages: `python -m scripts.build_showcase`.", "",
         "## Sources", "", "| file | sha256 (16) |", "|---|---|"]
    for p in [NET / "results.json", EMU / "results.json",
              *sorted(x for x in NET.glob("leg_table_*.json") if not x.name.endswith("report.json"))]:
        if p.exists():
            L.append(f"| `{p.relative_to(REPO)}` | `{sha(p)}` |")
    L += ["", "Event logs of replication 0 (schema 1.1, `docs/event_schema.md`): "
          "`out/network/logs/*.jsonl`, `out/emulation/logs/*.jsonl`.", "",
          "## Tables", "", "| file | contents |", "|---|---|"]
    listed = {p for p, _ in FILES}
    for p, d in FILES:
        L.append(f"| `{p.relative_to(REPO)}` | {d} |")
    # Tables written by an earlier export (e.g. after --only) stay listed.
    for p in sorted([*NET.glob("data/*.csv"), *EMU.glob("data/*.csv")]):
        if p not in listed:
            L.append(f"| `{p.relative_to(REPO)}` | (from an earlier export) |")
    (REPO / "out" / "DATA.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["network", "emulation"])
    a = ap.parse_args(argv)
    if a.only in (None, "network") and (NET / "results.json").exists():
        export_network()
    if a.only in (None, "emulation") and (EMU / "results.json").exists():
        export_emulation()
    write_manifest()
    for p, d in FILES:
        print(f"  {p.relative_to(REPO)}")
    print(f"{len(FILES)} files; manifest out/DATA.md")


if __name__ == "__main__":
    main()
