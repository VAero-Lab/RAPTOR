"""
Figures for the operations network study (Product 4).

    python -m scripts.make_network_figures              # from out/network/results.json
    python -m scripts.make_network_figures --estimated  # from results_estimated.json

Paper style (serif, thin axes), enlarged for screens and slides — these
are working figures, not manuscript figures. Written to
``out/network/figures/``.

N1 facility map            N2 leg matrix (+ ceiling sweep)
N3 p-median / p-center     N4 network map with robustness
N5 cost-coverage Pareto    O1 response-time distributions
O2 aircraft Gantt (D)      O3 queue / fleet state over a day (A)
O4 fleet sizing            O5 rural reach (B)
O6 surge and backlog (C)   X1 scenario comparison
X2 sensitivity tornado
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402
from matplotlib.patches import Patch                           # noqa: E402

from raptor.network.events import EventLog                     # noqa: E402
from raptor.network.facilities import load_realization         # noqa: E402
from raptor.network.leg_table import LegKey, LegTable          # noqa: E402

OUT = REPO / "out" / "network"
FIG = OUT / "figures"

URG_C = {"emergency": "#C62828", "urgent": "#EF6C00", "routine": "#1565C0"}
STATE_C = {"idle": "#ECEFF1", "preparing": "#90CAF9", "waiting": "#FFE082",
           "flying": "#1565C0", "holding": "#AD1457", "servicing": "#43A047",
           "swapping": "#8D6E63", "charging": "#BDBDBD", "maintenance": "#212121"}
LEVEL_C = {1: "#2E7D32", 2: "#1565C0", 3: "#6A1B9A"}
DISP_HATCH = {"greedy": "", "batching": "//"}
TARGET_MIN = {"emergency": 30, "urgent": 60, "routine": 240}
BBOX = (-0.42, 0.10, -78.75, -78.28)        # lat0, lat1, lon0, lon1


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 13,
        "axes.linewidth": 0.7, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "legend.fontsize": 10, "legend.framealpha": 0.92,
        "figure.dpi": 110, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=160)
    plt.close(fig)
    print(f"  {name}")


def short(fid: str, by=None) -> str:
    if by and fid in by:
        n = by[fid].name
        for a, b in (("Hospital ", "H. "), ("Centro de Salud ", "CS "),
                     ("Subcentro de Salud ", "SCS "), ("Clínica ", "Cl. ")):
            n = n.replace(a, b)
        return n if len(n) <= 26 else n[:25] + "…"
    return fid


# ── map helpers ───────────────────────────────────────────────────────
_DEM = _AIR = None


def dem_air():
    global _DEM, _AIR
    if _DEM is None:
        from raptor.dem import DEMInterface, find_dem
        from raptor.airspace import build_airspace
        _DEM = DEMInterface(find_dem())
        _AIR = build_airspace(_DEM)
    return _DEM, _AIR


def basemap(ax, zones=True):
    from raptor.viz_corridor import terrain_backdrop, _draw_zones
    dem, air = dem_air()
    bb = (max(BBOX[0], dem.metadata.lat_min), min(BBOX[1], dem.metadata.lat_max),
          max(BBOX[2], dem.metadata.lon_min), min(BBOX[3], dem.metadata.lon_max))
    terrain_backdrop(ax, dem, bb, colour=False, alpha=0.9)
    if zones:
        try:
            _draw_zones(ax, air, bb, zorder=2)
        except Exception:                                     # pragma: no cover
            pass
    ax.set_xlim(bb[2], bb[3]); ax.set_ylim(bb[0], bb[1])
    ax.set_aspect(1.0 / math.cos(math.radians(-0.2)))
    ax.set_xlabel("Longitude [°]"); ax.set_ylabel("Latitude [°]")
    return bb


# ═══════════════════════════════════════════════════════════════════════
# NETWORK
# ═══════════════════════════════════════════════════════════════════════

def fig_n1(fac):
    fig, ax = plt.subplots(figsize=(10, 11))
    basemap(ax)
    for f in fac:
        if not f.in_dem:
            continue
        lvl = f.care_level or 1
        synthetic = f.provenance.get("typology") and f.provenance["typology"].origin == "synthetic"
        mk = {1: "o", 2: "s", 3: "D"}[lvl]
        ax.scatter(f.lon, f.lat, s=40 + 30 * lvl, marker=mk,
                   facecolor="white" if synthetic else LEVEL_C[lvl],
                   edgecolor=LEVEL_C[lvl], lw=1.6, zorder=5)
        if f.can_host_base:
            ax.scatter(f.lon, f.lat, s=260 + 30 * lvl, marker="o", facecolor="none",
                       edgecolor="#212121", lw=0.9, ls="--", zorder=4)
    h = [Line2D([], [], marker=m, ls="", color=LEVEL_C[l], ms=9, label=t)
         for l, m, t in ((1, "o", "Level I (health centre)"),
                         (2, "s", "Level II (general hospital)"),
                         (3, "D", "Level III (specialty hospital)"))]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec="#555", ms=9,
                 label="typology synthetic (hollow)"),
          Line2D([], [], marker="o", ls="", mfc="none", mec="#212121", ms=15,
                 label="can host a base (ring)")]
    ax.legend(handles=h, loc="lower left")
    ax.set_title("N1  Health facilities of the Quito Metropolitan District\n"
                 "care level, base capability and attribute provenance", loc="left")
    save(fig, "N1_facilities")


def fig_n2(legs: LegTable, fac, by):
    design = max(legs.payload_classes)
    ids = [f.id for f in fac if f.in_dem]
    # order: hospitals first (by level), then centres, west-to-east
    ids.sort(key=lambda i: (-(by[i].care_level or 1), by[i].lon))
    n = len(ids)
    E = np.full((n, n), np.nan); F = np.zeros((n, n), int)
    for a, i in enumerate(ids):
        for b, j in enumerate(ids):
            if i == j:
                continue
            e = legs.get(LegKey(i, j, design, legs.vehicle_id, "calm", legs.ceiling_m))
            if e is None:
                continue
            F[a, b] = 1 if e.feasible else (2 if e.source == "screened_out" else 3)
            if e.feasible:
                E[a, b] = e.energy_wh
    sweep = sorted(OUT.glob("leg_table_*_*.json"))
    sweep = [p for p in sweep if not p.name.endswith(".report.json")]
    has_sweep = len(sweep) > 1
    fig = plt.figure(figsize=(17 if has_sweep else 12.5, 11))
    gs = fig.add_gridspec(1, 2 if has_sweep else 1,
                          width_ratios=[2.2, 1] if has_sweep else [1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(E, cmap="viridis", interpolation="nearest")
    for code, col, lab in ((2, "#BDBDBD", "screened out (range)"),
                           (3, "#C62828", "unsafe / blocked / reserve")):
        yy, xx = np.where(F == code)
        ax.scatter(xx, yy, marker="s", s=22, color=col, label=lab)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    lbl = [short(i, by) for i in ids]
    ax.set_xticklabels(lbl, rotation=90, fontsize=7); ax.set_yticklabels(lbl, fontsize=7)
    ax.set_xlabel("to"); ax.set_ylabel("from")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(f"leg energy at {design:g} kg, calm [Wh]")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2, fontsize=9, borderaxespad=0)
    feas = (F == 1).sum(); tot = (F > 0).sum()
    ax.set_title(f"N2  Leg table: {feas}/{tot} legs flyable "
                 f"({legs.vehicle_id}, ceiling {legs.ceiling_m:g} m "
                 f"{'enforced' if legs.meta.get('agl_enforced') else 'relaxed'})",
                 loc="left", pad=44)
    if has_sweep:
        ax2 = fig.add_subplot(gs[1])
        rows = []
        tabs = [LegTable.load(p) for p in sweep]

        def top(t):
            out = {}
            for k, e in t.entries.items():
                K = LegKey.parse(k)
                if K.payload_kg == max(t.payload_classes) and K.wind_case == "calm":
                    out[(K.from_id, K.to_id)] = e
            return out
        tops = [top(t) for t in tabs]
        # Same pairs in every table (the sweep tables cover the hub legs only).
        common = set.intersection(*[set(x) for x in tops])
        # Energy is compared on the legs flyable at every ceiling, so the line
        # measures the ceiling, not a change in which legs are counted.
        everywhere = [k for k in common if all(x[k].feasible for x in tops)]
        for t, ent in zip(tabs, tops):
            en = [ent[k].energy_wh for k in everywhere]
            ent = [ent[k] for k in common]
            # "feasible" does not test the ceiling: waiver_m is the largest
            # excess over 122 m AGL, and a leg may exceed its own ceiling
            # where terrain falls away faster than the aircraft can descend.
            rows.append((t.ceiling_m, bool(t.meta.get("agl_enforced")),
                         np.mean([e.feasible for e in ent]),
                         np.mean([e.feasible and e.waiver_m <= t.ceiling_m - 122.0 + 0.5
                                  for e in ent]),
                         np.mean([e.feasible and e.waiver_m > 0 for e in ent]),
                         float(np.mean(en))))
        rows.sort()
        x = [f"{c:g}{' (enf.)' if en else ''}" for c, en, *_ in rows]
        ax2.bar(np.arange(len(rows)) - 0.27, [r[2] for r in rows], 0.27, label="flyable", color="#1565C0")
        ax2.bar(np.arange(len(rows)), [r[3] for r in rows], 0.27,
                label="flyable within this ceiling", color="#2E7D32")
        ax2.bar(np.arange(len(rows)) + 0.27, [r[4] for r in rows], 0.27, label="flyable, above 122 m AGL somewhere", color="#EF6C00")
        ax2.set_xticks(range(len(rows))); ax2.set_xticklabels(x)
        ax2.set_xlabel("AGL ceiling [m]"); ax2.set_ylabel("share of legs")
        ax2.set_ylim(0, 1.3); ax2.legend(loc="upper left", fontsize=9)
        a3 = ax2.twinx(); a3.spines["right"].set_visible(True)
        a3.plot(range(len(rows)), [r[5] for r in rows], "k-o", label="mean energy")
        lo = min(r[5] for r in rows)
        a3.set_ylim(0.8 * lo, 1.1 * max(r[5] for r in rows))
        a3.set_ylabel(f"mean energy, {len(everywhere)} legs flyable at every ceiling [Wh]")
        ax2.set_title(f"Ceiling sweep ({len(common)} legs from the 5 largest hubs)", loc="left")
    save(fig, "N2_leg_matrix")


def fig_n3(res):
    pm, pc = res.get("p_median", []), res.get("p_center", [])
    if not pm:
        return
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    p = [r["p"] for r in pm]
    for u in ("emergency", "urgent", "routine"):
        axs[0].plot(p, [r.get(f"coverage_{u}", np.nan) for r in pm], "-o",
                    color=URG_C[u], label=f"{u} (p-median)")
        if pc:
            axs[0].plot([r["p"] for r in pc], [r.get(f"coverage_{u}", np.nan) for r in pc],
                        "--s", color=URG_C[u], alpha=0.6, label=f"{u} (p-center)")
    axs[0].set_xlabel("number of bases p"); axs[0].set_ylabel("expected demand covered within target")
    axs[0].set_ylim(0, 1.05); axs[0].legend(ncol=2, fontsize=9)
    axs[0].set_title("N3a  Coverage vs number of bases", loc="left")
    axs[1].bar(p, [r["aircraft"] for r in pm], color="#90A4AE", label="aircraft (MILP)")
    axs[1].set_xlabel("number of bases p"); axs[1].set_ylabel("aircraft")
    a2 = axs[1].twinx(); a2.spines["right"].set_visible(True)
    a2.plot(p, [r["energy_wh_per_day"] / 1000 for r in pm], "k-o", label="energy")
    a2.set_ylabel("expected energy [kWh/day]")
    axs[1].legend(loc="upper left"); a2.legend(loc="upper right")
    axs[1].set_title("N3b  Fleet and energy vs number of bases (p-median)", loc="left")
    save(fig, "N3_p_sweep")


def fig_n4(res, fac, by, legs):
    d = res["design"]["sized"]
    rob = res.get("robustness", {})
    freq, nrob = rob.get("base_frequency", {}), max(rob.get("n", 1), 1)
    fig, ax = plt.subplots(figsize=(11, 12))
    basemap(ax)
    design = max(legs.payload_classes) if legs else None
    cols = plt.cm.tab10.colors
    bcol = {b: cols[k % 10] for k, b in enumerate(d["open_bases"])}
    for fid, b in d["assignment"].items():
        if fid == b or fid not in by:
            continue
        g = legs.geometry(f"{b}>{fid}@{legs.vehicle_id}/{legs.ceiling_m:g}") if legs else None
        if g is not None and g.waypoints:
            w = np.asarray([r[:5] for r in g.waypoints], float)
            ax.plot(w[:, 1], w[:, 0], color=bcol[b], lw=1.3, alpha=0.85, zorder=3)
        else:
            ax.plot([by[b].lon, by[fid].lon], [by[b].lat, by[fid].lat],
                    color=bcol[b], lw=1.0, ls=":", zorder=3)
        ax.scatter(by[fid].lon, by[fid].lat, s=45, color=bcol[b], edgecolor="k", lw=0.5, zorder=5)
    for cid, k in freq.items():
        if cid in by and cid not in d["open_bases"]:
            ax.scatter(by[cid].lon, by[cid].lat, s=500 * k / nrob, facecolor="none",
                       edgecolor="#555", lw=1.2, ls="--", zorder=4)
    for b in d["open_bases"]:
        f = by[b]
        ax.scatter(f.lon, f.lat, s=180 + 60 * d["fleet"][b], marker="*", color=bcol[b],
                   edgecolor="k", lw=1.0, zorder=6)
        ax.annotate(f"{short(b, by)}\n{d['fleet'][b]} aircraft · chosen in "
                    f"{freq.get(b, 0)}/{nrob} realizations",
                    (f.lon, f.lat), xytext=(10, 10), textcoords="offset points",
                    fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=bcol[b], alpha=0.9),
                    zorder=7)
    unc = len(res["design"].get("uncoverable_items", []))
    ax.set_title(f"N4  Sized network: {len(d['open_bases'])} bases, "
                 f"{sum(d['fleet'].values())} aircraft; lines = optimised legs\n"
                 f"dashed rings: other bases chosen across synthetic realizations; "
                 f"{unc} demand items uncoverable", loc="left")
    save(fig, "N4_network")


def fig_n5(res):
    P = res.get("pareto", [])
    if not P:
        return
    fig, ax = plt.subplots(figsize=(10, 6.5))
    cost = [p["cost"] / 1000 for p in P]
    cov = [p.get("weighted_coverage", p["eps"]) for p in P]
    sc = ax.scatter(cov, cost, c=[p["energy_wh_per_day"] / 1000 for p in P],
                    s=[60 + 25 * p["aircraft"] for p in P], cmap="viridis",
                    edgecolor="k", zorder=3)
    ax.plot(cov, cost, "k-", lw=0.8, zorder=2)
    for p in P:
        ax.annotate(f"{len(p['bases'])}B/{p['aircraft']}A (ε={p['eps']:g})",
                    (p.get("weighted_coverage", p["eps"]), p["cost"] / 1000),
                    xytext=(6, -14), textcoords="offset points", fontsize=9)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("expected energy [kWh/day]")
    ax.set_xlabel("urgency-weighted share of demand served within target (MILP solution)")
    ax.set_ylabel("annualised cost [k USD, placeholder]")
    ax.set_title("N5  Cost-coverage Pareto front (B = bases, A = aircraft)", loc="left")
    save(fig, "N5_pareto")


# ═══════════════════════════════════════════════════════════════════════
# OPERATIONS
# ═══════════════════════════════════════════════════════════════════════

def _runs(res):
    for key, sc in res.get("scenarios", {}).items():
        for disp, run in sc["runs"].items():
            yield key, disp, sc, run


def fig_o1(res):
    runs = list(_runs(res))
    if not runs:
        return
    fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
    for ax, u in zip(axs, ("emergency", "urgent", "routine")):
        for k, (key, disp, sc, run) in enumerate(runs):
            x = np.sort(run["response_min"].get(u, []))
            if len(x) < 2:
                continue
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post",
                    lw=1.8, ls="-" if disp == "greedy" else "--",
                    color=plt.cm.tab10(ord(key) - 65), label=f"{key} {disp}")
        ax.axvline(TARGET_MIN[u], color=URG_C[u], lw=1.2, ls=":")
        ax.text(TARGET_MIN[u], 0.02, f" target {TARGET_MIN[u]} min", color=URG_C[u])
        ax.set_xscale("log"); ax.set_ylim(0, 1.02)
        ax.set_xlabel("response time [min], creation to delivery")
        ax.set_title(f"O1  {u}", loc="left", color=URG_C[u])
    axs[0].set_ylabel("share of delivered orders (ECDF)")
    axs[-1].legend(loc="lower right")
    save(fig, "O1_response_ecdf")


def _state_segments(log: EventLog):
    seg, last = {}, {}
    t_end = log.meta.get("t_end", max(e.t for e in log))
    for e in sorted((e for e in log if e.aircraft_id and "state" in e.data), key=lambda e: e.t):
        a = e.aircraft_id
        if a in last:
            seg.setdefault(a, []).append((last[a][0], e.t, last[a][1]))
        last[a] = (e.t, e.data["state"])
    for a, (t0, s) in last.items():
        seg.setdefault(a, []).append((t0, t_end, s))
    return seg


def fig_o2(res):
    p = OUT / "logs" / "D_greedy.jsonl"
    if not p.exists():
        return
    log = EventLog.load(p)
    seg = _state_segments(log)
    ac = sorted(seg)
    fig, ax = plt.subplots(figsize=(18, 0.42 * len(ac) + 2.5))
    for y, a in enumerate(ac):
        for t0, t1, s in seg[a]:
            if s != "idle" and t1 > t0:
                ax.barh(y, (t1 - t0) / 3600, left=t0 / 3600, height=0.75,
                        color=STATE_C.get(s, "#999"), lw=0)
    fw = res["scenarios"]["D"]["spec"]
    ax.axvspan(10, 16, color="#C62828", alpha=0.08)
    ax.text(10.1, len(ac) - 0.3, "incident window", color="#C62828")
    for e in log.of_type("delivered"):
        if e.data.get("urgency") == "emergency":
            y = ac.index(e.aircraft_id)
            ax.plot(e.t / 3600, y, marker="v", color="#C62828", ms=6,
                    mec="k" if e.data.get("on_time") else "#C62828",
                    mfc="#C62828" if e.data.get("on_time") else "white")
    ax.set_yticks(range(len(ac))); ax.set_yticklabels(ac, fontsize=9)
    ax.set_xlabel("time of day [h]"); ax.set_xlim(0, 24)
    h = [Patch(color=c, label=s) for s, c in STATE_C.items() if s != "idle"]
    h.append(Line2D([], [], marker="v", ls="", color="#C62828", label="emergency delivered"))
    ax.legend(handles=h, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.set_title(f"O2  Aircraft activity, scenario D (greedy, replication 0): "
                 f"{fw['title']}", loc="left")
    save(fig, "O2_gantt_D")


def fig_o3(res):
    p = OUT / "logs" / "A_greedy.jsonl"
    if not p.exists():
        return
    log = EventLog.load(p)
    t = np.arange(0, 24 * 3600, 300)
    created = np.array(sorted(e.t for e in log.of_type("order_created")))
    first_assign = {}
    for e in log.of_type("order_assigned", "order_failed"):
        first_assign.setdefault(e.order_id, e.t)
    assigned = np.array(sorted(first_assign.values()))
    queue = np.searchsorted(created, t, "right") - np.searchsorted(assigned, t, "right")
    seg = _state_segments(log)
    from raptor.network.kpis import ACTIVE
    busy = np.zeros_like(t, float); chg = np.zeros_like(t, float)
    for a, ss in seg.items():
        for t0, t1, s in ss:
            m = (t >= t0) & (t < t1)
            if s in ACTIVE:
                busy[m] += 1
            elif s in ("swapping", "charging"):
                chg[m] += 1
    fig, axs = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    axs[0].fill_between(t / 3600, queue, step="post", color="#1565C0", alpha=0.35)
    axs[0].step(t / 3600, queue, where="post", color="#1565C0")
    axs[0].set_ylabel("orders waiting for an aircraft")
    axs[0].set_title("O3  Scenario A (greedy, replication 0): queue and fleet state", loc="left")
    axs[1].stackplot(t / 3600, busy, chg, colors=["#1565C0", "#BDBDBD"],
                     labels=["active (preparing, flying, servicing...)", "battery swap / charge"])
    axs[1].axhline(len(seg), color="k", lw=0.8, ls="--")
    axs[1].text(0.2, len(seg) + 0.2, f"fleet = {len(seg)}")
    axs[1].set_ylabel("aircraft"); axs[1].set_xlabel("time of day [h]")
    axs[1].legend(loc="upper right"); axs[1].set_xlim(0, 24)
    save(fig, "O3_queue_fleet_A")


def fig_o4(res):
    h = res.get("sizing", {}).get("history", [])
    if not h:
        return
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(h))
    for key, lab, c, tgt in (("emergency.response_p95_min", "emergency p95", URG_C["emergency"], 30),
                             ("urgent.response_p95_min", "urgent p95", URG_C["urgent"], 60),
                             ("routine.response_p95_min", "routine p95", URG_C["routine"], None)):
        y = [hh["kpis"].get(key, {}).get("mean", np.nan) if isinstance(hh["kpis"].get(key), dict)
             else np.nan for hh in h]
        ax.plot(x, y, "-o", color=c, label=lab)
        if tgt:
            ax.axhline(tgt, color=c, ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{sum(hh['fleet'].values())}\n{'met' if hh['ok'] else 'not met'}" for hh in h])
    ax.set_xlabel("evaluation: total aircraft, targets met")
    ax.set_ylabel("response time p95 [min] (mean over replications)")
    ax.legend()
    ax.set_title(f"O4  Fleet sizing by simulation: {res['sizing']['initial']} → "
                 f"{res['sizing']['sized']}", loc="left", fontsize=11)
    save(fig, "O4_fleet_sizing")


def fig_o5(res, fac, by):
    B = res.get("scenarios", {}).get("B")
    if not B:
        return
    run = next(iter(B["runs"].values()))
    br = run["by_requester"]
    d = res["design"]["sized"]
    fig, ax = plt.subplots(figsize=(11, 12))
    basemap(ax)
    for b in d["open_bases"]:
        ax.scatter(by[b].lon, by[b].lat, marker="*", s=420, color="k", zorder=6)
    cmap = plt.cm.RdYlGn
    for fid, s in br.items():
        if fid not in by:
            continue
        f = by[fid]
        if s["delivered_share"] == 0:
            ax.scatter(f.lon, f.lat, marker="X", s=260, color="#C62828", edgecolor="k", zorder=7)
            txt = "not reachable"
        else:
            ax.scatter(f.lon, f.lat, s=260, c=[s["on_time_share"]], cmap=cmap, vmin=0, vmax=1,
                       edgecolor="k", zorder=7)
            txt = f"p95 {s['response_p95_min']:.0f} min · {s['on_time_share']:.0%} on time"
        ax.annotate(f"{short(fid, by)}\n{txt}", (f.lon, f.lat), xytext=(9, -4),
                    textcoords="offset points", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85), zorder=8)
    for fid in B.get("rural_facilities", []):
        if fid in by and fid not in br and not by[fid].in_dem:
            ax.annotate(f"{short(fid, by)} (outside DEM)", (by[fid].lon, by[fid].lat), fontsize=8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=ax, fraction=0.03).set_label("blood / kit orders delivered on time")
    n = sum(s["orders"] for s in br.values())
    ax.set_title(f"O5  Scenario B: rural emergencies ({n} orders over "
                 f"{B['spec']['replications']} days)\nstars = bases; X = no feasible mission", loc="left")
    save(fig, "O5_rural_reach_B")


def fig_o6(res):
    C = res.get("scenarios", {}).get("C")
    if not C:
        return
    run = next(iter(C["runs"].values()))
    hrs = np.arange(len(run["created_hourly"]))
    fig, ax = plt.subplots(figsize=(17, 6))
    ax.bar(hrs, run["created_hourly"], width=1.0, color="#90CAF9", label="orders created per hour")
    ax.plot(hrs, run["backlog_hourly"], color="#C62828", lw=2, label="orders waiting (backlog)")
    for t0, t1 in run.get("no_fly_windows_rep0", []):
        ax.axvspan(t0 / 3600, t1 / 3600, color="#424242", alpha=0.18)
    ax.axvspan(24, 120, color="#EF6C00", alpha=0.05)
    ax.text(25, ax.get_ylim()[1] * 0.92, "respiratory surge ×1.8 (ramp over day 2)", color="#EF6C00")
    ax.set_xticks(np.arange(0, len(hrs) + 1, 24))
    ax.set_xticklabels([f"day {d + 1}" for d in range(len(hrs) // 24 + 1)])
    ax.set_ylabel("orders (mean over replications)")
    h, l = ax.get_legend_handles_labels()
    h.append(Patch(color="#424242", alpha=0.3)); l.append("storm no-fly window (replication 0)")
    ax.legend(h, l, loc="upper left")
    ax.set_title("O6  Scenario C: a week of respiratory surge under afternoon storms", loc="left")
    save(fig, "O6_surge_backlog_C")


# ═══════════════════════════════════════════════════════════════════════
# CROSS-SCENARIO
# ═══════════════════════════════════════════════════════════════════════

def fig_x1(res):
    runs = list(_runs(res))
    if not runs:
        return
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    lab = [f"{k}\n{d}" for k, d, *_ in runs]
    x = np.arange(len(runs))
    for j, u in enumerate(("emergency", "urgent", "routine")):
        m = [r["summary"].get(f"{u}.on_time_share", {}).get("mean") for *_, r in runs]
        c = [r["summary"].get(f"{u}.on_time_share", {}).get("ci95") for *_, r in runs]
        m = [np.nan if v is None else v for v in m]
        c = [0 if v is None or not np.isfinite(v) else v for v in c]
        axs[0].bar(x + (j - 1) * 0.27, m, 0.27, yerr=c, color=URG_C[u], label=u, capsize=2)
    axs[0].set_xticks(x); axs[0].set_xticklabels(lab); axs[0].set_ylim(0, 1.05)
    axs[0].set_ylabel("share delivered on time (95 % CI)"); axs[0].legend(loc="lower left")
    axs[0].set_title("X1a  Service", loc="left")
    for ax, key, yl, ttl in ((axs[1], "utilisation_mean", "mean aircraft utilisation", "X1b  Fleet"),
                             (axs[2], "energy_wh_per_delivery", "energy per delivery [Wh]", "X1c  Energy")):
        m = [r["summary"].get(key, {}).get("mean", np.nan) for *_, r in runs]
        c = [r["summary"].get(key, {}).get("ci95", 0) or 0 for *_, r in runs]
        ax.bar(x, m, 0.6, yerr=c, capsize=3,
               color=[plt.cm.tab10(ord(k) - 65) for k, *_ in runs],
               hatch=None, edgecolor="k")
        for xi, (k, d, *_) in zip(x, runs):
            if d == "batching":
                ax.bar(xi, m[xi], 0.6, fill=False, hatch="//", edgecolor="k")
        ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel(yl); ax.set_title(ttl, loc="left")
    save(fig, "X1_scenario_comparison")


def fig_x2(res):
    S = res.get("sensitivity")
    if not S:
        return
    base = S["baseline"]
    metrics = (("routine.response_p95_min", "routine p95 [min]"),
               ("emergency.response_p95_min", "emergency p95 [min]"),
               ("utilisation_mean", "utilisation"))
    fig, axs = plt.subplots(1, len(metrics), figsize=(19, 6), sharey=True)
    names = list(S["factors"])
    for ax, (m, lab) in zip(axs, metrics):
        b = base.get(m)
        if b is None:
            continue
        lo = [(S["factors"][n]["lo"].get(m) or b) - b for n in names]
        hi = [(S["factors"][n]["hi"].get(m) or b) - b for n in names]
        order = np.argsort([max(abs(a), abs(c)) for a, c in zip(lo, hi)])
        y = np.arange(len(names))
        ax.barh(y, [lo[i] for i in order], color="#90CAF9", label="first setting")
        ax.barh(y, [hi[i] for i in order], color="#EF6C00", alpha=0.75, label="second setting")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels([names[i] for i in order])
        ax.set_xlabel(f"change in {lab} (baseline {b:.3g})")
    axs[0].legend(loc="lower right")
    axs[0].set_title("X2  One-at-a-time sensitivity (baseline demand, greedy)", loc="left")
    save(fig, "X2_tornado")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--estimated", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args(argv)
    style()
    res = json.loads((OUT / ("results_estimated.json" if args.estimated
                             else "results.json")).read_text())
    fac, _ = load_realization(0)
    by = {f.id: f for f in fac}
    legs = None
    lp = REPO / res["legs"] if not res["legs"].startswith("estimated") else None
    if lp and lp.exists():
        legs = LegTable.load(lp)
    jobs = {"N1": lambda: fig_n1(fac),
            "N2": lambda: legs and fig_n2(legs, fac, by),
            "N3": lambda: fig_n3(res),
            "N4": lambda: fig_n4(res, fac, by, legs),
            "N5": lambda: fig_n5(res),
            "O1": lambda: fig_o1(res), "O2": lambda: fig_o2(res),
            "O3": lambda: fig_o3(res), "O4": lambda: fig_o4(res),
            "O5": lambda: fig_o5(res, fac, by), "O6": lambda: fig_o6(res),
            "X1": lambda: fig_x1(res), "X2": lambda: fig_x2(res)}
    for k, f in jobs.items():
        if args.only and k not in args.only:
            continue
        f()
    print(f"figures in {FIG.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
