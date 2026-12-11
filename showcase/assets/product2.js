/* Product 2 showcase: live emulation service. Data: window.P2 (data/p2.js). */
(function () {
  "use strict";
  const D = window.P2, RC = window.RC, $ = (id) => document.getElementById(id);
  const pct = (v) => (v === null || v === undefined ? "–" : (100 * v).toFixed(0) + " %");
  const f1 = (v) => (v === null || v === undefined ? "–" : (+v).toFixed(1));
  const mci = (a, f) => (!a || a[0] === null ? "–" : f(a[0]) + (a[1] !== null && a[1] > 0 ? ` ± ${f(a[1])}` : ""));
  const KPI_NAMES = {
    "emergency.response_p95_min": "emergency p95 [min]", "urgent.response_p95_min": "urgent p95 [min]",
    "routine.response_p95_min": "routine p95 [min]", "all.on_time_share": "on-time share",
    "utilisation_mean": "utilisation", "energy_wh_per_delivery": "energy per delivery [Wh]", "queue_mean": "mean queue",
  };

  function header() {
    $("built").textContent = `Built ${D.built} from stored results · ${D.meta.reps || "?"} synthetic realizations · leg table ${D.meta.leg_table || ""}`;
    const n = D.nominal || {}, t = n.traffic || {};
    RC.tiles($("tiles"), [
      n.http ? { value: `${n.http.p95.toFixed(2)} ms`, label: "order intake, HTTP p95", note: `engine p95 ${n.engine.p95.toFixed(2)} ms · target 200 ms` } : null,
      D.crosscheck ? { value: `${D.crosscheck.identical} / ${D.crosscheck.reps}`, label: "identical to Product 1 with traffic off", note: "event logs compared line by line" } : null,
      D.determinism ? { value: D.determinism.identical ? "identical" : "differs", label: "same seed, run twice", note: `${D.determinism.events.toLocaleString()} events` } : null,
      n.traffic ? { value: String(Math.round(t.holds)), label: "departures held per day (nominal)", note: `${(t.delay_s_total / 60).toFixed(0)} min of deconfliction delay per day` } : null,
      n.traffic && t.reserve_priority_landings !== undefined && t.reserve_priority_landings !== null ? { value: t.reserve_priority_landings.toFixed(1), label: "priority landings per day", note: `to protect the 15 % reserve · lowest landing SOC ${(100 * (t.min_landing_soc ?? 0)).toFixed(1)} %` } : null,
      D.unknown ? { value: `${D.unknown.optimised} / ${D.unknown.pairs}`, label: "new legs optimised in the background", note: `${D.unknown.wall_s} s for ${D.unknown.pairs} legs; answer p95 ${D.unknown.answer_p95_ms} ms` } : null,
    ].filter(Boolean));
  }

  function latency() {
    const n = D.nominal; if (!n) return;
    RC.line($("latency"), {
      title: "How fast is an order answered?",
      subtitle: `engine time per order through create_order, nominal day, ${n.reps} realizations`,
      series: [{ name: "engine", step: true, points: n.latency_ecdf }],
      x: { label: "latency [ms]", min: 0, max: (n.latency_ecdf.find((p) => p[1] >= 0.995) || [n.engine.p99])[0] * 1.3, fmt: (v) => v.toFixed(2) },
      y: { label: "share of orders", min: 0, max: 1, fmt: (v) => (100 * v).toFixed(0) + " %" },
      directLabels: false, thinTable: 6,
      note: `Axis cut at the 99.5th percentile; slowest order ${n.engine.max.toFixed(1)} ms. HTTP round trip (FastAPI test client): p50 ${n.http.p50.toFixed(2)}, p95 ${n.http.p95.toFixed(2)}, p99 ${n.http.p99.toFixed(2)} ms. The 200 ms target is two orders of magnitude away.`,
    });
  }

  function crosscheck() {
    const C = D.crosscheck; if (!C) return;
    const rows = C.rows.map((r) => {
      const ch = r.p1[0] ? (100 * (r.on[0] - r.p1[0])) / r.p1[0] : null;
      return [KPI_NAMES[r.kpi] || r.kpi, mci(r.p1, f1x(r.kpi)), mci(r.off, f1x(r.kpi)), mci(r.on, f1x(r.kpi)),
              ch === null ? "–" : (ch >= 0 ? "+" : "") + ch.toFixed(0) + " %", r.overlap ? "yes" : "no"];
    });
    RC.table($("crosscheck"), ["KPI", "Product 1", "service, traffic off", "service, traffic on", "traffic on vs Product 1", "CIs overlap"], rows,
      { title: "Same simulator, driven live", note: `Traffic off: identical event logs in ${C.identical} of ${C.reps} realizations. Traffic on: 4D deconfliction delays departures and holds aircraft on pads, so response times and energy rise. Quote the two as different models.` });
    const sel = C.rows.filter((r) => /p95/.test(r.kpi));
    RC.bars($("crosscheck-bars"), {
      title: "What deconfliction costs", subtitle: "p95 response time, Product 1 vs the service with traffic on",
      categories: sel.map((r) => (KPI_NAMES[r.kpi] || r.kpi).replace(" p95 [min]", "")), categoryLabel: "urgency",
      series: [{ name: "Product 1 (no traffic management)", values: sel.map((r) => r.p1[0]), err: sel.map((r) => r.p1[1]) },
               { name: "service, 4D deconfliction", values: sel.map((r) => r.on[0]), err: sel.map((r) => r.on[1]) }],
      y: { label: "p95 [min]", min: 0, fmt: (v) => v.toFixed(0) },
    });
  }
  function f1x(k) { return /share|utilisation/.test(k) ? (v) => v.toFixed(3) : /energy/.test(k) ? (v) => v.toFixed(0) : (v) => v.toFixed(1); }

  function peaks() {
    const P = D.peaks; if (!P) return;
    const disp = ["greedy", "batching"];
    const by = (d) => P.filter((p) => p.dispatcher === d).sort((a, b) => a.mult - b.mult);
    const mults = [...new Set(P.map((p) => p.mult))].sort((a, b) => a - b);
    const common = { x: { label: "demand multiplier, 10:00–14:00", ticks: mults, fmt: (v) => "×" + v } };
    RC.line($("peaks-ontime"), Object.assign({
      title: "When does the fleet saturate?", subtitle: "on-time share of orders created in the surge window",
      series: disp.map((d) => ({ name: d, markers: true, points: by(d).map((p) => [p.mult, p.on_time[0]]) })),
      y: { label: "on-time share", min: 0, max: 1.05, fmt: (v) => (100 * v).toFixed(0) + " %" },
      directLabels: false,
      table: { columns: ["surge", "dispatcher", "orders in window", "on time", "emergency p95", "routine p95", "latency p95 [ms]", "realizations ≥ 95 % on time"],
               rows: P.map((p) => ["×" + p.mult, p.dispatcher, String(p.orders), mci(p.on_time, (v) => v.toFixed(3)), mci(p.emergency, f1), mci(p.routine, (v) => v.toFixed(0)), p.latency_p95.toFixed(2), pct(p.share_ok)]) },
    }, common));
    RC.line($("peaks-emergency"), Object.assign({
      title: "Emergencies hold; routine work queues", subtitle: "p95 response time in the surge window",
      series: [
        ...disp.map((d) => ({ name: `emergency, ${d}`, markers: true, points: by(d).map((p) => [p.mult, p.emergency[0]]) })),
      ],
      y: { label: "emergency p95 [min]", min: 0, fmt: (v) => v.toFixed(0) },
      refs: [{ axis: "y", v: 30, label: "30 min target" }],
      directLabels: false,
      note: "Routine p95 over the same window: " + disp.map((d) => `${d} ` + by(d).map((p) => `×${p.mult} ${p.routine[0] === null ? "–" : p.routine[0].toFixed(0)}`).join(", ")).join("; ") + " min.",
    }, common));
  }

  function congestion() {
    const G = D.congestion; if (!G) return;
    const rows = G.rows;
    const lab = (r) => `${r.h} m / ${r.v} m / ${r.b} s`;
    const cats = [...new Set(rows.map(lab))];
    const strat = ["delay_first", "altitude_first"];
    const val = (s, key) => cats.map((c) => { const r = rows.find((x) => lab(x) === c && x.strategy === s); return r ? r[key] : null; });
    RC.bars($("cong-held"), {
      title: "How many departures are held?", subtitle: "nominal day + emergency burst + background traffic; separation H / V / time buffer",
      categories: cats.map((c) => c.replace(" / ", "\n").replace(" / ", " · ")), categoryLabel: "separation",
      series: strat.map((s) => ({ name: s.replace("_", " "), values: val(s, "held") })),
      y: { label: "share of departures held", min: 0, fmt: (v) => (100 * v).toFixed(0) + " %" }, xLabelSpace: 64,
      note: "Altitude-first offers a ±20 m cruise layer before delaying; delay-first delays (up to 600 s) before changing layer.",
    });
    RC.bars($("cong-delay"), {
      title: "Mean delay per flight", categories: cats.map((c) => c.replace(" / ", "\n").replace(" / ", " · ")), categoryLabel: "separation",
      series: strat.map((s) => ({ name: s.replace("_", " "), values: val(s, "delay") })),
      y: { label: "seconds", min: 0, fmt: (v) => v.toFixed(0) }, xLabelSpace: 64,
    });
    RC.table($("cong-table"), ["separation", "strategy", "held", "delay / flight [s]", "altitude changes", "re-route requests", "airborne pad wait [h]", "priority landings", "burst emergency p95 [min]"],
      rows.map((r) => [lab(r), r.strategy, pct(r.held), f1(r.delay), f1(r.alt), f1(r.reroute), f1(r.air_h), f1(r.priority), mci(r.burst_em, f1)]),
      { title: "Every configuration", note: `Burst: ${G.burst}. Its emergency p95 is set by one base's pads and aircraft, not by the separation minima.` });
  }

  function failure() {
    const F = D.failure; if (!F) return;
    RC.bars($("failure"), {
      title: "Losing aircraft at 11:00", subtitle: "p95 response of orders created 11:00–24:00",
      categories: F.map((f) => f.case.replace("_", " ")), categoryLabel: "case",
      series: [{ name: "emergency", values: F.map((f) => f.emergency[0]), err: F.map((f) => f.emergency[1]) },
               { name: "urgent", values: F.map((f) => f.urgent[0]), err: F.map((f) => f.urgent[1]) }],
      y: { label: "p95 [min]", min: 0, fmt: (v) => v.toFixed(0) },
      refs: [{ v: 30, label: "emergency target" }, { v: 60, label: "urgent target" }],
      note: "On-time share: " + F.map((f) => `${f.case.replace("_", " ")} ${mci(f.on_time, (v) => v.toFixed(2))}`).join(" · "),
    });
  }

  function unknown() {
    const U = D.unknown; if (!U || !U.rows.length) return;
    const ok = U.rows.filter((r) => r.opt_t !== null && r.feasible);
    RC.scatter($("unknown-time"), {
      title: "New destinations: first answer vs optimised", subtitle: `flight time of ${ok.length} legs to arbitrary points (feasible once optimised)`,
      points: ok.map((r) => ({ x: r.est_t, y: r.opt_t, label: r.leg })), diag: true,
      x: { label: "straight-line estimate [min]", fmt: (v) => v.toFixed(1) }, y: { label: "optimised [min]", fmt: (v) => v.toFixed(1) },
      note: `${U.infeasible} of ${U.pairs} legs turned out infeasible once terrain and airspace were seen; the estimate is replaced and the order re-planned.`,
    });
    RC.scatter($("unknown-energy"), {
      title: "…and energy", subtitle: "points below the diagonal: the estimate was conservative",
      points: ok.map((r) => ({ x: r.est_e, y: r.opt_e, label: r.leg })), diag: true,
      x: { label: "estimate [Wh]", fmt: (v) => v.toFixed(0) }, y: { label: "optimised [Wh]", fmt: (v) => v.toFixed(0) },
    });
  }

  function cache() {
    const C = D.cache && D.cache.other_seed; if (!C) return;
    RC.hbars($("cache"), {
      title: "Can a stored leg be trusted?", subtitle: `energy difference, stored leg vs a fresh optimisation with another seed (${pct(C.within)} within 2 %); same seed: 0.00 %`,
      rows: C.rows.map((r) => ({ label: `${r.leg} · ${r.payload} kg`, value: Math.abs(r.de) })).sort((a, b) => b.value - a.value),
      x: { label: "|Δ energy| [%]", fmt: (v) => v.toFixed(1) }, labelWidth: 330,
    });
  }

  function inputs() {
    const S = D.synthetic; if (!S) return;
    RC.table($("inputs"), ["provenance", "inputs"], [
      [`researched (${S.researched.length})`, S.researched.join(", ")],
      [`synthetic (${S.synthetic.length})`, S.synthetic.join(", ")]],
      { title: "Where the emulation inputs come from", note: `${S.draws} draws checked against the consistency rules: ${S.violations} violations. Sources in docs/emulation_research.md.` });
  }

  const CAPTIONS = {
    E1_latency_cdf: "Order-intake latency, engine and HTTP",
    E2_peaks: "Demand peaks ×1–×5, greedy and batching",
    E3_congestion: "Deconfliction under eight separation settings",
    E4_failure: "Aircraft failures at 11:00",
    E5_unknown_destinations: "Arbitrary destinations: estimate vs optimised",
    E6_cache_vs_optimize: "Stored legs vs fresh optimisation",
  };

  document.addEventListener("DOMContentLoaded", () => {
    if (!D) { document.querySelector("main").textContent = "data/p2.js is missing: run python -m scripts.build_showcase"; return; }
    header(); latency(); crosscheck(); peaks(); congestion(); failure(); unknown(); cache(); inputs();
    window.gallery($("gallery"), "figures/p2", D.figures, CAPTIONS);
  });
})();
