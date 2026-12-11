/* Product 1 showcase: operations network. Data: window.P1 (data/p1.js). */
(function () {
  "use strict";
  const D = window.P1, RC = window.RC, $ = (id) => document.getElementById(id);
  const pct = (v) => (v === null || v === undefined ? "–" : (100 * v).toFixed(v >= 0.995 || v < 0.1 ? 1 : 0) + " %");
  const min1 = (v) => (v === null || v === undefined ? "–" : (+v).toFixed(1));
  const mci = (a, f) => (!a || a[0] === null ? "–" : f(a[0]) + (a[1] !== null && a[1] > 0 ? ` ± ${f(a[1])}` : ""));
  const URG = ["emergency", "urgent", "routine"];
  const TARGET = { emergency: 30, urgent: 60 };
  const SC_NAMES = { A: "A · routine day", B: "B · rural emergencies", C: "C · respiratory surge", D: "D · mass-casualty incident" };

  function header() {
    $("built").textContent = `Built ${D.built} from stored results · ${D.facilities_label}`;
    const sized = D.design.bases.reduce((a, b) => a + (b.sized || 0), 0);
    const A = D.scenarios.A && D.scenarios.A.runs;
    RC.tiles($("tiles"), [
      { value: `${D.legs.flyable.toLocaleString()} / ${D.legs.pairs.toLocaleString()}`, label: "legs flyable at 2.5 kg", note: `ceiling ${D.legs.ceiling_m} m relaxed; ${D.legs.corridor} by terrain-following corridor` },
      { value: String(D.design.bases.length), label: "bases opened (min cost)", note: D.design.bases.map((b) => b.name).join(", ") },
      { value: String(sized), label: "aircraft, sized by simulation", note: D.design.targets_met ? "every service target met" : "targets not met" },
      { value: String(D.design.orders_per_day), label: "expected orders per day", note: "placeholder demand rates" },
      A && A.batching ? { value: A.batching.kpis["energy_wh_per_delivery"][0].toFixed(0) + " Wh", label: "per delivery, batching (A)", note: `greedy: ${A.greedy.kpis["energy_wh_per_delivery"][0].toFixed(0)} Wh` } : null,
      D.scenarios.B ? { value: min1(D.scenarios.B.runs.greedy.kpis["emergency.response_p95_min"][0]) + " min", label: "emergency p95, rural parishes (B)", note: "target 30 min" } : null,
    ].filter(Boolean));
  }

  function legs() {
    const C = D.ceiling || [];
    if (!C.length) return;
    const cats = C.map((r) => `${r.ceiling_m} m${r.agl_enforced === "True" ? "\n(enforced)" : ""}`);
    RC.bars($("ceiling-shares"), {
      title: "What a higher ceiling buys: reach",
      subtitle: `${C[0].legs} legs from the 5 largest hubs, 2.5 kg, calm air`,
      categories: cats, categoryLabel: "AGL ceiling",
      series: [
        { name: "flyable", values: C.map((r) => r.flyable / r.legs) },
        { name: "flyable within this ceiling", values: C.map((r) => r.flyable_within_ceiling / r.legs) },
        { name: "flyable, above 122 m AGL somewhere", values: C.map((r) => r.flyable_above_122m / r.legs) },
      ],
      y: { label: "share of legs", min: 0, max: 1, fmt: (v) => (100 * v).toFixed(0) + " %" },
      note: "“Flyable” means safe clearance, legal airspace, battery and time; it does not test the ceiling. The excess over 122 m is reported as a height waiver.",
    });
    RC.line($("ceiling-energy"), {
      title: "…not energy",
      subtitle: `mean energy on the ${C[0].legs_flyable_everywhere} legs flyable at every ceiling`,
      series: [{ name: "mean leg energy", markers: true, points: C.map((r, i) => [i, r.mean_energy_wh_common]) }],
      x: { label: "AGL ceiling", min: -0.3, max: C.length - 0.7, ticks: C.map((_, i) => i), fmt: (i) => (C[Math.round(i)] ? `${C[Math.round(i)].ceiling_m} m` : "") },
      y: { label: "Wh", min: 0, max: 120, fmt: (v) => v.toFixed(0) },
      directLabels: false,
      note: "Relaxing 122 → 200 m saves about 4 % energy on legs that were already flyable; flight time does not change (≈ 9.3 min).",
      table: { columns: ["ceiling", "mean energy [Wh]", "mean time [min]", "waiver p50 [m]", "waiver max [m]"],
               rows: C.map((r) => [`${r.ceiling_m} m${r.agl_enforced === "True" ? " (enforced)" : ""}`, r.mean_energy_wh_common.toFixed(1), r.mean_time_min_common.toFixed(2), r.waiver_p50_m.toFixed(0), r.waiver_max_m.toFixed(0)]) },
    });
  }

  function design() {
    const pm = D.p_sweep.filter((r) => r.model === "p_median");
    RC.line($("p-sweep"), {
      title: "How many bases does Quito need?",
      subtitle: "expected demand covered within its target time, p-median design with p bases",
      series: URG.map((u) => ({ name: u, markers: true, points: pm.map((r) => [r.p, r[u]]) })),
      x: { label: "number of bases p", ticks: pm.map((r) => r.p), fmt: (v) => String(Math.round(v)) },
      y: { label: "coverage", min: 0.85, max: 1.005, fmt: (v) => (100 * v).toFixed(0) + " %" },
      directLabels: false,
      note: "Coverage is high from one base on: the MILP buys aircraft instead. What p changes is the fleet, cost and energy (figure N3).",
      table: { columns: ["p", "bases", "aircraft", "emergency", "urgent", "routine"],
               rows: pm.map((r) => [String(r.p), r.bases.join(", "), String(r.aircraft), pct(r.emergency), pct(r.urgent), pct(r.routine)]) },
    });
    RC.hbars($("robustness"), {
      title: "Which bases survive the unknowns?",
      subtitle: `bases opened by the min-cost design across ${D.design.reps_robustness} synthetic draws of facility attributes`,
      rows: D.robustness.map((r) => ({ label: r.name, value: r.n, note: `opened in ${r.n} of ${D.design.reps_robustness}` })),
      x: { label: "realizations", max: D.design.reps_robustness, fmt: (v) => String(Math.round(v)) },
    });
    RC.line($("pareto"), {
      title: "Cost against coverage",
      subtitle: "each point is a min-cost design forced to reach a weighted coverage; costs are placeholders",
      series: [{ name: "Pareto front", markers: true, points: D.pareto.map((p) => [p.cost / 1000, p.coverage]) }],
      x: { label: "cost per year [k]", fmt: (v) => v.toFixed(0) },
      y: { label: "weighted coverage", min: 0.4, max: 1.02, fmt: (v) => (100 * v).toFixed(0) + " %" },
      directLabels: false,
      table: { columns: ["coverage ≥", "aircraft", "cost / year", "bases"],
               rows: D.pareto.map((p) => [p.eps.toFixed(2), String(p.aircraft), p.cost.toLocaleString(), p.bases.join(", ")]) },
    });
    RC.table($("design-table"), ["base", "aircraft (MILP)", "aircraft (sized)", "expected utilisation", "opened in realizations"],
      D.design.bases.map((b) => [b.name, String(b.milp), String(b.sized ?? "–"), pct(b.util), `${b.freq} / ${D.design.reps_robustness}`]),
      { title: "The chosen network", note: `Sized by simulation against emergency p95 ≤ ${D.design.targets.emergency_p95_min} min, urgent p95 ≤ ${D.design.targets.urgent_p95_min} min and ≥ ${(100 * D.design.targets.on_time_share).toFixed(0)} % on time.` });
    const S = D.sizing;
    RC.line($("sizing"), {
      title: "Fleet sizing by simulation",
      subtitle: "emergency and urgent p95 response time as aircraft are removed, step by step",
      series: [
        { name: "emergency p95", markers: true, points: S.map((s) => [s.aircraft, s.emergency[0]]) },
        { name: "urgent p95", markers: true, points: S.map((s) => [s.aircraft, s.urgent[0]]) },
      ],
      x: { label: "aircraft in the network", fmt: (v) => String(Math.round(v)), ticks: [...new Set(S.map((s) => s.aircraft))].sort((a, b) => a - b) },
      y: { label: "minutes", min: 0, fmt: (v) => v.toFixed(0) },
      refs: [{ axis: "y", v: TARGET.emergency, label: "emergency target 30 min" }, { axis: "y", v: TARGET.urgent, label: "urgent target 60 min" }],
      directLabels: false,
      table: { columns: ["step", "aircraft", "fleet", "emergency p95", "urgent p95", "on time", "targets met"],
               rows: S.map((s) => [String(s.step), String(s.aircraft), Object.entries(s.fleet).map(([k, v]) => `${k} ${v}`).join(", "), mci(s.emergency, min1), mci(s.urgent, min1), mci(s.on_time, (v) => v.toFixed(3)), s.ok ? "yes" : "no"]) },
    });
  }

  function operations() {
    const scSel = $("f-scenario"), dSel = $("f-dispatcher"), xSel = $("f-range");
    for (const k of Object.keys(D.scenarios)) {
      const o = document.createElement("option"); o.value = k; o.textContent = SC_NAMES[k] || k; scSel.appendChild(o);
    }
    const fillDisp = () => {
      const keep = dSel.value; dSel.replaceChildren();
      for (const d of Object.keys(D.scenarios[scSel.value].runs)) {
        const o = document.createElement("option"); o.value = d; o.textContent = d; dSel.appendChild(o);
      }
      if ([...dSel.options].some((o) => o.value === keep)) dSel.value = keep;
    };
    const draw = () => {
      const s = D.scenarios[scSel.value], run = s.runs[dSel.value];
      $("question").replaceChildren();
      const q = document.createElement("strong"); q.textContent = s.question;
      const t = document.createElement("span"); t.textContent = `${s.title} · ${s.days} day(s) · ${run.reps} replications · ${s.rationale}`;
      $("question").append(q, t);
      const ser = URG.filter((u) => run.ecdf[u] && run.ecdf[u].length).map((u) => ({ name: `${u} (${run.n_delivered[u]})`, step: true, labelAt: 0.5, points: run.ecdf[u], color: RC.COLORS[URG.indexOf(u)] }));
      const xmax = +xSel.value > 0 ? +xSel.value : undefined;
      RC.line($("ecdf"), {
        title: "How long did each order take?",
        subtitle: "share of delivered orders answered within a given time, by urgency (all replications pooled)",
        series: ser, x: { label: "response time [min]", min: 0, max: xmax, fmt: (v) => v.toFixed(0) },
        y: { label: "share delivered", min: 0, max: 1, fmt: (v) => (100 * v).toFixed(0) + " %" },
        refs: [{ axis: "x", v: 30, label: "30 min" }, { axis: "x", v: 60, label: "60 min" }].filter((r) => !xmax || r.v <= xmax),
        thinTable: 6,
      });
      const K = run.kpis;
      const rows = [["on-time share", mci(K["all.on_time_share"], (v) => v.toFixed(3))],
        ["emergency p95 [min]", mci(K["emergency.response_p95_min"], min1)],
        ["urgent p95 [min]", mci(K["urgent.response_p95_min"], min1)],
        ["routine p95 [min]", mci(K["routine.response_p95_min"], min1)],
        ["utilisation", mci(K["utilisation_mean"], (v) => v.toFixed(2))],
        ["energy per delivery [Wh]", mci(K["energy_wh_per_delivery"], (v) => v.toFixed(0))],
        ["orders per day", mci(K["orders_per_day"], (v) => v.toFixed(0))]];
      if (run.focus) rows.push(["focus window: emergency on time", mci(run.focus["emergency.on_time_share"], (v) => v.toFixed(3))]);
      RC.table($("kpi-table"), ["KPI", "mean ± 95 % CI"], rows, { title: "Key numbers", note: "Means over replications; ± is the 95 % confidence half-width." });
      const worst = run.requesters.filter((r) => r.orders >= 3).slice(0, 12);
      RC.hbars($("requesters"), {
        title: "Who waits longest?",
        subtitle: "the 12 requesting facilities with the lowest on-time share (≥ 3 orders)",
        rows: worst.map((r) => ({ label: r.name, value: r.on_time ?? 0, note: `${r.orders} orders · p95 ${min1(r.p95)} min` })),
        x: { label: "on-time share", max: 1, fmt: (v) => (100 * v).toFixed(0) + " %" },
      });
    };
    scSel.addEventListener("change", () => { fillDisp(); draw(); });
    dSel.addEventListener("change", draw); xSel.addEventListener("change", draw);
    fillDisp(); draw();
  }

  function comparison() {
    const keys = Object.keys(D.scenarios);
    const disp = ["greedy", "batching"];
    const v = (k, d, kpi) => (D.scenarios[k].runs[d] ? D.scenarios[k].runs[d].kpis[kpi][0] : null);
    const e = (k, d, kpi) => (D.scenarios[k].runs[d] ? D.scenarios[k].runs[d].kpis[kpi][1] : null);
    const cats = keys.map((k) => (SC_NAMES[k] || k).replace(" · ", "\n"));
    RC.bars($("cmp-ontime"), {
      title: "On time, by scenario and dispatcher", categories: cats, categoryLabel: "scenario",
      series: disp.map((d) => ({ name: d, values: keys.map((k) => v(k, d, "all.on_time_share")), err: keys.map((k) => e(k, d, "all.on_time_share")) })),
      y: { label: "on-time share", min: 0, max: 1.05, fmt: (x) => (100 * x).toFixed(0) + " %" },
      xLabelSpace: 64, note: "Missing bars: that dispatcher was not run for the scenario. Whiskers: 95 % CI.",
    });
    RC.bars($("cmp-energy"), {
      title: "Energy per delivery", categories: cats, categoryLabel: "scenario",
      series: disp.map((d) => ({ name: d, values: keys.map((k) => v(k, d, "energy_wh_per_delivery")), err: keys.map((k) => e(k, d, "energy_wh_per_delivery")) })),
      y: { label: "Wh per delivery", min: 0, fmt: (x) => x.toFixed(0) }, xLabelSpace: 64,
      note: "Batching puts several orders on one tour: fewer flights per delivery.",
    });
  }

  function sensitivity() {
    const S = D.sensitivity;
    const rows = (k) => S.factors.map((f) => ({ label: f.factor, lo: f.lo[k], hi: f.hi[k] }));
    RC.dumbbell($("sens-ontime"), {
      title: "What moves the on-time share?", subtitle: "scenario A, greedy dispatcher; one factor at a time",
      rows: rows("all.on_time_share"), base: S.baseline["all.on_time_share"], loName: "low end", hiName: "high end",
      x: { label: "on-time share", min: 0.4, max: 1.0, fmt: (v) => (100 * v).toFixed(0) + " %" },
      note: "Factor names read low end / high end, e.g. “demand x0.5 / x1.5”.",
    });
    RC.dumbbell($("sens-routine"), {
      title: "…and the routine p95", subtitle: "same runs",
      rows: rows("routine.response_p95_min"), base: S.baseline["routine.response_p95_min"], loName: "low end", hiName: "high end",
      x: { label: "routine p95 [min]", min: 0, fmt: (v) => v.toFixed(0) },
    });
  }

  const CAPTIONS = {
    N1_facilities: "Facilities over the hillshade: care level, equipment, prohibited zones; researched vs synthetic data",
    N2_leg_matrix: "Leg table (energy per pair) and the ceiling sweep",
    N3_p_sweep: "Coverage, fleet and energy against the number of bases",
    N4_network: "The chosen network: bases, assignments, fleet",
    N5_pareto: "Cost-coverage-energy trade-off",
    O1_response_ecdf: "Response-time distributions by urgency, all scenarios",
    O2_gantt_D: "Scenario D: aircraft states through the mass-casualty incident",
    O3_queue_fleet_A: "Scenario A: queue, utilisation and spare packs through the day",
    O4_fleet_sizing: "Fleet sizing: emergency p95 against fleet size",
    O5_rural_reach_B: "Scenario B: minutes to blood at each rural facility",
    O6_surge_backlog_C: "Scenario C: surge and backlog over the week",
    X1_scenario_comparison: "KPIs across scenarios A-D",
    X2_tornado: "Sensitivity to the named assumptions",
  };

  document.addEventListener("DOMContentLoaded", () => {
    if (!D) { document.querySelector("main").textContent = "data/p1.js is missing: run python -m scripts.build_showcase"; return; }
    header(); legs(); design(); operations(); comparison(); sensitivity();
    window.gallery($("gallery"), "figures/p1", D.figures, CAPTIONS);
  });
})();
