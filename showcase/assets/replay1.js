/* RAPTOR showcase: Product 1 operations-network replay in 3D.
 *
 * Plays back precomputed runs of the event-driven simulator (bundle.json,
 * written by scripts/export_viewer_bundle.py): every slider position is a
 * run of the grid (scenario x demand x fleet change, or a p-median
 * network). Port of viewer/app.js onto the shared offline scene.
 */
(function () {
  "use strict";
  const { $, esc, col } = RS;
  const URG = ["emergency", "urgent", "routine"];
  const URG_COLOR = ["#C62828", "#EF6C00", "#1565C0"];
  const LEVEL_COLOR = { 1: "#33691E", 2: "#1565C0", 3: "#6A1B9A" };
  const BASE_COLORS = ["#1f77b4", "#e65100", "#2e7d32", "#c62828", "#6a1b9a", "#5d4037", "#ad1457", "#00838f", "#827717", "#455a64"];

  let B = null, viewer = null, epoch = null, view = null, LEGREF = null, replay = null;
  const layers = { legs: [], env: [], replay: [], rings: [], fac: [] };
  const facById = {};

  const clear = (n) => { layers[n].forEach((e) => viewer.entities.remove(e)); layers[n] = []; };
  const add = (n, spec) => { const e = viewer.entities.add(spec); layers[n].push(e); return e; };
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : (+v).toFixed(d));
  const pct = (v) => (v === null || v === undefined ? "–" : (100 * v).toFixed(1) + " %");
  const at = (t) => Cesium.JulianDate.addSeconds(epoch, t, new Cesium.JulianDate());
  const netMode = () => document.querySelector("input[name=net]:checked").value;

  function drawFacilities() {
    clear("fac");
    const labels = $("t-labels").checked;
    for (const f of B.facilities) {
      add("fac", {
        position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 5),
        point: { pixelSize: 6 + 2 * (f.level || 1), color: col(LEVEL_COLOR[f.level || 1]),
                 outlineColor: Cesium.Color.WHITE, outlineWidth: 1.5, disableDepthTestDistance: Number.POSITIVE_INFINITY },
        label: labels ? { text: f.name, font: "12px system-ui, sans-serif", pixelOffset: new Cesium.Cartesian2(8, -8),
                 horizontalOrigin: Cesium.HorizontalOrigin.LEFT, fillColor: Cesium.Color.BLACK, showBackground: true,
                 backgroundColor: col("#ffffff", 0.78), disableDepthTestDistance: Number.POSITIVE_INFINITY,
                 distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 60000) } : undefined,
        description: `<b>${esc(f.name)}</b><br>${esc(f.typology)} (care level ${esc(f.level)})<br>pads ${esc(f.pads)}, hours ${esc(f.hours)}` +
          `<br>blood bank ${f.blood ? "yes" : "no"}, lab ${f.lab ? "yes" : "no"}` +
          (f.synthetic && f.synthetic.length ? `<br><span class="muted">synthetic attributes: ${esc(f.synthetic.join(", "))}</span>` : ""),
      });
    }
  }

  function currentDesign() {
    if (netMode() === "p") {
      const d = B.p_designs[+$("p").value];
      return { bases: d.bases, fleet: d.fleet, assignment: d.assignment };
    }
    const df = B.grid_axes.fleet[+$("fleet").value], fleet = {};
    for (const [b, n] of Object.entries(B.design.fleet)) fleet[b] = Math.max(1, n + df);
    return { bases: B.design.open_bases, fleet, assignment: B.design.assignment };
  }
  const baseColor = (d, b) => BASE_COLORS[d.bases.indexOf(b) % BASE_COLORS.length];
  const legPositions = (l) => Cesium.Cartesian3.fromDegreesArrayHeights(l.pts.flatMap((p) => [p[0], p[1], p[2]]));

  function drawNetwork() {
    clear("legs"); clear("env");
    const d = currentDesign();
    for (const b of d.bases) {
      const f = facById[b];
      add("legs", { position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 10),
        point: { pixelSize: 16, color: col(baseColor(d, b)), outlineColor: Cesium.Color.BLACK, outlineWidth: 2,
                 disableDepthTestDistance: Number.POSITIVE_INFINITY },
        label: { text: `${f.name}\n${d.fleet[b]} aircraft`, font: "600 13px system-ui, sans-serif",
                 pixelOffset: new Cesium.Cartesian2(12, -14), horizontalOrigin: Cesium.HorizontalOrigin.LEFT,
                 showBackground: true, backgroundColor: col("#ffffff", 0.88), fillColor: Cesium.Color.BLACK,
                 disableDepthTestDistance: Number.POSITIVE_INFINITY },
        description: `<b>${esc(f.name)}</b> · drone base<br>${d.fleet[b]} aircraft` });
    }
    if (!$("t-legs").checked) return;
    const vid = B.design.vehicle_id, ceil = B.design.ceiling_m;
    for (const [fid, b] of Object.entries(d.assignment)) {
      if (fid === b) continue;
      const i = LEGREF[`${b}>${fid}@${vid}/${ceil}`];
      if (i === undefined) continue;
      const l = B.legs[i];
      add("legs", { polyline: { positions: legPositions(l), width: 2.5,
        material: l.feasible === false ? new Cesium.PolylineDashMaterialProperty({ color: col("#C62828") })
                                       : col(baseColor(d, b), 0.9) },
        description: `<b>${esc(facById[l.from] ? facById[l.from].name : l.from)} → ${esc(facById[l.to] ? facById[l.to].name : l.to)}</b><br>` +
          `energy ${fmt(l.energy_wh, 0)} Wh, highest point ${fmt(l.max_agl_m, 0)} m above ground, ` +
          `above 122 m AGL by ${fmt(l.waiver_m, 0)} m, flyable: ${l.feasible ? "yes" : "no"}` });
      if ($("t-env").checked) {
        const pts = l.pts.filter((p) => p[4] !== undefined);
        add("env", { wall: {
          positions: Cesium.Cartesian3.fromDegreesArray(pts.flatMap((p) => [p[0], p[1]])),
          minimumHeights: pts.map((p) => p[2] - p[4]), maximumHeights: pts.map((p) => p[2] - p[4] + 122),
          material: col("#43A047", 0.2), outline: false } });
      }
    }
  }

  function drawRealization() {
    clear("rings");
    const r = +$("real").value, runs = (B.realizations && B.realizations.runs) || [];
    if (r < 0 || !runs.length) { $("real-out").textContent = "off"; return; }
    const run = runs.find((x) => x.realization === r) || runs[0];
    $("real-out").textContent = `#${run.realization}`;
    for (const b of run.bases) {
      const f = facById[b];
      if (!f) continue;
      add("rings", { position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 10),
        ellipse: { semiMajorAxis: 900, semiMinorAxis: 900, material: col("#000000", 0.0), outline: true,
                   outlineColor: Cesium.Color.BLACK, outlineWidth: 2, height: f.elev + 30 },
        label: { text: `draw ${run.realization}: base`, font: "11px system-ui, sans-serif", pixelOffset: new Cesium.Cartesian2(0, 22),
                 fillColor: Cesium.Color.BLACK, showBackground: true, backgroundColor: col("#ffffff", 0.75),
                 disableDepthTestDistance: Number.POSITIVE_INFINITY } });
    }
  }

  function gridKey() {
    const s = $("scenario").value;
    if (netMode() === "p") return `${s}|p${B.grid_axes.p[+$("p").value]}`;
    return `${s}|${B.grid_axes.demand[+$("demand").value]}|${B.grid_axes.fleet[+$("fleet").value]}`;
  }

  function drawReplay() {
    clear("replay");
    const g = B.grid[gridKey()], sc = B.scenarios[$("scenario").value];
    replay = g ? g.replay : null;
    showKpis(g);
    if (!g) return;
    const d = currentDesign(), trails = $("t-trails").checked;
    for (const [t0, ai, li, dur] of g.replay.flights) {
      const l = B.legs[li];
      if (!l) continue;
      const T = l.pts[l.pts.length - 1][3] || 1, k = dur > 0 ? dur / T : 1;
      const pos = new Cesium.SampledPositionProperty();
      for (const p of l.pts) pos.addSample(at(t0 + p[3] * k), Cesium.Cartesian3.fromDegrees(p[0], p[1], p[2]));
      const base = B.aircraft[ai].split("#")[0];
      add("replay", {
        availability: new Cesium.TimeIntervalCollection([new Cesium.TimeInterval({ start: at(t0), stop: at(t0 + T * k) })]),
        position: pos,
        point: { pixelSize: 10, color: col(d.bases.includes(base) ? baseColor(d, base) : "#000"),
                 outlineColor: Cesium.Color.WHITE, outlineWidth: 2, disableDepthTestDistance: Number.POSITIVE_INFINITY },
        path: trails ? { leadTime: 0, trailTime: 240, width: 2, material: col("#212121", 0.5) } : undefined,
        description: `<b>Aircraft ${esc(B.aircraft[ai])}</b><br>${esc(facById[l.from] ? facById[l.from].name : l.from)} → ` +
          `${esc(facById[l.to] ? facById[l.to].name : l.to)}`,
      });
    }
    for (const [t, fi, u, ok, rmin] of g.replay.deliveries) {
      const f = facById[B.fac_ids[fi]];
      if (!f) continue;
      add("replay", {
        availability: new Cesium.TimeIntervalCollection([new Cesium.TimeInterval({ start: at(t), stop: at(t + 300) })]),
        position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 40),
        point: { pixelSize: 15, color: col(URG_COLOR[u], 0.9), outlineColor: ok ? Cesium.Color.WHITE : Cesium.Color.BLACK,
                 outlineWidth: ok ? 2 : 4, disableDepthTestDistance: Number.POSITIVE_INFINITY },
        label: u < 2 || !ok ? { text: `${URG[u]} ${rmin.toFixed(0)} min${ok ? "" : " LATE"}`, font: "600 12px system-ui, sans-serif",
                 fillColor: col(URG_COLOR[u]), showBackground: true, backgroundColor: col("#ffffff", 0.85),
                 pixelOffset: new Cesium.Cartesian2(0, -20), disableDepthTestDistance: Number.POSITIVE_INFINITY } : undefined,
      });
    }
    const days = sc.days_in_grid || 1;
    viewer.clock.startTime = epoch.clone();
    viewer.clock.stopTime = at(days * 86400);
    viewer.clock.clockRange = Cesium.ClockRange.LOOP_STOP;
    if (Cesium.JulianDate.greaterThan(viewer.clock.currentTime, viewer.clock.stopTime) ||
        Cesium.JulianDate.lessThan(viewer.clock.currentTime, epoch)) viewer.clock.currentTime = at(7 * 3600);
    viewer.timeline.zoomTo(viewer.clock.startTime, viewer.clock.stopTime);
  }

  const bisect = (arr, t) => { let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m][0] <= t) lo = m + 1; else hi = m; } return lo; };
  let lastT = -1e9;
  function updateLive() {
    const t = Cesium.JulianDate.secondsDifference(viewer.clock.currentTime, epoch);
    $("clock").textContent = RS.hhmm(t);
    if (!replay) { $("now").innerHTML = ""; return; }
    if (Math.abs(t - lastT) < 15) return;
    lastT = t;
    const nc = bisect(replay.created, t), nd = bisect(replay.deliveries, t);
    let late = 0, em = 0, air = 0;
    for (let i = 0; i < nd; i++) { if (!replay.deliveries[i][3]) late++; if (replay.deliveries[i][2] === 0) em++; }
    const fi = bisect(replay.flights, t);
    for (let i = Math.max(0, fi - 400); i < fi; i++) if (replay.flights[i][0] + replay.flights[i][3] > t) air++;
    const grounded = replay.nofly.some(([a, b]) => t >= a && t < b);
    $("banner").hidden = !grounded;
    $("hud-sub").textContent = `${air} airborne · ${nc - nd} open orders`;
    $("now").innerHTML = [["orders received", nc], ["delivered", nd], ["open", nc - nd], ["aircraft airborne", air],
      ["emergencies delivered", em], ["late so far", late]].map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join("");
  }

  function showKpis(g) {
    const k = g ? g.kpis : {};
    $("kpis").innerHTML = [
      ["orders / day", fmt(k["orders_per_day"], 0)],
      ['<i class="sw" style="background:#C62828"></i>emergency on time', pct(k["emergency.on_time_share"])],
      ['<i class="sw" style="background:#EF6C00"></i>urgent on time', pct(k["urgent.on_time_share"])],
      ['<i class="sw" style="background:#1565C0"></i>routine on time', pct(k["routine.on_time_share"])],
      ["emergency p95", fmt(k["emergency.response_p95_min"], 1) + " min"],
      ["urgent p95", fmt(k["urgent.response_p95_min"], 1) + " min"],
      ["routine p95", fmt(k["routine.response_p95_min"], 1) + " min"],
      ["utilisation", pct(k["utilisation_mean"])],
      ["queue mean / max", `${fmt(k["queue_mean"], 1)} / ${fmt(k["queue_max"], 0)}`],
      ["energy per delivery", fmt(k["energy_wh_per_delivery"], 0) + " Wh"],
      ["flights", fmt(k["flights"], 0)],
    ].map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("");
  }

  function refreshControls() {
    const s = B.scenarios[$("scenario").value];
    $("question").textContent = s.question;
    const pmode = netMode() === "p";
    $("p").disabled = !pmode; $("demand").disabled = pmode; $("fleet").disabled = pmode;
    $("p-out").textContent = pmode ? B.grid_axes.p[+$("p").value] : "–";
    $("demand-out").textContent = "×" + B.grid_axes.demand[+$("demand").value];
    const df = B.grid_axes.fleet[+$("fleet").value];
    $("fleet-out").textContent = (df > 0 ? "+" : "") + df + " per base";
    const d = currentDesign(), tot = Object.values(d.fleet).reduce((a, b) => a + b, 0);
    $("netinfo").textContent = `${d.bases.length} bases, ${tot} aircraft; dispatcher ${s.dispatchers[0]}; ` +
      `${s.days_in_grid} day(s) replayed${pmode ? " (p networks: baseline demand)" : ""}.`;
  }

  function showCeiling() {
    const c = B.ceilings[+$("ceiling").value];
    if (!c) { $("ceilinfo").textContent = "no leg tables in this bundle"; return; }
    const r = c.report;
    $("ceilinfo").textContent = r
      ? `Of the ${r.legs} legs from the five candidate bases: ${r.flyable} flyable, ${r.flyable_within_ceiling} of them within ` +
        `${c.ceiling_m} m AGL, ${r.flyable_above_122m} above 122 m somewhere (a height waiver). Mean energy on the ` +
        `${r.legs_flyable_everywhere} legs flyable at every ceiling: ${fmt(r.mean_energy_wh_common, 1)} Wh. ` +
        `The replay flies the ${B.design.ceiling_m} m table.`
      : `${c.flyable} of ${c.legs} legs flyable. The replay flies the ${B.design.ceiling_m} m table.`;
  }

  function wire() {
    for (const [k, s] of Object.entries(B.scenarios)) {
      const o = document.createElement("option"); o.value = k; o.textContent = `${k} · ${s.title}`; $("scenario").appendChild(o);
    }
    $("p").max = Math.max(B.grid_axes.p.length - 1, 0);
    $("demand").max = B.grid_axes.demand.length - 1; $("demand").value = B.grid_axes.demand.indexOf(1);
    $("fleet").max = B.grid_axes.fleet.length - 1; $("fleet").value = B.grid_axes.fleet.indexOf(0);
    $("real").max = Math.max(((B.realizations && B.realizations.runs) || []).length - 1, -1);
    B.ceilings.forEach((c, i) => {
      const o = document.createElement("option"); o.value = i;
      o.textContent = `${c.ceiling_m} m${c.enforced ? " (enforced, RDAC 101.185)" : " (relaxed)"}`;
      if (c.ceiling_m === B.design.ceiling_m && !c.enforced) o.selected = true;
      $("ceiling").appendChild(o);
    });
    const hashScen = (location.hash || "").slice(1).toUpperCase();
    if (B.scenarios[hashScen]) $("scenario").value = hashScen;
    const all = () => { refreshControls(); drawNetwork(); drawReplay(); lastT = -1e9; };
    ["scenario", "p", "demand", "fleet"].forEach((id) => $(id).addEventListener("input", all));
    $("scenario").addEventListener("change", () => {
      try { history.replaceState(null, "", "#" + $("scenario").value.toLowerCase()); } catch (e) { /* sandboxed */ }
    });
    document.querySelectorAll("input[name=net]").forEach((r) => r.addEventListener("change", all));
    $("real").addEventListener("input", drawRealization);
    $("ceiling").addEventListener("change", showCeiling);
    $("t-zones").addEventListener("change", () => (view.zones.show = $("t-zones").checked));
    $("t-places").addEventListener("change", () => view.places.forEach((p) => (p.show = $("t-places").checked)));
    $("t-legs").addEventListener("change", drawNetwork);
    $("t-env").addEventListener("change", drawNetwork);
    $("t-trails").addEventListener("change", drawReplay);
    $("t-labels").addEventListener("change", drawFacilities);
    viewer.clock.onTick.addEventListener(RS.guard(updateLive));
    $("source").textContent = `${B.facilities_label} · legs: optimised table (${B.design.ceiling_m} m) · generated ${B.generated}`;
    $("chapters").innerHTML = [["07:00", 7], ["10:00", 10], ["13:00", 13], ["17:00", 17], ["21:00", 21]]
      .map(([l, h]) => `<button type="button" data-t="${h * 3600}">${l}</button>`).join("");
    $("chapters").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      viewer.clock.currentTime = at(+b.dataset.t); viewer.clock.shouldAnimate = true; mark();
    }));
    showCeiling(); refreshControls(); drawRealization();
  }
  let mark = () => {};

  async function main() {
    B = await RS.fetchJSON("replay/bundle.json", "simulation runs");
    B.facilities.forEach((f) => (facById[f.id] = f));
    LEGREF = {};
    B.legs.forEach((l, i) => (LEGREF[l.ref] = i));
    view = await RS.scene(B.dem);
    viewer = view.viewer;
    epoch = Cesium.JulianDate.fromIso8601(B.epoch);
    mark = RS.clockControls(viewer, [60, 300, 1200, 3600], 300);
    drawFacilities(); wire(); drawNetwork(); drawReplay();
    viewer.clock.currentTime = at(7 * 3600);
  }
  main().catch((e) => RS.fail(e.message));
})();
