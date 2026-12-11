/* RAPTOR operations-network viewer.
 *
 * Plays back precomputed runs of the event-driven simulator (bundle.json,
 * written by scripts/export_viewer_bundle.py) over the district DEM.
 * No Cesium ion token: terrain comes from data/dem.bin through a
 * CustomHeightmapTerrainProvider, imagery from OpenStreetMap tiles.
 */
"use strict";

const URG = ["emergency", "urgent", "routine"];
const URG_COLOR = ["#C62828", "#EF6C00", "#1565C0"];
const LEVEL_COLOR = { 1: "#2E7D32", 2: "#1565C0", 3: "#6A1B9A" };
const PERM_COLOR = { prohibited: "#C62828", permit: "#EF6C00", restricted: "#EF6C00",
                     notification: "#F9A825", free: "#9E9E9E" };
const BASE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                     "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"];
const EXAGGERATION = 1.5;

let B = null, DEM = null, viewer = null, epoch = null;
const layers = { zones: [], legs: [], env: [], replay: [], rings: [], fac: [] };
let replay = null;           // current run's arrays, for the live panel

// ── terrain ──────────────────────────────────────────────────────────
function demHeight(lat, lon) {
  const m = B.dem;
  const fx = (lon - m.lon0) / (m.lon1 - m.lon0) * (m.nx - 1);
  const fy = (lat - m.lat0) / (m.lat1 - m.lat0) * (m.ny - 1);
  const x = Math.min(Math.max(fx, 0), m.nx - 1.001), y = Math.min(Math.max(fy, 0), m.ny - 1.001);
  const i = Math.floor(x), j = Math.floor(y), dx = x - i, dy = y - j;
  const z = (a, b) => DEM[b * m.nx + a];
  return (z(i, j) * (1 - dx) + z(i + 1, j) * dx) * (1 - dy)
       + (z(i, j + 1) * (1 - dx) + z(i + 1, j + 1) * dx) * dy;
}

function terrainProvider() {
  const W = 33, H = 33;
  const tp = new Cesium.CustomHeightmapTerrainProvider({
    width: W, height: H,
    callback: function (x, y, level) {
      const r = tp.tilingScheme.tileXYToRectangle(x, y, level);
      const out = new Float32Array(W * H);
      const n = Cesium.Math.toDegrees(r.north), s = Cesium.Math.toDegrees(r.south);
      const w = Cesium.Math.toDegrees(r.west), e = Cesium.Math.toDegrees(r.east);
      for (let j = 0; j < H; j++) {
        const lat = n - (n - s) * j / (H - 1);
        for (let i = 0; i < W; i++) {
          out[j * W + i] = demHeight(lat, w + (e - w) * i / (W - 1));
        }
      }
      return out;
    },
  });
  return tp;
}

// ── helpers ──────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);
const col = (hex, a = 1) => Cesium.Color.fromCssColorString(hex).withAlpha(a);
const facById = {};
function clear(name) { layers[name].forEach((e) => viewer.entities.remove(e)); layers[name] = []; }
function add(name, spec) { const e = viewer.entities.add(spec); layers[name].push(e); return e; }
function fmt(v, d = 2) { return v === null || v === undefined || Number.isNaN(v) ? "–" : (+v).toFixed(d); }
function pct(v) { return v === null || v === undefined ? "–" : (100 * v).toFixed(1) + " %"; }
function legByRef() { const m = {}; B.legs.forEach((l, i) => (m[l.ref] = i)); return m; }
let LEGREF = null;

// ── static layers ────────────────────────────────────────────────────
function drawFacilities() {
  clear("fac");
  const showLabels = $("t-labels").checked;
  for (const f of B.facilities) {
    add("fac", {
      position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 5),
      point: { pixelSize: 6 + 2 * (f.level || 1), color: col(LEVEL_COLOR[f.level || 1]),
               outlineColor: Cesium.Color.WHITE, outlineWidth: 1.5,
               disableDepthTestDistance: Number.POSITIVE_INFINITY },
      label: showLabels ? { text: f.name, font: "12px serif", pixelOffset: new Cesium.Cartesian2(8, -8),
               horizontalOrigin: Cesium.HorizontalOrigin.LEFT, fillColor: Cesium.Color.BLACK,
               showBackground: true, backgroundColor: col("#ffffff", 0.75),
               disableDepthTestDistance: Number.POSITIVE_INFINITY,
               distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 60000) } : undefined,
      description: `<b>${f.name}</b><br>${f.typology} (level ${f.level})<br>pads: ${f.pads}, hours: ${f.hours}<br>`
                   + `blood bank: ${f.blood}, lab: ${f.lab}<br>synthetic fields: ${f.synthetic.join(", ") || "none"}`,
    });
  }
}

function drawZones() {
  clear("zones");
  if (!$("t-zones").checked) return;
  for (const z of B.zones) {
    const c = PERM_COLOR[z.permission] || "#F9A825";
    add("zones", {
      polygon: { hierarchy: Cesium.Cartesian3.fromDegreesArray(z.ring.flat()),
                 material: col(c, 0.22), classificationType: Cesium.ClassificationType.TERRAIN },
      description: `<b>${z.id}</b> (${z.type}, ${z.permission})<br>${z.description}`,
    });
  }
}

function legPositions(l) {
  return Cesium.Cartesian3.fromDegreesArrayHeights(l.pts.flatMap((p) => [p[0], p[1], p[2]]));
}

function currentDesign() {
  if (netMode() === "p") {
    const d = B.p_designs[+$("p").value];
    return { bases: d.bases, fleet: d.fleet, assignment: d.assignment };
  }
  const df = B.grid_axes.fleet[+$("fleet").value];
  const fleet = {};
  for (const [b, n] of Object.entries(B.design.fleet)) fleet[b] = Math.max(1, n + df);
  return { bases: B.design.open_bases, fleet, assignment: B.design.assignment };
}

function baseColor(d, b) { return BASE_COLORS[d.bases.indexOf(b) % BASE_COLORS.length]; }

function drawNetwork() {
  clear("legs"); clear("env");
  const d = currentDesign();
  for (const b of d.bases) {
    const f = facById[b];
    add("legs", { position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 10),
      point: { pixelSize: 16, color: col(baseColor(d, b)), outlineColor: Cesium.Color.BLACK, outlineWidth: 2,
               disableDepthTestDistance: Number.POSITIVE_INFINITY },
      label: { text: `${f.name}\n${d.fleet[b]} aircraft`, font: "bold 13px serif", pixelOffset: new Cesium.Cartesian2(12, -14),
               horizontalOrigin: Cesium.HorizontalOrigin.LEFT, showBackground: true,
               backgroundColor: col("#ffffff", 0.85), fillColor: Cesium.Color.BLACK,
               disableDepthTestDistance: Number.POSITIVE_INFINITY } });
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
      description: `<b>${l.from} → ${l.to}</b><br>energy ${fmt(l.energy_wh, 0)} Wh, max AGL ${fmt(l.max_agl_m, 0)} m, `
                   + `height waiver ${fmt(l.waiver_m, 0)} m, flyable: ${l.feasible}` });
    if ($("t-env").checked) {
      const pts = l.pts.filter((p) => p[4] !== undefined);
      add("env", { wall: {
        positions: Cesium.Cartesian3.fromDegreesArray(pts.flatMap((p) => [p[0], p[1]])),
        minimumHeights: pts.map((p) => p[2] - p[4]),
        maximumHeights: pts.map((p) => p[2] - p[4] + 122),
        material: col("#43A047", 0.18), outline: false } });
    }
  }
}

function drawRealization() {
  clear("rings");
  const r = +$("real").value;
  const runs = (B.realizations && B.realizations.runs) || [];
  if (r < 0 || !runs.length) { $("real-out").textContent = "off"; return; }
  const run = runs.find((x) => x.realization === r) || runs[0];
  $("real-out").textContent = `#${run.realization}`;
  for (const b of run.bases) {
    const f = facById[b];
    if (!f) continue;
    add("rings", { position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 10),
      ellipse: { semiMajorAxis: 900, semiMinorAxis: 900, material: col("#000000", 0.0),
                 outline: true, outlineColor: Cesium.Color.BLACK, outlineWidth: 2, height: f.elev + 30 },
      label: { text: `realization ${run.realization}: base`, font: "11px serif",
               pixelOffset: new Cesium.Cartesian2(0, 22), fillColor: Cesium.Color.BLACK,
               showBackground: true, backgroundColor: col("#ffffff", 0.7),
               disableDepthTestDistance: Number.POSITIVE_INFINITY } });
  }
}

// ── replay ───────────────────────────────────────────────────────────
function netMode() { return document.querySelector("input[name=net]:checked").value; }

function gridKey() {
  const s = $("scenario").value;
  if (netMode() === "p") return `${s}|p${B.grid_axes.p[+$("p").value]}`;
  return `${s}|${B.grid_axes.demand[+$("demand").value]}|${B.grid_axes.fleet[+$("fleet").value]}`;
}

function at(t) { return Cesium.JulianDate.addSeconds(epoch, t, new Cesium.JulianDate()); }

function drawReplay() {
  clear("replay");
  const g = B.grid[gridKey()];
  const sc = B.scenarios[$("scenario").value];
  replay = g ? g.replay : null;
  showKpis(g);
  if (!g) return;
  const d = currentDesign();
  const trails = $("t-trails").checked;
  for (const [t0, ai, li, dur] of g.replay.flights) {
    const l = B.legs[li];
    if (!l) continue;
    const T = l.pts[l.pts.length - 1][3] || 1;
    const k = dur > 0 ? dur / T : 1;
    const pos = new Cesium.SampledPositionProperty();
    for (const p of l.pts) pos.addSample(at(t0 + p[3] * k), Cesium.Cartesian3.fromDegrees(p[0], p[1], p[2]));
    const base = B.aircraft[ai].split("#")[0];
    add("replay", {
      availability: new Cesium.TimeIntervalCollection([new Cesium.TimeInterval({ start: at(t0), stop: at(t0 + T * k) })]),
      position: pos,
      point: { pixelSize: 9, color: col(d.bases.includes(base) ? baseColor(d, base) : "#000"),
               outlineColor: Cesium.Color.WHITE, outlineWidth: 1.5,
               disableDepthTestDistance: Number.POSITIVE_INFINITY },
      path: trails ? { leadTime: 0, trailTime: 240, width: 2, material: col("#212121", 0.5) } : undefined,
      description: `${B.aircraft[ai]}: ${l.from} → ${l.to}`,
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
      label: u < 2 || !ok ? { text: `${URG[u]} ${rmin.toFixed(0)} min${ok ? "" : " LATE"}`, font: "bold 12px serif",
               fillColor: col(URG_COLOR[u]), showBackground: true, backgroundColor: col("#ffffff", 0.8),
               pixelOffset: new Cesium.Cartesian2(0, -20), disableDepthTestDistance: Number.POSITIVE_INFINITY } : undefined,
    });
  }
  const days = sc.days_in_grid || 1;
  viewer.clock.startTime = epoch.clone();
  viewer.clock.stopTime = at(days * 86400);
  viewer.clock.clockRange = Cesium.ClockRange.LOOP_STOP;
  if (Cesium.JulianDate.greaterThan(viewer.clock.currentTime, viewer.clock.stopTime)
      || Cesium.JulianDate.lessThan(viewer.clock.currentTime, epoch)) viewer.clock.currentTime = at(7 * 3600);
  viewer.timeline.zoomTo(viewer.clock.startTime, viewer.clock.stopTime);
}

function bisect(arr, t) { let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m][0] <= t) lo = m + 1; else hi = m; } return lo; }

function updateLive() {
  if (!replay) { $("live").innerHTML = ""; return; }
  const t = Cesium.JulianDate.secondsDifference(viewer.clock.currentTime, epoch);
  const nc = bisect(replay.created, t), nd = bisect(replay.deliveries, t);
  let late = 0, em = 0;
  for (let i = 0; i < nd; i++) { if (!replay.deliveries[i][3]) late++; if (replay.deliveries[i][2] === 0) em++; }
  let air = 0;
  const fi = bisect(replay.flights, t);
  for (let i = Math.max(0, fi - 400); i < fi; i++) if (replay.flights[i][0] + replay.flights[i][3] > t) air++;
  const grounded = replay.nofly.some(([a, b]) => t >= a && t < b);
  $("banner").hidden = !grounded;
  const day = Math.floor(t / 86400) + 1, hh = ((t % 86400) / 3600);
  $("live").innerHTML = `<span>day ${day}, ${String(Math.floor(hh)).padStart(2, "0")}:${String(Math.floor((hh % 1) * 60)).padStart(2, "0")}</span><span></span>`
    + `<span>orders created</span><b>${nc}</b><span>delivered</span><b>${nd}</b>`
    + `<span>waiting / in service</span><b>${nc - nd}</b><span>aircraft airborne</span><b>${air}</b>`
    + `<span class="em">emergencies delivered</span><b class="em">${em}</b><span>late so far</span><b>${late}</b>`;
}

function showKpis(g) {
  const k = g ? g.kpis : {};
  const rows = [
    ["orders / day", fmt(k["orders_per_day"], 0)],
    ['<span class="em">emergency</span> on time', pct(k["emergency.on_time_share"])],
    ['<span class="ur">urgent</span> on time', pct(k["urgent.on_time_share"])],
    ['<span class="ro">routine</span> on time', pct(k["routine.on_time_share"])],
    ["emergency p95 [min]", fmt(k["emergency.response_p95_min"], 1)],
    ["urgent p95 [min]", fmt(k["urgent.response_p95_min"], 1)],
    ["routine p95 [min]", fmt(k["routine.response_p95_min"], 1)],
    ["utilisation", pct(k["utilisation_mean"])],
    ["queue mean / max", `${fmt(k["queue_mean"], 1)} / ${fmt(k["queue_max"], 0)}`],
    ["energy / delivery [Wh]", fmt(k["energy_wh_per_delivery"], 0)],
    ["flights", fmt(k["flights"], 0)],
  ];
  $("kpis").innerHTML = rows.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("");
}

// ── controls ─────────────────────────────────────────────────────────
function refreshControls() {
  const s = B.scenarios[$("scenario").value];
  $("question").textContent = s.question;
  const pmode = netMode() === "p";
  $("p").disabled = !pmode; $("demand").disabled = pmode; $("fleet").disabled = pmode;
  $("p-out").textContent = pmode ? B.grid_axes.p[+$("p").value] : "–";
  $("demand-out").textContent = "×" + B.grid_axes.demand[+$("demand").value];
  const df = B.grid_axes.fleet[+$("fleet").value];
  $("fleet-out").textContent = (df > 0 ? "+" : "") + df + "/base";
  const d = currentDesign();
  const tot = Object.values(d.fleet).reduce((a, b) => a + b, 0);
  $("netinfo").textContent = `${d.bases.length} bases, ${tot} aircraft; dispatcher: ${s.dispatchers[0]}; `
    + `${s.days_in_grid} day(s) replayed${pmode ? " (p networks: baseline demand)" : ""}.`;
}

function setSpeed() {
  const v = +$("speed").value;
  const m = Math.round(Math.pow(10, v / 100 * 3.3));   // 1 .. ~2000x
  viewer.clock.multiplier = m;
  $("speed-out").textContent = m + "×";
}

function showCeiling() {
  const c = B.ceilings[+$("ceiling").value];
  if (!c) { $("ceilinfo").textContent = "no leg tables in this bundle"; return; }
  $("ceilinfo").textContent = `${c.flyable}/${c.legs} legs flyable, ${c.needs_waiver} need a height waiver, `
    + `${c.unsafe} unsafe; mean ${fmt(c.mean_energy_wh, 0)} Wh. Replay legs use the `
    + `${B.design.ceiling_m} m table.`;
}

function wire() {
  for (const [k, s] of Object.entries(B.scenarios)) {
    const o = document.createElement("option"); o.value = k; o.textContent = `${k} — ${s.title}`; $("scenario").appendChild(o);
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
  const all = () => { refreshControls(); drawNetwork(); drawReplay(); };
  ["scenario", "p", "demand", "fleet"].forEach((id) => $(id).addEventListener("input", all));
  document.querySelectorAll("input[name=net]").forEach((r) => r.addEventListener("change", all));
  $("real").addEventListener("input", drawRealization);
  $("ceiling").addEventListener("change", showCeiling);
  $("speed").addEventListener("input", setSpeed);
  $("t-zones").addEventListener("change", drawZones);
  $("t-legs").addEventListener("change", drawNetwork);
  $("t-env").addEventListener("change", drawNetwork);
  $("t-trails").addEventListener("change", drawReplay);
  $("t-labels").addEventListener("change", drawFacilities);
  viewer.clock.onTick.addEventListener(updateLive);
  $("source").textContent = `${B.facilities_label} · legs: ${B.legs_source} · generated ${B.generated}`;
  showCeiling(); setSpeed(); refreshControls(); drawRealization();
}

// ── boot ─────────────────────────────────────────────────────────────
async function main() {
  const [bundle, demBuf] = await Promise.all([
    fetch("data/bundle.json").then((r) => r.json()),
    fetch("data/dem.bin").then((r) => r.arrayBuffer())]);
  B = bundle; DEM = new Float32Array(demBuf);
  B.facilities.forEach((f) => (facById[f.id] = f));
  LEGREF = legByRef();
  epoch = Cesium.JulianDate.fromIso8601(B.epoch);

  Cesium.Ion.defaultAccessToken = "";
  viewer = new Cesium.Viewer("cesium", {
    terrainProvider: terrainProvider(),
    baseLayer: new Cesium.ImageryLayer(new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/" })),
    baseLayerPicker: false, geocoder: false, homeButton: true, sceneModePicker: true,
    navigationHelpButton: false, fullscreenButton: true, infoBox: true, selectionIndicator: true,
    shouldAnimate: true,
  });
  viewer.scene.globe.depthTestAgainstTerrain = false;
  if ("verticalExaggeration" in viewer.scene) viewer.scene.verticalExaggeration = EXAGGERATION;
  else viewer.scene.globe.terrainExaggeration = EXAGGERATION;
  viewer.camera.setView({
    destination: Cesium.Cartesian3.fromDegrees(-78.50, -0.52, 32000),
    orientation: { heading: 0, pitch: Cesium.Math.toRadians(-38), roll: 0 } });
  viewer.creditDisplay.addStaticCredit(new Cesium.Credit("Map tiles © OpenStreetMap contributors"));

  drawZones(); drawFacilities(); wire(); drawNetwork(); drawReplay();
  $("loading").hidden = true;
}

main().catch((e) => { $("loading").textContent = "Failed to load: " + e; console.error(e); });
