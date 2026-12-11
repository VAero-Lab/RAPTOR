/* RAPTOR Ops Twin — live mode (Product 5).
 *
 * A thin client of the RAPTOR service: it subscribes to WS /v1/events,
 * fetches 4D trajectories from /v1/trajectories, polls the clock, KPIs and
 * traffic, and sends commands (orders, scenario, clock) over REST. It holds
 * no planning or scheduling logic. Terrain, facilities and zones come from
 * the static bundle written by scripts/export_viewer_bundle.py.
 *
 * Open via the service: http://127.0.0.1:8765/viewer/live.html
 * or elsewhere with ?api=http://host:port
 */
"use strict";

const API = new URLSearchParams(location.search).get("api") ||
            (location.protocol.startsWith("http") ? location.origin : "http://127.0.0.1:8765");
const WS = API.replace(/^http/, "ws") + "/v1/events";
const EXAGGERATION = 1.5;
const STATE_COLOR = { idle: "#90A4AE", preparing: "#42A5F5", waiting: "#FFB300",
  flying: "#1565C0", holding: "#AD1457", servicing: "#43A047", swapping: "#8D6E63",
  charging: "#9E9E9E", maintenance: "#212121" };
const URG_COLOR = { emergency: "#C62828", urgent: "#EF6C00", routine: "#1565C0" };
const PERM_COLOR = { prohibited: "#C62828", permit: "#EF6C00", restricted: "#EF6C00",
                     notification: "#F9A825", free: "#9E9E9E" };
const SCENARIOS = {
  nominal: { name: "nominal" },
  peak3: { name: "peak x3", surges: [
    { t_start_s: 36000, t_end_s: 50400, multiplier: 3, order_types: ["medication", "lab_sample"] },
    { t_start_s: 36000, t_end_s: 50400, multiplier: 3, order_types: ["blood_product", "emergency_kit"],
      urgency_split: { routine: 0, urgent: 0.2, emergency: 0.8 } }] },
  congestion: { name: "congestion", background_traffic: true,
    separation: { horizontal_m: 150, vertical_m: 20, time_buffer_s: 60 } },
  failure: { name: "aircraft failure", failures: [{ t_s: 39600 }, { t_s: 39600 }] },
  wind: { name: "high wind", wind_case: "windiest_month", weather: true },
};

let B = null, DEM = null, viewer = null, epoch = null;
const $ = (id) => document.getElementById(id);
const col = (hex, a = 1) => Cesium.Color.fromCssColorString(hex).withAlpha(a);
const facById = {};
const aircraft = {};            // id -> {entity, state, soc, base, orders}
const trajCache = {};           // leg_ref -> Feature
const orders = {};              // id -> {t, type, urgency, status, dest}
const tubes = [];
const zoneEntities = [];
let clockState = { t: 0, running: false, speed: 60, mode: "afap" };
let clockSync = { t: 0, wall: performance.now() };
let ws = null, wsUp = false;
let dest = null, origin = null;

// ── terrain (same as the replay viewer) ─────────────────────────────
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
        for (let i = 0; i < W; i++) out[j * W + i] = demHeight(lat, w + (e - w) * i / (W - 1));
      }
      return out;
    },
  });
  return tp;
}

// ── service I/O ──────────────────────────────────────────────────────
async function api(path, opts = {}) {
  const r = await fetch(API + path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail ? JSON.stringify(body.detail) : r.statusText);
  return { status: r.status, body };
}
function banner(text, color = "#424242") {
  const b = $("banner");
  b.hidden = !text; b.textContent = text || ""; b.style.background = color;
}
function connect() {
  ws = new WebSocket(WS);
  ws.onopen = () => { wsUp = true; banner(null); refreshAll(); };
  ws.onclose = () => {
    wsUp = false;
    banner("RAPTOR service unreachable — reconnecting (no data is being guessed)", "#C62828");
    setTimeout(connect, 2000);
  };
  ws.onerror = () => ws.close();
  ws.onmessage = (m) => onEvent(JSON.parse(m.data).event);
}

// ── emulation time ───────────────────────────────────────────────────
function emuNow() {
  if (!clockState.running || clockState.mode !== "realtime") return clockSync.t;
  return clockSync.t + (performance.now() - clockSync.wall) / 1000 * clockState.speed;
}
function at(t) { return Cesium.JulianDate.addSeconds(epoch, t, new Cesium.JulianDate()); }
function hhmm(t) {
  const d = Math.floor(t / 86400), s = t - 86400 * d;
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return `day ${d + 1} ${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}
async function syncClock() {
  try {
    const { body } = await api("/v1/sim/clock");
    clockState = body;
    clockSync = { t: body.t, wall: performance.now() };
    viewer.clock.currentTime = at(body.t);
    viewer.clock.multiplier = body.mode === "realtime" ? body.speed : 0;
    viewer.clock.shouldAnimate = body.running && body.mode === "realtime";
    $("clock-t").textContent = `${hhmm(body.t)} · ${body.mode} ×${body.speed}` +
      (body.running ? "" : " · paused") + (body.finished ? " · finished" : "");
  } catch (e) { /* the WS banner reports the outage */ }
}
async function clockCmd(cmd) {
  try { await api("/v1/sim/clock", { method: "POST", body: JSON.stringify(cmd) }); }
  catch (e) { $("scen-info").textContent = "clock: " + e.message; }
  await syncClock(); refreshFleet();
}

// ── fleet ────────────────────────────────────────────────────────────
function ensureAircraft(id, base) {
  if (aircraft[id]) return aircraft[id];
  const f = facById[base] || { lat: -0.2, lon: -78.5, elev: 2800 };
  const a = { id, base, state: "idle", soc: 1, orders: [] };
  a.entity = viewer.entities.add({
    id: "ac:" + id,
    position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 15),
    point: { pixelSize: 11, color: col(STATE_COLOR.idle), outlineColor: Cesium.Color.WHITE,
             outlineWidth: 2, disableDepthTestDistance: Number.POSITIVE_INFINITY },
    label: { text: id, font: "11px sans-serif", pixelOffset: new Cesium.Cartesian2(10, -10),
             horizontalOrigin: Cesium.HorizontalOrigin.LEFT, fillColor: Cesium.Color.BLACK,
             showBackground: true, backgroundColor: col("#ffffff", 0.7),
             disableDepthTestDistance: Number.POSITIVE_INFINITY,
             distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 45000) },
    path: { show: true, leadTime: 0, trailTime: 900, width: 2, material: col("#1565C0", 0.7) },
  });
  aircraft[id] = a;
  return a;
}
function styleAircraft(a) {
  a.entity.point.color = col(STATE_COLOR[a.state] || "#000");
  a.entity.label.show = $("t-labels").checked;
  a.entity.label.text = `${a.id} ${Math.round(100 * a.soc)}%` + (a.orders.length ? ` [${a.orders.length}]` : "");
  a.entity.path.show = $("t-trails").checked;
}
function park(a, fid) {
  const f = facById[fid];
  if (!f) return;
  a.entity.position = Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 15);
}
async function trajectory(ref) {
  if (!trajCache[ref]) {
    trajCache[ref] = api("/v1/trajectories/" + ref.split("/").map(encodeURIComponent).join("/"))
      .then((r) => r.body).catch(() => null);
  }
  return trajCache[ref];
}
async function fly(a, ev) {
  const tr = await trajectory(ev.leg_ref);
  if (!tr) return;
  const c = tr.geometry.coordinates, off = tr.properties.t_offset_s;
  const T = off[off.length - 1] || 1;
  const dur = Math.max((ev.data.eta_s || ev.t + T) - ev.t, 1);
  const dz = ev.data.alt_offset_m || 0;
  const p = new Cesium.SampledPositionProperty();
  p.setInterpolationOptions({ interpolationDegree: 1, interpolationAlgorithm: Cesium.LinearApproximation });
  c.forEach((xyz, i) => {
    const mid = i > 0 && i < c.length - 1;
    p.addSample(at(ev.t + off[i] / T * dur),
                Cesium.Cartesian3.fromDegrees(xyz[0], xyz[1], xyz[2] + (mid ? dz : 0) + 5));
  });
  p.forwardExtrapolationType = Cesium.ExtrapolationType.HOLD;
  p.backwardExtrapolationType = Cesium.ExtrapolationType.HOLD;
  a.entity.position = p;
}
async function refreshFleet() {
  try {
    const { body } = await api("/v1/fleet");
    for (const s of body.aircraft) {
      const a = ensureAircraft(s.id, s.base_id);
      a.state = s.failed ? "maintenance" : s.state; a.soc = s.soc; a.orders = s.order_ids;
      if (s.state !== "flying") a.entity.position = Cesium.Cartesian3.fromDegrees(s.lon, s.lat, s.alt_amsl + 15);
      styleAircraft(a);
    }
  } catch (e) { /* reported by the banner */ }
}

// ── events ───────────────────────────────────────────────────────────
function onEvent(ev) {
  if (ev.type === "hello") return;
  if (ev.type === "service_error") { banner("service error: " + ev.data.error, "#6A1B9A"); return; }
  clockSync = { t: Math.max(clockSync.t, ev.t), wall: performance.now() };
  if (ev.aircraft_id) {
    const a = ensureAircraft(ev.aircraft_id, ev.base_id);
    if (ev.soc !== undefined) a.soc = ev.soc;
    if (ev.data && ev.data.state) a.state = ev.data.state;
    if (ev.type === "takeoff" && ev.leg_ref) fly(a, ev);
    else if (["landing", "aircraft_idle", "battery_swap_start", "charge_start"].includes(ev.type)
             && ev.facility_id) park(a, ev.facility_id);
    if (ev.type === "aircraft_failure") a.state = "maintenance";
    styleAircraft(a);
  }
  if (ev.order_id) {
    const o = orders[ev.order_id] || (orders[ev.order_id] = { id: ev.order_id, t: ev.t });
    if (ev.type === "order_created") {
      o.urgency = ev.data.urgency; o.type = ev.data.order_type; o.dest = ev.data.dropoff_id;
    }
    o.status = { order_created: "pending", order_assigned: "assigned", order_queued: "queued",
      order_picked_up: "picked up", delivered: "delivered", order_failed: "failed",
      order_cancelled: "cancelled" }[ev.type] || o.status;
    if (ev.type === "assignment_updated") o.updated = (o.updated || 0) + 1;
    drawOrders();
  }
  if (ev.type === "grounded") banner("GROUNDED — weather no-fly window", "#424242");
  if (ev.type === "ungrounded") banner(null);
}
function drawOrders() {
  const list = Object.values(orders).sort((a, b) => b.t - a.t).slice(0, 14);
  $("orders").innerHTML = list.map((o) =>
    `<div class="o" data-id="${o.id}"><span style="color:${URG_COLOR[o.urgency] || "#000"}">●</span> ` +
    `${o.id} <span class="muted">${o.type || ""} → ${o.dest || ""}</span> <b>${o.status || ""}</b>` +
    (o.updated ? ` <span class="muted">(${o.updated} upd)</span>` : "") + "</div>").join("");
  document.querySelectorAll("#orders .o").forEach((d) => (d.onclick = () => inspect(d.dataset.id)));
}
async function inspect(id) {
  try {
    const { body } = await api("/v1/orders/" + id);
    const a = body.assignment || {};
    $("inspect").innerHTML =
      `<b>${id}</b> ${body.order_type} (${body.urgency}) ${body.pickup_id} → ${body.dropoff_id}<br>` +
      `status <b>${body.status}</b>; base ${a.base_id || "–"}, aircraft ${a.aircraft_id || "–"}<br>` +
      `ETA ${a.eta_delivery ? hhmm(a.eta_delivery) : "–"} (deadline ${hhmm(body.deadline)})` +
      (body.delivered_at ? `; delivered ${hhmm(body.delivered_at)}` : "") + "<br>" +
      `source <b>${a.source}</b>${a.job_id ? " (job " + a.job_id + ")" : ""}; ` +
      `energy ${a.energy_wh ? a.energy_wh.toFixed(0) + " Wh" : "–"}; ` +
      `AGL enforced ${a.agl_enforced}; waiver ${a.compliance ? a.compliance.waiver_m.toFixed(0) + " m" : "–"}`;
    for (const lp of a.legs || []) trajectory(lp.leg_ref).then((tr) => tr && highlight(tr));
  } catch (e) { $("inspect").textContent = e.message; }
}
let hl = [];
function highlight(tr) {
  hl.forEach((e) => viewer.entities.remove(e)); hl = [];
  hl.push(viewer.entities.add({ polyline: {
    positions: tr.geometry.coordinates.map((c) => Cesium.Cartesian3.fromDegrees(c[0], c[1], c[2] + 5)),
    width: 4, material: col("#FFD600", 0.9) } }));
}

// ── KPIs, traffic ────────────────────────────────────────────────────
async function refreshKpis() {
  try {
    const { body } = await api("/v1/kpis");
    const k = body.kpis, u = k.by_urgency, t = body.traffic, l = body.latency_ms;
    const f = (v, d = 1) => (v === null || v === undefined ? "–" : (+v).toFixed(d));
    const rows = [
      ["orders created / delivered", `${u.all.created} / ${u.all.delivered}`],
      ["<span class=em>emergency</span> p95 [min]", f(u.emergency.response_p95_min)],
      ["<span class=ur>urgent</span> p95 [min]", f(u.urgent.response_p95_min)],
      ["<span class=ro>routine</span> p95 [min]", f(u.routine.response_p95_min)],
      ["on time", u.all.on_time_share === null ? "–" : (100 * u.all.on_time_share).toFixed(1) + " %"],
      ["queue (now max)", `${k.queue_max}`],
      ["utilisation", (100 * k.utilisation_mean).toFixed(0) + " %"],
      ["deconfliction holds", `${t.holds ?? "–"} (${f((t.delay_s_total || 0) / 60, 0)} min)`],
      ["altitude changes / re-routes", `${t.altitude_changes ?? "–"} / ${t.reroute_requests ?? "–"}`],
      ["pad holding in air [min]", f((t.pad_holding_air_s || 0) / 60, 0)],
      ["API latency p95 [ms]", l.n ? f(l.p95, 2) : "–"],
    ];
    $("kpis").innerHTML = rows.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("");
  } catch (e) { /* banner */ }
}
async function refreshTraffic() {
  tubes.forEach((e) => viewer.entities.remove(e)); tubes.length = 0;
  zoneEntities.forEach((e) => viewer.entities.remove(e)); zoneEntities.length = 0;
  let body;
  try { body = (await api("/v1/traffic")).body; } catch (e) { return; }
  for (const z of body.zones || []) {
    const now = emuNow();
    const active = z.t0 <= now && now <= z.t1;
    zoneEntities.push(viewer.entities.add({
      position: Cesium.Cartesian3.fromDegrees(z.lon, z.lat),
      ellipse: { semiMajorAxis: z.radius_m, semiMinorAxis: z.radius_m,
                 material: col("#D50000", active ? 0.35 : 0.08),
                 classificationType: Cesium.ClassificationType.TERRAIN },
      description: `temporary zone ${z.label}: ${hhmm(z.t0)}–${hhmm(z.t1)}` }));
  }
  if (!$("t-tubes").checked) return;
  for (const r of body.reservations || []) {
    if (!r.leg_ref) continue;
    const tr = await trajectory(r.leg_ref);
    if (!tr) continue;
    tubes.push(viewer.entities.add({ polylineVolume: {
      positions: tr.geometry.coordinates.map((c) => Cesium.Cartesian3.fromDegrees(c[0], c[1], c[2] + r.alt_offset_m)),
      shape: [new Cesium.Cartesian2(-r.h_m, -r.v_m), new Cesium.Cartesian2(r.h_m, -r.v_m),
              new Cesium.Cartesian2(r.h_m, r.v_m), new Cesium.Cartesian2(-r.h_m, r.v_m)],
      material: col(r.tentative ? "#FFB300" : "#7E57C2", 0.18) } }));
  }
}

// ── static layers ────────────────────────────────────────────────────
function drawStatic() {
  for (const f of B.facilities) {
    viewer.entities.add({
      id: "fac:" + f.id,
      position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 5),
      point: { pixelSize: 5 + 2 * (f.level || 1), color: col(f.level >= 2 ? "#1565C0" : "#2E7D32"),
               outlineColor: Cesium.Color.WHITE, outlineWidth: 1.2,
               disableDepthTestDistance: Number.POSITIVE_INFINITY },
      description: `<b>${f.name}</b> (${f.id})<br>${f.typology}, pads ${f.pads}, blood bank ${f.blood}, lab ${f.lab}`,
    });
  }
  drawZones();
}
const zoneEnts = [];
function drawZones() {
  zoneEnts.forEach((e) => viewer.entities.remove(e)); zoneEnts.length = 0;
  if (!$("t-zones").checked) return;
  for (const z of B.zones) {
    zoneEnts.push(viewer.entities.add({
      polygon: { hierarchy: Cesium.Cartesian3.fromDegreesArray(z.ring.flat()),
                 material: col(PERM_COLOR[z.permission] || "#F9A825", 0.18),
                 classificationType: Cesium.ClassificationType.TERRAIN } }));
  }
}

// ── order injection ──────────────────────────────────────────────────
function showDest() {
  const d = dest ? (dest.id ? dest.id : `${dest.lat.toFixed(5)}, ${dest.lon.toFixed(5)}`) : "–";
  $("o-dest").textContent = (origin ? origin + " → " : "") + d;
  $("o-send").disabled = !dest;
}
function wirePicking() {
  const h = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas);
  const pick = (m, mod) => {
    const p = viewer.scene.pick(m.position);
    const id = p && p.id && p.id.id ? p.id.id : "";
    if (id.startsWith("fac:")) {
      if (mod === "alt") origin = id.slice(4); else dest = { id: id.slice(4) };
      showDest(); return;
    }
    if (mod === "shift") {
      const c = viewer.camera.pickEllipsoid(m.position) || viewer.scene.pickPosition(m.position);
      if (!c) return;
      const g = Cesium.Cartographic.fromCartesian(c);
      dest = { lat: Cesium.Math.toDegrees(g.latitude), lon: Cesium.Math.toDegrees(g.longitude) };
      showDest();
    }
  };
  h.setInputAction((m) => pick(m, ""), Cesium.ScreenSpaceEventType.LEFT_CLICK);
  h.setInputAction((m) => pick(m, "shift"), Cesium.ScreenSpaceEventType.LEFT_CLICK, Cesium.KeyboardEventModifier.SHIFT);
  h.setInputAction((m) => pick(m, "alt"), Cesium.ScreenSpaceEventType.LEFT_CLICK, Cesium.KeyboardEventModifier.ALT);
}
async function sendOrder() {
  const body = { order_type: $("o-type").value, urgency: $("o-urg").value,
                 payload_kg: parseFloat($("o-kg").value), client_ref: "opstwin" };
  if (dest.id) body.destination_facility_id = dest.id; else body.destination_latlon = { lat: dest.lat, lon: dest.lon };
  if (origin) body.origin_facility_id = origin;
  try {
    const { status, body: a } = await api("/v1/orders", { method: "POST", body: JSON.stringify(body) });
    $("o-result").innerHTML = `${status} · <b>${a.order_id}</b> ${a.status}, base ${a.base_id || "–"}, ` +
      `aircraft ${a.aircraft_id || "–"}, ETA ${a.eta_delivery ? hhmm(a.eta_delivery) : "–"}, ` +
      `source <b>${a.source}</b>${a.job_id ? " (optimising: " + a.job_id + ")" : ""}, ${a.latency_ms.toFixed(2)} ms`;
    inspect(a.order_id);
  } catch (e) { $("o-result").textContent = "refused: " + e.message; }
}

// ── scenario ─────────────────────────────────────────────────────────
async function loadScenario() {
  const s = { ...SCENARIOS[$("scen").value], seed: parseInt($("seed").value || "0", 10) };
  try {
    const { body } = await api("/v1/sim/scenario", { method: "POST", body: JSON.stringify(s) });
    $("scen-info").textContent = `${body.name}: ${body.n_generated_orders} orders generated, fleet ` +
      `${Object.values(body.fleet).reduce((a, b) => a + b, 0)}, ${body.background_flights} background flights, ` +
      `${body.no_fly_windows.length} no-fly windows. Synthetic: ${body.synthetic_inputs.join(", ") || "none"}`;
    for (const id of Object.keys(aircraft)) { viewer.entities.remove(aircraft[id].entity); delete aircraft[id]; }
    for (const id of Object.keys(orders)) delete orders[id];
    drawOrders(); await refreshAll();
  } catch (e) { $("scen-info").textContent = "scenario refused: " + e.message; }
}

// ── recording ────────────────────────────────────────────────────────
let rec = null, chunks = [];
function toggleRecording() {
  if (rec) { rec.stop(); return; }
  const stream = viewer.scene.canvas.captureStream(30);
  rec = new MediaRecorder(stream, { mimeType: "video/webm" });
  chunks = [];
  rec.ondataavailable = (e) => chunks.push(e.data);
  rec.onstop = () => {
    const url = URL.createObjectURL(new Blob(chunks, { type: "video/webm" }));
    const a = document.createElement("a");
    a.href = url; a.download = `raptor-opstwin-${Date.now()}.webm`; a.click();
    rec = null; $("rec").textContent = "● record"; $("rec-info").textContent = "saved";
  };
  rec.start(1000);
  $("rec").textContent = "■ stop"; $("rec-info").textContent = "recording the 3D view…";
}

// ── wiring ───────────────────────────────────────────────────────────
async function refreshAll() {
  try {
    const { body: h } = await api("/v1/health");
    $("svc").textContent = `service ok · RAPTOR ${h.raptor_version} · schema ${h.schema_version} · ` +
      `events ${h.event_schema_version} · legs ${h.n_legs} (${h.ceiling_m} m, AGL enforced: ${h.agl_enforced}) · ` +
      `scenario ${h.scenario}`;
  } catch (e) { $("svc").textContent = "service unreachable at " + API; }
  await Promise.all([syncClock(), refreshFleet(), refreshKpis()]);
}
function wire() {
  $("api").textContent = API;
  $("c-start").onclick = () => clockCmd({ action: "start", mode: "realtime" });
  $("c-pause").onclick = () => clockCmd({ action: "pause" });
  $("c-step").onclick = () => clockCmd({ action: "step", step_s: 600 });
  document.querySelectorAll("button[data-speed]").forEach((b) =>
    (b.onclick = () => clockCmd({ action: "start", mode: "realtime", speed: parseFloat(b.dataset.speed) })));
  $("scen-load").onclick = loadScenario;
  $("o-send").onclick = sendOrder;
  $("rec").onclick = toggleRecording;
  $("t-zones").onchange = drawZones;
  $("t-tubes").onchange = refreshTraffic;
  ["t-trails", "t-labels"].forEach((i) => ($(i).onchange = () => Object.values(aircraft).forEach(styleAircraft)));
  setInterval(syncClock, 1000);
  setInterval(refreshKpis, 2000);
  setInterval(refreshTraffic, 3000);
  setInterval(() => { $("clock-t").textContent = $("clock-t").textContent.replace(/^day \d+ \d\d:\d\d/, hhmm(emuNow())); }, 250);
}

async function main() {
  const [bundle, demBuf] = await Promise.all([
    fetch("data/bundle.json").then((r) => r.json()),
    fetch("data/dem.bin").then((r) => r.arrayBuffer())]);
  B = bundle; DEM = new Float32Array(demBuf);
  B.facilities.forEach((f) => (facById[f.id] = f));
  epoch = Cesium.JulianDate.fromIso8601(B.epoch);
  Cesium.Ion.defaultAccessToken = "";
  viewer = new Cesium.Viewer("cesium", {
    terrainProvider: terrainProvider(),
    baseLayer: new Cesium.ImageryLayer(new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/" })),
    baseLayerPicker: false, geocoder: false, homeButton: true, sceneModePicker: false,
    navigationHelpButton: false, fullscreenButton: true, infoBox: true, selectionIndicator: true,
    timeline: true, animation: false, shouldAnimate: false,
  });
  viewer.scene.globe.depthTestAgainstTerrain = false;
  if ("verticalExaggeration" in viewer.scene) viewer.scene.verticalExaggeration = EXAGGERATION;
  else viewer.scene.globe.terrainExaggeration = EXAGGERATION;
  viewer.clock.clockRange = Cesium.ClockRange.UNBOUNDED;
  viewer.camera.setView({
    destination: Cesium.Cartesian3.fromDegrees(-78.50, -0.50, 30000),
    orientation: { heading: 0, pitch: Cesium.Math.toRadians(-40), roll: 0 } });
  viewer.creditDisplay.addStaticCredit(new Cesium.Credit("Map tiles © OpenStreetMap contributors"));
  drawStatic(); wire(); wirePicking();
  $("loading").hidden = true;
  connect();
}

main().catch((e) => { $("loading").textContent = "Failed to load: " + e; console.error(e); });
