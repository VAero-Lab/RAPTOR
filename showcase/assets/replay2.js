/* RAPTOR showcase: Product 2 recorded sessions in 3D.
 *
 * Replays what the live service sent during scripted sessions
 * (scripts/record_sessions.py): its event stream, the 4D trajectories it
 * served, its reservations and KPI snapshots. Nothing is re-simulated.
 */
(function () {
  "use strict";
  const { $, esc, hhmm, col } = RS;
  const STATE = {
    flying: ["#1565C0", "flying"], holding: ["#C2185B", "holding (hover or pad)"],
    waiting: ["#F9A825", "waiting for a slot"], idle: ["#607D8B", "idle at base"],
    preparing: ["#2E7D32", "pre-flight / service"], servicing: ["#2E7D32", "pre-flight / service"],
    swapping: ["#8D6E63", "battery swap"], charging: ["#8D6E63", "battery swap"],
    maintenance: ["#111111", "failed / maintenance"],
  };
  const URG = { emergency: "#C62828", urgent: "#EF6C00", routine: "#1565C0" };
  const OK_STATUS = { order_created: "new", order_queued: "queued", order_assigned: "assigned",
    order_picked_up: "picked up", delivered: "delivered", order_failed: "failed" };
  const ORDER_KIND = { emergency_kit: "emergency kit", blood_product: "blood", medication: "medication",
    lab_sample: "lab sample" };

  let W = null, ST = null, viewer = null, epoch = null;
  let S = null, ents = [], ac = {}, tubes = new Map(), view = {};
  const fac = {};

  const at = (t) => Cesium.JulianDate.addSeconds(epoch, t, new Cesium.JulianDate());
  const now = () => Cesium.JulianDate.secondsDifference(viewer.clock.currentTime, epoch);
  const add = (spec) => { const e = viewer.entities.add(spec); ents.push(e); return e; };
  const facName = (id) => (fac[id] ? fac[id].name : String(id || "").replace(/^pt-0*/, "point "));
  const abbr = (id) => {
    const [b, n] = id.split("#");
    return b.replace(/^h-/, "").split("-").filter((w) => w.length > 2).map((w) => w[0].toUpperCase()).join("") + n;
  };
  function bisect(arr, t, key = (x) => x) {
    let lo = 0, hi = arr.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (key(arr[m]) <= t) lo = m + 1; else hi = m; }
    return lo;
  }
  function during(t0, t1) {
    return new Cesium.TimeIntervalCollection([new Cesium.TimeInterval({ start: at(t0), stop: at(t1) })]);
  }

  // ── static: facilities ─────────────────────────────────────────────
  function drawFacilities() {
    const bases = new Set(ST.design.open_bases);
    for (const f of ST.facilities) {
      const isBase = bases.has(f.id);
      viewer.entities.add({
        position: Cesium.Cartesian3.fromDegrees(f.lon, f.lat, f.elev + 8),
        point: { pixelSize: isBase ? 13 : 6 + 1.5 * (f.level || 1), color: col(isBase ? "#ffffff" : "#33691E"),
                 outlineColor: col(isBase ? "#111111" : "#ffffff"), outlineWidth: isBase ? 3 : 1.5,
                 disableDepthTestDistance: Number.POSITIVE_INFINITY },
        label: isBase ? { text: f.name + " · base", font: "600 13px system-ui, sans-serif",
                 pixelOffset: new Cesium.Cartesian2(12, -12), horizontalOrigin: Cesium.HorizontalOrigin.LEFT,
                 fillColor: Cesium.Color.BLACK, showBackground: true, backgroundColor: col("#ffffff", 0.85),
                 disableDepthTestDistance: Number.POSITIVE_INFINITY } : undefined,
        description: `<b>${esc(f.name)}</b>${isBase ? " · drone base" : ""}<br>${esc(f.typology)} (care level ${esc(f.level)})` +
          `<br>pads ${esc(f.pads)}, hours ${esc(f.hours)}, blood bank ${f.blood ? "yes" : "no"}, lab ${f.lab ? "yes" : "no"}` +
          (f.synthetic && f.synthetic.length ? `<br><span class="muted">synthetic attributes: ${esc(f.synthetic.join(", "))}</span>` : ""),
      });
    }
  }

  // ── aircraft tracks from the event stream ──────────────────────────
  function buildAircraft() {
    const T = S.traj;
    for (const a of S.fleet0) ac[a.id] = { id: a.id, base: a.base_id, pts: [[0, a.lon, a.lat, a.alt_amsl + 8]], st: [[0, "idle", 1]] };
    const ensure = (id, base) => {
      if (!ac[id]) {
        const f = fac[base] || { lon: -78.5, lat: -0.2, elev: 2800 };
        ac[id] = { id, base, pts: [[0, f.lon, f.lat, f.elev + 8]], st: [[0, "idle", 1]] };
      }
      return ac[id];
    };
    const push = (a, p) => {                 // same time: the later sample wins
      const last = a.pts[a.pts.length - 1];
      if (last && Math.abs(last[0] - p[0]) < 1e-3) a.pts[a.pts.length - 1] = p;
      else if (!last || p[0] > last[0]) a.pts.push(p);
    };
    for (const e of S.events) {
      if (!e.aircraft_id) continue;
      const a = ensure(e.aircraft_id, e.base_id), d = e.data || {};
      const state = e.type === "aircraft_failure" ? "maintenance" : d.state;
      if (state || e.soc !== undefined) {
        const prev = a.st[a.st.length - 1];
        a.st.push([e.t, state || prev[1], e.soc !== undefined ? e.soc : prev[2]]);
      }
      if (e.type === "takeoff" && e.traj && T[e.traj]) {
        const tr = T[e.traj], off = tr.t, c = tr.c;
        const Tl = off[off.length - 1] || 1;
        const dur = Math.max((d.eta_s || e.t + Tl) - e.t, 1), k = dur / Tl, dz = d.alt_offset_m || 0;
        const here = a.pts[a.pts.length - 1];
        push(a, [e.t, here[1], here[2], here[3]]);
        c.forEach((p, i) => push(a, [e.t + off[i] * k, p[0], p[1], p[2] + (i > 0 && i < c.length - 1 ? dz : 0) + 8]));
      } else if (e.type === "pad_wait" && d.in_air) {
        const here = a.pts[a.pts.length - 1];
        push(a, [e.t, here[1], here[2], here[3] + 45]);
        push(a, [d.until, here[1], here[2], here[3] + 45]);
      } else if (e.type === "landing") {
        const here = a.pts[a.pts.length - 1], f = fac[e.facility_id];
        push(a, f ? [e.t, f.lon, f.lat, f.elev + 8] : [e.t, here[1], here[2], here[3]]);
      }
    }
    for (const a of Object.values(ac)) {
      const pos = new Cesium.SampledPositionProperty();
      pos.setInterpolationOptions({ interpolationDegree: 1, interpolationAlgorithm: Cesium.LinearApproximation });
      pos.addSamples(a.pts.map((p) => at(p[0])), a.pts.map((p) => Cesium.Cartesian3.fromDegrees(p[1], p[2], p[3])));
      pos.forwardExtrapolationType = Cesium.ExtrapolationType.HOLD;
      pos.backwardExtrapolationType = Cesium.ExtrapolationType.HOLD;
      a.cur = a.st[0];
      a.label = abbr(a.id);
      a.entity = add({
        position: pos,
        point: { pixelSize: 11, color: new Cesium.CallbackProperty(() => col(STATE[a.cur[1]] ? STATE[a.cur[1]][0] : "#000"), false),
                 outlineColor: Cesium.Color.WHITE, outlineWidth: 2, disableDepthTestDistance: Number.POSITIVE_INFINITY },
        label: { text: new Cesium.CallbackProperty(() => `${a.label} ${Math.round(100 * a.cur[2])}%` +
                   (a.cur[1] === "maintenance" ? " FAILED" : ""), false),
                 font: "600 12px system-ui, sans-serif", pixelOffset: new Cesium.Cartesian2(10, -10),
                 horizontalOrigin: Cesium.HorizontalOrigin.LEFT, fillColor: Cesium.Color.BLACK,
                 showBackground: true, backgroundColor: col("#ffffff", 0.78),
                 distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 60000),
                 show: $("t-labels").checked, disableDepthTestDistance: Number.POSITIVE_INFINITY },
        path: { show: $("t-trails").checked, leadTime: 0, trailTime: 900, width: 2, material: col("#0D47A1", 0.55) },
        description: new Cesium.CallbackProperty(() =>
          `<b>Aircraft ${esc(a.id)}</b><br>base ${esc(facName(a.base))}<br>state <b>${esc(STATE[a.cur[1]] ? STATE[a.cur[1]][1] : a.cur[1])}</b>, ` +
          `battery ${Math.round(100 * a.cur[2])} %`, false),
      });
    }
  }

  // ── airspace: reservations, background traffic, temporary zones ────
  function buildAirspace() {
    for (const r of S.reservations) {
      if (r.kind !== "background" || !r.c) continue;
      const heli = r.owner.startsWith("heli");
      const pos = new Cesium.SampledPositionProperty();
      pos.addSamples(r.ct.map(at), r.c.map((p) => Cesium.Cartesian3.fromDegrees(p[0], p[1], p[2])));
      add({ availability: during(r.t0, r.t1), position: pos,
        point: { pixelSize: heli ? 13 : 9, color: col(heli ? "#B71C1C" : "#4E342E"), outlineColor: Cesium.Color.WHITE,
                 outlineWidth: 2, disableDepthTestDistance: Number.POSITIVE_INFINITY },
        label: { text: heli ? "helicopter" : "other drone", font: "12px system-ui, sans-serif",
                 pixelOffset: new Cesium.Cartesian2(10, 10), horizontalOrigin: Cesium.HorizontalOrigin.LEFT,
                 fillColor: col(heli ? "#B71C1C" : "#4E342E"), showBackground: true, backgroundColor: col("#ffffff", 0.78),
                 disableDepthTestDistance: Number.POSITIVE_INFINITY },
        path: { leadTime: 0, trailTime: 600, width: 2, material: col(heli ? "#B71C1C" : "#4E342E", 0.5) },
        description: `<b>${heli ? "Helicopter" : "Other operator's drone"}</b> (${esc(r.owner)})<br>` +
          `${hhmm(r.t0)}–${hhmm(r.t1)}, reserved before any fleet leg; tube ±${r.h_m} m horizontal, ±${r.v_m} m vertical. Synthetic.` });
    }
    for (const z of S.zones) {
      const g = view.h(z.lat, z.lon);
      add({ availability: during(z.t0, z.t1), position: Cesium.Cartesian3.fromDegrees(z.lon, z.lat, g),
        ellipse: { semiMajorAxis: z.radius_m, semiMinorAxis: z.radius_m, height: g - 50, extrudedHeight: g + 500,
                   material: col("#D50000", 0.28), outline: true, outlineColor: col("#D50000", 0.9) },
        label: { text: "temporary no-fly zone", font: "600 13px system-ui, sans-serif", fillColor: col("#B71C1C"),
                 showBackground: true, backgroundColor: col("#ffffff", 0.85), pixelOffset: new Cesium.Cartesian2(0, -30),
                 disableDepthTestDistance: Number.POSITIVE_INFINITY },
        description: `<b>Temporary no-fly zone</b><br>${hhmm(z.t0)}–${hhmm(z.t1)}, radius ${(z.radius_m / 1000).toFixed(1)} km. ` +
          "Legs that would cross it while active are held. Synthetic." });
    }
  }
  function tubeEntity(r) {
    if (r.kind === "background") {
      return viewer.entities.add({ polylineVolume: {
        positions: r.c.map((p) => Cesium.Cartesian3.fromDegrees(p[0], p[1], p[2])),
        shape: box(r.h_m, r.v_m), material: col(r.owner.startsWith("heli") ? "#E53935" : "#6D4C41", 0.16) } });
    }
    const tr = S.traj[r.traj];
    if (!tr) return null;
    const c = tr.c, dz = r.alt_offset_m || 0;
    return viewer.entities.add({ polylineVolume: {
      positions: c.map((p, i) => Cesium.Cartesian3.fromDegrees(p[0], p[1], p[2] + (i > 0 && i < c.length - 1 ? dz : 0) + 8)),
      shape: box(r.h_m / 2, r.v_m / 2), material: col(r.tentative ? "#FFB300" : "#7E57C2", 0.2) } });
  }
  function box(h, v) {
    return [new Cesium.Cartesian2(-h, -v), new Cesium.Cartesian2(h, -v), new Cesium.Cartesian2(h, v), new Cesium.Cartesian2(-h, v)];
  }
  function updateTubes(t) {
    const want = new Set();
    if ($("t-tubes").checked) {
      S.reservations.forEach((r, i) => { if (r.t0 <= t && t <= r.t1) want.add(i); });
    }
    for (const [i, e] of tubes) if (!want.has(i)) { if (e) viewer.entities.remove(e); tubes.delete(i); }
    for (const i of want) if (!tubes.has(i)) tubes.set(i, tubeEntity(S.reservations[i]));
  }

  // ── unmapped points: estimate first, optimised route later ──────────
  function buildInjected() {
    S.injected.forEach((x, k) => {
      const g = view.h(x.lat, x.lon), end = S.t_end;
      add({ availability: during(x.t, end), position: Cesium.Cartesian3.fromDegrees(x.lon, x.lat, g + 10),
        point: { pixelSize: 14, color: col("#FFD600"), outlineColor: Cesium.Color.BLACK, outlineWidth: 3,
                 disableDepthTestDistance: Number.POSITIVE_INFINITY },
        label: { text: `unmapped point ${k + 1}`, font: "600 13px system-ui, sans-serif", fillColor: Cesium.Color.BLACK,
                 showBackground: true, backgroundColor: col("#FFD600", 0.9), pixelOffset: new Cesium.Cartesian2(14, 14),
                 horizontalOrigin: Cesium.HorizontalOrigin.LEFT, disableDepthTestDistance: Number.POSITIVE_INFINITY },
        description: calloutHtml(x, k) });
      const line = (key, t0, t1, mat, w) => {
        const tr = S.traj[key];
        if (!tr) return;
        add({ availability: during(t0, t1), polyline: {
          positions: tr.c.map((p) => Cesium.Cartesian3.fromDegrees(p[0], p[1], p[2] + 8)), width: w, material: mat } });
      };
      const tOpt = x.t_optimised || end;
      x.est.forEach((key) => line(key, x.t, tOpt, new Cesium.PolylineDashMaterialProperty({ color: col("#E65100"), dashLength: 14 }), 3));
      x.opt.forEach((key) => line(key, tOpt, Math.min(tOpt + 4 * 3600, end), new Cesium.PolylineOutlineMaterialProperty({
        color: col("#FFD600"), outlineColor: col("#111111"), outlineWidth: 1.5 }), 5));
    });
  }
  function calloutHtml(x, k) {
    const opt = x.t_optimised ? `<br>The optimised, terrain-aware route arrived <b>${Math.round(x.job_wall_s)} s</b> later ` +
      `(${hhmm(x.t_optimised)}) and replaced the estimate${x.final_eta ? `; delivery ETA ${hhmm(x.final_eta)}` : ""}.` : "";
    return `<b>Unmapped point ${k + 1}</b> (order ${esc(x.order_id)})<br>No precomputed route exists. The service answered in ` +
      `<b>${x.latency_ms.toFixed(1)} ms</b> on a straight-line estimate (dashed orange, status ${esc(x.status)}).${opt} ` +
      `Final route: yellow.`;
  }

  // ── what the panel shows at time t ──────────────────────────────────
  function buildIndex() {
    const I = { created: [], delivered: [], holds: [], log: [], orders: {} };
    const inj = new Map(S.injected.map((x, k) => [x.order_id, [x, k]]));
    for (const e of S.events) {
      const d = e.data || {};
      if (e.type === "order_created") {
        I.created.push(e.t);
        I.orders[e.order_id] = { id: e.order_id, t: e.t, urg: d.urgency, kind: d.order_type, to: d.dropoff_id, st: [[e.t, "new"]] };
        if (inj.has(e.order_id)) {
          const [x, k] = inj.get(e.order_id);
          I.log.push([e.t, "inj", `Order to unmapped point ${k + 1}: answered in ${x.latency_ms.toFixed(1)} ms on a straight-line estimate.`]);
        }
      } else if (e.order_id && OK_STATUS[e.type] && I.orders[e.order_id]) {
        I.orders[e.order_id].st.push([e.t, OK_STATUS[e.type]]);
      }
      if (e.type === "delivered") {
        I.delivered.push(e.t);
        if (d.urgency === "emergency" || d.on_time === false) {
          I.log.push([e.t, d.on_time === false ? "late" : "em",
            `${d.on_time === false ? "Late: " : ""}${ORDER_KIND[d.order_type] || d.order_type} (${d.urgency}) delivered to ` +
            `${facName(e.facility_id)} in ${(d.response_s / 60).toFixed(0)} min.`]);
        }
      } else if (e.type === "traffic_hold") {
        I.holds.push(e.t);
        I.log.push([e.t, "hold", `${abbr(e.aircraft_id)} held ${((d.until - e.t) / 60).toFixed(1)} min before take-off: ` +
          `${d.reason || "4D conflict"}.`]);
      } else if (e.type === "pad_wait" && d.in_air) {
        I.log.push([e.t, d.priority ? "prio" : "hover", d.priority
          ? `${abbr(e.aircraft_id)} lands with priority at ${facName(e.facility_id)}: hovering longer would breach the battery reserve.`
          : `${abbr(e.aircraft_id)} hovers ${((d.until - e.t) / 60).toFixed(1)} min over ${facName(e.facility_id)}: pad busy.`]);
      } else if (e.type === "aircraft_failure") {
        I.log.push([e.t, "fail", `${abbr(e.aircraft_id)} failed at ${facName(e.base_id)}. Its orders return to the dispatcher.`]);
      } else if (e.type === "aircraft_repaired") {
        I.log.push([e.t, "info", `${abbr(e.aircraft_id)} back in service.`]);
      } else if (e.type === "assignment_updated" && /optimi[sz]ed/.test(d.reason || "") && inj.has(e.order_id)) {
        const [x, k] = inj.get(e.order_id);
        I.log.push([e.t, "inj", `Optimised route for unmapped point ${k + 1} arrived after ${Math.round(x.job_wall_s)} s and replaced the estimate.`]);
      } else if (e.type === "grounded") {
        I.log.push([e.t, "fail", "Fleet grounded: weather no-fly window."]);
      }
    }
    for (const r of S.reservations) {
      if (r.kind === "background" && r.owner.startsWith("heli")) I.log.push([r.t0, "info", "Helicopter departs; its tube is reserved first."]);
    }
    for (const z of S.zones) {
      I.log.push([z.t0, "fail", `Temporary no-fly zone active until ${hhmm(z.t1)}.`]);
    }
    I.log.sort((a, b) => a[0] - b[0]);
    I.ordersByT = Object.values(I.orders).sort((a, b) => a.t - b.t);
    return I;
  }
  let IX = null, lastPanel = -1, lastLogN = -1;

  function tick() {
    if (!S) return;
    const t = now();
    for (const a of Object.values(ac)) a.cur = a.st[Math.max(bisect(a.st, t, (x) => x[0]) - 1, 0)];
    $("clock").textContent = hhmm(t);
    if (Math.abs(t - lastPanel) < 20 && lastPanel >= 0) return;   // panel at most every 20 emulated s
    lastPanel = t;
    updateTubes(t);
    const nc = bisect(IX.created, t), nd = bisect(IX.delivered, t), nh = bisect(IX.holds, t);
    const air = Object.values(ac).filter((a) => a.cur[1] === "flying" || a.cur[1] === "holding").length;
    const failed = Object.values(ac).filter((a) => a.cur[1] === "maintenance").length;
    $("hud-sub").textContent = `${air} airborne · ${nc - nd} open orders`;
    $("now").innerHTML = [["orders received", nc], ["delivered", nd], ["open", nc - nd],
      ["aircraft airborne", air], ["departure holds", nh], ["aircraft failed", failed]]
      .map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join("");
    const nl = bisect(IX.log, t, (x) => x[0]);
    if (nl !== lastLogN) {
      lastLogN = nl;
      $("log").innerHTML = IX.log.slice(Math.max(nl - 8, 0), nl).reverse()
        .map(([tt, k, s]) => `<li class="${k}"><time>${hhmm(tt)}</time> ${esc(s)}</li>`).join("") ||
        '<li class="muted">Nothing notable yet.</li>';
    }
    const k = S.kpis[Math.max(bisect(S.kpis, t, (x) => x.t) - 1, 0)];
    const f = (v, d = 1) => (v === null || v === undefined ? "–" : (+v).toFixed(d));
    $("kpis").innerHTML = [
      ["on time", k.on_time === null ? "–" : f(100 * k.on_time, 1) + " %"],
      ['<i class="sw" style="background:#C62828"></i>emergency p95', f(k.p95.emergency) + " min"],
      ['<i class="sw" style="background:#EF6C00"></i>urgent p95', f(k.p95.urgent) + " min"],
      ['<i class="sw" style="background:#1565C0"></i>routine p95', f(k.p95.routine) + " min"],
      ["utilisation", f(100 * k.utilisation, 0) + " %"],
      ["holds / total delay", `${k.holds ?? "–"} / ${f(k.delay_min, 0)} min`],
      ["altitude changes / re-routes", `${k.altitude_changes ?? "–"} / ${k.reroutes ?? "–"}`],
      ["hovering over busy pads", f(k.pad_air_min, 0) + " min"],
      ["priority landings (reserve)", k.priority_landings ?? "–"],
      ["landings below 15 % reserve", k.below_reserve ?? "–"],
    ].map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("") +
      `<tr><td colspan="2" class="muted">snapshot at ${hhmm(k.t)}</td></tr>`;
    const recent = IX.ordersByT.slice(Math.max(bisect(IX.ordersByT, t, (o) => o.t) - 6, 0), bisect(IX.ordersByT, t, (o) => o.t)).reverse();
    $("orders").innerHTML = recent.map((o) => {
      const st = o.st[Math.max(bisect(o.st, t, (x) => x[0]) - 1, 0)][1];
      return `<li><i class="sw" style="background:${URG[o.urg] || "#888"}"></i><span>${esc(ORDER_KIND[o.kind] || o.kind)} → ${esc(facName(o.to))}</span>` +
        `<b class="st-${st.replace(" ", "")}">${esc(st)}</b></li>`;
    }).join("");
    const c = S.injected.findIndex((x) => t >= x.t && t <= (x.t_optimised || x.t) + 1500);
    $("callout").hidden = c < 0;
    if (c >= 0) $("callout").innerHTML = calloutHtml(S.injected[c], c);
  }

  // ── session switching ──────────────────────────────────────────────
  async function load(name) {
    const meta = W.find((s) => s.name === name) || W[0];
    document.querySelectorAll("#sessions button").forEach((b) => b.classList.toggle("on", b.dataset.n === meta.name));
    for (const e of ents) viewer.entities.remove(e);
    for (const e of tubes.values()) if (e) viewer.entities.remove(e);
    ents = []; ac = {}; tubes = new Map(); S = null;
    $("story").textContent = meta.story;
    S = await RS.fetchJSON(`replay/sessions/${meta.name}.json`, meta.title);
    RS.status("Building the session…");
    IX = buildIndex();
    buildAircraft(); buildAirspace(); buildInjected();
    lastPanel = -1; lastLogN = -1;
    $("chapters").innerHTML = S.chapters.map((c) => `<button type="button" data-t="${c.t}">${esc(c.label)}</button>`).join("");
    $("chapters").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      viewer.clock.currentTime = at(+b.dataset.t); viewer.clock.shouldAnimate = true; RS.markClock();
    }));
    const info = S.info;
    $("sinfo").textContent = `${info.n_generated_orders} generated orders, ` +
      `${Object.values(info.fleet).reduce((a, b) => a + b, 0)} aircraft at ${info.open_bases.length} bases` +
      (info.background_flights ? `, ${info.background_flights} background flights` : "") +
      (info.temp_zones ? `, ${info.temp_zones} temporary zone` : "") +
      `. Synthetic inputs: ${info.synthetic_inputs.join(", ") || "none"}. Service: RAPTOR ${S.health.raptor_version}, ` +
      `${S.health.n_legs} legs at ${S.health.ceiling_m} m.`;
    $("t-tubes").checked = name === "congestion" || name === "nominal";
    viewer.clock.startTime = at(0);
    viewer.clock.stopTime = at(S.t_end);
    viewer.clock.clockRange = Cesium.ClockRange.CLAMPED;
    viewer.clock.currentTime = at(S.chapters[0].t);
    viewer.timeline.zoomTo(at(5 * 3600), at(Math.min(S.t_end, 23 * 3600)));
    viewer.clock.shouldAnimate = true;
    RS.markClock();
    RS.status(null);
    tick();
  }

  function legend() {
    const seen = new Set();
    $("legend").innerHTML = Object.values(STATE).filter(([c, l]) => !seen.has(l) && seen.add(l))
      .map(([c, l]) => `<li><i class="sw dot" style="background:${c}"></i>${l}</li>`).join("") +
      `<li><i class="sw" style="background:#7E57C2;opacity:.6"></i>4D reservation (tube)</li>` +
      `<li><i class="sw" style="background:#FFB300;opacity:.7"></i>reservation granted with a delay</li>` +
      `<li><i class="sw dot" style="background:#B71C1C"></i>helicopter · <i class="sw dot" style="background:#4E342E"></i>other drone</li>` +
      `<li><i class="sw" style="background:#E65100"></i>straight-line estimate · <i class="sw" style="background:#FFD600"></i>optimised route</li>` +
      `<li><i class="sw" style="background:#C62828;opacity:.5"></i>prohibited zone · <i class="sw" style="background:#EF6C00;opacity:.5"></i>permit needed</li>`;
  }

  async function main() {
    [ST, W] = await Promise.all([RS.fetchJSON("replay/static.json", "facilities"),
                                 RS.fetchJSON("replay/sessions/index.json", "sessions")]);
    ST.facilities.forEach((f) => (fac[f.id] = f));
    view = await RS.scene(ST.dem);
    viewer = view.viewer;
    epoch = Cesium.JulianDate.fromIso8601(ST.epoch);
    drawFacilities();
    legend();
    RS.markClock = RS.clockControls(viewer, [30, 120, 600, 1800], 120);
    $("sessions").innerHTML = W.map((s) => `<button type="button" data-n="${s.name}">${esc(s.title)}</button>`).join("");
    $("sessions").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { location.hash = b.dataset.n; }));
    $("t-zones").addEventListener("change", () => (view.zones.show = $("t-zones").checked));
    $("t-places").addEventListener("change", () => view.places.forEach((p) => (p.show = $("t-places").checked)));
    $("t-trails").addEventListener("change", () => Object.values(ac).forEach((a) => (a.entity.path.show = $("t-trails").checked)));
    $("t-labels").addEventListener("change", () => Object.values(ac).forEach((a) => (a.entity.label.show = $("t-labels").checked)));
    $("t-tubes").addEventListener("change", () => { lastPanel = -1; });
    viewer.clock.onTick.addEventListener(RS.guard(tick));
    const route = () => load((location.hash || "").slice(1) || "nominal").catch((e) => RS.fail(e.message));
    window.addEventListener("hashchange", route);
    await route();
  }
  main().catch((e) => RS.fail(e.message));
})();
