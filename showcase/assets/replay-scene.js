/* RAPTOR showcase: the 3D scene both replay pages share.
 *
 * CesiumJS comes from cdn.jsdelivr.net; everything else from this folder:
 * terrain from replay/dem.json (CustomHeightmapTerrainProvider), the map
 * from replay/basemap.jpg and the airspace zones from replay/zones.png.
 * The images are fetched and decoded here and cut into tiles by a small
 * imagery provider, so nothing depends on a tile server or an ion token.
 */
(function () {
  "use strict";
  const RS = (window.RS = {});
  const CDN = "https://cdn.jsdelivr.net/npm/cesium@1.123.0/Build/Cesium/";

  /* Cesium's web workers. Loaded from the CDN they fail inside the artifact
   * frame (a module worker may not import from another host), so the terrain
   * and every geometry never arrive. The page sets CESIUM_BASE_URL to its own
   * folder, so Cesium starts each worker from its bundled copy of all workers
   * (globalThis.CESIUM_WORKERS, shipped inside Cesium.js) with a blob of
   *   importScripts("blob:…"); CesiumWorkers["name"]();
   * Here that blob is rewritten to carry the bundle's source inline, so the
   * worker needs no further load at all. */
  if (globalThis.CESIUM_WORKERS && window.Blob) {
    const NativeBlob = window.Blob;
    const re = /importScripts\("blob:[^"]+"\);\s*CesiumWorkers\["([\w$]+)"\]\(\);/;
    const Patched = function Blob(parts, opts) {
      if (parts && parts.length === 1 && typeof parts[0] === "string" && parts[0].length < 400) {
        const m = parts[0].match(re);
        if (m) parts = [globalThis.CESIUM_WORKERS + `\nCesiumWorkers["${m[1]}"]();\n`];
      }
      return new NativeBlob(parts, opts);
    };
    Patched.prototype = NativeBlob.prototype;
    window.Blob = Patched;
  }
  /* Cesium places the sun for lighting with the IAU 2006 precession tables
   * (Assets/IAU2006_XYS/*.json), which this folder does not ship: every page
   * logged a harmless 404 and fell back to the approximate TEME transform.
   * Use that fallback from the start. */
  if (window.Cesium && Cesium.Transforms) Cesium.Transforms.computeIcrfToFixedMatrix = () => undefined;
  const $ = (RS.$ = (id) => document.getElementById(id));
  const EXAGGERATION = 1.5;

  RS.esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  RS.hhmm = (t) => {
    const d = Math.floor(t / 86400), s = t - 86400 * d;
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
    return (d ? `day ${d + 1} ` : "") + `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
  };
  RS.small = () => Math.min(window.innerWidth, window.innerHeight) < 700;

  // ── status and errors, shown on the page ───────────────────────────
  RS.status = (msg) => { const s = $("status"); if (!s) return; s.hidden = !msg; s.textContent = msg || ""; };
  RS.fail = (msg) => {
    const s = $("status");
    if (!s) return;
    s.hidden = false;
    s.classList.add("error");
    s.textContent = "The 3D view stopped: " + msg;
  };
  // ── diagnostics: what the browser blocked or never finished ────────
  const D = (RS.diag = { frames: 0, ticks: 0, terrain: 0, imagery: 0, csp: [], errors: [], console: [],
                         workers: {}, t0: Date.now() });
  document.addEventListener("securitypolicyviolation", (e) =>
    D.csp.push(`${e.violatedDirective || e.effectiveDirective} blocked ${e.blockedURI || "(inline)"}`));
  const cerr = console.error.bind(console);
  console.error = (...a) => { D.console.push(a.map((x) => (x && x.message) || String(x)).join(" ").slice(0, 300)); cerr(...a); };
  RS.guard = (f) => function (...a) {
    try { return f.apply(this, a); } catch (e) { D.errors.push("tick: " + e.message); RS.fail(e.message); }
  };
  async function testWorkers() {
    const base = CDN;
    const once = (w, ms) => new Promise((res) => {
      const t = setTimeout(() => res("no answer in " + ms / 1000 + " s"), ms);
      w.onmessage = (m) => { clearTimeout(t); res("ok"); };
      w.onerror = (e) => { clearTimeout(t); res("error: " + (e.message || "worker error event")); };
    });
    const blob = (src) => URL.createObjectURL(new Blob([src], { type: "application/javascript" }));
    try { D.workers.classic_blob = await once(new Worker(blob("postMessage(1)")), 5000); }
    catch (e) { D.workers.classic_blob = "throws: " + e.message; }
    try { D.workers.module_blob = await once(new Worker(blob("postMessage(1)"), { type: "module" }), 5000); }
    catch (e) { D.workers.module_blob = "throws: " + e.message; }
    try {
      D.workers.module_cdn_import = await once(new Worker(blob(`import "${base}Workers/transferTypedArrayTest.js"; postMessage(1);`),
                                                         { type: "module" }), 8000);
    } catch (e) { D.workers.module_cdn_import = "throws: " + e.message; }
  }
  RS.diagText = function (viewer) {
    const q = (f) => { try { const v = f(); return v === undefined ? "?" : v; } catch (e) { return "?"; } };
    const sc = viewer && viewer.scene;
    return [
      `RAPTOR 3D diagnostics, ${new Date().toISOString()}`,
      `browser: ${q(() => navigator.userAgent)}`,
      `page origin: ${q(() => location.origin)}; Cesium ${q(() => window.CESIUM_VERSION || Cesium.VERSION)}`,
      `seconds since load: ${((Date.now() - D.t0) / 1000).toFixed(0)}; frames: ${D.frames}; clock ticks: ${D.ticks}; ` +
        `render loop running: ${q(() => viewer.cesiumWidget._renderLoopRunning)}`,
      `canvas: ${q(() => sc.canvas.clientWidth + "x" + sc.canvas.clientHeight)}; ` +
        `${q(() => (sc.context.webgl2 ? "WebGL2" : "WebGL1") + ", max texture " + sc.context.maximumTextureSize)}`,
      `terrain tiles asked: ${D.terrain}; imagery tiles asked: ${D.imagery}; ` +
        `globe tiles drawn: ${q(() => sc.globe._surface._tilesToRender.length)}; globe loaded: ${q(() => sc.globe.tilesLoaded)}; ` +
        `entities: ${q(() => viewer.entities.values.length)}`,
      `entity display ready: ${q(() => viewer.dataSourceDisplay.ready)} (last ready ` +
        `${D.lastReady ? ((Date.now() - D.lastReady) / 1000).toFixed(1) + " s ago" : "never"}); terrain-height table loaded: ` +
        `${q(() => Cesium.ApproximateTerrainHeights.initialized)}`,
      `worker checks (the CDN import is expected to fail; the page does not use it): ${JSON.stringify(D.workers)}`,
      `blocked by the page's security policy: ${D.csp.length ? D.csp.slice(0, 8).join(" | ") : "none"}`,
      `errors: ${D.errors.slice(0, 6).join(" | ") || "none"}`,
      `console errors: ${D.console.slice(0, 6).join(" | ") || "none"}`,
    ].join("\n");
  };
  RS.watchdog = function (viewer) {
    /* dataSourceDisplay.ready drops to false for a few frames whenever a
     * shape is added (a new reservation tube, say) while Cesium builds it in
     * a worker, so one look at it proves nothing. Keep the last time it was
     * ready and count only a long stretch without it as a fault. */
    D.lastReady = 0;
    viewer.scene.postRender.addEventListener(() => {
      D.frames++;
      try { if (viewer.dataSourceDisplay.ready) D.lastReady = Date.now(); } catch (e) { /* */ }
    });
    viewer.clock.onTick.addEventListener(() => D.ticks++);
    viewer.scene.renderError.addEventListener((sc, e) => { D.errors.push("render: " + (e && e.message)); });
    testWorkers();
    const show = () => {
      const g = viewer.scene.globe;
      let tiles = 0;
      try { tiles = g._surface._tilesToRender.length; } catch (e) { /* */ }
      const stalled = !D.lastReady || Date.now() - D.lastReady > 8000;
      const bad = D.frames < 5 || tiles === 0 || stalled ||
        D.errors.some((x) => x.startsWith("render") || x.startsWith("tick"));
      if (!bad) return;
      const s = $("status");
      s.hidden = false; s.classList.add("error");
      s.innerHTML = "<b>Part of the 3D view is not drawing.</b> Please copy this report and send it to Claude.<pre></pre>" +
        '<button type="button" id="diag-copy">Copy report</button> <button type="button" id="diag-close">Close</button>';
      s.querySelector("pre").textContent = RS.diagText(viewer);
      $("diag-copy").onclick = () => navigator.clipboard.writeText(RS.diagText(viewer)).then(
        () => ($("diag-copy").textContent = "Copied"), () => ($("diag-copy").textContent = "Copy failed: select the text"));
      $("diag-close").onclick = () => (s.hidden = true);
    };
    setTimeout(show, 15000);
    const b = $("diag-open");
    if (b) b.onclick = () => { show(); const s = $("status"); if (s.hidden) { s.hidden = false; s.innerHTML = "<pre></pre>"; s.querySelector("pre").textContent = RS.diagText(viewer); } };
  };
  window.addEventListener("error", (e) => { D.errors.push(e.message || String(e)); RS.fail(e.message || String(e)); });
  window.addEventListener("unhandledrejection", (e) => {
    const m = (e.reason && e.reason.message) || String(e.reason);
    D.errors.push("promise: " + m);
  });

  RS.fetchBytes = async function (url, label) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    if (!r.body || !r.body.getReader) return new Uint8Array(await r.arrayBuffer());
    const rd = r.body.getReader(), parts = [];
    let n = 0;
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      parts.push(value); n += value.length;
      RS.status(`Loading ${label}: ${(n / 1e6).toFixed(1)} MB`);
    }
    const out = new Uint8Array(n);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  };
  RS.fetchJSON = async (url, label) => JSON.parse(new TextDecoder().decode(await RS.fetchBytes(url, label)));

  async function decode(bytes, type) {
    const blob = new Blob([bytes], { type });
    if (window.createImageBitmap) {
      try { return await createImageBitmap(blob); } catch (e) { /* fall back */ }
    }
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  }

  // An imagery provider that cuts tiles from one decoded image.
  function imageProvider(img, box, alpha) {
    const ts = new Cesium.GeographicTilingScheme();
    const W = img.width, H = img.height, D = Cesium.Math.toDegrees;
    return {
      ready: true, readyPromise: Promise.resolve(true),
      tilingScheme: ts, tileWidth: 256, tileHeight: 256, minimumLevel: 0, maximumLevel: 15,
      rectangle: Cesium.Rectangle.fromDegrees(box.lon0, box.lat0, box.lon1, box.lat1),
      tileDiscardPolicy: undefined, errorEvent: new Cesium.Event(), credit: undefined,
      proxy: undefined, hasAlphaChannel: !!alpha,
      getTileCredits() { return undefined; },
      pickFeatures() { return undefined; },
      requestImage(x, y, level) {
        RS.diag.imagery++;
        const r = ts.tileXYToRectangle(x, y, level);
        const sx = (D(r.west) - box.lon0) / (box.lon1 - box.lon0) * W;
        const ex = (D(r.east) - box.lon0) / (box.lon1 - box.lon0) * W;
        const sy = (box.lat1 - D(r.north)) / (box.lat1 - box.lat0) * H;
        const ey = (box.lat1 - D(r.south)) / (box.lat1 - box.lat0) * H;
        const c = document.createElement("canvas");
        c.width = c.height = 256;
        const g = c.getContext("2d");
        // clip the source rectangle to the image, scale the target to match
        const cx0 = Math.max(sx, 0), cx1 = Math.min(ex, W), cy0 = Math.max(sy, 0), cy1 = Math.min(ey, H);
        if (cx1 > cx0 && cy1 > cy0) {
          const kx = 256 / (ex - sx), ky = 256 / (ey - sy);
          g.drawImage(img, cx0, cy0, cx1 - cx0, cy1 - cy0,
                      (cx0 - sx) * kx, (cy0 - sy) * ky, (cx1 - cx0) * kx, (cy1 - cy0) * ky);
        }
        return Promise.resolve(c);
      },
    };
  }

  // ── terrain ────────────────────────────────────────────────────────
  RS.demHeight = function (m, DEM, lat, lon) {
    const fx = (lon - m.lon0) / (m.lon1 - m.lon0) * (m.nx - 1);
    const fy = (lat - m.lat0) / (m.lat1 - m.lat0) * (m.ny - 1);
    const x = Math.min(Math.max(fx, 0), m.nx - 1.001), y = Math.min(Math.max(fy, 0), m.ny - 1.001);
    const i = Math.floor(x), j = Math.floor(y), dx = x - i, dy = y - j;
    const z = (a, b) => DEM[b * m.nx + a];
    return (z(i, j) * (1 - dx) + z(i + 1, j) * dx) * (1 - dy)
         + (z(i, j + 1) * (1 - dx) + z(i + 1, j + 1) * dx) * dy;
  };
  function terrainProvider(m, DEM) {
    const W = 33, Hh = 33;
    const tp = new Cesium.CustomHeightmapTerrainProvider({
      width: W, height: Hh,
      callback(x, y, level) {
        RS.diag.terrain++;
        const r = tp.tilingScheme.tileXYToRectangle(x, y, level);
        const out = new Float32Array(W * Hh);
        const n = Cesium.Math.toDegrees(r.north), s = Cesium.Math.toDegrees(r.south);
        const w = Cesium.Math.toDegrees(r.west), e = Cesium.Math.toDegrees(r.east);
        for (let j = 0; j < Hh; j++) {
          const lat = n - (n - s) * j / (Hh - 1);
          for (let i = 0; i < W; i++) out[j * W + i] = RS.demHeight(m, DEM, lat, w + (e - w) * i / (W - 1));
        }
        return out;
      },
    });
    return tp;
  }

  RS.col = (hex, a = 1) => Cesium.Color.fromCssColorString(hex).withAlpha(a);

  /* Build the scene. m: DEM box (bundle.dem). Returns {viewer, zones, places, h(lat, lon)}. */
  RS.scene = async function (m, opts = {}) {
    if (!window.Cesium) throw new Error("the 3D library (CesiumJS) did not load from cdn.jsdelivr.net");
    RS.status("Loading terrain…");
    const dj = await RS.fetchJSON("replay/dem.json", "terrain");
    const raw = atob(dj.data), u8 = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) u8[i] = raw.charCodeAt(i);
    const q = new Uint16Array(u8.buffer), DEM = new Float32Array(q.length);   // little-endian hosts
    for (let i = 0; i < q.length; i++) DEM[i] = dj.dem_base_m + q[i] * dj.step_m;
    if (DEM.length !== m.nx * m.ny) throw new Error("terrain grid size mismatch");
    const box = { lat0: m.lat0, lat1: m.lat1, lon0: m.lon0, lon1: m.lon1 };
    Cesium.Ion.defaultAccessToken = "";
    let viewer;
    try {
      viewer = new Cesium.Viewer("cesium", {
        terrainProvider: terrainProvider(m, DEM), baseLayer: false,
        baseLayerPicker: false, geocoder: false, homeButton: false, sceneModePicker: false,
        navigationHelpButton: false, fullscreenButton: false, infoBox: false,
        selectionIndicator: true, animation: false, timeline: true, skyBox: false,
        shouldAnimate: true, ...(opts.viewer || {}),
      });
    } catch (e) {
      throw new Error("this browser could not start WebGL for the 3D view (" + e.message + ")");
    }
    RS.watchdog(viewer);
    const sc = viewer.scene;
    if (sc.moon) sc.moon = sc.moon.destroy();
    sc.backgroundColor = Cesium.Color.fromCssColorString("#cdd9e3");
    sc.globe.baseColor = Cesium.Color.fromCssColorString("#c9c6ba");
    sc.globe.depthTestAgainstTerrain = false;
    sc.globe.showGroundAtmosphere = false;
    if (RS.small()) sc.globe.maximumScreenSpaceError = 3;
    if ("verticalExaggeration" in sc) sc.verticalExaggeration = EXAGGERATION;
    else sc.globe.terrainExaggeration = EXAGGERATION;
    viewer.creditDisplay.addStaticCredit(new Cesium.Credit(
      "Terrain: NASADEM 30 m · Map data © OpenStreetMap contributors (ODbL) · Zones: RAPTOR project dataset"));
    viewer.camera.setView({
      destination: Cesium.Cartesian3.fromDegrees(-78.50, -0.60, 30000),
      orientation: { heading: 0, pitch: Cesium.Math.toRadians(-36), roll: 0 } });

    RS.status("Loading the map…");
    const small = RS.small() || sc.context.maximumTextureSize < 4096;
    const base = await decode(await RS.fetchBytes(small ? "replay/basemap_2k.jpg" : "replay/basemap.jpg", "map"), "image/jpeg");
    viewer.imageryLayers.add(new Cesium.ImageryLayer(imageProvider(base, box, false)));
    const zimg = await decode(await RS.fetchBytes("replay/zones.png", "zones"), "image/png");
    const zones = new Cesium.ImageryLayer(imageProvider(zimg, box, true));
    viewer.imageryLayers.add(zones);

    const h = (lat, lon) => RS.demHeight(m, DEM, lat, lon);
    const places = [];
    try {
      const P = await RS.fetchJSON("replay/places.json", "place names");
      for (const p of P.places) {
        const big = p.kind === "city" || p.kind === "town";
        places.push(viewer.entities.add({
          position: Cesium.Cartesian3.fromDegrees(p.lon, p.lat, h(p.lat, p.lon) + 60),
          label: { text: p.name, font: `${big ? "600 14px" : "12px"} system-ui, sans-serif`,
                   fillColor: Cesium.Color.fromCssColorString("#2b2b2b"),
                   outlineColor: Cesium.Color.WHITE.withAlpha(0.9), outlineWidth: 3,
                   style: Cesium.LabelStyle.FILL_AND_OUTLINE,
                   distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, big ? 90000 : 22000),
                   disableDepthTestDistance: Number.POSITIVE_INFINITY } }));
      }
    } catch (e) { /* names are optional */ }

    // selection -> panel card (the Cesium info box is off: it uses an iframe)
    viewer.selectedEntityChanged.addEventListener((e) => {
      const el = $("pick");
      if (!el) return;
      const d = e && e.description ? e.description.getValue(viewer.clock.currentTime) : "";
      el.innerHTML = d || '<span class="muted">Click an aircraft or a facility. Double-click to follow it.</span>';
    });
    RS.status(null);
    return { viewer, zones, places, h, DEM };
  };

  RS.clockControls = function (viewer, speeds, start) {
    const box = $("speed");
    box.innerHTML = `<button type="button" id="play" aria-label="Play or pause">❚❚</button>` +
      speeds.map((s) => `<button type="button" data-s="${s}">×${s}</button>`).join("");
    const mark = () => {
      $("play").textContent = viewer.clock.shouldAnimate ? "❚❚" : "▶";
      box.querySelectorAll("[data-s]").forEach((b) =>
        b.classList.toggle("on", +b.dataset.s === viewer.clock.multiplier));
    };
    $("play").addEventListener("click", () => { viewer.clock.shouldAnimate = !viewer.clock.shouldAnimate; mark(); });
    box.querySelectorAll("[data-s]").forEach((b) => b.addEventListener("click", () => {
      viewer.clock.multiplier = +b.dataset.s; viewer.clock.shouldAnimate = true; mark();
    }));
    viewer.clock.multiplier = start;
    mark();
    return mark;
  };
})();
