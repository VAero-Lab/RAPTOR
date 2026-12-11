/* RAPTOR showcase: small SVG charts with hover tooltips and table views.
 *
 * No dependencies; works from file://. Every chart:
 *   - draws thin marks on recessive hairline axes;
 *   - shows a tooltip on hover AND keyboard focus (values lead, names follow);
 *   - gets a legend for >= 2 series;
 *   - gets a "table" disclosure with every plotted value, so nothing is
 *     reachable only by hovering.
 * Labels are inserted with textContent only (they come from data files).
 */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const COLORS = ["var(--s1)", "var(--s2)", "var(--s3)"];

  function svgEl(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function h(tag, cls, text, parent) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function svgText(parent, x, y, text, attrs) {
    const t = svgEl("text", Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = text;
    return t;
  }
  const fin = (v) => v !== null && v !== undefined && Number.isFinite(+v);
  const fmtDefault = (v) => (!fin(v) ? "–" : Math.abs(v) >= 100 ? (+v).toFixed(0) : Math.abs(v) >= 10 ? (+v).toFixed(1) : (+v).toFixed(2));

  function ticks(min, max, n) {
    if (!(max > min)) { max = min + 1; }
    const span = max - min, step0 = span / (n || 5);
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
    const out = [];
    for (let v = Math.ceil(min / step) * step; v <= max + 1e-9 * span; v += step) out.push(+v.toFixed(10));
    return out;
  }
  // Formatters only ever see finite numbers; anything else prints "–".
  const safe = (f) => (v) => (fin(v) ? (f || fmtDefault)(+v) : "–");
  const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / ((d1 - d0) || 1)) * (r1 - r0);

  // ── tooltip ──────────────────────────────────────────────────────────
  let tip;
  function showTip(evt, title, rows) {
    if (!tip) { tip = h("div", "tip", null, document.body); tip.setAttribute("role", "status"); }
    tip.replaceChildren();
    if (title) h("div", "tip-title", title, tip);
    for (const r of rows) {
      const row = h("div", "tip-row", null, tip);
      if (r.color) { const k = h("span", "tip-key", null, row); k.style.background = r.color; }
      h("strong", null, r.value, row);
      if (r.label) h("span", "tip-label", r.label, row);
    }
    tip.style.display = "block";
    let x, y;
    if (evt && evt.clientX !== undefined && evt.type !== "focus") { x = evt.clientX; y = evt.clientY; }
    else { const b = evt.target.getBoundingClientRect(); x = b.left + b.width / 2; y = b.top; }
    const w = tip.offsetWidth, hh = tip.offsetHeight;
    tip.style.left = Math.min(window.innerWidth - w - 8, x + 14) + "px";
    tip.style.top = Math.max(8, y - hh - 10) + "px";
  }
  function hideTip() { if (tip) tip.style.display = "none"; }

  // ── frame: card pieces shared by every chart ─────────────────────────
  function frame(container, opts) {
    container.replaceChildren();
    container.classList.add("chart");
    if (opts.title) h("h3", "chart-title", opts.title, container);
    if (opts.subtitle) h("p", "chart-sub", opts.subtitle, container);
    if (opts.legend && opts.legend.length >= 2) {
      const lg = h("div", "legend", null, container);
      opts.legend.forEach((s, i) => {
        const it = h("span", "legend-item", null, lg);
        const k = h("span", "legend-key " + (opts.legendKind || "line"), null, it);
        k.style.background = s.color || COLORS[i];
        h("span", null, s.name, it);
      });
    }
    const W = opts.width || 720, H = opts.height || 300;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "chart" }, container);
    return { svg, W, H };
  }
  function tableView(container, columns, rows, caption) {
    const d = h("details", "table-view", null, container);
    h("summary", null, caption || "Table", d);
    const t = h("table", null, null, d);
    const tr = h("tr", null, null, h("thead", null, null, t));
    columns.forEach((c) => h("th", null, c, tr));
    const tb = h("tbody", null, null, t);
    rows.forEach((r) => { const row = h("tr", null, null, tb); r.forEach((v) => h("td", null, v, row)); });
  }
  function axes(g, o) {
    // y grid + ticks
    for (const v of o.yt) {
      const y = o.ys(v);
      svgEl("line", { x1: o.L, x2: o.R, y1: y, y2: y, class: "grid" }, g);
      svgText(g, o.L - 8, y + 4, o.yf(v), { class: "tick", "text-anchor": "end" });
    }
    svgEl("line", { x1: o.L, x2: o.R, y1: o.B, y2: o.B, class: "axis" }, g);
    if (o.xt) for (const v of o.xt) svgText(g, o.xs(v), o.B + 18, o.xf(v), { class: "tick", "text-anchor": "middle" });
    if (o.xlabel) svgText(g, (o.L + o.R) / 2, o.B + 40, o.xlabel, { class: "axis-label", "text-anchor": "middle" });
    if (o.ylabel) svgText(g, o.L, o.T - 12, o.ylabel, { class: "axis-label", "text-anchor": "start" });
  }
  function refLine(g, axis, v, label, o) {
    if (axis === "x") {
      const x = o.xs(v);
      svgEl("line", { x1: x, x2: x, y1: o.T, y2: o.B, class: "ref" }, g);
      if (label) svgText(g, x + 4, o.B - 6, label, { class: "ref-label" });
    } else {
      const y = o.ys(v);
      svgEl("line", { x1: o.L, x2: o.R, y1: y, y2: y, class: "ref" }, g);
      if (label) svgText(g, o.R - 4, y + 14, label, { class: "ref-label", "text-anchor": "end" });
    }
  }
  function pointerX(svg, evt) {
    const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY;
    return p.matrixTransform(svg.getScreenCTM().inverse()).x;
  }

  // ── line chart (crosshair tooltip; step lines for ECDFs) ─────────────
  function line(container, opts) {
    const series = opts.series.filter((s) => s.points && s.points.length);
    series.forEach((s, i) => { s.color = s.color || COLORS[i]; });
    const { svg, W, H } = frame(container, Object.assign({}, opts, { legend: series }));
    const L = 62, R = W - 24, T = 30, B = H - 50;
    const xs_all = series.flatMap((s) => s.points.map((p) => p[0]));
    const ys_all = series.flatMap((s) => s.points.map((p) => p[1])).filter(fin);
    const x0 = opts.x.min ?? Math.min(...xs_all), x1 = opts.x.max ?? Math.max(...xs_all);
    const yrefs = (opts.refs || []).filter((r) => r.axis === "y").map((r) => r.v);
    const y0 = opts.y.min ?? Math.min(0, ...ys_all), y1 = opts.y.max ?? Math.max(...ys_all, ...yrefs) * 1.08;
    const xs = lin(x0, x1, L, R), ys = lin(y0, y1, B, T);
    const xf = safe(opts.x.fmt), yf = safe(opts.y.fmt);
    const o = { L, R, T, B, xs, ys, xf, yf, yt: ticks(y0, y1, 5), xt: opts.x.ticks || ticks(x0, x1, 6),
                xlabel: opts.x.label, ylabel: opts.y.label };
    const g = svgEl("g", {}, svg);
    axes(g, o);
    (opts.refs || []).forEach((r) => refLine(g, r.axis, r.v, r.label, o));
    for (const s of series) {
      let d = "";
      s.points.forEach((p, i) => {
        if (!fin(p[1])) return;
        const X = xs(Math.min(Math.max(p[0], x0), x1)), Y = ys(p[1]);
        if (!d) d = `M${X},${s.step ? ys(0) : Y}` + (s.step ? `L${X},${Y}` : "");
        else if (s.step) { const prevY = ys(s.points[i - 1][1]); d += `L${X},${prevY}L${X},${Y}`; }
        else d += `L${X},${Y}`;
      });
      svgEl("path", { d, class: "series-line", style: `stroke:${s.color}` }, g);
      if (s.markers) s.points.forEach((p) => fin(p[1]) && svgEl("circle", { cx: xs(p[0]), cy: ys(p[1]), r: 4, class: "dot", style: `fill:${s.color}` }, g));
      if (opts.directLabels !== false && series.length <= 4 && !s.step) {
        const at = s.labelAt !== undefined ? s.points.reduce((a, p) => (Math.abs(p[1] - s.labelAt) < Math.abs(a[1] - s.labelAt) ? p : a)) : s.points[s.points.length - 1];
        svgText(g, Math.min(xs(at[0]) + 8, R - 4), ys(at[1]) + 4, s.name, { class: "direct-label", "text-anchor": xs(at[0]) + 8 > R - 80 ? "end" : "start" });
      }
    }
    // crosshair
    const cross = svgEl("line", { y1: T, y2: B, class: "crosshair", visibility: "hidden" }, g);
    const hit = svgEl("rect", { x: L, y: T, width: R - L, height: B - T, class: "hit", tabindex: 0 }, g);
    const valueAt = (s, x) => {
      if (s.step) { let v = 0; for (const p of s.points) { if (p[0] <= x) v = p[1]; else break; } return v; }
      let best = null; for (const p of s.points) if (!best || Math.abs(p[0] - x) < Math.abs(best[0] - x)) best = p; return best ? best[1] : null;
    };
    const snapX = (x) => {
      if (series.some((s) => s.step)) return x;
      let best = xs_all[0]; for (const v of xs_all) if (Math.abs(v - x) < Math.abs(best - x)) best = v; return best;
    };
    const move = (evt) => {
      const X = pointerX(svg, evt);
      const x = snapX(Math.min(Math.max(x0 + ((X - L) / (R - L)) * (x1 - x0), x0), x1));
      cross.setAttribute("x1", xs(x)); cross.setAttribute("x2", xs(x)); cross.setAttribute("visibility", "visible");
      showTip(evt, `${opts.x.label || "x"}: ${xf(x)}`, series.map((s) => ({ color: s.color, value: yf(valueAt(s, x)), label: s.name })));
    };
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
    hit.addEventListener("blur", hideTip);
    // table
    if (opts.table !== false) {
      const t = opts.table || { columns: ["series", opts.x.label || "x", opts.y.label || "y"],
        rows: series.flatMap((s) => s.points.filter((_, i) => !opts.thinTable || i % opts.thinTable === 0).map((p) => [s.name, xf(p[0]), yf(p[1])])) };
      tableView(container, t.columns, t.rows, t.caption);
    }
    if (opts.note) h("p", "chart-note", opts.note, container);
  }

  // ── grouped bars (vertical) ──────────────────────────────────────────
  function bars(container, opts) {
    const series = opts.series; series.forEach((s, i) => { s.color = s.color || COLORS[i]; });
    const { svg, W, H } = frame(container, Object.assign({}, opts, { legend: series, legendKind: "rect" }));
    const L = 62, R = W - 20, T = 30, B = H - (opts.xLabelSpace || 56);
    const vals = series.flatMap((s) => s.values.map((v, i) => (fin(v) ? v + (s.err && fin(s.err[i]) ? s.err[i] : 0) : 0)));
    const y0 = opts.y.min ?? 0, y1 = opts.y.max ?? (Math.max(...vals, ...(opts.refs || []).map((r) => r.v)) * 1.1 || 1);
    const ys = lin(y0, y1, B, T), yf = safe(opts.y.fmt);
    const n = opts.categories.length, band = (R - L) / n, inner = band * 0.72, bw = Math.min(46, inner / series.length);
    const o = { L, R, T, B, ys, yf, yt: ticks(y0, y1, 5), ylabel: opts.y.label };
    const g = svgEl("g", {}, svg);
    axes(g, o);
    opts.categories.forEach((c, ci) => {
      const cx = L + band * (ci + 0.5);
      const lines = String(c).split("\n");
      lines.forEach((ln, k) => svgText(g, cx, B + 18 + 14 * k, ln, { class: "tick", "text-anchor": "middle" }));
      series.forEach((s, si) => {
        const v = s.values[ci]; if (!fin(v)) return;
        const x = cx - (bw * series.length) / 2 + si * bw + 1, w = bw - 2;
        const yv = ys(v), yb = ys(Math.max(y0, 0)), top = Math.min(yv, yb), hgt = Math.abs(yb - yv), r = Math.min(4, w / 2, hgt);
        const d = `M${x},${yb}L${x},${top + r}Q${x},${top} ${x + r},${top}L${x + w - r},${top}Q${x + w},${top} ${x + w},${top + r}L${x + w},${yb}Z`;
        const bar = svgEl("path", { d, class: "bar", style: `fill:${s.color}`, tabindex: 0 }, g);
        const e = s.err && s.err[ci];
        if (fin(e) && e > 0) {
          // Whiskers stop at the axis limits (a CI can run past a share of 1).
          const xm = x + w / 2, hi = ys(Math.min(v + e, y1)), lo = ys(Math.max(v - e, y0));
          svgEl("line", { x1: xm, x2: xm, y1: lo, y2: hi, class: "whisker" }, g);
          svgEl("line", { x1: xm - 4, x2: xm + 4, y1: hi, y2: hi, class: "whisker" }, g);
          svgEl("line", { x1: xm - 4, x2: xm + 4, y1: lo, y2: lo, class: "whisker" }, g);
        }
        const show = (evt) => showTip(evt, String(c).replace("\n", " "), [{ color: s.color, value: yf(v) + (fin(e) && e > 0 ? ` ± ${yf(e)}` : ""), label: s.name }]);
        bar.addEventListener("pointermove", show); bar.addEventListener("focus", show);
        bar.addEventListener("pointerleave", hideTip); bar.addEventListener("blur", hideTip);
      });
    });
    (opts.refs || []).forEach((r) => refLine(g, "y", r.v, r.label, o));
    tableView(container, [opts.categoryLabel || "", ...series.map((s) => s.name)],
      opts.categories.map((c, ci) => [String(c).replace("\n", " "), ...series.map((s) => yf(s.values[ci]) + (s.err && fin(s.err[ci]) && s.err[ci] > 0 ? ` ± ${yf(s.err[ci])}` : ""))]));
    if (opts.note) h("p", "chart-note", opts.note, container);
  }

  // ── horizontal bars (one series, long category names) ────────────────
  function hbars(container, opts) {
    const rowH = 26, H = 40 + rowH * opts.rows.length + 30;
    const { svg, W } = frame(container, Object.assign({}, opts, { height: H }));
    const L = opts.labelWidth || 230, R = W - 50, T = 24, B = H - 30;
    const x1 = opts.x.max ?? Math.max(...opts.rows.map((r) => r.value)) * 1.05;
    const xs = lin(0, x1, L, R), xf = safe(opts.x.fmt);
    const g = svgEl("g", {}, svg);
    for (const v of ticks(0, x1, 5)) {
      svgEl("line", { x1: xs(v), x2: xs(v), y1: T, y2: B, class: "grid" }, g);
      svgText(g, xs(v), B + 16, xf(v), { class: "tick", "text-anchor": "middle" });
    }
    if (opts.x.label) svgText(g, R, T - 8, opts.x.label, { class: "axis-label", "text-anchor": "end" });
    opts.rows.forEach((r, i) => {
      const y = T + i * rowH + 4, hh = rowH - 8;
      svgText(g, L - 8, y + hh / 2 + 4, r.label, { class: "tick", "text-anchor": "end" });
      const w = Math.max(0, xs(r.value) - L), rr = Math.min(4, w / 2, hh / 2);
      const d = `M${L},${y}L${L + w - rr},${y}Q${L + w},${y} ${L + w},${y + rr}L${L + w},${y + hh - rr}Q${L + w},${y + hh} ${L + w - rr},${y + hh}L${L},${y + hh}Z`;
      const bar = svgEl("path", { d, class: "bar", style: `fill:${r.color || COLORS[0]}`, tabindex: 0 }, g);
      svgText(g, L + w + 6, y + hh / 2 + 4, xf(r.value), { class: "value-label" });
      const show = (evt) => showTip(evt, r.label, [{ color: r.color || COLORS[0], value: xf(r.value), label: r.note || opts.x.label }]);
      bar.addEventListener("pointermove", show); bar.addEventListener("focus", show);
      bar.addEventListener("pointerleave", hideTip); bar.addEventListener("blur", hideTip);
    });
    svgEl("line", { x1: L, x2: L, y1: T, y2: B, class: "axis" }, g);
    tableView(container, ["", opts.x.label || "value"], opts.rows.map((r) => [r.label, xf(r.value)]));
    if (opts.note) h("p", "chart-note", opts.note, container);
  }

  // ── dumbbell (low end vs high end, per factor) ───────────────────────
  function dumbbell(container, opts) {
    const rowH = 30, H = 46 + rowH * opts.rows.length + 34;
    const legend = [{ name: opts.loName, color: COLORS[0] }, { name: opts.hiName, color: COLORS[1] }];
    const { svg, W } = frame(container, Object.assign({}, opts, { height: H, legend, legendKind: "dot" }));
    const L = opts.labelWidth || 220, R = W - 30, T = 26, B = H - 32;
    const all = opts.rows.flatMap((r) => [r.lo, r.hi]).concat(fin(opts.base) ? [opts.base] : []).filter(fin);
    const x0 = opts.x.min ?? Math.min(...all), x1 = opts.x.max ?? Math.max(...all);
    const xs = lin(x0, x1, L, R), xf = safe(opts.x.fmt);
    const g = svgEl("g", {}, svg);
    for (const v of ticks(x0, x1, 5)) {
      svgEl("line", { x1: xs(v), x2: xs(v), y1: T, y2: B, class: "grid" }, g);
      svgText(g, xs(v), B + 16, xf(v), { class: "tick", "text-anchor": "middle" });
    }
    if (opts.x.label) svgText(g, R, T - 10, opts.x.label, { class: "axis-label", "text-anchor": "end" });
    if (fin(opts.base)) { svgEl("line", { x1: xs(opts.base), x2: xs(opts.base), y1: T, y2: B, class: "ref" }, g); const nearR = xs(opts.base) > R - 70; svgText(g, xs(opts.base) + (nearR ? -4 : 4), B - 4, "baseline", { class: "ref-label", "text-anchor": nearR ? "end" : "start" }); }
    opts.rows.forEach((r, i) => {
      const y = T + i * rowH + rowH / 2;
      svgText(g, L - 10, y + 4, r.label, { class: "tick", "text-anchor": "end" });
      if (fin(r.lo) && fin(r.hi)) svgEl("line", { x1: xs(r.lo), x2: xs(r.hi), y1: y, y2: y, class: "stem" }, g);
      [[r.lo, 0, opts.loName], [r.hi, 1, opts.hiName]].forEach(([v, k, nm]) => {
        if (!fin(v)) return;
        const c = svgEl("circle", { cx: xs(v), cy: y, r: 6, class: "dot", style: `fill:${COLORS[k]}`, tabindex: 0 }, g);
        const show = (evt) => showTip(evt, r.label, [{ color: COLORS[k], value: xf(v), label: nm }]);
        c.addEventListener("pointermove", show); c.addEventListener("focus", show);
        c.addEventListener("pointerleave", hideTip); c.addEventListener("blur", hideTip);
      });
    });
    tableView(container, ["factor", opts.loName, opts.hiName], opts.rows.map((r) => [r.label, xf(r.lo), xf(r.hi)]));
    if (opts.note) h("p", "chart-note", opts.note, container);
  }

  // ── scatter (one series; optional y = x diagonal) ────────────────────
  function scatter(container, opts) {
    const { svg, W, H } = frame(container, opts);
    const L = 62, R = W - 24, T = 30, B = H - 50;
    const pts = opts.points.filter((p) => fin(p.x) && fin(p.y));
    const vx = pts.map((p) => p.x), vy = pts.map((p) => p.y);
    let x0 = opts.x.min ?? Math.min(...vx), x1 = opts.x.max ?? Math.max(...vx);
    let y0 = opts.y.min ?? Math.min(...vy), y1 = opts.y.max ?? Math.max(...vy);
    if (opts.diag) { x0 = y0 = Math.min(x0, y0); x1 = y1 = Math.max(x1, y1); }
    const pad = (x1 - x0) * 0.06 || 1; x0 -= pad; x1 += pad; if (opts.diag) { y0 = x0; y1 = x1; } else { const py = (y1 - y0) * 0.08 || 1; y0 -= py; y1 += py; }
    const xs = lin(x0, x1, L, R), ys = lin(y0, y1, B, T);
    const xf = safe(opts.x.fmt), yf = safe(opts.y.fmt);
    const g = svgEl("g", {}, svg);
    axes(g, { L, R, T, B, xs, ys, xf, yf, yt: ticks(y0, y1, 5), xt: ticks(x0, x1, 6), xlabel: opts.x.label, ylabel: opts.y.label });
    if (opts.diag) { svgEl("line", { x1: xs(x0), y1: ys(x0), x2: xs(x1), y2: ys(x1), class: "ref" }, g); const xl = x0 + 0.55 * (x1 - x0); svgText(g, xs(xl) - 14, ys(xl) - 10, "estimate = optimised", { class: "ref-label", "text-anchor": "end" }); }
    for (const p of pts) {
      const c = svgEl("circle", { cx: xs(p.x), cy: ys(p.y), r: 5, class: "dot ring", style: `fill:${p.color || COLORS[0]}` }, g);
      const hitc = svgEl("circle", { cx: xs(p.x), cy: ys(p.y), r: 12, class: "hit-dot", tabindex: 0 }, g);
      const show = (evt) => showTip(evt, p.label, [{ value: `${xf(p.x)} → ${yf(p.y)}`, label: `${opts.x.label} → ${opts.y.label}` }]);
      hitc.addEventListener("pointermove", show); hitc.addEventListener("focus", show);
      hitc.addEventListener("pointerleave", hideTip); hitc.addEventListener("blur", hideTip);
      void c;
    }
    tableView(container, ["", opts.x.label, opts.y.label], pts.map((p) => [p.label, xf(p.x), yf(p.y)]));
    if (opts.note) h("p", "chart-note", opts.note, container);
  }

  // ── stat tiles and plain tables ──────────────────────────────────────
  function tiles(container, items) {
    container.replaceChildren();
    for (const it of items) {
      const t = h("div", "tile", null, container);
      h("div", "tile-value", it.value, t);
      h("div", "tile-label", it.label, t);
      if (it.note) h("div", "tile-note", it.note, t);
    }
  }
  function table(container, columns, rows, opts) {
    container.replaceChildren();
    if (opts && opts.title) h("h3", "chart-title", opts.title, container);
    const t = h("table", "data-table", null, container);
    const tr = h("tr", null, null, h("thead", null, null, t));
    columns.forEach((c) => h("th", null, c, tr));
    const tb = h("tbody", null, null, t);
    rows.forEach((r) => { const row = h("tr", null, null, tb); r.forEach((v) => h("td", null, v, row)); });
    if (opts && opts.note) h("p", "chart-note", opts.note, container);
  }

  window.RC = { line, bars, hbars, dumbbell, scatter, tiles, table, fmt: fmtDefault, h, COLORS };
})();
