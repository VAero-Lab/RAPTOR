"""
Build the data of the showcase's 3D replay pages (``showcase/replay1.html``,
``showcase/replay2.html``; the showcase calls Products 4 and 5 "Product 1"
and "Product 2").

    python -m scripts.build_replay_assets              # after export_viewer_bundle
                                                       # and record_sessions
    python -m scripts.build_replay_assets --fetch-osm  # re-download the OSM layers

The pages run without a tile server or a Cesium ion token, so everything
they show comes from files written here, under ``showcase/replay/``:

basemap.jpg, basemap_2k.jpg  the map draped on the terrain: NASADEM 30 m
                     hill shading and elevation tint, with OpenStreetMap
                     roads, rivers and lakes (``out/basemap/osm.json``).
                     Equirectangular over the viewer DEM's box.
zones.png            the airspace zones (bundle) as a transparent overlay.
places.json          OSM place names (city, town, suburb, village).
static.json          facilities, sized design, DEM box and epoch (Product 5 page).
dem.json             the viewer DEM grid (0.1 m steps, uint16, base64).
cesium/Assets/approximateTerrainHeights.json
                     per-tile height bounds Cesium waits for before it shows
                     any entity; written from the DEM (Cesium's base URL is
                     replay/cesium/ so its workers start from its own bundle).
bundle.json          Product 4 replay data (from ``viewer/data``), with the
                     report's ceiling comparison (``out/network/data/ceiling_sweep.csv``).
sessions/<name>.json Product 5 recorded sessions, compacted: the events a
                     client needs, the trajectories they reference, the
                     reservations, KPI snapshots and chapter marks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "showcase" / "replay"
OSM = REPO / "out" / "basemap" / "osm.json"
SESS = REPO / "out" / "emulation" / "sessions"
H = 3600.0

OSM_QUERY = ('[out:json][timeout:170];('
             'way["highway"~"^(motorway|trunk|primary|secondary|tertiary|motorway_link|'
             'trunk_link|primary_link)$"]({b});way["waterway"="river"]({b});'
             'way["natural"="water"]({b});node["place"~"^(city|town|suburb|village)$"]({b}););'
             'out geom;')

# elevation tint (m AMSL -> RGB): valley green, plateau olive, paramo tan, rock
TINT = [(1200, (150, 176, 128)), (2200, (178, 190, 140)), (2900, (205, 202, 160)),
        (3500, (196, 182, 142)), (4000, (176, 168, 150)), (4500, (206, 204, 200)),
        (4800, (236, 236, 234))]
ROADS = {"motorway": (6, 3.6), "trunk": (6, 3.6), "primary": (4, 2.6), "secondary": (3, 2.0),
         "tertiary": (2, 1.4), "motorway_link": (3, 2.0), "trunk_link": (3, 2.0),
         "primary_link": (2, 1.6)}
PERM = {"prohibited": (198, 40, 40), "permit": (239, 108, 0), "restricted": (239, 108, 0),
        "notification": (249, 168, 37), "free": (158, 158, 158)}


def fetch_osm(box):
    b = f"{box['lat0']},{box['lon0']},{box['lat1']},{box['lon1']}"
    OSM.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sf", "-m", "200", "-A", "raptor-basemap/1.0", "--data-urlencode",
                    "data=" + OSM_QUERY.format(b=b), "https://overpass-api.de/api/interpreter",
                    "-o", str(OSM)], check=True)


def dem_on_grid(box, w, h):
    d = np.load(REPO / "data" / "dmq_dem_30m.npz", allow_pickle=True)
    z, lat, lon = d["elev_grid"].astype(float), d["lat_1d"], d["lon_1d"]
    if lat[0] > lat[-1]:
        z, lat = z[::-1], lat[::-1]
    # output rows run north to south
    qlat = np.linspace(box["lat1"], box["lat0"], h)
    qlon = np.linspace(box["lon0"], box["lon1"], w)
    fy = np.interp(qlat, lat, np.arange(len(lat)))
    fx = np.interp(qlon, lon, np.arange(len(lon)))
    y0 = np.clip(np.floor(fy).astype(int), 0, len(lat) - 2)
    x0 = np.clip(np.floor(fx).astype(int), 0, len(lon) - 2)
    dy, dx = (fy - y0)[:, None], (fx - x0)[None, :]
    a, b = z[y0][:, x0], z[y0][:, x0 + 1]
    c, e = z[y0 + 1][:, x0], z[y0 + 1][:, x0 + 1]
    return (a * (1 - dx) + b * dx) * (1 - dy) + (c * (1 - dx) + e * dx) * dy


def hillshade(z, px_m):
    gy, gx = np.gradient(z, px_m)
    slope = np.arctan(1.6 * np.hypot(gx, gy))
    out = np.zeros_like(z)
    for az, wgt in ((315, 0.6), (270, 0.2), (360, 0.2)):     # multidirectional
        a = np.radians(360 - az + 90)
        aspect = np.arctan2(-gx, gy)
        alt = np.radians(45)
        out += wgt * (np.sin(alt) * np.cos(slope)
                      + np.cos(alt) * np.sin(slope) * np.cos(a - aspect))
    return np.clip(out, 0, 1)


def tint(z):
    ks = np.array([k for k, _ in TINT], float)
    cs = np.array([c for _, c in TINT], float)
    return np.stack([np.interp(z, ks, cs[:, i]) for i in range(3)], -1)


def basemap(box, osm, height=4096):
    span_lat, span_lon = box["lat1"] - box["lat0"], box["lon1"] - box["lon0"]
    w = int(round(height * span_lon / span_lat))
    z = dem_on_grid(box, w, height)
    px_m = span_lat * 110574.0 / height
    from scipy.ndimage import gaussian_filter
    hs = hillshade(gaussian_filter(z, 1.2), px_m)     # 30 m grid upsampled: hide row steps
    rgb = tint(z) * (0.55 + 0.6 * hs[..., None])
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")
    s = 2                                                      # supersample the vectors
    big = img.resize((w * s, height * s), Image.BILINEAR)
    dr = ImageDraw.Draw(big)

    def xy(pts):
        return [((p["lon"] - box["lon0"]) / span_lon * w * s,
                 (box["lat1"] - p["lat"]) / span_lat * height * s) for p in pts]
    els = osm["elements"]
    for e in els:
        if e.get("tags", {}).get("natural") == "water" and e.get("geometry"):
            if len(e["geometry"]) > 2:
                dr.polygon(xy(e["geometry"]), fill=(120, 160, 196))
    for e in els:
        if e.get("tags", {}).get("waterway") == "river" and e.get("geometry"):
            dr.line(xy(e["geometry"]), fill=(110, 152, 192), width=int(2.4 * s), joint="curve")
    order = ["tertiary", "primary_link", "secondary", "trunk_link", "motorway_link",
             "primary", "trunk", "motorway"]
    for pass_ in ("casing", "fill"):
        for kind in order:
            cw, fw = ROADS[kind]
            for e in els:
                if e.get("tags", {}).get("highway") != kind or not e.get("geometry"):
                    continue
                p = xy(e["geometry"])
                if pass_ == "casing":
                    dr.line(p, fill=(120, 112, 100), width=max(int(cw * s * 0.8), 1), joint="curve")
                else:
                    col = (255, 214, 130) if kind in ("motorway", "trunk") else (252, 250, 244)
                    dr.line(p, fill=col, width=max(int(fw * s * 0.8), 1), joint="curve")
    img = big.resize((w, height), Image.LANCZOS)
    return img


def zones_png(box, zones, height=2048):
    span_lat, span_lon = box["lat1"] - box["lat0"], box["lon1"] - box["lon0"]
    w = int(round(height * span_lon / span_lat))
    s = 2
    im = Image.new("RGBA", (w * s, height * s), (0, 0, 0, 0))
    order = ["free", "notification", "permit", "restricted", "prohibited"]
    for perm in order:
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(layer)
        for zz in zones:
            if zz["permission"] != perm:
                continue
            p = [((lon - box["lon0"]) / span_lon * w * s, (box["lat1"] - lat) / span_lat * height * s)
                 for lon, lat in zz["ring"]]
            if len(p) < 3:
                continue
            c = PERM.get(perm, PERM["notification"])
            dr.polygon(p, fill=c + (64,))
            dr.line(p + [p[0]], fill=c + (220,), width=3 * s)
        im = Image.alpha_composite(im, layer)
    return im.resize((w, height), Image.LANCZOS)


# ── sessions ────────────────────────────────────────────────────────────────
KEEP_DATA = {"state", "eta_s", "alt_offset_m", "to", "until", "in_air", "on_pad", "priority",
             "reason", "urgency", "order_type", "dropoff_id", "pickup_id", "on_time",
             "response_s", "delay_s", "source", "eta_delivery", "deadline_s", "conflicts"}
DROP_TYPES = {"run_start", "preflight_start", "battery_swap_end", "charge_start"}


def chapters(name, s):
    ev = s["events"]
    t_end = max(e["t"] for e in ev)
    out = [{"t": 7 * H, "label": "07:00 · morning"}]
    if name == "peak":
        out += [{"t": 10 * H - 300, "label": "10:00 · surge begins"},
                {"t": 12.5 * H, "label": "12:30 · queue at its longest"},
                {"t": 14 * H, "label": "14:00 · surge ends"}]
    elif name == "failure":
        for i, e in enumerate([e for e in ev if e["type"] == "aircraft_failure"]):
            out.append({"t": e["t"] - 240, "label": f"{hhmm(e['t'])} · failure {i + 1}"})
    elif name == "unknown":
        for i, x in enumerate(s["injected"]):
            out.append({"t": x["t"] - 60, "label": f"{hhmm(x['t'])} · unmapped point {i + 1}"})
    elif name == "congestion":
        holds = [e["t"] for e in ev if e["type"] == "traffic_hold"]
        hist = np.histogram(holds, bins=np.arange(0, t_end + H, H))[0]
        hb = int(np.argmax(hist))
        out.append({"t": hb * H, "label": f"{hhmm(hb * H)} · most holds ({hist[hb]} in the hour)"})
        for z in s["zones"]:
            out.append({"t": z["t0"] - 120, "label": f"{hhmm(z['t0'])} · temporary no-fly zone"})
        bg = sorted(r["t0"] for r in s["reservations"] if r["kind"] == "background"
                    and r["owner"].startswith("heli"))
        if bg:
            out.append({"t": bg[0] - 60, "label": f"{hhmm(bg[0])} · first helicopter"})
    else:
        tk = [e["t"] for e in ev if e["type"] == "takeoff"]
        hist = np.histogram(tk, bins=np.arange(0, t_end + H, H))[0]
        hb = int(np.argmax(hist))
        out.append({"t": hb * H, "label": f"{hhmm(hb * H)} · busiest hour ({hist[hb]} take-offs)"})
    last = max(e["t"] for e in ev if e["type"] == "delivered")
    out.append({"t": last - 600, "label": f"{hhmm(last)} · last delivery"})
    return sorted(out, key=lambda c: c["t"])


def hhmm(t):
    d, r = divmod(int(t), 86400)
    return (f"day {d + 1} " if d else "") + f"{r // 3600:02d}:{(r % 3600) // 60:02d}"


def compact_session(name, s, traj):
    ev = []
    for e in s["events"]:
        if e["type"] in DROP_TYPES:
            continue
        x = {k: e[k] for k in ("t", "type", "aircraft_id", "base_id", "facility_id", "order_id",
                                "soc", "traj") if k in e}
        d = {k: v for k, v in (e.get("data") or {}).items() if k in KEEP_DATA}
        if d:
            x["data"] = d
        x["t"] = round(x["t"], 1)
        ev.append(x)
    keys = {e["traj"] for e in ev if e.get("traj")} | \
           {r["traj"] for r in s["reservations"] if r.get("traj")}
    for x in s["injected"]:
        keys |= {k for k in x["estimate_trajs"] + x["optimised_trajs"] if k}
    inj = [{"t": x["t"], "lat": x["lat"], "lon": x["lon"], "order_id": x["order_id"],
            "latency_ms": x["answer"]["latency_ms"], "status": x["answer"]["status"],
            "source": x["answer"]["source"], "base": x["answer"]["base_id"],
            "est_eta": x["answer"]["eta_delivery"], "job_wall_s": x["job_wall_s"],
            "t_optimised": x["t_optimised"], "final_source": x["final"]["source"],
            "final_base": x["final"]["base_id"], "final_eta": x["final"]["eta_delivery"],
            "est": [k for k in x["estimate_trajs"] if k and "pt-" in k],
            "opt": [k for k in x["optimised_trajs"] if k and "pt-" in k]}
           for x in s["injected"]]
    return {"name": name, "title": s["title"], "story": s["story"],
            "info": s["scenario_info"], "health": s["health"], "provenance": s["provenance"],
            "fleet0": [{k: a[k] for k in ("id", "base_id", "lat", "lon", "alt_amsl")}
                       for a in s["fleet0"]],
            "events": ev, "reservations": s["reservations"], "zones": s["zones"],
            "kpis": s["kpis"], "injected": inj, "chapters": chapters(name, s),
            "t_end": max(e["t"] for e in s["events"]),
            "traj": {k: traj[k] for k in sorted(keys) if k in traj}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fetch-osm", action="store_true")
    ap.add_argument("--skip-basemap", action="store_true")
    a = ap.parse_args()
    box = json.loads((REPO / "viewer" / "data" / "dem.json").read_text())
    (OUT / "sessions").mkdir(parents=True, exist_ok=True)
    bundle = json.loads((REPO / "viewer" / "data" / "bundle.json").read_text())
    if a.fetch_osm or not OSM.exists():
        fetch_osm(box)
    osm = json.loads(OSM.read_text())
    if not a.skip_basemap:
        img = basemap(box, osm)
        img.save(OUT / "basemap.jpg", quality=84, optimize=True, progressive=True)
        img.resize((img.width // 2, img.height // 2), Image.LANCZOS) \
           .save(OUT / "basemap_2k.jpg", quality=84, optimize=True, progressive=True)
        zones_png(box, bundle["zones"]).save(OUT / "zones.png", optimize=True)
    rank = {"city": 0, "town": 1, "suburb": 2, "village": 2}
    places = [{"name": e["tags"]["name"], "kind": e["tags"]["place"],
               "lat": e["lat"], "lon": e["lon"]}
              for e in osm["elements"] if e["type"] == "node" and e.get("tags", {}).get("name")
              and box["lat0"] <= e["lat"] <= box["lat1"] and box["lon0"] <= e["lon"] <= box["lon1"]]
    places.sort(key=lambda p: (rank.get(p["kind"], 3), p["name"]))
    (OUT / "places.json").write_text(json.dumps(
        {"attribution": "© OpenStreetMap contributors (ODbL)", "places": places}))
    # The ceiling panel quotes the report's comparison (common 420 legs from the
    # same 5 bases; energy on the 350 legs flyable at every ceiling), not the
    # viewer bundle's per-table totals, which count different leg sets.
    sweep = REPO / "out" / "network" / "data" / "ceiling_sweep.csv"
    if sweep.exists():
        import csv
        with sweep.open() as fh:
            rows = {float(r["ceiling_m"]): r for r in csv.DictReader(fh)}
        for c in bundle["ceilings"]:
            r = rows.get(float(c["ceiling_m"]))
            if r:
                c["report"] = {k: (float(v) if k.startswith(("mean", "waiver")) else
                                   (v == "True" if k == "agl_enforced" else int(float(v))))
                               for k, v in r.items() if k != "ceiling_m"}
    (OUT / "bundle.json").write_text(json.dumps(bundle, separators=(",", ":")))
    (OUT / "static.json").write_text(json.dumps({            # what the Product 5 page needs
        "epoch": bundle["epoch"], "dem": bundle["dem"], "facilities": bundle["facilities"],
        "design": {"open_bases": bundle["design"]["open_bases"], "fleet": bundle["design"]["fleet"]}}))
    # The artifact host serves no .bin, so the terrain goes as JSON: heights in
    # 0.1 m steps above dem_base_m, little-endian uint16, base64.
    import base64
    dem = np.fromfile(REPO / "viewer" / "data" / "dem.bin", dtype="<f4")
    q = np.round((dem - 1000.0) * 10.0)
    assert q.min() >= 0 and q.max() < 65536, "DEM outside the uint16 range"
    (OUT / "dem.json").write_text(json.dumps({
        "encoding": "uint16 little-endian, base64; height_m = dem_base_m + value * step_m",
        "dem_base_m": 1000.0, "step_m": 0.1, "nx": bundle["dem"]["nx"], "ny": bundle["dem"]["ny"],
        "data": base64.b64encode(q.astype("<u2").tobytes()).decode()}))
    (OUT / "dem.bin").unlink(missing_ok=True)
    # Cesium's entity display waits for Assets/approximateTerrainHeights.json
    # (per-tile height bounds, geographic tiling, levels 0-6, key "L-x-y").
    # The pages load Cesium's base URL from replay/cesium/, so we write our own
    # table from the DEM: tiles over the district get its range with a margin;
    # every other tile falls back to Cesium's defaults (-100 km .. 9 km).
    lo = float(np.floor(dem.min() / 100) * 100 - 200)
    hi = float(np.ceil(dem.max() / 100) * 100 + 200)
    heights = {}
    for L in range(7):
        step = 180.0 / 2 ** L
        for x in range(int((box["lon0"] + 180) // step), int((box["lon1"] + 180) // step) + 1):
            for y in range(int((90 - box["lat1"]) // step), int((90 - box["lat0"]) // step) + 1):
                heights[f"{L}-{x}-{y}"] = [lo, hi]
    (OUT / "cesium" / "Assets").mkdir(parents=True, exist_ok=True)
    (OUT / "cesium" / "Assets" / "approximateTerrainHeights.json").write_text(json.dumps(heights))
    traj = json.loads((SESS / "traj.json").read_text())
    index = []
    for name in ("nominal", "peak", "congestion", "failure", "unknown"):
        p = SESS / f"{name}.json"
        if not p.exists():
            continue
        c = compact_session(name, json.loads(p.read_text()), traj)
        (OUT / "sessions" / f"{name}.json").write_text(json.dumps(c, separators=(",", ":")))
        k = c["kpis"][-1]
        index.append({"name": name, "title": c["title"], "story": c["story"],
                      "orders": k["created"], "on_time": k["on_time"], "holds": k["holds"]})
    (OUT / "sessions" / "index.json").write_text(json.dumps(index))
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"{f.relative_to(REPO)}  {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
