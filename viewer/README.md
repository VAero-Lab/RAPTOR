# Network viewer (CesiumJS)

An interactive 3-D replay of the operations-network simulation over the district DEM. It needs no Cesium ion token and no build step: CesiumJS comes from its CDN, the terrain comes from the project DEM, and the imagery comes from OpenStreetMap tiles.

```bash
python -m scripts.run_network_scenarios        # results (needs out/network/leg_table_va23_150.json)
python -m scripts.export_viewer_bundle         # writes viewer/data/ (about 1-2 min)
python -m http.server 8000 -d viewer           # then open http://localhost:8000
```

`--estimated` on the first two commands runs the same pipeline on straight-line legs, so the viewer works before the optimised leg table exists. A local HTTP server is required, because browsers refuse `fetch` from `file://`.

## Controls

| control | what it does |
|---|---|
| Scenario | A routine day, B rural emergencies, C respiratory surge with storms, D mass-casualty incident; the scenario's question is shown below it |
| Network: sized design / p bases | the simulation-sized network, or the p-median network with p bases (each simulated under that scenario's baseline demand) |
| demand, fleet | demand multiplier ×0.5 to ×2 and aircraft per base −2 to +2, applied to the sized network |
| realization | rings on the bases the MILP opens under each synthetic draw of the unknown facility attributes, which shows how robust the design is |
| AGL ceiling | statistics of each leg table built: flyable legs, legs needing a height waiver, unsafe legs, mean energy |
| speed | clock multiplier, 1× to about 2,000× |
| zones, legs, 122 m envelope, trails, labels | layer toggles; the envelope draws a translucent wall from the ground to 122 m AGL under each assigned leg, so flight above the RDAC 101.185 ceiling is visible |

Every slider position is a precomputed run: the export simulates the whole grid. The KPI panel shows replication means, and the replay shows replication 0:
- aircraft move along the optimised leg geometry;
- deliveries flash at the facility, coloured by urgency (red emergency, orange urgent, blue routine), with a black ring when late;
- a banner marks weather no-fly windows.

Multi-day scenarios (C) are cut to 3 days in the grid to keep the bundle small; the study script runs the full week.

## Files

- `index.html`, `style.css`, `app.js`: the viewer; plain JavaScript, no framework.
- `data/dem.bin`, `data/dem.json`: Float32 terrain grid for `CustomHeightmapTerrainProvider`.
- `data/bundle.json`: facilities, zones, designs, legs and the run grid. The data directory is generated and git-ignored.

The time axis starts on an arbitrary Monday, 2026-03-02 at 00:00 in Quito (UTC−5).

## Live client (`live.html`)

The same scene, driven by the running service instead of a precomputed bundle. It has no planning or scheduling logic of its own. It only renders what the service's REST endpoints and its `/v1/events` WebSocket send.

```bash
pip install -e '.[service]'
python -m scripts.run_service --speed 60 --start
# http://localhost:8765/viewer/live.html
```

| control | what it does |
|---|---|
| clock | start, pause, +10 min, and speed ×1 / ×10 / ×60 / ×600 |
| Scenario + seed | loads a preset into the service: nominal day, demand peak ×3, congestion (background traffic, 150 m separation), aircraft failure at 11:00, high wind / rain |
| Inject an order | type, urgency and mass. Destination: click a facility, or shift-click the map for an arbitrary point (answered at once with a straight-line estimate, then optimised in the background). Origin: alt-click a facility (needed for lab samples) |
| KPIs, Orders | live KPI table; click an order to see its assignment, ETA and legs |
| toggles | zones, 4D reservation tubes, trails, SOC labels |
| record | records the canvas to a WebM file |

Temporary no-fly zones and aircraft failures sent through the API (`POST /v1/sim/zones`, `POST /v1/aircraft/{id}/fail`) appear on the map. A banner shows when the WebSocket drops and reconnects.
