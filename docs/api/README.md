# RAPTOR service API guide (schema 1.0)

The service runs RAPTOR's network layer live:

- **Orders in.** Each order is answered with an assignment: base, aircraft, 4D trajectory and ETAs.
- **Events out.** Every change is streamed on a WebSocket in the Product 4 event schema ([`docs/event_schema.md`](../event_schema.md), 1.1).

Files in this folder:

- [`openapi.json`](openapi.json): the OpenAPI document, generated from the pydantic models in `raptor_service/schemas.py`.
- [`examples/`](examples/): one real request or response per payload, each validated against its schema by `tests/test_service_engine.py`.

All times are **emulation seconds since 00:00 of day 1**. Wall-clock times appear only in latency fields and in the `wall` field of stream messages.

## 1. Start the service

```bash
pip install -e '.[service]'
python -m scripts.run_service                     # http://127.0.0.1:8765, clock paused
python -m scripts.run_service --start --speed 60  # running, one emulated hour per minute
python -m scripts.run_service --estimated         # no Product 4 leg table needed
```

The service loads the Product 4 artefacts:

- `out/network/leg_table_va23_150.json`;
- `out/network/design.json`;
- facility realization 0.

It then starts the nominal scenario. Useful URLs:

| URL | What it is |
|---|---|
| `http://127.0.0.1:8765/docs` | interactive API (Swagger UI) |
| `http://127.0.0.1:8765/viewer/live.html` | CesiumJS live view (needs `viewer/data/`, written by `python -m scripts.export_viewer_bundle`) |

Regenerate this folder with:

```bash
python -m scripts.run_service --export-docs
```

## 2. Create an order

```bash
curl -s -X POST localhost:8765/v1/orders -H 'Content-Type: application/json' -d '{
  "order_type": "emergency_kit", "urgency": "emergency",
  "destination_facility_id": "cs-nanegalito", "payload_kg": 1.5}'
```

Example request and response: [`examples/order_request_facility.json`](examples/order_request_facility.json) and [`examples/order_response_facility.json`](examples/order_response_facility.json).

**The destination.** Give exactly one of:

- `destination_facility_id`;
- `destination_latlon` (an arbitrary drop point).

**The origin.** It is optional:

- **Without one,** the item comes from the nearest supplier the network can fly to, under the Product 4 flow rules: a blood bank for blood, a hospital pharmacy for medication. For a lat/lon destination, it comes from the base that reaches the point fastest.
- **Lab samples** need an origin: the place where the sample is taken.

**Requests that are refused (HTTP 422).**

- Payload over the vehicle's 2.5 kg.
- Blood from a facility without a blood bank.
- A lab sample to a facility without a clinical lab.
- An unknown facility.
- A point outside the terrain model.

**The response** is an `Assignment`. Its `status` is one of:

| `status` | meaning | ETAs |
|---|---|---|
| `assigned` | an aircraft is committed | the plan: `eta_departure`, `eta_delivery` |
| `queued` | no aircraft can leave now | `null` until an `order_assigned` event arrives |
| `failed` | no feasible mission | none |

For `queued`, `base_id` and `legs` give the mission that will be flown. For `failed`, `reason` says why.

Every assignment also carries:

- `flight_time_s`, `energy_wh`, `soc_after`;
- `compliance`: level, safety, `waiver_m` (height above the 122 m AGL rule the route needs);
- `agl_enforced`;
- `source`: `cache` (Product 4 leg table), `estimated` (straight line, no terrain or airspace) or `optimized` (re-planned by RAPTOR in this session);
- `latency_ms`.

**HTTP 202.** An order that needs a leg the table lacks (an arbitrary point, or a pair never built) is answered at once with a straight-line **estimate** and `job_id` set. RAPTOR's planner runs in the background: the same `_plan_pair` that builds the leg table, on a process pool.

When the job finishes:

- the estimate is replaced in the table;
- every order that used it gets an `assignment_updated` event with `source: "optimized"`.

Follow a job with `GET /v1/jobs/{job_id}`.

## 3. Follow it

```bash
curl -s localhost:8765/v1/orders/m00001                   # status, assignment, history
curl -s 'localhost:8765/v1/trajectories/h-pablo-arturo-suarez>cs-nanegalito@va23/150'
```

The trajectory is a GeoJSON LineString Z with one `t_offset_s` per vertex, in still air at the design payload. The flown time scales with payload, wind and model noise: a `takeoff` event's `eta_s` gives the actual arrival.

**Event stream.** Each message is `{"event_schema_version": "1.1", "wall": <unix s>, "event": {...}}`. The first message is a `hello`. Add `?replay=true` to receive the recent log first.

```python
import asyncio, json, websockets

async def follow(order_id):
    async with websockets.connect("ws://127.0.0.1:8765/v1/events") as ws:
        while True:
            ev = json.loads(await ws.recv())["event"]
            if ev.get("order_id") == order_id:
                print(ev["t"], ev["type"], ev.get("data", {}))
                if ev["type"] in ("delivered", "order_failed", "order_cancelled"):
                    return

asyncio.run(follow("m00001"))
```

An order goes through:

```
order_created → order_assigned (or order_queued … order_assigned) → order_picked_up → delivered
```

`assignment_updated` events appear along the way for:

- traffic holds;
- pad waits;
- optimised routes.

Cancel with `DELETE /v1/orders/{id}`. This works only before an aircraft is committed; afterwards the service answers HTTP 409.

## 4. Drive the emulation

| call | effect |
|---|---|
| `POST /v1/sim/scenario` `{name, seed, dispatcher, demand_multiplier, surges, failures, weather, traffic, separation, background_traffic, temp_zones, …}` | load a scenario (replaces the current one) |
| `POST /v1/sim/clock` `{"action": "start", "mode": "realtime", "speed": 60}` | real time ×k |
| `POST /v1/sim/clock` `{"action": "pause"}` / `{"action": "step", "step_s": 600}` | pause, step |
| `POST /v1/sim/clock` `{"action": "run_until", "until_s": 36000}` / `{"action": "finish"}` | as fast as possible |
| `GET /v1/kpis` | live KPIs (`raptor.network.kpis`) + traffic metrics + latency |
| `GET /v1/fleet` | every aircraft: state, position, SOC, orders |
| `GET /v1/traffic` | active 4D reservations and temporary zones |
| `POST /v1/aircraft/{id}/fail` | take an aircraft out of service |
| `POST /v1/sim/zones` | add a temporary no-fly zone |

Two seeded runs of the same scenario give identical event logs. Every scenario response lists which of its inputs were synthetic.

## 5. Versioning

Every payload carries `schema_version` (1.0), and `/v1/health` reports:

- the RAPTOR version;
- the event schema;
- the leg-table hash;
- the AGL ceiling;
- whether the ceiling is enforced.

Adding an optional field is a minor version. Removing or renaming one is a major version, served under a new path prefix.
