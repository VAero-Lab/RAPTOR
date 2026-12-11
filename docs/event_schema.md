# Event log schema 1.1

The simulator (`raptor.network.simulation`) records every state change of the operation as one event. The same events feed three readers:

- the KPIs (`raptor.network.kpis`);
- the CesiumJS replay (`viewer/`);
- the live WebSocket stream of the Product 5 service (`WS /v1/events`), each event wrapped as `{event_schema_version, wall, event}`.

Product 5 must send exactly these events, so this schema is a contract.

## File format

A log is a JSON Lines file:

- the first line is a header: `{"schema_version": "1.1", "meta": {...}}`;
- each following line holds one event, in time order.

Two runs with the same inputs and seed produce byte-identical logs; `tests/test_network_core.py` checks this.

A change that adds an event type or an optional `data` key is a minor version. A change that removes or renames a field is a major version. `EventLog.load` refuses a log with a different major version.

**What changed in 1.1** (Product 5, minor): three event types are now emitted — `order_cancelled`, `traffic_hold` and `assignment_updated` — and `takeoff` may carry `alt_offset_m`, `conflicts_resolved` and `reroute_requested`. A 1.0 reader can read a 1.1 log: unknown types can be skipped, and with traffic off and no cancellations the simulator writes exactly the 1.0 events (`tests/test_service_engine.py` checks the service against the batch simulator line by line).

## Fields of every event

| field | type | meaning |
|---|---|---|
| `t` | float | time in seconds from the start of the run, stored to the millisecond |
| `type` | string | one of the types below |
| `order_id` | string or null | the order concerned |
| `aircraft_id` | string or null | `<base id>#<n>` |
| `base_id` | string or null | the aircraft's base |
| `facility_id` | string or null | the facility where the event happens |
| `payload_kg` | float or null | payload on board after the event |
| `soc` | float or null | aircraft state of charge after the event, from 0 to 1 |
| `leg_ref` | string or null | the leg-table geometry being flown: `<from>><to>@<vehicle>/<ceiling>` |
| `data` | object | extras that depend on the type (see below) |

Null fields and an empty `data` are omitted from the file.

## Event types

Every aircraft event carries `data.state`, the aircraft's state after the event. Summing the time spent in each state gives exactly the length of the run (the conservation test). The states are `idle`, `preparing`, `waiting`, `flying`, `holding`, `servicing`, `swapping`, `charging` and `maintenance`. The first five count as utilisation.

### Orders

- **`order_created`**: the order enters the system.
  - `facility_id` is the facility that asked.
  - `data`: `order_type`, `urgency`, `pickup_id`, `dropoff_id`, `deadline_s` (the absolute time the response target expires).
- **`order_queued`**: no aircraft can take the order yet.
  - `data.reason` says why.
- **`order_assigned`**: the order is given to an aircraft.
  - `data.eta_s` is the expected delivery time (absolute).
  - `data.n_stops` and `data.tour` (facility ids) describe the planned tour.
- **`order_picked_up`**: the item is loaded at the pickup facility.
- **`delivered`**: the item reaches the dropoff facility.
  - `data`: `response_s` (from creation), `urgency`, `order_type`, `on_time`.
- **`order_failed`**: the order will not be served.
  - `data.reason`: no feasible mission, or not served before the end of the drain period.
  - `data.urgency`.

- **`order_cancelled`** (1.1): the requester withdrew the order before an aircraft was committed (`DELETE /v1/orders/{id}`).
  - `data`: `reason`, `urgency`.
  - Cancelled orders are left out of every KPI and counted in `kpis.cancelled`.
- **`assignment_updated`** (1.1, live service only): the plan of an order changed without a new assignment.
  - `data.reason`: `traffic_hold`, `pad_wait` or `optimized route available`.
  - `data`: `delay_s`, `eta_delivery` (new absolute ETA, null while queued), `source` (`cache` / `optimized` / `estimated`), `job_id` for an optimisation.

Every order ends `delivered`, `order_failed` or `order_cancelled`.

### Aircraft

These events are named by the state they enter.

- **`preflight_start`** → `preparing`. Lasts 180 s, or 60 s for an emergency.
- **`pad_wait`** has two forms:
  - **On the ground** → `waiting`. A busy pad or the weather holds the departure. `data.until` is when it can depart. With traffic on (1.1), `data.on_pad = true` and `data.reason = "destination pad booked"` mark an aircraft that waits on the pad at an intermediate stop, so it does not arrive at a booked pad.
  - **In the air** → `holding`. `data.in_air = true`: the aircraft hovers until the destination pad is free at `data.until`, at the vehicle's hover power (charged into the next `landing`'s `energy_wh`). With traffic on (1.1), `data.priority = "reserve"` marks a priority landing: waiting longer would have left less than the 15 % reserve plus the rest of the tour, so the aircraft lands at once and the pad's capacity is exceeded.
- **`traffic_hold`** (1.1) → `waiting`. The departure is delayed by strategic deconfliction (Product 5 traffic model).
  - `data`: `until` (the new departure time), `conflicts` (reservations the undelayed leg would have conflicted with), `reason`.
  - `data.on_pad = true` at an intermediate stop, where the aircraft keeps the pad while held; at its base it waits off the pad.
- **`takeoff`** → `flying`.
  - `leg_ref` names the leg flown.
  - `data`: `to`, `eta_s` (arrival time), `time_scale` (actual leg time ÷ the geometry's time, i.e. the leg noise).
  - With traffic on (1.1): `alt_offset_m` (cruise shifted by deconfliction), `conflicts_resolved`, `reroute_requested` (no conflict-free slot within the delay limit; re-routing is not done in v1, the leg took a longer delay).
  - The viewer moves the aircraft along the geometry scaled by `time_scale`.
- **`landing`** → `servicing`.
  - `data.energy_wh`: energy drawn on the leg, holding included.
  - `data.flight_s`: flight time of the leg.
- **`battery_swap_start`** → `swapping`.
  - `data`: `soc_out` (charge of the pack taken out), `wait_s` (time waiting for a charged pack), `cycle` (depth of discharge).
- **`battery_swap_end`** → `idle`.
- **`charge_start`** has two forms:
  - **Aircraft recharging in place** → `charging`. `data` has the same keys as a swap.
  - **Removed pack on a charger**: no aircraft; `base_id` is set.
    - `data.pack_soc` is the pack's charge.
    - `data.until` is when it will be full.
    - It can be stamped in the future, when the charger is still busy; the log inserts it in time order.
- **`charge_end`** → `idle`.
- **`aircraft_idle`** → `idle`.
- **`aircraft_failure`** → `maintenance`. Repair time is log-normal around `mttr_h`.
- **`aircraft_repaired`** → `idle`.

### Operation

- **`grounded`**: a no-fly window starts (storm, wind above the Beaufort limit).
  - `data.until`: when the window ends.
- **`ungrounded`**: the window ends.
- **`run_start`**, **`run_end`**: bracket the run. `meta.t_end` equals the `t` of `run_end`.

## Header `meta`

The header carries:

- `duration_s` and `warmup_s`;
- `seed` and `label`;
- the open bases and fleet;
- the leg-table source, vehicle and ceiling;
- `agl_enforced`.

The live service adds `service`, `scenario` (the full `ScenarioRequest`), `emulation_inputs_seed` and `leg_table_hash`.

A replay should show `agl_enforced` and `label`, so that a run made with the ceiling relaxed, or on synthetic facility attributes, can never be mistaken for a regulatory or real one.
