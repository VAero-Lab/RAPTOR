# Round 5 — Operations Network and Live Emulation

**What this document is.** A record of the two upgrades built in this
round: the **operations network** (Product 4: where to put bases, how
many aircraft, how a day of medical deliveries plays out) and the **live
emulation service** (Product 5: the same simulator driven by orders
arriving over an API, with traffic deconfliction, and a browser client).
It says what was built, what the numbers say, what was found and fixed on
the way, and what is still open. It is written for someone who was not
present for the work.

The findings keep the ROUND4 structure: what the code does, why that
matters, what the numbers are, and what is still required of you.

**Status:** everything described here is uncommitted in the working tree.

---

## Summary

| Area | What happened |
|---|---|
| **Leg table** | 1,980 base→facility legs optimised once each at the heaviest payload, then re-evaluated for lighter payloads and three wind cases; a ceiling sweep at 122 (enforced), 150, 200 and 300 m AGL |
| **Network design** | A MILP location model (min-cost, max-coverage, min-energy, p-median, p-center, a cost–coverage Pareto front) and fleet sizing by simulation, over 20 synthetic draws of the unknown facility attributes |
| **Simulation** | A discrete-event simulator with pads, chargers, spare packs, weather no-fly windows and two dispatchers, run over four medical scenarios with replications and confidence intervals |
| **Service** | A FastAPI service that runs the same simulator live: order intake in under 2 ms, a WebSocket event stream, a scaled real-time clock, and background route optimisation for destinations not in the table |
| **Traffic** | 4D reservations with horizontal, vertical and time separation, resolved by delay, then by altitude layer, then by a re-route request |
| **Viewers** | CesiumJS: a replay viewer with sliders over precomputed runs, and a live client with order injection, clock control and a 4D-tube overlay |
| **Validation** | Nine checks for the service: latency, cross-check against Product 4, demand peaks, congestion, aircraft failure, determinism, unknown destinations, and cached against freshly optimised routes |

**The decision about Omniverse.** Neither product needs it. Every number
comes from headless code. The viewer is CesiumJS in a browser, which
anyone with the link can open, with RAPTOR's own DEM as terrain and no
Cesium ion token. Nothing under `raptor/` or `raptor_service/` imports
`omni`, `pxr` or `carb`. `raptor.network` needs only numpy and scipy: the
MILP runs on scipy's built-in HiGHS and the simulator is a `heapq` loop.

**The most consequential finding** concerns the leg table's word
"feasible". It means *safe clearance, legal airspace, enough battery and
within an hour*. **It does not mean "within the AGL ceiling".** Under the
enforced 122 m table, 58 of the 354 "feasible" hub legs still go above
122 m somewhere, by up to 584 m. Under the 150 m table, 192 of the 1,703
feasible legs exceed 150 m. See Finding 2.

**The most useful operational result** is that **chargers, not aircraft,
were the bottleneck** in the first runs. See Finding 4.

**The most important open item for Product 5** is that the cross-check
against Product 4 is exact with traffic off (20/20 identical event logs),
while switching deconfliction on moves the KPIs, as it should. The two
should therefore not be quoted as the same model. See Finding 10.

**The most serious defect found in this round** was in the simulator:
an aircraft hovering for a busy pad could run its battery to zero, and
nothing noticed. Traffic holds made it happen at a single-pad pick-up
site. A reserve safety net now turns those cases into counted priority
landings. See Finding 8.

---

# Product 4 — Operations network

## Finding 1 — One optimisation per leg, not twelve

**What the code does.** The spec asked for a leg table keyed by origin,
destination, payload class, wind case and ceiling. Optimised separately,
that is about six days per vehicle on 32 cores: 1,980 pairs, four
payload classes, three wind cases, about 500 s each.

`scripts/build_leg_table.py` optimises each pair **once, at the heaviest
payload (2.5 kg)**, then re-evaluates energy for 0, 1 and 2 kg and for
the calm, annual-mean and windiest-month cases on that same route.

- Energy at each payload comes from `analyze_path_energy`.
- Wind enters as the existing `wind_penalty_report` time penalty, charged
  at the leg's mean fixed-wing power. The entry's `notes` record that
  this is an estimate.
- Results are cached per pair under a hash of the DEM, vehicle, airspace,
  RAPTOR version and algorithm, so a rebuild only optimises pairs whose
  inputs changed.

**What it gives.** The 150 m table: 1,980 pairs, 1,703 flyable at the
design payload. Of those, 139 use the plain terrain-following corridor:
the optimised path still touched terrain, but the corridor cleared it
(the entry's notes say so).

**What to do about it.** The route is fixed at the heaviest payload. A
lighter aircraft could in principle take a lower or shorter route, so the
lighter-payload energies are upper bounds.

## Finding 2 — "Feasible" does not include the ceiling

**What the code does.** `LegEntry.feasible` is
`safe and not blocked and trackable and reserve met and under an hour`.
The AGL ceiling enters the optimiser as a penalty and a bound on the
corridor. It is not a test on the result. `waiver_m` records the largest
excess over the regulatory 122 m along the flown path.

**Why that matters.** The two most natural readings of the ceiling sweep
are wrong:
- "The 122 m table is the legal network": no. 58 of its 354 flyable hub
  legs go above 122 m somewhere, which is the waiver fallback inherited
  from the planner.
- "The 150 m table stays under 150 m": also no.

The excess is concentrated where terrain falls away faster than the
aircraft's descent limit allows it to follow, such as valley edges and
the Pichincha flank.

**The numbers** (420 legs from the 5 largest hubs, present in every
table, 2.5 kg, calm):

| Ceiling | Flyable | Flyable *and* within this ceiling | Flyable, above 122 m somewhere | Mean energy on the 350 legs flyable at every ceiling |
|---|---|---|---|---|
| 122 m, enforced | 354 (84 %) | 297 (71 %) | 58 | 105.2 Wh |
| 150 m | 379 (90 %) | 350 (83 %) | 301 | 102.3 Wh |
| 200 m | 401 (95 %) | 390 (93 %) | 331 | 100.9 Wh |
| 300 m | 411 (98 %) | 403 (96 %) | 339 | 101.0 Wh |

- Relaxing the ceiling buys **reach**, not energy. The share flyable
  within its own ceiling rises from 71 % to 96 %.
- Energy on the common legs falls by 4 % from 122 to 200 m, then stops
  falling. Mean flight time does not move (9.3 min).
- At 150 m, 301 of 379 flyable legs go above 122 m somewhere. **Under a
  150 m regime, most legs need the waiver**: the relaxed ceiling is used,
  not merely allowed.

Figure N2's right panel shows all three bars. The first version plotted
only "flyable", and its energy line mixed different leg sets on a 1 Wh
axis. Both are fixed.

**What to do about it.** Decide which semantics the paper and the
network should use:
1. **Keep it** (as now). "Feasible" means *flyable with the waiver
   reported*, and every quoted network result must say which ceiling's
   waiver it assumes.
2. **Make the ceiling hard.** Add `waiver_m <= ceiling − 122` to the
   feasibility test. This is a one-line change in
   `raptor/network/leg_table.py` (in `_plan_pair`), but it changes Product
   4 numbers, so it was not made overnight.

## Finding 3 — Nanegalito: reachable, but not from everywhere

Early in the work, the CAM → Nanegalito leg failed the clearance check at
every setting tried. The direct line climbs over a 4,100 m shoulder of
Pichincha faster than the aircraft's 10.7° climb limit allows. This was
first read as "the rural northwest needs its own base".

**That was too strong.** With lateral routing in the full table,
Nanegalito is reachable at 2.5 kg from:
- Pablo Arturo Suárez: 22.1 min;
- Calderón: 21.6 min, by the corridor;
- Espejo: 24.4 min;
- San Bartolo: 24.2 min.

Only **CAM → Nanegalito** stays unsafe among the design's bases. Every
route to Nanegalito needs a large height waiver (190–380 m), so it is
reachable only under a waiver regime.

**What to do about it.** Quote scenario B as "Nanegalito is served from
PAS or Calderón in about 22 minutes, under a height waiver", not as
"unreachable".

## Finding 4 — Chargers were the bottleneck, and the capacity model counted the wrong hours

**What the code was doing.** The first runs used 2 chargers per base.

**Why that is wrong.** Aircraft came back, swapped packs, and then
waited for a charged pack. Routine p95 reached 11 h at only 44 %
utilisation: the aircraft were idle and the chargers were saturated.
Separately, the location model computed capacity over 24 hours, while
demand arrives mostly between 07:00 and 17:00.

**What changed.**
- The default is now 2 chargers *per aircraft*.
- The location model checks charger throughput.
- The location model uses a 12-hour operating day.

**What it does now.** In the sensitivity study (scenario A, 5
replications), going from 1 to 3 chargers per aircraft changes nothing.
With swaps, charger capacity is no longer binding. Spare packs are now
the binding item: with 1 spare per aircraft, on-time share falls to 0.45,
the same as recharging in place.

## Finding 5 — Two simulator bugs found by the KPIs

- **Orders aboard an aircraft at the end of a run were never closed.**
  They were neither delivered nor failed, so on-time shares silently
  excluded them. Every order now ends delivered or failed.
- **The in-memory event log was out of time order**, although the file
  on disk was sorted. Live consumers of the log (the service) would have
  seen it. Fixed at emission.

## The design and the scenarios

All results are for VA23 over the 41 facilities, realization 0 of the
synthetic attributes, on the 150 m table, at 323 orders/day. Means are
over replications, with 95 % confidence intervals (Student-t) in
`out/network/results.json`.

**Network.**
- The min-cost design opens **CAM, Calderón, Pablo Arturo Suárez and San
  Bartolo**.
- The MILP fleet is {PAS 4, Calderón 1, CAM 4, SB 8}. Sized by
  simulation, it is {PAS 1, Calderón 1, CAM 3, SB 8} = **13 aircraft**,
  with every target met:
  - emergency p95 ≤ 30 min;
  - urgent p95 ≤ 60 min;
  - on-time share ≥ 95 %.
- No ordered item is uncoverable.
- Pareto front (aircraft / cost): 5 / 190k, 7 / 250k, 7 / 290k,
  10 / 380k, 12 / 440k, 14 / 500k, 15 / 610k. The costs are placeholders.
- Robustness: across the 20 attribute draws, San Bartolo is opened in
  18, PAS in 17, Calderón in 10, Valles in 9 and CAM in 6. **San Bartolo
  and PAS are the robust core.** The other two are design-specific.

**Scenarios.**

| Scenario | Dispatcher | On time | Emergency p95 [min] | Urgent p95 [min] | Routine p95 [min] | Utilisation | Wh / delivery |
|---|---|---|---|---|---|---|---|
| A routine day | greedy | 0.966 | – | 31.3 | 155.6 | 0.44 | 211 |
| A routine day | batching | 1.000 | – | 27.3 | 64.4 | 0.25 | 118.5 |
| B rural emergencies | greedy | 0.994 | 21.7 | 23.4 | – | – | – |
| C respiratory surge + storms | batching | 0.674 | – | 85.6 | 678 | – | – |
| D mass-casualty incident | greedy | 0.891 | 24.5 | – | – | – | – |
| D mass-casualty incident | batching | 0.997 | 21.1 | – | – | – | – |

- **A:** batching halves energy per delivery and cuts routine p95 from
  2.6 h to 1.1 h, on a lighter fleet load. It is the better dispatcher
  for lab rounds.
- **B:** emergency p95 is 21.7 min, against a 30 min target. The 15 min
  target the scenario was first framed around is not met from the city
  for the outer ring.
- **C:** a week at ×3 with afternoon storms is beyond the sized fleet.
  Routine work queues for 11 h at p95. This is the saturation case,
  shown as a curve, not a design point.
- **D:** in the focus window, emergencies stay on time (0.985 greedy,
  0.993 batching). Batching keeps the routine background from crowding
  out the response.

**Sensitivity** (scenario A, greedy; on-time share at each end):

| Factor | Low end | High end |
|---|---|---|
| demand ×0.5 / ×1.5 | 1.00 | 0.45 |
| fleet −1 / +1 per base | 0.65 | 1.00 |
| recharge in place / swap | 0.45 | 1.00 |
| spare packs 1 / 5 per aircraft | 0.45 | 1.00 |
| preflight ×2 / ×0.5 | 0.87 | 1.00 |
| leg-time error 0 / 15 % | 1.00 | 1.00 |
| chargers 1 / 3 per aircraft | no change | no change |

Demand, fleet and the battery policy matter. A 15 % error in leg times
does not.

**Figures** (`out/network/figures`, png + pdf, enlarged paper style):
- N1 facilities;
- N2 leg matrix and ceiling sweep;
- N3 coverage and fleet against p;
- N4 chosen network;
- N5 Pareto front;
- O1 response ECDFs;
- O2 Gantt chart (D);
- O3 queue and fleet (A);
- O4 fleet sizing;
- O5 rural reach (B);
- O6 surge backlog (C);
- X1 scenario comparison;
- X2 tornado.

---

# Product 5 — Live emulation service

## What it is

`raptor_service` is a separate package (the `service` extra: fastapi,
uvicorn, pydantic, websockets) that runs the Product 4 simulator live.
It runs headless, and the browser is only a client.

```
HTTP / WS clients ──▶ app.py (FastAPI, async) ──▶ Engine ──▶ raptor.network Simulator
                                │                     │            │
                         clock driver (0.1 s)   TrafficManager   EventLog ──▶ listeners ──▶ WS fan-out
                                                      │
                                               JobManager (process pool, real optimiser)
```

- **Engine** (`engine.py`): holds the simulator, the leg table, the
  design and a clock.
  - `create_order` validates the request.
  - It resolves an arbitrary lat/lon to a virtual node (`pt-0001`, …).
  - It estimates any missing legs by straight line.
  - It submits a background optimisation job for them.
  - It hands the order to the simulator and returns an assignment with an
    exact ETA.
  - The endpoints are async, so the engine is only ever touched on the
    event-loop thread.
- **Clock** (`clock.py`): either *as fast as possible* or scaled real
  time (×k). A driver task advances the simulator every 0.1 s.
- **Jobs** (`jobs.py`): a `ProcessPoolExecutor` runs the real
  `_plan_pair` with the table's configuration and the same pair-hash
  cache. Results are absorbed on the engine thread. The leg table
  updates, and affected orders get an `assignment_updated` event.
- **Store** (`store.py`): a SQLite snapshot of a run.
- **API**:
  - REST: `/v1/orders` (201, or 202 with a `job_id`, or 422), `/v1/fleet`,
    `/v1/trajectories/{leg}`, `/v1/sim/scenario`, `/v1/sim/clock`,
    `/v1/sim/zones`, `/v1/kpis`, `/v1/traffic`, `/v1/jobs/{id}`.
  - WebSocket: `/v1/events`, with optional replay.
  - Reference: [`docs/api/README.md`](api/README.md),
    `docs/api/openapi.json`, and 14 request/response examples.
- **Event schema 1.1** adds `order_cancelled`, `traffic_hold` and
  `assignment_updated` ([`docs/event_schema.md`](event_schema.md)).

## Finding 6 — Traffic is 4D reservations, resolved delay-first

**What the code does.** Every departure requests a reservation along its
leg's 4D path.
- The path is resampled every H/2 metres.
- Two samples conflict when they are within H horizontally, within V
  vertically and within the time buffer of each other.
- Terminal areas (150 m around a pad) are excluded, because the pad
  model already serialises them.

Each conflicting sample pair forbids one interval of departure delays.
The smallest free delay comes from one union of intervals.

**Order of resolution:**
1. Delay, up to 600 s.
2. A cruise-altitude layer (+20, −20, +40 m), kept inside the 60–150 m
   AGL band.
3. Otherwise, a re-route request, which is counted but not yet acted on.

The `altitude_first` strategy swaps steps 1 and 2. Temporary zones hold a
leg until they expire. Background flights (an ECU 911 helipad, a police
helicopter) are reserved first and never moved.

**Defaults** (researched; `data/emulation_priors.json`):
- 100 m horizontal (range 50–150);
- 20 m vertical (15–30);
- 60 s time buffer (30–90).

## Finding 7 — A held aircraft must keep its pad

**What the code was doing.** The first version planned the traffic hold
at take-off time. An aircraft held at an intermediate stop then stayed on
the pad past its booked slot, and a second aircraft could be cleared onto
the same pad.

**What changed.** The departure is now planned **when the pad is
booked**: the pad booking and the reservation are made together.
- At an intermediate stop, the aircraft keeps the pad while held. The
  pad hold is occupancy + service + delay + occupancy.
- At its base, it waits off the pad.
- The departure then flies with `prereserved=True` and is confirmed
  against the traffic manager.

**What it does to Product 4.** Nothing, when traffic is off. The
simulator path is byte-identical, and the event logs match exactly (see
Finding 10). With traffic on, pad queueing and holding energy are reported
as their own KPIs.

## Finding 8 — Hovering for a pad could run a battery flat

**What the code was doing.** Pads are booked when an aircraft arrives. An
aircraft that arrives at a busy pad hovers until it is free, and the hover
is charged at the vehicle's hover power (2.5 kW for VA23). Nothing
checked the battery during that wait: the state of charge was clamped at
zero, and the aircraft flew on.

**Why that went wrong with traffic on.** CS Cotocollao has one pad and is
a pick-up point on many tours. An aircraft held there for a 4D
reservation keeps the pad (Finding 7). Meanwhile three or four aircraft
already on their way arrive and stack up hovering, for up to 16 minutes.

In a nominal day with traffic on, 3 of 4 seeds ended with aircraft
landing below the 15 % reserve, two of them at 0 %. With traffic off
(Product 4), no landing went below 19.7 %, even at ×3 demand, though
there are still 2–6 hours of airborne pad waits a day, with single waits
of up to 12 minutes.

**What changed** (traffic mode only; Product 4 stays byte-identical):
1. **The destination pad is planned with the departure.** An aircraft
   that would arrive at a booked pad waits on the ground first, at its
   base or on the pad it already holds. This helps only a little, because
   pads are booked on arrival: a departure cannot see aircraft already
   heading to the same pad.
2. **A reserve safety net.** If hovering longer would leave less than the
   15 % reserve *plus the planned energy of the rest of the tour* (at the
   heaviest payload class, since pick-ups are not yet aboard), the
   aircraft lands at once. The pad's capacity is exceeded instead of the
   battery. Each such landing emits `pad_wait` with
   `priority: "reserve"` and is counted.

**What it does to the numbers.** On the same four seeds, landings below
the reserve fall to 0, with 0–12 priority landings per day. Over the 20
validation realizations of the nominal day, there are 7.8 priority
landings per day, no landing below the reserve, and a lowest landing state
of charge of 15.0 %. Under congestion there are 2–10 per day, fewer with
altitude-first.

**What to do about it.** The priority landings measure a real capacity
problem at single-pad pick-up sites. Three proper fixes are possible,
none of them built:
- book pads at dispatch rather than on arrival;
- make the dispatcher pad-aware;
- give busy pick-up sites a second landing spot.

Product 4 has the same unchecked hover. It never breached the reserve in
the runs checked, but nothing guarantees that.

## Finding 9 — Inputs that nobody has measured are drawn, and labelled

Each emulation input carries a provenance tag: `confirmed`, `researched`
or `synthetic`, with confirmed taking precedence over researched, and
researched over synthetic. Synthetic values are drawn per realization
(seed `[seed, 6000]`, 20 realizations). `_enforce` adjusts only synthetic
values to keep the set consistent; `check()` lists the rules.

**Researched** (sources in [`emulation_research.md`](emulation_research.md)):
- separation minima;
- the AGL band;
- pack maximum C-rate;
- failure rates of 0.76–2.17 per 100 flight hours;
- pack cycle life of 500;
- Quito's afternoon rain peak (13–17 h);
- the Beaufort limit.

**Synthetic:**
- ground-handling times (triangular priors);
- repair times (log-normal, median 4 h);
- the eight-item catalogue and its shares;
- surge shapes;
- the morning rain window;
- the weather Markov probabilities;
- the background-traffic helipad position (approximate).

**Not simulated:** pack fade and retirement. `fade_per_cycle` and
`soh_retire` are drawn but nothing consumes them yet. The research
document says so.

## Validation

`python -m scripts.run_emulation_validation --workers 24` writes
`out/emulation/results.json`, `tables.md` and figures E1–E6. Unless
stated otherwise, each check runs over the 20 synthetic realizations.

Every table is in `out/emulation/tables.md`; per-realization values are in
`out/emulation/data/*.csv`.

| Check | Result |
|---|---|
| **Order-intake latency** (nominal day, 20 × 326 orders) | engine p95 0.47 ms, HTTP p95 1.04 ms (target 200 ms). An order to an arbitrary point, which first estimates 8 new legs: p95 88 ms |
| **Cross-check, traffic off** | identical event logs with Product 4 in **20 / 20** realizations |
| **Cross-check, traffic on** | emergency p95 23.3 → 27.5 min, urgent 32.4 → 38.7, routine 171 → 230, on time 0.978 → 0.883, energy per delivery 209 → 232 Wh; CIs overlap for 3 of 7 KPIs (Finding 10) |
| **Nominal day, traffic on** | 232 departures held per day (659 min of delay); 6.5 h of airborne pad waiting; 7.8 priority landings per day; **no landing below the 15 % reserve** |
| **Demand peaks** (10:00–14:00) | on time: greedy 0.90 / 0.25 / 0.20 / 0.08 at ×1 / ×2 / ×3 / ×5; batching 1.00 / 0.79 / 0.36 / 0.09. Emergency p95 stays 20–35 min throughout; routine p95 reaches 21 h at ×5. Latency p95 is still 1.8 ms at ×5 |
| **Congestion** (8 settings) | held share 18 % (50 m) → 26 % (100 m) → 29 % (150 m), 33 % with a 90 s buffer; altitude-first cuts it to 15 % (100 m) and 19 % (150 m), and also halves the priority landings. Burst emergency p95 59–67 min in every setting: set by one base, not by separation |
| **Aircraft failure** at 11:00 | emergency p95 23.7 (intact) / 25.1 (one lost) / 25.7 min (two lost); on time 0.82 / 0.76 / 0.69. Failure handling 0.01 ms |
| **Determinism** | same scenario and seed twice: identical logs (5,515 events) |
| **Unknown destinations** | 8 arbitrary points, 64 new legs, all optimised in the background in 211 s on 24 processes; 8 turned out infeasible once terrain and airspace were seen. The straight-line estimate is **conservative** on average: time +5 % (p5 −9 %, p95 +22 %), energy +11 % (p5 −15 %, p95 +39 %) |
| **Stored vs fresh legs** | same seed: 0.00 % difference; another seed: mean 2.6 %, max 11.7 %, 62 % within 2 %. The optimiser's seed matters at the level of a few per cent |
| **Synthetic inputs** | 1,000 draws, 0 consistency-rule violations |

Read these as properties of the engine and of the synthetic inputs, not as
forecasts for Quito. **The robust conclusions are:**
- the service is fast (four orders of magnitude inside the latency target);
- it is exact against Product 4;
- deconfliction costs about 4–6 minutes on emergency and urgent p95, and about 1 h on
  routine p95;
- batching absorbs a ×2 peak that greedy cannot;
- single-pad pick-up sites are where the network first runs out of room.

The unknown-destination step uses an empty pair cache on purpose. In the
first full run it was served from the cache of an earlier run and reported
"0 s", which measured cache hits, not optimisation.

## Finding 10 — The service reproduces Product 4 exactly, until traffic is switched on

**With traffic off**, the service and the Product 4 simulator give
identical event logs in every realization checked. The live engine (order
intake through `create_order`, the clock, the listeners) adds nothing and
loses nothing.

**With traffic on**, the KPI confidence intervals overlap Product 4's for
only some of the KPIs. This is the expected direction, not a defect:
deconfliction delays departures and holds aircraft on pads, so response
times rise and utilisation shifts.

**What to do about it.** Quote Product 4 numbers as "no traffic
management" and Product 5 numbers as "with 4D deconfliction at the stated
minima". They are not interchangeable.

---

## Live demo

**Replay viewer (Product 4).**
```bash
python -m scripts.export_viewer_bundle      # viewer/data/, 1–2 min
python -m http.server 8000 -d viewer        # http://localhost:8000
```
Sliders: scenario, network (sized or p bases), demand, fleet,
realization, AGL ceiling, speed. Layers: zones, legs, the 122 m envelope,
trails, labels.

**Live service (Product 5).**
```bash
pip install -e '.[service]'
python -m scripts.run_service --speed 60 --start
# http://localhost:8765/viewer/live.html  —  API docs at http://localhost:8765/docs
```

In the live client:
- **Scenarios:** pick a preset (nominal, peak ×3, congestion, failure,
  wind).
- **Clock:** start, pause, step, set the speed.
- **Orders:**
  - click a facility to order to it;
  - shift-click anywhere to order to an arbitrary point (it is estimated
    at once and optimised in the background);
  - alt-click to set the origin.
- **Traffic:** toggle the 4D reservation tubes.
- **Zones and failures:** the page shows temporary no-fly zones and
  failed aircraft but has no button to create them. Use a preset (the
  failure preset fails two aircraft at 11:00) or the API:
  `POST /v1/sim/zones`, `POST /v1/aircraft/{id}/fail`.
- **Recording:** record the canvas with the record button (WebM).

**Neither page has been opened in a browser in this round.** Both pass
`node --check`. A headless screenshot was not permitted, so the first
real check is yours.

---

## Stored results, figures and showcase

Every result is stored as data, so post-processing never needs a rerun:

| What | Where | Rebuilt by |
|---|---|---|
| Product 4 results (per replication, response-time distributions, per requester) | `out/network/results.json` | `run_network_scenarios` |
| Product 5 results (per realization KPIs and traffic metrics for every step) | `out/emulation/results.json` | `run_emulation_validation` |
| Event logs, replication 0 | `out/network/logs/`, `out/emulation/logs/` | the same scripts |
| Tidy CSV tables, one value per row | `out/network/data/`, `out/emulation/data/` | `export_results_data` |
| Markdown tables | `out/network/tables.md`, `out/emulation/tables.md` | `export_results_data`, `run_emulation_validation --figures-only` |
| Figures (png + pdf) | `out/network/figures/` (N1–X2), `out/emulation/figures/` (E1–E6) | `make_network_figures`, `run_emulation_validation --figures-only` |
| Manifest with source hashes | `out/DATA.md` | `export_results_data` |
| Showcase pages | `showcase/index.html`, `product1.html`, `product2.html` | `build_showcase` |
| Recorded service sessions (events, trajectories, reservations, KPI snapshots) | `out/emulation/sessions/` | `record_sessions` |
| 3D pages and their data | `showcase/replay1.html`, `replay2.html`, `showcase/replay/` | `build_replay_assets` |

**The showcase pages** present each product on its own, with a shared landing page. They
work offline: open the HTML file, with no server and no CDN.
- **Charts:** hand-written SVG, with a hover tooltip, keyboard focus and a table view under
  every chart.
- **Product 4:** has a scenario and dispatcher filter that drives the response-time
  distributions, the KPI table and the slowest requesters.
- **Product 5:** shows the cross-check, peaks, congestion, failure, unknown-destination and
  cache results.
- **Figures:** both pages embed their paper-style figures, and link to the two CesiumJS
  viewers and the API.

**How they were checked.** The pages were executed under a minimal DOM in node: every
filter option was cycled, every hover handler was fired, and no NaN or undefined value
appeared. Their SVG was also rasterised for a layout check. They have not been opened in a
real browser.

**The 3D pages** show both products over the terrain, in the browser, with no tile server
and no Cesium ion token. CesiumJS 1.123 loads from cdn.jsdelivr.net; everything else comes
from `showcase/replay/`:
- the DEM (`dem.json`);
- a basemap rendered from NASADEM 30 m (hill shading, elevation tint) and OpenStreetMap
  roads, rivers and lakes (Overpass extract in `out/basemap/osm.json`, ODbL);
- the airspace zones as a transparent overlay;
- OSM place names.

The two pages:
- **`replay1.html`** is the viewer replay (`viewer/index.html`) on that scene: scenario,
  network, demand, fleet, attribute draw and AGL ceiling. The ceiling panel quotes the
  common-leg comparison of Finding 2 (`ceiling_sweep.csv`), not the per-table totals of the
  viewer bundle, which count different leg sets.
- **`replay2.html`** replays five sessions recorded from the service's engine (seed 0):
  - nominal day;
  - demand peak ×3;
  - shared airspace (21 background flights, a temporary zone, 150 m separation);
  - two aircraft failures;
  - four orders to unmapped points.

  `record_sessions` captures what a client would receive:
  - the event stream;
  - the trajectory of every leg flown (snapshotted, so a straight-line estimate keeps its
    own geometry after the optimised route replaces it);
  - every reservation, including the ones the traffic manager prunes;
  - KPI snapshots every 10 emulated minutes;
  - the answers to injected orders.

  The day runs as fast as possible, except while an optimisation job is pending. Then the
  clock runs at real time, so the replay shows the optimised route arriving when it would
  have in live operation (70–257 s after the order). The page shows:
  - aircraft, coloured by state with their battery charge;
  - 4D reservation tubes, background helicopters and drones, the temporary zone as a
    cylinder in time;
  - dashed straight-line estimates and solid optimised routes;
  - an operations log, the latest orders and the KPIs so far.

  Nothing is re-simulated.

**How the 3D pages were checked.** Both pages were run in node against a mock of the Cesium
API, with every session, scenario and network option and about 6,000 clock ticks each. No
script error and no NaN or undefined value appeared. They have not been run in a real
browser with WebGL.

## What is still open

**Product 4**
- **Ceiling semantics** (Finding 2): decide whether "feasible" includes
  the ceiling.
- **Facility data:**
  - Cotocollao is approximate;
  - most facility attributes are synthetic draws;
  - costs and demand rates are placeholders.

  Results should be read as curves against demand, not as point
  forecasts.
- **Payload routing:** routes are optimised at 2.5 kg only, so energies
  at lighter payloads are upper bounds.
- **Wind:** wind energy is an estimate (the calm route plus a time
  penalty at mean power), not a wind-aware optimisation.

**Product 5**
- **Battery:** pack fade and retirement are not simulated.
- **Obstacles and roads:** there is no building or obstacle check below
  the DEM's 30 m, and no OSM snapping of arbitrary points to a reachable
  landing site.
- **Re-routing:** re-route requests are counted, not acted on. A
  departure that finds no free slot within 600 s and no free altitude
  layer waits for the first free slot, up to 3 h. That is where the
  congestion table's maximum delays of more than an hour come from.
- **Pad capacity:** see Finding 8. Pads are booked on arrival, and
  single-pad pick-up sites force priority landings.
- **Omniverse:** the Kit extension in the spec was replaced by the
  CesiumJS live client. USD export remains optional and unbuilt.
- **API examples:** `--export-docs` produces a 201 example for an
  arbitrary point (it runs without a job pool), not the 202 a live
  server returns.

**Both**
- **Repository state:** nothing is committed.
- **Changes to the core package**, made because the leg table needed them:
  - **`corridor._simplify`.** Relaxing the tolerance to meet the
    breakpoint budget could lift the flown profile over a ceiling the
    terrain never forced. On a 15 km urban leg that was 20 m of
    exceedance, reported as a waiver the route did not need. A
    relaxation that creates excess is now rejected, and the finer
    profile kept.
  - **`optimizer._inside`.** SciPy's differential evolution rejected
    initial guesses clipped exactly onto a bound. This crashed 18 of the
    1,980 legs, which then fell back to an unoptimised corridor. The
    guess is now clipped a hair inside the bounds.
  - **The AGL-ceiling switch** (`config`, `airspace.effective_airspace`,
    `compliance`) now reaches the corridor builder, the optimiser bounds
    and the 122 m airspace zone, not just the penalties.
  - **Tests:** `tests/test_simplify.py` was removed (it tested a deleted
    module); `test_regulatory.py`, `test_energy.py` and
    `test_terrain_data.py` were adjusted.
- **Environment:** `.venv` gained fastapi, uvicorn, pydantic, websockets
  and httpx2 (which brought httpcore2 and truststore, and changed the
  installed idna).

## How to reproduce

```bash
pip install -e '.[all,service,dev]'
python -m scripts.build_leg_table --ceiling 150 --workers 24      # hours; cached
python -m scripts.build_leg_table --ceiling 122 --enforce --from-bases 5
python -m scripts.build_leg_table --ceiling 200 --from-bases 5    # and 300
python -m scripts.run_network_scenarios                           # out/network/results.json
python -m scripts.make_network_figures                            # out/network/figures
python -m scripts.export_viewer_bundle                            # viewer/data
python -m scripts.run_emulation_validation --workers 24           # out/emulation
python -m pytest -W error                                         # full suite
```
