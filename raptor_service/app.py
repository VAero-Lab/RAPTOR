"""
The HTTP + WebSocket API (Product 5 §4) over :class:`Engine`.

Every endpoint is ``async`` and so runs on the event loop's thread, as
does the clock driver: the engine is only ever touched from one thread,
with no locks. Engine calls take milliseconds (an afap ``run_until`` of a
whole day about a second).

    uvicorn raptor_service.app:app --port 8765     # or scripts/run_service.py

The OpenAPI document is generated from :mod:`raptor_service.schemas`
(``GET /openapi.json``; exported to ``docs/api/openapi.json``).
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from raptor.network.events import EVENT_SCHEMA_VERSION

from . import __version__
from .engine import Engine, OrderError, build_engine
from .schemas import (SCHEMA_VERSION, Assignment, ClockCommand, ClockState, Fleet,
                      Health, JobStatus, KPIs, OrderRequest, OrderStatus,
                      ScenarioInfo, ScenarioRequest, TempZoneSpec, Trajectory)
from .traffic import TempZone

TICK_S = 0.1
WS_QUEUE = 20000


def create_app(engine: Engine = None, scenario: ScenarioRequest = None,
               drive: bool = True, **build_kw) -> FastAPI:
    """``engine``: an existing engine (tests); otherwise one is built on
    the Product 4 artefacts with ``build_kw``. ``scenario``: loaded at
    start-up (default: the nominal day, clock paused). ``drive``: run the
    real-time clock driver task."""
    state = {"engine": engine, "clients": set(), "dropped": 0}

    @contextlib.asynccontextmanager
    async def lifespan(app):
        if state["engine"] is None:
            from .jobs import JobManager
            state["engine"] = build_engine(jobs=JobManager(), **build_kw)
        eng: Engine = state["engine"]
        eng.subscribers.append(_broadcast)
        if eng.sim is None:
            eng.load_scenario(scenario or ScenarioRequest())
        task = asyncio.create_task(_driver()) if drive else None
        yield
        if task:
            task.cancel()
        if eng.jobs is not None:
            eng.jobs.shutdown()

    app = FastAPI(title="RAPTOR service", version=__version__, lifespan=lifespan,
                  description="RAPTOR as a live operations engine: orders in, "
                              "assignments and 4D trajectories out, events "
                              f"streamed. Schema {SCHEMA_VERSION}; events "
                              f"{EVENT_SCHEMA_VERSION}. Times are emulation "
                              "seconds since 00:00 of day 1.")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                       allow_headers=["*"])

    def E() -> Engine:
        return state["engine"]

    # ── event fan-out ──────────────────────────────────────────────────
    def _broadcast(ev: dict) -> None:
        msg = {"event_schema_version": EVENT_SCHEMA_VERSION, "wall": time.time(),
               "event": ev}
        for q in list(state["clients"]):
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
                state["dropped"] += 1
            q.put_nowait(msg)

    async def _driver():
        while True:
            await asyncio.sleep(TICK_S)
            eng = E()
            try:
                if eng.jobs is not None:
                    eng.jobs.poll(eng)
                c = eng.clock
                if c.mode == "realtime" and c.running and not eng.finished:
                    tgt = min(c.target(), eng.sim.horizon)
                    eng.advance_to(tgt)
                    if tgt >= eng.sim.horizon:
                        eng.finish()
                        c.pause()
            except Exception as e:          # keep serving; report on the stream
                _broadcast({"t": eng.sim.t if eng.sim else 0, "type": "service_error",
                            "data": {"error": f"{type(e).__name__}: {e}"}})

    # ── endpoints ──────────────────────────────────────────────────────
    @app.get("/v1/health", response_model=Health)
    async def health():
        return E().health()

    @app.get("/v1/network")
    async def network():
        eng = E()
        d = eng.design.to_dict()
        d["fleet_now"] = dict(eng.sim.net.fleet)
        d["schema_version"] = SCHEMA_VERSION
        d["geojson"] = eng.design.to_geojson(eng.facilities)
        return d

    @app.get("/v1/facilities")
    async def facilities():
        eng = E()
        return {"schema_version": SCHEMA_VERSION,
                "facilities": [f.to_dict() for f in eng.facilities],
                "virtual_nodes": [{"id": v.id, "lat": v.lat, "lon": v.lon,
                                   "ground_elev": v.ground_elev}
                                  for v in getattr(eng, "_virtual", {}).values()]}

    @app.post("/v1/orders", response_model=Assignment, status_code=201,
              responses={202: {"model": Assignment,
                               "description": "Answered with an estimate; a "
                               "route is being optimised (job_id)."},
                         422: {"description": "Not a feasible order."}})
    async def create_order(req: OrderRequest, response: Response):
        try:
            a = E().create_order(req)
        except OrderError as e:
            raise HTTPException(422, str(e))
        if a.job_id:
            response.status_code = 202
        return a

    @app.get("/v1/orders/{order_id}", response_model=OrderStatus)
    async def get_order(order_id: str):
        try:
            return E().order_status(order_id)
        except KeyError:
            raise HTTPException(404, f"no order {order_id}")

    @app.delete("/v1/orders/{order_id}")
    async def cancel_order(order_id: str):
        eng = E()
        if order_id not in eng.sim.orders and order_id not in eng.sim.status:
            raise HTTPException(404, f"no order {order_id}")
        if not eng.cancel_order(order_id):
            raise HTTPException(409, f"{order_id} is {eng.sim.status.get(order_id)}: "
                                     "only orders not yet on an aircraft can be cancelled")
        return {"order_id": order_id, "status": "cancelled"}

    @app.get("/v1/fleet", response_model=Fleet)
    async def fleet():
        return E().fleet()

    @app.post("/v1/aircraft/{aircraft_id}/fail")
    async def fail(aircraft_id: str):
        try:
            E().fail_aircraft(aircraft_id)
        except KeyError:
            raise HTTPException(404, f"no aircraft {aircraft_id}")
        return {"aircraft_id": aircraft_id, "status": "failure requested"}

    @app.get("/v1/trajectories/{leg_ref:path}", response_model=Trajectory)
    async def trajectory(leg_ref: str):
        try:
            return E().trajectory(leg_ref)
        except KeyError:
            raise HTTPException(404, f"no trajectory {leg_ref}")

    @app.post("/v1/sim/scenario", response_model=ScenarioInfo)
    async def scenario_(req: ScenarioRequest):
        return E().load_scenario(req)

    def clock_state() -> ClockState:
        eng = E()
        c = eng.clock
        return ClockState(t=eng.sim.t, running=c.running, mode=c.mode, speed=c.speed,
                          horizon_s=eng.sim.horizon, finished=eng.finished)

    @app.get("/v1/sim/clock", response_model=ClockState)
    async def get_clock():
        return clock_state()

    @app.post("/v1/sim/clock", response_model=ClockState)
    async def clock(cmd: ClockCommand):
        eng = E()
        c = eng.clock
        if cmd.mode:
            c.set_mode(cmd.mode)
        if cmd.speed:
            c.set_speed(cmd.speed)
        if cmd.action == "start":
            c.start()
        elif cmd.action == "pause":
            c.pause()
        elif cmd.action == "step":
            eng.step(cmd.step_s or 60.0)
        elif cmd.action == "run_until":
            if cmd.until_s is None:
                raise HTTPException(422, "run_until needs until_s")
            eng.run_until(cmd.until_s)
        elif cmd.action == "finish":
            if not eng.finished:
                eng.finish()
            c.pause()
        return clock_state()

    @app.post("/v1/sim/zones")
    async def add_zone(z: TempZoneSpec):
        try:
            E().add_temp_zone(TempZone(z.centre.lat, z.centre.lon, z.radius_km * 1000,
                                       z.t_start_s, z.t_end_s, z.label))
        except OrderError as e:
            raise HTTPException(409, str(e))
        return {"status": "added", "zones": len(E().traffic.zones)}

    @app.get("/v1/kpis", response_model=KPIs)
    async def kpis():
        eng = E()
        return KPIs(t=eng.sim.t, kpis=_finite(eng.kpis()), traffic=_finite(eng.traffic_metrics()),
                    latency_ms=_finite(eng.latency_summary()))

    @app.get("/v1/traffic")
    async def traffic():
        eng = E()
        if eng.traffic is None:
            return {"enabled": False, "reservations": [], "zones": []}
        return {"enabled": True, "t": eng.sim.t,
                "reservations": eng.traffic.active(eng.sim.t),
                "zones": [z.__dict__ for z in eng.traffic.zones]}

    @app.get("/v1/jobs/{job_id}", response_model=JobStatus)
    async def job(job_id: str):
        eng = E()
        if eng.jobs is None or job_id not in eng.jobs.jobs:
            raise HTTPException(404, f"no job {job_id}")
        return eng.jobs.status(job_id)

    @app.websocket("/v1/events")
    async def events(ws: WebSocket, replay: bool = False):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(WS_QUEUE)
        eng = E()
        if replay:
            for e in eng.sim.log.events[-WS_QUEUE // 2:]:
                q.put_nowait({"event_schema_version": EVENT_SCHEMA_VERSION,
                              "wall": time.time(), "event": e.to_dict()})
        state["clients"].add(q)
        try:
            await ws.send_json({"event_schema_version": EVENT_SCHEMA_VERSION,
                                "wall": time.time(),
                                "event": {"t": eng.sim.t, "type": "hello",
                                          "data": {"scenario": eng.scenario.name
                                                   if eng.scenario else None}}})
            while True:
                msg = await q.get()
                await ws.send_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            state["clients"].discard(q)

    viewer = Path(__file__).resolve().parents[1] / "viewer"
    if viewer.is_dir():
        from fastapi.staticfiles import StaticFiles
        app.mount("/viewer", StaticFiles(directory=str(viewer), html=True), name="viewer")

    app.state.raptor = state
    return app


def _finite(x):
    if isinstance(x, dict):
        return {str(k): _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return _finite(x.item())
    except Exception:                       # pragma: no cover
        pass
    return x


def __getattr__(name):
    # ``uvicorn raptor_service.app:app`` builds the default app on demand.
    if name == "app":
        return create_app()
    raise AttributeError(name)
