"""
Run the RAPTOR service (Product 5), or export its API documents.

    python -m scripts.run_service                        # http://127.0.0.1:8765
    python -m scripts.run_service --port 9000 --speed 60 --start
    python -m scripts.run_service --estimated            # no leg table needed
    python -m scripts.run_service --export-docs          # docs/api/openapi.json + examples

The service loads the Product 4 artefacts (``out/network/leg_table_va23_150.json``,
``out/network/design.json``) and starts the nominal scenario with the
clock paused. The live viewer is served at ``/viewer/live.html``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

API = REPO / "docs" / "api"


def export_docs() -> None:
    """OpenAPI document + one real example of every core payload, each
    validated against its schema."""
    from fastapi.testclient import TestClient

    from raptor_service.app import create_app
    from raptor_service.engine import build_engine
    from raptor_service.schemas import (Assignment, ClockCommand, EventMessage,
                                        OrderRequest, OrderStatus, ScenarioInfo,
                                        ScenarioRequest)
    ex = API / "examples"
    ex.mkdir(parents=True, exist_ok=True)
    eng = build_engine()
    app = create_app(eng, drive=False)

    def put(name, obj):
        (ex / f"{name}.json").write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")

    with TestClient(app) as c:
        (API / "openapi.json").write_text(json.dumps(app.openapi(), indent=1) + "\n",
                                          encoding="utf-8")
        scen = {"name": "nominal", "seed": 0, "dispatcher": "greedy",
                "separation": {"horizontal_m": 100, "vertical_m": 20,
                               "time_buffer_s": 60}}
        ScenarioRequest.model_validate(scen)
        put("scenario_request", scen)
        info = c.post("/v1/sim/scenario", json=scen).json()
        ScenarioInfo.model_validate(info)
        put("scenario_response", info)
        clk = {"action": "run_until", "until_s": 36000}
        ClockCommand.model_validate(clk)
        put("clock_request", clk)
        put("clock_response", c.post("/v1/sim/clock", json=clk).json())
        req = {"order_type": "emergency_kit", "urgency": "emergency",
               "destination_facility_id": "cs-nanegalito", "payload_kg": 1.5}
        OrderRequest.model_validate(req)
        put("order_request_facility", req)
        r = c.post("/v1/orders", json=req).json()
        Assignment.model_validate(r)
        put("order_response_facility", r)
        req2 = {"order_type": "medication", "urgency": "urgent",
                "destination_latlon": {"lat": -0.2502, "lon": -78.5203},
                "payload_kg": 1.0, "client_ref": "demo-latlon"}
        OrderRequest.model_validate(req2)
        put("order_request_latlon", req2)
        r2 = c.post("/v1/orders", json=req2).json()
        Assignment.model_validate(r2)
        put("order_response_latlon", r2)
        c.post("/v1/sim/clock", json={"action": "step", "step_s": 1800})
        st = c.get(f"/v1/orders/{r['order_id']}").json()
        OrderStatus.model_validate(st)
        put("order_status", st)
        leg = st["assignment"]["legs"][0]["leg_ref"]
        put("trajectory", c.get(f"/v1/trajectories/{leg}").json())
        fl = c.get("/v1/fleet").json()
        fl["aircraft"] = fl["aircraft"][:3]
        put("fleet", fl)
        put("kpis", c.get("/v1/kpis").json())
        ev = [e.to_dict() for e in eng.sim.log.events if e.order_id == r["order_id"]][:4]
        msgs = [{"event_schema_version": "1.1", "wall": 1765300000.0 + i, "event": e}
                for i, e in enumerate(ev)]
        for m in msgs:
            EventMessage.model_validate(m)
        put("event_messages", msgs)
        put("health", c.get("/v1/health").json())
    print(f"wrote {API.relative_to(REPO)}/openapi.json and "
          f"{len(list(ex.glob('*.json')))} examples")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--estimated", action="store_true",
                    help="straight-line leg table (no Product 4 table needed)")
    ap.add_argument("--legs", help="leg table JSON (default: the 150 m table)")
    ap.add_argument("--realization", type=int, default=0)
    ap.add_argument("--scenario", help="ScenarioRequest JSON file to load at start")
    ap.add_argument("--speed", type=float, default=60.0,
                    help="real-time factor k (default 60: one emulated hour per minute)")
    ap.add_argument("--start", action="store_true", help="start the clock at once")
    ap.add_argument("--job-workers", type=int, default=2)
    ap.add_argument("--export-docs", action="store_true")
    a = ap.parse_args(argv)
    if a.export_docs:
        export_docs()
        return
    import uvicorn

    from raptor_service.app import create_app
    from raptor_service.engine import build_engine
    from raptor_service.jobs import JobManager
    from raptor_service.schemas import ScenarioRequest
    eng = build_engine(legs_path=a.legs, realization=a.realization,
                       estimated=a.estimated, jobs=JobManager(workers=a.job_workers))
    scen = (ScenarioRequest.model_validate_json(Path(a.scenario).read_text())
            if a.scenario else ScenarioRequest())
    eng.load_scenario(scen)
    eng.clock.set_mode("realtime")
    eng.clock.set_speed(a.speed)
    if a.start:
        eng.clock.start()
    app = create_app(eng)
    print(f"RAPTOR service: http://{a.host}:{a.port}/docs  "
          f"viewer: http://{a.host}:{a.port}/viewer/live.html  "
          f"(clock x{a.speed:g}, {'running' if a.start else 'paused'})")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
