"""
State persistence (Product 5 §3): the engine keeps everything in memory
(the simulator, its event log, the assignments); this module writes an
optional SQLite snapshot of it — orders, their final status, and the
event log — for inspection after a run. stdlib ``sqlite3`` only.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path


def snapshot(engine, path) -> Path:
    """Write the engine's orders and events to a fresh SQLite file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        p.unlink()
    con = sqlite3.connect(str(p))
    try:
        con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        con.execute("CREATE TABLE orders (id TEXT PRIMARY KEY, t_created REAL, "
                    "order_type TEXT, urgency TEXT, requester_id TEXT, "
                    "pickup_id TEXT, dropoff_id TEXT, payload_kg REAL, "
                    "deadline_s REAL, status TEXT, tags TEXT)")
        con.execute("CREATE TABLE events (seq INTEGER PRIMARY KEY, t REAL, "
                    "type TEXT, order_id TEXT, aircraft_id TEXT, json TEXT)")
        sim = engine.sim
        con.executemany("INSERT INTO meta VALUES (?, ?)",
                        [(k, json.dumps(v, default=str)) for k, v in sim.log.meta.items()])
        con.executemany(
            "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(o.id, o.t_created, o.order_type, o.urgency, o.requester_id,
              o.pickup_id, o.dropoff_id, o.payload_kg, o.deadline_s,
              sim.status.get(o.id, "scheduled"), json.dumps(o.tags))
             for o in sim.orders.values()])
        con.executemany(
            "INSERT INTO events VALUES (?,?,?,?,?,?)",
            [(i, e.t, e.type, e.order_id, e.aircraft_id, json.dumps(e.to_dict()))
             for i, e in enumerate(sim.log.events)])
        con.commit()
    finally:
        con.close()
    return p
