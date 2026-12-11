"""
Event log schema for network operations.
[contract — Product 5's live WebSocket stream sends exactly these events]

Every state change of the simulated (or, later, live) operation is one
:class:`Event`. The viewer replays a log of them; KPIs are computed from
them. A log is JSON Lines: one header line (``{"schema_version": ...,
"meta": ...}``) then one event per line, in time order.

Schema 1.0 — fields of every event:

``t``             emulation time [s since the start of the run]
``type``          an :class:`EventType` value
``order_id``      the order concerned, or null
``aircraft_id``   the aircraft concerned, or null
``base_id``       the base concerned, or null
``facility_id``   the facility where it happens, or null
``payload_kg``    payload on board after the event, or null
``soc``           aircraft state of charge after the event [0-1], or null
``leg_ref``       the leg-table geometry being flown, or null
``data``          type-specific extras (dict)

Adding an event type or an optional ``data`` key is a minor version;
removing or renaming a field is a major one.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional

EVENT_SCHEMA_VERSION = "1.1"   # 1.1: traffic_hold, order_cancelled used


class EventType(str, Enum):
    # orders
    ORDER_CREATED = "order_created"
    ORDER_ASSIGNED = "order_assigned"
    ORDER_QUEUED = "order_queued"          # no aircraft yet; waiting
    ORDER_PICKED_UP = "order_picked_up"
    DELIVERED = "delivered"
    ORDER_FAILED = "order_failed"          # no feasible service
    ORDER_CANCELLED = "order_cancelled"
    ASSIGNMENT_UPDATED = "assignment_updated"
    # aircraft
    PREFLIGHT_START = "preflight_start"
    TAKEOFF = "takeoff"
    LEG_PROGRESS = "leg_progress"
    LANDING = "landing"
    SERVICE_START = "service_start"        # loading / unloading at a pad
    SERVICE_END = "service_end"
    PAD_WAIT = "pad_wait"                  # waiting for a free pad
    TRAFFIC_HOLD = "traffic_hold"          # departure delayed by deconfliction (1.1)
    BATTERY_SWAP_START = "battery_swap_start"
    BATTERY_SWAP_END = "battery_swap_end"
    CHARGE_START = "charge_start"
    CHARGE_END = "charge_end"
    AIRCRAFT_IDLE = "aircraft_idle"
    AIRCRAFT_FAILURE = "aircraft_failure"
    AIRCRAFT_REPAIRED = "aircraft_repaired"
    # operation
    GROUNDED = "grounded"                  # weather no-fly window starts
    UNGROUNDED = "ungrounded"
    RUN_START = "run_start"
    RUN_END = "run_end"


@dataclass
class Event:
    t: float
    type: str
    order_id: Optional[str] = None
    aircraft_id: Optional[str] = None
    base_id: Optional[str] = None
    facility_id: Optional[str] = None
    payload_kg: Optional[float] = None
    soc: Optional[float] = None
    leg_ref: Optional[str] = None
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["t"] = round(float(self.t), 3)
        if self.soc is not None:
            d["soc"] = round(float(self.soc), 4)
        return {k: v for k, v in d.items() if v not in (None, {})}

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


class EventLog:
    """An append-only, time-ordered list of events with JSONL I/O."""

    def __init__(self, meta: dict = None):
        self.meta = dict(meta or {})
        self.events: List[Event] = []
        #: Callables run on every emitted event, in emission order (the
        #: live service streams the log through these). Not serialised.
        self.listeners: List[Callable[[Event], None]] = []

    def emit(self, t: float, type: EventType, **kw) -> Event:
        """Record an event, keeping the log in time order. An event
        stamped in the future (a charge that starts when a charger frees
        up) is inserted after every event at or before its time, so equal
        times keep their emission order."""
        e = Event(float(t), EventType(type).value, **kw)
        if not self.events or e.t >= self.events[-1].t:
            self.events.append(e)
        else:
            k = bisect.bisect_right([x.t for x in self.events], e.t)
            self.events.insert(k, e)
        for f in list(self.listeners):
            f(e)
        return e

    def __iter__(self) -> Iterator[Event]:
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)

    def of_type(self, *types) -> List[Event]:
        s = {EventType(t).value for t in types}
        return [e for e in self.events if e.type in s]

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            f.write(json.dumps({"schema_version": EVENT_SCHEMA_VERSION,
                                "meta": self.meta}) + "\n")
            for e in self.events:
                f.write(json.dumps(e.to_dict(), separators=(",", ":")) + "\n")

    def lines(self) -> List[str]:
        """Canonical serialisation, for determinism checks."""
        return [json.dumps(e.to_dict(), sort_keys=True, separators=(",", ":"))
                for e in self.events]

    @classmethod
    def load(cls, path) -> "EventLog":
        with Path(path).open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            if head.get("schema_version", "").split(".")[0] != \
                    EVENT_SCHEMA_VERSION.split(".")[0]:
                raise ValueError(f"event schema {head.get('schema_version')}")
            log = cls(head.get("meta"))
            log.events = [Event.from_dict(json.loads(l)) for l in f if l.strip()]
        return log
