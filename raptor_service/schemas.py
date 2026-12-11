"""
The data-exchange contract of the RAPTOR service (Product 5 §4).

Every payload the API accepts or returns is one of these pydantic models.
FastAPI derives the OpenAPI document from them
(``docs/api/openapi.json``, exported by ``scripts/run_service.py
--export-openapi``), and ``docs/api/examples/`` holds one validated
example of each. Bump :data:`SCHEMA_VERSION` on any breaking change.

Times are **emulation time** in seconds since the start of the scenario
(``t = 0`` is 00:00 of day 1). Wall-clock times, where given, are Unix
seconds and only serve latency measurements.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"

OrderTypeL = Literal["medication", "lab_sample", "blood_product", "emergency_kit"]
UrgencyL = Literal["routine", "urgent", "emergency"]
SourceL = Literal["cache", "optimized", "estimated"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LatLon(_M):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


# ── orders ─────────────────────────────────────────────────────────────

class OrderRequest(_M):
    """A delivery request.

    The destination is a facility id **or** a lat/lon (an arbitrary drop
    point: served at once with a straight-line estimate while the route
    is optimised in the background). The origin is optional: without one,
    the item comes from the nearest supplier the network can fly to
    (blood bank, laboratory, pharmacy — the Product 4 flow rules) or, for
    a lat/lon destination, from the base that serves it.
    """
    schema_version: str = SCHEMA_VERSION
    order_type: OrderTypeL
    urgency: UrgencyL
    origin_facility_id: Optional[str] = None
    origin_latlon: Optional[LatLon] = None
    destination_facility_id: Optional[str] = None
    destination_latlon: Optional[LatLon] = None
    payload_kg: float = Field(gt=0, le=10)
    requested_at: Optional[float] = Field(
        None, description="Emulation time [s]; default: now.")
    deadline: Optional[float] = Field(
        None, description="Absolute emulation time [s]; default: the "
                          "urgency's response target.")
    item_id: Optional[str] = Field(None, description="Catalogue item "
                                   "(data/emulation_priors.json), optional.")
    client_ref: Optional[str] = None

    @model_validator(mode="after")
    def _one_each(self):
        if (self.destination_facility_id is None) == (self.destination_latlon is None):
            raise ValueError("give exactly one of destination_facility_id "
                             "and destination_latlon")
        if self.origin_facility_id is not None and self.origin_latlon is not None:
            raise ValueError("give at most one of origin_facility_id and "
                             "origin_latlon")
        return self


class Waypoint(_M):
    lat: float
    lon: float
    alt_amsl: float
    agl: Optional[float]
    t_offset_s: float
    segment_type: str


class LegPlan(_M):
    leg_ref: str
    from_id: str
    to_id: str
    payload_kg: float
    waypoints: List[Waypoint]
    energy_wh: float
    time_s: float
    source: SourceL


class Compliance(_M):
    level: str
    safe: bool
    blocked: bool
    waiver_m: float = Field(description="Height above the 122 m AGL "
                            "regulatory ceiling the route needs (0 = none).")
    max_agl_m: float


class Assignment(_M):
    """What the engine decided for one order.  [contract]

    ``status = "assigned"``: an aircraft is committed and the ETAs are
    the plan. ``status = "queued"``: no aircraft can take it now; the
    legs are the planned mission from ``base_id`` and the ETAs are
    ``null`` until an ``order_assigned`` event fixes them. ``failed``:
    no feasible service (``reason`` says why).
    """
    schema_version: str = SCHEMA_VERSION
    order_id: str
    status: Literal["assigned", "queued", "failed", "cancelled",
                    "picked_up", "delivered"]
    base_id: Optional[str] = None
    aircraft_id: Optional[str] = None
    legs: List[LegPlan] = []
    eta_departure: Optional[float] = None
    eta_delivery: Optional[float] = None
    deadline: Optional[float] = None
    flight_time_s: Optional[float] = None
    energy_wh: Optional[float] = None
    soc_after: Optional[float] = None
    compliance: Optional[Compliance] = None
    agl_enforced: bool
    source: SourceL
    job_id: Optional[str] = None
    reason: str = ""
    latency_ms: Optional[float] = Field(None, description="Wall time the "
                                        "engine took to answer.")


class OrderStatus(_M):
    schema_version: str = SCHEMA_VERSION
    order_id: str
    status: str
    order_type: str
    urgency: str
    requester_id: str
    pickup_id: str
    dropoff_id: str
    created_at: float
    deadline: float
    assignment: Optional[Assignment] = None
    delivered_at: Optional[float] = None
    history: List[dict] = []


# ── fleet, trajectories ────────────────────────────────────────────────

class AircraftState(_M):
    id: str
    base_id: str
    state: str
    lat: float
    lon: float
    alt_amsl: float
    soc: float
    payload_kg: float
    order_ids: List[str]
    leg_ref: Optional[str] = None
    failed: bool = False


class Fleet(_M):
    schema_version: str = SCHEMA_VERSION
    t: float
    aircraft: List[AircraftState]


class Trajectory(_M):
    """GeoJSON Feature: a LineString Z with one time offset per vertex."""
    type: Literal["Feature"] = "Feature"
    geometry: dict
    properties: dict


# ── scenario and clock ─────────────────────────────────────────────────

class SurgeSpec(_M):
    t_start_s: float
    t_end_s: float
    multiplier: float = Field(gt=0)
    order_types: Optional[List[OrderTypeL]] = None
    centre: Optional[LatLon] = None
    radius_km: float = 0.0
    urgency_split: Optional[Dict[UrgencyL, float]] = None
    ramp_s: float = 0.0
    label: str = ""


class FailureSpec(_M):
    t_s: float
    aircraft_id: Optional[str] = Field(None, description="Default: a random "
                                       "aircraft (seeded).")


class TempZoneSpec(_M):
    centre: LatLon
    radius_km: float = Field(gt=0)
    t_start_s: float
    t_end_s: float
    label: str = ""


class SeparationSpec(_M):
    horizontal_m: float = Field(100.0, gt=0)
    vertical_m: float = Field(20.0, gt=0)
    time_buffer_s: float = Field(60.0, ge=0)
    strategy: Literal["delay_first", "altitude_first"] = "delay_first"


class ScenarioRequest(_M):
    """Load a scenario; replaces the running one.  [contract]"""
    schema_version: str = SCHEMA_VERSION
    name: str = "nominal"
    seed: int = 0
    realization: int = Field(0, ge=0, description="Synthetic facility "
                             "realization (Product 4) and emulation-input "
                             "draw.")
    duration_s: float = Field(86400.0, gt=0)
    dispatcher: Literal["greedy", "batching"] = "greedy"
    wind_case: Literal["calm", "annual_mean", "windiest_month"] = "calm"
    generate_orders: bool = True
    demand_multiplier: float = Field(1.0, ge=0)
    surges: List[SurgeSpec] = []
    order_types: Optional[List[OrderTypeL]] = None
    use_catalogue: bool = Field(False, description="Tag generated orders "
                                "with catalogue items and their transport "
                                "limits (cold-chain hard deadlines).")
    failures: List[FailureSpec] = []
    mtbf_h: Optional[float] = None
    no_fly: List[Tuple[float, float]] = []
    weather: bool = Field(False, description="Draw rain no-fly windows "
                          "from the priors (Markov chain).")
    traffic: bool = Field(True, description="4D reservations and "
                          "deconfliction on every departure.")
    separation: SeparationSpec = SeparationSpec()
    background_traffic: bool = False
    temp_zones: List[TempZoneSpec] = []
    leg_noise_sigma: float = Field(0.0, ge=0)
    ops_from_priors: bool = Field(False, description="Ground times from "
                                  "the emulation priors (synthetic draw) "
                                  "instead of the Product 4 defaults.")
    fleet_delta: int = Field(0, description="Aircraft added (+) or removed "
                             "(-) at every open base.")


class ScenarioInfo(_M):
    schema_version: str = SCHEMA_VERSION
    name: str
    seed: int
    realization: int
    n_generated_orders: int
    open_bases: List[str]
    fleet: Dict[str, int]
    synthetic_inputs: List[str]
    background_flights: int
    temp_zones: int
    no_fly_windows: List[Tuple[float, float]]


class ClockCommand(_M):
    action: Literal["start", "pause", "step", "set_speed", "run_until", "finish"]
    speed: Optional[float] = Field(None, gt=0, description="Real time x k; "
                                   "ignored in afap mode.")
    step_s: Optional[float] = Field(None, gt=0)
    until_s: Optional[float] = None
    mode: Optional[Literal["realtime", "afap"]] = None


class ClockState(_M):
    t: float
    running: bool
    mode: str
    speed: float
    horizon_s: float
    finished: bool


# ── misc ───────────────────────────────────────────────────────────────

class JobStatus(_M):
    job_id: str
    status: Literal["queued", "running", "done", "failed"]
    pairs: List[Tuple[str, str]]
    submitted_wall: float
    finished_wall: Optional[float] = None
    wall_time_s: Optional[float] = None
    order_ids: List[str] = []
    error: str = ""


class Health(_M):
    status: str
    raptor_version: str
    schema_version: str = SCHEMA_VERSION
    event_schema_version: str
    leg_table_hash: str
    leg_table: str
    n_legs: int
    agl_enforced: bool
    ceiling_m: float
    scenario: Optional[str] = None


class KPIs(_M):
    schema_version: str = SCHEMA_VERSION
    t: float
    kpis: dict
    traffic: dict
    latency_ms: dict


class EventMessage(_M):
    """One message on ``WS /v1/events``: a Product 4 event (schema
    ``event_schema_version``) plus the wall time it was emitted."""
    event_schema_version: str
    wall: float
    event: dict
