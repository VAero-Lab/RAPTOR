"""
raptor.network — operations network, scheduling and simulation (Product 4).

Headless and numpy/scipy only. The pieces, in the order a study uses them:

facilities         typed health-facility attributes with provenance;
                   synthetic realizations for the unknown ones
leg_table          every facility pair planned once by the RAPTOR
                   optimiser, cached; payload and wind re-evaluated
demand             census-driven, seedable order generator (NHPP)
location           MILP location-allocation (HiGHS via scipy) and
                   simulation-based fleet sizing
dispatch           dispatcher interface + greedy and batching policies
simulation         discrete-event simulator writing an event log
kpis               KPIs from an event log, with confidence intervals
medical_scenarios  the four study scenarios (A-D)
geo                WGS-84 / ENU frame shared with the viewers
"""

from .demand import (DemandAssumptions, DemandModel, DemandZone, Order,
                     OrderType, Surge, load_zones)
from .dispatch import (Action, BatchingDispatcher, Dispatcher,
                       GreedyDispatcher, OpsParams, Route, plan_route)
from .events import EVENT_SCHEMA_VERSION, Event, EventLog, EventType
from .facilities import (HealthFacility, Provenance, Typology,
                         load_facilities, load_realization, n_realizations)
from .geo import DMQ_FRAME, ENUFrame
from .kpis import (aircraft_state_times, by_requester, compute_kpis, flat,
                   order_records, summarise)
from .leg_table import (LegEntry, LegGeometry, LegKey, LegTable,
                        LegTableConfig, build_leg_table, estimated_leg_table)
from .location import (CostParams, DesignParams, FleetTargets, LocationModel,
                       NetworkDesign, p_sweep, pareto_front,
                       size_fleet_by_simulation)
from .medical_scenarios import MedicalScenario, Weather, scenarios
from .simulation import NetworkConfig, SimConfig, Simulation, run_day

__all__ = [
    "DemandAssumptions", "DemandModel", "DemandZone", "Order", "OrderType",
    "Surge", "load_zones",
    "Action", "BatchingDispatcher", "Dispatcher", "GreedyDispatcher",
    "OpsParams", "Route", "plan_route",
    "EVENT_SCHEMA_VERSION", "Event", "EventLog", "EventType",
    "HealthFacility", "Provenance", "Typology", "load_facilities",
    "load_realization", "n_realizations",
    "DMQ_FRAME", "ENUFrame",
    "aircraft_state_times", "by_requester", "compute_kpis", "flat",
    "order_records", "summarise",
    "LegEntry", "LegGeometry", "LegKey", "LegTable", "LegTableConfig",
    "build_leg_table", "estimated_leg_table",
    "CostParams", "DesignParams", "FleetTargets", "LocationModel",
    "NetworkDesign", "p_sweep", "pareto_front", "size_fleet_by_simulation",
    "MedicalScenario", "Weather", "scenarios",
    "NetworkConfig", "SimConfig", "Simulation", "run_day",
]
