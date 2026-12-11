"""
The AGL-ceiling switch (round 5, §2).

Relaxing RDAC 101.185 must be one explicit switch that reaches every
planning module, and it must never lose information: compliance is
still graded against the regulatory 122 m, so every relaxed result keeps
the height waiver it would need. Prohibited airspace and the clearance
floor are not touched by it.

    pytest tests/test_agl_switch.py -q
"""

from __future__ import annotations

import dataclasses

import pytest

from raptor.airspace import (
    AirspaceManager, AirspaceZone, CircularZone, ZoneType,
    effective_airspace,
)
from raptor.builder import FacilityNode
from raptor.compliance import ComplianceLevel, assess_compliance
from raptor.config import MissionConstraints, UAVConfig
from raptor.dem import DEMInterface, find_dem
from raptor.regulations import RDAC_101
from raptor.routed_path import RoutedPath
from raptor.terrain import TerrainAnalyzer


@pytest.fixture(scope="module")
def dem():
    return DEMInterface(find_dem())


def test_default_is_enforced_at_the_regulatory_ceiling():
    c = MissionConstraints()
    assert c.agl_enforced
    assert c.max_agl == pytest.approx(122.0)
    assert c.compliance_ceiling_m == pytest.approx(122.0)


def test_relaxed_raises_the_planning_ceiling_but_not_the_legal_one():
    c = MissionConstraints().relaxed()
    assert not c.agl_enforced
    assert c.max_agl == pytest.approx(150.0)
    assert c.regulatory_max_agl == pytest.approx(122.0)
    assert c.compliance_ceiling_m == pytest.approx(122.0)
    # The floor is a safety rule, not part of the switch.
    assert c.min_cruise_terrain_clearance == pytest.approx(60.0)
    assert c.min_terrain_clearance == pytest.approx(30.0)


def test_relaxed_ceiling_is_a_parameter():
    for h in (122.0, 150.0, 200.0, 300.0):
        assert MissionConstraints().relaxed(h).max_agl == pytest.approx(h)


def test_enforced_round_trips():
    c = MissionConstraints().relaxed(300.0).enforced()
    assert c.agl_enforced and c.max_agl == pytest.approx(122.0)


def test_replace_keeps_the_relaxed_ceiling():
    """dataclasses.replace re-runs __post_init__; the switch must hold."""
    c = dataclasses.replace(MissionConstraints().relaxed(200.0),
                            max_flight_time=900.0)
    assert not c.agl_enforced and c.max_agl == pytest.approx(200.0)


def test_effective_airspace_raises_only_agl_ceiling_zones():
    ceiling = AirspaceZone("AGL", ZoneType.ALTITUDE_LIMIT, None,
                           altitude_ceiling_m=122.0, is_agl=True)
    prohibited = AirspaceZone(
        "P", ZoneType.GOVERNMENT, CircularZone(-0.2, -78.5, 500.0),
        altitude_ceiling_m=6000.0)
    am = AirspaceManager([ceiling, prohibited])

    assert effective_airspace(am, MissionConstraints()) is am
    relaxed = effective_airspace(am, MissionConstraints().relaxed(150.0))
    z = {zz.zone_id: zz for zz in relaxed.zones}
    assert z["AGL"].altitude_ceiling_m == pytest.approx(150.0)
    assert z["P"] is prohibited, "prohibited airspace must not change"
    assert am.zones[0].altitude_ceiling_m == pytest.approx(122.0), \
        "the original manager must not be mutated"


def test_relaxed_plan_still_reports_the_waiver_against_122(dem):
    """A constant-altitude leg over relief exceeds 122 m AGL; relaxed,
    compliance must still say so, and say it was not enforced."""
    a, b = (-0.2641, -78.5504), (-0.3833, -78.3889)
    o = FacilityNode("O", a[0], a[1], dem.elevation(*a))
    d = FacilityNode("D", b[0], b[1], dem.elevation(*b))
    con = MissionConstraints().relaxed(150.0)
    fp = RoutedPath(o, d, dem, UAVConfig(), con, n_intermediate=1,
                    corridor_mode="amsl").flight_path
    tr = TerrainAnalyzer(dem, con).analyze(fp)
    comp = assess_compliance(fp, tr, None, regulation=RDAC_101,
                             constraints=con)
    assert comp.agl_enforced is False
    assert comp.height_waiver is not None
    assert comp.height_waiver.limit_agl_m == pytest.approx(122.0)
    assert comp.level in (ComplianceLevel.WAIVER_REQUIRED,
                          ComplianceLevel.NON_COMPLIANT)
