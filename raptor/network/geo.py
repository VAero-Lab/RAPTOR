"""
Local east-north-up frame for the Quito Metropolitan District.
[contract — every viewer places things with these functions]

Planning works in geodetic coordinates (lat, lon, alt AMSL); viewers work
in metres. Both must place a point identically, or a trajectory drawn
over terrain floats or burrows by however much the two disagree. This
module is the single definition: exact WGS-84 geodetic -> ECEF -> ENU
about a fixed reference point, pure numpy, round-trip error far below a
centimetre over the district.

Heights are the DEM's (NASADEM, EGM96 geoid) and are treated as
ellipsoidal heights inside the transform. That shifts the whole scene by
the geoid undulation at Quito (a few tens of metres, nearly constant over
50 km) but cannot move a trajectory relative to the terrain, because
both use the same heights. Viewers that drape imagery on an ellipsoid
(CesiumJS) apply the same convention, so everything stays consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

#: WGS-84
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)

#: Reference point of the DMQ frame: the centre of the bundled DEM's
#: extent (lat -0.42..0.08, lon -78.72..-78.28) at Plaza Grande height
#: (~2 850 m). Fixed — changing it moves every exported scene.
DMQ_REF_LAT = -0.17
DMQ_REF_LON = -78.50
DMQ_REF_ALT = 2850.0


def geodetic_to_ecef(lat, lon, alt):
    lat, lon, alt = (np.asarray(x, dtype=float) for x in (lat, lon, alt))
    la, lo = np.radians(lat), np.radians(lon)
    n = _A / np.sqrt(1.0 - _E2 * np.sin(la) ** 2)
    x = (n + alt) * np.cos(la) * np.cos(lo)
    y = (n + alt) * np.cos(la) * np.sin(lo)
    z = (n * (1.0 - _E2) + alt) * np.sin(la)
    return x, y, z


def ecef_to_geodetic(x, y, z):
    """Bowring's method with three refinements: sub-millimetre at any
    height this package uses."""
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - _E2))
    for _ in range(5):
        n = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
        alt = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - _E2 * n / (n + alt)))
    n = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
    alt = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), alt


@dataclass(frozen=True)
class ENUFrame:
    """A local tangent frame (x east, y north, z up, metres)."""
    lat0: float = DMQ_REF_LAT
    lon0: float = DMQ_REF_LON
    alt0: float = DMQ_REF_ALT

    def _rot(self) -> np.ndarray:
        la, lo = np.radians(self.lat0), np.radians(self.lon0)
        sl, cl, so, co = np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)
        return np.array([[-so, co, 0.0],
                         [-sl * co, -sl * so, cl],
                         [cl * co, cl * so, sl]])

    def to_enu(self, lat, lon, alt) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, z = geodetic_to_ecef(lat, lon, alt)
        x0, y0, z0 = geodetic_to_ecef(self.lat0, self.lon0, self.alt0)
        d = np.stack([x - x0, y - y0, z - z0])
        e, n, u = np.tensordot(self._rot(), d, axes=1)
        return e, n, u

    def to_geodetic(self, e, n, u):
        e, n, u = (np.asarray(v, dtype=float) for v in (e, n, u))
        x0, y0, z0 = geodetic_to_ecef(self.lat0, self.lon0, self.alt0)
        d = np.tensordot(self._rot().T, np.stack([e, n, u]), axes=1)
        return ecef_to_geodetic(d[0] + x0, d[1] + y0, d[2] + z0)

    def to_dict(self) -> dict:
        return {"lat0": self.lat0, "lon0": self.lon0, "alt0": self.alt0,
                "convention": "x east, y north, z up; metres; WGS-84; "
                              "DEM heights treated as ellipsoidal"}


DMQ_FRAME = ENUFrame()
