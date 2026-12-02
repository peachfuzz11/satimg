"""Height of mean sea level above the WGS84 ellipsoid: the EGM96 geoid.

A ship floats on the geoid, which lies between -105 m and +85 m of the ellipsoid. Geolocation that gives a height
above the ellipsoid (Sentinel-1's geolocation grid) needs it for a target on the sea surface.

The grid is NGA's EGM96 at 15 arc-minutes (``data/egm96_15.gtx``, public domain; about 1 m accurate), bilinear in between.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy
import rasterio

_FILE = Path(__file__).parent / "data" / "egm96_15.gtx"


@functools.cache
def _grid() -> numpy.ndarray:
    """``(721, 1440)``: row 0 is latitude +90, column 0 longitude -180, 0.25 degrees apart."""
    with rasterio.open(_FILE) as grid:
        values = grid.read(1).astype(numpy.float64)
    if values.shape != (721, 1440) or not numpy.isfinite(values).all():
        raise ValueError(f"unexpected geoid grid {values.shape} in {_FILE}")
    return values


def geoid_height(lat, lon) -> numpy.ndarray:
    """Height of the geoid above the WGS84 ellipsoid in metres at ``lat`` / ``lon`` degrees (arrays broadcast)."""
    grid = _grid()
    y = (90.0 - numpy.asarray(lat, dtype=float)) / 0.25
    x = ((numpy.asarray(lon, dtype=float) + 180.0) % 360.0) / 0.25
    i = numpy.clip(numpy.floor(y).astype(int), 0, 719)
    j = numpy.floor(x).astype(int) % 1440
    j1 = (j + 1) % 1440
    fy, fx = y - i, x - numpy.floor(x)
    return (grid[i, j] * (1 - fy) * (1 - fx) + grid[i, j1] * (1 - fy) * fx
            + grid[i + 1, j] * fy * (1 - fx) + grid[i + 1, j1] * fy * fx)
