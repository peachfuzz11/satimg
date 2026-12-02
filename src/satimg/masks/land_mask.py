"""Land, by :mod:`roaring_landmask`: OpenStreetMap's coastline, so rivers, canals and
lakes count as land."""

from __future__ import annotations

import math
from functools import cache

import numpy
import shapely

from satimg.masks.mask import Mask

# has_sea samples a footprint at most this far apart, and at least this many points
# across, but never more than MAX_POINTS across: a 2,300 km MODIS swath is then
# sampled every 2.3 km
SEA_SAMPLE_METERS = 1000
MIN_POINTS = 100
MAX_POINTS = 1000


@cache
def _roaring():
    from roaring_landmask.roaring_landmask import RoaringLandmask

    return RoaringLandmask.new()


class LandMask(Mask):
    def _contains(self, lat, lon) -> numpy.ndarray:
        return numpy.asarray(_roaring().contains_many(lon, lat), dtype=bool)


def has_sea(geometry: dict) -> bool:
    """Whether any of a GeoJSON footprint (Polygon or MultiPolygon, lon/lat) is sea,
    sampled on a grid about 1 km apart. An inland scene whose only water is rivers or
    lakes has none. Each part of a MultiPolygon is sampled alone, so a footprint split
    at the antimeridian isn't sampled across the whole globe."""
    shape = shapely.geometry.shape(geometry)
    land = LandMask()
    for part in getattr(shape, "geoms", [shape]):
        min_lon, min_lat, max_lon, max_lat = part.bounds
        meters_per_lon = 111_320 * math.cos(math.radians((min_lat + max_lat) / 2))
        extent = max((max_lon - min_lon) * meters_per_lon, (max_lat - min_lat) * 111_320)
        n = min(max(math.ceil(extent / SEA_SAMPLE_METERS), MIN_POINTS), MAX_POINTS)
        lon, lat = numpy.meshgrid(numpy.linspace(min_lon, max_lon, n), numpy.linspace(min_lat, max_lat, n))
        inside = shapely.contains_xy(part, lon, lat)
        if not land.contains(lat[inside], lon[inside]).all():
            return True
    return False
