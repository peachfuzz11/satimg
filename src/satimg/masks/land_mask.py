"""Land, by :mod:`roaring_landmask`: OpenStreetMap's coastline, so rivers, canals and
lakes count as land."""

from __future__ import annotations

import gzip
import math
from functools import cache
from importlib.resources import files

import numpy
import shapely
import shapely.affinity

from satimg.masks.mask import Mask

# satimg/data/land_cells.npy.gz, built by scripts/build_land_cells.py: every
# CELL_DEGREES cell of the planet, rows from the south pole and columns from the
# antimeridian, classed from points about 1 km apart
CELL_DEGREES = 0.1
LAND, SEA, COAST = 0, 1, 2
# covers counts sea this close to a footprint, for the sea its sampling would miss
SEA_MARGIN_METERS = 250
# covers tests points in the cells a footprint's edge cuts at most this far apart,
# and at least this many across the footprint
SAMPLE_METERS = 1000
MIN_SAMPLES = 100
METERS_PER_DEGREE = 111_320
WORLD = shapely.box(-180, -90, 180, 90)


@cache
def _roaring():
    from roaring_landmask.roaring_landmask import RoaringLandmask

    return RoaringLandmask.new()


@cache
def _cells() -> numpy.ndarray:
    with gzip.open(files("satimg") / "data" / "land_cells.npy.gz") as f:
        return numpy.load(f)


class LandMask(Mask):
    def _contains(self, lat, lon) -> numpy.ndarray:
        return numpy.asarray(_roaring().contains_many(lon, lat), dtype=bool)

    def covers(self, geometry: dict, margin: float = SEA_MARGIN_METERS) -> bool:
        """Whether a GeoJSON footprint (Polygon or MultiPolygon, lon/lat) is all land,
        with no sea in it or within ``margin`` metres of it -- e.g. to skip a scene
        before downloading it. A scene whose only water is rivers or lakes is all land.

        Cells all land or all sea answer from ``land_cells.npy.gz`` alone; only coast
        cells the footprint's edge cuts are tested point by point, so most footprints
        never load the land mask itself. The margin errs towards finding sea: without
        it, points at most 1 km apart can step over a narrow inlet."""
        shape = shapely.geometry.shape(geometry)
        # each part on its own, so a footprint split at the antimeridian isn't
        # taken as spanning the globe
        for part in getattr(shape, "geoms", [shape]):
            if margin:
                centre = part.centroid
                xfact = math.cos(math.radians(centre.y))
                # grown in a frame where a degree of longitude is as long as one of latitude
                squared = shapely.affinity.scale(part, xfact=xfact, origin=centre)
                part = shapely.affinity.scale(squared.buffer(margin / METERS_PER_DEGREE, quad_segs=2),
                                              xfact=1 / xfact, origin=centre)
            part = part.intersection(WORLD)
            if not part.is_empty and self._has_sea(part):
                return False
        return True

    def _has_sea(self, part) -> bool:
        cells = _cells()
        min_lon, min_lat, max_lon, max_lat = part.bounds
        rows, cols = cells.shape
        i0, i1 = int((min_lat + 90) // CELL_DEGREES), min(int((max_lat + 90) // CELL_DEGREES), rows - 1)
        j0, j1 = int((min_lon + 180) // CELL_DEGREES), min(int((max_lon + 180) // CELL_DEGREES), cols - 1)
        box = cells[i0:i1 + 1, j0:j1 + 1]
        if not box.any():
            return False
        shapely.prepare(part)
        lat = -90 + numpy.arange(i0, i1 + 2) * CELL_DEGREES
        lon = -180 + numpy.arange(j0, j1 + 2) * CELL_DEGREES
        corner_lon, corner_lat = numpy.meshgrid(lon, lat)
        corners = shapely.contains_xy(part, corner_lon, corner_lat)
        # all four corners inside: the cell is inside, unless the footprint dents it
        whole = corners[:-1, :-1] & corners[1:, :-1] & corners[:-1, 1:] & corners[1:, 1:]
        for i, j in zip(*numpy.nonzero(whole & (box != LAND))):
            if part.contains(shapely.box(lon[j], lat[i], lon[j + 1], lat[i + 1])):
                return True
        # the other sea and coast cells: test points of them inside the footprint
        mid_lat = math.radians((min_lat + max_lat) / 2)
        extent = max((max_lon - min_lon) * math.cos(mid_lat), max_lat - min_lat) * METERS_PER_DEGREE
        step_lat = min(SAMPLE_METERS, extent / MIN_SAMPLES) / METERS_PER_DEGREE
        step_lon = step_lat / max(math.cos(mid_lat), 0.01)
        for i, j in zip(*numpy.nonzero(~whole & (box != LAND))):
            # where the cell and the footprint's box overlap, at least one point across
            x0, x1 = max(lon[j], min_lon), min(lon[j + 1], max_lon)
            y0, y1 = max(lat[i], min_lat), min(lat[i + 1], max_lat)
            nx, ny = max(math.ceil((x1 - x0) / step_lon), 1), max(math.ceil((y1 - y0) / step_lat), 1)
            point_lon, point_lat = numpy.meshgrid(x0 + (numpy.arange(nx) + 0.5) * (x1 - x0) / nx,
                                                  y0 + (numpy.arange(ny) + 0.5) * (y1 - y0) / ny)
            inside = shapely.contains_xy(part, point_lon, point_lat)
            if inside.any() and (box[i, j] == SEA or not self.contains(point_lat[inside], point_lon[inside]).all()):
                return True
        return False
