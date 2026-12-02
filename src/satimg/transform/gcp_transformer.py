"""Georeferencing by ground control points (Sentinel-1)."""

from __future__ import annotations

import numpy
import rasterio.transform
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS

from satimg.transform.transformer import Coords, Transformer
from satimg.transform.transformer_utils import as_n2


class GCPTransformer(Transformer):
    """Coordinate conversion backed by ground control points, for products
    that ship nothing else (Sentinel-1 GRD).

    The points are fitted by a thin-plate spline, which passes through every one of them. (GDAL's default is a global
    polynomial, which does not: on a Sentinel-1 scene it misses the geolocation grid's own points by 3 to 14 pixels in
    the median across track and by up to 66.) Both directions are continuous: ``latlon_to_rowcol`` returns sub-pixel
    coordinates, in the GDAL convention of ``rowcol_to_latlon`` (a pixel's centre is ``(row + 0.5, col + 0.5)``).
    """

    def __init__(self, gcps, crs: CRS):
        self._gcps = list(gcps)
        self._crs = crs
        self._transform = rasterio.transform.GCPTransformer(self._gcps, tps=True)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(crs={self._crs}, gcps={len(self._gcps)})"

    def to_dict(self) -> dict:
        return {
            "gcps": [[g.row, g.col, g.x, g.y, g.z] for g in self._gcps],
            "crs": self._crs.to_wkt(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> GCPTransformer:
        gcps = [GroundControlPoint(row=r, col=c, x=x, y=y, z=z) for r, c, x, y, z in data["gcps"]]
        return cls(gcps, CRS.from_wkt(data["crs"]))

    def rowcol_to_latlon(self, coords: Coords) -> numpy.ndarray:
        rc = as_n2(coords)
        lons, lats = self._transform.xy(rc[:, 0].tolist(), rc[:, 1].tolist(), offset="center")
        return numpy.column_stack((numpy.asarray(lats), numpy.asarray(lons)))

    def latlon_to_rowcol(self, coords: Coords) -> numpy.ndarray:
        ll = as_n2(coords)
        rows, cols = self._transform.rowcol(ll[:, 1].tolist(), ll[:, 0].tolist(), op=float)
        return numpy.column_stack((numpy.asarray(rows, dtype=float), numpy.asarray(cols, dtype=float)))
