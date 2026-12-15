"""NISAR L1 RSLC HDF5 parsing: the frequency-A swath grid, the geolocation
cube and the orbit.

Paths and semantics follow the NISAR L1 RSLC product specification (JPL
D-102268). An RSLC is in radar geometry -- ``y`` is azimuth (zero-Doppler
time), ``x`` slant range -- so, unlike a GCOV, it has no map grid: the pixel
<-> lat/lon conversion is fitted to the geolocation cube instead. The
identification group, the orbit and the file handling are the GCOV's (see
:mod:`satimg.products.nisar.gcov.nisar_gcov_parsing`). Pure functions over an
open ``h5py.File``; see
:class:`~satimg.products.nisar.rslc.nisar_rslc.NisarRSLC` for the
product-facing entry points.
"""

from __future__ import annotations

import datetime

import numpy
from pyproj import Transformer
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS

from satimg.products.nisar.gcov import nisar_gcov_parsing as gcov
from satimg.products.nisar.gcov.nisar_gcov_parsing import (  # noqa: F401  (shared, re-exported)
    CUBE_FIELDS,
    PLANE_FIELDS,
    find_h5,
    gdal_path,
    orbit,
    read_identification,
    scene_key,
)
from satimg.transform.gcp_transformer import GCPTransformer

RSLC = f"{gcov.ROOT}/RSLC"
SWATHS = f"{RSLC}/swaths"
#: frequency A is the main band; a granule may hold only B (a lower-bandwidth mode)
FREQUENCIES = ("frequencyA", "frequencyB")
GEOLOCATION = f"{RSLC}/metadata/geolocationGrid"
ORBIT = f"{RSLC}/metadata/orbit"

#: the polarisation layers, in the order ``raw`` stacks the ones present.
POLARISATIONS = ("HH", "HV", "VH", "VV", "RH", "RV")

#: the most geolocation-cube nodes kept per axis: a thin-plate spline through
#: every node is fitted when the product opens, and the fields it carries are
#: smooth over kilometres.
MAX_NODES = 24


def _seconds(dataset, epoch: datetime.datetime) -> numpy.ndarray:
    """A ``"seconds since <time>"`` dataset's values as seconds from ``epoch``."""
    since = gcov._epoch(gcov._str(dataset.attrs["units"]))
    return numpy.asarray(dataset[()], dtype=float) + (since - epoch).total_seconds()


def read_swath(h5, epoch: datetime.datetime) -> dict:
    """The swath of frequency A (B if the granule holds only that): ``grid``
    its HDF5 group, the polarisations it holds, its shape (azimuth
    lines, range samples) and the zero-Doppler time of line 0 (seconds from
    ``epoch``), the slant range of sample 0 (metres) and the steps between
    lines and samples."""
    frequency = next((f for f in FREQUENCIES if f in h5[SWATHS]), None)
    if frequency is None:
        raise ValueError("RSLC holds neither frequencyA nor frequencyB")
    grid = h5[f"{SWATHS}/{frequency}"]
    pols = [p for p in POLARISATIONS if p in grid]
    if not pols:
        raise ValueError("RSLC frequencyA holds no polarisation layer")
    shape = tuple(int(n) for n in grid[pols[0]].shape)
    times = _seconds(h5[f"{SWATHS}/zeroDopplerTime"], epoch)
    ranges = numpy.asarray(grid["slantRange"][()], dtype=float)
    return {
        "grid": f"{SWATHS}/{frequency}",
        "frequency": frequency[-1],
        "pols": pols,
        "shape": shape,
        "time0": float(times[0]),
        "time_step": float(h5[f"{SWATHS}/zeroDopplerTimeSpacing"][()]),
        "range0": float(ranges[0]),
        "range_step": float(grid["slantRangeSpacing"][()]),
    }


def read_geolocation(h5, swath: dict, epoch: datetime.datetime) -> dict:
    """The geolocation cube at sea level, on a coarse grid of image pixel
    coordinates: ``{"rows", "cols", "points", <field>: (rows, cols) values}``
    -- ``points`` the nodes' ``(row, col, lat, lon)`` for the
    :class:`~satimg.transform.gcp_transformer.GCPTransformer`, and a value
    grid for every :data:`CUBE_FIELDS` / :data:`PLANE_FIELDS` dataset present."""
    cube = h5[GEOLOCATION]
    times = _seconds(cube["zeroDopplerTime"], epoch)
    ranges = numpy.asarray(cube["slantRange"][()], dtype=float)
    heights = numpy.asarray(cube["heightAboveEllipsoid"][()], dtype=float)
    ti, ri = gcov._subsample(len(times), MAX_NODES), gcov._subsample(len(ranges), MAX_NODES)
    rows = (times[ti] - swath["time0"]) / swath["time_step"]
    cols = (ranges[ri] - swath["range0"]) / swath["range_step"]

    def at_sea_level(name: str) -> numpy.ndarray:
        data = cube[name]
        if data.ndim == 3:
            return gcov._at_sea_level(data[:, ti, :][:, :, ri].astype(float), heights)
        return data[ti, :][:, ri].astype(float)

    xs, ys = at_sea_level("coordinateX"), at_sea_level("coordinateY")
    epsg = int(numpy.asarray(cube["epsg"][()]).ravel()[0])
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(xs, ys)
    out = {
        "rows": rows,
        "cols": cols,
        "points": [
            (rows[i], cols[j], float(lat[i, j]), float(lon[i, j]))
            for i in range(len(rows))
            for j in range(len(cols))
        ],
    }
    for name, (field, _units) in {**CUBE_FIELDS, **PLANE_FIELDS}.items():
        if name in cube and cube[name].ndim > 1:  # ``slantRange`` is the cube's own axis
            out[field] = at_sea_level(name)
    # the slant range of a node is its range coordinate, whatever its height
    out["slant_range"] = numpy.tile(ranges[ri], (len(ti), 1))
    return out


def build_transformer(points) -> GCPTransformer:
    """A :class:`~satimg.transform.gcp_transformer.GCPTransformer` (WGS84)
    through :func:`read_geolocation`'s nodes."""
    return GCPTransformer(
        [GroundControlPoint(row=r, col=c, x=lon, y=lat, z=0.0) for r, c, lat, lon in points],
        CRS.from_epsg(4326),
    )
