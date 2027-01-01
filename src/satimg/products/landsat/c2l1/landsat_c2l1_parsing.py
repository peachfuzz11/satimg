"""Landsat Collection-2 Level-1 parsing: ``MTL.json`` (acquisition/projection
attrs) and the per-pixel angle rasters (``SZA``/``SAA``/``VZA``/``VAA.TIF``).

Pure functions taking a :class:`~satimg.source.source.Source` (or, for the angle
rasters, a GDAL path from :meth:`~satimg.source.source.Source.raster_path`) and
returning plain dicts/arrays/a
:class:`~satimg.transform.affine_transformer.AffineTransformer` -- no dependency on
:class:`~satimg.product.Product`, so they're testable independently of a full
product open. See :class:`~satimg.products.landsat.c2l1.landsat_c2l1.LandsatC2L1` for the
product-facing entry points that call these.
"""

from __future__ import annotations

import datetime
import json
import re

import numpy
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

from satimg.source.source import Source
from satimg.transform.affine_transformer import AffineTransformer

#: band order of :attr:`~satimg.products.landsat.c2l1.landsat_c2l1.LandsatC2L1.raw`.
BANDS = ("coastal", "blue", "green", "red", "nir08", "swir16", "swir22", "pan",
         "cirrus", "lwir11", "lwir12")
PAN = BANDS.index("pan")
RGB = (BANDS.index("red"), BANDS.index("green"), BANDS.index("blue"))

#: per-pixel angle rasters (int16, hundredths of a degree) -> metadata field name.
ANGLE_FILES = {
    "sun_zenith": "SZA.TIF",
    "sun_azimuth": "SAA.TIF",
    "view_zenith": "VZA.TIF",
    "view_azimuth": "VAA.TIF",
}
ANGLE_SCALE = 0.01

#: OLI band number of each optical band of ``BANDS``: the ``<n>`` of ``MTL.json``'s
#: ``REFLECTANCE_MULT_BAND_<n>`` / ``REFLECTANCE_ADD_BAND_<n>``.
BAND_NUMBER = {"coastal": 1, "blue": 2, "green": 3, "red": 4, "nir08": 5,
               "swir16": 6, "swir22": 7, "pan": 8, "cirrus": 9}
#: ``(multiplier, offset)`` every Collection 2 Level-1 OLI band carries; used if ``MTL.json`` has none.
DEFAULT_REFLECTANCE = (2.0e-5, -0.1)


def reflectance_coefficients(mtl: dict) -> dict[str, tuple[float, float]]:
    """``{band: (multiplier, offset)}`` from ``MTL.json``'s radiometric rescaling:
    top-of-atmosphere reflectance is ``(multiplier * DN + offset) / sin(sun elevation)``."""
    rescale = mtl.get("LEVEL1_RADIOMETRIC_RESCALING", {})
    out = {}
    for band, n in BAND_NUMBER.items():
        mult = rescale.get(f"REFLECTANCE_MULT_BAND_{n}")
        add = rescale.get(f"REFLECTANCE_ADD_BAND_{n}")
        out[band] = (float(mult), float(add)) if mult is not None and add is not None else DEFAULT_REFLECTANCE
    return out


def utm_epsg(zone: int, lat: float, northing: float) -> int:
    """The UTM EPSG code the MTL's projection coordinates are expressed in.

    The scene's latitude alone does not say: USGS gives southern scenes either with the southern
    convention (10,000,000 m false northing, positive ``northing``: EPSG:327xx) or the northern one
    (negative ``northing`` continuing south of the equator: EPSG:326xx). A southern scene is in the
    northern zone exactly when its northing is negative."""
    return (32700 if lat < 0 and northing > 0 else 32600) + zone


def parse_mtl(source: Source) -> dict:
    """``MTL.json``'s image attrs, acquisition timestamp, footprint, and
    :class:`~satimg.transform.affine_transformer.AffineTransformer` and pan-grid ``(lines, samples)``
    shape (UTM zone/hemisphere resolved from
    ``PROJECTION_ATTRIBUTES``, since Landsat ships no CRS/affine transform of
    its own the way an embedded GCP list or ``MTD_TL.xml`` geocoding block
    would)."""
    with source.open("MTL.json") as f:
        mtl = json.load(f)["LANDSAT_METADATA_FILE"]

    attrs = mtl["IMAGE_ATTRIBUTES"]
    timestamp = datetime.datetime.fromisoformat(
        f"{attrs['DATE_ACQUIRED']}T{attrs['SCENE_CENTER_TIME']}"
    )
    proj = mtl["PROJECTION_ATTRIBUTES"]
    ring = [
        (float(proj[f"CORNER_{c}_LON_PRODUCT"]), float(proj[f"CORNER_{c}_LAT_PRODUCT"]))
        for c in ("UL", "UR", "LR", "LL", "UL")
    ]
    footprint = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }
    if proj.get("MAP_PROJECTION") != "UTM":
        raise NotImplementedError(
            f"unsupported MAP_PROJECTION {proj.get('MAP_PROJECTION')!r}"
        )
    zone = int(proj["UTM_ZONE"])
    epsg = utm_epsg(zone, float(proj["CORNER_UL_LAT_PRODUCT"]), float(proj["CORNER_UL_PROJECTION_Y_PRODUCT"]))
    gsd = float(proj["GRID_CELL_SIZE_PANCHROMATIC"])
    # MTL's CORNER_UL_PROJECTION_*_PRODUCT is the UL pixel's *centre*; a
    # geotransform origin is that pixel's corner, half a pixel out.
    ul_x = float(proj["CORNER_UL_PROJECTION_X_PRODUCT"]) - gsd / 2
    ul_y = float(proj["CORNER_UL_PROJECTION_Y_PRODUCT"]) + gsd / 2
    transform = Affine(gsd, 0, ul_x, 0, -gsd, ul_y)
    transformer = AffineTransformer(transform, CRS.from_epsg(epsg))
    shape = (int(proj["PANCHROMATIC_LINES"]), int(proj["PANCHROMATIC_SAMPLES"]))

    return {
        "image_attrs": attrs,
        "reflectance": reflectance_coefficients(mtl),
        "timestamp": timestamp,
        "footprint": footprint,
        "transformer": transformer,
        "shape": shape,
    }


def read_angle_grid(
    path: str, pan_transform: Affine
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """One angle-raster file's decimated ``(rows, cols, values)``, ``rows``/
    ``cols`` expressed in the pan-band's own pixel coordinates, for
    :meth:`~satimg.product.Product._field`."""
    with rasterio.open(path) as src:
        stride = max(1, max(src.height, src.width) // 256)
        out_h, out_w = src.height // stride, src.width // stride
        values = src.read(1, out_shape=(out_h, out_w)).astype(float) * ANGLE_SCALE
        grid_t = src.transform * Affine.scale(src.width / out_w, src.height / out_h)
    # angle-grid sample centres expressed in pan-grid pixel coordinates
    cols = (grid_t.c + (numpy.arange(out_w) + 0.5) * grid_t.a - pan_transform.c) / pan_transform.a - 0.5
    rows = (grid_t.f + (numpy.arange(out_h) + 0.5) * grid_t.e - pan_transform.f) / pan_transform.e - 0.5
    return rows, cols, values


#: ``LC08_<correction level>_<path row>_<acquired>_<processed>_<collection>_<tier>``
_SCENE_NAME = re.compile(r"^(L[COTEM]\d{2})_L1[A-Z]{2}_(\d{6}_\d{8})_\d{8}_\d{2}_[A-Z0-9]{2}$")


def scene_key(name: str) -> str | None:
    """``name`` without the correction level, processing date, collection and
    tier, which change when USGS reprocesses the scene -- or None if ``name`` is
    not a Landsat Level-1 product name."""
    match = _SCENE_NAME.match(name)
    return "_".join(match.groups()) if match else None
