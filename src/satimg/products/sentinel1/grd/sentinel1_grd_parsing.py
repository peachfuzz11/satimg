"""Sentinel-1 SAFE parsing: manifest, annotation XML, geolocation grid, and
the GCP transformer built from it.

Pure functions taking a :class:`~satimg.source.source.Source` (or already-parsed XML)
and returning plain dicts/lists/a :class:`~satimg.transform.gcp_transformer.GCPTransformer` --
no dependency on :class:`~satimg.product.Product`, so they're testable
independently of a full product open. See
:class:`~satimg.products.sentinel1.grd.sentinel1_grd.Sentinel1GRD` for the product-facing
entry points that call these.
"""

from __future__ import annotations

import datetime
import re
from xml.etree import ElementTree

import numpy
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS

from satimg.geoid import geoid_height
from satimg.metadata.grids import grid_from_points
from satimg.readers.zarr_raster import ZarrRaster
from satimg.source.source import Source
from satimg.source.zarr_source import ZarrSource
from satimg.transform.gcp_transformer import GCPTransformer

#: measurement-file polarisation -> sort order (co-pol before cross-pol).
POL_ORDER = {"vv": 0, "vh": 1, "hh": 2, "hv": 3}

GEOLOC_FIELDS = {
    "incidence_angle": ("incidenceAngle", "degrees"),
    "elevation_angle": ("elevationAngle", "degrees"),
    "slant_range_time": ("slantRangeTime", "seconds"),
    "height": ("height", "metres"),
}

_NS = {
    "safe": "http://www.esa.int/safe/sentinel-1.0",
    "gml": "http://www.opengis.net/gml",
}

def read_manifest(source: Source) -> dict:
    manifest = source.find_file("manifest.safe")
    if manifest is None:
        raise FileNotFoundError(f"no manifest.safe under {source.name}")
    with source.open(manifest) as f:
        root = ElementTree.parse(f).getroot()
    start = datetime.datetime.strptime(
        root.find(".//safe:startTime", _NS).text, "%Y-%m-%dT%H:%M:%S.%f"
    )
    stop = datetime.datetime.strptime(
        root.find(".//safe:stopTime", _NS).text, "%Y-%m-%dT%H:%M:%S.%f"
    )
    coords = [
        (float(lon), float(lat))
        for pair in root.find(".//gml:coordinates", _NS).text.split()
        for lat, lon in [pair.split(",")]
    ]
    return {
        "timestamp": start + (stop - start) / 2,
        "footprint": {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [coords]},
        },
    }


def annotation_file(source: Source) -> str:
    """Root-relative path of the first product-annotation XML (the
    ``calibration/`` ones are excluded)."""
    files = sorted(f for f in source.listdir("annotation") if f.endswith(".xml"))
    if not files:
        raise FileNotFoundError(f"no annotation XML under {source.name}/annotation")
    return f"annotation/{files[0]}"


def orbit(root, epoch: datetime.datetime) -> dict:
    """The sensor orbit as
    :class:`~satimg.sar_orbit_geometry.SAROrbitGeometry` reads it: the
    annotation's ``<orbit>`` state vectors (Earth-fixed, every 10 s, over a
    few minutes around the scene), timed from ``epoch``."""
    states = sorted(
        (
            (datetime.datetime.fromisoformat(o.findtext("time")) - epoch).total_seconds(),
            [float(o.findtext(f"position/{c}")) for c in "xyz"],
            [float(o.findtext(f"velocity/{c}")) for c in "xyz"],
        )
        for o in root.findall(".//orbit")
    )
    return {
        "epoch": epoch.isoformat() + "Z",
        "times": [s[0] for s in states],
        "positions": [s[1] for s in states],
        "velocities": [s[2] for s in states],
    }


def read_geolocation(
    source: Source, relpath: str, epoch: datetime.datetime
) -> tuple[list[dict], dict, tuple[int, int]]:
    """The annotation XML's geolocation grid points (row/col plus each
    :data:`GEOLOC_FIELDS` value, and -- for building GCPs, not exposed in
    :class:`~satimg.metadata.metadata.Metadata` -- latitude/longitude/height), the
    scene-wide attrs (``orbit`` timed from ``epoch``, see :func:`orbit`), and
    the full measurement grid's ``(lines, samples)`` shape
    (``imageAnnotation/imageInformation``)."""
    with source.open(relpath) as f:
        root = ElementTree.parse(f).getroot()
    points = []
    for gp in root.findall(".//geolocationGridPoint"):
        pt = {
            "row": int(gp.findtext("line")),
            "col": int(gp.findtext("pixel")),
            "latitude": float(gp.findtext("latitude")),
            "longitude": float(gp.findtext("longitude")),
            "height": float(gp.findtext("height")),
            "azimuth_time": gp.findtext("azimuthTime"),
        }
        for name, (tag, _units) in GEOLOC_FIELDS.items():
            pt[name] = float(gp.findtext(tag))
        points.append(pt)
    attrs = {
        "incidence_angle_mid_swath": float(root.findtext(".//incidenceAngleMidSwath")),
        "platform_heading": float(root.findtext(".//platformHeading")),
        "pass": root.findtext(".//pass"),
        "azimuth_pixel_spacing": float(root.findtext(".//azimuthPixelSpacing")),
        "range_pixel_spacing": float(root.findtext(".//rangePixelSpacing")),
        "orbit": orbit(root, epoch),
    }
    shape = (
        int(root.findtext(".//numberOfLines")),
        int(root.findtext(".//numberOfSamples")),
    )
    return points, attrs, shape


def _zarr_time(store_array, values) -> numpy.ndarray:
    """``values`` of an EOPF time array as absolute ``datetime64[us]``: the
    array stores integers with a CF ``units`` of ``"<unit> since <epoch>"``."""
    unit, epoch = store_array.attrs["units"].split(" since ")
    return numpy.datetime64(epoch, "us") + numpy.asarray(values).astype(f"timedelta64[{ {'seconds': 's', 'microseconds': 'us'}[unit] }]")


def read(source: Source) -> tuple[dict, list[dict], dict, tuple[int, int], dict[str, str]]:
    """``(meta, points, attrs, shape, measurements)`` of the product in
    ``source``, whatever its format: ``meta`` has ``timestamp`` and
    ``footprint``; ``points``, ``attrs`` and ``shape`` are
    :func:`read_geolocation`'s; ``measurements`` maps each measurement raster
    (a GDAL path, or a Zarr raster) to its polarisation, in band order."""
    if isinstance(source, ZarrSource):
        meta, points, attrs, shape, rasters = read_zarr(source)
        pols = {raster: pol for pol, raster in rasters.items()}
    else:
        meta = read_manifest(source)
        points, attrs, shape = read_geolocation(source, annotation_file(source), meta["timestamp"])
        pols = {}
        for f in source.listdir("measurement"):
            m = re.search(r"-(vv|vh|hh|hv)-", f)
            if m:
                pols[source.raster_path(f"measurement/{f}")] = m.group(1)
    return meta, points, attrs, shape, {r: pols[r] for r in sorted(pols, key=lambda r: POL_ORDER[pols[r]])}


def read_zarr(source: ZarrSource) -> tuple[dict, list[dict], dict, tuple[int, int], dict[str, ZarrRaster]]:
    """What :func:`read_manifest` and :func:`read_geolocation` give from a SAFE,
    taken from the EOPF Zarr store, plus each polarisation's measurement raster
    (pol -> :class:`~satimg.readers.zarr_raster.ZarrRaster`, in no set order)."""
    store = source.store
    stac = store.attrs()["stac_discovery"]
    props = stac["properties"]
    meta = {
        "timestamp": datetime.datetime.fromisoformat(props["datetime"].rstrip("Z")),
        "footprint": {"type": "Feature", "geometry": stac["geometry"]},
    }
    groups = {m[1].lower(): g for g in store.children() if (m := re.search(r"_(VV|VH|HH|HV)$", g))}
    if not groups:
        raise FileNotFoundError(f"no polarisation group in {source.name}")
    measurements = {pol: ZarrRaster([store.array(f"{g}/measurements/grd")]) for pol, g in groups.items()}
    group = groups[min(groups, key=POL_ORDER.get)]
    shape = measurements[min(groups, key=POL_ORDER.get)].shape

    gcp = f"{group}/conditions/gcp"
    rows, cols = store.array(f"{gcp}/line")[:], store.array(f"{gcp}/pixel")[:]
    fields = {
        "latitude": "latitude", "longitude": "longitude", "height": "height",
        "incidence_angle": "incidence_angle", "elevation_angle": "elevation_angle",
        "slant_range_time": "slant_range_time_gcp",
    }
    grids = {name: store.array(f"{gcp}/{array}")[:] for name, array in fields.items()}
    points = [
        {"row": int(rows[i]), "col": int(cols[j]), **{name: float(grid[i, j]) for name, grid in grids.items()}}
        for i in range(len(rows)) for j in range(len(cols))
    ]

    info = store.attrs(group)["other_metadata"]
    image = info["image_annotation"]["image_information"]
    orbit_time = store.array(f"{group}/conditions/orbit/azimuth_time")
    epoch = numpy.datetime64(meta["timestamp"], "us")
    times = (_zarr_time(orbit_time, orbit_time[:]) - epoch) / numpy.timedelta64(1, "s")
    attrs = {
        "incidence_angle_mid_swath": float(image["incidence_angle_mid_swath"]),
        "platform_heading": float(info["general_annotation"]["product_information"]["platform_heading"]),
        "pass": info["general_annotation"]["product_information"]["pass"],
        "azimuth_pixel_spacing": float(image["azimuth_pixel_spacing"]),
        "range_pixel_spacing": float(image["range_pixel_spacing"]),
        "orbit": {
            "epoch": meta["timestamp"].isoformat() + "Z",
            "times": [float(t) for t in times],
            "positions": store.array(f"{group}/conditions/orbit/position")[:].tolist(),
            "velocities": store.array(f"{group}/conditions/orbit/velocity")[:].tolist(),
        },
    }
    return meta, points, attrs, shape, measurements


def build_transformer(points: list[dict]) -> GCPTransformer:
    """A :class:`~satimg.transform.gcp_transformer.GCPTransformer` (WGS84) from
    :func:`read_geolocation`'s geolocation grid points, as the product gives them: each at its own ``height``."""
    gcps = [
        GroundControlPoint(
            row=p["row"], col=p["col"], x=p["longitude"], y=p["latitude"], z=p["height"],
        )
        for p in points
    ]
    return GCPTransformer(gcps, CRS.from_epsg(4326))


def build_sea_level_transformer(
    points: list[dict], range_pixel_spacing: float, ground_range: bool = True
) -> GCPTransformer:
    """A :class:`~satimg.transform.gcp_transformer.GCPTransformer` for a target on the sea surface.

    The grid's latitude / longitude belong to its ``height`` above the ellipsoid (a DEM's, about 0 m over the sea). A ship
    floats on the geoid (:func:`~satimg.geoid.geoid_height`, tens of metres above the ellipsoid), and a target ``dz``
    metres higher than the grid's point appears ``dz / tan(incidence)`` metres further along the range: in the ground-range
    image, ``dz / (tan(incidence) * range_pixel_spacing)`` pixels in the column. Every grid point is moved by that; rows
    stay. (Measured on xView3's ships: placed at the grid's 0 m they sat 5 to 6 pixels off across track, on the geoid
    within 1.)

    ``ground_range`` is whether the image is in ground range (GRD) or in slant range (SLC), where the same ``dz`` is
    ``dz * cos(incidence)`` metres of slant range and ``range_pixel_spacing`` the slant one."""
    lat = numpy.array([p["latitude"] for p in points])
    lon = numpy.array([p["longitude"] for p in points])
    sea = geoid_height(lat, lon)
    height = numpy.array([p["height"] for p in points])
    incidence = numpy.radians([p["incidence_angle"] for p in points])
    metres_per_dz = numpy.tan(incidence) if ground_range else 1 / numpy.cos(incidence)
    shift = (height - sea) / (metres_per_dz * range_pixel_spacing)
    gcps = [
        GroundControlPoint(row=p["row"], col=p["col"] + d, x=p["longitude"], y=p["latitude"], z=z)
        for p, d, z in zip(points, shift, sea, strict=True)
    ]
    return GCPTransformer(gcps, CRS.from_epsg(4326))


def build_fields(points: list[dict]) -> dict:
    """:func:`read_geolocation`'s grid points as
    :class:`~satimg.scene_geometry.SceneGeometry` fields: each
    :data:`GEOLOC_FIELDS` value on the geolocation grid."""
    grid = grid_from_points(points, tuple(GEOLOC_FIELDS))
    return {name: (grid["rows"], grid["cols"], grid[name], units) for name, (_tag, units) in GEOLOC_FIELDS.items()}


#: ``S1A_IW_GRDH_1SDV_<start>_<stop>_<orbit>_<datatake>_<product unique id>[_COG][.SAFE]``
_SCENE_NAME = re.compile(r"^(S1[A-D]_.+_[0-9A-F]{6})_[0-9A-F]{4}(?:_COG)?(?:\.SAFE)?$")


def scene_key(name: str) -> str | None:
    """``name`` without the product unique id (and ``_COG`` / ``.SAFE``), which
    change every time ESA reprocesses the scene -- or None if ``name`` is not a
    Sentinel-1 product name."""
    match = _SCENE_NAME.match(name)
    return match.group(1) if match else None
