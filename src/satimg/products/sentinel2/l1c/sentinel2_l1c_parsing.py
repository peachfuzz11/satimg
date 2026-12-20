"""Sentinel-2 L1C SAFE parsing: ``MTD_MSIL1C.xml`` (band/tile inventory) and
``MTD_TL.xml`` (acquisition time, sun/viewing angle grids, per-resolution
geocoding).

Pure functions taking a :class:`~satimg.source.source.Source` and returning plain
dicts/arrays -- no dependency on :class:`~satimg.product.Product`, so they're
testable independently of a full product open. See
:class:`~satimg.products.sentinel2.l1c.sentinel2_l1c.Sentinel2L1C` for the
product-facing entry point that calls these.
"""

from __future__ import annotations

import datetime
import re
import warnings
from xml.etree import ElementTree

import numpy
from rasterio.crs import CRS
from rasterio.transform import Affine

from satimg.metadata.grids import fill_nan_nearest, regular_axis
from satimg.readers.zarr_raster import ZarrRaster
from satimg.source.source import ProductHandle, Source
from satimg.source.zarr_source import ZarrSource

#: spacing of the MTD_TL.xml angle grids, metres.
ANGLE_STEP_M = 5000.0

#: Sentinel-2 L1C per-band native ground sample distance, metres -- picks the
#: ``Tile_Geocoding/Geoposition`` (and matching ``Size``) that
#: ``band_names[1]`` (the :func:`~satimg.readers.raster.merge_bands` ``match=``
#: target) was actually shot at, so the zip-native transformer/grid-shape
#: agree exactly with opening that band's own JP2.
BAND_GSD_M = {
    "B01": 60, "B02": 10, "B03": 10, "B04": 10, "B05": 20, "B06": 20,
    "B07": 20, "B08": 10, "B8A": 20, "B09": 60, "B10": 60, "B11": 20, "B12": 20,
}


def pad_band(name: str) -> str:
    """``B1`` -> ``B01``; leaves ``B8A`` / ``B10`` .. ``B12`` unchanged."""
    return re.sub(r"^B(\d)$", r"B0\1", name)


def parse_mtd(source: Source) -> dict:
    """``reflectance``/``tci`` are raster paths for GDAL
    (:meth:`~satimg.source.source.Source.raster_path`)."""
    mtd = source.find_file("MTD_MSIL1C.xml")
    if mtd is None:
        raise FileNotFoundError(f"no MTD_MSIL1C.xml under {source.name}")
    with source.open(mtd) as f:
        root = ElementTree.parse(f).getroot()

    physical, wavelengths = {}, {}
    for info in root.findall(".//Spectral_Information"):
        bid = int(info.get("bandId"))
        physical[bid] = info.get("physicalBand")
        central = info.find(".//CENTRAL")
        if central is not None:
            wavelengths[bid] = float(central.text)

    reflectance, tci = [], None
    for band_id, elem in enumerate(root.iter("IMAGE_FILE")):
        file_path = source.raster_path(elem.text + ".jp2")
        if physical.get(band_id) is None:
            tci = file_path
        else:
            reflectance.append(file_path)

    n = len(reflectance)
    band_names = [pad_band(physical[i]) for i in range(n)]
    band_wavelengths = [wavelengths.get(i, numpy.nan) for i in range(n)]

    ext = [float(v) for v in root.find(".//EXT_POS_LIST").text.split()]
    ring = [(ext[i + 1], ext[i]) for i in range(0, len(ext), 2)]
    return {
        "reflectance": reflectance,
        "band_names": band_names,
        "wavelengths": band_wavelengths,
        "tci": tci,
        "footprint": {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        },
    }


def _angle_grid(node: ElementTree.Element) -> numpy.ndarray:
    """The ``Values_List`` of a Zenith/Azimuth node as a 2-D array (``NaN`` ok)."""
    rows = node.find("Values_List").findall("VALUES")
    return numpy.array([[float(v) for v in row.text.split()] for row in rows])


def _mean_grids(grids: list[numpy.ndarray], *, circular: bool) -> numpy.ndarray:
    """NaN-aware mean of the per-detector grids; ``circular`` for azimuths. Cells
    that no detector covers (tile corners) are then nearest-filled. Every grid
    starts at the tile's top-left corner, so grids of different shapes are
    NaN-padded to the largest before averaging."""
    shape = tuple(max(g.shape[axis] for g in grids) for axis in (0, 1))
    stack = numpy.full((len(grids), *shape), numpy.nan)
    for i, g in enumerate(grids):
        stack[i, : g.shape[0], : g.shape[1]] = g
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        if not circular:
            merged = numpy.nanmean(stack, axis=0)
        else:
            rad = numpy.deg2rad(stack)
            merged = numpy.rad2deg(
                numpy.arctan2(numpy.nanmean(numpy.sin(rad), 0), numpy.nanmean(numpy.cos(rad), 0))
            ) % 360.0
    return fill_nan_nearest(merged)


def parse_tl(source: Source) -> dict:
    """Acquisition time, the sun / viewing angle grids, and the
    ``Tile_Geocoding`` CRS + per-resolution affine transform / pixel-grid
    shape (for the zip-native transformer/metadata-grid-shape, in place of
    opening a band's own JP2), all from ``MTD_TL.xml``."""
    tl = source.find_file("MTD_TL.xml")
    if tl is None:
        raise FileNotFoundError(f"no MTD_TL.xml under {source.name}")
    with source.open(tl) as f:
        root = ElementTree.parse(f).getroot()

    timestamp = datetime.datetime.strptime(
        root.find(".//SENSING_TIME").text, "%Y-%m-%dT%H:%M:%S.%fZ"
    )

    geocoding = root.find(".//Tile_Geocoding")
    crs = CRS.from_string(geocoding.find("HORIZONTAL_CS_CODE").text)
    transforms = {
        int(g.get("resolution")): Affine(
            float(g.find("XDIM").text), 0, float(g.find("ULX").text),
            0, float(g.find("YDIM").text), float(g.find("ULY").text),
        )
        for g in geocoding.findall("Geoposition")
    }
    pixel_shapes = {
        int(s.get("resolution")): (int(s.find("NROWS").text), int(s.find("NCOLS").text))
        for s in geocoding.findall("Size")
    }

    pixel_m = min(transforms)
    step_px = ANGLE_STEP_M / pixel_m

    sun = root.find(".//Sun_Angles_Grid")
    grids = {
        "sun_zenith": _angle_grid(sun.find("Zenith")),
        "sun_azimuth": _angle_grid(sun.find("Azimuth")),
    }
    view = root.findall(".//Viewing_Incidence_Angles_Grids")
    grids["view_zenith"] = _mean_grids(
        [_angle_grid(g.find("Zenith")) for g in view], circular=False
    )
    grids["view_azimuth"] = _mean_grids(
        [_angle_grid(g.find("Azimuth")) for g in view], circular=True
    )

    # each grid starts at the tile's top-left corner, 5 km apart -- but not
    # every grid has the same shape (a product that only clips a tile's edge
    # can carry viewing grids far smaller than the sun grid), so each gets
    # its own axes
    axes = {
        name: (regular_axis(grid.shape[0], step_px), regular_axis(grid.shape[1], step_px))
        for name, grid in grids.items()
    }

    mean_sun = root.find(".//Mean_Sun_Angle")
    attrs = {
        "mean_sun_zenith": float(mean_sun.find("ZENITH_ANGLE").text),
        "mean_sun_azimuth": float(mean_sun.find("AZIMUTH_ANGLE").text),
    }
    return {
        "timestamp": timestamp, "axes": axes, "grids": grids, "attrs": attrs,
        "crs": crs, "transforms": transforms, "pixel_shapes": pixel_shapes,
    }


#: full scale of the true-colour image: reflectance 0.357 is 255
_TCI_FULL_SCALE = 0.357

#: the reflectance bands as the EOPF Zarr store names them, in SAFE band order
_ZARR_BANDS = ("b01", "b02", "b03", "b04", "b05", "b06", "b07", "b08", "b8a", "b09", "b10", "b11", "b12")


def _true_colour(da):
    """The true-colour image ESA ships, computed from the three reflectance
    bands: reflectance 0..0.357 to 0..255. (The Zarr store lists a quick-look
    array but does not hold it.) Matches the shipped image to within one grey
    level -- 97% of values exactly."""
    refl = da * da.attrs["scale"] + da.attrs["offset"]
    return (refl * (255 / _TCI_FULL_SCALE) + 0.5).clip(0, 255).astype("uint8")


def read(source: ProductHandle) -> tuple[dict, dict]:
    """``(meta, tl)`` of the product in ``source``, whatever its format: what
    :func:`parse_mtd` and :func:`parse_tl` give."""
    if isinstance(source, ZarrSource):
        return read_zarr(source)
    return parse_mtd(source), parse_tl(source)


def read_zarr(source: ZarrSource) -> tuple[dict, dict]:
    """What :func:`parse_mtd` and :func:`parse_tl` give from a SAFE, taken from
    the EOPF Zarr store. ``reflectance`` / ``tci`` are
    :class:`~satimg.readers.zarr_raster.ZarrRaster` objects."""
    store = source.store
    stac = store.attrs()["stac_discovery"]
    props = stac["properties"]
    other = store.attrs()["other_metadata"]

    reflectance, transforms, pixel_shapes, axes_xy = [], {}, {}, {}
    scale = offset = None
    for name in _ZARR_BANDS:
        res = next(r for r in ("r10m", "r20m", "r60m") if store.exists(f"measurements/reflectance/{r}/{name}"))
        base = f"measurements/reflectance/{res}"
        gsd = int(res[1:-1])
        if gsd not in axes_xy:
            x, y = store.array(f"{base}/x")[:].astype("float64"), store.array(f"{base}/y")[:].astype("float64")
            axes_xy[gsd] = (x, y)
            transforms[gsd] = Affine(gsd, 0, x[0] - gsd / 2, 0, -gsd, y[0] + gsd / 2)
            pixel_shapes[gsd] = (len(y), len(x))
        x, y = axes_xy[gsd]
        array = store.array(f"{base}/{name}")
        scale, offset = array.attrs["scale_factor"], array.attrs["add_offset"]
        reflectance.append(ZarrRaster([array], x, y))

    # the true-colour image from the three 10 m bands
    x, y = axes_xy[10]
    rgb = [store.array(f"measurements/reflectance/r10m/{n}") for n in ("b04", "b03", "b02")]
    tci = ZarrRaster(rgb, x, y, render=_attach_scale(_true_colour, scale, offset))

    description = other["band_description"]
    band_names = [n.upper() for n in _ZARR_BANDS]
    wavelengths = [float(description[n[1:].upper()]["central_wavelength"]) for n in _ZARR_BANDS]
    meta = {
        "reflectance": reflectance,
        "band_names": band_names,
        "wavelengths": wavelengths,
        "tci": tci,
        "footprint": {"type": "Feature", "geometry": stac["geometry"]},
    }

    geometry = "conditions/geometry"
    sun = store.array(f"{geometry}/sun_angles")[:]
    view = store.array(f"{geometry}/viewing_incidence_angles")[:]  # band, detector, (zenith, azimuth), y, x
    grids = {"sun_zenith": sun[0], "sun_azimuth": sun[1]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        grids["view_zenith"] = fill_nan_nearest(numpy.nanmean(view[:, :, 0], axis=(0, 1)))
        rad = numpy.deg2rad(view[:, :, 1])
        grids["view_azimuth"] = fill_nan_nearest(
            numpy.rad2deg(numpy.arctan2(numpy.nanmean(numpy.sin(rad), (0, 1)), numpy.nanmean(numpy.cos(rad), (0, 1)))) % 360.0
        )
    step_px = ANGLE_STEP_M / min(transforms)
    axes = {
        name: (regular_axis(g.shape[0], step_px), regular_axis(g.shape[1], step_px)) for name, g in grids.items()
    }
    mean_sun = store.array(f"{geometry}/mean_sun_angles")[:]
    tl = {
        # the tile's own sensing time (the STAC datetime is the datatake's)
        "timestamp": datetime.datetime.fromisoformat(other["mean_sensing_time"].rstrip("Z")),
        "axes": axes, "grids": grids,
        "attrs": {"mean_sun_zenith": float(mean_sun[0]), "mean_sun_azimuth": float(mean_sun[1])},
        "crs": CRS.from_string(props["proj:code"]), "transforms": transforms, "pixel_shapes": pixel_shapes,
    }
    return meta, tl


def _attach_scale(render, scale, offset):
    """``render`` with the reflectance ``scale`` / ``offset`` set on the array
    it is given (the stacked DataArray carries no attrs of its own)."""
    def wrapped(da):
        da.attrs.update(scale=scale, offset=offset)
        return render(da)
    return wrapped


#: ``S2A_MSIL1C_<sensing>_<N baseline>_<R orbit>_<T tile>_<generation time>[.SAFE]``
_SCENE_NAME = re.compile(
    r"^(S2[A-D]_MSIL1C_\d{8}T\d{6})_N\d{4}_(R\d{3}_T[0-9A-Z]{5})_\d{8}T\d{6}(?:\.SAFE)?$"
)


def scene_key(name: str) -> str | None:
    """``name`` without the processing baseline and generation time (and
    ``.SAFE``), which change every time ESA reprocesses the scene -- or None if
    ``name`` is not a Sentinel-2 L1C product name."""
    match = _SCENE_NAME.match(name)
    return "_".join(match.groups()) if match else None
