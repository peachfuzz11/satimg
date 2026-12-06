"""Parsing a Vantor (formerly Maxar) open-data visual product folder.

Vantor's Open Data Program publishes imagery of disasters -- before and
after -- from its WorldView, GeoEye and Legion satellites as one STAC
collection per event in the public ``vantor-opendata`` bucket. Each image is
one STAC item for one whole strip: ``<collect id>.tif``, a true-colour
``uint8`` RGB cloud-optimised GeoTIFF on an EPSG:4326 grid at about 0.3-0.5 m
(pan-sharpened), and ``<collect id>.jpg``, its quick-look. A product folder,
as :class:`~satimg.products.vantor.visual.vantor_visual_connector.VantorVisualConnector`
writes it, is ``<collect id>/`` holding both and the item itself,
``<collect id>.json``.

Maxar's catalogue, the same program's from before the rename, cuts the
images into 5 km UTM tiles instead: a tile's folder, as
:class:`~satimg.products.vantor.visual.maxar_visual_connector.MaxarVisualConnector`
writes it, is ``<collect id>-<quadkey>/`` holding ``<collect id>-<quadkey>.json``
and ``<collect id>-visual.tif`` (no quick-look).
"""

from __future__ import annotations

import re

import pyproj
import shapely.geometry

from satimg.readers import stac_item
from satimg.source.source import Source

#: the product's name: the folder (or ``.tif``) name -- a strip's collect id,
#: or for a Maxar tile the collect id and the tile's quadkey
NAME = re.compile(r"^[0-9A-F]{16}(-[0-3]{12})?")

#: Maxar's ARD tile grid, per UTM zone: a quadtree of 5 km tiles, 4096 a side
#: at its 12-digit quadkeys, centred on the zone's central meridian and the
#: equator (northings signed: UTM's false northing left out), each tile
#: overlapping its neighbours by :data:`TILE_OVERLAP_M`
TILE_M = 5_000
TILE_OVERLAP_M = 156.25
GRID_LEFT_M = 500_000 - 2_048 * TILE_M
GRID_TOP_M = 2_048 * TILE_M

#: the item properties kept in ``attrs`` beside :data:`~satimg.readers.stac_item.COMMON_ATTRS`
EXTRA_ATTRS = {
    "title": "title",
    "phase": "phase",  # "pre" / "post" (the event)
    "pan_gsd": "pan_gsd",
    "multispectral_gsd": "multispectral_gsd",
    "scan_direction": "scan_direction",
}


def tile_footprint(zone: int, quadkey: str, margin: float = 10.0) -> shapely.geometry.Polygon:
    """The Maxar ARD tile at ``quadkey`` in UTM ``zone``, overlap included,
    as a lon/lat polygon grown by ``margin`` metres on every side -- its
    corners projected, so the margin also covers its edges' slight bend in
    lon/lat (under a metre)."""
    col = row = 0
    for digit in map(int, quadkey):
        col, row = col * 2 + (digit & 1), row * 2 + (digit >> 1)
    grow = TILE_OVERLAP_M + margin
    left = GRID_LEFT_M + col * TILE_M - grow
    top = GRID_TOP_M - row * TILE_M + grow
    right, bottom = left + TILE_M + 2 * grow, top - TILE_M - 2 * grow
    to_lonlat = pyproj.Transformer.from_crs(32600 + zone, 4326, always_xy=True)
    lons, lats = to_lonlat.transform([left, right, right, left], [top, top, bottom, bottom])
    return shapely.geometry.Polygon(zip(lons, lats))


def collect_id(source: Source) -> str:
    m = NAME.match(source.name)
    if m is None:
        raise ValueError(f"not a Vantor or Maxar visual product: {source.name}")
    return m.group(0)


def read_metadata(source: Source) -> dict:
    """``{"timestamp", "footprint", "attrs", "visual", "thumbnail"}`` from
    the item: ``visual`` / ``thumbnail`` the files' relpaths (the thumbnail
    ``None`` if absent), ``attrs`` the item's properties under satimg's names
    plus ``event``, the collection (``"Tibet-Earthquake-Oct-2026"``)."""
    name = collect_id(source)
    relpath = f"{name}.json"
    if not source.exists(relpath):
        raise FileNotFoundError(f"no {relpath} (the STAC item) under {source.name}")
    item = stac_item.read_item(source, relpath)
    files = stac_item.asset_files(source, item)
    if "visual" not in files:
        raise FileNotFoundError(f"no visual image ({name}.tif) under {source.name}")
    props = item["properties"]
    attrs = {
        **stac_item.common_attrs(item),
        "event": item.get("collection"),
        **{name: props.get(key) for name, key in EXTRA_ATTRS.items()},
    }
    # Vantor's own names for two standard properties
    attrs["platform"] = attrs["platform"] or props.get("vehicle_name")
    attrs["gsd"] = attrs["gsd"] or props.get("pan_gsd")
    return {
        "timestamp": stac_item.timestamp(item),
        "footprint": stac_item.footprint(item),
        "attrs": attrs,
        "visual": files["visual"],
        "thumbnail": files.get("thumbnail"),
    }
