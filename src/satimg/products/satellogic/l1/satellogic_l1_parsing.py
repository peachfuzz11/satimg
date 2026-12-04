"""Parsing a Satellogic EarthView L1 tile folder.

Satellogic's EarthView dataset (public ``satellogic-earthview`` bucket on
AWS) is 1 m imagery from its NewSat constellation, cut into 384 x 384 m
tiles on a north-up UTM grid, each one STAC item named for it --
``20220701_191118_SN27_11N_302226_4501997``: date, time, satellite, UTM zone
and the tile's top-left corner (easting, northing; metres) -- with

* ``<id>_TOA.tif`` -- top-of-atmosphere reflectance, ``uint16``, red /
  green / blue / near-infrared;
* ``<id>_VISUAL.tif`` -- true colour, ``uint8`` RGB;
* ``<id>_thumbnail.png`` / ``<id>_preview.png`` -- quick-looks;
* ``<id>_metadata.json`` -- the STAC item itself.

The bucket keeps each kind of file in its own tree; a product folder, as
:class:`~satimg.products.satellogic.l1.satellogic_l1_connector.SatellogicL1Connector`
writes it, is ``<id>/`` holding them together.
"""

from __future__ import annotations

import functools
import re

import shapely.geometry
from pyproj import Transformer

from satimg.readers import stac_item
from satimg.source.source import Source

#: the tile id: the folder name, and every file name's stem
NAME = re.compile(
    r"^(?P<date>\d{8})_(?P<time>\d{6})_SN(?P<satellite>\d+)_(?P<zone>\d{2})(?P<hemisphere>[NS])"
    r"_(?P<easting>\d+)_(?P<northing>\d+)"
)

#: a tile's side, metres
TILE_M = 384

#: the TOA image's bands
BANDS = ("red", "green", "blue", "nir")

#: the item properties kept in ``attrs`` beside :data:`~satimg.readers.stac_item.COMMON_ATTRS`
EXTRA_ATTRS = {
    "product_name": "satl:product_name",
    "altitude_km": "satl:altitude",
    "grid_code": "grid:code",
}


def tile_id(source: Source) -> str:
    m = NAME.match(source.name)
    if m is None:
        raise ValueError(f"not a Satellogic L1 tile: {source.name}")
    return m.group(0)


@functools.cache
def _to_lonlat(zone: int, south: bool) -> Transformer:
    return Transformer.from_crs(32700 + zone if south else 32600 + zone, 4326, always_xy=True)


def footprint_from_name(name: str, margin: float = TILE_M) -> shapely.geometry.Polygon | None:
    """The tile ``name`` (an id, or a file name starting with one) covers, as
    a lon/lat polygon grown by ``margin`` metres on every side -- from its
    UTM zone and corner alone, no file read. ``None`` if ``name`` is not a
    tile's."""
    m = NAME.match(name)
    if m is None:
        return None
    x, y = int(m["easting"]), int(m["northing"])
    corners = [
        (x - margin, y + margin), (x + TILE_M + margin, y + margin),
        (x + TILE_M + margin, y - TILE_M - margin), (x - margin, y - TILE_M - margin),
    ]
    lons, lats = _to_lonlat(int(m["zone"]), m["hemisphere"] == "S").transform(*zip(*corners))
    return shapely.geometry.Polygon(zip(lons, lats))


def read_metadata(source: Source) -> dict:
    """``{"timestamp", "footprint", "attrs", "toa", "visual", "thumbnail"}``
    from the item: ``toa`` / ``visual`` / ``thumbnail`` the files' relpaths
    (the thumbnail -- or else the preview -- ``None`` if neither is there),
    ``attrs`` its properties under satimg's names."""
    name = tile_id(source)
    relpath = f"{name}_metadata.json"
    if not source.exists(relpath):
        raise FileNotFoundError(f"no {relpath} (the STAC item) under {source.name}")
    item = stac_item.read_item(source, relpath)
    files = stac_item.asset_files(source, item)
    for key, suffix in (("analytic", "_TOA.tif"), ("visual", "_VISUAL.tif")):
        if key not in files:
            raise FileNotFoundError(f"no {name}{suffix} under {source.name}")
    props = item["properties"]
    attrs = {**stac_item.common_attrs(item), **{name: props.get(key) for name, key in EXTRA_ATTRS.items()}}
    return {
        "timestamp": stac_item.timestamp(item),
        "footprint": stac_item.footprint(item),
        "attrs": attrs,
        "toa": files["analytic"],
        "visual": files["visual"],
        "thumbnail": files.get("thumbnail", files.get("preview")),
    }
