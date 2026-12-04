"""Reading a STAC item saved beside the files it describes -- what the
open-data optical products (Vantor, Planet, Satellogic) carry as their
metadata: the acquisition time, footprint and imaging geometry, and which
of the item's assets were downloaded."""

from __future__ import annotations

import datetime
import json
import posixpath
import re

from satimg.source.source import Source

#: STAC properties -> attrs name, every product's (the first key present wins)
COMMON_ATTRS = {
    "platform": ("platform", "vehicle_name"),
    "constellation": ("constellation",),
    "gsd": ("gsd", "pan_gsd"),
    "off_nadir": ("view:off_nadir",),
    "view_azimuth": ("view:azimuth",),
    "sun_azimuth": ("view:sun_azimuth",),
    "sun_elevation": ("view:sun_elevation",),
    "cloud_cover": ("eo:cloud_cover",),
    "license": ("license",),
}

#: fractional seconds beyond microseconds (Vantor's are nanoseconds)
_EXTRA_DIGITS = re.compile(r"(\.\d{6})\d+")


def read_item(source: Source, relpath: str) -> dict:
    """The STAC item (a GeoJSON Feature) at ``relpath``."""
    with source.open(relpath) as f:
        return json.load(f)


def timestamp(item: dict) -> datetime.datetime:
    """The item's ``datetime`` as a naive UTC datetime."""
    text = _EXTRA_DIGITS.sub(r"\1", item["properties"]["datetime"].replace("Z", "+00:00"))
    t = datetime.datetime.fromisoformat(text)
    if t.tzinfo is not None:
        t = t.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return t


def footprint(item: dict) -> dict:
    """The item's geometry as a GeoJSON Feature."""
    return {"type": "Feature", "geometry": item["geometry"]}


def common_attrs(item: dict) -> dict:
    """:data:`COMMON_ATTRS` from the item's properties (the licence also
    from the item itself), ``None`` where it has none; angles in degrees,
    ``gsd`` in metres, ``cloud_cover`` in percent."""
    props = {**{"license": item.get("license")}, **item["properties"]}
    return {
        name: next((props[k] for k in keys if props.get(k) is not None), None)
        for name, keys in COMMON_ATTRS.items()
    }


def asset_files(source: Source, item: dict) -> dict[str, str]:
    """``{asset key: relpath}`` for every asset of the item whose file is in
    ``source`` -- found by the file name of its ``href``, so a folder with
    only some of the assets downloaded lists those."""
    files = {}
    for key, asset in item.get("assets", {}).items():
        name = posixpath.basename(asset.get("href", ""))
        if name and source.exists(name):
            files[key] = name
    return files
