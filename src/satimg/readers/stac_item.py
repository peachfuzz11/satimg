"""Reading a STAC item saved beside the files it describes: the
acquisition time, footprint and the standard scene properties, and which of
the item's assets are present."""

from __future__ import annotations

import datetime
import json
import posixpath
import re

from satimg.source.source import Source

#: standard STAC properties (core, ``view``, ``eo``) -> attrs name
COMMON_ATTRS = {
    "platform": "platform",
    "constellation": "constellation",
    "gsd": "gsd",
    "off_nadir": "view:off_nadir",
    "view_azimuth": "view:azimuth",
    "sun_azimuth": "view:sun_azimuth",
    "sun_elevation": "view:sun_elevation",
    "cloud_cover": "eo:cloud_cover",
    "license": "license",
}

#: fractional seconds beyond microseconds, which ``datetime`` cannot hold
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
    props = {"license": item.get("license"), **item["properties"]}
    return {name: props.get(key) for name, key in COMMON_ATTRS.items()}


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
