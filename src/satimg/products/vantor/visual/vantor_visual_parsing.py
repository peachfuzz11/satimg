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
"""

from __future__ import annotations

import re

from satimg.readers import stac_item
from satimg.source.source import Source

#: the collect id: the folder (or ``.tif``) name
NAME = re.compile(r"^[0-9A-F]{16}")

#: the item properties kept in ``attrs`` beside :data:`~satimg.readers.stac_item.COMMON_ATTRS`
EXTRA_ATTRS = {
    "title": "title",
    "phase": "phase",  # "pre" / "post" (the event)
    "pan_gsd": "pan_gsd",
    "multispectral_gsd": "multispectral_gsd",
    "scan_direction": "scan_direction",
}


def collect_id(source: Source) -> str:
    m = NAME.match(source.name)
    if m is None:
        raise ValueError(f"not a Vantor visual product: {source.name}")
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
