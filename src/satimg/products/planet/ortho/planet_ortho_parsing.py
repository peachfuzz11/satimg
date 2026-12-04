"""Parsing a Planet open-data ortho scene folder.

Planet's Crisis Response Program publishes imagery of disasters -- before
and after -- as a STAC catalogue on Source Cooperative
(``data.source.coop/planet/disasterdata``): PlanetScope (~3 m), SkySat and
Pelican (~0.5 m) scenes, orthorectified onto a north-up UTM grid. Each scene
is one STAC item named for it (``20261124_155042_89_300a``: date, time,
hundredths of a second, satellite; a SkySat scene or collect
``20260626_123541_ssc5_u0001``) with cloud-optimised GeoTIFF assets that
share one grid:

* ``visual`` -- true colour, ``uint8`` RGB plus an alpha band;
* the analytic image -- ``pansharpened`` (SkySat, Pelican), ``analytic_sr``
  (PlanetScope surface reflectance) or ``analytic``: ``uint16``, every band;
* ``udm2`` -- the usable-data mask (clear, snow, shadow, haze, cloud, ...);
* ``thumbnail`` -- a PNG quick-look.

A product folder, as
:class:`~satimg.products.planet.ortho.planet_ortho_connector.PlanetOrthoConnector`
writes it, is ``<scene id>/`` holding the item itself (``<scene id>.json``)
and the assets downloaded, under their own file names.
"""

from __future__ import annotations

import re

import rasterio

from satimg.readers import stac_item
from satimg.source.source import Source

#: the scene id: a PlanetScope / Pelican scene, or a SkySat scene / collect
NAME = re.compile(r"^\d{8}_\d{6}(?:_\d{2})?_[0-9a-f]{4}$|^\d{8}_\d{6}_ssc\d+(?:d\d+)?_u?\d{4}$")

#: the analytic assets, the first one present is ``raw``
ANALYTIC = ("pansharpened", "analytic_sr", "analytic_8b_sr", "analytic", "analytic_8b")

#: band names by band count, for an analytic image whose bands carry no
#: description (Planet's band order)
BAND_NAMES = {
    3: ("blue", "green", "red"),
    4: ("blue", "green", "red", "nir"),
    8: ("coastal_blue", "blue", "green_i", "green", "yellow", "red", "rededge", "nir"),
}

#: the catalogue's licence (its items carry none)
LICENSE = "CC-BY-NC-4.0"

#: the item properties kept in ``attrs`` beside :data:`~satimg.readers.stac_item.COMMON_ATTRS`
EXTRA_ATTRS = {
    "item_type": "pl:item_type",
    "quality_category": "pl:quality_category",
    "strip_id": "pl:strip_id",
    "pixel_resolution": "pl:pixel_resolution",
}


def scene_id(source: Source) -> str:
    if NAME.match(source.name) is None:
        raise ValueError(f"not a Planet ortho scene: {source.name}")
    return source.name


def band_names(path: str) -> tuple[str, ...]:
    """The analytic image's band names: its own band descriptions (a
    Pelican's ``blue ... nir_narrow``), else :data:`BAND_NAMES` by count, else
    ``b1``, ``b2``, ..."""
    with rasterio.open(path) as src:
        descriptions, count = src.descriptions, src.count
    if all(descriptions):
        return tuple(descriptions)
    return BAND_NAMES.get(count, tuple(f"b{i}" for i in range(1, count + 1)))


def _phase(collection: str | None) -> str | None:
    """``"pre"`` / ``"post"`` from a collection named
    ``post-event-pelican-2026-11-24``, else ``None``."""
    m = re.match(r"^(pre|post)-event", collection or "")
    return m.group(1) if m else None


def read_metadata(source: Source) -> dict:
    """``{"timestamp", "footprint", "attrs", "visual", "analytic",
    "thumbnail"}`` from the item: ``visual`` / ``analytic`` / ``thumbnail``
    the files' relpaths (``analytic`` and ``thumbnail`` ``None`` if not
    downloaded), ``attrs`` its properties under satimg's names plus
    ``phase`` (``"pre"`` / ``"post"`` the event) and ``raw_asset``, the
    asset ``raw`` is read from."""
    name = scene_id(source)
    relpath = f"{name}.json"
    if not source.exists(relpath):
        raise FileNotFoundError(f"no {relpath} (the STAC item) under {source.name}")
    item = stac_item.read_item(source, relpath)
    files = stac_item.asset_files(source, item)
    if "visual" not in files:
        raise FileNotFoundError(f"no visual image ({name}_visual.tif) under {source.name}")
    analytic = next((key for key in ANALYTIC if key in files), None)
    props = item["properties"]
    attrs = stac_item.common_attrs(item)
    attrs["license"] = attrs["license"] or LICENSE
    attrs.update({name: props.get(key) for name, key in EXTRA_ATTRS.items()})
    attrs["phase"] = _phase(item.get("collection"))
    attrs["raw_asset"] = analytic or "visual"
    return {
        "timestamp": stac_item.timestamp(item),
        "footprint": stac_item.footprint(item),
        "attrs": attrs,
        "visual": files["visual"],
        "analytic": files.get(analytic),
        "thumbnail": files.get("thumbnail"),
    }
