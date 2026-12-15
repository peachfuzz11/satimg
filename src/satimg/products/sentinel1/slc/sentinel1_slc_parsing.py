"""Sentinel-1 SLC SAFE parsing: which swaths and polarisations the product
holds, and each swath's annotation.

The manifest, the orbit and the geolocation grid are read as for the GRD
(:mod:`satimg.products.sentinel1.grd.sentinel1_grd_parsing`, whose
functions are re-exported here); a SLC's annotation XML is per swath and
polarisation, and its geolocation grid is in that swath's own (burst-stacked)
line / sample coordinates. Pure functions taking a
:class:`~satimg.source.source.Source`; see
:class:`~satimg.products.sentinel1.slc.sentinel1_slc.Sentinel1SLC` for the
product-facing entry points.
"""

from __future__ import annotations

import re
from xml.etree import ElementTree

from satimg.products.sentinel1.grd.sentinel1_grd_parsing import (  # noqa: F401  (shared, re-exported)
    GEOLOC_FIELDS,
    POL_ORDER,
    build_fields,
    build_sea_level_transformer,
    build_transformer,
    read_geolocation,
    read_manifest,
    scene_key,
)
from satimg.source.source import Source

#: ``s1a-iw1-slc-vv-<start>-<stop>-<orbit>-<datatake>-<swath number>.tiff`` (or ``.xml``)
_FILE = re.compile(r"^s1[a-d]-(?P<swath>iw[1-3]|ew[1-5]|s[1-6])-slc-(?P<pol>vv|vh|hh|hv)-.*\.(?P<ext>tiff|xml)$")


def swath_files(source: Source) -> dict[str, dict[str, dict[str, str]]]:
    """``{swath: {polarisation: {"measurement": path, "annotation": path}}}``
    -- swaths named ``IW1``, ``EW3``, ..., polarisations in lower case and
    in co-pol-first order, paths relative to the product's root."""
    found: dict[str, dict[str, dict[str, str]]] = {}
    for folder, kind, ext in (("measurement", "measurement", "tiff"), ("annotation", "annotation", "xml")):
        for name in sorted(source.listdir(folder)):
            m = _FILE.match(name)
            if m and m["ext"] == ext:
                found.setdefault(m["swath"].upper(), {}).setdefault(m["pol"], {})[kind] = f"{folder}/{name}"
    swaths = {
        swath: {pol: files[pol] for pol in sorted(files, key=POL_ORDER.get) if len(files[pol]) == 2}
        for swath, files in sorted(found.items())
    }
    swaths = {swath: files for swath, files in swaths.items() if files}
    if not swaths:
        raise FileNotFoundError(f"no SLC measurement and annotation under {source.name}")
    return swaths


def read_bursts(source: Source, relpath: str) -> dict:
    """A swath annotation's burst layout: the lines in each burst and how many
    bursts the swath's lines are stacked from."""
    with source.open(relpath) as f:
        root = ElementTree.parse(f).getroot()
    return {
        "lines_per_burst": int(root.findtext(".//swathTiming/linesPerBurst")),
        "burst_count": len(root.findall(".//swathTiming/burstList/burst")),
    }
