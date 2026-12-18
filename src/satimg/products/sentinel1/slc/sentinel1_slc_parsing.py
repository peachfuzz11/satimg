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

import datetime
import re
from xml.etree import ElementTree

from satimg.products.sentinel1.grd.sentinel1_grd_parsing import (  # noqa: F401  (shared, re-exported)
    GEOLOC_FIELDS,
    POL_ORDER,
    build_fields,
    read_geolocation,
    read_manifest,
    scene_key,
)
from satimg.products.sentinel1.grd.sentinel1_grd_parsing import build_sea_level_transformer as _build_sea_level_transformer
from satimg.products.sentinel1.grd.sentinel1_grd_parsing import build_transformer as _build_transformer
from satimg.source.source import Source
from satimg.transform.burst_transformer import BurstTransformer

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


def read_timing(source: Source, relpath: str) -> dict:
    """A swath annotation's burst layout: ``lines`` per burst, each burst's
    first-line ``burst_times`` and the ``interval`` between lines (seconds)."""
    with source.open(relpath) as f:
        root = ElementTree.parse(f).getroot()
    return {
        "lines": int(root.findtext(".//swathTiming/linesPerBurst")),
        "interval": float(root.findtext(".//imageInformation/azimuthTimeInterval")),
        "burst_times": [
            datetime.datetime.fromisoformat(b.findtext("azimuthTime"))
            for b in root.findall(".//swathTiming/burstList/burst")
        ],
    }


def _line_times(points: list[dict], timing: dict) -> list[dict]:
    """``points`` with each ``row`` in azimuth time -- line-times from the first
    burst's start -- instead of image lines."""
    t0, dt = timing["burst_times"][0], timing["interval"]
    return [
        {**p, "row": (datetime.datetime.fromisoformat(p["azimuth_time"]) - t0).total_seconds() / dt}
        for p in points
    ]


def _burst_starts(timing: dict) -> list[float]:
    t0, dt = timing["burst_times"][0], timing["interval"]
    return [(t - t0).total_seconds() / dt for t in timing["burst_times"]]


def build_transformer(points: list[dict], timing: dict, deburst: bool = False):
    """The geolocation grid as the product ships it (each point at its own
    ``height``), placed in the image: the burst-stacked one, or with ``deburst`` the coalesced one, where a line's
    row is its line-time and the grid is a plain
    :class:`~satimg.transform.gcp_transformer.GCPTransformer`."""
    timed = _build_transformer(_line_times(points, timing))
    return timed if deburst else BurstTransformer(timed, _burst_starts(timing), timing["lines"])


def build_sea_level_transformer(points: list[dict], range_pixel_spacing: float, timing: dict, deburst: bool = False):
    """For a target on the sea surface (see
    :func:`~satimg.products.sentinel1.grd.sentinel1_grd_parsing.build_sea_level_transformer`),
    the slant-range layover moving each point's sample. ``deburst`` as in :func:`build_transformer`."""
    timed = _build_sea_level_transformer(_line_times(points, timing), range_pixel_spacing, ground_range=False)
    return timed if deburst else BurstTransformer(timed, _burst_starts(timing), timing["lines"])


def burst_starts(timing: dict) -> list[float]:
    """Each burst's first line in line-times from the first burst's start."""
    return _burst_starts(timing)


def line_time_points(points: list[dict], timing: dict) -> list[dict]:
    """The grid ``points`` with each ``row`` in line-times from the first burst's start: the rows of the coalesced
    image."""
    return _line_times(points, timing)
