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

import numpy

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
from satimg.transform.stack_transformer import StackTransformer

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
    first-line ``burst_times``, the ``interval`` between lines (seconds) and the ``slant_range_time`` of the first
    sample (two-way, seconds); ``valid`` the ``(first, stop)`` samples that hold data in every burst."""
    with source.open(relpath) as f:
        root = ElementTree.parse(f).getroot()
    return {
        "lines": int(root.findtext(".//swathTiming/linesPerBurst")),
        "interval": float(root.findtext(".//imageInformation/azimuthTimeInterval")),
        "slant_range_time": float(root.findtext(".//imageInformation/slantRangeTime")),
        "valid": _valid_samples(root),
        "burst_times": [
            datetime.datetime.fromisoformat(b.findtext("azimuthTime"))
            for b in root.findall(".//swathTiming/burstList/burst")
        ],
    }


def _valid_samples(root) -> tuple[int, int]:
    """The samples every burst has data in: each burst's ``firstValidSample`` / ``lastValidSample`` is a list, one per line
    (-1 for a line with no data)."""
    firsts, lasts = [], []
    for burst in root.findall(".//swathTiming/burstList/burst"):
        firsts += [v for v in map(int, burst.findtext("firstValidSample").split()) if v >= 0]
        lasts += [v for v in map(int, burst.findtext("lastValidSample").split()) if v >= 0]
    return max(firsts), min(lasts) + 1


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


def line_time_fields(points: list[dict], timing: dict) -> dict:
    """:func:`build_fields` for the coalesced image: the grid on its rows, which are line-times. The points of one
    geolocation grid line have times a tenth of a line apart (the grid is on image lines, not on times), and a grid
    with a row for each of them is nearly all holes, so a grid line's row is the mean of its points' times."""
    timed = _line_times(points, timing)
    times: dict[int, list[float]] = {}
    for p, q in zip(points, timed, strict=True):
        times.setdefault(p["row"], []).append(q["row"])
    mean = {line: sum(t) / len(t) for line, t in times.items()}
    return build_fields([{**q, "row": mean[p["row"]]} for p, q in zip(points, timed, strict=True)])


def mosaic_points(swath_points, timings, rows, cols, seams) -> list[dict]:
    """The geolocation grid points of every subswath, placed in the merged (deburst, de-swathed) image: ``row`` in line-times
    from the first burst of the first subswath to start (``rows[i]`` the whole lines subswath ``i`` is below it) and ``col``
    the sample (``cols[i]`` the samples it is out in range). Only the points on the samples a subswath supplies
    (``seams``, see :func:`satimg.readers.deswath.strips`) are kept, so no two are on the same ground."""
    out = []
    for points, timing, row0, col0, (first, stop) in zip(swath_points, timings, rows, cols, seams, strict=True):
        last = stop == max(s for _, s in seams)
        for p in _line_times(points, timing):
            col = p["col"] + col0
            if first <= col < stop or (last and col == stop):
                out.append({**p, "row": p["row"] + row0, "col": col})
    return out


def _bilinear(rows, cols, grid, row, col) -> float:
    along = numpy.array([numpy.interp(col, cols, line) for line in grid])
    return float(numpy.interp(row, rows, along))


def mosaic_fields(swath_fields, rows, cols, seams) -> dict:
    """The subswaths' ``build_fields`` grids (on their own deburst lines and samples) as one grid on the merged image: its
    lines are every subswath's grid lines, its samples every subswath's grid samples that it supplies plus the ends of
    each strip, and a cell is the supplying subswath's own grid interpolated there."""
    names = list(swath_fields[0])
    grid_rows = sorted({float(r) + r0 for f, r0 in zip(swath_fields, rows, strict=True) for r in f[names[0]][0]})
    # each strip's own first and last sample are nodes too, so a cell near a seam is interpolated within its own swath
    # and not towards the next swath's node
    grid_cols = sorted(
        {float(c) for first, stop in seams for c in (first, stop - 1)}
        | {
            float(c) + c0
            for f, c0, (first, stop) in zip(swath_fields, cols, seams, strict=True)
            for c in f[names[0]][1]
            if first <= c + c0 < stop
        }
    )
    values = {name: numpy.empty((len(grid_rows), len(grid_cols))) for name in names}
    for j, col in enumerate(grid_cols):
        i = next(i for i, (first, stop) in enumerate(seams) if first <= col < stop or col == stop == max(s for _, s in seams))
        for name in names:
            r, c, v, _ = swath_fields[i][name]
            for k, row in enumerate(grid_rows):
                values[name][k, j] = _bilinear(r, c, v, row - rows[i], col - cols[i])
    return {name: (grid_rows, grid_cols, values[name], swath_fields[0][name][3]) for name in names}


def build_mosaic_transformer(points: list[dict]):
    """:func:`build_transformer` for :func:`mosaic_points`: a plain grid, the rows already times."""
    return _build_transformer(points)


def build_mosaic_sea_level_transformer(points: list[dict], range_pixel_spacing: float):
    """:func:`build_sea_level_transformer` for :func:`mosaic_points`."""
    return _build_sea_level_transformer(points, range_pixel_spacing, ground_range=False)


def stack_fields(swath_fields, offsets, heights, widths) -> dict:
    """The subswaths' ``build_fields`` grids as one grid on the image that stacks them down it (subswath ``i`` from line
    ``offsets[i]``): every subswath's grid lines, with its first and last line too so a cell is interpolated within its
    own subswath, every subswath's grid samples, and a cell is its subswath's own grid there (held at its edge beyond it)."""
    names = list(swath_fields[0])
    owner, grid_rows = [], []
    for i, (fields, off, h) in enumerate(zip(swath_fields, offsets, heights, strict=True)):
        for r in sorted({0.0, h - 1.0} | {float(r) for r in fields[names[0]][0]}):
            owner.append(i)
            grid_rows.append(r + off)
    grid_cols = sorted({float(c) for fields in swath_fields for c in fields[names[0]][1]} | {float(w) - 1 for w in widths})
    values = {name: numpy.empty((len(grid_rows), len(grid_cols))) for name in names}
    for k, (i, row) in enumerate(zip(owner, grid_rows, strict=True)):
        for name in names:
            r, c, v, _ = swath_fields[i][name]
            for j, col in enumerate(grid_cols):
                values[name][k, j] = _bilinear(r, c, v, row - offsets[i], col)
    return {name: (grid_rows, grid_cols, values[name], swath_fields[0][name][3]) for name in names}


def build_stack_transformer(parts: list, offsets, heights, widths) -> StackTransformer:
    """The subswaths' transformers (each in its own image) as one for the image that stacks them."""
    return StackTransformer(parts, offsets, heights, widths)
