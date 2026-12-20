"""Merging a Sentinel-1 TOPS SLC's deburst subswaths into one image, lazily."""

from __future__ import annotations

import numpy
import xarray

LIGHT_SPEED = 299_792_458.0


class SwathsDoNotMerge(ValueError):
    """The subswaths cannot share one grid (different line times, polarisations, a gap in range)."""


def layout(first_times, slant_range_times, interval: float, range_spacing: float) -> tuple[list[int], list[int]]:
    """Where each deburst subswath's top-left pixel sits in the merged image, as ``(rows, cols)`` per subswath.

    ``first_times[i]`` is the azimuth time (a ``datetime``) of subswath ``i``'s first line, ``interval``
    the line-time and ``slant_range_times[i]`` the two-way time (seconds) of its first sample, ``range_spacing`` the
    slant-range sample spacing in metres. The merged image starts at the earliest line and the nearest sample;
    each offset is the whole number of lines / samples nearest to it, so nothing is resampled and a subswath is at
    most half a line (7 m) and half a sample (1 m) from where it was imaged."""
    first = list(first_times)
    rows = [int(round((t - min(first)).total_seconds() / interval)) for t in first]
    near = min(slant_range_times)
    cols = [int(round((t - near) * LIGHT_SPEED / 2 / range_spacing)) for t in slant_range_times]
    return rows, cols


def strips(cols, widths, valid=None) -> list[tuple[int, int]]:
    """The columns ``(first, stop)`` of the merged image each subswath supplies, in the order given.

    A subswath's image is padded with invalid samples (zeros) at both ends of its range -- over a thousand at the near
    end on Sentinel-1 IW -- so two neighbours share far fewer valid samples than image samples. ``valid[i]`` is
    ``(first, stop)``, the samples of subswath ``i`` that hold data in every burst (``None``: all of them). The seam is
    the middle of the valid overlap, each side taking the samples nearer its own centre; if the valid data of two do not
    overlap it is the middle of what lies between. The subswaths' images must meet or overlap (a ``SwathsDoNotMerge``
    if there is a gap between two) and must not nest, as they do not on a TOPS product."""
    n = len(cols)
    valid = valid or [(0, w) for w in widths]
    order = sorted(range(n), key=lambda i: cols[i])
    for before, i in zip(order, order[1:]):
        if cols[i] > cols[before] + widths[before]:
            raise SwathsDoNotMerge(f"a gap of {cols[i] - cols[before] - widths[before]} samples between two subswaths")
        if cols[i] + widths[i] <= cols[before] + widths[before]:
            raise SwathsDoNotMerge("a subswath nests in another")
    seams = {}
    for before, i in zip(order, order[1:]):
        low, high = cols[i] + valid[i][0], cols[before] + valid[before][1]
        seams[i] = min(max((low + high + 1) // 2, cols[i]), cols[before] + widths[before])
    out: list[tuple[int, int]] = [(0, 0)] * n
    for rank, i in enumerate(order):
        first = seams[i] if rank > 0 else cols[i]
        stop = seams[order[rank + 1]] if rank < n - 1 else cols[i] + widths[i]
        if not first < stop:
            raise SwathsDoNotMerge("a subswath is covered by its neighbours")
        out[i] = (first, stop)
    return out


def size(rows, cols, heights, widths) -> tuple[int, int]:
    """The merged image's ``(lines, samples)``: every subswath's extent, from the earliest line and nearest sample."""
    return (
        max(r + h for r, h in zip(rows, heights, strict=True)),
        max(c + w for c, w in zip(cols, widths, strict=True)),
    )


def deswath(images, rows, cols, valid=None) -> xarray.DataArray:
    """``images`` -- one ``(band, y, x)`` deburst image per subswath -- as one continuous image: subswath ``i``'s
    first pixel is at line ``rows[i]``, sample ``cols[i]`` (see :func:`layout`), and each sample comes from the
    subswath whose seam it is in (see :func:`strips`, which takes ``valid``); a line a subswath does not cover is zero. Lazy: a
    concatenation of padded slices, so nothing is read or resampled. The phase is not aligned between subswaths
    (each has its own Doppler centroid), so the image is for amplitude and power."""
    heights = [im.sizes["y"] for im in images]
    widths = [im.sizes["x"] for im in images]
    height, _ = size(rows, cols, heights, widths)
    seams = strips(cols, widths, valid)
    pieces = []
    for i in sorted(range(len(images)), key=lambda i: cols[i]):
        first, stop = seams[i]
        piece = images[i].isel(x=slice(first - cols[i], stop - cols[i])).drop_vars(["x", "y"], errors="ignore")
        pieces.append(piece.pad(y=(rows[i], height - rows[i] - heights[i]), constant_values=0))
    out = xarray.concat(pieces, dim="x") if len(pieces) > 1 else pieces[0]
    return out.assign_coords(y=numpy.arange(height) + 0.5, x=numpy.arange(out.sizes["x"]) + 0.5)
