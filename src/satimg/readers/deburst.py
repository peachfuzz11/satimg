"""Coalescing a burst-stacked image (Sentinel-1 TOPS SLC) into one continuous one, lazily."""

from __future__ import annotations

import numpy
import xarray


def plan(starts, lines: int) -> list[tuple[int, int, int]]:
    """Which burst each line of the coalesced image comes from.

    ``starts[b]`` is burst ``b``'s first line in line-times from the first burst's start, ``lines`` the lines per
    burst; the bursts overlap in time. Output line ``k`` is the ground imaged at line-time ``k``, taken from the
    burst whose middle is nearest in time -- the burst where the data is best, the same rule as
    :class:`~satimg.transform.burst_transformer.BurstTransformer` -- at the burst's line nearest ``k``. Each burst
    contributes one run of lines, so the result is ``(burst, first output line, count)`` per burst that
    contributes, in order; its first source line is ``round(k - starts[burst])`` for ``k`` the first output line."""
    starts = numpy.asarray(starts, dtype=float)
    height = int(round(starts[-1])) + int(lines)
    middles = starts + (lines - 1) / 2
    burst = numpy.abs(numpy.arange(height)[:, None] - middles[None, :]).argmin(axis=1)
    runs = []
    for b in range(len(starts)):
        rows = numpy.flatnonzero(burst == b)
        if len(rows):
            runs.append((b, int(rows[0]), len(rows)))
    return runs


def height(starts, lines: int) -> int:
    """The coalesced image's lines: line-times from the first burst's start to the last burst's end."""
    return int(round(float(starts[-1]))) + int(lines)


def deburst(stacked: xarray.DataArray, starts, lines: int) -> xarray.DataArray:
    """``stacked`` -- a ``(band, y, x)`` image of bursts of ``lines`` lines stacked one after another, their
    overlap kept -- as one continuous image: line ``k`` is at line-time ``k`` from the first burst's start, each
    line from the burst nearest it (see :func:`plan`). Lazy: the result is a concatenation of slices of ``stacked``,
    dask-chunked as it is; nothing is read or resampled, a line is at most half a line-time from its true time.
    The bursts' zero edge lines fall in the overlap, where the neighbouring burst is nearer, so they drop out."""
    pieces = []
    for b, first, count in plan(starts, lines):
        top = b * lines + int(numpy.clip(round(first - float(starts[b])), 0, lines - 1))
        pieces.append(stacked.isel(y=slice(top, top + count)))
    out = xarray.concat(pieces, dim="y") if len(pieces) > 1 else pieces[0]
    return out.assign_coords(y=numpy.arange(out.sizes["y"]) + 0.5)
