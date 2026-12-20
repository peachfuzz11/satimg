"""A raster held in Zarr arrays, standing where a GDAL path would.

A :class:`~satimg.source.zarr_source.ZarrSource` hands these out from
``raster_path``, and :func:`~satimg.readers.raster.open_band` /
:func:`~satimg.readers.raster.overview_factors` accept them next to path
strings -- so the readers that merge bands and render views need not know where
the pixels come from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import dask.array
import numpy
import xarray

from satimg.source.zarr_store import ZarrArray

#: Zarr stores here carry no overview pyramid; a decimated view reads every
#: chunk and keeps each ``factor``-th pixel (what GDAL does for a raster
#: without overviews). These are the factors offered.
OVERVIEWS = (2, 4, 8, 16, 32)


@dataclass(frozen=True, eq=False)
class ZarrRaster:
    """``arrays`` are 2-D ``(y, x)`` arrays on one grid, one per band; ``x`` /
    ``y`` the pixel-centre coordinates (None: pixel indices + 0.5, like a
    raster without georeferencing). ``render``, if given, turns the stacked
    ``(band, y, x)`` array into the raster served (e.g. a true-colour image
    computed from reflectances)."""

    arrays: Sequence[ZarrArray]
    x: numpy.ndarray | None = None
    y: numpy.ndarray | None = None
    render: Callable[[xarray.DataArray], xarray.DataArray] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.arrays[0].shape


def open_zarr_band(raster: ZarrRaster, overview: int = 1) -> xarray.DataArray:
    """``raster`` as a lazy ``(band, y, x)`` array, every ``overview``-th
    pixel (a ``ValueError`` for a factor it does not offer)."""
    if overview != 1 and overview not in OVERVIEWS:
        raise ValueError(f"no {overview}x overview, only {list(OVERVIEWS)}")
    height, width = raster.shape
    stack = dask.array.stack(
        [dask.array.from_array(a, chunks=a.chunks, name=False)[::overview, ::overview] for a in raster.arrays]
    )
    xs = raster.x if raster.x is not None else numpy.arange(width) + 0.5
    ys = raster.y if raster.y is not None else numpy.arange(height) + 0.5
    da = xarray.DataArray(
        stack,
        dims=("band", "y", "x"),
        coords={"band": numpy.arange(1, len(raster.arrays) + 1), "y": ys[::overview], "x": xs[::overview]},
    )
    return raster.render(da) if raster.render else da
