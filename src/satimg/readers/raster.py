"""Lazy GDAL raster reads: single bands and band stacks, dask-chunked."""

from __future__ import annotations

from typing import Iterable

import rasterio
import rioxarray
import xarray

from satimg.readers.zarr_raster import OVERVIEWS, ZarrRaster, open_zarr_band
from satimg.tiling import as_band_yx, label_bands


def keep_open(view: xarray.DataArray, source: xarray.DataArray) -> xarray.DataArray:
    """Carry ``source``'s ``_close`` onto ``view`` and return it.

    ``transpose`` / ``assign_coords`` / ``astype`` / ``chunk`` each return a
    fresh DataArray without the ``_close`` hook, and a held reference to any of
    them keeps the raster open past a garbage collection -- so a product's final
    ``raw`` / ``visual`` would not shut its rasters on ``close()`` without this.
    """
    view.set_close(source._close)
    return view


def open_band(path: str, overview: int = 1) -> xarray.DataArray:
    """``path`` -- a GDAL path, or a :class:`~satimg.readers.zarr_raster.ZarrRaster`
    -- opened lazily at full resolution, or at its own ``overview``-times
    decimated overview level (a ``ValueError`` if it has none)."""
    if isinstance(path, ZarrRaster):
        return open_zarr_band(path, overview)
    if overview == 1:
        return rioxarray.open_rasterio(path)
    with rasterio.open(path) as src:
        factors = src.overviews(1)
    if overview not in factors:
        raise ValueError(f"{path} has no {overview}x overview, only {factors}")
    return rioxarray.open_rasterio(path, OVERVIEW_LEVEL=factors.index(overview))


def overview_factors(path) -> set[int]:
    """The decimation factors ``path`` offers besides 1."""
    if isinstance(path, ZarrRaster):
        return set(OVERVIEWS)
    with rasterio.open(path) as src:
        return set(src.overviews(1))


#: The one default dask chunk size (pixels) satimg falls back to wherever it
#: needs *some* chunking but has no caller-given window size to use instead:
#: :attr:`~satimg.product.Product.raw` / :attr:`~satimg.product.Product.visual`
#: opened outside a ``patches()`` loop, every ``patches_at()`` loop,
#: :attr:`~satimg.metadata.field.Field.grid`, and the fixed granularity
#: ``merge_bands`` aligns bands at internally before a ``match=`` reindex (see
#: the note in ``merge_bands`` for why that one can't just use the caller's
#: own tile).
CHUNK_PX = 1024


def merge_bands(
    paths: Iterable[str],
    *,
    match: int | None = None,
    tile: int | tuple[int, int] = CHUNK_PX,
    overview: int = 1,
) -> xarray.DataArray:
    """Open each path lazily -- at its ``overview`` (see :func:`open_band`) --
    and stack them along ``band``.

    With ``match`` (an index into ``paths``) the other bands are
    nearest-neighbour reindexed onto that band's grid first. Either way, the
    returned array is dask-chunked to ``tile`` (all bands in one chunk) --
    ``Product.patches()`` passes the loop's own window size, so bands read
    chunked to precisely what will be read.

    A bare ``.chunk()`` with no size hint would collapse each band to a
    *single* whole-band chunk. Dask can't read part of an unsplit chunk, so
    any later windowed read -- direct, or through a ``reindex_like`` onto
    another band's grid -- would decode the *entire* band first, regardless
    of any rechunk downstream (rechunking a single chunk into tiles still
    depends on the one task that reads all of it).

    With ``match=``, bands are chunked at the fixed :data:`CHUNK_PX` --
    not ``tile`` -- before the reindex: ``reindex_like``'s nearest-neighbour
    lookup builds a dask task per output chunk, so aligning directly at a
    small ``tile`` (e.g. a 64px patch loop) can turn one array into hundreds
    of thousands of chunks and take *minutes* just to build the graph, before
    any pixel is read. The reindexed, concatenated result is then rechunked
    to ``tile`` in one final step instead -- splitting an
    already-reasonably-chunked array into smaller pieces is cheap (no data
    read to redraw chunk boundaries), unlike the reindex itself. Without
    ``match=`` every band already shares one grid, so there is no such
    penalty and bands chunk straight to ``tile``.

    ``concat`` drops the per-band ``_close``, so it is wired back on: the
    returned array's ``close()`` shuts every band it opened.
    """
    tw, th = (tile, tile) if isinstance(tile, int) else tile
    opened = [open_band(p, overview) for p in paths]
    if match is None:
        bands = [b.chunk({"x": tw, "y": th}) for b in opened]
        merged = bands[0] if len(bands) == 1 else xarray.concat(bands, dim="band")
    else:
        # deliberately CHUNK_PX here, not tw/th: reindex_like must never see
        # the caller's own (possibly small) tile -- see the docstring.
        bands = [b.chunk({"x": CHUNK_PX, "y": CHUNK_PX}) for b in opened]
        target = bands[match]
        bands = [b.reindex_like(target, method="nearest") for b in bands]
        merged = xarray.concat(bands, dim="band")
        merged = merged.chunk({"band": -1, "x": tw, "y": th})
    merged.set_close(lambda: [band.close() for band in opened])
    return merged


def open_rgb(path: str, tile: int | tuple[int, int] = CHUNK_PX, overview: int = 1) -> xarray.DataArray:
    """The first three bands of ``path`` -- a true-colour ``uint8`` image,
    any alpha band after them left out -- as a lazy ``(band, y, x)`` array
    labelled ``red`` / ``green`` / ``blue``, dask-chunked to ``tile``, read at
    ``overview`` (see :func:`open_band`)."""
    src = open_band(path, overview)
    tw, th = (tile, tile) if isinstance(tile, int) else tile
    # chunk before astype: a plain DataArray's astype computes eagerly
    rgb = as_band_yx(src.isel(band=slice(0, 3)).chunk({"x": tw, "y": th}).astype("uint8"))
    return keep_open(label_bands(rgb, ("red", "green", "blue")), src)


def raster_grid(path: str) -> tuple:
    """``(transform, crs, (height, width))`` of the raster at ``path``, from
    its header alone -- no pixel read."""
    if isinstance(path, ZarrRaster):
        raise NotImplementedError("a Zarr raster carries no georeferencing of its own")
    with rasterio.open(path) as src:
        return src.transform, src.crs, (src.height, src.width)
