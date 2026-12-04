"""Satellogic EarthView L1 tile reader."""

from __future__ import annotations

import PIL.Image
import xarray

from satimg.metadata.metadata import Metadata
from satimg.product import Product
from satimg.products.satellogic.l1 import satellogic_l1_parsing
from satimg.products.satellogic.l1.satellogic_l1_parsing import BANDS
from satimg.readers.raster import CHUNK_PX, keep_open, merge_bands, open_rgb, raster_grid
from satimg.readers.thumbnail import load_thumbnail, thumbnail_from_visual
from satimg.registry import register
from satimg.source.source import Source
from satimg.tiling import as_band_yx, label_bands
from satimg.transform.affine_transformer import AffineTransformer


@register(r"^\d{8}_\d{6}_SN\d+_\d{2}[NS]_\d+_\d+$")
class SatellogicL1(Product):
    """One Satellogic EarthView tile: 384 x 384 m of 1 m NewSat imagery, from
    the EarthView open dataset. Licensed CC BY 4.0.

    Open the tile folder (``20220701_191118_SN27_11N_302226_4501997/``:
    ``_TOA.tif``, ``_VISUAL.tif``, ``_metadata.json`` -- the STAC item -- and
    the ``_thumbnail.png`` quick-look) or a zip of it.

    ``raw`` is top-of-atmosphere reflectance, four ``uint16`` bands (``red``,
    ``green``, ``blue``, ``nir``), ``0`` off the imaged area (a tile sits a
    little rotated in its grid: the corners are empty); ``visual`` is
    Satellogic's own true-colour image, three ``uint8`` bands; both on one
    north-up UTM grid. ``metadata`` has no per-pixel fields; its ``attrs``
    carry the item's scene values (``platform``, ``off_nadir``,
    ``sun_elevation``, ``altitude_km``, ``license``, ...).
    """

    def __init__(self, source: Source):
        super().__init__(source)
        parsed = satellogic_l1_parsing.read_metadata(self._source)
        self._toa = self._source.raster_path(parsed["toa"])
        self._visual_tif = self._source.raster_path(parsed["visual"])
        self._thumb = parsed["thumbnail"]
        self._timestamp = parsed["timestamp"]
        self._footprint = parsed["footprint"]
        self._attrs = parsed["attrs"]
        transform, crs, self._shape = raster_grid(self._toa)
        self._transformer = AffineTransformer(transform, crs)

    @property
    def height(self) -> int:
        return self._shape[0]

    @property
    def width(self) -> int:
        return self._shape[1]

    # -- pixels ----------------------------------------------------------------
    def _open_raw(self, tile: int | tuple[int, int], overview: int = 1) -> xarray.DataArray:
        merged = merge_bands([self._toa], tile=tile, overview=overview)
        return keep_open(label_bands(as_band_yx(merged), BANDS), merged)

    def _visual_paths(self) -> list[str]:
        return [self._visual_tif]

    def _open_visual_overview(self, factor: int) -> xarray.DataArray:
        return open_rgb(self._visual_tif, CHUNK_PX, factor)

    def _render_visual(self, raw: xarray.DataArray, tile: int | tuple[int, int]) -> xarray.DataArray:
        return open_rgb(self._visual_tif, tile)

    def thumbnail(self) -> PIL.Image.Image:
        """Satellogic's quick-look PNG, if it was downloaded; else rendered
        from :attr:`visual`."""
        if self._thumb is not None:
            return load_thumbnail(self._source, self._thumb)
        return thumbnail_from_visual(self.visual_overview(self.visual_overviews[-1]))

    # -- metadata ----------------------------------------------------------------
    def _read_metadata(self) -> Metadata:
        return Metadata({}, self._attrs)
