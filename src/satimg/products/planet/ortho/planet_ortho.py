"""Planet open-data ortho scene reader."""

from __future__ import annotations

import PIL.Image
import xarray

from satimg.metadata.metadata import Metadata
from satimg.product import Product
from satimg.products.planet.ortho import planet_ortho_parsing
from satimg.readers.raster import CHUNK_PX, keep_open, merge_bands, open_rgb, raster_grid
from satimg.readers.thumbnail import load_thumbnail, thumbnail_from_visual
from satimg.registry import register
from satimg.source.source import Source
from satimg.tiling import as_band_yx, label_bands
from satimg.transform.affine_transformer import AffineTransformer


@register(planet_ortho_parsing.NAME.pattern)
class PlanetOrtho(Product):
    """One Planet open-data scene: PlanetScope (~3 m), SkySat or Pelican
    (~0.5 m), orthorectified, from the Crisis Response Program's
    before-and-after imagery of a disaster. Licensed CC BY-NC 4.0:
    non-commercial use only.

    Open the scene folder (``20261124_155042_89_300a/``: the ``.json`` STAC
    item, ``_visual.tif``, and whichever of the analytic image,
    ``_udm2.tif`` and ``_thumbnail.png`` were downloaded) or a zip of it.

    ``raw`` is the analytic image if it was downloaded -- ``uint16``, every
    band, labelled (``blue``, ``green``, ``red``, ``nir``, ...): pan-sharpened
    digital numbers for SkySat and Pelican, surface reflectance (x 10 000)
    for PlanetScope -- else the visual image's three bands
    (``attrs["raw_asset"]`` says which). ``visual`` is Planet's own
    true-colour image, three ``uint8`` bands, black off the scene; both on
    one north-up UTM grid. ``metadata`` has no per-pixel fields; its
    ``attrs`` carry the item's scene values (``platform``, ``item_type``,
    ``off_nadir``, ``sun_elevation``, ``cloud_cover``, ``phase``,
    ``license``, ...).
    """

    def __init__(self, source: Source):
        super().__init__(source)
        parsed = planet_ortho_parsing.read_metadata(self._source)
        self._visual_tif = self._source.raster_path(parsed["visual"])
        self._analytic = None
        if parsed["analytic"] is not None:
            self._analytic = self._source.raster_path(parsed["analytic"])
            self._band_names = planet_ortho_parsing.band_names(self._analytic)
        self._thumb = parsed["thumbnail"]
        self._timestamp = parsed["timestamp"]
        self._footprint = parsed["footprint"]
        self._attrs = parsed["attrs"]
        transform, crs, self._shape = raster_grid(self._visual_tif)
        self._transformer = AffineTransformer(transform, crs)

    @property
    def height(self) -> int:
        return self._shape[0]

    @property
    def width(self) -> int:
        return self._shape[1]

    # -- pixels ----------------------------------------------------------------
    def _open_raw(self, tile: int | tuple[int, int], overview: int = 1) -> xarray.DataArray:
        if self._analytic is None:
            return open_rgb(self._visual_tif, tile, overview)
        merged = merge_bands([self._analytic], tile=tile, overview=overview)
        return keep_open(label_bands(as_band_yx(merged), self._band_names), merged)

    def _visual_paths(self) -> list[str]:
        return [self._visual_tif]

    def _open_visual_overview(self, factor: int) -> xarray.DataArray:
        return open_rgb(self._visual_tif, CHUNK_PX, factor)

    def _render_visual(self, raw: xarray.DataArray, tile: int | tuple[int, int]) -> xarray.DataArray:
        return open_rgb(self._visual_tif, tile)

    def thumbnail(self) -> PIL.Image.Image:
        """Planet's quick-look PNG, if it was downloaded; else rendered from
        :attr:`visual` at its smallest overview."""
        if self._thumb is not None:
            return load_thumbnail(self._source, self._thumb)
        return thumbnail_from_visual(self.visual_overview(self.visual_overviews[-1]))

    # -- metadata ----------------------------------------------------------------
    def _read_metadata(self) -> Metadata:
        return Metadata({}, self._attrs)
