"""Vantor (formerly Maxar) open-data visual image reader."""

from __future__ import annotations

import PIL.Image
import xarray

from satimg.metadata.metadata import Metadata
from satimg.product import Product
from satimg.products.vantor.visual import vantor_visual_parsing
from satimg.readers.raster import CHUNK_PX, keep_open, merge_bands, open_rgb, raster_grid
from satimg.readers.thumbnail import load_thumbnail, thumbnail_from_visual
from satimg.registry import register
from satimg.source.source import Source
from satimg.tiling import as_band_yx, label_bands
from satimg.transform.affine_transformer import AffineTransformer


@register(r"^[0-9A-F]{16}(-[0-3]{12})?(\.tif)?$")
class VantorVisual(Product):
    """One Vantor open-data image: a whole WorldView, GeoEye or Legion strip
    (~0.3-0.5 m), from the Open Data Program's before-and-after imagery of a
    disaster. Licensed CC BY-NC 4.0: non-commercial use only.

    Open the product folder (``B040001101034010/``: ``.tif``, ``.json`` --
    the STAC item -- and the ``.jpg`` quick-look), a zip of it, or the
    ``.tif`` with the ``.json`` beside it.

    It also opens a Maxar open-data tile, the same imagery from before
    Maxar became Vantor, cut into 5 km squares on a UTM grid
    (``1050010038C4D100-031331120231/``: ``<collect id>-visual.tif`` and
    the item, no quick-look), as ``get_connector("maxar-visual")``
    downloads it. A tile's grid is UTM instead of EPSG:4326, and its
    ``event`` attr is its acquisition's collection, not a disaster.

    The visual image is the only one Vantor publishes, so ``raw`` and
    ``visual`` are the same pixels: three ``uint8`` true-colour bands
    (pan-sharpened, colour-balanced by Vantor) on a north-up EPSG:4326
    grid, black where the strip leaves the grid's rectangle (no nodata
    value is set). The footprint is the item's geometry: that rectangle.
    ``metadata`` has no per-pixel fields; its ``attrs`` carry the
    item's scene values (``platform``, ``off_nadir``, ``sun_elevation``,
    ``cloud_cover``, ``event``, ``phase``, ``license``, ...).
    """

    def __init__(self, source: Source):
        super().__init__(source)
        parsed = vantor_visual_parsing.read_metadata(self._source)
        self._tif = self._source.raster_path(parsed["visual"])
        self._thumb = parsed["thumbnail"]
        self._timestamp = parsed["timestamp"]
        self._footprint = parsed["footprint"]
        self._attrs = parsed["attrs"]
        transform, crs, self._shape = raster_grid(self._tif)
        self._transformer = AffineTransformer(transform, crs)

    @property
    def height(self) -> int:
        return self._shape[0]

    @property
    def width(self) -> int:
        return self._shape[1]

    # -- pixels ----------------------------------------------------------------
    def _open_raw(self, tile: int | tuple[int, int], overview: int = 1) -> xarray.DataArray:
        merged = merge_bands([self._tif], tile=tile, overview=overview)
        return keep_open(label_bands(as_band_yx(merged), ("red", "green", "blue")), merged)

    def _visual_paths(self) -> list[str]:
        return [self._tif]

    def _open_visual_overview(self, factor: int) -> xarray.DataArray:
        return open_rgb(self._tif, CHUNK_PX, factor)

    def _render_visual(self, raw: xarray.DataArray, tile: int | tuple[int, int]) -> xarray.DataArray:
        return open_rgb(self._tif, tile)

    def thumbnail(self) -> PIL.Image.Image:
        """Vantor's quick-look JPEG, if it was downloaded; else rendered
        from :attr:`visual` at its smallest overview."""
        if self._thumb is not None:
            return load_thumbnail(self._source, self._thumb)
        return thumbnail_from_visual(self.visual_overview(self.visual_overviews[-1]))

    # -- metadata ----------------------------------------------------------------
    def _read_metadata(self) -> Metadata:
        return Metadata({}, self._attrs)
