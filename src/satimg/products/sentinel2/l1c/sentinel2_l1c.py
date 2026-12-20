"""Sentinel-2 Level-1C reader."""

from __future__ import annotations

import xarray

from satimg.metadata.metadata import Metadata
from satimg.product import Product
from satimg.products.sentinel2.l1c import sentinel2_l1c_parsing
from satimg.readers.raster import CHUNK_PX, keep_open, merge_bands, open_band
from satimg.readers.thumbnail import load_thumbnail, thumbnail_from_visual
from satimg.registry import register
from satimg.source.source import Source
from satimg.source.zarr_source import ZarrSource
from satimg.tiling import as_band_yx, label_bands
from satimg.transform.affine_transformer import AffineTransformer


@register(r"^S2[ABCD]_MSIL1C_\d{8}T\d{6}_.*_\d{8}T\d{6}\.SAFE$")
class Sentinel2L1C(Product):
    """``raw`` is the 13 reflectance bands resampled to the 10 m grid; ``visual``
    is the shipped 3-band True Colour Image. ``metadata`` carries the ``MTD_TL.xml``
    angle grids (``sun_zenith``, ``sun_azimuth``, ``view_zenith``, ``view_azimuth``);
    the viewing grids are the per-detector grids merged. SAFE parsing itself
    lives in :mod:`satimg.products.sentinel2.l1c.sentinel2_l1c_parsing`."""

    @classmethod
    def scene_key(cls, name: str) -> str | None:
        return sentinel2_l1c_parsing.scene_key(name)

    def __init__(self, source: Source):
        super().__init__(source)
        if isinstance(self._source, ZarrSource):
            self._meta, self._tl = sentinel2_l1c_parsing.read_zarr(self._source)
        else:
            self._meta = sentinel2_l1c_parsing.parse_mtd(self._source)
            self._tl = sentinel2_l1c_parsing.parse_tl(self._source)
        self._timestamp = self._tl["timestamp"]
        self._footprint = self._meta["footprint"]
        self._gsd = sentinel2_l1c_parsing.BAND_GSD_M[self._meta["band_names"][1]]
        self._transformer = AffineTransformer(self._tl["transforms"][self._gsd], self._tl["crs"])

    def _open_raw(self, tile: int | tuple[int, int], overview: int = 1) -> xarray.DataArray:
        merged = merge_bands(self._meta["reflectance"], match=1, tile=tile, overview=overview)
        da = label_bands(as_band_yx(merged), self._meta["band_names"])
        da = da.assign_coords(wavelength_nm=("band", self._meta["wavelengths"]))
        return keep_open(da, merged)

    def _visual_paths(self) -> list[str]:
        return [self._meta["tci"]]

    def _open_visual_overview(self, factor: int) -> xarray.DataArray:
        # the true-colour image is a file of its own: no raw needed
        return self._open_tci(CHUNK_PX, factor)

    def _render_visual(
        self, raw: xarray.DataArray, tile: int | tuple[int, int]
    ) -> xarray.DataArray:
        return self._open_tci(tile)

    def _open_tci(self, tile: int | tuple[int, int], overview: int = 1) -> xarray.DataArray:
        src = open_band(self._meta["tci"], overview)
        tw, th = (tile, tile) if isinstance(tile, int) else tile
        # a plain (unchunked) DataArray's .astype() computes eagerly -- chunk
        # first so this stays lazy and windowed like every other view.
        tci = as_band_yx(src.chunk({"x": tw, "y": th}).astype("uint8"))
        return keep_open(label_bands(tci, ("red", "green", "blue")), src)

    def _read_metadata(self) -> Metadata:
        fields = {
            name: self._field(*self._tl["axes"][name], grid, name=name, units="degrees")
            for name, grid in self._tl["grids"].items()
        }
        return Metadata(fields, self._tl["attrs"])

    @property
    def height(self) -> int:
        """From ``MTD_TL.xml``'s ``Tile_Geocoding/Size`` at ``band_names[1]``'s
        resolution (matches ``raw`` exactly) rather than the base
        ``int(self.raw.sizes["y"])`` -- so ``metadata``'s fields get a real
        ``.grid`` / ``.corners()`` even zip-native, with no ``raw`` open
        needed."""
        return self._tl["pixel_shapes"][self._gsd][0]

    @property
    def width(self) -> int:
        """See :attr:`height`."""
        return self._tl["pixel_shapes"][self._gsd][1]

    def thumbnail(self):
        name = next((o for o in self._source.listdir() if o.endswith("-ql.jpg")), None)
        if name is None:  # a product read in place lists no quick-look
            return thumbnail_from_visual(self.visual_overview(self.visual_overviews[-1]))
        return load_thumbnail(self._source, name)
