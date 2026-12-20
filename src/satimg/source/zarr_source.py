"""A Sentinel product read in place from its EOPF Zarr store.

ESA re-publishes the Sentinel-1 and Sentinel-2 archives as Zarr (the EOPF
Sentinel Zarr Samples service): open HTTP, no account, chunked so a window
costs a few chunk reads. A :class:`ZarrSource` stands for such a product
under its SAFE name -- the pixels and metadata are the same -- but is not a set
of files, so not a :class:`~satimg.source.source.Source`: the readers
recognise it and take their metadata and rasters from the store
(:attr:`store`) instead of from XML and GDAL.
"""

from __future__ import annotations

from satimg.source.source import ProductHandle
from satimg.source.zarr_store import ZarrStore


class ZarrSource(ProductHandle):
    def __init__(self, store: ZarrStore, name: str):
        """``name`` is the product's SAFE name (``S1A_..._XXXX.SAFE``), which
        is what picks its reader."""
        self.store = store
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def path(self) -> str:
        return self._name
