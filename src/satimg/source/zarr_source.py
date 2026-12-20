"""A Sentinel product read in place from its EOPF Zarr store.

ESA re-publishes the Sentinel-1 and Sentinel-2 archives as Zarr (the EOPF
Sentinel Zarr Samples service): open HTTP, no account, chunked so a window
costs a few chunk reads. A :class:`ZarrSource` stands for such a product
under its SAFE name -- the pixels and metadata are the same -- but has no
files: the readers recognise it and take their metadata and rasters from the
store (:attr:`store`) instead of from XML and GDAL.
"""

from __future__ import annotations

from typing import BinaryIO

from satimg.source.source import Source
from satimg.source.zarr_store import ZarrStore


class ZarrSource(Source):
    is_directory = False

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

    def _no_files(self, relpath: str = ""):
        raise FileNotFoundError(f"{self._name} is a Zarr store, it has no file {relpath!r}")

    def find_file(self, filename: str) -> str | None:
        return None

    def listdir(self, subdir: str = "") -> list[str]:
        return []

    def open(self, relpath: str) -> BinaryIO:
        self._no_files(relpath)

    def raster_path(self, relpath: str) -> str:
        self._no_files(relpath)

    def exists(self, relpath: str) -> bool:
        return False
