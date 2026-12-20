"""Sentinel-2 L1C read in place from ESA's EOPF Zarr samples."""

from __future__ import annotations

from satimg.connectors.eopf_zarr_connector import EOPFZarrConnector


class Sentinel2L1CZarrConnector(EOPFZarrConnector):
    collection = "sentinel-2-l1c"
