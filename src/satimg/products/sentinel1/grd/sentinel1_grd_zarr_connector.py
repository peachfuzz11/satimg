"""Sentinel-1 GRD read in place from ESA's EOPF Zarr samples."""

from __future__ import annotations

from satimg.connectors.eopf_zarr_connector import EOPFZarrConnector


class Sentinel1GRDZarrConnector(EOPFZarrConnector):
    collection = "sentinel-1-l1-grd"
