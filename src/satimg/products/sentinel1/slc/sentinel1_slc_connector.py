"""Sentinel-1 SLC (IW, ``SLC__1S``) from the Copernicus Data Space."""

from __future__ import annotations

from satimg.connectors.copernicus_dataspace_connector import (
    CopernicusDataspaceConnector,
)


class Sentinel1SLCConnector(CopernicusDataspaceConnector):
    collection = "sentinel-1-slc"
    product_type = "IW_SLC__1S"
