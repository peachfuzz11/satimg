"""Sentinel-2 L1C from the Copernicus Data Space."""

from __future__ import annotations

import re

from satimg.connectors.copernicus_dataspace_connector import (
    CopernicusDataspaceConnector,
)


class Sentinel2L1CConnector(CopernicusDataspaceConnector):
    collection = "sentinel-2-l1c"
    ZARR_COLLECTION = "sentinel-2-l1c"

    def _zarr_pattern(self, name: str) -> re.Pattern:
        # a reprocessed tile has another baseline (N) and generation time
        head, _, _ = re.sub(r"_N\d{4}_", "_N#_", name).rpartition("_")
        return re.compile("^" + re.escape(head).replace("N\\#", r"N\d{4}") + r"_\d{8}T\d{6}$")
