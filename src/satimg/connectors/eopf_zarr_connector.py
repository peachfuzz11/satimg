"""Connectors that read a product in place from ESA's EOPF Sentinel Zarr
Samples service: ESA's own re-publication of Sentinel products as Zarr.

Open, no account. The catalogue is the service's own, so a search lists only
what can be read, under the service's own ids -- the same as the SAFE's except
for the processing identifier (a Sentinel-1 GRD's closing hash, a
Sentinel-2 L1C's baseline and generation time), and without the Data Space's
``_COG``. The service trails the archive (hours for Sentinel-1, days for
Sentinel-2). Nothing is downloaded: use ``open``.
"""

from __future__ import annotations

import abc
import logging

import requests

from satimg.connectors.connector import STACConnector

logger = logging.getLogger(__name__)


class EOPFZarrConnector(STACConnector, abc.ABC):
    """A subclass sets :attr:`collection` -- its id in the EOPF STAC."""

    STAC_ENDPOINT = "https://stac.core.eopf.eodc.eu"

    def open(self, item: dict):
        """The product of ``item`` read in place: only the chunks a read
        touches are fetched and nothing is written to disk. Use ``with`` to
        release its handles."""
        from satimg.product import open as open_product
        from satimg.source.zarr_source import ZarrSource
        from satimg.source.zarr_store import ZarrStore

        return open_product(ZarrSource(ZarrStore(item["assets"]["product"]["href"]), f"{item['id']}.SAFE"))

    def download(self, item: dict, save_path: str) -> str:
        raise NotImplementedError("this connector reads products in place: use open()")

    def _get_session(self, *args, **kwargs) -> requests.Session:
        return requests.Session()
